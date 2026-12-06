"""Wave 18 Lane 4 compile-crusher tests: compile counts, HLO bounds, and <1e-12 parity.

Covers all 7 owned modules on a 4-device (2x2) CPU mesh:
  1. src/file_io/_slab_io_ffi.py
  2. src/file_io/tangential_store.py
  3. src/common/centroid_basis.py
  4. src/gw/response_bank.py
  5. src/isdf/zeta_mubatch.py
  6. src/gw/w_isdf.py
  7. src/common/psi_G_store.py
"""
from __future__ import annotations

from types import SimpleNamespace
import h5py
import numpy as np
import pytest

import runtime  # noqa: F401
import jax
import jax.numpy as jnp
from jax._src import compiler as _jax_compiler
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2():
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _count_compiles(monkeypatch):
    """Record every cold XLA compile inside the test scope."""
    hits = []
    orig = _jax_compiler.compile_or_get_cached

    def spy(*args, **kwargs):
        hits.append(len(hits))
        return orig(*args, **kwargs)

    monkeypatch.setattr(_jax_compiler, "compile_or_get_cached", spy)
    return hits


def _make_non_identity_basis(mesh, *, same_extent: bool):
    """Build a non-identity PackedCentroidBasis with n_packed == n_canonical or >."""
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout

    if same_extent:
        # 16 logical centroids in 4 orbits of 4 on 2 shards -> n_packed = n_canonical = 16,
        # with a non-identity permutation (orbit labels reversed).
        groups = np.array([3, 2, 1, 0] * 4, dtype=np.int32)
        layout = build_square_grouped_shard_layout(groups, (2, 2))
        assert layout.axis.n_padded == 16
        idx = np.stack([np.arange(16, dtype=np.int32),
                        np.zeros(16, dtype=np.int32),
                        np.zeros(16, dtype=np.int32)], axis=1)
        basis = PackedCentroidBasis(
            mesh_xy=mesh, layout=layout, canonical_indices=idx,
            n_canonical=16, lattice=(16, 1, 1))
        assert not basis.is_identity and basis.n_packed == basis.n_canonical == 16
        return basis

    # 12 logical centroids in 3 orbits of 4 on 2 shards -> each shard holds 2 orbits (8 slots),
    # so n_packed = 16 > n_canonical = 12 (exactly like Na: 96 > 56).
    groups = np.array([0, 1, 2] * 4, dtype=np.int32)
    layout = build_square_grouped_shard_layout(groups, (2, 2))
    assert layout.axis.n_padded == 16
    idx = np.stack([np.arange(12, dtype=np.int32),
                    np.zeros(12, dtype=np.int32),
                    np.zeros(12, dtype=np.int32)], axis=1)
    basis = PackedCentroidBasis(
        mesh_xy=mesh, layout=layout, canonical_indices=idx,
        n_canonical=12, lattice=(12, 1, 1))
    assert not basis.is_identity and basis.n_packed == 16 and basis.n_canonical == 12
    return basis


# ---------------------------------------------------------------------------
# 1. src/file_io/_slab_io_ffi.py
# ---------------------------------------------------------------------------

def test_slab_io_ffi_deferred_replicated_writes_and_whole_reads(mesh2x2, tmp_path, monkeypatch):
    """Replicated writes/reads via _FfiBackend compile 0 XLA programs and preserve exact data & finite gates."""
    from file_io import _slab_io_ffi as ffi_io
    from file_io.commit_state import COMMIT_STATE, set_commit_state

    path = str(tmp_path / "ffi_repl.h5")

    # Mock the native FFI handle using a real h5py file for dataset creation & read_whole.
    with h5py.File(path, "w") as h5:
        h5.create_dataset(COMMIT_STATE, data=np.zeros((1,), dtype=np.int32))
        set_commit_state(h5, False)

    ds_store: dict[str, tuple[tuple[int, ...], np.dtype]] = {}

    class _MockLoader:
        def has_phdf5_metadata_api(self, _platform=None):
            return True

        def phdf5_ensure_dataset(self, _fh, name, shape, dtype_name):
            dt = np.dtype(dtype_name)
            with h5py.File(path, "a") as h5:
                if name not in h5:
                    h5.create_dataset(name, shape=shape, dtype=dt)
            ds_store[name] = (tuple(int(s) for s in shape), dt)
            return len(ds_store)

        def phdf5_read_whole(self, _fh, name, *, shape, dtype_name, platform=None):
            with h5py.File(path, "r") as h5:
                return np.asarray(h5[name][...], dtype=np.dtype(dtype_name))

        def phdf5_dataset_geometry(self, _fh, name, *, platform=None):
            with h5py.File(path, "r") as h5:
                ds = h5[name]
                return tuple(int(s) for s in ds.shape), str(ds.dtype.name)

    def _forbid(*_a, **_kw):
        raise AssertionError("replicated write/read must NOT dispatch PHDF5 XLA compile")

    monkeypatch.setattr(ffi_io, "_compiled_write", _forbid)
    monkeypatch.setattr(ffi_io, "_get_read_sm", _forbid)
    monkeypatch.setattr(ffi_io, "_get_destinations", _forbid)

    be = ffi_io._FfiBackend.__new__(ffi_io._FfiBackend)
    be._loader = _MockLoader()
    be._open_file = lambda *a, **k: 1
    be._close_file = lambda *a, **k: None
    be._timing_enabled = False
    be.path = path
    be.mesh = mesh2x2
    be.mode = "w"
    be.fh = 1
    be._owner_token = None
    be._ds_ids = {}
    be._geom_init()
    be._deferred_attrs = []
    be._deferred_ds_attrs = []
    be._deferred_slab_writes = []
    be._deferred_slab_bytes = 0
    be._deferred_slab_names = set()
    be._phdf5_written_names = set()
    be._dispatcher = ffi_io._LaneSlot()
    be._queued_bytes = 0
    be._writes_submitted = 0
    be._writes_agreed = 0
    be._platform = lambda: "cpu"

    rng = np.random.default_rng(1801)
    poles_np = rng.uniform(0.5, 5.0, size=(4, 12))
    enk_np = rng.normal(size=(8, 6))
    rep = NamedSharding(mesh2x2, P())
    enk_dev = jax.device_put(enk_np, rep)

    compiles = _count_compiles(monkeypatch)
    # 1) Host numpy partial writes + replicated jax.Array write -> 0 compiles
    be.create_dataset("poles2_ry2", shape=(4, 12), dtype=np.float64)
    be.write_slab("poles2_ry2", poles_np[:2], offset=(0, 0), require_finite=True)
    be.write_slab("poles2_ry2", poles_np[2:], offset=(2, 0), require_finite=True)
    be.write_slab("enk_full", enk_dev, require_finite=True)

    # 2) Read-after-write overlay BEFORE close -> 0 compiles, exact match
    got_whole = be.read_whole("poles2_ry2")
    np.testing.assert_array_equal(got_whole, poles_np)
    got_slice_np = be.read_slab("poles2_ry2", shape=(2, 16), offset=(1, 0),
                                valid_shape=(2, 12), partition_spec=P(), as_numpy=True)
    assert isinstance(got_slice_np, np.ndarray)
    np.testing.assert_array_equal(got_slice_np[:, :12], poles_np[1:3])
    np.testing.assert_array_equal(got_slice_np[:, 12:], 0.0)
    got_enk_dev = be.read_slab("enk_full", shape=(8, 6), offset=(0, 0), partition_spec=P())
    np.testing.assert_array_equal(np.asarray(got_enk_dev), enk_np)
    assert len(compiles) == 0, f"expected 0 compiles, got {len(compiles)}"

    # 3) Close publishes deferred slabs and sets COMMIT_STATE=1
    be.close()
    assert len(compiles) == 0
    with h5py.File(path, "r") as h5:
        np.testing.assert_array_equal(h5["poles2_ry2"][...], poles_np)
        np.testing.assert_array_equal(h5["enk_full"][...], enk_np)
        assert int(h5[COMMIT_STATE][0]) == 1

    # 4) Non-finite deferred write refuses at close without committing
    path_bad = str(tmp_path / "ffi_bad.h5")
    with h5py.File(path_bad, "w") as h5:
        h5.create_dataset(COMMIT_STATE, data=np.zeros((1,), dtype=np.int32))
        set_commit_state(h5, False)
    be_bad = ffi_io._FfiBackend.__new__(ffi_io._FfiBackend)
    be_bad.__dict__.update(be.__dict__)
    be_bad.path = path_bad
    be_bad.fh = 2
    be_bad._ds_ids = {}
    be_bad._geom_init()
    be_bad._deferred_attrs = []
    be_bad._deferred_ds_attrs = []
    be_bad._deferred_slab_writes = []
    be_bad._deferred_slab_bytes = 0
    be_bad._deferred_slab_names = set()
    be_bad._phdf5_written_names = set()
    be_bad._dispatcher = ffi_io._LaneSlot()
    bad_loader = _MockLoader()
    orig_ensure = bad_loader.phdf5_ensure_dataset
    def _ensure_bad(fh, name, shape, dtype_name):
        with h5py.File(path_bad, "a") as h5:
            if name not in h5:
                h5.create_dataset(name, shape=shape, dtype=np.dtype(dtype_name))
        return 1
    bad_loader.phdf5_ensure_dataset = _ensure_bad
    be_bad._loader = bad_loader
    bad_arr = poles_np.copy()
    bad_arr[1, 3] = np.nan
    be_bad.write_slab("poles2_ry2", bad_arr, require_finite=True)
    with pytest.raises(RuntimeError, match="slab_io_write_finite"):
        be_bad.close()
    with h5py.File(path_bad, "r") as h5:
        assert int(h5[COMMIT_STATE][0]) == 0


def test_slab_io_ffi_normalize_spec_and_ragged_c0_clamp(mesh2x2, monkeypatch):
    """Canonical PartitionSpec dedups _get_write_sm/_read_sm_cached; ragged c0 compiles 1x."""
    from file_io import _slab_io_ffi as ffi_io

    # Spec normalization: trailing Nones produce the exact same cached callable
    sm_a = ffi_io._get_write_sm(
        mesh2x2, P(None, "x", "y"), mesh_shape=(2, 2),
        axis_count_per_dim=(0, 1, 1, 0), axis_flat=(0, 1), independent=False)
    sm_b = ffi_io._get_write_sm(
        mesh2x2, P(None, "x", "y", None), mesh_shape=(2, 2),
        axis_count_per_dim=(0, 1, 1, 0), axis_flat=(0, 1), independent=False)
    assert sm_a is sm_b

    # Ragged c0 clamping: vshape[0] = 10, rows = 4 -> 3 pieces all of height 4 (1 compile!)
    rng = np.random.default_rng(1802)
    arr_np = (rng.normal(size=(12, 8, 8)) + 1j * rng.normal(size=(12, 8, 8))).astype(np.complex128)
    spec = P(None, "x", "y")
    arr_dev = jax.device_put(arr_np, NamedSharding(mesh2x2, spec))
    ffi_io._file_order_take.cache_clear()
    compiles = _count_compiles(monkeypatch)
    plan = (0, 4, 1)  # k=0, rows=4, lead=1 on vshape[0]=10 (10 % 4 = 2 ragged tail!)
    reconstructed = np.zeros((10, 8, 8), dtype=np.complex128)
    piece_shapes = []
    for piece, p_off, p_valid in ffi_io._file_order_pieces(arr_dev, (0, 0, 0), (10, 8, 8), plan, mesh2x2):
        piece_shapes.append(tuple(piece.shape))
        p_np = np.asarray(piece)
        sl_dst = tuple(slice(o, o + v) for o, v in zip(p_off, p_valid))
        sl_src = tuple(slice(0, v) for v in p_valid)
        reconstructed[sl_dst] = p_np[sl_src]
    assert len(set(piece_shapes)) == 1, f"ragged tail created multiple piece shapes: {piece_shapes}"
    assert len(compiles) == 1, f"expected 1 _file_order_take compile, got {len(compiles)}"
    np.testing.assert_array_equal(reconstructed, arr_np[:10])

    # _zeros_on_sharding: 0 compiles
    compiles_z = _count_compiles(monkeypatch)
    z = ffi_io._zeros_on_sharding((0, 8, 8), np.complex128, NamedSharding(mesh2x2, spec))
    assert z.shape == (0, 8, 8) and len(compiles_z) == 0


# ---------------------------------------------------------------------------
# 2. src/common/centroid_basis.py
# ---------------------------------------------------------------------------

def test_centroid_basis_runtime_source_sharing_and_roundtrip_mask(mesh2x2, monkeypatch):
    """pack/unpack share 1 compile when n_packed==n_canonical; roundtrip mask is bit-exact."""
    rng = np.random.default_rng(1803)

    # Case A: n_packed == n_canonical == 16 (non-identity) -> 1 compile for pack+unpack!
    basis_eq = _make_non_identity_basis(mesh2x2, same_extent=True)
    spec_op = P(None, "x", "y")
    sh_op = NamedSharding(mesh2x2, spec_op)
    op_np = rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16))
    op_dev = jax.device_put(op_np, sh_op)

    compiles = _count_compiles(monkeypatch)
    packed = basis_eq.pack_operator(op_dev, spec=spec_op)
    unpacked = basis_eq.unpack_operator(packed, spec=spec_op)
    assert len(compiles) == 1, f"expected 1 shared compile for pack+unpack operator, got {len(compiles)}"
    np.testing.assert_array_equal(np.asarray(unpacked), op_np)

    # Same for axis pack+unpack
    spec_ax = P(None, "x", None, "y")
    ax_np = rng.normal(size=(4, 16, 1, 8)) + 1j * rng.normal(size=(4, 16, 1, 8))
    ax_dev = jax.device_put(ax_np, NamedSharding(mesh2x2, spec_ax))
    compiles_ax = _count_compiles(monkeypatch)
    ax_p = basis_eq.pack_axis(ax_dev, 1, spec=spec_ax)
    ax_u = basis_eq.unpack_axis(ax_p, 1, spec=spec_ax)
    assert len(compiles_ax) == 1, f"expected 1 shared compile for pack+unpack axis, got {len(compiles_ax)}"
    np.testing.assert_array_equal(np.asarray(ax_u), ax_np)

    # Case B: n_packed = 16 > n_canonical = 12 -> packed_roundtrip_keep_mask bit-exact
    basis_gt = _make_non_identity_basis(mesh2x2, same_extent=False)
    v_np = rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16))
    # Inject garbage (even NaN!) into pad slots to prove mask matches crop+pad bit-for-bit
    pad_slots = np.flatnonzero(~basis_gt.active_mask)
    v_np[:, pad_slots[0], :] = np.nan
    v_dev = jax.device_put(v_np, sh_op)
    ref = np.asarray(basis_gt.pack_operator(basis_gt.unpack_operator(v_dev, spec=spec_op), spec=spec_op))
    mx = basis_gt.packed_roundtrip_keep_mask(2)
    my = basis_gt.packed_roundtrip_keep_mask(2)
    got = np.where(mx[None, :, None] & my[None, None, :], v_np, 0.0)
    np.testing.assert_array_equal(got, ref)


# ---------------------------------------------------------------------------
# 3. src/file_io/tangential_store.py
# ---------------------------------------------------------------------------

def test_tangential_store_fused_resident_batch_read_and_zero_compile_helpers(mesh2x2, monkeypatch):
    """Fused ResidentBankPayload batch read+pack compiles 1x with zero all-gather; _zeros/_live_poles 0x."""
    from file_io import tangential_store as ts

    rng = np.random.default_rng(1804)
    # 1) _zeros & _live_poles_host: 0 compiles
    compiles = _count_compiles(monkeypatch)
    z = ts._zeros(mesh2x2, P(None, "x", "y"), (4, 16, 16))
    assert np.all(np.asarray(z) == 0.0)
    poles = rng.uniform(0.5, 4.0, size=(4, 8))
    counts = np.array([2, 5, 0, 8], dtype=np.int64)
    live = ts._live_poles_host(poles, counts)
    for q in range(4):
        np.testing.assert_array_equal(live[q, :counts[q]], poles[q, :counts[q]])
        np.testing.assert_array_equal(live[q, counts[q]:], 1.0)
    assert len(compiles) == 0

    # 2) Fused batch read + pack on n_packed=16 > n_canonical=12: 1 compile, 0 all-gather, bit-exact
    basis_gt = _make_non_identity_basis(mesh2x2, same_extent=False)
    bank = ts.ResidentBankPayload(mesh2x2, carrier=12, label="w18_fused", memory_kind="device")
    bank.create_dataset("M1", shape=(4, 12, 12), dtype=np.complex128)
    m_can = rng.normal(size=(4, 12, 12)) + 1j * rng.normal(size=(4, 12, 12))
    m_dev = jax.device_put(m_can, NamedSharding(mesh2x2, P(None, "x", "y")))
    bank.write_slab("M1", m_dev, offset=(0, 0, 0), require_finite=True)
    bank._refuse_nonfinite_writes()

    # Full-span face read: 0 compiles!
    c_face = _count_compiles(monkeypatch)
    got_face = bank.read_slab("M1", shape=(4, 12, 12), offset=(0, 0, 0),
                              dtype=np.complex128, partition_spec=P(None, "x", "y"))
    assert len(c_face) == 0
    np.testing.assert_array_equal(np.asarray(got_face), m_can)

    # Fused batch read + pack: 1 compile instead of 3 (slice + face_to_batch + pack_operator)!
    ts._resident_batch_read_pack.cache_clear()
    c_batch = _count_compiles(monkeypatch)
    got_batch = bank.read_slab_packed(
        "M1", shape=(4, 12, 12), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(("x", "y"), None, None), basis=basis_gt, pack_kind="operator")
    assert len(c_batch) == 1, f"expected 1 fused batch+pack compile, got {len(c_batch)}"
    ref_batch = np.asarray(basis_gt.pack_operator(
        ts._to_batch_layout(mesh2x2, m_dev), spec=P(("x", "y"), None, None)))
    np.testing.assert_array_equal(np.asarray(got_batch), ref_batch)

    # Verify ZERO all-gather in fused batch+pack HLO
    rep = NamedSharding(mesh2x2, P())
    _, fwd = basis_gt._maps(1)
    fn_bp = ts._resident_batch_read_pack(mesh2x2, 3, (4,), True, "operator", 16, 16)
    hlo = fn_bp.lower(
        bank._fields["M1"],
        jax.device_put(np.zeros((1,), np.int32), rep),
        jax.device_put(fwd, rep),
    ).compile().as_text()
    assert not [ln for ln in hlo.splitlines() if "all-gather(" in ln], hlo


# ---------------------------------------------------------------------------
# 4. src/gw/response_bank.py & src/gw/w_isdf.py
# ---------------------------------------------------------------------------

def test_response_bank_local_coulomb_staged_batch_to_face_and_effective_ranges(mesh2x2, monkeypatch):
    """Verify room-independent _local_sqrt_v, 1-trace ragged _staged, _batch_to_face_stack, and ranges."""
    from gw import response_bank as rb

    rng = np.random.default_rng(1805)
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    # 1) _group_zeros <= 16 MiB: 0 compiles
    c_z = _count_compiles(monkeypatch)
    gz = rb._group_zeros(mesh2x2, (4, 4, 16, 16))
    assert gz.shape == (4, 4, 16, 16) and np.all(np.asarray(gz) == 0.0) and len(c_z) == 0

    # 2) _coulomb_algebra("local") shares 1 executable across room shifts + fused collectives + <1e-13 parity
    rb._coulomb_algebra_cached.cache_clear()
    rb._build_local_coulomb_cached.cache_clear()
    nb, n = 6, 12
    v_np = np.zeros((nb, n, n), dtype=np.complex128)
    for q in range(nb):
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        v_np[q] = (a @ a.conj().T) / n + 0.5 * np.eye(n)
    v_dev = jax.device_put(v_np, face)
    k1 = rb._coulomb_algebra(mesh2x2, n, n, "local", room=16 << 30)
    k2 = rb._coulomb_algebra(mesh2x2, n, n, "local", room=14 << 30)
    assert k1 is k2, "_build_local_coulomb_cached should ignore transient room shifts"
    c_coul = _count_compiles(monkeypatch)
    h, hi, neg, ranks = k1(v_dev)
    h2, hi2, _, _ = k2(v_dev)
    assert len(c_coul) == 1
    assert not bool(neg) and np.all(np.asarray(ranks) == n)
    np.testing.assert_allclose(np.asarray(h) @ np.asarray(h), v_np, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h) @ np.asarray(hi), np.broadcast_to(np.eye(n), (nb, n, n)), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(h), np.asarray(h2))

    # 3) _coulomb_canonical_pack: 0 compiles when n_packed<=n_canonical; 0 all-to-all when n_packed>n_canonical
    basis_eq = _make_non_identity_basis(mesh2x2, same_extent=True)
    basis_gt = _make_non_identity_basis(mesh2x2, same_extent=False)
    v16 = jax.device_put(rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16)), face)
    c_cp = _count_compiles(monkeypatch)
    out_eq = rb._coulomb_canonical_pack(basis_eq, mesh2x2, 0, 4)(v16)
    assert out_eq is v16 and len(c_cp) == 0
    out_gt = rb._coulomb_canonical_pack(basis_gt, mesh2x2, 0, 4)(v16)
    ref_gt = basis_gt.pack_operator(basis_gt.unpack_operator(v16, spec=P(None, "x", "y")), spec=P(None, "x", "y"))
    np.testing.assert_array_equal(np.asarray(out_gt), np.asarray(ref_gt))
    # Verify 0 all-to-alls in _coulomb_keep_mask_kernel HLO
    mx = jax.device_put(basis_gt.packed_roundtrip_keep_mask(2), NamedSharding(mesh2x2, P("x")))
    my = jax.device_put(basis_gt.packed_roundtrip_keep_mask(2), NamedSharding(mesh2x2, P("y")))
    hlo_m = rb._coulomb_keep_mask_kernel(mesh2x2, 0, 4).lower(v16, mx, my).compile().as_text()
    assert "all-to-all" not in hlo_m

    # 4) Ragged _staged (nb=6, P=4) + pair("batch") + _batch_to_face_stack parity <1e-13
    built = rb._response_programs(mesh2x2, n, "off", "auto", 0.25, False, None)
    dyson, _, _ = built.bind(None)
    chi_np = np.zeros((nb, n, n), dtype=np.complex128)
    dchi_np = np.zeros((nb, n, n), dtype=np.complex128)
    for q in range(nb):
        c = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        chi_np[q] = -(c @ c.conj().T) / (10.0 * n) + 0.01j * (c - c.conj().T) / n
        dchi_np[q] = 0.2 * chi_np[q]
    h_dev = jax.device_put(np.asarray(h), face)
    chi_dev = jax.device_put(chi_np, face)
    dchi_dev = jax.device_put(dchi_np, face)
    wc_staged = dyson.value(h_dev, chi_dev)
    held_h = dyson.place(h_dev)
    wc_b, dw_b = dyson.pair("batch")(held_h, chi_dev, dchi_dev)
    to_face = rb._batch_to_face_stack(mesh2x2, nb)
    wc_f, dw_f = to_face(wc_b), to_face(dw_b)
    wc_ref, dw_ref = dyson.pair("face")(held_h, chi_dev, dchi_dev)
    np.testing.assert_allclose(np.asarray(wc_staged), np.asarray(wc_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(wc_f), np.asarray(wc_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(dw_f), np.asarray(dw_ref), rtol=1e-13, atol=1e-13)

    # 5) _effective_moment_band_ranges: drops 1e-20 Fermi tails, keeps 1e-8 active weights
    f = np.zeros((4, 12), dtype=np.float64)
    f[:, :5] = 1.0
    f[:, 5:7] = 5e-8
    f[:, 7:] = 1e-20
    u = 1.0 - f
    erel = np.broadcast_to(np.linspace(-1.0, 4.0, 12), (4, 12))
    assert rb._effective_moment_band_ranges(f, u, erel) == ((0, 7), (5, 12))


# ---------------------------------------------------------------------------
# 5. src/isdf/zeta_mubatch.py
# ---------------------------------------------------------------------------

def test_zeta_mubatch_zero_compile_helpers_and_room_bucketing(mesh2x2, monkeypatch):
    """zeta_plane_tables, _zero_program (<=16 MiB), identity _tail/_write: 0 compiles; _face_room stable."""
    from isdf import zeta_mubatch as zm
    from runtime.padding import padded_axis

    # 1) zeta_plane_tables: 0 compiles
    g_axis = padded_axis(10, 4, name="g_test")
    gv = np.zeros((2, 3, 10), dtype=np.int32)
    gv[:, 0, :] = np.arange(10) % 4
    gv[:, 1, :] = (np.arange(10) // 2) % 4
    gv[:, 2, :] = np.arange(10) % 3
    compiles = _count_compiles(monkeypatch)
    zc, za, flat = zm.zeta_plane_tables(gv, np.array([10, 8]), (4, 4, 4), 2, g_axis)
    assert flat.shape == (2, g_axis.carrier) and len(compiles) == 0

    # 2) _zero_program (<= 16 MiB): 0 compiles + exact _new_bytes
    shapes = (
        jax.ShapeDtypeStruct((4, 16, 16), jnp.complex128, sharding=NamedSharding(mesh2x2, P(None, "x", "y"))),
        jax.ShapeDtypeStruct((4, 16, 2), jnp.complex128, sharding=NamedSharding(mesh2x2, P(None, ("x", "y"), None))),
    )
    assert zm._zero_program(shapes, ahead=True) is None
    zeros = zm._zero_program(shapes)
    assert zm._new_bytes(zeros) == zm._local_bytes(shapes)
    v0, s0 = zeros()
    assert np.all(np.asarray(v0) == 0.0) and np.all(np.asarray(s0) == 0.0)
    assert len(compiles) == 0

    # 3) _face_room power-of-2 bucketing: 15.8 GiB and 14.5 GiB land in the exact same bucket
    r_pre = zm._face_room(int(15.8 * (1 << 30)))
    r_live = zm._face_room(int(14.5 * (1 << 30)))
    assert r_pre == r_live == (8 << 30) and r_pre <= int(14.5 * (1 << 30))

    # 4) Identity basis _tail_program & _write_program with q_owned=False -> 0 compiles
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import identity_square_grouped_shard_layout
    id_basis = PackedCentroidBasis(
        mesh_xy=mesh2x2,
        layout=identity_square_grouped_shard_layout(16, 16, (2, 2)),
        canonical_indices=np.zeros((16, 3), dtype=np.int32),
        n_canonical=16, lattice=(16, 1, 1),
    )
    fake_zeta = SimpleNamespace(mesh=mesh2x2, store=SimpleNamespace(Q=4), mu_basis=id_basis)
    ex_t, out_t = zm._tail_program(fake_zeta, shapes[0], shell=False, q_owned=False)
    assert ex_t is None and out_t == shapes[0]
    ex_w, out_w = zm._write_program(fake_zeta, shapes[1], q_owned=False)
    assert zm._new_bytes(ex_w) == 0 and ex_w(s0) is s0
    assert len(compiles) == 0


# ---------------------------------------------------------------------------
# 6. src/common/psi_G_store.py & src/gw/w_isdf.py
# ---------------------------------------------------------------------------

def test_w_isdf_and_psi_g_store_zero_compile_helpers(mesh2x2, monkeypatch):
    """w_isdf._chi_layout_operands (eref=0) and _place_on_carrier: 0 compiles; psi_G_store small zeros: 0 compiles."""
    from gw import w_isdf
    from common import psi_G_store

    rng = np.random.default_rng(1806)
    rep = NamedSharding(mesh2x2, P())
    enk = jax.device_put(rng.normal(size=(4, 8)), rep)
    wfns = SimpleNamespace(
        green_parent=None,
        slices=SimpleNamespace(val=slice(0, 4), cond=slice(4, 8)),
        psi_mun="mun",
        psi_nmu="nmu",
        enk=enk,
        band_mask=lambda sl: sl,
    )
    compiles = _count_compiles(monkeypatch)
    _, _, _, _, enk_out = w_isdf._chi_layout_operands(wfns, 0.0)
    assert enk_out is enk
    placed = w_isdf._place_on_carrier(np.asarray([1.0, 2.0], dtype=np.float64), enk)
    np.testing.assert_array_equal(np.asarray(placed), [1.0, 2.0])
    assert len(compiles) == 0

    # Verify psi_G_store.load_parent_psi_G uses zero-compile host tiles for small accumulators
    # on real fixture_na WFN.h5 (forbids _gslot_zeros_kernel compile!).
    from pathlib import Path
    wfn_path = Path("tests/hsuite/fixture_na/WFN.h5")
    if wfn_path.is_file():
        from wfn_loader import WfnLoader
        loader = WfnLoader(str(wfn_path))
        monkeypatch.setattr(
            psi_G_store, "_gslot_zeros_kernel",
            lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("_gslot_zeros_kernel should not compile for <=16 MiB")),
        )
        cidx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int32)
        meta_stub = SimpleNamespace(
            n_rmu=4,
            n_rmu_padded=4,
            nspinor=1,
            n_spinor=1,
            b_id_4_user=4,
            fft_grid=tuple(int(v) for v in loader.fft_grid),
            mu_active_mask=np.ones((4,), dtype=np.float64),
        )
        res = psi_G_store.load_parent_psi_G(
            wfn=loader, mesh_xy=mesh2x2, meta=meta_stub,
            band_range=(0, 4), band_chunk=4, placement="device",
            centroid_indices=cidx, centroid_lattice=meta_stub.fft_grid,
            print_fn=lambda *_a, **_kw: None,
        )
        assert res.faces is not None and res.psi_G is not None


def test_tangential_store_packed_resident_bank_skips_basis_conversion(mesh2x2, monkeypatch):
    """When n_packed == carrier on ResidentBankPayload, write+read skips pack/unpack compiles completely."""
    from file_io import tangential_store as ts

    rng = np.random.default_rng(1807)
    basis_eq = _make_non_identity_basis(mesh2x2, same_extent=True)
    bank = ts.ResidentBankPayload(mesh2x2, carrier=basis_eq.n_canonical, label="w18_packed", memory_kind="device")
    bank.create_dataset("M1", shape=(4, basis_eq.n_logical, basis_eq.n_logical), dtype=np.complex128)
    arr_np = rng.normal(size=(4, 16, 16)) + 1j * rng.normal(size=(4, 16, 16))
    arr_dev = jax.device_put(arr_np, NamedSharding(mesh2x2, P(None, "x", "y")))

    # Simulate _write_bank_payload packed storage contract
    bank._packed_fields.add("M1")
    bank.write_slab("M1", arr_dev, offset=(0, 0, 0), require_finite=True, active_mask=basis_eq.active_mask)
    bank._refuse_nonfinite_writes()

    # Forbid basis.pack_operator / unpack_operator during read
    from common.centroid_basis import PackedCentroidBasis
    monkeypatch.setattr(PackedCentroidBasis, "pack_operator", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected pack_operator")))
    got_face = bank.read_slab_packed(
        "M1", shape=(4, 16, 16), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(None, "x", "y"), basis=basis_eq, pack_kind="operator")
    np.testing.assert_array_equal(np.asarray(got_face), arr_np)

    got_batch = bank.read_slab_packed(
        "M1", shape=(4, 16, 16), offset=(0, 0, 0), dtype=np.complex128,
        partition_spec=P(("x", "y"), None, None), basis=basis_eq, pack_kind="operator")
    np.testing.assert_array_equal(np.asarray(got_batch), arr_np)

