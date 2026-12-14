"""Consolidated LORRAX test suite: ``tests/unit/test_unit_slab_io_and_restart.py``.

Covers: test_slab_io_cpu, test_slab_io_device_placement_cpu, test_slab_io_serial_commit_cpu, test_slab_io_write_capacity_cpu, test_slab_io_write_route_cpu, test_restart_band_metadata_cpu, test_settled_open_contract_cpu, test_settled_opens_cpu, test_published_artifacts_rank0_cpu, test_tmp_on_dvs_cpu, test_ringlift_distributed_close_cpu.
"""

# ==========================================================================
# Source: tests/test_slab_io_cpu.py
# ==========================================================================
import h5py
import numpy as np
import pytest

import runtime  # noqa: F401  (runtime before jax: the repo's bootstrap)
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _cpu_mesh():
    """An emulated 2x2 HOST mesh.  The serial tier refuses any other platform."""
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs 4 host CPU devices "
                    "(XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    mesh = Mesh(np.array(cpu[:4]).reshape(2, 2), ("x", "y"))
    platform = mesh.devices.flat[0].platform
    if platform != "cpu":
        pytest.skip(f"CPU only: SlabIO's serial tier refuses a {platform!r} mesh")
    return mesh


def _put(mesh, host, spec):
    return jax.device_put(host, NamedSharding(mesh, spec))


# ---- 1. round trip, clip, reuse-or-refuse --------------------------------------

def test_a_padded_block_clips_reads_back_and_a_dataset_that_exists_is_reused_or_refused(tmp_path):
    from file_io.slab_io import SlabIO
    mesh = _cpu_mesh()
    spec = P(None, "x", "y")
    path = str(tmp_path / "round_trip.h5")
    rng = np.random.default_rng(3)
    logical = rng.standard_normal((4, 5, 7)) + 1j * rng.standard_normal((4, 5, 7))
    # The dataset is (6, 5, 7); the block is padded to the mesh-divisible
    # (6, 6, 8) and filled with a sentinel, and starts at row 2: three dims
    # clip (4 rows fit, 5 of 6 columns, 7 of 8 planes).
    block = np.full((6, 6, 8), 77.0 + 77.0j)
    block[:4, :5, :7] = logical
    want = np.zeros((6, 5, 7), np.complex128)
    want[2:6] = logical

    with SlabIO(path, mode="w", mesh=mesh) as io:
        io.create_dataset("A", shape=(6, 5, 7), dtype=np.complex128,
                          attrs={"k_storage": "wedge"})
        io.write_slab("A", _put(mesh, block, spec), offset=(2, 0, 0))
        io.write_attr("omega_ev", np.float64(13.6))
        io.write_attr("grid", np.array([6, 6, 1], np.int32))
        io.stamp_dataset_attrs("omega_ev", {"units": "eV"})
    # Raw bytes, by h5py after the handle closed: the pad never reached the
    # file, rows 0-1 are untouched, and the deferred metadata landed.
    with h5py.File(path, "r") as f:
        assert f["A"].shape == (6, 5, 7)
        assert np.array_equal(f["A"][()], want)
        assert f["A"].attrs["k_storage"] == "wedge"
        assert f["omega_ev"][()] == 13.6 and f["omega_ev"].attrs["units"] == "eV"
        assert f["grid"][()].tolist() == [6, 6, 1]

    with SlabIO(path, mode="r", mesh=mesh) as io:
        # No shape: the dataset rounded UP to the mesh, zero past the dataset.
        full = io.read_slab("A", partition_spec=spec)
        assert full.shape == (6, 6, 8) and full.sharding.spec == spec
        pad = np.zeros((6, 6, 8), np.complex128)
        pad[:, :5, :7] = want
        assert np.array_equal(np.asarray(full), pad)
        # A window at an offset; the ragged-chunk override zeroes past valid_shape.
        win = io.read_slab("A", shape=(4, 6, 8), offset=(2, 0, 0), partition_spec=spec,
                           valid_shape=(4, 3, 7), as_numpy=True)
        assert isinstance(win, np.ndarray)
        assert np.array_equal(win[:, :3, :7], logical[:, :3, :7])
        assert not win[:, 3:].any() and not win[:, :, 7:].any()
        # An override that overruns the dataset refuses; it is never shrunk.
        with pytest.raises(ValueError, match="valid slab exceeds dataset extent"):
            io.read_slab("A", shape=(6, 6, 8), offset=(2, 0, 0), partition_spec=spec,
                         valid_shape=(6, 5, 7))
        # The scalar entry point: the dataset's own shape and value, dtype on request.
        scalar = io.read_small("omega_ev")
        assert scalar.shape == () and float(scalar) == 13.6
        grid = io.read_small("grid", dtype=np.int64)
        assert grid.dtype == np.int64 and grid.tolist() == [6, 6, 1]

    # Reuse or refuse.  The same shape and dtype reuse the dataset (and its
    # bytes); a different shape or dtype refuses, naming the clash.
    with SlabIO(path, mode="a", mesh=mesh) as io:
        io.create_dataset("A", shape=(6, 5, 7), dtype=np.complex128)
        with pytest.raises(ValueError, match="the dataset exists"):
            io.create_dataset("A", shape=(6, 5, 8), dtype=np.complex128)
        with pytest.raises(ValueError, match="the dataset exists"):
            io.create_dataset("A", shape=(6, 5, 7), dtype=np.float64)
        io.write_attr("omega_ev", np.float64(27.2))        # replaces the queued name
    # A padded write on a handle that never registered the existing dataset
    # would have to re-create it at the padded extent: it refuses instead.
    with pytest.raises(ValueError, match="the dataset exists"):
        with SlabIO(path, mode="a", mesh=mesh) as io:
            io.write_slab("A", _put(mesh, block, spec), offset=(2, 0, 0))
    with h5py.File(path, "r") as f:
        assert f["A"].shape == (6, 5, 7) and np.array_equal(f["A"][()], want)
        assert f["omega_ev"][()] == 27.2


# ---- 2. read_multi and read_slabs return what read_slab returns ----------------

NQ, FIELDS, ROWS = 5, 3, 6
BATCH = P(("x", "y"), None, None, None)
FACE = P(None, None, "x", "y")


def _ref(k, shape, dtype):
    n = int(np.prod(shape))
    x = (np.arange(n, dtype=np.float64) + 1000.0 * k).reshape(shape)
    if np.issubdtype(dtype, np.complexfloating):
        return (x + 1j * (0.5 - x)).astype(dtype)
    return x.astype(dtype)


_READ_SET = {                      # name -> (k, shape, dtype)
    "line_a": (0, (NQ, FIELDS, ROWS, 5), np.complex128),
    "line_b": (1, (NQ, FIELDS, ROWS, 7), np.complex128),
    "real_f64": (2, (NQ, FIELDS, ROWS, 4), np.float64),
    "index_i64": (3, (NQ, 2, 3, 4), np.int64),
    "empty": (4, (NQ, FIELDS, ROWS, 0), np.complex128),
}


def _expected(name, offset, shape, valid_shape, dtype=None):
    """The numpy oracle: the file window, clipped to the dataset and to
    ``valid_shape``, in a zero buffer of ``shape``."""
    k, dshape, fdtype = _READ_SET[name]
    full = _ref(k, dshape, fdtype)
    out = np.zeros(shape, np.dtype(dtype or fdtype))
    take = tuple(max(0, min(v, d - o)) for v, o, d in zip(valid_shape, offset, dshape))
    src = tuple(slice(o, o + t) for o, t in zip(offset, take))
    dst = tuple(slice(0, t) for t in take)
    out[dst] = full[src]
    return out


def _same(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and a.sharding == b.sharding
            and np.array_equal(np.asarray(a), np.asarray(b)))


def test_read_multi_and_read_slabs_return_what_read_slab_returns(tmp_path):
    from file_io.slab_io import SlabIO
    mesh = _cpu_mesh()
    path = str(tmp_path / "reads.h5")
    with h5py.File(path, "w") as f:
        for name, (k, shape, dtype) in _READ_SET.items():
            f[name] = _ref(k, shape, dtype)

    def requests(spec, names, q0, count):
        out = []
        for name in names:
            fields, rows, width = _READ_SET[name][1][1:]
            if spec == BATCH:
                shape = (count, fields, rows, width)
            else:      # face layout: rows and width padded to the mesh
                shape = (count, fields, -(-rows // 2) * 2, -(-width // 2) * 2)
            out.append(dict(name=name, shape=shape, offset=(q0, 0, 0, 0),
                            valid_shape=(count, fields, rows, width)))
        return out

    with SlabIO(path, mode="r", mesh=mesh) as io:
        cases = [("batch", BATCH, ["line_a", "line_b"], 0, 4),
                 ("batch_last_rows", BATCH, ["line_a", "line_b"], 1, 4),
                 ("face_ragged", FACE, ["line_a", "line_b", "line_a"], 1, 3),
                 ("mixed_dtype", FACE, ["line_b", "real_f64", "index_i64"], 2, 3)]
        for case, spec, names, q0, count in cases:
            reqs = requests(spec, names, q0, count)
            multi = io.read_multi(reqs, partition_spec=spec)
            single = [io.read_slab(r["name"], shape=r["shape"], offset=r["offset"],
                                   valid_shape=r["valid_shape"], partition_spec=spec)
                      for r in reqs]
            assert len(multi) == len(reqs), case
            for m, s, r in zip(multi, single, reqs):
                assert _same(m, s), case
                assert np.array_equal(np.asarray(m), _expected(
                    r["name"], r["offset"], r["shape"], r["valid_shape"])), case
        # With no valid_shape the window clips to the dataset: rows 3..6 of 5.
        r = dict(name="line_a", shape=(4, FIELDS, ROWS, 5), offset=(3, 0, 0, 0))
        clipped, = io.read_multi([r], partition_spec=BATCH)
        assert _same(clipped, io.read_slab(r["name"], shape=r["shape"], offset=r["offset"],
                                           partition_spec=BATCH))
        assert not np.asarray(clipped)[2:].any() and np.asarray(clipped)[:2].any()
        # A requested dtype is honoured by both routes alike.
        r = dict(name="real_f64", shape=(4, FIELDS, ROWS, 4), offset=(0, 0, 0, 0),
                 dtype=np.float32)
        conv, = io.read_multi([r], partition_spec=BATCH)
        assert conv.dtype == np.float32 and _same(conv, io.read_slab(
            "real_f64", shape=r["shape"], offset=r["offset"], dtype=np.float32,
            partition_spec=BATCH))

        # A zero-size slab is an empty array beside a real one, not an error.
        real = requests(BATCH, ["line_a"], 0, 4)[0]
        zero = dict(name="empty", shape=(4, FIELDS, ROWS, 0), offset=(0, 0, 0, 0),
                    valid_shape=(4, FIELDS, ROWS, 0))
        a, z = io.read_multi([real, zero], partition_spec=BATCH)
        assert z.shape == (4, FIELDS, ROWS, 0) and z.dtype == np.complex128
        assert _same(z, io.read_slab("empty", shape=zero["shape"], offset=zero["offset"],
                                     valid_shape=zero["valid_shape"], partition_spec=BATCH))
        assert np.array_equal(np.asarray(a), _expected(
            "line_a", real["offset"], real["shape"], real["valid_shape"]))

        # read_slabs: n windows of one slab shape, the window axis before the
        # fields.  The second window is ragged (one field of two is real).
        windows = [((0, 0, 0, 0), (4, 2, ROWS, 4)), ((0, 2, 0, 0), (4, 1, ROWS, 4))]
        shape = (4, 2, ROWS, 4)
        packed = io.read_slabs("real_f64", shape=shape, offsets=[w[0] for w in windows],
                               valid_shapes=[w[1] for w in windows], partition_spec=BATCH,
                               window_axis=1)
        assert packed.shape == (4, 2, 2, ROWS, 4)
        assert packed.sharding.spec == P(("x", "y"), None, None, None, None)
        per_window = [io.read_slab("real_f64", shape=shape, offset=o, valid_shape=v,
                                   partition_spec=BATCH) for o, v in windows]
        got = np.asarray(packed)
        for w, (o, v) in enumerate(windows):
            assert np.array_equal(got[:, w], np.asarray(per_window[w]))
            assert np.array_equal(got[:, w], _expected("real_f64", o, shape, v))
        assert not got[:, 1, 1].any() and got[:, 1, 0].any()
        # The two tables describe one list of windows: a length mismatch refuses.
        with pytest.raises(ValueError, match="different window counts"):
            io.read_slabs("real_f64", shape=shape, offsets=[windows[0][0]],
                          valid_shapes=[w[1] for w in windows], partition_spec=BATCH,
                          window_axis=1)


# ---- 3. write_slab(require_finite=True) ----------------------------------------

# ---- 4. the shared-directory nonce, two real processes -------------------------

# ---- 5. the platform key and the library legs ----------------------------------

# ---- 6. the per-rank streamed tier ---------------------------------------------

# ---- 7. open_h5_settled --------------------------------------------------------


# ==========================================================================
# Source: tests/test_slab_io_device_placement_cpu.py
# ==========================================================================
import numpy as np
import pytest

import runtime  # noqa: F401
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def test_foreign_or_single_device_write_placement_stays_on_device(monkeypatch):
    from file_io import _slab_io_ffi as io
    devices = jax.devices('cpu')
    if len(devices) < 4:
        pytest.skip('requires four virtual CPU devices')
    source = Mesh(np.asarray(devices[:4]).reshape(2, 2), ('a', 'b'))
    target = Mesh(np.asarray(devices[:4]).reshape(2, 2), ('x', 'y'))
    # Complex64 also checks that placement never silently canonicalizes to
    # double precision; this is transport, not a numerical conversion.
    want = (np.arange(32).reshape(4, 8)*(1+.25j)).astype(np.complex64)
    arrays = (
        jax.device_put(want, devices[0]),
        jax.device_put(want, NamedSharding(source, P())),
        jax.device_put(want, NamedSharding(source, P('a', 'b'))),
    )
    original = np.asarray

    def host_copy(*args, **kwargs):
        raise AssertionError('SlabIO device operand copied to host')

    def no_device_array(value, *args, **kwargs):
        if isinstance(value, jax.Array):
            host_copy()
        return original(value, *args, **kwargs)

    with monkeypatch.context() as guard:
        import common.collectives as _coll
        guard.setattr(_coll, 'gather_to_host', host_copy)
        guard.setattr(np, 'asarray', no_device_array)
        placed = [io._onto_handle_mesh(a, target, 'A') for a in arrays]
        jax.block_until_ready(placed)
    for before, after in zip(arrays, placed):
        assert after.sharding.is_equivalent_to(NamedSharding(target, P()), 2)
        assert after.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(after), want)
        np.testing.assert_array_equal(np.asarray(before), want)


# ==========================================================================
# Source: tests/test_slab_io_serial_commit_cpu.py
# ==========================================================================
import h5py
import numpy as np
import pytest

import runtime  # noqa: F401
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from file_io.commit_state import read_commit_state, set_commit_state
from file_io.slab_io import SlabIO


def _mesh():
    devices = jax.devices('cpu')
    if len(devices) < 4 or jax.process_count() != 1:
        pytest.skip('requires four emulated CPU devices in one process')
    return Mesh(np.asarray(devices[:4]).reshape(2, 2), ('x', 'y'))


def test_serial_commit_follows_data_and_deferred_group_metadata(tmp_path):
    path, mesh = str(tmp_path / 'transaction.h5'), _mesh()
    io = SlabIO(path, mesh=mesh, mode='w')
    assert io._backend._h5['lorrax_io_committed'][0] == 0
    io.create_dataset('W0_lr/Ft', shape=(2, 3), dtype=np.complex128)
    io.write_attr('W0_lr/P', np.eye(2))
    io.stamp_dataset_attrs('W0_lr', {'role': 'channels'})
    io.close()
    assert read_commit_state(path) == 1
    with h5py.File(path, 'r') as h5:
        assert h5['W0_lr'].attrs['role'] == 'channels'
        np.testing.assert_array_equal(h5['W0_lr/P'][()], np.eye(2))
    # An append invalidates even without any queued metadata, and must still
    # publish success. This was missing in the serial tier.
    with SlabIO(path, mesh=mesh, mode='a') as io:
        assert io._backend._h5['lorrax_io_committed'][0] == 0
    assert read_commit_state(path) == 1
    before = open(path, 'rb').read()
    with SlabIO(path, mesh=mesh, mode='r') as io:
        assert io.read_small('W0_lr/P').shape == (2, 2)
    assert open(path, 'rb').read() == before


def test_serial_authenticates_receipts_but_accepts_legacy_files(tmp_path):
    path, mesh = str(tmp_path / 'legacy.h5'), _mesh()
    with h5py.File(path, 'w') as h5:
        h5['old'] = [3]
    with SlabIO(path, mesh=mesh, mode='r'):
        pass
    assert read_commit_state(path) is None
    with SlabIO(path, mesh=mesh, mode='a'):
        pass
    assert read_commit_state(path) == 1
    with h5py.File(path, 'a') as h5:
        set_commit_state(h5, False)
    for mode in ('r', 'a'):
        with pytest.raises(ValueError, match='GATE io_global_commit'):
            SlabIO(path, mesh=mesh, mode=mode)
    # Failed opens release their owner claim and file handle.
    with h5py.File(path, 'a') as h5:
        set_commit_state(h5, True)
    with pytest.raises(RuntimeError, match="mode='r' acquired deferred"):
        with SlabIO(path, mesh=mesh, mode='r') as io:
            io.write_attr('forbidden', np.int32(7))
    with h5py.File(path, 'r') as h5:
        assert 'forbidden' not in h5
    assert read_commit_state(path) == 1


def test_serial_body_or_metadata_failure_never_commits_on_second_close(tmp_path):
    mesh = _mesh()
    path = str(tmp_path / 'body.h5')
    with pytest.raises(RuntimeError, match='body failed'):
        with SlabIO(path, mesh=mesh, mode='w') as io:
            io.write_attr('not_published', np.int32(1))
            raise RuntimeError('body failed')
    io.close()
    assert read_commit_state(path) == 0
    with h5py.File(path, 'r') as h5:
        assert 'not_published' not in h5
    path = str(tmp_path / 'metadata.h5')
    io = SlabIO(path, mesh=mesh, mode='w')
    io.write_attr('partial', np.int32(2))
    io.stamp_dataset_attrs('missing', {'must_fail': True})
    with pytest.raises(RuntimeError, match='GATE io_global_commit:.*missing'):
        io.close()
    io.close()
    assert read_commit_state(path) == 0
    with pytest.raises(ValueError, match='GATE io_global_commit'):
        SlabIO(path, mesh=mesh, mode='r')


def test_metadata_materialization_failure_precedes_publication(tmp_path, monkeypatch):
    from file_io import _slab_io_ffi as transport
    path, mesh = str(tmp_path/'materialize.h5'), _mesh()
    io = SlabIO(path, mesh=mesh, mode='w')
    io.write_attr('must_not_land', np.int32(3))
    io.stamp_dataset_attrs('missing', {'unmaterializable': object()})

    def failed_materialization(_value):
        raise TypeError('injected metadata materialization failure')

    with monkeypatch.context() as guard:
        guard.setattr(transport, '_host_attr_value', failed_materialization)
        with pytest.raises(RuntimeError, match='metadata materialization failure'):
            io.close()
    io.close()
    assert io._backend._owner_token is None
    assert read_commit_state(path) == 0
    with h5py.File(path, 'r') as h5:
        assert 'must_not_land' not in h5
    # Failed publication does not leave a live owner or poison another file.
    with SlabIO(str(tmp_path/'independent.h5'), mesh=mesh, mode='w'):
        pass
    assert read_commit_state(tmp_path/'independent.h5') == 1


def test_serial_data_close_failure_leaves_receipt_incomplete(tmp_path):
    path, mesh = str(tmp_path / 'close.h5'), _mesh()
    io = SlabIO(path, mesh=mesh, mode='w')
    actual = io._backend._h5

    class FailedClose:
        def close(self):
            actual.close()
            raise OSError('injected H5Fclose failure')

    io._backend._h5 = FailedClose()
    with pytest.raises(OSError, match='H5Fclose'):
        io.close()
    io.close()
    assert io._backend._owner_token is None
    assert read_commit_state(path) == 0


def test_serial_partial_write_error_stays_failed_when_caught_in_body(tmp_path):
    path, mesh = str(tmp_path / 'partial.h5'), _mesh()
    io = SlabIO(path, mesh=mesh, mode='w')
    data = jax.device_put(np.ones((4, 4)), NamedSharding(mesh, P('x', 'y')))
    io.create_dataset('A', shape=data.shape, dtype=data.dtype)
    actual, writes = io._backend._write_block, []

    def fail_second(*args):
        writes.append(1)
        if len(writes) == 2:
            raise OSError('injected second shard failure')
        return actual(*args)

    io._backend._write_block = fail_second
    with pytest.raises(OSError, match='second shard'):
        with io:
            with pytest.raises(OSError, match='second shard'):
                io.write_slab('A', data)
    assert len(writes) == 2
    assert read_commit_state(path) == 0
    with h5py.File(path, 'r') as h5:
        assert 0 < np.count_nonzero(h5['A'][()]) < data.size


# ==========================================================================
# Source: tests/test_slab_io_write_capacity_cpu.py
# ==========================================================================
import threading
from types import SimpleNamespace
import weakref

import pytest


def test_blocked_collective_lane_capacity_matches_live_inputs():
    from file_io._slab_io_ffi import _CollectiveLane, _FfiBackend
    from file_io._slab_io_serial import _SerialBackend
    lane = _CollectiveLane()
    slot = SimpleNamespace(_run=lambda task: task)
    worker_started, release_worker = threading.Event(), threading.Event()
    producer_started, producer_done = threading.Event(), threading.Event()
    refs = []

    class Input:
        pass

    def submit(block=False):
        value = Input()
        refs.append(weakref.ref(value))
        def task(value=value):
            if block:
                worker_started.set()
                assert release_worker.wait(5)
        lane.submit(slot, task)

    def producer():
        producer_started.set()
        submit()
        producer_done.set()

    try:
        submit(True)
        assert worker_started.wait(2)
        for _ in range(lane.queued_write_inputs):
            submit()
        expected = _FfiBackend.__new__(_FfiBackend).retained_previous_write_inputs
        assert sum(r() is not None for r in refs) == expected
        thread = threading.Thread(target=producer)
        thread.start()
        assert producer_started.wait(2)
        # The worker is deliberately stopped; queue.put must apply backpressure.
        assert not producer_done.wait(.05)
        assert sum(r() is not None for r in refs) == expected + 1
        release_worker.set()
        thread.join(3)
        assert not thread.is_alive() and producer_done.is_set()
        lane._worker().drain()
        assert not any(r() is not None for r in refs)
        assert _SerialBackend.__new__(_SerialBackend).retained_previous_write_inputs == 0
    finally:
        release_worker.set()
        lane._worker().close()


def test_finalize_price_includes_writer_queue_and_current_producer():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from file_io._slab_io_ffi import _FfiBackend
    from isdf import zeta_mubatch as owner
    jax.config.update('jax_enable_x64', True)
    mesh = Mesh(np.array(jax.devices('cpu')[:1]).reshape(1, 1), ('x', 'y'))
    shape = jax.ShapeDtypeStruct((1, 8, 8), jnp.complex128,
                               sharding=NamedSharding(mesh, P(None, ('x', 'y'), None)))
    program = jax.jit(lambda x: x).lower(shape).compile()
    io = SimpleNamespace(
        retained_previous_write_inputs=_FfiBackend.__new__(_FfiBackend).retained_previous_write_inputs,
        write_device_scratch=lambda _name, _shape: 0)
    tile = owner._local_bytes(shape)
    peak = owner._single_pass_peak(tile, 0, 0, 0, (program, shape), io)
    assert peak >= (io.retained_previous_write_inputs + 1) * tile


# ==========================================================================
# Source: tests/test_slab_io_write_route_cpu.py
# ==========================================================================
import numpy as np
import pytest

import runtime  # noqa: F401  (runtime before jax: the repo's bootstrap)
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

ZETA_SPEC = P(None, ("x", "y"), None)


def _cpu_mesh__slab_io_write_route():
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs 4 host CPU devices "
                    "(XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(cpu[:4]).reshape(2, 2), ("x", "y"))


def _tile(mesh, shape):
    return jax.ShapeDtypeStruct(shape, jnp.complex128,
                                sharding=NamedSharding(mesh, ZETA_SPEC))


def test_small_zeta_tile_takes_the_piece_route_and_a_large_one_goes_as_is():
    from file_io._slab_io_ffi import _write_route
    mesh = _cpu_mesh__slab_io_write_route()
    # Q = 8, μ = 144, one G tile of 320: 36·320·16 B = 184 kB per rank < 1 MiB.
    assert _write_route((8, 144, 320), (8, 144, 320), ZETA_SPEC, 16, mesh,
                        (8, 144, 320)) == (0, 8, 1)
    # μ = 512, G = 640: 128·640·16 B = 1.31 MB per rank.
    assert _write_route((8, 512, 640), (8, 512, 640), ZETA_SPEC, 16, mesh,
                        (8, 512, 640)) == "as-is"


def test_piece_route_is_priced_from_the_exchange_it_runs():
    from file_io._slab_io_ffi import _file_order_piece_bytes, _write_route
    mesh = _cpu_mesh__slab_io_write_route()
    shape = (8, 144, 320)
    value = _tile(mesh, shape)
    plan = _write_route(shape, shape, ZETA_SPEC, 16, mesh, shape)
    seen = []
    peak = _file_order_piece_bytes(value, shape, plan, mesh,
                                   lambda piece: seen.append(piece) or 0)
    local = 16 * shape[0] * (shape[1] // 4) * shape[2]
    piece_local = 16 * (8 // 4) * shape[1] * shape[2]
    assert [tuple(s.shape) for s in seen] == [(8, 144, 320)]
    assert seen[0].sharding.spec == P(("x", "y"), None, None)
    assert piece_local <= peak <= 4 * max(local, piece_local)


# ==========================================================================
# Source: tests/test_restart_band_metadata_cpu.py
# ==========================================================================
import h5py
import numpy as np
import pytest

from file_io.restart_bundle import read_metadata
from file_io.tagged_arrays import (
    BAND_WINDOW_SCHEMA_VERSION, RESTART_LOGICAL_SHAPE_ATTR,
    RESTART_CARRIER_SHAPE_ATTR, RESTART_PADDED_AXES_ATTR,
)


def _bundle(path, *, logical=5, carrier=8, disk=None, parents=1,
            mu=7, offset=10, paired=True, receipts=True, energy_disk=None,
            transverse=False):
    disk = logical if disk is None else disk
    energy_disk = disk if energy_disk is None else energy_disk
    window = np.array([offset+min(i, logical) for i in range(4)]
                      + [offset+logical], dtype=np.int64)
    with h5py.File(path, 'w') as f:
        f['lorrax_io_committed'] = np.array([1], np.uint8)
        f['band_window_schema'] = BAND_WINDOW_SCHEMA_VERSION
        f['band_window'] = window
        f['band_window_split'] = np.array([window[-1], window[-1]])
        if paired:
            f['band_window_carrier'] = np.r_[window[:4], offset+carrier]
        f['n_rmu_logical'] = mu
        f['kgrid'] = [max(1, parents), 1, 1]
        f['psi_parent_k_rows'] = np.arange(parents)
        f.create_dataset('enk_full', shape=(max(1, parents), energy_disk), dtype='f8')
        for suffix, width in (('', mu), ('_transverse', 3)):
            if suffix and not transverse:
                continue
            f.create_dataset('psi_parent_y'+suffix,
                             shape=(parents, disk, 2, width), dtype='c16')
            f.create_dataset('psi_parent_y'+suffix+'_mun' if suffix else 'psi_parent_y_mun',
                             shape=(parents, 2, width, disk), dtype='c16')
        if receipts:
            for name in ('psi_parent_y', 'psi_parent_y_mun', 'enk_full',
                         'psi_parent_y_transverse', 'psi_parent_y_transverse_mun'):
                if name not in f:
                    continue
                ds = f[name]
                axis = 3 if name.endswith('_mun') else 1
                physical = list(ds.shape); physical[axis] = carrier
                ds.attrs[RESTART_LOGICAL_SHAPE_ATTR] = ds.shape
                ds.attrs[RESTART_CARRIER_SHAPE_ATTR] = physical
                ds.attrs[RESTART_PADDED_AXES_ATTR] = [[axis, logical, carrier, 4]]
    return path


def _watch_psi(monkeypatch, *, forbid=False):
    original = h5py.Dataset.__getitem__
    reads = []
    def read(ds, key):
        if ds.name.rsplit('/', 1)[-1].startswith('psi_parent_y'):
            if forbid:
                raise AssertionError('metadata must not read modern wavefunction values')
            assert ds.name == '/psi_parent_y'
            assert isinstance(key, tuple) and len(key) == 4
            assert key[0] == 0 and isinstance(key[1], int) and isinstance(key[2], int)
            assert isinstance(key[3], slice)
            value = original(ds, key)
            assert value.nbytes <= 1 << 20
            reads.append((key, value.nbytes))
            return value
        return original(ds, key)
    monkeypatch.setattr(h5py.Dataset, '__getitem__', read)
    return reads


def test_modern_metadata_never_reads_multigigabyte_parent_or_dense_family(monkeypatch, tmp_path):
    # Sparse HDF5 creation allocates no six-GB wavefunction payload. Reading
    # any of it fails the test, so the old psi_parent_y[0] scan cannot pass.
    large = _bundle(tmp_path/'large.h5', logical=20000, carrier=20000,
                    mu=10000, offset=0, receipts=False, transverse=True)
    reads = _watch_psi(monkeypatch, forbid=True)
    result = read_metadata(large)
    assert result['logical_band_count'] == 20000 and not reads
    assert result['energies'].shape == (1, 20000)
    assert result['family_shapes']['charge'] == (1, 20000, 2, 10000)
    assert result['family_shapes']['current'] == (1, 20000, 2, 3)


@pytest.mark.parametrize('disk,receipts', [(5, True), (8, False)])
def test_declared_logical_prefix_wins_over_zero_amplitudes_and_producer_padding(monkeypatch, tmp_path, disk, receipts):
    path = _bundle(tmp_path/'padded.h5', disk=disk, receipts=receipts, transverse=True)
    _watch_psi(monkeypatch, forbid=True)
    result = read_metadata(path)
    # b0=10: b4=15 is an absolute edge, not a count. Every psi is all zero.
    assert result['logical_band_count'] == 5
    assert result['band_window'].tolist() == [10, 11, 12, 13, 15]
    assert result['energies'].shape[1] == disk
    assert result['family_shapes']['charge'][1] == disk


def test_authenticated_empty_window_needs_no_first_parent_row(monkeypatch, tmp_path):
    path = _bundle(tmp_path/'empty.h5', logical=0, carrier=0,
                   parents=0, receipts=False)
    _watch_psi(monkeypatch, forbid=True)
    result = read_metadata(path)
    assert result['logical_band_count'] == 0
    assert result['energies'].shape == (1, 0)
    assert result['parent_k_rows'].size == 0


def test_appended_faces_keep_their_own_producer_padding(monkeypatch, tmp_path):
    path = _bundle(tmp_path/'portable.h5')
    with h5py.File(path, 'a') as f:
        # Original producer rounded five bands to eight. A later append on
        # a smaller mesh rounds the same logical disk faces to six instead;
        # energies and the original window still carry their old receipts.
        for name, axis in (('psi_parent_y', 1), ('psi_parent_y_mun', 3)):
            ds = f[name]
            physical = list(ds.shape); physical[axis] = 6
            ds.attrs[RESTART_CARRIER_SHAPE_ATTR] = physical
            ds.attrs[RESTART_PADDED_AXES_ATTR] = [[axis, 5, 6, 2]]
    _watch_psi(monkeypatch, forbid=True)
    assert read_metadata(path)['logical_band_count'] == 5


def test_older_retained_append_uses_authenticated_dataset_carrier(monkeypatch, tmp_path):
    path = _bundle(tmp_path/'retained_portable.h5')
    with h5py.File(path, 'a') as f:
        # Before logical-band disk trimming, append could retain another
        # mesh's band carrier while the original global window stayed put.
        # Those shape receipts describe storage and authenticate mu padding;
        # they do not declare the six stored bands to be six physical bands.
        for name, shape, mu_axis, band_axis in (
                ('psi_parent_y', (1, 6, 2, 7), 3, 1),
                ('psi_parent_y_mun', (1, 2, 7, 6), 2, 3)):
            del f[name]
            ds = f.create_dataset(name, shape=shape, dtype='c16')
            producer = list(shape); producer[mu_axis] = 8
            ds.attrs[RESTART_LOGICAL_SHAPE_ATTR] = shape
            ds.attrs[RESTART_CARRIER_SHAPE_ATTR] = producer
            ds.attrs[RESTART_PADDED_AXES_ATTR] = [[mu_axis, 7, 8, 2]]
        f['psi_parent_y'][0, 4, 0, 0] = 1
        f['psi_parent_y_mun'][0, 0, 0, 4] = 1
    _watch_psi(monkeypatch, forbid=True)
    assert read_metadata(path)['logical_band_count'] == 5


def test_legacy_last_populated_band_and_all_zero_fallback_are_bounded(monkeypatch, tmp_path):
    path = _bundle(tmp_path/'legacy.h5', paired=False, receipts=False,
                   logical=8, carrier=8, disk=8, parents=2, mu=131073)
    with h5py.File(path, 'a') as f:
        # Only the last centroid of one spinor in parent zero is populated.
        # Another parent's higher band must not change the historic answer.
        f['psi_parent_y'][0, 4, 1, -1] = 2j
        f['psi_parent_y'][1, 7, 0, 0] = 1
    reads = _watch_psi(monkeypatch)
    result = read_metadata(path)
    assert result['logical_band_count'] == 5
    assert reads and max(size for _, size in reads) <= 1 << 20
    # A nonfinite physical entry had counted as populated on the old route.
    with h5py.File(path, 'a') as f:
        f['psi_parent_y'][0, 7, 0, 0] = np.nan
    assert read_metadata(path)['logical_band_count'] == 8
    zero = _bundle(tmp_path/'legacy_zero.h5', paired=False, receipts=False,
                   logical=3, carrier=4, disk=4, energy_disk=6)
    assert read_metadata(zero)['logical_band_count'] == 6
    no_parent = _bundle(tmp_path/'legacy_no_parent.h5', paired=False, receipts=False,
                        logical=0, carrier=0, parents=0)
    with pytest.raises(ValueError, match='Legacy restart band metadata requires a parent'):
        read_metadata(no_parent)


@pytest.mark.parametrize('fault', ['fractional', 'reversed', 'carrier', 'psi_extent',
                                 'energy_extent', 'shape_receipt', 'partial_receipt',
                                 'band_axis', 'short_carrier', 'transverse'])
def test_torn_logical_and_storage_receipts_refuse_without_wavefunction_reads(monkeypatch, tmp_path, fault):
    path = _bundle(tmp_path/'bad.h5', transverse=True)
    with h5py.File(path, 'a') as f:
        if fault == 'fractional':
            del f['band_window']
            f['band_window'] = np.array([10., 11., 12., 13., 15.5])
        elif fault == 'reversed':
            f['band_window'][1] = 9
        elif fault == 'carrier':
            f['band_window_carrier'][1] = 12
        elif fault in ('psi_extent', 'energy_extent', 'transverse'):
            name = {'psi_extent': 'psi_parent_y', 'energy_extent': 'enk_full',
                    'transverse': 'psi_parent_y_transverse'}[fault]
            shape = list(f[name].shape); shape[1] = 6
            del f[name]
            f.create_dataset(name, shape=shape, dtype='f8' if name == 'enk_full' else 'c16')
        elif fault == 'shape_receipt':
            f['psi_parent_y'].attrs[RESTART_LOGICAL_SHAPE_ATTR] = [1, 4, 2, 7]
        elif fault == 'partial_receipt':
            del f['psi_parent_y'].attrs[RESTART_LOGICAL_SHAPE_ATTR]
        elif fault == 'short_carrier':
            del f['psi_parent_y']
            ds = f.create_dataset('psi_parent_y', shape=(1, 4, 2, 7), dtype='c16')
            ds.attrs[RESTART_LOGICAL_SHAPE_ATTR] = ds.shape
            ds.attrs[RESTART_CARRIER_SHAPE_ATTR] = ds.shape
        else:
            # Self-consistent dataset receipt that contradicts the physical
            # window: declaring eight real bands cannot turn its pad into ψ.
            del f['psi_parent_y']
            ds = f.create_dataset('psi_parent_y', shape=(1, 8, 2, 7), dtype='c16')
            ds.attrs[RESTART_LOGICAL_SHAPE_ATTR] = ds.shape
            ds.attrs[RESTART_CARRIER_SHAPE_ATTR] = ds.shape
            ds.attrs[RESTART_PADDED_AXES_ATTR] = [[1, 8, 8, 4]]
    _watch_psi(monkeypatch, forbid=True)
    with pytest.raises(ValueError, match='band-window|band receipts|band extent|storage shape|band-axis receipt'):
        read_metadata(path)


# ==========================================================================
# Source: tests/test_settled_open_contract_cpu.py
# ==========================================================================
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_ZETA_SRC = _REPO / "services/zeta_loader/src"


def _fixture(path):
    """A small contiguous HDF5 file and its bytes."""
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.arange(1 << 17, dtype=np.float64))
        f.attrs["tag"] = "fixture"
    return path.read_bytes()


def _cut(path, data):
    cut = (len(data) // 2) // 4096 * 4096
    os.truncate(path, cut)
    return cut


def _restore_later(path, data, cut, delay=3.0):
    def put_back():
        time.sleep(delay)
        with open(path, "r+b") as f:
            f.seek(cut)
            f.write(data[cut:])
    t = threading.Thread(target=put_back)
    t.start()
    return t


def test_guard_readers_give_up_within_seconds(tmp_path):
    from file_io import commit_state
    from file_io.restart_bundle import read_coulomb_policy_from_h5
    from zeta_loader import probe_zeta_file

    p = tmp_path / "zeta_q.h5"
    _cut(p, _fixture(p))
    assert commit_state.SETTLE_TIMEOUT_S == 60.0
    t0 = time.monotonic()
    probe = probe_zeta_file(p)
    t_probe = time.monotonic() - t0
    assert probe.exists and not probe.readable
    assert "truncated file" in probe.error
    t0 = time.monotonic()
    with pytest.raises(OSError, match="open_h5_settled"):
        read_coulomb_policy_from_h5(str(p))
    t_guard = time.monotonic() - t0
    # Bounded by the guard wait, not the 60 s default.
    assert 4.0 < t_probe < commit_state.GUARD_SETTLE_S + 5.0, t_probe
    assert 4.0 < t_guard < commit_state.GUARD_SETTLE_S + 5.0, t_guard
    with pytest.raises(OSError, match="open_h5_settled"):
        commit_state.open_h5_settled(p, "r", settle_s=0.5)


def test_zeta_probe_needs_no_lorrax(tmp_path):
    good = tmp_path / "good.h5"
    _fixture(good)
    bad = tmp_path / "bad.h5"
    _cut(bad, _fixture(bad))
    code = (
        "import sys\n"
        f"sys.path[:] = [{str(_ZETA_SRC)!r}] + [p for p in sys.path if 'site-packages' in p "
        "or p.endswith(('.zip', 'lib-dynload')) or '/lib/python' in p]\n"
        "from zeta_loader import probe_zeta_file\n"
        f"a = probe_zeta_file({str(good)!r}); b = probe_zeta_file({str(bad)!r})\n"
        f"c = probe_zeta_file({str(tmp_path / 'none.h5')!r}); d = probe_zeta_file({str(tmp_path)!r})\n"
        "assert a.readable and not b.readable and not c.exists and not d.readable, (a, b, c, d)\n"
        "assert 'truncated file' in b.error, b.error\n"
        "bad = [m for m in ('jax', 'file_io', 'common', 'runtime') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "print('PROBE_OK')\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=env, cwd=str(tmp_path), timeout=120)
    assert out.returncode == 0 and "PROBE_OK" in out.stdout, out.stdout + out.stderr


@pytest.mark.parametrize("kwargs", [{"driver": "mpio"}, {"swmr": True}])
def test_collective_and_swmr_opens_refused_by_name(tmp_path, kwargs):
    from file_io.commit_state import open_h5_settled
    p = tmp_path / "f.h5"
    _fixture(p)
    key = next(iter(kwargs))
    with pytest.raises(ValueError, match=f"{key}=.*refused"):
        open_h5_settled(p, "r", **kwargs)


@pytest.mark.parametrize("mode", ["a", "r+"])
def test_write_modes_wait_out_a_short_view(tmp_path, mode):
    from file_io.commit_state import open_h5_settled
    p = tmp_path / "f.h5"
    data = _fixture(p)
    cut = _cut(p, data)
    t = _restore_later(p, data, cut)
    t0 = time.monotonic()
    try:
        with open_h5_settled(p, mode) as f:
            waited = time.monotonic() - t0
            f.attrs["written"] = mode
    finally:
        t.join()
    assert waited > 1.0, waited
    with h5py.File(p, "r") as f:
        np.testing.assert_array_equal(f["x"][:], np.arange(1 << 17, dtype=np.float64))
        assert f.attrs["tag"] == "fixture" and f.attrs["written"] == mode


def test_not_hdf5_refused_at_once(tmp_path):
    from file_io.commit_state import open_h5_settled
    empty = tmp_path / "empty.h5"
    empty.write_bytes(b"")
    text = tmp_path / "text.h5"
    text.write_bytes(b"not an hdf5 file\n" * 1000)
    for p in (empty, text, tmp_path / "missing.h5", tmp_path):
        t0 = time.monotonic()
        with pytest.raises(OSError) as info:
            open_h5_settled(p, "r")
        assert time.monotonic() - t0 < 0.5, p
        assert "open_h5_settled" not in str(info.value), (p, info.value)
        assert "truncated file" not in str(info.value), (p, info.value)


# ==========================================================================
# Source: tests/test_settled_opens_cpu.py
# ==========================================================================
import ast
from pathlib import Path

_REPO__settled_opens = Path(__file__).resolve().parents[2]
_OPENERS = {"src/file_io/commit_state.py",
            "services/zeta_loader/src/zeta_loader/format.py",
            "services/symmetry_maps/src/symmetry_maps/qirr_store.py"}


def _sources():
    yield from sorted((_REPO__settled_opens / "src").rglob("*.py"))
    yield from sorted((_REPO__settled_opens / "services").glob("*/src/**/*.py"))


def _mode(call):
    node = (call.args[1] if len(call.args) > 1
            else next((k.value for k in call.keywords if k.arg == "mode"), None))
    if node is None:
        return "r"
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _offending_lines(tree):
    """Line numbers of serial HDF5 opens of an existing file in ``tree``."""
    modules, files = {"h5py", "h5"}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "h5py":
                    modules.add(a.asname or "h5py")
        elif isinstance(node, ast.ImportFrom) and node.module == "h5py":
            for a in node.names:
                if a.name == "File":
                    files.add(a.asname or "File")
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        hit = ((isinstance(f, ast.Attribute) and f.attr == "File"
                and isinstance(f.value, ast.Name) and f.value.id in modules)
               or (isinstance(f, ast.Name) and f.id in files))
        if hit:
            mode = _mode(node)
            if mode is None or mode in ("r", "a", "r+"):
                out.append((node.lineno, mode))
    return out


def test_every_serial_open_of_an_existing_file_is_settled():
    offenders = []
    for path in _sources():
        rel = path.relative_to(_REPO__settled_opens).as_posix()
        if rel in _OPENERS or "/bench/" in rel:
            continue
        for line, mode in _offending_lines(ast.parse(path.read_text(encoding="utf-8"))):
            offenders.append(f"{rel}:{line} mode={mode!r}")
    assert not offenders, (
        f"{len(offenders)} serial HDF5 open(s) of an existing file bypass "
        "file_io.commit_state.open_h5_settled:\n  " + "\n  ".join(offenders))


def test_scan_follows_aliases_and_from_imports():
    src = ("import h5py as hp\nfrom h5py import File\nfrom h5py import File as F5\n"
           "def f(p, m):\n"
           "    hp.File(p)\n    File(p, 'a')\n    F5(p, mode=m)\n"
           "    hp.File(p, 'w')\n    File(p, 'w-')\n    F5(p, 'x')\n")
    assert sorted(line for line, _ in _offending_lines(ast.parse(src))) == [5, 6, 7]


# ==========================================================================
# Source: tests/test_published_artifacts_rank0_cpu.py
# ==========================================================================
import h5py
import numpy as np


def test_published_artifacts_rank0(tmp_path, monkeypatch):
    from tests._wave_fixtures import _lazy_import_driver
    gw_jax = _lazy_import_driver("gw.gw_jax")
    import common.collectives as collectives

    good, bad = tmp_path / "good.h5", tmp_path / "bad.h5"
    for path, flag in ((good, 1), (bad, 0)):
        with h5py.File(path, "w") as f:
            f["lorrax_io_committed"] = np.array([flag], dtype=np.int32)
    missing = str(tmp_path / "missing.h5")
    assert gw_jax._published_artifacts((("Sigma", str(good), True),))
    assert not gw_jax._published_artifacts((("Sigma", str(bad), True),))
    assert not gw_jax._published_artifacts((("Sigma", missing, True),))
    assert gw_jax._published_artifacts((("tensors", missing, False),
                                        ("Sigma", str(good), True)))

    # A peer rank: rank 0's read arrives, its own open would fail.
    stages = []

    def rank0_read(path, *, stage, read):
        stages.append(stage)
        return {"ok": True, "lines": [f"    Sigma: committed=1 ({path})"]}

    def unopenable(*args, **kwargs):
        raise OSError("unable to lock file")
    monkeypatch.setattr(collectives, "rank0_read", rank0_read)
    monkeypatch.setattr(h5py, "File", unopenable)
    assert gw_jax._published_artifacts((("Sigma", str(good), True),))
    assert stages == ["gw.published_artifacts"]


# ==========================================================================
# Source: tests/test_tmp_on_dvs_cpu.py
# ==========================================================================
import logging
import pathlib
import tomllib
from types import SimpleNamespace

import numpy as np
import pytest

MOUNTS = (("/", "rootfs"), ("/global/cfs", "dvs"), ("/global/cfs/cdirs/fast", "lustre"),
          ("/pscratch", "lustre"))
NO_SITE = {}
PERLMUTTER = tomllib.loads(
    (pathlib.Path(__file__).parents[2] / "config" / "perlmutter" / "site.toml").read_text())


def test_dvs_from_the_mount_table():
    from file_io.paths import dvs_reason
    assert "DVS mount /global/cfs" in dvs_reason("/global/cfs/cdirs/m1/run/tmp", mounts=MOUNTS,
                                                 site=NO_SITE)
    # The longest mount point holding the path decides.
    assert dvs_reason("/global/cfs/cdirs/fast/tmp", mounts=MOUNTS, site=NO_SITE) is None
    assert dvs_reason("/pscratch/sd/j/u/run/tmp", mounts=MOUNTS, site=NO_SITE) is None
    assert dvs_reason("/global/cfsx/tmp", mounts=MOUNTS, site=NO_SITE) is None


def test_dvs_from_the_site_profile_where_the_login_node_sees_gpfs():
    from file_io.paths import dvs_reason
    login = (("/", "rootfs"), ("/global/cfs", "gpfs"), ("/pscratch", "lustre"))
    site = dict(PERLMUTTER, site="perlmutter")
    why = dvs_reason("/global/cfs/cdirs/m4598/run/tmp", mounts=login, site=site)
    assert why is not None and "compute_dvs_roots" in why
    assert dvs_reason("/global/homes/j/u/run/tmp", mounts=login, site=site) is not None
    assert dvs_reason("/pscratch/sd/j/u/run/tmp", mounts=login, site=site) is None


def _cfg(write):
    return SimpleNamespace(write_restart_tensors=write)


def test_run_refuses_a_dvs_tmp_that_takes_the_restart_tensors(monkeypatch, caplog):
    import file_io.paths as paths
    from file_io.restart_bundle import refuse_tmp_on_dvs
    monkeypatch.setattr(paths, "dvs_reason", lambda p: f"{p} is on the DVS mount /global/cfs")
    with pytest.raises(RuntimeError, match="GATE tmp_on_dvs.*write_restart_tensors = false"):
        refuse_tmp_on_dvs("/global/cfs/run/tmp", _cfg(True))
    with caplog.at_level(logging.WARNING):
        refuse_tmp_on_dvs("/global/cfs/run/tmp", _cfg(False))
    assert any("DVS" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(paths, "dvs_reason", lambda p: None)
    refuse_tmp_on_dvs("/pscratch/run/tmp", _cfg(True))


def test_slab_io_refuses_a_large_collective_dataset_on_dvs(monkeypatch):
    import contextlib
    from file_io import slab_io
    from file_io.io_timing import DISABLED
    from file_io.paths import DVS_COLLECTIVE_LIMIT
    from file_io.slab_io import SlabIO
    # The handle's transport and journal are stand-ins: the refusal comes before either.
    monkeypatch.setattr(slab_io._journal, "op_scope", lambda *a, **k: contextlib.nullcontext())
    created = []
    io = object.__new__(SlabIO)
    io.path, io.mode, io._stack, io._timing = "/global/cfs/run/tmp/zeta_q.h5", "w", "ffi", DISABLED
    io._backend = SimpleNamespace(create_dataset=lambda name, **kw: created.append(name), fh=None)
    io._dvs = "/global/cfs/run/tmp/zeta_q.h5 is on the DVS mount /global/cfs"
    side = int(np.sqrt(DVS_COLLECTIVE_LIMIT / 16)) + 2
    with pytest.raises(RuntimeError, match="GATE collective_write_on_dvs"):
        io.create_dataset("zeta", shape=(side, side), dtype=np.complex128)
    assert created == []
    io.create_dataset("energies", shape=(4, 1000), dtype=np.float64)
    io._dvs = None
    io.create_dataset("zeta", shape=(side, side), dtype=np.complex128)
    assert created == ["energies", "zeta"]


def test_doctor_fails_the_deck_the_run_would_refuse(monkeypatch, tmp_path):
    import file_io.paths as paths
    from lxkit.deck_doctor import DeckDoctorError, _tmp_filesystem_lines
    deck = tmp_path / "gnppm.in"
    monkeypatch.setattr(paths, "dvs_reason", lambda p: f"{p} is under /global/cfs")
    with pytest.raises(DeckDoctorError) as exc:
        _tmp_filesystem_lines(_cfg(True), deck)
    assert exc.value.rule == "LX-DECK-TMP-DVS"
    assert _tmp_filesystem_lines(_cfg(False), deck)[0].startswith("TMP_FILESYSTEM WARNING")
    monkeypatch.setattr(paths, "dvs_reason", lambda p: None)
    assert _tmp_filesystem_lines(_cfg(True), deck)[0].startswith("TMP_FILESYSTEM OK")


# ==========================================================================
# Source: tests/test_ringlift_distributed_close_cpu.py
# ==========================================================================
import importlib
import re
from dataclasses import replace
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def ringlift_fixture(n, logical=13):
    rng = np.random.default_rng(384)
    t = .025 * (rng.normal(size=(logical, logical)) +
                1j * rng.normal(size=(logical, logical)))
    x = rng.normal(size=t.shape) + 1j * rng.normal(size=t.shape)
    v = np.eye(logical) + .03 / max(1., np.sqrt(logical/13)) * (x + x.conj().T)
    y = np.linalg.solve((np.eye(logical) - t).T, t.T).T
    expected = v @ y
    # Both an accidental adjoint and a reordered Coulomb prefactor are wrong.
    assert np.max(np.abs(expected - y @ v)) > 1e-3
    assert np.max(np.abs(expected - v @ np.linalg.solve(
        (np.eye(logical) - t).conj().T, t.T).T)) > 1e-3
    pi = np.linalg.solve(v.T, t.T).T
    np.testing.assert_allclose(expected,
        np.linalg.solve(np.eye(logical) - v @ pi, v) - v, atol=1e-14, rtol=0)
    pad = ((0, n-logical), (0, n-logical))
    return np.pad(t, pad), np.pad(v, pad), np.pad(expected, pad)


@pytest.mark.parametrize("side", [1, 2, 3])
def test_right_dyson_faces_padding_singular_and_recovery(side, monkeypatch):
    if len(jax.devices()) < side*side:
        pytest.skip(f"needs {side*side} virtual devices")
    from bse import w_ladder as owner
    from lxkit import memory
    resolve = importlib.import_module("distrib_la.resolve")
    # Virtual CPUs have no installed ScaLAPACK; exercise the real mesh backend.
    monkeypatch.setitem(resolve._DISTRIBUTED_DEFAULT, ("solve_lu", "cpu"), "native2d")
    memory.set_budget(1 << 30)
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ("x", "y"))
    face = NamedSharding(mesh, P("x", "y"))
    n = -(-13 // side) * side
    t, v, expected = ringlift_fixture(n)
    put = lambda a: jax.device_put(a, face)
    result = owner.dyson_close_tile(put(t), put(v))
    assert result.sharding.is_equivalent_to(face, 2)
    np.testing.assert_allclose(np.asarray(result), expected, atol=2e-14, rtol=0)
    assert np.count_nonzero(np.asarray(result)[13:]) == 0
    assert np.count_nonzero(np.asarray(result)[:, 13:]) == 0
    count = len(owner._DYSON_CACHE)
    singular = np.pad(np.eye(13, dtype=np.complex128), ((0, n-13), (0, n-13)))
    with pytest.raises(ValueError, match="distrib_la_result_check"):
        owner.dyson_close_tile(put(singular), put(v))
    np.testing.assert_allclose(np.asarray(owner.dyson_close_tile(put(t), put(v))),
                               expected, atol=2e-14, rtol=0)
    assert len(owner._DYSON_CACHE) == count
    for key, (_, executable, price) in owner._DYSON_CACHE.items():
        if key[0] == t.shape and key[3] == face:
            assert price.bytes() >= executable.memory_analysis().temp_size_in_bytes


def test_closure_matches_full_resonant_antiresonant_resolvent(monkeypatch):
    from bse.w_ladder import dyson_close_tile
    from lxkit import memory
    resolve = importlib.import_module("distrib_la.resolve")
    monkeypatch.setitem(resolve._DISTRIBUTED_DEFAULT, ("solve_lu", "cpu"), "native2d")
    memory.set_budget(1 << 30)
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P("x", "y"))
    rng = np.random.default_rng(290)
    f = .1 * (rng.normal(size=(4, 3)) + 1j*rng.normal(size=(4, 3)))
    v = np.diag([.6, .8, 1.1])
    metric = np.diag([1., 1., -1., -1.])
    d = np.diag([1.2, 1.7, -1.2, -1.7])
    h = d + metric @ f @ v @ f.conj().T
    for z in (0j, .3j, .2+.7j):
        t = f.conj().T @ np.linalg.solve(z*np.eye(4)-d, metric @ f @ v)
        expected = v @ f.conj().T @ np.linalg.solve(z*np.eye(4)-h, metric @ f @ v)
        result = dyson_close_tile(jax.device_put(t, face), jax.device_put(v, face))
        np.testing.assert_allclose(np.asarray(result), expected, atol=3e-15, rtol=0)


def test_actual_room_routes_and_complete_program_quote(monkeypatch):
    if len(jax.devices()) < 4:
        pytest.skip("needs four virtual CPUs")
    from bse import w_ladder as owner
    from lxkit import memory
    resolve = importlib.import_module("distrib_la.resolve")
    local = importlib.import_module("distrib_la._one_device")
    # Substitute only the leg policy, preserving real Plans, moves and algebra.
    monkeypatch.setattr(resolve, "mesh_platform", lambda _: "ROCM")
    monkeypatch.setattr(local, "mesh_platform", lambda _: "ROCM")
    memory.set_budget(1 << 30, linalg="local")
    monkeypatch.setattr(memory, "_leg", lambda: SimpleNamespace(
        accelerator=True, distributed_context=(3.6e9, "test vendor-grid allowance")))
    assert memory.contexts().at(4) == 3.6e9
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    face = NamedSharding(mesh, P("x", "y"))
    t, v, expected = ringlift_fixture(512)
    operands = (jax.device_put(t, face), jax.device_put(v, face))
    room = [1 << 30]
    monkeypatch.setattr(memory, "room", lambda **_: room[0])
    selected, admit = [], memory.admit
    def observe(*args, **kwargs):
        chosen = admit(*args, **kwargs)
        selected.append(chosen)
        return chosen
    monkeypatch.setattr(memory, "admit", observe)
    for value in (1 << 30, 1, 0):
        room[0] = value
        result = owner.dyson_close_tile(*operands)
        np.testing.assert_allclose(np.asarray(result), expected, atol=2e-14, rtol=0)
    assert selected == ["one_device", "native2d", "native2d"]
    from distrib_la import plan, provider_contexts
    base = plan("solve_lu", mesh, backend="native2d", n=512, batched_route="auto")
    assert provider_contexts(base).at(4) == 0
    assert provider_contexts(replace(base, backend="one_device")).at(4) == 0
    for backend in ("cusolvermp", "elpa", "scalapack"):
        assert provider_contexts(replace(base, backend=backend)).at(4) == 3.6e9
    memory.set_budget(1 << 30, linalg="distributed")
    assert provider_contexts(replace(base, backend="cusolvermp")).at(4) == 0
    for key, (_, executable, price) in owner._DYSON_CACHE.items():
        if key[0] != (512, 512) or key[3] != face:
            continue
        ma = executable.memory_analysis()
        assert price.xla.at(4) == ma.temp_size_in_bytes + ma.output_size_in_bytes - ma.alias_size_in_bytes
        if key[-1][0] == "one_device":
            assert price.xla.spread == 0 and price.whole == 512


@pytest.mark.parametrize("side", [2, 3, 12])
def test_whole_close_abstract_program_has_only_faces_and_fixed_panels(side):
    if len(jax.devices()) < side*side:
        pytest.skip(f"needs {side*side} virtual CPUs")
    from bse.w_ladder import _dyson_close_program
    from distrib_la import plan
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ("x", "y"))
    face = NamedSharding(mesh, P("x", "y"))
    n, width = side*171, 128
    linear = plan("solve_lu", mesh, backend="native2d", n=n, batched_route="auto")
    arg = jax.ShapeDtypeStruct((n, n), np.complex128, sharding=face)
    exe = _dyson_close_program(mesh, linear, n).lower(arg, arg).compile()
    bound = max(171**2, 2*width*(171+171)+width**2, n*8)
    for dims in re.findall(r"c128\[([0-9,]+)\]", exe.as_text()):
        count = int(np.prod(tuple(map(int, dims.split(",")))))
        assert count <= bound, (side, dims, bound)
        assert count != n*n, "the complete closure must not replicate a matrix"


def test_streamed_bank_store_buffered_concurrent_fallback_and_cleanup(tmp_path, monkeypatch):
    """Concurrent O_DIRECT -> buffered fcntl(F_SETFL) in-place fallback never hits EBADF; failed fit leaks no pool; release closes mmaps."""
    import errno
    import fcntl
    from file_io import _slab_io_rank as srank
    from file_io._slab_io_rank import StreamedBank, _Store

    path = tmp_path / "bank_direct.bin"
    slot_bytes = 4096
    n_threads = 8
    store = _Store(path, slot_bytes * n_threads, "file")
    orig_fd = store.fd
    store.direct = True
    real_pwrite = os.pwrite
    real_fcntl = fcntl.fcntl
    fcntl_cleared = []

    def spy_fcntl(fd, cmd, *args):
        if fd == orig_fd and cmd == fcntl.F_SETFL:
            fcntl_cleared.append(int(args[0]))
        return real_fcntl(fd, cmd, *args)

    def flaky_pwrite(fd, data, offset):
        if fd == orig_fd and store.direct:
            raise OSError(errno.EINVAL, "simulated O_DIRECT rejection")
        return real_pwrite(fd, data, offset)

    monkeypatch.setattr(fcntl, "fcntl", spy_fcntl)
    monkeypatch.setattr(os, "pwrite", flaky_pwrite)
    barrier = threading.Barrier(n_threads)
    errors = []

    def worker(slot):
        try:
            payload = np.full(slot_bytes // 8, slot + 1.0, dtype=np.float64).tobytes()
            barrier.wait()
            store.write(memoryview(payload), slot * slot_bytes)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert store.direct is False
    # In-place fcntl(F_SETFL, fl & ~O_DIRECT) keeps the exact same fd (zero /proc/self/fd reopen!).
    assert store.fd == orig_fd
    if hasattr(os, "O_DIRECT"):
        assert fcntl_cleared, "Expected fcntl(F_SETFL) to clear O_DIRECT in place"
        assert all((fl & os.O_DIRECT) == 0 for fl in fcntl_cleared)
    for slot in range(n_threads):
        buf = bytearray(slot_bytes)
        store.read(memoryview(buf), slot * slot_bytes)
        got = np.frombuffer(buf, dtype=np.float64)
        np.testing.assert_array_equal(got, np.full(slot_bytes // 8, slot + 1.0))
    store.close()
    with pytest.raises(OSError) as exc_info:
        os.fstat(orig_fd)
    assert exc_info.value.errno == errno.EBADF

    # Failed fit (free_bytes=0) must not create leaked executors.
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    segs = ((2, 2, ((0, 0, 0, 0, 2, 2),)),)
    with monkeypatch.context() as mp:
        mp.setattr(srank, "_free_bytes", lambda *_: 0)
        bank_nofit = StreamedBank(
            mesh, root=tmp_path, label="nofit", kind="file",
            n_out=2, q=1, segments=segs, tile=(2, 2))
    assert bank_nofit.fits is False
    assert bank_nofit._pool is None and bank_nofit._drain is None
    bank_nofit.release()

    # Successful host-kind fit must explicitly close all mmap buffers on release().
    bank_ok = StreamedBank(
        mesh, root=tmp_path, label="ok", kind="host",
        n_out=2, q=1, segments=segs, tile=(2, 2))
    assert bank_ok.fits is True
    hosts = [s.host for s in bank_ok.stores.values() if s.host is not None]
    assert hosts and all(not m.closed for m in hosts)
    bank_ok.release()
    assert all(m.closed for m in hosts)


def test_slab_io_ffi_read_lane_tracks_small_token_not_full_array(tmp_path):
    """_read_sm_cached + _LANE._reads must track a tiny 1-element-per-rank done token, not pin full arrays."""
    import gc
    import weakref
    from file_io import _slab_io_ffi as sffi

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    shape = (4, 16, 16)
    spec = P(None, "x", "y")

    # Verify _read_sm_cached emits (full_out, tiny_done) with tiny_done.size == mesh.size,
    # and tracking tiny_done in _LANE._reads does not retain a strong reference to full_out.
    sffi.quiesce_pending_io()
    out, done = jax.jit(
        jax.shard_map(
            lambda x: (x, x.reshape(-1)[:1]),
            mesh=mesh,
            in_specs=(spec,),
            out_specs=(spec, P(tuple(mesh.axis_names))),
            check_vma=False,
        )
    )(jax.device_put(np.zeros(shape, dtype=np.complex128), NamedSharding(mesh, spec)))
    # Check the actual production helpers in _slab_io_ffi use the (out, done) token contract:
    import inspect
    src_sm = inspect.getsource(sffi._read_sm_cached)
    assert "out.reshape(-1)[:1]" in src_sm
    src_read = inspect.getsource(sffi._FfiBackend.read_slab)
    assert "_LANE.track_read(self._dispatcher, done)" in src_read
    assert "watch(done)" in src_read
    src_rows = inspect.getsource(sffi._FfiBackend._read_file_rows)
    assert "_LANE.track_read(self._dispatcher, last_done)" in src_rows

    assert done.size == int(mesh.size)
    slot = sffi._LaneSlot()
    sffi._LANE.track_read(slot, done)
    tracked = list(sffi._LANE._reads.get(id(slot), ()))
    assert tracked and all(int(t.size) <= int(mesh.size) for t in tracked)
    ref = weakref.ref(out)
    del out
    gc.collect()
    assert ref() is None, "_LANE._reads retained a strong reference to the full array"
    sffi.quiesce_pending_io()


def test_load_kin_ion_submatrix_nondivisible_nb_stays_sharded_and_reuses_meta(tmp_path, monkeypatch):
    """Non-mesh-divisible nb on 2x2 mesh stays sharded on k (never replicated) and reuses cached metadata."""
    from file_io import commit_state as cs
    from file_io import restart_bundle as rb

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    h5_path = tmp_path / "kin_ion.h5"
    nk, nb = 4, 5  # nb=5 is NOT divisible by px=2 or py=2; nk=4 IS divisible by px*py=4.
    rng = np.random.default_rng(17)
    mat = rng.normal(size=(nk, nb, nb)) + 1j * rng.normal(size=(nk, nb, nb))
    kpts = np.zeros((nk, 3), dtype=np.float64)
    kpts[:, 0] = np.arange(nk) / float(nk)
    from file_io.kin_ion import K_STORAGE_ATTR, K_STORAGE_FULL
    with h5py.File(h5_path, "w") as f:
        ds = f.create_dataset("kin_ion", data=mat)
        ds.attrs[K_STORAGE_ATTR] = K_STORAGE_FULL
        ds.attrs["has_hartree"] = False
        ds.attrs["bispinor"] = False
        ds.attrs["sys_dim"] = 3
        ds.attrs["nspinor"] = 1
        f.create_dataset("kpoints", data=kpts)
        f["lorrax_io_committed"] = np.array([1], dtype=np.int32)

    rb._KIN_ION_META_CACHE.clear()
    opens = []
    real_open = cs.open_h5_settled

    def counting_open(path, mode="r", *a, **k):
        if os.path.realpath(os.fspath(path)) == os.path.realpath(str(h5_path)):
            opens.append(mode)
        return real_open(path, mode, *a, **k)

    monkeypatch.setattr(rb, "open_h5_settled", counting_open)
    rb.validate_kin_ion_against_run(
        str(h5_path), kpoints_full_crys=kpts, nk=nk, band_stop=nb,
        expected_bispinor=False, sys_dim=3, nspinor=1, print_fn=lambda *_: None)
    arr = rb.load_kin_ion_submatrix(str(h5_path), 0, nb, mesh=mesh)
    assert len(opens) == 1, f"expected 1 serial header open across validate+load, got {len(opens)}"
    assert arr.shape == (nk, nb, nb)
    assert arr.sharding.spec == P(("x", "y"), None, None), arr.sharding.spec
    np.testing.assert_allclose(np.asarray(arr), mat, rtol=0, atol=0)
