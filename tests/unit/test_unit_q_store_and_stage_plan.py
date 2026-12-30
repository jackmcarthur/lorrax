"""Unit tests for unified 3-tier QStore (L3), q_sweep QStore integration, and static StagePlan (L3)."""
from __future__ import annotations

import ast
import contextlib
from dataclasses import FrozenInstanceError
from pathlib import Path
import pytest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import collectives, q_store, q_sweep, stage_plan
from lxkit import memory as lx_memory


# ---------------------------------------------------------------------------
# Helpers & duck-typed HDF5 test double (zero L1 restart_bundle import)
# ---------------------------------------------------------------------------

def _make_mesh_2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Expected >=4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4), got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _put_sharded(arr_np: np.ndarray, sharding: NamedSharding) -> jax.Array:
    mesh = sharding.mesh
    idx_map = sharding.addressable_devices_indices_map(arr_np.shape)
    local_shards = [
        (dev, np.ascontiguousarray(arr_np[idx_map[dev]]))
        for dev in mesh.local_devices
    ]
    return collectives.restore_from_host(
        collectives.HostSpill(shape=arr_np.shape, sharding=sharding, shards=local_shards),
        consume=True,
    )


class _DuckHdf5Source:
    """Minimal duck-typed HDF5 source (open_session / read_q / read_subtile_2d / select_rows / prefetch)."""

    def __init__(self, data_np: np.ndarray, sharding: NamedSharding, *, rows: tuple[int, ...] | None = None) -> None:
        self._full = np.ascontiguousarray(data_np)
        self._rows = tuple(range(data_np.shape[0])) if rows is None else tuple(int(r) for r in rows)
        self.shape = (len(self._rows), *data_np.shape[1:])
        self.dtype = np.dtype(data_np.dtype)
        self.sharding = sharding
        self.mesh_xy = sharding.mesh
        self.sessions_opened: list[tuple[int, ...] | None] = []
        self.prefetched: list[int] = []
        self._released = False

    def is_deleted(self) -> bool:
        return self._released

    def release(self) -> None:
        self._released = True

    @contextlib.contextmanager
    def open_session(self, q_order=None):
        self.sessions_opened.append(None if q_order is None else tuple(int(q) for q in q_order))
        yield self

    def prefetch(self, q: int) -> None:
        self.prefetched.append(int(q))

    def select_rows(self, rows) -> "_DuckHdf5Source":
        mapped = tuple(self._rows[int(r)] for r in rows)
        child = _DuckHdf5Source(self._full, self.sharding, rows=mapped)
        child.sessions_opened = self.sessions_opened
        child.prefetched = self.prefetched
        return child

    def read_q(self, q: int) -> jax.Array:
        b_q = self._rows[int(q)]
        return _put_sharded(self._full[b_q : b_q + 1], self.sharding)

    def read_subtile_2d(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out: NamedSharding) -> jax.Array:
        mesh = sharding_out.mesh
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        sel = self._full[list(self._rows)]
        ndim = sel.ndim
        mu_loc = sel.shape[-2] // px
        nu_loc = sel.shape[-1] // py
        devs = mesh.devices
        coord_map = {devs[ix, iy]: (ix, iy) for ix in range(px) for iy in range(py)}
        want_4d = (ndim == 3 and len(sharding_out.spec) == 4)
        local_shards = []
        for dev in mesh.local_devices:
            ix, iy = coord_map[dev]
            rs = ix * mu_loc + int(r0)
            cs = iy * nu_loc + int(c0)
            blk = sel[..., rs : rs + int(s_mu), cs : cs + int(s_nu)]
            if want_4d:
                blk = blk[None, ...]
            local_shards.append((dev, np.ascontiguousarray(blk)))
        if ndim == 3:
            gshape = (1, len(self._rows), px * int(s_mu), py * int(s_nu)) if want_4d else (len(self._rows), px * int(s_mu), py * int(s_nu))
        else:
            gshape = (len(self._rows), sel.shape[1], px * int(s_mu), py * int(s_nu))
        return collectives.restore_from_host(
            collectives.HostSpill(shape=gshape, sharding=sharding_out, shards=local_shards),
            consume=True,
        )


def _build_all_four_stores(ref_np: np.ndarray, sharding: NamedSharding, scratch_dir: str):
    """Build (DeviceQStore, HostQStore, DiskQStore, Hdf5ReadOnlyQStore) populated identically."""
    dev_arr = _put_sharded(ref_np, sharding)
    dev_store = q_store.DeviceQStore(dev_arr)

    host_store = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sharding, tier="host")
    disk_store = q_store.allocate_q_store(
        ref_np.shape, ref_np.dtype, sharding, tier="disk", scratch_dir=scratch_dir, tag="unit_qstore",
    )
    with q_store.AsyncQStoreWriter((host_store, disk_store)) as writer:
        for q in range(ref_np.shape[0]):
            sl_h = _put_sharded(ref_np[q : q + 1], sharding)
            sl_d = _put_sharded(ref_np[q : q + 1], sharding)
            host_store.put_device(q, sl_h, delete=True, writer=writer, overlap=True)
            disk_store.put_device(q, sl_d, delete=True, writer=writer, overlap=True)
        writer.flush()
    disk_store.flush(agree=True)
    disk_store.check_errors(agree=True, stage="unit_setup")

    hdf5_src = _DuckHdf5Source(ref_np, sharding)
    hdf5_store = q_store.Hdf5ReadOnlyQStore(hdf5_src)
    return dev_store, host_store, disk_store, hdf5_store, hdf5_src


# ---------------------------------------------------------------------------
# Part 1: 3D QStore bit-exact parity across all 4 backends
# ---------------------------------------------------------------------------

def test_q_store_3d_parity_all_backends(tmp_path):
    mesh = _make_mesh_2x2()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(103)
    ref_np = (rng.standard_normal((6, 8, 12)) + 1j * rng.standard_normal((6, 8, 12))).astype(np.complex128)

    dev_s, host_s, disk_s, hdf5_s, hdf5_src = _build_all_four_stores(ref_np, sh_3d, str(tmp_path))
    stores = (dev_s, host_s, disk_s, hdf5_s)

    try:
        # Protocol, tier metadata, nbytes_total, deterministic host_resident_bytes
        expected_tiers = ("device", "host", "disk", "disk")
        expected_writable = (True, True, True, False)
        expected_resident = (True, False, False, False)
        for st, t, w, r in zip(stores, expected_tiers, expected_writable, expected_resident):
            assert isinstance(st, q_store.QStore)
            assert q_store.is_q_store(st)
            assert q_store.wrap_q_store(st) is st  # idempotent
            assert st.tier == t
            assert st.writable is w
            assert st.is_resident is r
            assert st.shape == ref_np.shape
            assert st.dtype == np.dtype(np.complex128)
            assert st.nbytes_total() == ref_np.nbytes

        assert dev_s.host_resident_bytes() == 0
        assert disk_s.host_resident_bytes() == 0
        assert hdf5_s.host_resident_bytes() == 0
        assert host_s.host_resident_bytes() == ref_np.nbytes

        # Zero-copy vs copy_if_resident on DeviceQStore
        full_nocopy = dev_s.get_device(0, ref_np.shape[0], copy_if_resident=False)
        assert full_nocopy is dev_s.raw
        full_copy = dev_s.get_device(0, ref_np.shape[0], copy_if_resident=True)
        assert full_copy is not dev_s.raw
        np.testing.assert_array_equal(np.asarray(full_copy), ref_np)
        full_copy.delete()

        # Full, single-q, and partial-span get_device parity across all 4 backends
        for st in stores:
            with st.open_session(q_order=[0, 1, 2, 3, 4, 5]):
                st.prefetch(0)
                st.prefetch([1, 2, 3])
                full = st.get_device(0, 6)
                np.testing.assert_array_equal(np.asarray(full), ref_np)
                if full is not st.raw:
                    full.delete()

                q2 = st.get_device(2)
                np.testing.assert_array_equal(np.asarray(q2), ref_np[2:3])
                q2.delete()

                span = st.get_device(1, 4)
                np.testing.assert_array_equal(np.asarray(span), ref_np[1:4])
                span.delete()

                mat = st.materialize_device(consume=False)
                np.testing.assert_array_equal(np.asarray(mat), ref_np)
                if mat is not st.raw:
                    mat.delete()

        assert hdf5_src.sessions_opened[-1] == (0, 1, 2, 3, 4, 5)
        assert 0 in hdf5_src.prefetched and 1 in hdf5_src.prefetched

        # Subtile parity: 3D output (nq, px*s_mu, py*s_nu) & 4D output (1, nq, px*s_mu, py*s_nu)
        dev_sub3 = np.asarray(dev_s.get_subtile(1, 2, 2, 3, sh_3d))
        dev_sub4 = np.asarray(dev_s.get_subtile(1, 2, 2, 3, sh_4d))
        assert dev_sub3.shape == (6, 4, 6)
        assert dev_sub4.shape == (1, 6, 4, 6)
        np.testing.assert_array_equal(dev_sub4[0], dev_sub3)

        for st in (host_s, disk_s, hdf5_s):
            np.testing.assert_array_equal(np.asarray(st.get_subtile(1, 2, 2, 3, sh_3d)), dev_sub3)
            np.testing.assert_array_equal(np.asarray(st.get_subtile(1, 2, 2, 3, sh_4d)), dev_sub4)

        # Subtile with q_rows subset
        q_rows = [5, 1, 3]
        dev_sub_rows = np.asarray(dev_s.get_subtile(0, 3, 1, 4, sh_3d, q_rows=q_rows))
        for st in (host_s, disk_s, hdf5_s):
            np.testing.assert_array_equal(
                np.asarray(st.get_subtile(0, 3, 1, 4, sh_3d, q_rows=q_rows)),
                dev_sub_rows,
            )

        # QStoreRowView + nested select_rows parity across ALL 4 backends
        for st in stores:
            v1 = st.select_rows([4, 2, 0, 5])
            assert isinstance(v1, q_store.QStoreRowView)
            assert not v1.writable
            assert v1.shape == (4, 8, 12)
            assert v1.tier == st.tier

            v2 = v1.select_rows([3, 1])  # maps to [5, 2] on base
            assert isinstance(v2, q_store.QStoreRowView)
            assert v2.backing is st
            assert v2.rows == (5, 2)
            assert v2.shape == (2, 8, 12)

            with v2.open_session(q_order=[1, 0]):
                v2.prefetch([0, 1])
                arr_v2 = v2.get_device(0, 2)
                np.testing.assert_array_equal(np.asarray(arr_v2), ref_np[[5, 2]])
                arr_v2.delete()

                sub_v2_3 = v2.get_subtile(1, 2, 2, 3, sh_3d)
                sub_v2_4 = v2.get_subtile(1, 2, 2, 3, sh_4d)
                np.testing.assert_array_equal(np.asarray(sub_v2_3), dev_sub3[[5, 2]])
                np.testing.assert_array_equal(np.asarray(sub_v2_4), dev_sub4[:, [5, 2]])
                sub_v2_3.delete()
                sub_v2_4.delete()

                mat_v2 = v2.materialize_device()
                np.testing.assert_array_equal(np.asarray(mat_v2), ref_np[[5, 2]])
                mat_v2.delete()

            if st.tier == "host":
                assert v2.host_resident_bytes() == ref_np[:2].nbytes
            else:
                assert v2.host_resident_bytes() == 0

            # Read-only refusal on view
            with pytest.raises(TypeError):
                v2.put_device(0, _put_sharded(ref_np[0:1], sh_3d), delete=True)
            with pytest.raises(TypeError):
                v2.put_host(0, {})

            # Non-owning release / release_slot must NOT touch backing store
            v2.release_slot(0, 1)
            v2.release()
            assert not st.is_deleted()

        # Read-only refusal on Hdf5ReadOnlyQStore
        with pytest.raises(TypeError):
            hdf5_s.put_device(0, _put_sharded(ref_np[0:1], sh_3d), delete=True)
        with pytest.raises(TypeError):
            hdf5_s.put_subtile(0, 0, 0, _put_sharded(ref_np[0:1, :4, :6], sh_3d), delete=True)
        with pytest.raises(TypeError):
            hdf5_s.put_host(0, {})

        # get_host / put_host round-trip across writable backends
        slot_q3 = dev_s.get_host(3)
        for st in (host_s, disk_s, hdf5_s):
            other_slot = st.get_host(3)
            for dev, buf in slot_q3.items():
                np.testing.assert_array_equal(other_slot[dev], buf)

        # Progressive release_slot on host & disk; no-op on device
        dev_s.release_slot(0, 2)
        assert not dev_s.is_deleted()
        host_before = host_s.host_resident_bytes()
        host_s.release_slot(0, 2)
        assert host_s.host_resident_bytes() == host_before - ref_np[:2].nbytes
        disk_s.release_slot(0, 2)
        assert disk_s.host_resident_bytes() == 0

        # Remaining slots still exact
        np.testing.assert_array_equal(np.asarray(host_s.get_device(2, 6)), ref_np[2:6])
        np.testing.assert_array_equal(np.asarray(disk_s.get_device(2, 6)), ref_np[2:6])
    finally:
        # Idempotent release on all stores
        for st in stores:
            st.release()
            st.release()
        assert host_s.host_resident_bytes() == 0
        assert disk_s.host_resident_bytes() == 0


def test_a_store_that_holds_nothing_before_it_is_written(monkeypatch):
    """``DeviceQStore.later``: the first write of all q brings the array and no zeros are made; else they are."""
    mesh = _make_mesh_2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    data = np.random.default_rng(3).standard_normal((2, 4, 4)) + 0j
    made = []
    zeros = q_store._zeros_sharded
    monkeypatch.setattr(q_store, "_zeros_sharded", lambda *a: made.append(a) or zeros(*a))
    store = q_store.DeviceQStore.later(data.shape, np.complex128, sh)
    assert store.is_resident and store.raw is None and not store.is_deleted() and store.n_q == 2
    x = _put_sharded(data, sh)
    store.put_device(0, x, delete=True)
    assert store.raw is x and not made
    store.release()
    assert store.is_deleted()
    for write in (False, True):
        store = q_store.DeviceQStore.later(data.shape, np.complex128, sh)
        want = np.zeros_like(data)
        if write:
            store.put_device(1, _put_sharded(data[1:], sh), delete=True)
            want[1] = data[1]
        np.testing.assert_array_equal(np.asarray(store.get_device(0, 2)), want)
        store.release()
    assert len(made) == 2


def test_q_store_3d_put_subtile_and_async_writer_device_passthrough(tmp_path):
    mesh = _make_mesh_2x2()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2026)
    ref_np = (rng.standard_normal((4, 8, 8)) + 1j * rng.standard_normal((4, 8, 8))).astype(np.complex128)

    dev_s = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sh_3d, tier="device")
    host_s = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sh_3d, tier="host")
    disk_s = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sh_3d, tier="disk", scratch_dir=str(tmp_path))

    try:
        # AsyncQStoreWriter over DeviceQStore ONLY must be a zero-overhead pass-through (_inner is None)
        with q_store.AsyncQStoreWriter(dev_s) as dev_writer:
            assert dev_writer._inner is None
            assert dev_writer.d2h_done_on_submit is True
            for q in range(4):
                dev_writer.submit(dev_s, q, _put_sharded(ref_np[q : q + 1], sh_3d), delete=True)
            assert dev_writer._inner is None
            dev_writer.flush()
        np.testing.assert_array_equal(np.asarray(dev_s.get_device(0, 4)), ref_np)

        # put_subtile tiling (2x2 local subtiles covering full (4, 4) local shard) across all 3 writable tiers
        dev_t = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sh_3d, tier="device")
        try:
            for r0 in (0, 2):
                for c0 in (0, 2):
                    sub_full = dev_s.get_subtile(r0, 2, c0, 2, sh_3d)
                    dev_t.put_subtile(0, r0, c0, q_store.copy_q_array(sub_full, mesh), delete=True)
                    host_s.put_subtile(0, r0, c0, q_store.copy_q_array(sub_full, mesh), delete=True)
                    disk_s.put_subtile(0, r0, c0, sub_full, delete=True)
            disk_s.flush(agree=True)

            np.testing.assert_array_equal(np.asarray(dev_t.materialize_device()), ref_np)
            np.testing.assert_array_equal(np.asarray(host_s.materialize_device()), ref_np)
            np.testing.assert_array_equal(np.asarray(disk_s.materialize_device()), ref_np)
        finally:
            dev_t.release()

        # Partial cropped put_subtile (rlo/rhi/clo/chi) into fresh stores -> zero-filled outside cropped window
        dev_crop = q_store.allocate_q_store((2, 8, 8), np.complex128, sh_3d, tier="device")
        host_crop = q_store.allocate_q_store((2, 8, 8), np.complex128, sh_3d, tier="host")
        disk_crop = q_store.allocate_q_store((2, 8, 8), np.complex128, sh_3d, tier="disk", scratch_dir=str(tmp_path))
        try:
            patch = dev_s.get_subtile(0, 3, 0, 3, sh_3d, q_rows=[0, 1])
            dev_crop.put_subtile(0, 1, 1, q_store.copy_q_array(patch, mesh), rlo=1, rhi=3, clo=0, chi=2, delete=True)
            host_crop.put_subtile(0, 1, 1, q_store.copy_q_array(patch, mesh), rlo=1, rhi=3, clo=0, chi=2, delete=True)
            disk_crop.put_subtile(0, 1, 1, patch, rlo=1, rhi=3, clo=0, chi=2, delete=True)
            disk_crop.flush(agree=True)

            ref_crop = np.asarray(dev_crop.materialize_device())
            np.testing.assert_array_equal(np.asarray(host_crop.materialize_device()), ref_crop)
            np.testing.assert_array_equal(np.asarray(disk_crop.materialize_device()), ref_crop)
        finally:
            dev_crop.release()
            host_crop.release()
            disk_crop.release()
    finally:
        dev_s.release()
        host_s.release()
        disk_s.release()


def test_q_store_4d_parity_all_backends(tmp_path):
    mesh = _make_mesh_2x2()
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(404)
    ref_np = (rng.standard_normal((5, 3, 6, 8)) + 1j * rng.standard_normal((5, 3, 6, 8))).astype(np.complex128)

    dev_s, host_s, disk_s, hdf5_s, _ = _build_all_four_stores(ref_np, sh_4d, str(tmp_path))
    try:
        # get_device, get_subtile, select_rows (nested) parity on 4D tensors
        dev_sub = np.asarray(dev_s.get_subtile(1, 2, 1, 3, sh_4d))
        assert dev_sub.shape == (5, 3, 4, 6)
        for st in (host_s, disk_s, hdf5_s):
            np.testing.assert_array_equal(np.asarray(st.get_device(0, 5)), ref_np)
            np.testing.assert_array_equal(np.asarray(st.get_device(1, 4)), ref_np[1:4])
            np.testing.assert_array_equal(np.asarray(st.get_subtile(1, 2, 1, 3, sh_4d)), dev_sub)

            view = st.select_rows([4, 2, 0]).select_rows([2, 0])  # [0, 4]
            np.testing.assert_array_equal(np.asarray(view.get_device(0, 2)), ref_np[[0, 4]])
            np.testing.assert_array_equal(np.asarray(view.get_subtile(1, 2, 1, 3, sh_4d)), dev_sub[[0, 4]])

        # 4D put_subtile parity across Device / Host / Disk
        d4 = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sh_4d, tier="device")
        h4 = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sh_4d, tier="host")
        k4 = q_store.allocate_q_store(ref_np.shape, ref_np.dtype, sh_4d, tier="disk", scratch_dir=str(tmp_path))
        try:
            sub_a = dev_s.get_subtile(0, 2, 0, 2, sh_4d, q_rows=[1, 2])
            sub_b = dev_s.get_subtile(1, 2, 2, 2, sh_4d, q_rows=[1, 2])
            for tgt in (d4, h4, k4):
                tgt.put_subtile(1, 0, 0, q_store.copy_q_array(sub_a, mesh), delete=True)
                tgt.put_subtile(1, 1, 2, q_store.copy_q_array(sub_b, mesh), delete=True)
            sub_a.delete()
            sub_b.delete()
            k4.flush(agree=True)

            d4_np = np.asarray(d4.get_device(1, 3))
            np.testing.assert_array_equal(np.asarray(h4.get_device(1, 3)), d4_np)
            np.testing.assert_array_equal(np.asarray(k4.get_device(1, 3)), d4_np)
        finally:
            d4.release()
            h4.release()
            k4.release()
    finally:
        for st in (dev_s, host_s, disk_s, hdf5_s):
            st.release()


def test_wrap_q_store_legacy_host_spill_and_disk_row_view(tmp_path):
    mesh = _make_mesh_2x2()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(77)
    ref_np = rng.standard_normal((4, 6, 6)).astype(np.float64)

    # Legacy HostSpill wrapping
    arr = _put_sharded(ref_np, sh_3d)
    legacy_spill = collectives.spill_to_host(arr, delete=True)
    h_wrap = q_store.wrap_q_store(legacy_spill)
    assert isinstance(h_wrap, q_store.HostQStore)
    assert h_wrap.host_resident_bytes() == ref_np.nbytes
    np.testing.assert_array_equal(np.asarray(h_wrap.get_device(1, 3)), ref_np[1:3])
    np.testing.assert_array_equal(
        np.asarray(h_wrap.get_subtile(0, 2, 1, 2, sh_3d)),
        np.asarray(q_store.DeviceQStore(_put_sharded(ref_np, sh_3d)).get_subtile(0, 2, 1, 2, sh_3d)),
    )
    h_wrap.release()
    assert h_wrap.host_resident_bytes() == 0

    # QDiskSpillRowView wrapping -> QStoreRowView over DiskQStore
    d_raw = collectives.allocate_q_disk_spill(ref_np.shape, ref_np.dtype, sh_3d, scratch_dir=str(tmp_path))
    collectives.write_q_host_slice(d_raw, 0, _put_sharded(ref_np, sh_3d), delete=True)
    d_raw.flush(agree=True)
    row_view_raw = collectives.view_q_spill_rows(d_raw, [3, 1])
    wrapped_view = q_store.wrap_q_store(row_view_raw)
    assert isinstance(wrapped_view, q_store.QStoreRowView)
    assert wrapped_view.tier == "disk"
    assert not wrapped_view.writable
    np.testing.assert_array_equal(np.asarray(wrapped_view.materialize_device()), ref_np[[3, 1]])
    wrapped_view.release()  # non-owning
    assert not d_raw.is_deleted()
    collectives.release_host_spill(d_raw)


# ---------------------------------------------------------------------------
# Part 2: q_sweep.staged_q_sweep native QStore integration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("batch_q", [1, 4])
@pytest.mark.parametrize("in_tier", ["device", "host", "disk", "hdf5"])
@pytest.mark.parametrize("out_tier", ["device", "host", "disk"])
def test_q_sweep_staged_q_sweep_native_q_store_parity(tmp_path, batch_q, in_tier, out_tier):
    mesh = _make_mesh_2x2()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(314)
    ref_in = (rng.standard_normal((6, 6, 8)) + 1j * rng.standard_normal((6, 6, 8))).astype(np.complex128)
    q_order = [5, 2, 0, 4, 1, 3]
    expected_out = 2.5 * ref_in[q_order] + 1.0j

    dev_s, host_s, disk_s, hdf5_s, _ = _build_all_four_stores(ref_in, sh_3d, str(tmp_path))
    in_map = {"device": dev_s, "host": host_s, "disk": disk_s, "hdf5": hdf5_s}
    in_store = in_map[in_tier]
    out_store = q_sweep.allocate_q_spill_output(
        ref_in.shape, ref_in.dtype, sh_3d,
        tier=out_tier, as_q_store=True, scratch_dir=str(tmp_path), tag=f"sw_{in_tier}_{out_tier}",
    )

    try:
        def _step(chunks, q_chunk, pos_chunk, reload_fn):
            del q_chunk, pos_chunk, reload_fn
            return 2.5 * chunks[0] + 1.0j

        q_sweep.staged_q_sweep(
            q_order,
            mesh_xy=mesh,
            batch_q=batch_q,
            inputs=(in_store,),
            consume_inputs=frozenset({0}),
            outputs=(out_store,),
            step_fn=_step,
            overlap_d2h=True,
        )

        got = np.asarray(out_store.materialize_device())
        np.testing.assert_allclose(got, expected_out, rtol=0.0, atol=0.0)
        if in_tier == "host":
            assert in_store.host_resident_bytes() == 0
    finally:
        out_store.release()
        for st in (dev_s, host_s, disk_s, hdf5_s):
            st.release()


# ---------------------------------------------------------------------------
# Part 3: Static Up-Front Stage Planner (common.stage_plan)
# ---------------------------------------------------------------------------

def test_choose_q_tier_matrix_and_overrides():
    gib = 1 << 30
    # Fits in device headroom (<= 0.50 * 20 GiB = 10 GiB)
    assert stage_plan.choose_q_tier(8 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib, disk_policy="auto", tier_pin="auto") == "device"
    # Exceeds device headroom (> 10 GiB), fits in host headroom (<= 0.55 * 64 GiB = 35.2 GiB)
    assert stage_plan.choose_q_tier(20 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib, disk_policy="auto", tier_pin="auto") == "host"
    # Exceeds both device and host headroom -> disk
    assert stage_plan.choose_q_tier(40 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib, disk_policy="auto", tier_pin="auto") == "disk"
    # disk_policy="off" forces host even when exceeding host headroom
    assert stage_plan.choose_q_tier(40 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib, disk_policy="off", tier_pin="auto") == "host"
    # scratch_available=False prevents disk
    assert stage_plan.choose_q_tier(40 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib, disk_policy="auto", tier_pin="auto", scratch_available=False) == "host"
    # disk_policy="on" forces disk when pin="auto"
    assert stage_plan.choose_q_tier(1 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib, disk_policy="on", tier_pin="auto") == "disk"
    # tier_pin overrides everything
    assert stage_plan.choose_q_tier(40 * gib, room_bytes=1 * gib, host_budget_bytes=1 * gib, disk_policy="on", tier_pin="gpu") == "device"
    assert stage_plan.choose_q_tier(40 * gib, room_bytes=1 * gib, host_budget_bytes=1 * gib, disk_policy="on", tier_pin="device") == "device"
    assert stage_plan.choose_q_tier(1 * gib, room_bytes=100 * gib, host_budget_bytes=1 * gib, disk_policy="on", tier_pin="host") == "host"
    assert stage_plan.choose_q_tier(1 * gib, room_bytes=100 * gib, host_budget_bytes=100 * gib, disk_policy="off", tier_pin="disk") == "disk"


def test_plan_stage_memory_sequential_tiers_anchoring_and_single_room_probe(monkeypatch):
    mesh = _make_mesh_2x2()
    gib = 1 << 30
    monkeypatch.setenv("LORRAX_TIER_PIN", "auto")
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "auto")

    # 1. Pre-spill host anchoring: NO double subtraction & clamping to pre_spill
    #    pre_spill=100 GiB, prior=30 GiB already spilled -> live=70 GiB -> anchored = min(100, 70+30) = 100 GiB
    plan_anchored = stage_plan.plan_stage_memory(
        "screening",
        mesh_xy=mesh,
        role_bytes={
            "small_aux": 2 * gib,   # <= 0.50 * 10 = 5 GiB -> device (rem_dev=8)
            "V": 30 * gib,          # > 0.50 * 8 = 4 GiB, <= 0.55 * 100 = 55 GiB -> host (rem_host=70)
            "chi0": 35 * gib,       # > 4 GiB, <= 0.55 * 70 = 38.5 GiB -> host (rem_host=35)
            "W0": 30 * gib,         # > 4 GiB, > 0.55 * 35 = 19.25 GiB -> disk
            "poles": 30 * gib,      # > 4 GiB, > 19.25 GiB -> disk
        },
        device_working_bytes=2 * gib,  # entry=12 GiB -> rem_dev=10 GiB
        pre_spill_host_bytes=100 * gib,
        prior_resident_host_bytes=30 * gib,
        entry_room_override=12 * gib,
        host_budget_override=70 * gib,
        q_count=16,
        face_bytes_1q=1 << 20,  # 1 MiB per rank -> fits batched sweep
        is_cpu=False,
        extra={"mode": "gn_ppm"},
    )
    assert plan_anchored.host_budget_bytes == 100 * gib
    assert plan_anchored.entry_room_bytes == 12 * gib
    assert plan_anchored.bucketed_room_bytes == int(lx_memory.bucket(12 * gib))
    assert plan_anchored.tier_for("small_aux") == "device"
    assert plan_anchored.tier_for("V") == "host"
    assert plan_anchored.tier_for("chi0") == "host"
    assert plan_anchored.tier_for("W0") == "disk"
    assert plan_anchored.tier_for("poles") == "disk"
    assert plan_anchored.tier_for("missing_role", default="host") == "host"
    assert plan_anchored.q_batch >= 4 and plan_anchored.q_batch % 4 == 0
    assert plan_anchored.extra["mode"] == "gn_ppm"

    # Clamped at pre_spill when live + prior > pre_spill (e.g. reclaimed page cache)
    plan_clamped = stage_plan.plan_stage_memory(
        "clamped",
        mesh_xy=mesh,
        pre_spill_host_bytes=100 * gib,
        prior_resident_host_bytes=30 * gib,
        entry_room_override=10 * gib,
        host_budget_override=90 * gib,
    )
    assert plan_clamped.host_budget_bytes == 100 * gib

    # External RAM pressure respected when live + prior < pre_spill
    plan_pressured = stage_plan.plan_stage_memory(
        "pressured",
        mesh_xy=mesh,
        pre_spill_host_bytes=100 * gib,
        prior_resident_host_bytes=30 * gib,
        entry_room_override=10 * gib,
        host_budget_override=50 * gib,
    )
    assert plan_pressured.host_budget_bytes == 80 * gib

    # 2. Frozen immutability, with_updates, GWExecutionPlan, and room_cap WITHOUT memory.room()
    with pytest.raises(FrozenInstanceError):
        plan_anchored.q_batch = 99  # type: ignore[misc]
    with pytest.raises(TypeError):
        plan_anchored.tiers["V"] = "device"  # type: ignore[index]
    with pytest.raises(TypeError):
        plan_anchored.extra["x"] = 1  # type: ignore[index]

    updated = plan_anchored.with_updates(entry_room_bytes=24 * gib, vacate_psi_faces=True)
    assert updated.entry_room_bytes == 24 * gib
    assert updated.bucketed_room_bytes == int(lx_memory.bucket(24 * gib))
    assert updated.vacate_psi_faces is True
    assert plan_anchored.vacate_psi_faces is False

    exec_plan = stage_plan.GWExecutionPlan(
        device_budget_bytes=32 * gib,
        card_bytes=40 * gib,
        host_ram_bytes=256 * gib,
        mesh_shape=(2, 2),
    ).with_stage(plan_anchored)
    assert exec_plan.for_stage("screening") is plan_anchored
    assert exec_plan.for_stage("unknown") is None

    # 3. Prove room_cap() and entry_room_override NEVER call memory.room();
    #    and entry_room_override=None calls memory.room(bucketed=False) AT MOST ONCE!
    calls: list[bool] = []

    def _spy_room(*, bucketed: bool = True) -> int:
        calls.append(bool(bucketed))
        return 16 * gib

    monkeypatch.setattr(lx_memory, "room", _spy_room)

    cap = plan_anchored.room_cap(0.25, floor_bytes=1 << 20)
    assert cap == 3 * gib
    assert calls == []

    _ = stage_plan.plan_stage_memory(
        "override_no_probe",
        mesh_xy=mesh,
        role_bytes={f"r{i}": 1 * gib for i in range(8)},
        entry_room_override=16 * gib,
        host_budget_override=64 * gib,
        execution_plan=exec_plan,
    )
    assert calls == []

    p_live = stage_plan.plan_stage_memory(
        "single_entry_probe",
        mesh_xy=mesh,
        role_bytes={f"r{i}": 1 * gib for i in range(10)},
        host_budget_override=64 * gib,
        execution_plan=exec_plan,
    )
    assert calls == [False]  # EXACTLY ONE snapshot at stage entry with bucketed=False!
    assert p_live.budget_bytes == 32 * gib
    assert p_live.entry_room_bytes == 16 * gib
    assert p_live.bucketed_room_bytes == int(lx_memory.bucket(16 * gib))


def test_ast_zero_memory_room_in_loops_and_banned_primitives():
    root = Path(__file__).resolve().parents[2]
    for rel in ("src/common/q_store.py", "src/common/stage_plan.py"):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)

        # No memory.room() inside any for / while loop
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "room":
                        raise AssertionError(f"{rel}:{sub.lineno} calls .room() inside a loop")

        # Zero raw device_put / copy_to_host_async / make_array_from_* / os.pread / os.pwrite / ThreadPoolExecutor
        for banned in (
            "jax.device_put(",
            ".copy_to_host_async(",
            "make_array_from_",
            "os.pread(",
            "os.pwrite(",
            "ThreadPoolExecutor(",
        ):
            assert banned not in src, f"{rel} must not contain {banned!r}"


def test_rule_e_in_loop_memory_probe_controls():
    """Verify AST Rule E catches direct & aliased in-loop room/host probes and allows hoisted snapshots."""
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    lint_path = root / "tools/lint/test_collective_determinism_lint.py"
    spec = importlib.util.spec_from_file_location("_rule_e_lint", lint_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    bad_src = (
        "from lxkit import memory as _m\n"
        "from common.gpu_utils import shared_device_room as _sdr, host_bytes_per_process as _hbp\n"
        "def f(items):\n"
        "    for it in items:\n"
        "        r = _m.room(bucketed=False)\n"
        "        rn = _m.room_or_none(bucketed=False)\n"
        "        sr = _sdr('stage')\n"
        "        hb = _hbp(0.8)\n"
        "    while _m.room() > 0:\n"
        "        break\n"
        "    return r, rn, sr, hb\n"
    )
    hits = mod.scan_in_loop_memory_probes(bad_src, "src/gw/synthetic_bad.py")
    assert [ln for ln, *_ in hits] == [5, 6, 7, 8, 9], hits

    good_src = (
        "from common.stage_plan import plan_stage_memory\n"
        "def g(items, mesh):\n"
        "    sp = plan_stage_memory('stage', mesh_xy=mesh)\n"
        "    out = []\n"
        "    for it in items:\n"
        "        out.append((it, sp.entry_room_bytes, sp.host_budget_bytes))\n"
        "    return out\n"
    )
    assert mod.scan_in_loop_memory_probes(good_src, "src/gw/synthetic_good.py") == []


def test_hoisted_room_bytes_bypass_live_memory_room(monkeypatch):
    """Verify hoisted room_bytes / stage_plan skips live memory.room() across GW/BSE/common helpers."""
    from types import SimpleNamespace
    from lxkit import memory as lx_memory
    from common import collectives, q_store, stage_plan
    from bse import bse_solve, w_ladder
    from gw import gw_jax, ppm_accumulators

    mesh = _make_mesh_2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    # 1. Fail-loud spy on lxkit.memory.room
    def _boom_room(*_a, **_kw):
        raise AssertionError("live lxkit.memory.room() must not be called when room_bytes is hoisted")

    monkeypatch.setattr(lx_memory, "room", _boom_room)
    saved_run = dict(lx_memory._RUN)
    lx_memory._RUN["budget"] = float(16 << 30)
    try:
        # 2. bse_solve._price_davidson_basis with explicit room_bytes
        x0 = jnp.zeros((2, 4, 4, 2), dtype=jnp.complex128)
        bse_solve._price_davidson_basis(8, x0, mesh, room_bytes=(8 << 30))

        # 3. w_ladder._choose_gmres_batch_size with explicit room_bytes
        dq = {"n_cond_pad": 4, "n_val_pad": 4, "nkx": 2, "nky": 1, "nkz": 1}
        b_sz = w_ladder._choose_gmres_batch_size(dq, mesh, 16, room_bytes=(8 << 30))
        assert 1 <= b_sz <= 16

        # 4. ppm_accumulators._run_priced with explicit room_bytes
        prog = jax.jit(lambda: jnp.zeros((2, 4, 4), dtype=jnp.complex128), out_shardings=sh)
        out = ppm_accumulators._run_priced(prog, mesh=mesh, label="test_hoisted_room", room_bytes=(8 << 30))
        assert tuple(out.shape) == (2, 4, 4)

        # 5. gw_jax._materialize_v_to_device works uniformly on QHostSpill, HostQStore, and DeviceQStore
        arr_dev = collectives.device_put_process_local(
            np.arange(2 * 4 * 4, dtype=np.float64).reshape(2, 4, 4).astype(np.complex128), sh,
        )
        host_spill = collectives.spill_to_q_host(arr_dev, delete=True)
        host_store = q_store.wrap_q_store(host_spill, mesh_xy=mesh)
        box = SimpleNamespace(V_qmunu=host_store)
        mat = gw_jax._materialize_v_to_device(host_store, box)
        assert isinstance(mat, jax.Array)
        assert np.allclose(np.asarray(mat), np.arange(32, dtype=np.float64).reshape(2, 4, 4))
        assert box.V_qmunu is mat
        assert host_spill.is_deleted()

        # DeviceQStore / resident jax.Array is a zero-copy pass-through
        dev_store = q_store.wrap_q_store(mat, mesh_xy=mesh)
        assert gw_jax._materialize_v_to_device(dev_store, box) is dev_store
        assert gw_jax._materialize_v_to_device(mat, box) is mat
    finally:
        lx_memory._RUN.clear()
        lx_memory._RUN.update(saved_run)
