"""Wave 4 parallel I/O, Lustre striping, 2D/1D slab, and zero-lambda regression gates."""
import runtime  # noqa: F401 — must precede jax

import ast
import os
from pathlib import Path
from unittest import mock

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires at least 4 devices for 2x2 mesh")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _shared_dir(tmp_path: Path, tag: str) -> Path:
    from common.collectives import process_count, rank0_read
    if process_count() <= 1:
        return tmp_path
    return Path(rank0_read(f"w4_test_shared_dir/{tag}", stage=f"w4_test_dir.{tag}",
                           read=lambda: str(tmp_path)))


def test_size_aware_stripe_policy(monkeypatch):
    from file_io.commit_state import (
        _STRIPE_UNIT_MAX,
        _STRIPE_UNIT_MIN,
        size_aware_stripe_policy,
    )

    monkeypatch.delenv("LORRAX_PHDF5_STRIPE_COUNT", raising=False)
    monkeypatch.delenv("LORRAX_PHDF5_STRIPE_SIZE_FS", raising=False)

    # Tiny metadata/checkpoint files never waste multiple OSTs, even at high P.
    assert size_aware_stripe_policy(64, 10_000) == (1, _STRIPE_UNIT_MIN)
    assert size_aware_stripe_policy(256, (4 << 20) - 1) == (1, _STRIPE_UNIT_MIN)

    # Medium files cap stripe count to ceil(bytes / unit).
    assert size_aware_stripe_policy(64, 12 << 20) == (3, _STRIPE_UNIT_MAX)

    # Large serial/low-rank files scale up stripes by size so high-P parallel reads fly.
    c_2g, u_2g = size_aware_stripe_policy(1, 2 << 30)
    assert c_2g == 32 and u_2g == _STRIPE_UNIT_MAX
    c_10g, u_10g = size_aware_stripe_policy(4, 10 << 30)
    assert c_10g == 64 and u_10g == _STRIPE_UNIT_MAX

    # Operator env overrides always win; 0 disables striping; negative refuses.
    monkeypatch.setenv("LORRAX_PHDF5_STRIPE_COUNT", "0")
    assert size_aware_stripe_policy(64, 4 << 30)[0] == 0
    monkeypatch.setenv("LORRAX_PHDF5_STRIPE_COUNT", "8")
    assert size_aware_stripe_policy(64, 10_000)[0] == 8
    monkeypatch.setenv("LORRAX_PHDF5_STRIPE_COUNT", "-1")
    with pytest.raises(ValueError, match="refused"):
        size_aware_stripe_policy(64, 1 << 30)


def test_is_lustre_path_and_prestripe_new_file(tmp_path, monkeypatch):
    from file_io import commit_state as cs

    mounts = (
        ("/", "ext4"),
        ("/pscratch", "lustre"),
        ("/pscratch/local", "tmpfs"),
    )
    assert cs._is_lustre_path("/pscratch/sd/j/run/bsemat.h5", mounts=mounts) is True
    assert cs._is_lustre_path("/pscratch/local/tmp.h5", mounts=mounts) is False
    assert cs._is_lustre_path("/tmp/local.h5", mounts=mounts) is False

    # Outside Lustre, prestripe_new_file is a safe no-op.
    non_lustre = tmp_path / "plain.h5"
    with mock.patch.object(cs, "_is_lustre_path", return_value=False):
        assert cs.prestripe_new_file(non_lustre, expected_bytes=1 << 30) is None

    # On Lustre, stale file is unlinked and native ioctl receives size-aware policy.
    monkeypatch.delenv("LORRAX_PHDF5_STRIPE_COUNT", raising=False)
    monkeypatch.delenv("LORRAX_PHDF5_STRIPE_SIZE_FS", raising=False)
    lustre_target = tmp_path / "bsemat.h5"
    lustre_target.write_bytes(b"stale")
    recorded = []

    def _fake_ioctl(path, count, unit):
        recorded.append((path, count, unit))
        Path(path).touch()
        return True

    with mock.patch.object(cs, "_is_lustre_path", return_value=True), \
            mock.patch.object(cs, "_create_striped_inode_ioctl", side_effect=_fake_ioctl):
        got = cs.prestripe_new_file(lustre_target, expected_bytes=2 << 30, nranks=4)
    assert got == (32, cs._STRIPE_UNIT_MAX)
    assert recorded == [(str(lustre_target), 32, cs._STRIPE_UNIT_MAX)]
    assert lustre_target.stat().st_size == 0


def test_rank0_read_payload_codec_and_collective_roundtrip(tmp_path):
    from file_io.commit_state import (
        _decode_payload,
        _encode_payload,
        rank0_read_payload,
    )

    rng = np.random.default_rng(7)
    big = rng.standard_normal((1024, 2)) + 1j * rng.standard_normal((1024, 2))
    sample = {
        "none": None,
        "flag": True,
        "int": 42,
        "float": 3.141592653589793,
        "text": "hello",
        "raw": b"\x00\x01\xff",
        "cplx": 1.25 - 2.5j,
        "dtype": np.dtype("complex128"),
        "small_nd": np.array([[1, 2], [3, 4]], dtype=np.int32),
        "big_nd": big,
        "empty_nd": np.zeros((0, 3), dtype=np.float64),
        "obj_nd": np.array(["a", "b"], dtype=object),
        "np_scalar": np.float32(1.5),
        "np_bool": np.bool_(False),
        "tup": (1, "two", (3, 4)),
        "int_key_dict": {0: "charge", 1: "current"},
        "tag_collision": {"__t__": "user_val", "x": 1},
    }
    rt = _decode_payload(_encode_payload(sample))
    assert rt["none"] is None
    assert rt["flag"] is True and rt["int"] == 42
    assert rt["float"] == sample["float"]
    assert rt["text"] == "hello" and rt["raw"] == b"\x00\x01\xff"
    assert rt["cplx"] == sample["cplx"]
    assert rt["dtype"] == np.dtype("complex128")
    assert np.array_equal(rt["small_nd"], sample["small_nd"])
    assert rt["small_nd"].dtype == np.int32
    assert np.array_equal(rt["big_nd"], big) and rt["big_nd"].dtype == np.complex128
    assert rt["empty_nd"].shape == (0, 3) and rt["empty_nd"].dtype == np.float64
    assert list(rt["obj_nd"]) == ["a", "b"]
    assert isinstance(rt["np_scalar"], np.float32) and rt["np_scalar"] == np.float32(1.5)
    assert rt["np_bool"] is False
    assert rt["tup"] == (1, "two", (3, 4))
    assert rt["int_key_dict"] == {0: "charge", 1: "current"}
    assert rt["tag_collision"] == {"__t__": "user_val", "x": 1}

    # Collective rank0_read_payload call + exception propagation.
    mesh = _mesh_2x2()
    shared = _shared_dir(tmp_path, "codec")
    marker = shared / "dummy.h5"
    out = rank0_read_payload(
        str(marker), stage="test.w4.codec", read=lambda: sample, mesh=mesh)
    assert np.array_equal(out["big_nd"], big)

    with pytest.raises(ValueError, match="expected refusal"):
        rank0_read_payload(
            str(marker), stage="test.w4.err",
            read=lambda: (_ for _ in ()).throw(ValueError("expected refusal")),
            mesh=mesh)


def test_file_order_read_plan_2d_grid_and_slab_roundtrip(tmp_path):
    from file_io._slab_io_ffi import _file_order_read_plan
    from file_io.slab_io import SlabIO

    mesh = _mesh_2x2()

    # Plan test: nq=2 < P=4 with P(None, 'x', 'y') on a realistic 2D matrix
    # must select the file-order row plan (axis k=1, full carrier rows=1024)
    # instead of returning None (strided 2D collective hyperslab).
    plan = _file_order_read_plan(
        (2, 1024, 1024),
        (2, 1023, 1023),
        P(None, "x", "y"),
        16,
        mesh,
        (2, 1023, 1023),
    )
    assert plan is not None
    axis, rows, lead = plan
    assert axis == 1
    assert rows == 1024  # whole sharded carrier preserves x-rank row coordinates
    assert lead >= 1

    # Full SlabIO write + read round-trip for both small and file-order-sized
    # (> min_run) 2D padded slabs exercising _read_file_rows end-to-end.
    from common.collectives import barrier, gather_to_host
    shared = _shared_dir(tmp_path, "slab2d")
    rng = np.random.default_rng(13)
    path = str(shared / "slab2d.h5")
    ref_full = rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))
    ref_pad = rng.standard_normal((2, 510, 510)) + 1j * rng.standard_normal((2, 510, 510))
    with SlabIO(path, mode="w", mesh=mesh) as io:
        io.create_dataset("full2d", shape=(3, 8, 8), dtype=np.complex128)
        io.create_dataset("pad2d", shape=(2, 510, 510), dtype=np.complex128)
        io.write_slab("full2d", ref_full)
        io.write_slab("pad2d", ref_pad)

    with SlabIO(path, mode="r", mesh=mesh) as io:
        got_full = io.read_slab(
            "full2d", shape=(3, 8, 8), dtype=np.complex128,
            mesh=mesh, partition_spec=P(None, "x", "y"))
        got_pad = io.read_slab(
            "pad2d", shape=(2, 512, 512), dtype=np.complex128,
            mesh=mesh, partition_spec=P(None, "x", "y"))

    got_full_h = gather_to_host(got_full)
    got_pad_h = gather_to_host(got_pad)
    barrier("w4_slab2d_done")
    assert np.array_equal(got_full_h, ref_full)
    assert np.array_equal(got_pad_h[:, :510, :510], ref_pad)
    assert np.all(got_pad_h[:, 510:, :] == 0)
    assert np.all(got_pad_h[:, :, 510:] == 0)


def _write_synthetic_zeta_gflat(path, data, *, fft_grid=(4, 4, 4)):
    nq, n_rmu, ngkmax = data.shape
    with h5py.File(path, "w") as f:
        mf = f.create_group("mf_header")
        mf.create_dataset("versionnumber", data=np.int32(1))
        mf.create_dataset("flavor", data=np.int32(2))
        kp = mf.create_group("kpoints")
        kp.create_dataset("nspin", data=np.int32(1))
        kp.create_dataset("nspinor", data=np.int32(1))
        kp.create_dataset("nrk", data=np.int32(nq))
        kp.create_dataset("mnband", data=np.int32(4))
        kp.create_dataset("ngkmax", data=np.int32(ngkmax))
        kp.create_dataset("ecutwfc", data=np.float64(10.0))
        kp.create_dataset("kgrid", data=np.array([nq, 1, 1], dtype=np.int32))
        kp.create_dataset("shift", data=np.zeros(3, dtype=np.float64))
        kp.create_dataset("ngk", data=np.full(nq, ngkmax, dtype=np.int32))
        kp.create_dataset("ifmin", data=np.ones((1, nq), dtype=np.int32))
        kp.create_dataset("ifmax", data=np.full((1, nq), 2, dtype=np.int32))
        kp.create_dataset("w", data=np.full(nq, 1.0 / nq, dtype=np.float64))
        kp.create_dataset("rk", data=np.zeros((nq, 3), dtype=np.float64))
        kp.create_dataset("el", data=np.zeros((1, nq, 4), dtype=np.float64))
        kp.create_dataset("occ", data=np.ones((1, nq, 4), dtype=np.float64))
        gs = mf.create_group("gspace")
        gs.create_dataset("ng", data=np.int32(ngkmax))
        gs.create_dataset("ecutrho", data=np.float64(40.0))
        gs.create_dataset("FFTgrid", data=np.array(fft_grid, dtype=np.int32))
        sy = mf.create_group("symmetry")
        mtrx = np.zeros((48, 3, 3), dtype=np.int32)
        mtrx[0] = np.eye(3, dtype=np.int32)
        sy.create_dataset("ntran", data=np.int32(1))
        sy.create_dataset("cell_symmetry", data=np.int32(0))
        sy.create_dataset("mtrx", data=mtrx)
        sy.create_dataset("tnp", data=np.zeros((48, 3), dtype=np.float64))
        cr = mf.create_group("crystal")
        cr.create_dataset("celvol", data=np.float64(100.0))
        cr.create_dataset("recvol", data=np.float64((2 * np.pi) ** 3 / 100.0))
        cr.create_dataset("alat", data=np.float64(1.0))
        cr.create_dataset("blat", data=np.float64(2 * np.pi))
        cr.create_dataset("nat", data=np.int32(1))
        cr.create_dataset("avec", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("bvec", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("adot", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("bdot", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("atyp", data=np.array([1], dtype=np.int32))
        cr.create_dataset("apos", data=np.zeros((1, 3), dtype=np.float64))

        ih = f.create_group("isdf_header")
        ih.create_dataset("density", data="scalar")
        ih.create_dataset("vertex_mu_L", data=np.int32(0))
        ih.create_dataset("zeta_is_done", data=np.bool_(True))
        ih.create_dataset("zeta_layout", data="G_flat")
        ih.create_dataset("ngkmax", data=np.int32(ngkmax))
        ih.create_dataset("ngk", data=np.full(nq, ngkmax, dtype=np.int32))
        ih.create_dataset("gvec_components", data=np.zeros((nq, 3, ngkmax), dtype=np.int32))
        ih.create_dataset("zeta_cutoff_ry", data=np.float64(10.0))
        cen = ih.create_group("centroids")
        cen.create_dataset("r_mu_fft_idx", data=np.zeros((n_rmu, 3), dtype=np.int32))
        cen.create_dataset("r_mu_crystal", data=np.zeros((n_rmu, 3), dtype=np.float64))

        f.create_dataset("zeta_q_G", data=data)


def test_zeta_loader_noncontiguous_union_read(tmp_path):
    from common.collectives import barrier, gather_to_host, process_rank
    from zeta_loader import ZetaLoader

    mesh = _mesh_2x2()
    shared = _shared_dir(tmp_path, "zeta")
    rng = np.random.default_rng(19)
    data = rng.standard_normal((5, 6, 4)) + 1j * rng.standard_normal((5, 6, 4))
    path = shared / "zeta_q.h5"
    if process_rank() == 0:
        _write_synthetic_zeta_gflat(path, data)
    barrier("w4_zeta_write")

    spec = P(None, ("x", "y"), None)
    with ZetaLoader(path, mesh=mesh) as zl:
        # Ascending non-contiguous + padded mu (8 > 6).
        asc = zl._read_g_flat_disk(
            q_indices=np.array([0, 2, 4], dtype=np.int64),
            mu_lo=0, mu_count=8, partition_spec=spec)
        asc_h = gather_to_host(asc)
        assert asc_h.shape == (3, 8, 4)
        assert np.array_equal(asc_h[:, :6, :], data[[0, 2, 4]])
        assert np.all(asc_h[:, 6:, :] == 0)

        # Unsorted with duplicates.
        dup = zl._read_g_flat_disk(
            q_indices=np.array([4, 1, 4, 0], dtype=np.int64),
            mu_lo=0, mu_count=8, partition_spec=spec)
        dup_h = gather_to_host(dup)
        assert dup_h.shape == (4, 8, 4)
        assert np.array_equal(dup_h[:, :6, :], data[[4, 1, 4, 0]])
        assert np.all(dup_h[:, 6:, :] == 0)
    barrier("w4_zeta_done")


def test_wfn_loader_symmorphic_phase_skip_and_eager_parent_dedup(tmp_path):
    from wfn_loader import WfnLoader

    # Build a minimal symmorphic WFN with inversion symmetry (2 ops, tnp=0),
    # 1 IBZ k-point at (0.25, 0, 0) unfolding to 2 full-BZ k-points.
    path = tmp_path / "WFN_sym.h5"
    ngk_k = 3
    nbands = 2
    coeffs = np.zeros((nbands, 1, ngk_k, 2), dtype=np.float64)
    coeffs[..., 0] = np.arange(1, nbands * ngk_k + 1).reshape(nbands, 1, ngk_k)
    coeffs[..., 1] = -0.5 * coeffs[..., 0]
    gvecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int32)
    mtrx = np.zeros((48, 3, 3), dtype=np.int32)
    mtrx[0] = np.eye(3, dtype=np.int32)
    mtrx[1] = -np.eye(3, dtype=np.int32)

    with h5py.File(path, "w") as f:
        mf = f.create_group("mf_header")
        mf.create_dataset("versionnumber", data=np.int32(1))
        mf.create_dataset("flavor", data=np.int32(2))
        kp = mf.create_group("kpoints")
        kp.create_dataset("nspin", data=np.int32(1))
        kp.create_dataset("nspinor", data=np.int32(1))
        kp.create_dataset("nrk", data=np.int32(1))
        kp.create_dataset("mnband", data=np.int32(nbands))
        kp.create_dataset("ngkmax", data=np.int32(ngk_k))
        kp.create_dataset("ecutwfc", data=np.float64(10.0))
        kp.create_dataset("kgrid", data=np.array([2, 1, 1], dtype=np.int32))
        kp.create_dataset("shift", data=np.array([0.5, 0.0, 0.0], dtype=np.float64))
        kp.create_dataset("ngk", data=np.array([ngk_k], dtype=np.int32))
        kp.create_dataset("ifmin", data=np.ones((1, 1), dtype=np.int32))
        kp.create_dataset("ifmax", data=np.ones((1, 1), dtype=np.int32))
        kp.create_dataset("w", data=np.array([1.0], dtype=np.float64))
        kp.create_dataset("rk", data=np.array([[0.25, 0.0, 0.0]], dtype=np.float64))
        kp.create_dataset("el", data=np.array([[[0.0, 1.0]]], dtype=np.float64))
        kp.create_dataset("occ", data=np.array([[[1.0, 0.0]]], dtype=np.float64))
        gs = mf.create_group("gspace")
        gs.create_dataset("ng", data=np.int32(ngk_k))
        gs.create_dataset("ecutrho", data=np.float64(40.0))
        gs.create_dataset("FFTgrid", data=np.array([4, 4, 4], dtype=np.int32))
        sy = mf.create_group("symmetry")
        sy.create_dataset("ntran", data=np.int32(2))
        sy.create_dataset("cell_symmetry", data=np.int32(0))
        sy.create_dataset("mtrx", data=mtrx)
        sy.create_dataset("tnp", data=np.zeros((48, 3), dtype=np.float64))
        cr = mf.create_group("crystal")
        cr.create_dataset("celvol", data=np.float64(100.0))
        cr.create_dataset("recvol", data=np.float64((2 * np.pi) ** 3 / 100.0))
        cr.create_dataset("alat", data=np.float64(1.0))
        cr.create_dataset("blat", data=np.float64(2 * np.pi))
        cr.create_dataset("nat", data=np.int32(1))
        cr.create_dataset("avec", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("bvec", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("adot", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("bdot", data=np.eye(3, dtype=np.float64))
        cr.create_dataset("atyp", data=np.array([1], dtype=np.int32))
        cr.create_dataset("apos", data=np.zeros((1, 3), dtype=np.float64))
        w = f.create_group("wfns")
        w.create_dataset("gvecs", data=gvecs)
        w.create_dataset("coeffs", data=coeffs)

    wfn = WfnLoader(path, backend="eager")
    try:
        # 1. Symmorphic _host_phase_rows_for_full_k returns None without touching G-vecs.
        with mock.patch.object(wfn, "get_gvec_nk", side_effect=AssertionError("should not read gvecs")):
            assert wfn._host_phase_rows_for_full_k(np.array([0, 1], dtype=np.int32)) is None

        # 2. _eager_build reads the single IBZ parent ONCE for both full-BZ children.
        reads = [0]
        orig_ds = wfn._coeffs_ds

        class _CountingDs:
            def __getitem__(self, key):
                reads[0] += 1
                return orig_ds[key]

        wfn._coeffs_ds = _CountingDs()
        with mock.patch.object(wfn, "get_gvec_nk", side_effect=AssertionError("should not read gvecs")):
            out = wfn._eager_build(
                b_lo=0, b_hi=nbands,
                k_idxs=np.array([0, 1], dtype=np.int64),
                unfold=True, nb_padded=nbands)
        assert reads[0] == 1
        expected = coeffs[..., 0] + 1j * coeffs[..., 1]
        assert np.array_equal(out[0], expected)
        assert np.array_equal(out[1], expected)
    finally:
        wfn.close()


def test_zero_jit_or_shard_map_lambdas_in_io_tree():
    repo = Path(__file__).resolve().parents[1]
    bad = []
    for root in ("src/file_io", "services/wfn_loader/src", "services/zeta_loader/src"):
        for py_path in sorted((repo / root).rglob("*.py")):
            tree = ast.parse(py_path.read_text(), str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = ast.unparse(node.func)
                    if fn.endswith(("jit", "shard_map")) and any(
                            isinstance(arg, ast.Lambda) for arg in node.args):
                        bad.append((str(py_path.relative_to(repo)), node.lineno, fn))
    assert bad == [], f"Found forbidden jit/shard_map lambdas: {bad}"
