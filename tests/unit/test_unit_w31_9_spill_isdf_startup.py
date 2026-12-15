"""Wave 31.9 Feynman Closure Builder F3 unit tests: spill guards, Stage-1 speedups, QR/refine, 64k startup.

Covers every P0/P1 fix landed by F3:
  1. A6: QDiskSpill / ZDiskSpill / RankLocalScratchFile `.scratch_dir` property,
     non-tmpfs `tmp_dir` silent-fallback refusal, node-aggregate `tmpfs` vs `MemAvailable`,
     and explicit `scratch_dir` propagation at all spill call sites.
  2. A7: Unified global `_PROMISED` ledger shared by `RankLocalScratchFile` and `StreamedBank`,
     clean decrement on close/GC/release, and `os.statvfs` free-space preflight (`GATE`).
  3. F1-4A: `_cct_column_sizing` exact division (no power-of-2 halving waste) + smooth orbit step-down.
  4. F1-4B: `_factor_c_q_face` batched `B_q = k * P` chunks for `QHostSpill`/`QDiskSpill`
     with exact parity vs 1-q (including padded tail) and seamless `B_q = 1` fallback for huge M.
  5. F3-P2-2: `v_q_g_flat._make_q_tile_kernel` bounds-guarded tail scatter + zero-padded tail tile reuse.
  6. F4-B4: `sigma_pole_source.MemoryPoleSource` CPU pole-reduction & `summarize_host_staged`
     streaming `QDiskSpill` / `QDiskSpillRowView` via `get_slot_host` + 1-slot `prefetch` (0 GPU H2D).
  7. F2-P0-5: `refine_sketch._qr_q_reduced` canonical `diag(R) >= 0` sign parity across cuSOLVER/LAPACK,
     `block_mix` prefix nesting, and multi-rank GPU/CPU fallback agreement.
  8. F3-P0-3 & F2-P2-3: `refine_face` power-of-2 `n_q_bucket` padding (ignoring padded slots) and
     quantized `{512 MiB, 1 GiB, 2 GiB, 4 GiB}` all-q scratch cap from static `setup["room"]`.
  9. F4-A8: `WfnLoader.gvecs` 1-broadcast IBZ G-table fetch via `_broadcast_gvecs_all_rank0` on P > 1.
 10. F4-A9: `map_full_kpoints_to_irreducible` 3D periodic cell-bucket hash exact parity vs brute force
     (tie-breaks, shifted/non-uniform grids, wrap boundaries, coarse/large tolerances) & 20^3 speed.
 11. F4-A10: `SymMaps.trivial_view()` keeps `kq_map`, `kqfull_map`, and `all_unfolded_qpt_ids` lazy
     with 0-byte eager allocation and exact lazy sharing/copy semantics.
 12. F2-P2-1: `orbit_syms.permutation_orbit_labels` int64/uint64 overflow check before `int32` cast.
"""
from __future__ import annotations

import errno
import gc
import os
from pathlib import Path
import time
from types import SimpleNamespace
import warnings

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

FIXTURE = Path(__file__).resolve().parents[1] / "hsuite" / "fixture" / "WFN.h5"


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = jax.devices("cpu")
    assert len(devs) >= 4, f"Need >= 4 emulated CPU devices, got {len(devs)}"
    return Mesh(np.asarray(devs[:4]).reshape(shape), ("x", "y"))


# ===========================================================================
# 1. A6: QDiskSpill / ZDiskSpill .scratch_dir property & tmpfs guards
# ===========================================================================


def test_a6_disk_spill_scratch_dir_property_and_tmpfs_guards(tmp_path):
    from common import collectives as coll
    from file_io._rank_local_scratch import (
        RankLocalScratchFile,
        _PROMISED_TMPFS,
        validate_scratch_dir,
    )
    from file_io._slab_io_contig import ZDiskSpill
    from isdf.core import _identity_pad_block_diagonal

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sdir = tmp_path / "lustre_like"
    sdir.mkdir()
    sdir_str = os.path.abspath(str(sdir))

    # QDiskSpill, ZDiskSpill, and RankLocalScratchFile all expose .scratch_dir publicly.
    with coll.allocate_q_disk_spill((2, 8, 8), np.complex128, sh3, scratch_dir=sdir_str, tag="prop_q") as qsp:
        assert qsp.scratch_dir == sdir_str
        assert getattr(qsp, "scratch_dir", None) == sdir_str
        assert qsp._scratch.scratch_dir == sdir_str
        # Write dummy slots and verify _identity_pad_block_diagonal propagates scratch_dir cleanly!
        ones = coll.device_put_process_local(np.ones((2, 8, 8), dtype=np.complex128), sh3)
        coll.write_q_host_slice(qsp, 0, ones, delete=True)
        qsp.flush(agree=True)
        padded = _identity_pad_block_diagonal(qsp, n_rmu_logical=6, mesh_xy=mesh, donate=False)
        try:
            assert coll.is_disk_spill(padded)
            assert padded.scratch_dir == sdir_str
        finally:
            padded.close(suppress_error=True)

    with ZDiskSpill(
        n_batch=1, n_Gt=2, Q=1, c=4, g_tile=4,
        local_devices=list(mesh.local_devices[:1]),
        scratch_dir=sdir_str, tag="prop_z",
    ) as zsp:
        assert zsp.scratch_dir == sdir_str
        assert getattr(zsp, "scratch_dir", None) == sdir_str

    # validate_scratch_dir refuses silent fallback to tmpfs whenever a non-tmpfs tmp_dir is provided.
    tmpfs_dir = str(tmp_path / "ram_tmp")
    os.makedirs(tmpfs_dir, exist_ok=True)
    disk_dir = str(tmp_path / "disk_tmp")
    os.makedirs(disk_dir, exist_ok=True)
    mounts = ((tmpfs_dir, "tmpfs"), (disk_dir, "lustre"), ("/", "ext4"))

    # Explicit small spill on tmpfs with NO non-tmpfs tmp_dir passes when MemAvailable is ample.
    assert validate_scratch_dir(
        tmpfs_dir, 16 << 20, mounts=mounts, mem_available_bytes=4 << 30,
    ) == os.path.abspath(tmpfs_dir)

    # Same tmpfs path refused when a non-tmpfs tmp_dir is provided!
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
        validate_scratch_dir(
            tmpfs_dir, 4096, mounts=mounts, tmp_dir=disk_dir, mem_available_bytes=4 << 30,
        )

    # Node-aggregate promised tmpfs bytes exceeding 50% of MemAvailable is refused!
    with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
        validate_scratch_dir(
            tmpfs_dir, 64 << 20, mounts=mounts, mem_available_bytes=100 << 20,
        )

    # Multiple small tmpfs spills accumulate into _PROMISED_TMPFS and trip MemAvailable check.
    sc1 = RankLocalScratchFile(
        scratch_dir=tmpfs_dir, tag="t1", total_bytes=40 << 20, mounts=mounts,
    )
    try:
        sc1.ensure_open()
        assert _PROMISED_TMPFS[0] >= (40 << 20)
        with pytest.raises(RuntimeError, match="GATE rank_local_scratch_on_tmpfs"):
            validate_scratch_dir(
                tmpfs_dir, 40 << 20, mounts=mounts, mem_available_bytes=120 << 20,
            )
    finally:
        sc1.close()
    assert _PROMISED_TMPFS[0] == 0


# ===========================================================================
# 2. A7: Shared _PROMISED ledger & statvfs free-space preflight
# ===========================================================================


def test_a7_shared_promised_ledger_and_statvfs_preflight(tmp_path, monkeypatch):
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_rank as srank

    # Single shared _PROMISED and _PROMISE_LOCK across RankLocalScratchFile & StreamedBank.
    assert srank._PROMISED is rls._PROMISED
    assert srank._PROMISE_LOCK is rls._PROMISE_LOCK

    base_promised = rls.promised_scratch_bytes()

    # Opening sparse RankLocalScratchFile increments _PROMISED; close() decrements cleanly.
    sc = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="prom_a", total_bytes=64 * 4096, use_fallocate=False,
    )
    sc.ensure_open()
    assert rls.promised_scratch_bytes() == base_promised + 64 * 4096
    # Resetting updates _PROMISED cleanly.
    sc.reset(16 * 4096, agree=False)
    assert rls.promised_scratch_bytes() == base_promised + 16 * 4096
    sc.close()
    assert rls.promised_scratch_bytes() == base_promised

    # GC finalizer also decrements _PROMISED cleanly if close() is skipped.
    sc_gc = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="prom_gc", total_bytes=32 * 4096, use_fallocate=False,
    )
    sc_gc.ensure_open()
    assert rls.promised_scratch_bytes() == base_promised + 32 * 4096
    del sc_gc
    gc.collect()
    assert rls.promised_scratch_bytes() == base_promised

    # StreamedBank + RankLocalScratchFile share ledger with zero double counting.
    mesh = _mesh4((2, 2))
    segs = ((4, 4, ((0, 0, 0, 0, 4, 4),)),)
    with srank.StreamedBank(
        mesh, root=tmp_path, label="shared_prom", kind="file",
        n_out=2, q=1, segments=segs, tile=(4, 4),
    ) as bank:
        assert bank.fits is True
        after_bank = rls.promised_scratch_bytes()
        assert after_bank == base_promised + bank.promised
    assert rls.promised_scratch_bytes() == base_promised

    # statvfs preflight raises actionable ENOSPC GATE when disk space is genuinely insufficient.
    fake_stat = SimpleNamespace(f_bavail=10, f_frsize=4096)  # 40 KiB free
    monkeypatch.setattr(os, "statvfs", lambda _p: fake_stat)
    sc_big = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="enospc", total_bytes=128 * 4096, use_fallocate=False,
    )
    with pytest.raises(OSError, match="GATE rank_local_scratch_space") as exc_info:
        sc_big.ensure_open(record_err=False)
    assert exc_info.value.errno == errno.ENOSPC
    sc_big.close(suppress_error=True)

    # Promised bytes from an already-open sparse spill are subtracted from statvfs free space!
    fake_stat_100k = SimpleNamespace(f_bavail=25, f_frsize=4096)  # 100 KiB free
    monkeypatch.setattr(os, "statvfs", lambda _p: fake_stat_100k)
    sc_p1 = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="p1", total_bytes=16 * 4096, use_fallocate=False,
    )
    sc_p2 = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="p2", total_bytes=16 * 4096, use_fallocate=False,
    )
    try:
        sc_p1.ensure_open(record_err=False)  # 64 KiB <= 100 KiB -> OK
        with pytest.raises(OSError, match="GATE rank_local_scratch_space"):
            sc_p2.ensure_open(record_err=False)  # 64 + 64 = 128 KiB > 100 KiB -> GATE!
    finally:
        sc_p1.close(suppress_error=True)
        sc_p2.close(suppress_error=True)
    assert rls.promised_scratch_bytes() == base_promised


# ===========================================================================
# 3. F1-4A: _cct_column_sizing exact division (no power-of-2 halving waste)
# ===========================================================================


def test_f1_4a_cct_column_sizing_exact_division(monkeypatch):
    from isdf import core as isdf_core
    from lxkit import memory

    mesh = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)

    class _FakePlan:
        def __init__(self, cols: int, orbit_bump: int = 0):
            self.cols = cols
            self.orbit_bump = orbit_bump

        def cct_column_shape(self, width: int):
            w = max(1, int(width))
            # Simulate slight orbit-packing bump when orbit_bump > 0
            eff = min(self.cols, w + self.orbit_bump) if w < self.cols else self.cols
            return (-(-self.cols // max(1, eff)), eff)

    # Fe 20^3-like parameters: columns=512, stream_tile=True -> exact division yields ~75, NOT 32!
    monkeypatch.setattr(memory, "room", lambda: 60 << 30)
    # Choose np_, mu, nq so per_column_min ~ 57 MB and tile_work_cap = 4 GiB -> ~75 columns fit.
    # per_column_min = 16 * (mu/4) * (2 * np_ * 4 + nq). With mu=2048 -> mu/4=512 -> 8192 * (8*np_ + nq).
    # Want 8192 * (8*np_ + nq) = 57_344_000 => 8*np_ + nq = 7000 => np_=800, nq=600.
    # tile_work_cap = 4 GiB = 4_294_967_296 -> 4_294_967_296 // 57_344_000 = 74!
    plan_clean = _FakePlan(cols=512, orbit_bump=0)
    _, _, _, per_col, _, width = isdf_core._cct_column_sizing(
        plan_clean, mesh, np_=800, ns=2, mu=2048, nk=8000, nq=600,
        itemsize=16, has_partners=False, fft_close=True, eq_win=False,
        mu_r=2048, stream_tile=True,
    )
    expected_exact = (4 << 30) // per_col
    assert expected_exact == 74
    assert width == expected_exact, f"Expected exact width {expected_exact}, got {width} (power-of-2 waste!)"

    # With a 3-column orbit-packing bump, smooth step-down lands at 71 (not halved 37!).
    plan_bumped = _FakePlan(cols=512, orbit_bump=3)
    _, _, _, _, _, width_bumped = isdf_core._cct_column_sizing(
        plan_bumped, mesh, np_=800, ns=2, mu=2048, nk=8000, nq=600,
        itemsize=16, has_partners=False, fft_close=True, eq_win=False,
        mu_r=2048, stream_tile=True,
    )
    assert width_bumped == expected_exact - 3


# ===========================================================================
# 4. F1-4B: _factor_c_q_face batched B_q = k * P parity & huge-M 1-q fallback
# ===========================================================================


def test_f1_4b_factor_c_q_face_batched_bq_parity_and_1q_fallback(tmp_path, monkeypatch):
    from common import collectives as coll
    from isdf import core as isdf_core
    from lxkit import memory

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    GiB = 1 << 30

    # A) Sizing helper: Fe 20^3 (M=8192, P=4/16, room=50 GiB) picks B_q = k*P >= P; huge M=45120 -> 1.
    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    bq_fe = isdf_core._choose_host_spill_eigh_batch(641, 8192, np.complex128, mesh16, 50 * GiB)
    assert bq_fe >= 16 and bq_fe % 16 == 0
    bq_huge = isdf_core._choose_host_spill_eigh_batch(5, 45120, np.complex128, mesh16, 50 * GiB)
    assert bq_huge == 1
    assert isdf_core._choose_host_spill_eigh_batch(641, 8192, np.complex128, mesh16, 50 * GiB, force_1q=True) == 1

    # B) Live parity on (2, 2) mesh with nq=10 (not divisible by P=4 -> full batch + padded tail!)
    rng = np.random.default_rng(31904)
    nq, n_pad, n_log = 10, 12, 10
    C_np = np.zeros((nq, n_pad, n_pad), dtype=np.complex128)
    for q in range(nq):
        A = rng.standard_normal((n_log, n_log)) + 1j * rng.standard_normal((n_log, n_log))
        C_np[q, :n_log, :n_log] = A @ A.conj().T + 0.5 * np.eye(n_log)

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(2 << 30)

    # 1-q reference on QHostSpill
    c_ref_spill = coll.spill_to_q_host(coll.device_put_process_local(C_np, sh3), delete=True)
    B_1q = np.asarray(isdf_core._factor_c_q_face(
        c_ref_spill, mesh, n_log, consume=False, _force_1q_host_spill=True,
    ))
    coll.release_host_spill(c_ref_spill)

    # Batched B_q on QHostSpill (consume=False & return_q_host_spill=False)
    c_host = coll.spill_to_q_host(coll.device_put_process_local(C_np, sh3), delete=True)
    B_batched_host = np.asarray(isdf_core._factor_c_q_face(
        c_host, mesh, n_log, consume=False, _force_1q_host_spill=False,
    ))
    coll.release_host_spill(c_host)

    # Batched B_q on QDiskSpill (consume=True & return_q_host_spill=True)
    c_disk = coll.spill_to_q_disk(
        coll.device_put_process_local(C_np, sh3), delete=True,
        scratch_dir=str(tmp_path), tag="f4b_disk",
    )
    c_disk.flush(agree=True)
    B_disk_spill = isdf_core._factor_c_q_face(
        c_disk, mesh, n_log, consume=True, return_q_host_spill=True,
        use_disk_spill=True, disk_spill_dir=str(tmp_path),
    )
    assert coll.is_disk_spill(B_disk_spill)
    assert B_disk_spill.scratch_dir == os.path.abspath(str(tmp_path))
    B_batched_disk = np.asarray(coll.restore_q_host_spill(B_disk_spill, consume=True))

    # Exact pseudoinverse C^+ = B B^H parity across all 10 q-points (including padded tail q=8,9)!
    for label, B_got in (("QHostSpill", B_batched_host), ("QDiskSpill", B_batched_disk)):
        for q in range(nq):
            cplus_ref = B_1q[q] @ B_1q[q].conj().T
            cplus_got = B_got[q] @ B_got[q].conj().T
            np.testing.assert_allclose(cplus_got, cplus_ref, rtol=1e-11, atol=1e-11, err_msg=f"{label} q={q}")
            np.testing.assert_allclose(
                C_np[q, :n_log, :n_log] @ cplus_got[:n_log, :n_log],
                np.eye(n_log), rtol=1e-10, atol=1e-10, err_msg=f"{label} inverse q={q}",
            )


# ===========================================================================
# 5. F3-P2-2: v_q_g_flat tail-tile zero-pad & bounds-guarded scatter
# ===========================================================================


def test_f3_p2_2_vq_tail_tile_bounds_guarded_scatter():
    from common.collectives import device_put_process_local
    from gw.v_q_g_flat import _make_q_tile_kernel

    mesh = _mesh4((2, 2))
    n_q_ibz, q_tile, n_mu, ngkmax, g_chunk = 5, 4, 8, 12, 6
    rng = np.random.default_rng(31905)

    zeta_np = (rng.standard_normal((n_q_ibz, n_mu, ngkmax))
               + 1j * rng.standard_normal((n_q_ibz, n_mu, ngkmax))).astype(np.complex128)
    v_np = (rng.standard_normal((n_q_ibz, ngkmax))
            + 0.0j).astype(np.complex128)

    z_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    v_sh = NamedSharding(mesh, P(None, None))
    V_sh = NamedSharding(mesh, P(None, "x", "y"))
    g0_sh = NamedSharding(mesh, P(None, "x"))

    # ONE compiled kernel for q_tile=4 handles both tile 0 (4 rows) and padded tail tile 1 (1 live + 3 zero pad).
    kern = _make_q_tile_kernel(mesh, n_mu, n_mu, ngkmax, g_chunk, q_tile, write_g0=True, same_zeta=True)
    V_acc = device_put_process_local(np.zeros((n_q_ibz, n_mu, n_mu), dtype=np.complex128), V_sh)
    g0_acc = device_put_process_local(np.zeros((n_q_ibz, n_mu), dtype=np.complex128), g0_sh)

    for q0 in range(0, n_q_ibz, q_tile):
        qn = min(q_tile, n_q_ibz - q0)
        z_pad = np.zeros((q_tile, n_mu, ngkmax), dtype=np.complex128)
        z_pad[:qn] = zeta_np[q0:q0 + qn]
        v_pad = np.zeros((q_tile, ngkmax), dtype=np.complex128)
        v_pad[:qn] = v_np[q0:q0 + qn]
        z_d = device_put_process_local(z_pad, z_sh)
        v_d = device_put_process_local(v_pad, v_sh)
        V_acc, g0_acc = kern(V_acc, g0_acc, z_d, z_d, v_d, jnp.int32(q0))

    V_got = np.asarray(V_acc)
    g0_got = np.asarray(g0_acc)
    for q in range(n_q_ibz):
        V_ref = np.conj(zeta_np[q]) * v_np[q][None, :] @ zeta_np[q].T
        np.testing.assert_allclose(V_got[q], V_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(g0_got[q], zeta_np[q, :, 0], rtol=1e-13, atol=1e-13)


# ===========================================================================
# 6. F4-B4: MPA QDiskSpill CPU pole-reduction & census (0 GPU round-trips)
# ===========================================================================


def test_f4_b4_mpa_qdiskspill_cpu_pole_reduction_and_census(tmp_path, monkeypatch):
    from common import collectives as coll
    from gw.mpa.sigma_pole_source import MemoryPoleSource

    mesh = _mesh4((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    nq, n_pad, n_log = 4, 8, 6
    rng = np.random.default_rng(31906)

    om_np = (rng.uniform(0.3, 3.0, size=(nq, n_pad, n_pad))
             - 1j * rng.uniform(0.01, 0.5, size=(nq, n_pad, n_pad))).astype(np.complex128)
    b_np = (rng.standard_normal((nq, n_pad, n_pad))
            + 1j * rng.standard_normal((nq, n_pad, n_pad))).astype(np.complex128)
    d_np = (0.1 * rng.standard_normal((nq, n_pad, n_pad))
            + 0.1j * rng.standard_normal((nq, n_pad, n_pad))).astype(np.complex128)
    # Plant nonzero garbage in inactive padding rows/cols to verify CPU zeroing on QDiskSpill!
    om_np[:, n_log:, :] = -99.0 + 5.0j
    b_np[:, :, n_log:] = 123.0

    # Reference on RAM QHostSpill
    om_ram = coll.spill_to_q_host(coll.device_put_process_local(om_np, sh3), delete=True)
    b_ram = coll.spill_to_q_host(coll.device_put_process_local(b_np, sh3), delete=True)
    d_ram = coll.spill_to_q_host(coll.device_put_process_local(d_np, sh3), delete=True)
    src_ram = MemoryPoleSource(
        om_ram, b_ram, d_ram, n_mu_logical=n_log, mesh_xy=mesh,
        provenance={"test": "ram"}, host_staged=True, consume=False,
    )
    branches = (
        SimpleNamespace(
            omega_abs=np.array([0.4, 1.1], dtype=np.float64),
            neg_omega_half=False,
            E_A=np.array([0.1, 0.8], dtype=np.float64),
            base_mask_A=np.array([True, True], dtype=bool),
            band_weight=None,
        ),
        SimpleNamespace(
            omega_abs=np.array([0.3, 0.9], dtype=np.float64),
            neg_omega_half=True,
            E_A=np.array([0.2, 0.7], dtype=np.float64),
            base_mask_A=np.array([True, True], dtype=bool),
            band_weight=None,
        ),
    )
    sum_ram = src_ram.summarize_host_staged(branches, regularization_width_ry=0.02, edge_factor=2.0)

    # Disk QDiskSpill (both consume=False copy and consume=True in-place) with slice_host_spill BANNED!
    sdir = tmp_path / "mpa_disk"
    sdir.mkdir()
    om_d = coll.spill_to_q_disk(coll.device_put_process_local(om_np, sh3), delete=True, scratch_dir=str(sdir), tag="om")
    b_d = coll.spill_to_q_disk(coll.device_put_process_local(b_np, sh3), delete=True, scratch_dir=str(sdir), tag="b")
    d_d = coll.spill_to_q_disk(coll.device_put_process_local(d_np, sh3), delete=True, scratch_dir=str(sdir), tag="d")
    for sp in (om_d, b_d, d_d):
        sp.flush(agree=True)

    with monkeypatch.context() as mp:
        mp.setattr(
            coll, "slice_host_spill",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("GPU round-trip slice_host_spill forbidden!")),
        )
        src_disk_copy = MemoryPoleSource(
            om_d, b_d, d_d, n_mu_logical=n_log, mesh_xy=mesh,
            provenance={"test": "disk_copy"}, host_staged=True, consume=False,
        )
        assert coll.is_disk_spill(src_disk_copy.Omega)
        assert src_disk_copy.Omega.scratch_dir == os.path.abspath(str(sdir))
        sum_disk_copy = src_disk_copy.summarize_host_staged(
            branches, regularization_width_ry=0.02, edge_factor=2.0,
        )
        # Also test QDiskSpillRowView!
        om_v = coll.view_q_spill_rows(src_disk_copy.Omega, [0, 2])
        b_v = coll.view_q_spill_rows(src_disk_copy.B, [0, 2])
        d_v = coll.view_q_spill_rows(src_disk_copy.B_odd, [0, 2])
        src_view = MemoryPoleSource(
            om_v, b_v, d_v, n_mu_logical=n_log, mesh_xy=mesh,
            provenance={"test": "disk_view"}, host_staged=True, consume=True,
        )
        assert src_view.Omega.scratch_dir == os.path.abspath(str(sdir))
        sum_view = src_view.summarize_host_staged(
            branches, regularization_width_ry=0.02, edge_factor=2.0,
        )
        assert len(sum_view) == 1

        # In-place consume=True on original QDiskSpill (dirty padding zeroed and written back cleanly)
        src_disk_ip = MemoryPoleSource(
            om_d, b_d, d_d, n_mu_logical=n_log, mesh_xy=mesh,
            provenance={"test": "disk_ip"}, host_staged=True, consume=True,
        )
        sum_disk_ip = src_disk_ip.summarize_host_staged(
            branches, regularization_width_ry=0.02, edge_factor=2.0,
        )

    assert sum_disk_copy == sum_ram
    assert sum_disk_ip == sum_ram

    # Verify padding was zeroed bit-exactly in restored QDiskSpill
    got_om = np.asarray(coll.restore_q_host_spill(src_disk_ip.Omega, consume=False))
    ref_om = np.asarray(coll.restore_q_host_spill(src_ram.Omega, consume=False))
    np.testing.assert_array_equal(got_om, ref_om)

    for s in (src_ram, src_disk_copy, src_view, src_disk_ip):
        s.release()
    for sp in (om_ram, b_ram, d_ram):
        coll.release_host_spill(sp)


# ===========================================================================
# 7. F2-P0-5: _qr_q_reduced canonical sign parity & multi-rank agreement
# ===========================================================================


def test_f2_p0_5_qr_canonical_sign_parity_prefix_and_multirank_fallback(monkeypatch):
    from centroid import refine_sketch as rsk
    from common import collectives as coll

    rng = np.random.default_rng(31907)
    orig_jnp_qr = jnp.linalg.qr

    # Simulate GPU cuSOLVER returning arbitrary column phases / sign flips vs CPU LAPACK!
    for is_complex in (False, True):
        n, k_wide, k_small = 96, 32, 16
        phases = (
            np.exp(1j * rng.uniform(-np.pi, np.pi, size=k_wide))
            if is_complex
            else rng.choice([-1.0, 1.0], size=k_wide)
        )

        def _flipped_jnp_qr(a, mode="reduced"):
            q, r = orig_jnp_qr(a, mode=mode)
            k_cur = int(q.shape[1])
            ph = jnp.asarray(phases[:k_cur], dtype=q.dtype)
            return q * ph[None, :], r * jnp.conj(ph)[:, None]

        with monkeypatch.context() as mp:
            mp.setattr(rsk, "_BLOCK_MIX_JAX_QR_MIN_ELEMS", 10 ** 12)
            ref_wide = rsk.block_mix(seed=31, block=2, n=n, k=k_wide, real=(not is_complex))
            ref_small = rsk.block_mix(seed=31, block=2, n=n, k=k_small, real=(not is_complex))

        with monkeypatch.context() as mp:
            mp.setattr(rsk, "_BLOCK_MIX_JAX_QR_MIN_ELEMS", 10)
            mp.setattr(jnp.linalg, "qr", _flipped_jnp_qr)
            jx_wide = rsk.block_mix(seed=31, block=2, n=n, k=k_wide, real=(not is_complex))
            jx_small = rsk.block_mix(seed=31, block=2, n=n, k=k_small, real=(not is_complex))

        np.testing.assert_allclose(jx_wide, ref_wide, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jx_small, ref_small, rtol=1e-12, atol=1e-12)
        # Prefix-nesting holds across backends even with flipped cuSOLVER signs!
        np.testing.assert_allclose(
            ref_small, np.sqrt(k_wide / float(k_small)) * jx_wide[:k_small], rtol=0.0, atol=1e-12,
        )

    # Multi-rank fallback agreement: if rank 1 fails GPU QR (ok_all=[1, 0]), rank 0 falls back to NumPy!
    np_qr_called = [0]
    orig_np_qr = np.linalg.qr

    def _spy_np_qr(a, *args, **kwargs):
        np_qr_called[0] += 1
        return orig_np_qr(a, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(rsk, "_BLOCK_MIX_JAX_QR_MIN_ELEMS", 10)
        mp.setattr(jax, "process_count", lambda: 2)
        mp.setattr(coll, "all_gather_processes", lambda arr: np.asarray([[int(arr[0])], [0]], dtype=np.int32))
        mp.setattr(np.linalg, "qr", _spy_np_qr)
        a_test = rng.standard_normal((32, 8))
        q_got = rsk._qr_q_reduced(a_test)
        assert np_qr_called[0] == 1
        np.testing.assert_allclose(q_got.T @ q_got, np.eye(8), atol=1e-12)


# ===========================================================================
# 8. F3-P0-3 & F2-P2-3: refine_face power-of-2 n_q_bucket & quantized room
# ===========================================================================


def test_f3_p0_3_refine_face_q_bucket_and_quantized_scratch_cap():
    from centroid import refine_face as rf
    from common.collectives import device_put_process_local

    MiB, GiB = 1 << 20, 1 << 30

    # Quantized scratch_cap tiers: strictly {512 MiB, 1 GiB, 2 GiB, 4 GiB}.
    assert rf._quantize_allq_scratch_cap(None) == 512 * MiB
    assert rf._quantize_allq_scratch_cap(3 * GiB) == 512 * MiB
    assert rf._quantize_allq_scratch_cap(11 * GiB) == 1 * GiB
    assert rf._quantize_allq_scratch_cap(19 * GiB) == 1 * GiB
    assert rf._quantize_allq_scratch_cap(21 * GiB) == 2 * GiB
    assert rf._quantize_allq_scratch_cap(39 * GiB) == 2 * GiB
    assert rf._quantize_allq_scratch_cap(45 * GiB) == 4 * GiB
    assert rf._quantize_allq_scratch_cap(80 * GiB) == 4 * GiB

    # Power-of-2 q-bucket sizing + max_q_bucket cap.
    assert rf._bucket_q_group_size(1) == 1
    assert rf._bucket_q_group_size(2) == 2
    assert rf._bucket_q_group_size(3) == 4
    assert rf._bucket_q_group_size(5) == 8
    assert rf._bucket_q_group_size(17) == 32
    assert rf._bucket_q_group_size(640, max_q_bucket=640) == 640
    assert rf._bucket_q_group_size(513, max_q_bucket=640) == 640
    assert rf._bucket_q_group_size(412, max_q_bucket=640) == 512

    # Live _assemble_gram_group_allq parity for n_q_grp=3 (padded to bucket 4) vs exact n_q_grp=4!
    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(31908)
    nk, nb, ns, n_log, n_pad = 4, 3, 1, 6, 8
    x_np = (rng.standard_normal((nk, nb, ns, n_pad))
            + 1j * rng.standard_normal((nk, nb, ns, n_pad))).astype(np.complex128)
    x_np[:, :, :, n_log:] = 0.0
    x_loc = device_put_process_local(x_np, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    kq_4 = np.array([
        [0, 1, 2, 3],
        [1, 2, 3, 0],
        [2, 3, 0, 1],
        [3, 0, 1, 2],
    ], dtype=np.int32)
    lam_4 = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)

    g4_list, sp4 = rf._assemble_gram_group_allq(
        x_loc, kq_4, lam_4, [False] * 4,
        mesh=mesh, left=(0, nb), right=(0, nb), n_log=n_log, n_pad=n_pad, ns=ns,
        k_indices=list(range(nk)), trs_parent_h=None, trs_is_conj_h=None,
        transposed=False, n_gpu_res=4, return_list=True, room_bytes=40 * GiB,
    )
    g3_list, sp3 = rf._assemble_gram_group_allq(
        x_loc, kq_4[:3], lam_4[:3], [False] * 3,
        mesh=mesh, left=(0, nb), right=(0, nb), n_log=n_log, n_pad=n_pad, ns=ns,
        k_indices=list(range(nk)), trs_parent_h=None, trs_is_conj_h=None,
        transposed=False, n_gpu_res=3, return_list=True, room_bytes=40 * GiB,
    )
    assert len(g3_list) == 3 and len(sp3) == 0
    assert len(g4_list) == 4 and len(sp4) == 0
    for iq in range(3):
        np.testing.assert_allclose(np.asarray(g3_list[iq]), np.asarray(g4_list[iq]), rtol=1e-13, atol=1e-13)


# ===========================================================================
# 9. F4-A8: WfnLoader.gvecs 1-broadcast IBZ fetch on P > 1
# ===========================================================================


def test_f4_a8_wfn_loader_gvecs_single_broadcast_multirank(monkeypatch):
    from wfn_loader import WfnLoader

    if not FIXTURE.exists():
        pytest.skip("hsuite fixture absent")

    mesh = _mesh4((2, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with WfnLoader(FIXTURE, mesh=mesh, backend="eager") as wfn_ref:
            ref_ibz = wfn_ref.gvecs(k="ibz")
            ref_full = wfn_ref.gvecs(k="full_bz")
            n_ibz = int(wfn_ref.nkpts)

        assert n_ibz > 1, "fixture should have >1 IBZ k-point"

        with WfnLoader(FIXTURE, mesh=mesh, backend="eager") as wfn:
            wfn._gvecs_raw_override = None
            wfn._gvecs_cache.clear()
            wfn._parent_g_host_cache = None

            bcast_calls = [0]
            slice_calls = [0]
            orig_bcast = wfn._broadcast_gvecs_all_rank0
            orig_slice = wfn._read_gvecs_slice_rank0

            def _spy_bcast():
                bcast_calls[0] += 1
                # Avoid multi-process KV collective in single-process emulated test:
                return np.asarray(wfn._file["wfns/gvecs"][:])

            def _spy_slice(s0, s1):
                slice_calls[0] += 1
                return orig_slice(s0, s1)

            with monkeypatch.context() as mp:
                mp.setattr(jax, "process_count", lambda: 4)
                mp.setattr(wfn, "_broadcast_gvecs_all_rank0", _spy_bcast)
                mp.setattr(wfn, "_read_gvecs_slice_rank0", _spy_slice)

                got_ibz = wfn.gvecs(k="ibz")
                got_full = wfn.gvecs(k="full_bz")

            assert bcast_calls[0] == 1, f"Expected 1 broadcast, got {bcast_calls[0]}"
            assert slice_calls[0] == 0, f"Expected 0 serial slice reads, got {slice_calls[0]}"
            np.testing.assert_array_equal(got_ibz, ref_ibz)
            np.testing.assert_array_equal(got_full, ref_full)


# ===========================================================================
# 10. F4-A9: map_full_kpoints_to_irreducible 3D periodic hash parity & speed
# ===========================================================================


def _brute_force_map_kpoints(kpoints, sym_mats_k, full_kpoints, *, tol=1.0e-6):
    stored = np.asarray(kpoints, dtype=np.float64)
    sym = np.asarray(sym_mats_k, dtype=np.int64)
    full = np.asarray(full_kpoints, dtype=np.float64)
    images = np.einsum("sij,kj->ksi", sym, stored, optimize=True)
    n_full, n_stored = full.shape[0], stored.shape[0]
    parent = np.zeros(n_full, dtype=np.int32)
    op = np.zeros(n_full, dtype=np.int32)
    matched = np.zeros(n_full, dtype=bool)
    for f in range(n_full):
        delta = images - full[f][None, None, :]
        delta -= np.rint(delta)
        hit = np.all(np.abs(delta) < tol, axis=2)  # (n_stored, n_sym)
        row_hit = hit.any(axis=1)
        if row_hit.any():
            last = n_stored - 1 - int(np.argmax(row_hit[::-1]))
            first_op = int(np.argmax(hit[last]))
            parent[f] = last
            op[f] = first_op
            matched[f] = True
    return parent, op, matched


def test_f4_a9_map_full_kpoints_periodic_hash_parity_and_speed():
    from symmetry_maps.maps import map_full_kpoints_to_irreducible

    # Cubic symmetry subset (including inversion & axis swaps) + hexagonal 60-deg shear op
    I3 = np.eye(3, dtype=np.int64)
    sym_ops = np.array([
        I3,
        -I3,
        [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[1, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[-1, 1, 0], [-1, 0, 0], [0, 0, -1]],
    ], dtype=np.int64)

    # 1) Shifted 8x8x8 grid (512 full k-points) + duplicates (tests tie-break: highest row, lowest op!)
    #    + wrap-boundary perturbations near 0.0 / 1.0 + unmatched points!
    g = 8
    idx = np.indices((g, g, g)).reshape(3, -1).T
    full = (idx + np.array([0.5, 0.25, 0.0])) / float(g)
    rng = np.random.default_rng(31910)
    # Put several near-boundary wrap points and an unmatched point
    full = np.vstack([
        full,
        np.array([[1.0 - 1e-9, -1e-9, 0.5], [0.123456, 0.654321, 0.777777]]),
    ])
    # Stored kpoints with intentional duplicates and slightly shifted copies
    stored = np.vstack([
        full[:120:3],
        full[:60:3] + np.array([1.0, -2.0, 0.0]),  # periodic duplicate at higher stored index!
        np.array([[0.0, 0.0, 0.5]]),
    ])

    for tol in (1.0e-6, 1.0e-3, 0.05, 0.3):
        p_got, o_got, m_got = map_full_kpoints_to_irreducible(stored, sym_ops, full, tol=tol)
        p_ref, o_ref, m_ref = _brute_force_map_kpoints(stored, sym_ops, full, tol=tol)
        np.testing.assert_array_equal(m_got, m_ref)
        np.testing.assert_array_equal(p_got, p_ref)
        np.testing.assert_array_equal(o_got, o_ref)

    # 2) Speed sanity on Fe 20^3-scale (N_full=8000, N_stored=500, 16 ops) -> must finish in < 2 s!
    g20 = 20
    full_20 = np.indices((g20, g20, g20)).reshape(3, -1).T / float(g20)
    stored_20 = full_20[::16].copy()
    ops_16 = np.concatenate([sym_ops[:4], -sym_ops[:4], sym_ops[:4], -sym_ops[:4]], axis=0)
    t0 = time.perf_counter()
    p20, o20, m20 = map_full_kpoints_to_irreducible(stored_20, ops_16, full_20, tol=1e-6)
    elapsed = time.perf_counter() - t0
    assert p20.shape == (8000,) and o20.shape == (8000,) and m20.shape == (8000,)
    assert elapsed < 2.0, f"20^3 k-mapping too slow: {elapsed:.2f}s"


# ===========================================================================
# 11. F4-A10: SymMaps.trivial_view() lazy kq_map / kqfull_map / all_unfolded_qpt_ids
# ===========================================================================


def test_f4_a10_symmaps_trivial_view_lazy_kq_tables():
    from symmetry_maps import SymMaps
    from wfn_loader import WfnLoader

    if not FIXTURE.exists():
        pytest.skip("hsuite fixture absent")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with WfnLoader(FIXTURE, backend="eager") as wfn:
            sym = SymMaps(wfn)
            view = sym.trivial_view()

            # Zero eager allocation on either parent or view!
            for attr in ("kq_map", "kqfull_map", "all_unfolded_qpt_ids"):
                assert attr not in sym.__dict__, f"parent.{attr} was eagerly materialized!"
                assert attr not in view.__dict__, f"view.{attr} was eagerly materialized!"

            # Lazy access preserves exact sharing and independent writable reduced-q copy!
            assert view.kqfull_map is sym.kqfull_map
            assert view.all_unfolded_qpt_ids is sym.all_unfolded_qpt_ids
            np.testing.assert_array_equal(view.kq_map, sym.kqfull_map)
            assert not np.shares_memory(view.kq_map, sym.kqfull_map)


# ===========================================================================
# 12. F2-P2-1: orbit_syms int64/uint64 overflow check before int32 cast
# ===========================================================================


def test_f2_p2_1_orbit_syms_int64_overflow_rejected():
    from symmetry_maps.orbit_syms import permutation_orbit_labels

    # 2**32 would wrap to 0 if cast to int32 before range validation!
    with pytest.raises(ValueError, match="not a permutation"):
        permutation_orbit_labels(np.array([[1 << 32, 1]], dtype=np.int64))

    with pytest.raises(ValueError, match="not a permutation"):
        permutation_orbit_labels(np.array([[(1 << 32) + 1, 0]], dtype=np.uint64))

    with pytest.raises(ValueError, match="not a permutation"):
        permutation_orbit_labels(np.array([[-1, 1]], dtype=np.int64))

    # Valid int64 permutation passes identically.
    labels = permutation_orbit_labels(np.array([[1, 0, 2]], dtype=np.int64))
    np.testing.assert_array_equal(labels, np.array([0, 0, 1], dtype=np.int32))
