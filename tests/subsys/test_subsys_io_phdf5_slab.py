"""Consolidated LORRAX test suite: ``tests/subsys/test_subsys_io_phdf5_slab.py``.

Covers: test_subsys_io_phdf5_slab.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_subsys_io_phdf5_slab.py
# ==========================================================================
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _write_gflat_zeta(path: Path, vals: np.ndarray, *, ngk_per_q=None, celvol=100.0, fft_grid=(4, 4, 4)):
    from file_io.commit_state import set_commit_state
    from file_io.isdf_header import IsdfHeader, write_isdf_header

    nq, n_rmu, ng_max = vals.shape
    ngk = [ng_max] * nq if ngk_per_q is None else list(ngk_per_q)
    gvec = np.full((nq, 3, ng_max), -99, dtype=np.int32)
    g_tables = []
    for p, ng in enumerate(ngk):
        triples = [(i % 5 - 2, (i // 5) % 5 - 2, i // 25) for i in range(ng)]
        g_tables.append(triples)
        gvec[p, :, :ng] = np.array(triples, dtype=np.int32).T
    wf.make_minimal_wfn_h5(path, nk=nq, nb=4, celvol=celvol, kgrid=(nq, 1, 1), ngk=ng_max)
    with h5py.File(path, "a") as f:
        del f["wfns"]
        f["mf_header/kpoints/ngk"][...] = np.asarray(ngk, dtype=np.int32)
        f["mf_header/gspace/FFTgrid"][...] = np.asarray(fft_grid, dtype=np.int32)
        f.create_dataset("zeta_q_G", data=vals)
    rmu = np.array(np.unravel_index(np.arange(n_rmu), fft_grid)).T
    write_isdf_header(path, IsdfHeader(
        density="scalar", vertex_mu_L=0, r_mu_fft_idx=rmu, r_mu_crystal=rmu / np.asarray(fft_grid, float),
        zeta_layout="G_flat", gvec_components=gvec, ngk_per_q=np.asarray(ngk, dtype=np.int32), zeta_cutoff_ry=20.0))
    with h5py.File(path, "a") as f:
        set_commit_state(f, True)
    return g_tables


# ---------------------------------------------------------------------------
# 1. Lustre striping, rank0_read_payload codec, SlabIO 2D/RO/RW & MPI probe
# ---------------------------------------------------------------------------

def test_size_aware_stripe_policy_lustre_and_codec(mesh2x2, tmp_path, monkeypatch):
    from file_io import commit_state as cs

    monkeypatch.delenv("LORRAX_PHDF5_STRIPE_COUNT", raising=False)
    monkeypatch.delenv("LORRAX_PHDF5_STRIPE_SIZE_FS", raising=False)
    assert cs.size_aware_stripe_policy(64, 10_000) == (1, cs._STRIPE_UNIT_MIN)
    assert cs.size_aware_stripe_policy(256, (4 << 20) - 1) == (1, cs._STRIPE_UNIT_MIN)
    assert cs.size_aware_stripe_policy(64, 12 << 20) == (3, cs._STRIPE_UNIT_MAX)
    assert cs.size_aware_stripe_policy(1, 2 << 30) == (32, cs._STRIPE_UNIT_MAX)
    assert cs.size_aware_stripe_policy(4, 10 << 30) == (64, cs._STRIPE_UNIT_MAX)
    monkeypatch.setenv("LORRAX_PHDF5_STRIPE_COUNT", "0")
    assert cs.size_aware_stripe_policy(64, 4 << 30)[0] == 0
    monkeypatch.setenv("LORRAX_PHDF5_STRIPE_COUNT", "-1")
    with pytest.raises(ValueError, match="refused"):
        cs.size_aware_stripe_policy(64, 1 << 30)
    monkeypatch.delenv("LORRAX_PHDF5_STRIPE_COUNT", raising=False)

    mounts = (("/", "ext4"), ("/pscratch", "lustre"), ("/pscratch/local", "tmpfs"))
    assert cs._is_lustre_path("/pscratch/sd/j/bsemat.h5", mounts=mounts) is True
    assert cs._is_lustre_path("/pscratch/local/tmp.h5", mounts=mounts) is False
    target = tmp_path / "bsemat.h5"; target.write_bytes(b"stale")
    rec = []
    with patch.object(cs, "_is_lustre_path", return_value=True), \
         patch.object(cs, "_create_striped_inode_ioctl", side_effect=lambda p, c, u: (rec.append((p, c, u)), Path(p).touch(), True)[2]):
        assert cs.prestripe_new_file(target, expected_bytes=2 << 30, nranks=4) == (32, cs._STRIPE_UNIT_MAX)
    assert rec == [(str(target), 32, cs._STRIPE_UNIT_MAX)] and target.stat().st_size == 0

    # rank0_read_payload codec roundtrip + collective + refusal propagation
    rng = np.random.default_rng(7)
    big = wf.cgrand(rng, 256, 2)
    sample = {"none": None, "flag": True, "int": 42, "float": 3.14, "text": "hi", "raw": b"\x00\xff",
              "cplx": 1.25 - 2.5j, "dtype": np.dtype("complex128"), "big_nd": big,
              "empty": np.zeros((0, 3)), "s0": np.array(7, dtype=np.int32),
              "obj": np.array(["a", "b"], dtype=object), "np_s": np.float32(1.5),
              "tup": (1, "two", (3, 4)), "ik": {0: "c", 1: "j"}, "tag": {"__t__": "u", "x": 1}}
    rt = cs._decode_payload(cs._encode_payload(sample))
    assert rt["none"] is None and rt["cplx"] == sample["cplx"] and rt["dtype"] == np.dtype("complex128")
    assert np.array_equal(rt["big_nd"], big) and rt["s0"].shape == () and rt["ik"] == sample["ik"] and rt["tag"] == sample["tag"]
    out = cs.rank0_read_payload(str(tmp_path / "d.h5"), stage="t.codec", read=lambda: sample, mesh=mesh2x2)
    assert np.array_equal(out["big_nd"], big)
    with pytest.raises(ValueError, match="expected refusal"):
        cs.rank0_read_payload(str(tmp_path / "d.h5"), stage="t.err", read=lambda: (_ for _ in ()).throw(ValueError("expected refusal")), mesh=mesh2x2)


def test_slab_io_file_order_ro_rw_precheck_and_mpi_probe(mesh2x2, tmp_path, monkeypatch):
    from file_io import _slab_io_ffi as sio
    from file_io.commit_state import set_commit_state
    from file_io.slab_io import SlabIO
    from wfn_loader import WfnLoader

    plan = sio._file_order_read_plan((2, 1024, 1024), (2, 1023, 1023), P(None, "x", "y"), 16, mesh2x2, (2, 1023, 1023))
    assert plan is not None and plan[0] == 1 and plan[1] == 1024

    rng = np.random.default_rng(13)
    path = str(tmp_path / "slab_ro_rw.h5")
    ref_full, ref_pad, arr_a, chunked = wf.cgrand(rng, 3, 8, 8), wf.cgrand(rng, 2, 126, 126), rng.standard_normal((4, 8)), wf.cgrand(rng, 4, 8)
    with SlabIO(path, mode="w", mesh=mesh2x2) as io:
        io.create_dataset("full2d", shape=ref_full.shape, dtype=np.complex128); io.write_slab("full2d", ref_full)
        io.create_dataset("pad2d", shape=ref_pad.shape, dtype=np.complex128); io.write_slab("pad2d", ref_pad)
        io.write_attr("scalar_v", np.float64(2.718281828459045))
    with SlabIO(path, mode="a", mesh=mesh2x2) as io:
        io.create_dataset("a_data", shape=arr_a.shape, dtype=np.float64); io.write_slab("a_data", arr_a)
    with h5py.File(path, "r+") as h5:
        h5.create_dataset("chunked", data=chunked, chunks=(2, 4)); set_commit_state(h5, True)
    with SlabIO(path, mode="r", mesh=mesh2x2) as io:
        assert np.array_equal(wf.gather(io.read_slab("full2d", shape=(3, 8, 8), dtype=np.complex128, mesh=mesh2x2, partition_spec=P(None, "x", "y"))), ref_full)
        got_pad = wf.gather(io.read_slab("pad2d", shape=(2, 128, 128), dtype=np.complex128, mesh=mesh2x2, partition_spec=P(None, "x", "y")))
        assert np.array_equal(got_pad[:, :126, :126], ref_pad) and np.all(got_pad[:, 126:, :] == 0)
        assert float(io.read_small("scalar_v")) == 2.718281828459045 and np.array_equal(io.read_small("chunked"), chunked)
        got_u = wf.gather(io.read_slabs("a_data", shape=(4, 4), offsets=np.array([[0, 0], [0, 4]], np.int64),
                                        valid_shapes=np.array([[4, 4], [4, 4]], np.int64), partition_spec=P(("x", "y"), None), window_axis=1, dtype=np.float64))
        assert np.array_equal(got_u[:, 0, :], arr_a[:, :4]) and np.array_equal(got_u[:, 1, :], arr_a[:, 4:])

    # Uncommitted file refusal in SlabIO and WfnLoader
    bad = tmp_path / "uncommitted.h5"
    with h5py.File(bad, "w") as f:
        f.create_dataset("x", data=np.arange(8, dtype=np.float64)); set_commit_state(f, False)
    with pytest.raises((ValueError, RuntimeError), match="not globally committed|SlabIO.open"):
        with SlabIO(str(bad), mode="r", mesh=mesh2x2):
            pass
    with pytest.raises(ValueError, match="not globally committed"):
        WfnLoader(bad, backend="eager")

    # _probe_mpi_bootstrap fast paths (PALS_ & already initialized -> zero subprocess fork)
    for key in [k for k in os.environ if k.startswith(("PMI_", "PMIX_", "PALS_")) or k == "HYDI_CONTROL_FD"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    assert sio._mpi_launcher_env() is None
    monkeypatch.setenv("PALS_APID", "62599615.1")
    with patch.object(sio, "_mpi_already_initialized", return_value=False), \
         patch.object(sio, "_mpi_singleton_probe", side_effect=AssertionError("forked")):
        ok, how = sio._probe_mpi_bootstrap("CUDA")
    assert ok and "PALS_APID" in how
    monkeypatch.delenv("PALS_APID", raising=False)
    with patch.object(sio, "_mpi_already_initialized", return_value=True), \
         patch.object(sio, "_mpi_singleton_probe", side_effect=AssertionError("forked")):
        ok2, how2 = sio._probe_mpi_bootstrap("CUDA")
    assert ok2 and "already initialized" in how2


# ---------------------------------------------------------------------------
# 2. ZetaLoader union read, WfnLoader symmorphic skip, native_provider, Hartree & QP eigh
# ---------------------------------------------------------------------------

def test_zeta_loader_union_read_and_wfn_symmorphic_skip(mesh2x2, tmp_path):
    from wfn_loader import WfnLoader
    from zeta_loader import ZetaLoader

    rng = np.random.default_rng(19)
    data = wf.cgrand(rng, 5, 6, 4)
    zpath = tmp_path / "zeta_q.h5"
    _write_gflat_zeta(zpath, data)
    spec = P(None, ("x", "y"), None)
    with ZetaLoader(zpath, mesh=mesh2x2) as zl:
        asc = wf.gather(zl._read_g_flat_disk(q_indices=np.array([0, 2, 4], np.int64), mu_lo=0, mu_count=8, partition_spec=spec))
        assert np.array_equal(asc[:, :6, :], data[[0, 2, 4]]) and np.all(asc[:, 6:, :] == 0)
        dup = wf.gather(zl._read_g_flat_disk(q_indices=np.array([4, 1, 4, 0], np.int64), mu_lo=0, mu_count=8, partition_spec=spec))
        assert np.array_equal(dup[:, :6, :], data[[4, 1, 4, 0]])

    # WfnLoader symmorphic phase skip + single parent read
    wpath = tmp_path / "WFN_sym.h5"
    wf.make_minimal_wfn_h5(wpath, nk=1, nb=2, kgrid=(2, 1, 1), rk=[[0.25, 0., 0.]], ngk=3, ifmax=1)
    coeffs = np.zeros((2, 1, 3, 2))
    coeffs[..., 0] = np.arange(1, 7).reshape(2, 1, 3); coeffs[..., 1] = -0.5 * coeffs[..., 0]
    mtrx = np.zeros((48, 3, 3), np.int32); mtrx[0] = np.eye(3, dtype=np.int32); mtrx[1] = -np.eye(3, dtype=np.int32)
    with h5py.File(wpath, "a") as f:
        f["mf_header/kpoints/shift"][...] = [0.5, 0., 0.]
        f["mf_header/symmetry/ntran"][...] = np.int32(2)
        del f["mf_header/symmetry/mtrx"], f["mf_header/symmetry/tnp"]
        f["mf_header/symmetry/mtrx"] = mtrx; f["mf_header/symmetry/tnp"] = np.zeros((48, 3))
        f["wfns/gvecs"][...] = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], np.int32)
        f["wfns/coeffs"][...] = coeffs
    wfn = WfnLoader(wpath, backend="eager")
    try:
        with patch.object(wfn, "get_gvec_nk", side_effect=AssertionError("read gvecs")):
            assert wfn._host_phase_rows_for_full_k(np.array([0, 1], np.int32)) is None
            reads = [0]; orig_ds = wfn._coeffs_ds
            class _Cnt:
                def __getitem__(self, k): reads[0] += 1; return orig_ds[k]
            wfn._coeffs_ds = _Cnt()
            out = wfn._eager_build(b_lo=0, b_hi=2, k_idxs=np.array([0, 1], np.int64), unfold=True, nb_padded=2)
        assert reads[0] == 1 and np.array_equal(out[0], coeffs[..., 0] + 1j * coeffs[..., 1]) and np.array_equal(out[1], out[0])
    finally:
        wfn.close()


def test_native_provider_attest_hartree_qp_eigh_and_step_up(mesh2x2, tmp_path, monkeypatch):
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.hartree import hartree_potential_from_rho
    from gw.qsgw_density import distributed_eigh_bands
    from gw.sc_iteration import qp_eigh
    from lxkit import native_provider as npv
    from runtime import aot_memory
    from runtime.tiles import TILE_BYTES

    # native_provider sha256 memo + open_and_attest fast-path + tamper refusal
    for attr, val in (("_SHA256_CACHE", {}), ("_BUNDLE_CACHE", {}), ("_ENFORCED", {}),
                      ("_PLATFORM_LEG", {}), ("_REVERIFIED", [False]), ("_PRIVATE_HANDLES", {}),
                      ("_DLOPEN_ORDER", []), ("_ANNOUNCED", set())):
        monkeypatch.setattr(npv, attr, val)
    leg, dep = tmp_path / "liblorrax_ffi.so", tmp_path / "libdep.so.1"
    leg.write_bytes(b"leg-v1" * 512); dep.write_bytes(b"dep-v1" * 512)
    npv.closure_record_path(leg).write_text(json.dumps({
        "schema": npv.CLOSURE_SCHEMA, "platform": "CUDA",
        "leg_sha256": hashlib.sha256(leg.read_bytes()).hexdigest(),
        "libraries": [{"soname": dep.name, "path": str(dep), "sha256": hashlib.sha256(dep.read_bytes()).hexdigest(),
                       "bytes": dep.stat().st_size, "mtime_ns": 0, "role": "pinned", "family": "libdep"}],
    }))
    time.sleep(0.065)
    fake_lib = SimpleNamespace(lorrax_ffi_abi_version=lambda: 14)
    cdll_calls, sha_calls, real_sha = [], [], npv._sha256
    monkeypatch.setattr(npv, "_sha256", lambda p: (sha_calls.append(Path(p).name), real_sha(p))[1])
    monkeypatch.setattr(npv, "_prefer_process_hdf5", lambda **kw: False)
    monkeypatch.setattr(npv, "_mapped_sonames", lambda: {dep.resolve(): dep.name, leg.resolve(): leg.name})
    monkeypatch.setattr(npv, "_mapped_paths", lambda: {dep.resolve(), leg.resolve()})
    monkeypatch.setattr(npv, "_actual_symbol_origin", lambda lib, sym: leg.resolve())
    monkeypatch.setattr(npv.ctypes, "CDLL", lambda p, mode=0: (cdll_calls.append(Path(p).name), fake_lib)[1])
    kw = dict(platform="CUDA", expected_abi=14, abi_symbols={"CUDA": "lorrax_ffi_abi_version"}, build_hint="f")
    assert npv.open_and_attest(leg, **kw)[0] is fake_lib
    c1, s1 = len(cdll_calls), len(sha_calls)
    assert npv.open_and_attest(leg, **kw)[0] is fake_lib and len(cdll_calls) == c1 and len(sha_calls) == s1
    with pytest.raises(npv.NativeAbiMismatch, match="ABI MISMATCH"):
        npv.open_and_attest(leg, **{**kw, "expected_abi": 15})
    dep.write_bytes(b"dep-XX" * 512)
    with pytest.raises(npv.LibraryUnusable, match="changed content"):
        npv.open_and_attest(leg, **kw)

    # gflat_memory_model decoupled Stage-0/1 invariance above ceiling + bounded plane tile
    meta = SimpleNamespace(nk_tot=64, nspinor=2, n_rmu=144, n_rmu_padded=144, fft_grid=(36, 36, 36))
    p_kw = dict(meta=meta, mesh_xy=mesh2x2, n_q_selected=10, ngkmax=2500, psi_ngkmax=1400, fit_nb=100, n_col=300, n_s=30, n_parent=10, orbit_width=1, factor_on_face=True)
    pl, pd, pm = (plan_zeta_route_g(budget_gb=gb, **p_kw) for gb in (31.58, 28.00, 80.00))
    assert (pl.b, pl.r_sub, pl.c_out, pl.n_blk) == (pm.b, pm.r_sub, pm.c_out, pm.n_blk)
    assert pd.b == pl.b and pd.c_out <= pl.c_out and pl.hwm_bytes < 16.5 * TILE_BYTES

    # Hartree zero-xsdata import + exact Poisson parity
    res = subprocess.run([sys.executable, "-c",
                          "import sys, gw.hartree, gw.qsgw_density; "
                          "assert not any(m == 'xsdata' or m.startswith('xsdata.') for m in sys.modules)"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    L = 10.0; vol = L ** 3; b = 2 * np.pi / L; bvec = np.eye(3) * b; x = np.arange(8) / 8.0
    rho_np = np.broadcast_to(2.0 / vol + (0.25 / vol) * np.cos(2 * np.pi * x)[:, None, None], (8, 8, 8)).copy()
    wfn_ns = SimpleNamespace(cell_volume=vol, bdot=bvec @ bvec.T, bvec=bvec, blat=1.0, ntran=1, sym_matrices=None, translations=None)
    V_H = hartree_potential_from_rho(wf.put_rep(rho_np, mesh2x2), wfn_ns, truncation_2d=False, expected_electrons=2.0, already_symmetrized=True, mesh=mesh2x2, print_fn=lambda *_: None)
    np.testing.assert_allclose(np.asarray(V_H), (8 * np.pi / b ** 2) * (0.25 / vol) * np.broadcast_to(np.cos(2 * np.pi * x)[:, None, None], (8, 8, 8)), rtol=1e-13, atol=1e-13)

    # Small replicated qp_eigh zero-compile fast path + aot_memory.step_up initial_bytes skip
    rng = np.random.default_rng(77)
    A = wf.cgrand(rng, 8, 16, 16); H_np = 0.5 * (A + np.swapaxes(A.conj(), -1, -2))
    with patch("gw.sc_iteration._sc_eigh_bands", side_effect=AssertionError("device eigh")):
        E_f, U_f = qp_eigh(wf.put_rep(H_np, mesh2x2), mesh_xy=mesh2x2, config=SimpleNamespace(sc=SimpleNamespace(eigh="auto")), print_fn=lambda *_: None)
    E_ref, _ = distributed_eigh_bands(wf.put(H_np, mesh2x2, P(None, "x", "y")), mesh=mesh2x2, distrib_la_backend="off", distrib_la_batched_route="batch_reshard")
    np.testing.assert_allclose(E_f, wf.gather(E_ref), rtol=1e-13, atol=1e-13)
    with patch.object(aot_memory, "agreed_chunk", side_effect=AssertionError("redundant agreed_chunk")):
        assert aot_memory.step_up(1, 8, build=lambda v: None, compiled="exe", figure=lambda _: 1 << 20, room=1 << 30, initial_bytes=1 << 20) == (1, "exe")


# ---------------------------------------------------------------------------
# 3. Tangential digest, static_gauge_head & single-pass dual-centroid WFN
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("components", [1, 3])
def test_tangential_store_digest_and_static_gauge_head(mesh2x2, tmp_path, components):
    from common.collectives import replicate_to_mesh
    from file_io import commit_state as cs, static_gauge_head as sgh
    from file_io.tangential_store import _finish_inflight_digest, _hash_factor_batch, _json, _model_digest
    from gw.qsgw_head import _STATIC_GAUGE_HALL_PRODUCER_ID, _STATIC_GAUGE_HALL_TOKEN, StaticGaugeHallTransaction
    from gw.tangential_recipe import CapacityLedger

    n_q, nmu, kmax, active_k = 5, 7, 7, [2, 5, 7, 1, 4]
    rng = np.random.default_rng(100 + components)
    factor = wf.cgrand(rng, n_q, nmu, components, kmax)
    poles = np.ones((n_q, kmax))
    for q, kc in enumerate(active_k):
        factor[q, :, :, kc:] = 0.0; poles[q, :kc] = np.sort(rng.uniform(0.5, 5.0, kc))
    p = tmp_path / f"model_c{components}.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("factor", data=factor); f.create_dataset("poles2_ry2", data=poles)
        f.create_dataset("K", data=np.asarray(active_k, np.int64)); cs.set_commit_state(f, True)
    hdr = {"n_q_irr": n_q, "n_mu_logical": nmu, "nspinor": 4 if components == 3 else 2,
           "qirr": {"irr_idx_q": np.zeros(n_q, np.int32)}, "Kmax": kmax, "K": active_k,
           "factor_components": components, "identity": {"test": f"c{components}"}}
    cap = CapacityLedger(SimpleNamespace(nk_tot=n_q, n_rmu=nmu, nspinor=hdr["nspinor"], mu_basis=SimpleNamespace(n_logical=nmu, mesh_xy=mesh2x2)), mesh_xy=mesh2x2, device_budget_bytes=1 << 32)
    cap.live_stages = ()
    # Legacy triple-loop digest reference
    dig = hashlib.sha256(_json({k: v for k, v in hdr.items() if k not in ("digest", "finalized", "batches", "direct_extent")}).encode())
    for q in range(n_q):
        rh = np.zeros((nmu * components, 32), np.uint8)
        for i in range(nmu):
            for c in range(components):
                rh[i * components + c] = np.frombuffer(hashlib.sha256(np.asarray(factor[q, i, c], "<c16").tobytes()).digest(), np.uint8)
        dig.update(rh.tobytes()); dig.update(np.asarray(poles[q:q + 1], "<f8").tobytes())
    assert _model_digest(p, hdr, mesh2x2, capacity=cap) == dig.hexdigest()
    # In-flight digest parity (zero Lustre readback)
    fac_sh = wf.put(np.pad(factor, ((0, 0), (0, 1), (0, 0), (0, 1))), mesh2x2, P(None, "x", None, "y"))
    h0 = _hash_factor_batch(fac_sh[:2], poles[:2], nmu=nmu, components=components, kmax=kmax, mesh=mesh2x2)
    h1 = _hash_factor_batch(fac_sh[2:], poles[2:], nmu=nmu, components=components, kmax=kmax, mesh=mesh2x2)
    assert _finish_inflight_digest(hdr, {0: (2, *h0), 2: (5, *h1)}, mesh2x2) == dig.hexdigest()

    if components == 1:
        out_p = tmp_path / "static_gauge_hall.h5"
        stamps = sgh.hall_operator_stamps(skip_vnl=False, vnl_mode="analytic", kinetic_balance_lift="raw")
        tx = StaticGaugeHallTransaction(
            sigma_H=replicate_to_mesh(np.array([0.125, -0.5, 1.75]), mesh2x2),
            hamiltonian_config_operator_fingerprint="sha256:" + "b" * 64, wfn_fingerprint="a" * 64,
            band_start=0, band_stop=16, nk_tot=64, producer_id=_STATIC_GAUGE_HALL_PRODUCER_ID, _producer_token=_STATIC_GAUGE_HALL_TOKEN)
        orig_sl = sgh.SlabIO
        with patch.object(sgh, "SlabIO", side_effect=lambda path, *, mode, mesh=None: (assert_eq(mode, "r"), orig_sl(path, mode=mode, mesh=mesh))[1]):
            sgh.write_static_gauge_hall_artifact(out_p, tx, mesh_xy=mesh2x2, operator_stamps=stamps)
        assert cs.read_commit_state(out_p) == 1
        with pytest.raises(FileExistsError):
            sgh.write_static_gauge_hall_artifact(out_p, tx, mesh_xy=mesh2x2, operator_stamps=stamps)
        with patch.object(sgh, "wfn_fingerprint", return_value="a" * 64):
            ld = sgh.load_static_gauge_hall_artifact(out_p, mesh_xy=mesh2x2, wfn=SimpleNamespace(nbands=32), expected_band_start=0, expected_band_stop=16, expected_nk_tot=64, expected_operator=stamps)
        assert np.array_equal(np.asarray(jax.device_get(ld.sigma_H)), np.array([0.125, -0.5, 1.75]))


def assert_eq(a, b):
    assert a == b


@pytest.mark.parametrize("ns_charge", [4, 2])
def test_single_pass_dual_centroid_wfn_and_hartree_reuse(mesh2x2, ns_charge):
    from lxkit import memory
    memory.set_budget(1 << 30)
    from common.bispinor_init import LARGE_BLOCK_LIFT, RAW_KINETIC_BALANCE_LIFT
    from common.psi_G_store import load_parent_psi_G
    from common.wfn_layout import band_sphere_spec
    from gw import hartree
    from gw.gw_init import load_dual_centroid_parent_psi_G
    from runtime.padding import padded_axis, spec_divisor
    from wfn_loader import IBZRows

    nk, nb, ngkmax, fft_grid = 3, 7, 11, (4, 4, 4)
    rng = np.random.default_rng(903 + ns_charge)
    ngk = np.array([ngkmax - (k % 2) for k in range(nk)], np.int32)
    box = np.full((nk, ngkmax), 64, np.int32); gvecs = np.zeros((nk, ngkmax, 3), np.int32)
    for k in range(nk):
        ch = rng.choice(64, int(ngk[k]), replace=False); box[k, :int(ngk[k])] = ch
        gx, gy, gz = ch // 16, (ch // 4) % 4, ch % 4
        gvecs[k, :int(ngk[k])] = np.stack([np.where(gx >= 2, gx - 4, gx), np.where(gy >= 2, gy - 4, gy), np.where(gz >= 2, gz - 4, gz)], -1)
    kpts = np.column_stack([np.arange(nk) / float(nk), np.zeros((nk, 2))])
    psi2 = np.where((np.arange(ngkmax)[None, :] < ngk[:, None])[:, None, None, :], wf.cgrand(rng, nk, nb, 2, ngkmax), 0.0)
    kg = kpts[:, None, :] + gvecs; al = 0.5 / 137.035999084
    p0, p1 = psi2[:, :, 0, :], psi2[:, :, 1, :]
    psi_kb = np.stack([p0, p1, al * (kg[..., 2][:, None, :] * p0 + (kg[..., 0] - 1j * kg[..., 1])[:, None, :] * p1),
                       al * ((kg[..., 0] + 1j * kg[..., 1])[:, None, :] * p0 - kg[..., 2][:, None, :] * p1)], axis=2)
    lifts = {None: psi2, LARGE_BLOCK_LIFT: np.concatenate([psi2, np.zeros_like(psi2)], axis=2), RAW_KINETIC_BALANCE_LIFT: psi_kb}

    class _MockWfn:
        path = f"/virtual/wfn_{ns_charge}.h5"; nkpts = nk; nbands = nb; nspinor = 2; mesh = mesh2x2; physical_density_band_stop = 5
        def __init__(self): self.ngkmax = ngkmax; self.fft_grid = fft_grid; self._load_calls = 0
        def box_index(self, *, k="ibz"): return box.copy() if k == "ibz" else box[np.asarray(k.rows, np.int32)].copy()
        def kvecs(self, *, k="ibz"): return kpts.copy() if k == "ibz" else kpts[np.asarray(k.rows, np.int32)].copy()
        def release_read_staging(self): return None
        def load(self, *, bands, k="ibz", sharding=None, bispinor=False, bispinor_lift=None, **_kw):
            self._load_calls += 1; b0, b1 = int(bands[0]), int(bands[1])
            src = lifts[bispinor_lift] if bispinor else psi2
            sub = src[:, b0:b1] if k == "ibz" else src[np.asarray(k.rows, np.int32), b0:b1]
            sp = band_sphere_spec() if sharding is None else sharding
            npad = int(padded_axis(b1 - b0, int(spec_divisor(self.mesh, sp, axis=1)), name="b").carrier)
            if npad > sub.shape[1]:
                sub = np.pad(sub, ((0, 0), (0, npad - sub.shape[1]), (0, 0), (0, 0)))
            return wf.put(sub, self.mesh, sp)

    wfn = _MockWfn()
    cent_C, cent_T = rng.integers(0, 4, (7, 3), np.int32), rng.integers(0, 4, (10, 3), np.int32)
    meta_C = SimpleNamespace(fft_grid=fft_grid, nspinor=ns_charge, nk_tot=nk, n_rmu=7, n_rmu_padded=8, mu_basis=None, b_id_4_user=nb)
    meta_T = SimpleNamespace(fft_grid=fft_grid, nspinor=4, nk_tot=nk, n_rmu=10, n_rmu_padded=12, mu_basis=None, b_id_4_user=nb)
    ref_C = load_parent_psi_G(wfn=wfn, mesh_xy=mesh2x2, meta=meta_C, band_range=(0, nb), band_chunk=4, centroid_indices=cent_C, centroid_lattice=fft_grid, placement="device", store_band_range=(1, 6), bispinor=(ns_charge == 4), bispinor_lift=(LARGE_BLOCK_LIFT if ns_charge == 4 else None), k_domain="ibz", print_fn=lambda *a, **k: None)
    ref_T = load_parent_psi_G(wfn=wfn, mesh_xy=mesh2x2, meta=meta_T, band_range=(0, nb), band_chunk=4, centroid_indices=cent_T, centroid_lattice=fft_grid, placement="device", store_band_range=(1, 6), bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT, k_domain="ibz", print_fn=lambda *a, **k: None)
    assert wfn._load_calls == 4
    hartree.clear_retained_psi_G(); wfn._load_calls = 0
    dual = load_dual_centroid_parent_psi_G(wfn=wfn, mesh_xy=mesh2x2, meta_charge=meta_C, centroid_indices_charge=cent_C, meta_current=meta_T, centroid_indices_current=cent_T, band_range=(0, nb), band_chunk=4, store_band_range=(1, 6), need_charge_store=True, need_current_store=True, current_lift=RAW_KINETIC_BALANCE_LIFT, k_domain="ibz", hartree_nb=5, print_fn=lambda *a, **k: None)
    assert wfn._load_calls == 2
    assert wf.rel_err(wf.gather(dual.faces_charge[0]), wf.gather(ref_C.faces[0])) <= 1e-13
    assert wf.rel_err(wf.gather(dual.faces_current[0]), wf.gather(ref_T.faces[0])) <= 1e-13
    assert wf.rel_err(wf.gather(dual.parent_psi_charge.psi_G), wf.gather(ref_C.psi_G)) <= 1e-13
    assert wf.rel_err(wf.gather(dual.parent_psi_current.restore().psi_G), wf.gather(ref_T.psi_G)) <= 1e-13
    reused = hartree._consume_retained_psi_G(wfn=wfn, k_spec="ibz", nb_load=5, bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT, mesh=mesh2x2)
    assert reused is not None and wfn._load_calls == 2
    hartree.retain_occupied_psi_G(wfn=wfn, k_domain="ibz", nb_logical=5, bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT, mesh=mesh2x2, psi_G=reused)
    sub = hartree._consume_retained_psi_G(wfn=wfn, k_spec=IBZRows((2, 0)), nb_load=3, bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT, mesh=mesh2x2)
    assert sub is not None and wfn._load_calls == 2 and np.all(wf.gather(sub)[:, 3:, :, :] == 0.0)
    hartree.clear_retained_psi_G()


# ---------------------------------------------------------------------------
# 4. Restart Bundle v3/v2, In-Memory CC Tile, Checkpoint SHA-256 & Unified Eigenvector Writer
# ---------------------------------------------------------------------------

def test_restart_bundle_v3_v2_cc_tile_and_non_square_transpose(mesh2x2, tmp_path):
    import bse.bse_window as bw
    import file_io.restart_bundle as rb
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import write_restart_state_to_h5
    from file_io.wfn_basis import centroid_table_md5
    from gw.gw_init import _cc_tile_from_in_memory_capture, _restart_charge_basis
    from gw.restart_q_storage import PreUnfoldCapture
    from symmetry_maps import QirrOperator

    rng = np.random.default_rng(2026)
    V_np = np.zeros((4, 8, 8), np.complex128); vc = wf.cgrand(rng, 4, 6, 6)
    V_np[:, :6, :6] = 0.5 * (vc + np.conj(np.swapaxes(vc, -1, -2))) + 5.0 * np.eye(6)[None]
    G0_np = np.pad(wf.cgrand(rng, 6), (0, 2))
    enk_np = np.pad(np.linspace(-1., 2., 5)[None] + 0.05 * np.arange(2)[:, None], ((0, 0), (0, 1)))
    psi_C = np.pad(wf.cgrand(rng, 2, 5, 2, 6), ((0, 0), (0, 1), (0, 0), (0, 2)))
    psi_T = np.pad(wf.cgrand(rng, 2, 5, 4, 9), ((0, 0), (0, 1), (0, 0), (0, 3)))
    bs = SimpleNamespace(b0=0, b1=1, b2=3, b3=4, b4=6, b4_logical=5, b4_chi=5, b4_sigma=5, b4_green=5)
    pol = {"truncation_2d": False, "head_mode": "analytic", "vcoul_cutoff_ry": 12.0}
    c_tbl = np.arange(18, dtype=np.int32).reshape(6, 3)
    fattrs = {"centroids_charge_md5": centroid_table_md5(c_tbl, (4, 4, 4), (4, 4, 4)), "centroids_transverse_md5": centroid_table_md5(np.arange(27, dtype=np.int32).reshape(9, 3), (4, 4, 4), (4, 4, 4)), "charge_representation": "pauli_2spinor"}
    v3, v_shim, v2 = tmp_path / "r_v3.h5", tmp_path / "r_shim.h5", tmp_path / "r_v2.h5"

    opens = []; orig_si = SlabIO.__init__
    with patch.object(SlabIO, "__init__", lambda self, p, *a, **k: (opens.append((str(p), k.get("mode", a[0] if a else None))), orig_si(self, p, *a, **k))[1]):
        sess = rb.open_restart_bundle_v3_session(
            str(v3), n_rmu_logical=6, V_qmunu=wf.put(V_np, mesh2x2, P(None, "x", "y")), G0_mu_nu=wf.put(G0_np, mesh2x2, P("y")),
            enk_full=enk_np, psi_parent_y=wf.put(psi_C, mesh2x2, P(None, "x", None, "y")), psi_parent_y_transverse=wf.put(psi_T, mesh2x2, P(None, "x", None, "y")),
            n_rmu_transverse_logical=9, parent_k_rows=np.arange(2, dtype=np.int64), psi_layout="face", init_W0=True, mesh=mesh2x2, kgrid=(2, 2, 1),
            band_slices=bs, coulomb_policy=pol, file_attrs=fattrs)
        sess.close()
    assert opens == [(str(v3), "w")]
    write_restart_state_to_h5(
        str(v_shim), n_rmu_logical=6, V_qmunu=wf.put(V_np, mesh2x2, P(None, "x", "y")), G0_mu_nu=wf.put(G0_np, mesh2x2, P("y")),
        enk_full=enk_np, psi_parent_y=wf.put(psi_C, mesh2x2, P(None, "x", None, "y")), psi_parent_y_mun=wf.put(psi_C.transpose(0, 2, 3, 1), mesh2x2, P(None, None, "x", "y")),
        psi_parent_y_transverse=wf.put(psi_T, mesh2x2, P(None, "x", None, "y")), psi_parent_y_transverse_mun=wf.put(psi_T.transpose(0, 2, 3, 1), mesh2x2, P(None, None, "x", "y")),
        n_rmu_transverse_logical=9, parent_k_rows=np.arange(2, dtype=np.int64), psi_layout="face", init_W0=True, mesh=mesh2x2, kgrid=(2, 2, 1), band_slices=bs, coulomb_policy=pol)
    # Synthesize a legacy schema-v2 bundle with duplicate *_mun datasets on disk
    v2.write_bytes(v_shim.read_bytes())
    with h5py.File(v2, "a") as f2:
        del f2["restart_format_version"]
        f2.create_dataset("restart_format_version", data=np.int64(2))
        f2.create_dataset("psi_parent_y_mun", data=psi_C[:, :5, :, :6].transpose(0, 2, 3, 1))
        f2.create_dataset("psi_parent_y_transverse_mun", data=psi_T[:, :5, :, :9].transpose(0, 2, 3, 1))
    with h5py.File(v3, "r") as f3, h5py.File(v_shim, "r") as fs, h5py.File(v2, "r") as f2:
        assert int(f3["restart_format_version"][()]) == 3 and "psi_parent_y_mun" not in f3
        assert int(fs["restart_format_version"][()]) == 3 and "psi_parent_y_mun" not in fs
        assert int(f2["restart_format_version"][()]) == 2 and "psi_parent_y_mun" in f2
        assert v3.stat().st_size < v2.stat().st_size

    s_opens = []; orig_op = rb.open_h5_settled
    meta_stub = SimpleNamespace(sys_dim=3, n_rmu=6, n_rmu_padded=8, nspinor=2, fft_grid=(4, 4, 4), mu_basis=SimpleNamespace(lattice=(4, 4, 4)))
    with patch.object(rb, "open_h5_settled", side_effect=lambda p, m="r", *a, **k: (s_opens.append(m) if str(p) == str(v3) else None, orig_op(p, m, *a, **k))[1]), \
         patch.object(rb, "coulomb_policy_from_config", return_value=pol):
        rs3 = rb.load_restart_state_from_h5(str(v3), mesh2x2, band_slices=bs, n_rmu_logical=6)
        rb.describe_coulomb_policy_match(str(v3), SimpleNamespace(bispinor=True, bispinor_gw=True, truncation_2d=False, head=SimpleNamespace(mode="analytic"), coulomb=SimpleNamespace(vcoul_cutoff_ry=12.0)), meta_stub, stamped=rs3.coulomb_policy)
        st, _ = _restart_charge_basis(None, (0, 5), False, None, c_tbl, None, meta_stub, lambda *a, **k: None, str(v3), None, rs=rs3)
    assert s_opens == ["r"] and st["charge_representation"] == "pauli_2spinor"
    assert np.array_equal(wf.gather(rs3.psi_mun_parent), psi_C.transpose(0, 2, 3, 1))
    assert np.array_equal(wf.gather(rs3.psi_mun_parent_transverse), psi_T.transpose(0, 2, 3, 1))
    rs2 = rb.load_restart_state_from_h5(str(v2), mesh2x2, band_slices=bs, n_rmu_logical=6)
    assert rs2.format_version == 2 and np.array_equal(wf.gather(rs2.psi_mun_parent), wf.gather(rs3.psi_mun_parent))
    # Torn v2 refuses
    torn = tmp_path / "torn_v2.h5"; torn.write_bytes(v2.read_bytes())
    with h5py.File(torn, "a") as ft:
        del ft["psi_parent_y_mun"]
    with pytest.raises(ValueError):
        rb.load_restart_state_from_h5(str(torn), mesh2x2, band_slices=bs, n_rmu_logical=6)

    # In-memory bispinor CC tile (0 HDF5 opens)
    X_np = np.zeros((2, 8, 8), np.complex128); X_np[:, :6, :6] = wf.cgrand(rng, 2, 6, 6)
    cap = PreUnfoldCapture(name="V_qmunu", X_ibz=wf.put(X_np, mesh2x2, P(None, "x", "y")), n_rmu_logical=6,
                           q_irr_frac=np.array([[0., 0., 0.], [0.5, 0., 0.]]), irr_idx_q=np.array([0, 1, 0, 1], np.int32),
                           sym_idx_q=np.array([0, 0, 1, 1], np.int32), sym_perm=np.broadcast_to(np.arange(6, dtype=np.int32), (2, 6)).copy(),
                           L_table=np.zeros((2, 6, 3), np.int32), n_sym_spatial=2)
    with patch("h5py.File", side_effect=AssertionError("opened h5")):
        op = _cc_tile_from_in_memory_capture(cap, n_rmu_C=6, mesh_xy=mesh2x2)
        assert isinstance(op, QirrOperator) and np.array_equal(wf.gather(op.values), X_np)

    # Non-square 4x1 transpose + single apply_eqp_to_bse_window eval
    m41 = wf.make_mesh(4, 1)
    p41 = wf.cgrand(rng, 2, 8, 2, 4)
    assert np.array_equal(wf.gather(rb._psi_nmu_to_mun_program(m41, P(None, None, "x", "y"))(wf.put(p41, m41, P(None, "x", None, "y")))), p41.transpose(0, 2, 3, 1))
    enk_d = np.array([[-0.5, -0.2, 0.3, 0.6], [-0.4, -0.1, 0.4, 0.7]]); enk_q = enk_d + [[0., 0., 0.1, 0.1]] * 2
    mc, ec = [0], [0]; dat = {"n_val": 2, "n_cond": 2, "psi_c_X": np.zeros((2, 2, 1, 2)), "densified": False}
    with patch("file_io.restart_bundle.read_metadata", side_effect=lambda _: (mc.__setitem__(0, mc[0] + 1), {"energies": enk_d})[1]), \
         patch.object(bw, "refuse_eqp_on_a_qp_wfn"), \
         patch.object(bw, "apply_eqp_corrections", side_effect=lambda e, *a, **k: (ec.__setitem__(0, ec[0] + 1), enk_q)[1]), \
         patch.object(bw, "resolve_n_occ", return_value=2):
        bw.apply_eqp_to_bse_window(dat, "r.h5", "e.dat", "i.in", mesh_shape=(2, 2), degeneracy_mode="off")
    assert mc == [1] and ec == [1] and np.allclose(dat["eps_c"], enk_q[:, 2:])


def test_sigma_checkpoint_in_flight_sha256_bsemat_waves_and_unified_evec_writer(mesh2x2, tmp_path):
    import bse.bse_io as bse_io
    import bse.bse_window as bw
    import file_io.sigma_checkpoint as sc
    from bse.bsemat_export import _parent_columns
    from file_io.slab_io import SlabIO

    rng = np.random.default_rng(314)
    cubes = {"sig_c": wf.put(wf.cgrand(rng, 3, 6, 8), mesh2x2, P(None, "x", "y")),
             "sig_x": wf.put(rng.standard_normal((2, 4, 5)), mesh2x2, P(None, "x", None)),
             "meta_cube": wf.put_rep(wf.cgrand(rng, 2, 3), mesh2x2)}
    large_state = {"step": 7, "blob": [float(i) * 0.125 for i in range(1200)], "tag": "x" * 2048}
    assert len(pickle.dumps(large_state, protocol=pickle.HIGHEST_PROTOCOL)) > 6000
    ckpt = tmp_path / "sigma_ckpt.h5"
    disk_reads, orig_gi = [], h5py.Dataset.__getitem__
    with patch.object(h5py.Dataset, "__getitem__", lambda ds, k: (disk_reads.append(ds.name) if ds.name.rsplit("/", 1)[-1] in cubes else None, orig_gi(ds, k))[1]):
        nb, _ = sc.write_sigma_checkpoint(ckpt, identity={"r": 1}, cubes=cubes, mesh=mesh2x2, host={"done": 2}, schema="w9_v1", state=large_state)
    assert nb > 0 and disk_reads == []
    with h5py.File(ckpt, "r") as f:
        rec = json.loads(bytes(f["record"][()]))
    assert rec["cubes_digest"] == sc._cubes_digest(ckpt, rec["cubes"], stage="t.v", digest_tiles=rec["cubes_digest_tiles"])
    with patch.object(sc, "_cubes_digest", side_effect=AssertionError("re-read")):
        gc_, gh, gs, _ = sc.read_sigma_checkpoint(ckpt, identity={"r": 1}, mesh=mesh2x2, schema="w9_v1", discard=False, cubes=True, print_fn=lambda *a, **k: None)
    assert gh == {"done": 2} and gs == large_state and all(np.array_equal(wf.gather(gc_[k]), wf.gather(v)) for k, v in cubes.items())
    # Cross-mesh 4x1 resume + tamper refusal
    g41, h41, s41, _ = sc.read_sigma_checkpoint(ckpt, identity={"r": 1}, mesh=wf.make_mesh(4, 1), schema="w9_v1", discard=False, cubes=True, print_fn=lambda *a, **k: None)
    assert h41 == {"done": 2} and s41 == large_state
    tamp = tmp_path / "tamp.h5"; tamp.write_bytes(ckpt.read_bytes())
    with h5py.File(tamp, "a") as ft:
        arr = ft["sig_c"][()]; arr[0, 0, 0] += 1e-12; ft["sig_c"][...] = arr
    assert sc.read_sigma_checkpoint(tamp, identity={"r": 1}, mesh=mesh2x2, schema="w9_v1", discard=False, cubes=True, print_fn=lambda *a, **k: None)[0] is None

    # bsemat_export._parent_columns wave batching
    zp = tmp_path / "zeta_waves.h5"; vals = wf.cgrand(rng, 4, 7, 12)
    gt = _write_gflat_zeta(zp, vals, ngk_per_q=[12, 6, 5, 7], celvol=123.45, fft_grid=(8, 8, 8))
    need = [(0, gt[0][i]) for i in range(10)] + [(1, gt[1][0]), (1, gt[1][3]), (1, gt[1][0]), (2, gt[2][4]), (3, gt[3][2])]
    ucalls, orig_rs = [], SlabIO.read_slabs
    with patch.object(SlabIO, "read_slabs", lambda self, name, *a, **k: (ucalls.append((name, len(k["offsets"]))), orig_rs(self, name, *a, **k))[1]):
        cols, omega = _parent_columns(need, zeta_path=str(zp), n_qi=4, n_rmu=7, n_rmu_pad=8, mesh_xy=mesh2x2)
    assert omega == pytest.approx(123.45) and ("zeta_q_G", 4) in ucalls and ("zeta_q_G", 2) in ucalls
    for p, g in set(need):
        got = wf.gather(cols[(p, g)])
        assert wf.rel_err(got[:7], vals[p, :7, gt[p].index(g)] / math.sqrt(123.45)) <= 1e-13 and np.all(got[7:] == 0.0)

    # Unified bse_io / bse_window write_eigenvectors_stream (contiguous serial + SlabIO parallel)
    wfn_p = wf.make_minimal_wfn_h5(tmp_path / "WFN_evec.h5", nk=2, nb=8, celvol=200.0)
    evals_ry = np.array([0.11, 0.17, 0.23])
    for use_tda in (True, False):
        n_comp = 1 if use_tda else 2
        raw = np.zeros((3, n_comp, 4, 4, 2), np.complex128)
        raw[:, :, :2, :3, :] = wf.cgrand(rng, 3, n_comp, 2, 3, 2)
        ev_sh = wf.put(raw, mesh2x2, P(None, None, "x", "y", None))
        wkeys, gcnt = [], [0]
        orig_si, orig_g = h5py.Dataset.__setitem__, bse_io.gather_to_host
        out_ser = str(tmp_path / f"evec_ser_{use_tda}.h5")
        with patch.object(h5py.Dataset, "__setitem__", lambda ds, k, v: (wkeys.append((k, tuple(np.asarray(v).shape))) if "eigenvectors" in ds.name else None, orig_si(ds, k, v))[1]), \
             patch.object(bse_io, "gather_to_host", side_effect=lambda a: (gcnt.__setitem__(0, gcnt[0] + 1), orig_g(a))[1]):
            bse_io._write_eigenvectors_serial(out_ser, evals_ry, ev_sh, 3, 2, 2, 1, 1, 3, use_tda=use_tda, spin_kernel=1, wfn_path=str(wfn_p), wfn_grid=True)
        assert gcnt == [4] and len(wkeys) == 3 * (1 if use_tda else 4)
        assert all(sh == (2, 2, 3, 1, 2) for _, sh in wkeys)
        # Forwarding wrapper in bse_window routes cleanly to unified bse_io writer (SlabIO path on sharded array)
        out_par = str(tmp_path / f"evec_par_{use_tda}.h5")
        bw.write_eigenvectors_stream(out_par, evals_ry, ev_sh, 3, 2, 2, 1, 1, 3, use_tda=use_tda, spin_kernel=1, wfn_path=str(wfn_p), wfn_grid=True, mesh_xy=mesh2x2)
        with h5py.File(out_ser, "r") as fs, h5py.File(out_par, "r") as fp:
            for dname in ("eigenvectors", "eigenvectors_left", "eigenvectors_deexcitation", "eigenvectors_deexcitation_left"):
                assert np.array_equal(fs[f"exciton_data/{dname}"][()], fp[f"exciton_data/{dname}"][()])
