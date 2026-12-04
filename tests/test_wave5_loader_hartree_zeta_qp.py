"""P4 GPU + CPU regression tests for Wave 5 Worker 3:
- native_provider _sha256 / _read_bundle / open_and_attest fast-path & tamper safety
- gflat_memory_model fixed-tile cap + local/dist invariance + zeta_mubatch nb-chunk parity
- hartree zero-xsdata / zero-get_DFT_mtxels import + Poisson/Hartree energy parity
- small replicated qp_eigh zero-compile host fast-path parity
- aot_memory.step_up initial_bytes skip + c_q_from_psi_sm fused pad-diagonal parity
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import runtime  # must precede jax/numpy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


@pytest.fixture(scope="module")
def mesh():
    stack = runtime.initialize_communicator_stack()
    jax.config.update("jax_enable_x64", True)
    return stack.mesh


def _put(arr, mesh, spec):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _age_past_racy_window():
    # Sleep strictly past native_provider._RACY_NS (50 ms) so stat fingerprints cache.
    time.sleep(0.065)


# ---------------------------------------------------------------------------
# 1. native_provider: memoized _sha256, _read_bundle, open_and_attest fast-path
# ---------------------------------------------------------------------------

def test_native_provider_sha256_memoizes_and_detects_tamper(tmp_path, monkeypatch):
    from lxkit import native_provider as npv

    monkeypatch.setattr(npv, "_SHA256_CACHE", {})
    blob = tmp_path / "libdummy.so"
    blob.write_bytes(b"A" * 8192)
    _age_past_racy_window()

    opens = 0
    real_open = Path.open

    def counted_open(self, *a, **kw):
        nonlocal opens
        mode = a[0] if a else kw.get("mode", "r")
        if self.resolve() == blob.resolve() and "r" in str(mode):
            opens += 1
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", counted_open)
    h1 = npv._sha256(blob)
    h2 = npv._sha256(blob)
    h3 = npv._sha256(blob)
    assert h1 == h2 == h3 == hashlib.sha256(b"A" * 8192).hexdigest()
    assert opens == 1, f"expected 1 disk hash read on unchanged file, got {opens}"

    # Same-size tamper on disk must invalidate immediately (new mtime/ctime + racy window).
    blob.write_bytes(b"B" * 8192)
    h4 = npv._sha256(blob)
    assert h4 == hashlib.sha256(b"B" * 8192).hexdigest()
    assert h4 != h1
    assert opens == 2


def test_native_provider_open_and_attest_fast_path_and_tamper_refusal(tmp_path, monkeypatch):
    from lxkit import native_provider as npv

    monkeypatch.setattr(npv, "_SHA256_CACHE", {})
    monkeypatch.setattr(npv, "_BUNDLE_CACHE", {})
    monkeypatch.setattr(npv, "_ENFORCED", {})
    monkeypatch.setattr(npv, "_PLATFORM_LEG", {})
    monkeypatch.setattr(npv, "_REVERIFIED", [False])
    monkeypatch.setattr(npv, "_PRIVATE_HANDLES", {})
    monkeypatch.setattr(npv, "_DLOPEN_ORDER", [])
    monkeypatch.setattr(npv, "_ANNOUNCED", set())

    leg = tmp_path / "liblorrax_ffi.so"
    dep = tmp_path / "libdep.so.1"
    leg.write_bytes(b"leg-bytes-v1" * 512)
    dep.write_bytes(b"dep-bytes-v1" * 512)
    leg_sha = hashlib.sha256(leg.read_bytes()).hexdigest()
    dep_sha = hashlib.sha256(dep.read_bytes()).hexdigest()
    rec_path = npv.closure_record_path(leg)
    rec_path.write_text(json.dumps({
        "schema": npv.CLOSURE_SCHEMA,
        "platform": "CUDA",
        "leg_sha256": leg_sha,
        "libraries": [{
            "soname": dep.name,
            "path": str(dep),
            "sha256": dep_sha,
            "bytes": dep.stat().st_size,
            "mtime_ns": 0,  # force hash check on first open
            "role": "pinned",
            "family": "libdep",
        }],
    }), encoding="utf-8")
    _age_past_racy_window()

    def _abi_fn():
        return 14

    fake_lib = SimpleNamespace(lorrax_ffi_abi_version=_abi_fn)
    cdll_calls = []
    sha_calls = []
    real_sha = npv._sha256

    def spy_sha(p):
        sha_calls.append(Path(p).name)
        return real_sha(p)

    monkeypatch.setattr(npv, "_sha256", spy_sha)
    monkeypatch.setattr(npv, "_prefer_process_hdf5", lambda **kw: False)
    monkeypatch.setattr(npv, "_mapped_sonames", lambda: {dep.resolve(): dep.name, leg.resolve(): leg.name})
    monkeypatch.setattr(npv, "_mapped_paths", lambda: {dep.resolve(), leg.resolve()})
    monkeypatch.setattr(npv, "_actual_symbol_origin", lambda lib, sym: leg.resolve())
    monkeypatch.setattr(npv.ctypes, "CDLL", lambda path, mode=0: (cdll_calls.append(Path(path).name), fake_lib)[1])

    kw = dict(platform="CUDA", expected_abi=14,
              abi_symbols={"CUDA": "lorrax_ffi_abi_version"},
              build_hint="fixture")
    lib1, orig1 = npv.open_and_attest(leg, **kw)
    assert lib1 is fake_lib and orig1 == leg.resolve()
    first_cdll = len(cdll_calls)
    first_sha = len(sha_calls)
    assert first_cdll >= 1 and first_sha >= 2

    # Second open (e.g. distrib_la.loader after ffi_loader): hits fast-path with 0 dlopen & 0 sha256!
    lib2, orig2 = npv.open_and_attest(leg, **kw)
    assert lib2 is fake_lib and orig2 == leg.resolve()
    assert len(cdll_calls) == first_cdll
    assert len(sha_calls) == first_sha

    # Wrong ABI must NOT take fast-path and must refuse!
    with pytest.raises(npv.NativeAbiMismatch, match="ABI MISMATCH"):
        npv.open_and_attest(leg, **{**kw, "expected_abi": 15})

    # Tampering a recorded dependency on disk must NOT take fast-path and must refuse!
    dep.write_bytes(b"dep-bytes-XX" * 512)
    with pytest.raises(npv.LibraryUnusable, match="changed content since the build"):
        npv.open_and_attest(leg, **kw)


# ---------------------------------------------------------------------------
# 2. gflat_memory_model bounded plane tile + local/dist invariance + nb-chunk
# ---------------------------------------------------------------------------

def test_gflat_plan_bounded_plane_tile_and_local_dist_invariance(mesh):
    from gw.gflat_memory_model import plan_zeta_route_g
    from runtime.tiles import TILE_BYTES

    meta = SimpleNamespace(
        nk_tot=64, nspinor=2, n_rmu=144, n_rmu_padded=144, fft_grid=(36, 36, 36),
    )
    kw = dict(
        meta=meta, mesh_xy=mesh, n_q_selected=10, ngkmax=2500,
        psi_ngkmax=1400, fit_nb=100, n_col=300, n_s=30,
        n_parent=10, orbit_width=1, factor_on_face=True,
    )
    plan_local = plan_zeta_route_g(budget_gb=31.58, **kw)
    plan_dist = plan_zeta_route_g(budget_gb=28.00, **kw)

    # Local and dist budgets pick the exact same kernel geometry (shared XLA cache key).
    assert (plan_local.b, plan_local.r_sub, plan_local.c_out, plan_local.n_blk) == (
        plan_dist.b, plan_dist.r_sub, plan_dist.c_out, plan_dist.n_blk
    )
    # Plane stage working set is strictly bounded near 2*TILE_BYTES (not 25+ GB!).
    assert plan_local.hwm_bytes < 3.5 * TILE_BYTES
    assert plan_local.n_blk == 1
    assert plan_local.c_out < plan_local.b // int(mesh.size)


def test_zeta_mubatch_band_chunk_parity(mesh):
    from isdf.zeta_mubatch import make_route_g_kernel
    from runtime.padding import padded_axis

    P_ = int(mesh.size)
    kgrid = (2, 1, 1)
    nk = 2
    n_src = 2
    fft_grid = (4, 4, 4)
    ns = 2
    nb = 10  # deliberately not divisible by nb_chunk=3
    ngk_loc = 4
    ngk_pad = ngk_loc * P_
    b = 2 * P_
    c = b // P_
    Q = 2
    n_col = 4
    n_s = 4
    n_g = 4

    rng = np.random.default_rng(2026)
    psi_bar = _put(
        rng.normal(size=(n_src, nb, ns, ngk_pad)) + 1j * rng.normal(size=(n_src, nb, ns, ngk_pad)),
        mesh, P(None, None, None, ("x", "y")),
    )
    w_l = _put(rng.uniform(0.5, 1.5, size=(nb,)), mesh, P())
    w_r = _put(rng.uniform(0.5, 1.5, size=(nb,)), mesh, P())
    kvecs = _put(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]), mesh, P())
    g3 = _put(rng.integers(-1, 2, size=(n_src, ngk_pad, 3), dtype=np.int32),
              mesh, P(None, ("x", "y"), None))
    xmu = _put(rng.uniform(0.0, 1.0, size=(b, 3)), mesh, P())
    live = _put(np.ones((b,), dtype=np.float64), mesh, P())

    cyl_index = _put(np.zeros((nk, n_col, n_s), dtype=np.int32), mesh, P())
    cyl_axis = _put(np.arange(n_s, dtype=np.int32), mesh, P())
    zc = _put(np.arange(4, dtype=np.int32), mesh, P())
    za = _put(np.arange(4, dtype=np.int32), mesh, P())
    zflat = _put(np.zeros((Q, n_g), dtype=np.int32), mesh, P())
    unf = (
        _put(np.arange(nk, dtype=np.int32), mesh, P()),
        _put(np.zeros((nk,), dtype=np.int32), mesh, P()),
        _put(np.zeros((nk,), dtype=bool), mesh, P()),
        _put(np.broadcast_to(np.eye(ns, dtype=np.complex128), (nk, ns, ns)).copy(), mesh, P()),
        _put(np.broadcast_to(np.arange(ngk_pad, dtype=np.int32), (nk, ngk_pad)).copy(), mesh, P()),
        _put(np.ones((nk, ngk_pad), dtype=np.complex128), mesh, P()),
        kvecs,
    )
    lt = (
        _put(np.broadcast_to(np.arange(c, dtype=np.int32), (P_, 1, c)).copy(), mesh, P(("x", "y"))),
        _put(np.zeros((P_, 1, c, 3), dtype=np.int32), mesh, P(("x", "y"))),
    )
    q_axis = padded_axis(Q, P_, name="test q")
    common_kw = dict(
        mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=b,
        q_sel=np.arange(Q, dtype=np.int32), q_axis=q_axis, q_neg=None,
        qvec_frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        n_col=n_col, n_s=n_s, plane_from_col=np.arange(16, dtype=np.int32) % n_col,
        n_pg=2, axis=0, n_src=n_src, vertices=(0,), c_out=c, n_blk=1, n_pc=2,
        stop_at="source",
    )
    k_ref = make_route_g_kernel(**common_kw, nb_chunk=None)
    k_chk = make_route_g_kernel(**common_kw, nb_chunk=3)
    args = (psi_bar, w_l, w_r, kvecs, g3, xmu, live, (cyl_index, cyl_axis), (zc, za, zflat), unf, lt)
    out_ref = _gather(k_ref(*args)[0])
    out_chk = _gather(k_chk(*args)[0])
    np.testing.assert_allclose(out_chk, out_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Hartree: zero get_DFT_mtxels / xsdata import + exact Poisson parity
# ---------------------------------------------------------------------------

def test_hartree_zero_xsdata_import_and_poisson_parity(mesh):
    # Verify importing gw.hartree + gw.qsgw_density never loads psp.get_DFT_mtxels or xsdata.
    if jax.process_index() == 0:
        code = (
            "import sys; import gw.hartree, gw.qsgw_density; "
            "assert 'psp.get_DFT_mtxels' not in sys.modules, 'loaded psp.get_DFT_mtxels'; "
            "assert not any(m == 'xsdata' or m.startswith('xsdata.') for m in sys.modules), 'loaded xsdata'"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr

    from gw.hartree import hartree_potential_from_rho

    nx, ny, nz = 8, 8, 8
    L = 10.0
    volume = L ** 3
    b = 2.0 * np.pi / L
    bvec = np.eye(3, dtype=np.float64) * b
    bdot = bvec @ bvec.T
    x = np.arange(nx, dtype=np.float64) / nx
    # Single cosine mode: rho(r) = rho0 + A cos(2*pi*x) -> V_H(r) = (8*pi / b^2) * A cos(2*pi*x)
    rho0 = 2.0 / volume
    amp = 0.25 / volume
    rho_np = np.broadcast_to(rho0 + amp * np.cos(2.0 * np.pi * x)[:, None, None], (nx, ny, nz)).copy()
    wfn = SimpleNamespace(
        cell_volume=volume, bdot=bdot, bvec=bvec, blat=1.0,
        ntran=1, sym_matrices=None, translations=None,
    )
    rho_dev = _put(rho_np, mesh, P())
    V_H = hartree_potential_from_rho(
        rho_dev, wfn, truncation_2d=False, expected_electrons=2.0,
        already_symmetrized=True, mesh=mesh, print_fn=lambda *_: None,
    )
    V_H_expected = (8.0 * np.pi / (b ** 2)) * amp * np.broadcast_to(
        np.cos(2.0 * np.pi * x)[:, None, None], (nx, ny, nz))
    np.testing.assert_allclose(np.asarray(V_H), V_H_expected, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Small replicated qp_eigh zero-compile host fast-path parity
# ---------------------------------------------------------------------------

def test_qp_eigh_small_replicated_zero_compile_parity(mesh):
    from gw.qsgw_density import distributed_eigh_bands
    from gw.sc_iteration import qp_eigh

    nk, nb = 8, 16
    rng = np.random.default_rng(77)
    A = rng.normal(size=(nk, nb, nb)) + 1j * rng.normal(size=(nk, nb, nb))
    H_np = 0.5 * (A + np.swapaxes(np.conj(A), -1, -2))
    H_rep = _put(H_np, mesh, P(None, None, None))
    cfg = SimpleNamespace(sc=SimpleNamespace(eigh="auto"))

    with patch("gw.sc_iteration._sc_eigh_bands", side_effect=AssertionError("should not invoke device eigh")):
        E_fast, U_fast = qp_eigh(H_rep, mesh_xy=mesh, config=cfg, print_fn=lambda *_: None)

    assert isinstance(E_fast, np.ndarray) and isinstance(U_fast, np.ndarray)
    H_face = _put(H_np, mesh, P(None, "x", "y"))
    E_ref, _ = distributed_eigh_bands(
        H_face, mesh=mesh, distrib_la_backend="off", distrib_la_batched_route="batch_reshard",
    )
    np.testing.assert_allclose(E_fast, _gather(E_ref), rtol=1e-13, atol=1e-13)
    # Check eigenpair residual H U = U diag(E)
    resid = np.max(np.abs(np.einsum("kij,kjm->kim", H_np, U_fast) - U_fast * E_fast[:, None, :]))
    assert resid < 1e-12


# ---------------------------------------------------------------------------
# 5. aot_memory.step_up initial_bytes skip
# ---------------------------------------------------------------------------

def test_aot_step_up_initial_bytes_skips_redundant_collective(mesh):
    from runtime import aot_memory

    with patch.object(aot_memory, "agreed_chunk", side_effect=AssertionError("redundant agreed_chunk")):
        val, comp = aot_memory.step_up(
            1, 8, build=lambda v: None, compiled="exe",
            figure=lambda ex: 1 << 20, room=1 << 30, initial_bytes=1 << 20,
        )
    assert val == 1 and comp == "exe"
