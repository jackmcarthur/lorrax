"""Wave 27C-3 P4 unit tests: cold-setup < 20s fixes, Class 1/2/4/5/7/8 antipattern seals."""
from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = jax.devices()
    assert len(devs) >= int(np.prod(shape)), f"Need >= {int(np.prod(shape))} devices, got {len(devs)}"
    return Mesh(np.asarray(devs[: int(np.prod(shape))]).reshape(shape), ("x", "y"))


def _repo_pythonpath() -> str:
    repo = Path(__file__).resolve().parents[2]
    return os.pathsep.join([
        str(repo / "src"),
        *(str(p / "src") for p in sorted((repo / "services").iterdir()) if (p / "src").is_dir()),
    ])


# ---------------------------------------------------------------------------
# 1. Subprocess zero-compile import of ALL drivers + core modules & lazy gamma_matrices
# ---------------------------------------------------------------------------


def test_w27c_zero_xla_compiles_on_all_drivers_and_core_modules_import():
    """Importing all LORRAX chain drivers + core modules triggers ZERO XLA compiles."""
    env = os.environ.copy()
    env["PYTHONPATH"] = _repo_pythonpath()
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["JAX_ENABLE_X64"] = "1"
    env["JAX_LOG_COMPILES"] = "1"
    mods = [
        # Chain drivers + downfold CLI
        "centroid.kmeans_cli",
        "psp.get_dipole_mtxels",
        "gw.kin_ion_io",
        "gw.gw_jax",
        "bse.bse_jax",
        "bandstructure.htransform",
        "bse.exciton_bands",
        "gw.downfold_cli",
        # Core & previously hazardous modules
        "common.gamma_matrices",
        "common.wfn_transforms",
        "bse.absorption_haydock",
        "bse.bse_gmres",
        "bse.bse_w_exact",
        "bse.head_resolvent",
        "bse.w_ladder",
        "bse.bse_nontda",
        "bse.bse_ring_comm",
        "bse.w_omega_chain",
        "bse.exchange_path",
        "bse.vq_interp",
        "centroid.distribution",
        "psp.run_nscf",
        "psp.run_sternheimer",
        "gw.tangential_reduction",
        "gw.mpa.sector_sigma",
        "gw.photon_sigma",
        "gw.wavefunction_bundle",
        "gw.sc_iteration",
        "ffi.cpp.gate_one_odr",
        "symmetry_maps.unfold_load",
        "wfn_loader.loader",
        "lxkit.native_provider",
        "file_io._slab_io_ffi",
    ]
    code = (
        "import importlib, logging, sys; "
        "logging.basicConfig(level=logging.WARNING, stream=sys.stderr); "
        f"mods = {mods!r}; "
        "[importlib.import_module(m) for m in mods]; "
        "print('IMPORT_OK', len(mods))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env, capture_output=True, text=True, check=True,
    )
    assert f"IMPORT_OK {len(mods)}" in proc.stdout
    compile_lines = [
        ln for ln in (proc.stderr + "\n" + proc.stdout).splitlines()
        if "Compiling jit(" in ln or "Finished XLA compilation" in ln
    ]
    assert compile_lines == [], "Unexpected import-time XLA compiles:\n" + "\n".join(compile_lines)


def test_w27c_gamma_matrices_import_does_not_import_jax():
    """Importing common.gamma_matrices must not import jax until first device access."""
    env = os.environ.copy()
    env["PYTHONPATH"] = _repo_pythonpath()
    env["JAX_ENABLE_X64"] = "1"
    code = (
        "import sys; "
        "import common.gamma_matrices as gm; "
        "assert 'jax' not in sys.modules, 'gamma_matrices eagerly imported jax'; "
        "assert 'jax.numpy' not in sys.modules, 'gamma_matrices eagerly imported jax.numpy'; "
        "g0 = gm.gamma0; "
        "assert 'jax' in sys.modules; "
        "assert g0.shape == (4, 4); "
        "print('GAMMA_LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "GAMMA_LAZY_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. lxkit.native_provider node-local fcntl.flock SHA-256 cache reuse
# ---------------------------------------------------------------------------


def test_w27c_native_provider_flock_sha256_cache_reuse(monkeypatch, tmp_path):
    """Node-local flock serializes fresh-node SHA-256 hashing so peer ranks hit warm JSON."""
    from lxkit import native_provider as npv

    cache_file = tmp_path / "native_sha256_v1.json"
    monkeypatch.setattr(npv, "_disk_sha_cache_path", lambda: cache_file)
    monkeypatch.setattr(npv, "_RACY_NS", 0)

    f1 = tmp_path / "libfake_a.so"
    f2 = tmp_path / "libfake_b.so"
    f3 = tmp_path / "libfake_c.so"
    size = max(npv._DISK_SHA_MIN_BYTES + 16, 1024 * 1024 + 16)
    f1.write_bytes(b"A" * size)
    f2.write_bytes(b"B" * size)
    f3.write_bytes(b"C" * size)

    orig_digest = npv._digest_file
    digest_calls: list[str] = []

    def _spy_digest(p: Path) -> str:
        digest_calls.append(p.name)
        return orig_digest(p)

    monkeypatch.setattr(npv, "_digest_file", _spy_digest)

    def _reset_mem_cache() -> None:
        with npv._SHA_LOCK:
            npv._SHA256_CACHE.clear()
            npv._DISK_SHA_CACHE.clear()
            npv._DISK_SHA_LOADED = False

    # Rank 0 cold prefetch hashes f1 and f2 once each and persists JSON + lockfile.
    _reset_mem_cache()
    npv._prefetch_sha256([f1, f2])
    assert sorted(digest_calls) == ["libfake_a.so", "libfake_b.so"]
    assert cache_file.is_file()
    assert cache_file.with_suffix(".lock").is_file()
    doc = json.loads(cache_file.read_text(encoding="utf-8"))
    assert doc["schema"] == 1 and len(doc["entries"]) == 2
    expected_a = orig_digest(f1)
    expected_b = orig_digest(f2)

    # Fresh peer rank on the same node hits warm JSON cache with ZERO _digest_file calls.
    digest_calls.clear()
    _reset_mem_cache()
    npv._prefetch_sha256([f1, f2])
    assert npv._sha256(f1) == expected_a
    assert npv._sha256(f2) == expected_b
    assert digest_calls == [], f"Peer rank re-hashed cached files: {digest_calls}"

    # Concurrent cold misses on f3 serialize through flock so f3 is hashed ONCE.
    digest_calls.clear()
    _reset_mem_cache()
    expected_c = orig_digest(f3)

    def _worker(_idx: int) -> str:
        # Simulate independent process starting without in-memory cache populated
        with npv._SHA_LOCK:
            npv._SHA256_CACHE.clear()
            npv._DISK_SHA_CACHE.clear()
            npv._DISK_SHA_LOADED = False
        return npv._sha256(f3)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(4)))
    assert all(r == expected_c for r in results)
    assert digest_calls == ["libfake_c.so"], (
        f"Expected exactly 1 cold hash under flock, got {digest_calls}"
    )

    # MF-2: caller OSError inside _disk_sha_flock propagates cleanly (no double-yield RuntimeError).
    with pytest.raises(OSError, match="boom_inside_lock"):
        with npv._disk_sha_flock(cache_file) as locked:
            assert locked is True
            raise OSError("boom_inside_lock")


# ---------------------------------------------------------------------------
# 3. Warm-cache zero-sleep NVRTC header staging & rank-0-only cold probe
# ---------------------------------------------------------------------------


def test_w27c_warm_cache_nvrtc_staging_zero_sleep_zero_barrier(monkeypatch, tmp_path):
    """Warm stamp hit launches stage_nvrtc_headers() asynchronously with ZERO sleep and ZERO barrier."""
    import time
    import runtime

    stage_dir = tmp_path / "nvrtc_warm"
    stage_dir.mkdir()
    # Deliberately NO .complete_cufftdx marker: warm path must NOT wait or sleep!
    stage_calls: list[str] = []
    mesh = types.SimpleNamespace(size=4)

    monkeypatch.setattr("ffi.fft.kconv_backend", lambda _m: "mathdx")
    monkeypatch.setattr("ffi.fft.has_valid_kconv_ready_stamp", lambda _m: True)
    monkeypatch.setattr(
        "ffi.fft.stage_nvrtc_headers",
        lambda: (stage_calls.append("stage") or str(stage_dir)),
    )
    monkeypatch.setattr(
        "ffi.fft.wait_nvrtc_headers_cufftdx",
        lambda *a, **k: pytest.fail("Warm cache path must not wait for headers"),
    )
    monkeypatch.setattr(
        "common.collectives.barrier",
        lambda tag: pytest.fail(f"Warm cache path must not barrier ({tag})"),
    )
    monkeypatch.setattr(
        time, "sleep",
        lambda dt: pytest.fail(f"Warm cache path must not sleep ({dt})"),
    )
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setitem(
        sys.modules, "__main__",
        types.SimpleNamespace(__spec__=types.SimpleNamespace(name="gw.gw_jax")),
    )

    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setenv("SLURM_PROCID", "0")
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == str(stage_dir)
    assert stage_calls == ["stage"]

    stage_calls.clear()
    monkeypatch.setenv("SLURM_LOCALID", "2")
    monkeypatch.setenv("SLURM_PROCID", "2")
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == ""
    assert stage_calls == []


def test_w27c_cold_cache_rank0_only_staging_and_probe_toolchain(monkeypatch, tmp_path):
    """Cold stamp miss stages headers and compiles probe_toolchain() on rank 0 ONLY."""
    import runtime
    from ffi import fft as ffi_fft

    stage_dir = tmp_path / "nvrtc_cold"
    stage_dir.mkdir()
    (stage_dir / ".complete_cufftdx").write_text("")
    mesh = _mesh4((2, 2))

    # --- Part A: _stage_nvrtc_headers_node_local on cold cache stages on every node's local rank 0,
    # waits ONLY on global rank 0, and emits ZERO global barriers (no multi-node skew deadlock). ---
    orig_has_stamp = ffi_fft.has_valid_kconv_ready_stamp
    stage_calls: list[str] = []
    wait_calls: list[tuple[str, float]] = []
    barriers: list[str] = []
    monkeypatch.setattr("ffi.fft.kconv_backend", lambda _m: "mathdx")
    monkeypatch.setattr("ffi.fft.has_valid_kconv_ready_stamp", lambda _m: False)
    monkeypatch.setattr(
        "ffi.fft.stage_nvrtc_headers",
        lambda: (stage_calls.append("stage") or str(stage_dir)),
    )
    monkeypatch.setattr(
        "ffi.fft.wait_nvrtc_headers_cufftdx",
        lambda path, timeout_s=15.0: (wait_calls.append((path, timeout_s)) or True),
    )
    monkeypatch.setattr("common.collectives.barrier", lambda tag: barriers.append(tag))
    monkeypatch.setattr(jax, "process_count", lambda: 8)
    monkeypatch.setitem(
        sys.modules, "__main__",
        types.SimpleNamespace(__spec__=types.SimpleNamespace(name="gw.gw_jax")),
    )

    # Global rank 0 (node 0, local rank 0) launches async staging with zero blocking wait and zero barrier (W29 Rule 11)
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setenv("SLURM_PROCID", "0")
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == str(stage_dir)
    assert stage_calls == ["stage"]
    assert wait_calls == []
    assert barriers == []

    # Node 1 local rank 0 (global rank 4) launches async staging for its node, does NOT wait, zero barrier
    stage_calls.clear()
    wait_calls.clear()
    barriers.clear()
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setenv("SLURM_PROCID", "4")
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == str(stage_dir)
    assert stage_calls == ["stage"]
    assert wait_calls == []
    assert barriers == []

    # Node 1 local rank 1 (global rank 5) skips staging and waiting, zero barrier
    stage_calls.clear()
    wait_calls.clear()
    barriers.clear()
    monkeypatch.setenv("SLURM_LOCALID", "1")
    monkeypatch.setenv("SLURM_PROCID", "5")
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == ""
    assert stage_calls == []
    assert wait_calls == []
    assert barriers == []

    # --- Part B: _probe_kconv_compile runs _probe_kconv_jit on rank 0 ONLY ---
    monkeypatch.setattr(ffi_fft, "has_valid_kconv_ready_stamp", orig_has_stamp)
    cubin_dir = str(tmp_path / "cubin_cache")
    payload = {
        "schema": 1,
        "sm_arch": "8.0",
        "mathdx_version": "0.2.0|deadbeef",
        "nvrtc_version": "runtime=12.4",
        "liblorrax_ffi_sha256": "a" * 64,
    }
    probe_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(ffi_fft, "cubin_cache_dir", lambda: cubin_dir)
    monkeypatch.setattr(ffi_fft, "_kconv_ready_stamp_payload", lambda _dev: payload)
    monkeypatch.setattr(ffi_fft, "mathdx_root", lambda: "/fake/mathdx")
    monkeypatch.setattr(
        ffi_fft, "_probe_kconv_jit",
        lambda root, cdir: (probe_calls.append((root, cdir)) or None),
    )

    # Peer rank (process_index == 3) at P=4 skips probe_toolchain() completely
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "process_index", lambda: 3)
    ffi_fft._probe_kconv_compile(mesh)
    assert probe_calls == []
    assert not ffi_fft.has_valid_kconv_ready_stamp(mesh)

    # Rank 0 compiles once and writes the readiness stamp atomically
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    ffi_fft._probe_kconv_compile(mesh)
    assert probe_calls == [("/fake/mathdx", cubin_dir)]
    assert ffi_fft.has_valid_kconv_ready_stamp(mesh)

    # Subsequent call hits warm stamp -> zero probe compiles
    probe_calls.clear()
    ffi_fft._probe_kconv_compile(mesh)
    assert probe_calls == []


# ---------------------------------------------------------------------------
# 4. Class 4: All 4 clear_* hooks + runtime.release_stage_caches()
# ---------------------------------------------------------------------------


def test_w27c_stage_cache_clear_hooks_and_release_stage_caches():
    """All 4 P0 device-array caches export clear_* hooks wired into runtime.release_stage_caches()."""
    import runtime
    from common import wfn_transforms
    from gw import photon_sigma
    from gw.mpa import sector_sigma
    from symmetry_maps import unfold_load

    dummy_u = jnp.zeros((2,), dtype=jnp.float64)
    dummy_g = jnp.zeros((2,), dtype=jnp.float64)
    dummy_s = jnp.zeros((2,), dtype=jnp.float64)
    dummy_p = jnp.zeros((2,), dtype=jnp.float64)
    unfold_load._device_load_cache[("w27c_test",)] = dummy_u
    wfn_transforms._GINDEX_DEV_CACHE[("w27c_test",)] = dummy_g
    wfn_transforms._GINDEX_DEV_BY_ID[("w27c_test",)] = dummy_g
    sector_sigma._W_TABLES[("w27c_test",)] = dummy_s
    photon_sigma._CLASS_TABLES[("w27c_test",)] = dummy_p

    custom_cleared: list[bool] = []
    runtime.register_stage_cache_hook("w27c_custom_test", lambda: custom_cleared.append(True))
    try:
        invoked = runtime.release_stage_caches()
    finally:
        runtime._REGISTERED_STAGE_CACHE_HOOKS.pop("w27c_custom_test", None)

    assert len(unfold_load._device_load_cache) == 0
    assert len(wfn_transforms._GINDEX_DEV_CACHE) == 0
    assert len(wfn_transforms._GINDEX_DEV_BY_ID) == 0
    assert len(sector_sigma._W_TABLES) == 0
    assert len(photon_sigma._CLASS_TABLES) == 0
    # SF-7: all 4 clear_* hooks explicitly delete live jax.Array leaves before clearing.
    assert dummy_u.is_deleted()
    assert dummy_g.is_deleted()
    assert dummy_s.is_deleted()
    assert dummy_p.is_deleted()
    assert custom_cleared == [True]
    for expected in (
        "symmetry_maps.unfold_load.clear_device_load_cache",
        "common.wfn_transforms.clear_gindex_dev_cache",
        "gw.mpa.sector_sigma.clear_sector_w_tables",
        "gw.photon_sigma.clear_photon_class_tables",
        "w27c_custom_test",
    ):
        assert expected in invoked


def test_w27c_release_stage_caches_does_not_eagerly_import_drivers():
    """Calling runtime.release_stage_caches() in a fresh process must not import JAX or drivers."""
    env = os.environ.copy()
    env["PYTHONPATH"] = _repo_pythonpath()
    code = (
        "import sys, runtime; "
        "invoked = runtime.release_stage_caches(); "
        "assert invoked == (), f'unexpected hooks: {invoked}'; "
        "assert 'jax' not in sys.modules; "
        "assert 'common.wfn_transforms' not in sys.modules; "
        "assert 'gw.mpa.sector_sigma' not in sys.modules; "
        "print('RELEASE_LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "RELEASE_LAZY_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 5. Class 7: IndivisibleError fixes on P=4 (2, 2) mesh
# ---------------------------------------------------------------------------


def test_w27c_class7_bse_nontda_on_mesh_pads_odd_nc_nv_p4():
    """bse_nontda._on_mesh pads odd (nc, nv) to multiples of (px, py) without IndivisibleError."""
    from bse.bse_nontda import _on_mesh

    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(2701)
    evecs = rng.standard_normal((2, 2, 3, 5, 4)) + 1j * rng.standard_normal((2, 2, 3, 5, 4))
    placed = _on_mesh(evecs, mesh)
    assert placed.shape == (2, 2, 4, 6, 4)
    assert placed.sharding == NamedSharding(mesh, P(None, None, "x", "y", None))
    host = np.asarray(placed)
    assert np.allclose(host[:, :, :3, :5, :], evecs)
    assert np.all(host[:, :, 3:, :, :] == 0)
    assert np.all(host[:, :, :, 5:, :] == 0)


def test_w27c_class7_wfn_transforms_load_psi_gflat_padded_odd_bands_p4():
    """load_psi_gflat_padded pads axis 1 up to a multiple of px*py when pad_to is None."""
    from common.wfn_transforms import load_psi_gflat_padded

    mesh = _mesh4((2, 2))
    spec = P(None, ("x", "y"), None, None)

    class _FakeLoader:
        nbands = 5

        def load(self, *, bands, k, sharding, bispinor, bispinor_lift):
            del k, sharding, bispinor, bispinor_lift
            b_lo, b_hi = bands
            # Return padded-to-mesh-divisor loaded chunk (8 bands >= 5) or unpadded 5 bands
            data = np.ones((2, b_hi - b_lo, 1, 6), dtype=np.complex128)
            return jnp.asarray(data)

    psi = load_psi_gflat_padded(
        _FakeLoader(), (0, 10), mesh_xy=mesh, bispinor=False, pad_to=None, sharding=spec,
    )
    assert psi is not None
    assert psi.shape == (2, 12, 1, 6)  # ceil(10 / 4) * 4 == 12
    host = np.asarray(psi)
    assert np.all(host[:, :5, :, :] == 1.0)
    assert np.all(host[:, 5:, :, :] == 0.0)


def test_w27c_class7_wfn_transforms_prepare_rchunk_carrier_odd_r_p4():
    """prepare_rchunk_carrier uses r_pad_divisor = py whenever out_r shards axis 3 across 'y'."""
    from common.wfn_transforms import prepare_rchunk_carrier

    mesh = _mesh4((2, 2))
    r_axis, out_r, finish = prepare_rchunk_carrier(
        mesh, r_start=0, r_end=7, n_rtot=11, product_r_spec=None,
    )
    assert r_axis.logical == 7
    assert r_axis.carrier == 8  # multiple of py=2
    assert out_r == NamedSharding(mesh, P(None, None, None, "y"))

    @jax.jit
    def _run(a):
        return finish(a)

    arr = jnp.ones((2, 4, 1, r_axis.carrier), dtype=jnp.complex128)
    out = _run(arr)
    assert out.shape == (2, 4, 1, 8)
    assert out.sharding == out_r


def test_w27c_class7_wfn_transforms_finish_faces_odd_nb_p4(caplog):
    """_finish_faces keeps mesh-padded band carrier instead of raising IndivisibleError on odd nb_total."""
    from common.wfn_transforms import _centroid_face_kernels

    mesh = _mesh4((2, 2))
    out_Y = NamedSharding(mesh, P(None, "x", None, "y"))
    out_X = NamedSharding(mesh, P(None, "x", "y", None))
    meta = types.SimpleNamespace(b_id_4_user=3)
    with caplog.at_level(logging.WARNING, logger="common.wfn_transforms"):
        _, finish_faces = _centroid_face_kernels(
            b_start=0,
            meta=meta,
            mu_active_mask=None,
            n_rmu=4,
            n_rmu_padded=4,
            nb_total=3,
            out_X=out_X,
            out_Y=out_Y,
            stage_X_4d=P(None, "x", "y", None),
            stage_Y_4d=P(None, "x", None, "y"),
        )
    assert any("IndivisibleError" in rec.message for rec in caplog.records)

    psi_y = jax.device_put(jnp.ones((2, 4, 1, 4), dtype=jnp.complex128), out_Y)
    psi_x = jax.device_put(jnp.ones((2, 4, 4, 1), dtype=jnp.complex128), out_X)
    y_out, x_out = finish_faces(psi_y, psi_x, nk_result=2)
    assert y_out.shape == (2, 4, 1, 4) and y_out.sharding == out_Y
    assert x_out.shape == (2, 4, 4, 1) and x_out.sharding == out_X
    # Pad row (index 3 >= b_id_4_user=3) must be zeroed
    assert np.all(np.asarray(y_out)[:, 3:, :, :] == 0)
    assert np.all(np.asarray(x_out)[:, :, 3:, :] == 0)


def test_w27c_class7_wavefunction_bundle_face_embed_active_u_odd_nb_p4():
    """_face_embed_active_U guards nb_full % (px, py) and falls back cleanly on odd nb_full."""
    from gw.wavefunction_bundle import _face_embed_active_U

    mesh = _mesh4((2, 2))
    U_act = jnp.asarray([[[0.0, 1.0], [1.0, 0.0]]], dtype=jnp.complex128)

    # Odd nb_full=5 on (2, 2) mesh -> replicated fallback, exact block-diagonal embedding
    U5 = jax.jit(lambda u: _face_embed_active_U(u, nb_full=5, a_lo=1, mesh_xy=mesh))(U_act)
    assert U5.shape == (1, 5, 5)
    assert U5.sharding.is_fully_replicated
    exp5 = np.eye(5, dtype=np.complex128)
    exp5[1:3, 1:3] = np.asarray(U_act[0])
    assert np.allclose(np.asarray(U5[0]), exp5)

    # Divisible nb_full=6 on (2, 2) mesh -> preserves P(None, 'x', 'y') sharding
    U6 = jax.jit(lambda u: _face_embed_active_U(u, nb_full=6, a_lo=2, mesh_xy=mesh))(U_act)
    assert U6.shape == (1, 6, 6)
    assert U6.sharding == NamedSharding(mesh, P(None, "x", "y"))


def test_w27c_class7_exchange_path_none_mesh_and_odd_host_tile_p4():
    """exchange_path handles mesh_xy=None and pads odd host V_ongrid/V_q0 tiles onto P('x','y')."""
    from bse.exchange_path import _slice_ongrid_herm, exchange_tiles

    rng = np.random.default_rng(2702)
    V_host = rng.standard_normal((5, 5, 2, 2, 1)) + 1j * rng.standard_normal((5, 5, 2, 2, 1))
    V_q0 = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    Qpath = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)

    # mesh_xy=None must not crash with NamedSharding(None, ...)
    tile_none = _slice_ongrid_herm(V_host, 1, 0, 0, None)
    assert tile_none.shape == (5, 5)
    assert np.allclose(np.asarray(tile_none), np.asarray(tile_none).conj().T)

    V_stack_none, _, _, n_eval_none = exchange_tiles(
        Qpath, route="ongrid", mesh_xy=None, V_q0=V_q0, V_ongrid=V_host,
        kgrid_vq=(2, 2, 1), n_rmu=5, n_rmu_pad=5, log_fn=lambda *a, **k: None,
    )
    assert V_stack_none.shape == (2, 5, 5)
    assert n_eval_none == 1

    # P=4 (2, 2) mesh with unpadded (5, 5) host tiles pads to (6, 6) without IndivisibleError
    mesh = _mesh4((2, 2))
    V_stack_p4, _, _, n_eval_p4 = exchange_tiles(
        Qpath, route="ongrid", mesh_xy=mesh, V_q0=V_q0, V_ongrid=V_host,
        kgrid_vq=(2, 2, 1), n_rmu=5, n_rmu_pad=6, log_fn=lambda *a, **k: None,
    )
    assert V_stack_p4.shape == (2, 6, 6)
    assert V_stack_p4.sharding == NamedSharding(mesh, P(None, "x", "y"))
    assert n_eval_p4 == 1
    assert np.allclose(np.asarray(V_stack_p4)[:, :5, :5], np.asarray(V_stack_none))
    assert np.all(np.asarray(V_stack_p4)[:, 5:, :] == 0)
    assert np.all(np.asarray(V_stack_p4)[:, :, 5:] == 0)


# ---------------------------------------------------------------------------
# 6. Class 2: Jitted GMRES, Haydock, and tangential_reduction smoke check
# ---------------------------------------------------------------------------


def test_w27c_class2_jitted_gmres_haydock_and_tangential_p4():
    """@jax.jit-wrapped GMRES, Haydock, and tangential_reduction helpers stay numerically exact."""
    from bse.absorption_haydock import haydock_recursion_block
    from bse.bse_gmres import _gmres_solve_core
    from gw.tangential_reduction import _face_diagonal_real

    # GMRES on a 4x4 Hermitian shifted linear system (z I - H) x = b
    diag_h = jnp.array([2.0, 3.0, 4.0, 5.0], dtype=jnp.complex128)
    z = jnp.asarray(10.0 + 0.5j, dtype=jnp.complex128)
    b = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.complex128)
    x, n_iter = _gmres_solve_core(
        lambda v: diag_h * v,
        b,
        diag_h,
        z,
        operands=(),
        max_iter=8,
        tol=1e-12,
        x0=jnp.zeros_like(b),
    )
    assert int(n_iter) <= 4
    assert np.allclose(np.asarray(x), np.asarray(b / (z - diag_h)), atol=1e-10)

    # Haydock block recursion on 2 vectors
    A = jnp.diag(diag_h)
    d_block = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=jnp.complex128)
    alphas, betas, norms = haydock_recursion_block(
        lambda v: jnp.einsum("ij,bj->bi", A, v),
        d_block,
        n_iter=3,
    )
    assert alphas.shape == (2, 3) and betas.shape == (2, 3) and norms.shape == (2,)
    assert np.allclose(np.asarray(alphas)[:, 0], [2.0, 3.0], atol=1e-12)

    # tangential_reduction cached jit(shard_map) diagonal extraction on P=4
    mesh = _mesh4((2, 2))
    mat_sh = NamedSharding(mesh, P(None, "x", "y"))
    M_host = np.arange(1, 1 + 2 * 4 * 4, dtype=np.float64).reshape(2, 4, 4).astype(np.complex128)
    M_dev = jax.device_put(M_host, mat_sh)
    diag = _face_diagonal_real(M_dev, mat_sh)
    assert np.allclose(np.asarray(diag), np.diagonal(M_host.real, axis1=-2, axis2=-1))


# ---------------------------------------------------------------------------
# 7. Class 8: DVS large-read warning in file_io._slab_io_ffi._announce_read_layout
# ---------------------------------------------------------------------------


def test_w27c_class8_slab_io_dvs_large_read_warning(monkeypatch, caplog):
    """_announce_read_layout logs a prominent WARNING when a >= 1 GiB input resolves onto CFS/DVS."""
    from file_io import _slab_io_ffi as slab_ffi
    from file_io import paths as fio_paths

    monkeypatch.setattr(slab_ffi, "_rank0", lambda: True)
    monkeypatch.setattr(slab_ffi, "file_stripe_layout", lambda _p: None)
    monkeypatch.setattr(slab_ffi, "debug_print_enabled", lambda: False)

    fake_big = "/global/cfs/cdirs/m1234/WFN.h5"
    monkeypatch.setattr(os.path, "getsize", lambda _p: 2 * (1 << 30))  # 2 GiB
    monkeypatch.setattr(fio_paths, "dvs_reason", lambda _p: "mounted on CFS/DVS (/global/cfs)")
    slab_ffi._READ_LAYOUT_ANNOUNCED.clear()
    with caplog.at_level(logging.WARNING, logger="file_io._slab_io_ffi"):
        slab_ffi._announce_read_layout(fake_big)
    dvs_warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "CFS/DVS" in r.message]
    assert len(dvs_warnings) == 1
    assert "WFN.h5" in dvs_warnings[0].message
    assert "$SCRATCH" in dvs_warnings[0].message

    # Small file (< 1 GiB) emits NO DVS warning
    caplog.clear()
    slab_ffi._READ_LAYOUT_ANNOUNCED.clear()
    monkeypatch.setattr(os.path, "getsize", lambda _p: 10 * (1 << 20))  # 10 MiB
    with caplog.at_level(logging.WARNING, logger="file_io._slab_io_ffi"):
        slab_ffi._announce_read_layout(fake_big)
    assert not any("CFS/DVS" in r.message for r in caplog.records)

    # Large file on Lustre (dvs_reason -> None) emits NO DVS warning
    caplog.clear()
    slab_ffi._READ_LAYOUT_ANNOUNCED.clear()
    monkeypatch.setattr(os.path, "getsize", lambda _p: 2 * (1 << 30))
    monkeypatch.setattr(fio_paths, "dvs_reason", lambda _p: None)
    with caplog.at_level(logging.WARNING, logger="file_io._slab_io_ffi"):
        slab_ffi._announce_read_layout("/pscratch/sd/j/jackm/WFN.h5")
    assert not any("CFS/DVS" in r.message for r in caplog.records)


def test_w27c_cuda_lhs_scan_indices_avoid_hlo_evaluator_opt_barrier():
    """Verify the principled R82 + HloEvaluator-safe optimization_barrier contract.

    XLA GPU's HloEvaluator does not implement opt-barrier; scanning a bare constant
    jnp.arange(...) with an inner opt-barrier triggers UNIMPLEMENTED on CUDA small-loop
    passes. Every audited scan wraps its outer schedule table in optimization_barrier(...)
    before lax.scan AND retains an inner R82 optimization_barrier inside the loop body.
    """
    import inspect
    from common import contract_bands
    from distrib_la import _panel_matmul
    from gw import ppm_tau_kernel, response_bank, w_isdf
    from gw.mpa import sigma as mpa_sigma
    from isdf import core as isdf_core

    cq_src = inspect.getsource(isdf_core._c_q_parent_program)
    assert "optimization_barrier(hg)" not in cq_src
    assert "optimization_barrier(beta)" not in cq_src

    chi_face_src = inspect.getsource(w_isdf._get_chi_minimax_kernel_face)
    assert "index = jax.lax.optimization_barrier(index)" not in chi_face_src
    assert "jax.lax.optimization_barrier(jnp.arange(n_vertices" in chi_face_src
    assert "jax.lax.optimization_barrier(\n                    (acc, index, previous, operands))" in chi_face_src
    assert "jax.lax.scan(vertex_step, accumulators, idx_tbl" in chi_face_src

    chi_frac_src = inspect.getsource(w_isdf._get_chi_fractional_contour_kernel_face)
    assert "index = jax.lax.optimization_barrier(index)" not in chi_frac_src
    assert "jax.lax.optimization_barrier(jnp.arange(2" in chi_frac_src
    assert "sign = jnp.where(index == 0, 1.0, -1.0)" in chi_frac_src
    assert "(carry, occ_f[index], occ_u[index], sign)" in chi_frac_src
    assert "jax.lax.scan(orientation, (initial, initial), idx_tbl" in chi_frac_src

    rb_src = inspect.getsource(response_bank._build_charge_moment_kernel)
    assert rb_src.count("jax.lax.optimization_barrier(jnp.arange(4, dtype=jnp.int32))") >= 2
    assert "jax.lax.optimization_barrier((acc_q, b_in))" in rb_src
    assert "jax.lax.optimization_barrier((acc_r, b_in))" in rb_src
    assert "(jnp.arange(4, dtype=jnp.int32), wu_stack)" not in rb_src

    tau_src = inspect.getsource(ppm_tau_kernel._sigma_subtile_kernel)
    assert "out_idx_tbl = jax.lax.optimization_barrier(\n                    jnp.arange(len(output_blocks)" in tau_src
    assert "total, j, bounds = jax.lax.optimization_barrier(" in tau_src
    assert "jax.lax.scan(body, acc, out_idx_tbl" in tau_src

    # W31-C unified _build_scalar_windowed_synthesis_tau into _build_scalar_synthesis_tau,
    # delegating the output_blocks scan to ppm_tau_kernel._sigma_subtile_kernel (checked above).
    mpa_src = inspect.getsource(mpa_sigma._build_scalar_windowed_synthesis_tau)
    assert "jax.lax.scan(" not in mpa_src
    assert "W_slab, Wt_slab = jax.lax.optimization_barrier((W_slab, Wt_slab))" in mpa_src

    pm_src = inspect.getsource(_panel_matmul)
    assert "panel_idx_tbl = lax.optimization_barrier(\n                jnp.arange(1, n_panel - 1" in pm_src
    assert "lax.scan(step, (cs, ahead), panel_idx_tbl" in pm_src

    cb_src = inspect.getsource(contract_bands)
    assert "chunk_idx_tbl = jax.lax.optimization_barrier(\n            jnp.arange(n_chunks - 1" in cb_src
    assert "jax.lax.scan(step, (acc, gather(0)), chunk_idx_tbl" in cb_src
