"""Wave 34 Builder W34-B4 unit tests: cold bring-up, warm cache dedup, distrib_la, and cross-driver P0/P1 fixes."""
from __future__ import annotations

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401

import ast
import importlib
import os
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]


class _FakeKV:
    """In-memory JAX distributed KV store matching jax._src.distributed client API."""

    def __init__(self, n_ranks: int = 2):
        self.n_ranks = n_ranks
        self._data: dict[str, bytes] = {}
        self._counters: dict[str, int] = {}
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

    def key_value_set_bytes(self, key: str, value: bytes) -> None:
        with self._cond:
            self._data[key] = bytes(value)
            self._cond.notify_all()

    def key_value_set(self, key: str, value: str) -> None:
        self.key_value_set_bytes(key, value.encode("utf-8"))

    def key_value_increment(self, key: str, delta: int) -> int:
        with self._cond:
            val = self._counters.get(key, 0) + int(delta)
            self._counters[key] = val
            self._cond.notify_all()
            return val

    def key_value_dir_get_bytes(self, prefix: str) -> list[tuple[str, bytes]]:
        pfx = prefix.rstrip("/") + "/"
        with self._cond:
            return [(k, v) for k, v in self._data.items() if k.startswith(pfx)]

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        deadline = time.monotonic() + max(0.05, timeout_ms / 1000.0)
        with self._cond:
            while key not in self._data:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"KV timeout waiting for {key}")
                self._cond.wait(timeout=rem)
            return self._data[key]

    def blocking_key_value_get(self, key: str, timeout_ms: int) -> str:
        return self.blocking_key_value_get_bytes(key, timeout_ms).decode("utf-8")


# ---------------------------------------------------------------------------
# (a) Cold Bring-Up, Native Closure Memoization, Warm Cache & Writer-First Dedup
# ---------------------------------------------------------------------------

def test_native_closure_step5e_reverify_closures_and_relocated_process_preload(tmp_path, monkeypatch):
    """(a) open_and_attest does NOT prematurely seal reverified=True before Step 7,
    (b) reverify_closures() detects post-Step-5e libraries (including role='attest' librccl)
        and refuses wrong/duplicate late mappings,
    (c) _preload_closure skips duplicate dlopen for byte-identical relocated role='process' paths
        (enabling stage-venv), and still opens unmapped/non-process entries."""
    from lxkit import native_provider as npv

    fake_so = (tmp_path / "libcufft.so.11").resolve()
    fake_so.write_bytes(b"\x7fELFfake-cuda-payload")
    fake_rccl = (tmp_path / "librccl.so.1").resolve()
    fake_rccl.write_bytes(b"\x7fELFfake-rccl-payload")
    fake_rccl_wrong = (tmp_path / "wrong" / "librccl.so.1").resolve()
    fake_rccl_wrong.parent.mkdir()
    fake_rccl_wrong.write_bytes(b"\x7fELFwrong-rccl-payload")
    fake_leg = (tmp_path / "libfake_leg.so").resolve()
    fake_leg.write_bytes(b"\x7fELFfake-leg-payload")

    cufft_family = npv.library_family("libcufft.so.11")
    rccl_family = npv.library_family("librccl.so.1")
    entry_priv = npv.ClosureEntry(
        soname="libcufft.so.11",
        path=fake_so,
        sha256=npv._sha256(fake_so, _persist=False),
        bytes=fake_so.stat().st_size,
        mtime_ns=fake_so.stat().st_mtime_ns,
        role="private",
        family=cufft_family,
    )
    entry_attest = npv.ClosureEntry(
        soname="librccl.so.1",
        path=fake_rccl,
        sha256=npv._sha256(fake_rccl, _persist=False),
        bytes=fake_rccl.stat().st_size,
        mtime_ns=fake_rccl.stat().st_mtime_ns,
        role="attest",
        family=rccl_family,
    )
    record = npv.ClosureRecord(
        origin=fake_leg.with_suffix(".closure.json"),
        platform="ROCM",
        leg=fake_leg,
        leg_sha256=npv._sha256(fake_leg, _persist=False),
        entries=(entry_priv, entry_attest),
        digest="a" * 64,
    )

    maps_calls = [0]
    fake_maps = {fake_so: "libcufft.so.11", fake_leg: "libfake_leg.so"}

    def _counting_mapped_sonames():
        maps_calls[0] += 1
        return dict(fake_maps)

    prefer_hdf5_calls = [0]
    fake_lib = SimpleNamespace()
    orig_preload_closure = npv._preload_closure
    monkeypatch.setattr(npv, "_mapped_sonames", _counting_mapped_sonames)
    monkeypatch.setattr(
        npv, "_prefer_process_hdf5",
        lambda **_kw: prefer_hdf5_calls.__setitem__(0, prefer_hdf5_calls[0] + 1),
    )
    monkeypatch.setattr(npv, "_discover_manifest", lambda _p: None)
    monkeypatch.setattr(npv, "read_checkout_closure", lambda *_a, **_kw: record)
    monkeypatch.setattr(npv, "check_record_files", lambda *_a, **_kw: None)
    monkeypatch.setattr(npv, "_preload_closure", lambda *_a, **_kw: None)
    monkeypatch.setattr(npv.ctypes, "CDLL", lambda *_a, **_kw: fake_lib)
    monkeypatch.setattr(npv, "assert_one_mapped_mpi_runtime", lambda *_a, **_kw: None)
    monkeypatch.setattr(npv, "check_abi", lambda *_a, **_kw: None)

    saved_enforced = dict(npv._ENFORCED)
    saved_plat = dict(npv._PLATFORM_LEG)
    saved_reverified = list(npv._REVERIFIED)
    saved_dlopen = list(npv._DLOPEN_ORDER)
    saved_handles = dict(npv._PRIVATE_HANDLES)
    try:
        npv._ENFORCED.clear()
        npv._PLATFORM_LEG.clear()
        npv._REVERIFIED[:] = [False]
        npv._DLOPEN_ORDER.clear()
        npv._PRIVATE_HANDLES.clear()

        # (a) open_and_attest MUST NOT prematurely seal reverified=True before Step 7
        lib, origin = npv.open_and_attest(
            fake_leg,
            platform="ROCM",
            expected_abi=1,
            abi_symbols={"ROCM": "lrx_abi_version"},
            build_hint="test",
        )
        assert lib is fake_lib and origin == fake_leg
        assert prefer_hdf5_calls[0] == 1, "Step 5e must call _prefer_process_hdf5 before RTLD_GLOBAL dlopen"
        assert npv._ENFORCED[fake_leg].reverified is False
        assert npv._REVERIFIED[0] is False

        # Step 6: native_closure_identity before librccl maps MUST keep reverified=False!
        ident_pre = npv.native_closure_identity("ROCM")
        assert isinstance(ident_pre, str) and len(ident_pre) == 64
        assert npv._ENFORCED[fake_leg].reverified is False
        assert npv._REVERIFIED[0] is False

        # (b) Step 7 maps wrong librccl -> reverify_closures() REFUSES!
        fake_maps[fake_rccl_wrong] = "librccl.so.1"
        with pytest.raises(npv.LibraryUnusable, match="GATE native-closure"):
            npv.reverify_closures()

        # Replace with valid librccl -> reverify_closures() attests it & marks reverified=True!
        del fake_maps[fake_rccl_wrong]
        fake_maps[fake_rccl] = "librccl.so.1"
        verified = npv.reverify_closures()
        assert rccl_family in verified
        assert rccl_family in npv._ENFORCED[fake_leg].verified
        assert npv._ENFORCED[fake_leg].reverified is True
        assert npv._REVERIFIED[0] is True

        # Even after reverified=True, a late duplicate copy mapped post-Step-5e is caught by reverify_closures()!
        fake_maps[fake_rccl_wrong] = "librccl.so.1"
        with pytest.raises(npv.LibraryUnusable, match="2 copies of librccl"):
            npv.reverify_closures()
    finally:
        npv._ENFORCED.clear()
        npv._ENFORCED.update(saved_enforced)
        npv._PLATFORM_LEG.clear()
        npv._PLATFORM_LEG.update(saved_plat)
        npv._REVERIFIED[:] = saved_reverified
        npv._DLOPEN_ORDER[:] = saved_dlopen
        npv._PRIVATE_HANDLES.clear()
        npv._PRIVATE_HANDLES.update(saved_handles)

    # (c) _preload_closure skips duplicate dlopen for byte-identical relocated role='process' paths!
    cfs_dir = tmp_path / "cfs_venv"
    staged_dir = tmp_path / "staged_venv"
    cfs_dir.mkdir()
    staged_dir.mkdir()
    cfs_cublas = (cfs_dir / "libcublas.so.13").resolve()
    staged_cublas = (staged_dir / "libcublas.so.13").resolve()
    cfs_cublas.write_bytes(b"\x7fELFcublas-identical-bytes")
    staged_cublas.write_bytes(b"\x7fELFcublas-identical-bytes")
    pinned_mpi = (cfs_dir / "libmpich.so.12").resolve()
    pinned_mpi.write_bytes(b"\x7fELFmpich-bytes")
    leg2 = (tmp_path / "liblorrax_ffi_test.so").resolve()
    leg2.write_bytes(b"\x7fELFleg2")

    proc_entry = npv.ClosureEntry(
        soname="libcublas.so.13",
        path=cfs_cublas,
        sha256=npv._sha256(cfs_cublas, _persist=False),
        bytes=cfs_cublas.stat().st_size,
        mtime_ns=cfs_cublas.stat().st_mtime_ns,
        role="process",
        family=npv.library_family("libcublas.so.13"),
    )
    pinned_entry = npv.ClosureEntry(
        soname="libmpich.so.12",
        path=pinned_mpi,
        sha256=npv._sha256(pinned_mpi, _persist=False),
        bytes=pinned_mpi.stat().st_size,
        mtime_ns=pinned_mpi.stat().st_mtime_ns,
        role="pinned",
        family=npv.library_family("libmpich.so.12"),
    )
    rec_stage = npv.ClosureRecord(
        origin=leg2.with_suffix(".closure.json"),
        platform="CUDA",
        leg=leg2,
        leg_sha256=npv._sha256(leg2, _persist=False),
        entries=(proc_entry, pinned_entry),
        digest="b" * 64,
    )
    opened_paths: list[str] = []
    monkeypatch.setattr(npv, "_preload_closure", orig_preload_closure)
    monkeypatch.setattr(npv, "_mapped_sonames", lambda: {staged_cublas: "libcublas.so.13"})
    monkeypatch.setattr(npv.ctypes, "CDLL", lambda p, mode=0: (opened_paths.append(str(p)), fake_lib)[1])
    monkeypatch.setattr(npv, "_disk_sha_cache_path", lambda: None)

    saved_enforced = dict(npv._ENFORCED)
    saved_handles = dict(npv._PRIVATE_HANDLES)
    try:
        npv._ENFORCED.clear()
        npv._PRIVATE_HANDLES.clear()
        npv._preload_closure(rec_stage, npv.LibraryUnusable)
        # Relocated byte-identical role='process' libcublas was SKIPPED; pinned libmpich WAS opened!
        assert str(cfs_cublas) not in opened_paths, f"duplicate dlopen on relocated process lib: {opened_paths}"
        assert opened_paths == [str(pinned_mpi)]
    finally:
        npv._ENFORCED.clear()
        npv._ENFORCED.update(saved_enforced)
        npv._PRIVATE_HANDLES.clear()
        npv._PRIVATE_HANDLES.update(saved_handles)


def test_native_provider_kv_sha256_broadcast_and_local_fallback(tmp_path, monkeypatch):
    """Rank 0 hashes closure files once and broadcasts over JAX KV; peers reuse without re-hashing
    unless local (size, mtime_ns) mismatches."""
    from lxkit import native_provider as npv

    f1 = (tmp_path / "lib_a.so").resolve()
    f2 = (tmp_path / "lib_b.so").resolve()
    f1.write_bytes(b"payload-one")
    f2.write_bytes(b"payload-two")
    past = time.time() - 60.0
    os.utime(f1, (past, past))
    os.utime(f2, (past, past))
    paths = [f1, f2]
    expected_1 = npv._sha256(f1, _persist=False)
    expected_2 = npv._sha256(f2, _persist=False)

    kv = _FakeKV(n_ranks=2)
    hash_calls = [0]
    orig_digest = npv._digest_file

    # Disable racy-window guard and persistent on-disk SHA cache so every non-KV lookup calls _digest_file
    monkeypatch.setattr(npv, "_RACY_NS", 0)
    monkeypatch.setattr(npv, "_disk_sha_cache_path", lambda: None)

    def _spy_digest(p: Path) -> str:
        hash_calls[0] += 1
        return orig_digest(p)

    monkeypatch.setattr(npv, "_digest_file", _spy_digest)

    saved_mem = dict(npv._SHA256_CACHE)
    saved_synced = set(npv._KV_SHA_SYNCED)
    try:
        npv._SHA256_CACHE.clear()
        npv._KV_SHA_SYNCED.clear()
        # Node-local (/tmp) paths MUST skip KV sync cleanly (0 KV traffic)!
        monkeypatch.setattr(npv, "_distributed_kv_context", lambda: (0, 2, kv))
        assert npv._kv_sync_sha256(paths, scope="node_local_skip") is False
        assert kv._data == {}

        # Simulate shared-FS paths so KV broadcast activates
        monkeypatch.setattr(npv, "_is_node_local_path", lambda _p: False)

        # Rank 0 computes and publishes hashes
        assert npv._kv_sync_sha256(paths, scope="test_bundle") is True
        assert hash_calls[0] == 2
        assert npv._sha256(f1, _persist=False) == expected_1
        assert npv._sha256(f2, _persist=False) == expected_2

        # Rank 1 consumes KV broadcast with ZERO local hashing
        npv._SHA256_CACHE.clear()
        npv._KV_SHA_SYNCED.clear()
        hash_calls[0] = 0
        monkeypatch.setattr(npv, "_distributed_kv_context", lambda: (1, 2, kv))
        assert npv._kv_sync_sha256(paths, scope="test_bundle") is True
        assert npv._sha256(f1, _persist=False) == expected_1
        assert npv._sha256(f2, _persist=False) == expected_2
        assert hash_calls[0] == 0, f"rank 1 should not re-hash KV-matched files, got {hash_calls[0]}"

        # Mutate f2 so local (size, mtime_ns) disagrees with rank 0's KV record -> rank 1 falls back locally
        f2.write_bytes(b"payload-two-mutated-longer")
        os.utime(f2, (past + 5.0, past + 5.0))
        expected_2_new = orig_digest(f2)
        npv._SHA256_CACHE.clear()
        npv._KV_SHA_SYNCED.clear()
        hash_calls[0] = 0
        assert npv._kv_sync_sha256(paths, scope="test_bundle") is True
        assert npv._sha256(f1, _persist=False) == expected_1
        assert npv._sha256(f2, _persist=False) == expected_2_new
        assert hash_calls[0] == 1, f"rank 1 must re-hash only mutated f2, got {hash_calls[0]}"
    finally:
        npv._SHA256_CACHE.clear()
        npv._SHA256_CACHE.update(saved_mem)
        npv._KV_SHA_SYNCED.clear()
        npv._KV_SHA_SYNCED.update(saved_synced)


def test_jax_support_check_gpu_packages_cached_dist_info_and_kv_broadcast(monkeypatch):
    """check_gpu_packages avoids repeated per-rank CFS dist-info walks and broadcasts via JAX KV."""
    import jax
    import jax._src.distributed as jax_dist
    from runtime import jax_support

    kv = _FakeKV(n_ranks=2)
    scandir_calls = [0]
    orig_scandir = os.scandir

    def _counting_scandir(*a, **kw):
        scandir_calls[0] += 1
        return orig_scandir(*a, **kw)

    jax_support._DIST_INFO_INDEX.clear()
    jax_support._PKG_VERSION_CACHE.clear()
    jax_support._KV_GPU_PKGS_CACHE.clear()
    monkeypatch.setattr(os, "scandir", _counting_scandir)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(jax_dist, "global_state", SimpleNamespace(client=kv))

    names = ("jax", "jaxlib")
    # Rank 0 scans sys.path ONCE (shared across all package names via _DIST_INFO_INDEX) and publishes over KV
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    v_r0 = jax_support._resolve_gpu_package_versions(names)
    r0_scans = scandir_calls[0]
    assert r0_scans >= 1
    assert isinstance(v_r0, dict) and set(v_r0.keys()) == set(names)
    # Second lookup on rank 0 for another package hits _DIST_INFO_INDEX with ZERO new scandir calls
    _ = jax_support._pkg_version_cached("numpy")
    assert scandir_calls[0] == r0_scans

    # Rank 1 (even with cleared local caches) reads rank-0's KV broadcast with ZERO os.scandir calls
    jax_support._DIST_INFO_INDEX.clear()
    jax_support._PKG_VERSION_CACHE.clear()
    jax_support._KV_GPU_PKGS_CACHE.clear()
    scandir_calls[0] = 0
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    v_r1 = jax_support._resolve_gpu_package_versions(names)
    assert scandir_calls[0] == 0
    assert v_r1 == v_r0


def test_runtime_bringup_breakdown_always_printed_and_wrapped():
    """Runtime startup report and GWProductionReport always include the terse bring-up breakdown."""
    from gw.production_report import GWProductionReport
    from common import report_blocks as blocks

    timings = {
        "jax_import": 2.1,
        "jax_support": 0.4,
        "dist_init": 1.3,
        "native_closure": 3.2,
        "compile_cache": 0.6,
        "nccl_warmup": 0.8,
        "ffi_gates": 0.5,
        "measurement": 0.1,
        "total": 9.0,
    }
    facts = {
        "process_count": 4,
        "n_devices": 4,
        "n_local_devices": 1,
        "mesh_shape": (2, 2),
        "backend": "cuda",
        "device_kind": "NVIDIA A100-SXM4-40GB",
        "x64": True,
        "elapsed": timings,
    }
    prod_lines = runtime.format_production_startup_report(facts)
    prod_joined = "\n".join(prod_lines)
    for key in ("import=", "jax_support=", "dist_init=", "native_closure=",
                "compile_cache=", "nccl_warmup=", "ffi_gates="):
        assert key in prod_joined, f"missing {key} in {prod_joined!r}"

    verbose_lines = runtime.format_startup_report(facts)
    assert any("Runtime startup" in ln or "native_closure" in ln for ln in verbose_lines)

    # GWProductionReport.timings() must emit breakdown wrapped within <= blocks.WIDTH (92)
    out_lines: list[str] = []
    rep = GWProductionReport("", runtime=SimpleNamespace(facts=facts), debug=False, stdout=out_lines.append)
    records = [
        {"name": "gw_jax.runtime_stack.jax_import", "path": ("gw_jax.runtime_stack.jax_import",), "inclusive": 2.1},
        {"name": "gw_jax.runtime_stack.jax_support", "path": ("gw_jax.runtime_stack.jax_support",), "inclusive": 0.4},
        {"name": "gw_jax.runtime_stack.dist_init", "path": ("gw_jax.runtime_stack.dist_init",), "inclusive": 1.3},
        {"name": "gw_jax.runtime_stack.native_closure", "path": ("gw_jax.runtime_stack.native_closure",), "inclusive": 3.2},
        {"name": "gw_jax.runtime_stack.compile_cache", "path": ("gw_jax.runtime_stack.compile_cache",), "inclusive": 0.6},
        {"name": "gw_jax.runtime_stack.nccl_warmup", "path": ("gw_jax.runtime_stack.nccl_warmup",), "inclusive": 0.8},
        {"name": "gw_jax.runtime_stack.ffi_gates", "path": ("gw_jax.runtime_stack.ffi_gates",), "inclusive": 0.5},
    ]
    rep.timings(records, wall=10.0)
    joined = "\n".join(out_lines)
    assert "bring-up:" in joined.lower(), f"missing bring-up line in:\n{joined}"
    assert "native_closure=" in joined
    assert all(len(ln) <= blocks.WIDTH for ln in out_lines), (
        f"line exceeded {blocks.WIDTH} chars: {[len(ln) for ln in out_lines]}"
    )


def test_runtime_image_deterministic_venv_digest_and_stage(tmp_path):
    """scripts/runtime_image.sh venv-digest & stage-venv produce deterministic <base>/<digest> roots."""
    script = _REPO / "scripts" / "runtime_image.sh"
    fake_venv = tmp_path / "src_venv"
    (fake_venv / "bin").mkdir(parents=True)
    (fake_venv / "lib" / "python3.11" / "site-packages" / "jax-0.9.dist-info").mkdir(parents=True)
    (fake_venv / "pyvenv.cfg").write_text("home = /usr/bin\nversion = 3.11.9\n")
    (fake_venv / "bin" / "python").write_text("#!/bin/sh\n")

    stage_base = tmp_path / "lorrax-venv"
    d1 = subprocess.check_output(["bash", str(script), "venv-digest", str(fake_venv)], text=True).strip()
    d2 = subprocess.check_output(["bash", str(script), "venv-digest", str(fake_venv)], text=True).strip()
    assert d1 == d2 and len(d1) == 16

    root1 = subprocess.check_output(
        ["bash", str(script), "stage-venv", str(fake_venv), str(stage_base)],
        text=True,
    ).strip()
    assert root1 == str(stage_base / d1)
    assert (Path(root1) / "pyvenv.cfg").is_file()
    assert (Path(root1) / ".lorrax-venv").read_text().strip() == d1

    # Second call reuses the exact same deterministic path across independent jobs
    root2 = subprocess.check_output(
        ["bash", str(script), "stage-venv", str(fake_venv), str(stage_base)],
        text=True,
    ).strip()
    assert root2 == root1

    # run-venv unsets LORRAX_CUDART_SHIM so select_gpu.sh never recreates a CFS shim
    env = dict(os.environ)
    env["LORRAX_VENV_STAGE_BASE"] = str(stage_base)
    env["LORRAX_CUDART_SHIM"] = "/tmp/old/libcudart.so=/cfs/old/libcudart.so.13"
    out_env = subprocess.check_output(
        ["bash", str(script), "run-venv", str(fake_venv), "--all-gpus", "--",
         "bash", "-c", 'printf "SHIM=%s\n" "${LORRAX_CUDART_SHIM:-UNSET}"'],
        text=True,
        env=env,
    ).strip()
    assert out_env == "SHIM=UNSET", f"run-venv failed to unset LORRAX_CUDART_SHIM: {out_env!r}"

    # Default stage-venv base is user-private /tmp/lorrax-$(_user)/venv, and rocm_env.sh uses node-local rocr-hmem + LORRAX_ROCR_SHIM
    script_text = script.read_text(encoding="utf-8")
    assert "/tmp/lorrax-$(_user)/venv" in script_text
    rocm_env_text = (_REPO / "config" / "frontier" / "rocm_env.sh").read_text(encoding="utf-8")
    assert "$HOME/.cache/lorrax/rocr-hmem" not in rocm_env_text
    assert "LORRAX_ROCR_SHIM=" in rocm_env_text
    assert "/tmp/lorrax-" in rocm_env_text and "rocr-hmem" in rocm_env_text


def test_prewarm_gw_kgrid_drops_phantom_targets_and_rocm_drain(monkeypatch):
    """prewarm_gw_kgrid omits non-existent active_gemm/lg_project targets (keeping K=7),
    prewarm_active_gemm/prewarm_lg_project return False cleanly, _drain_rtc_prewarm supports ROCM,
    and _is_node_local_path recognizes /local/scratch and /lscratch."""
    import jax
    from jax.sharding import Mesh
    from ffi.common import ffi_loader
    import ffi.fft as fft_mod

    dev0 = jax.devices()[0]
    mesh = Mesh(np.array([[dev0]]), ("x", "y"))

    assert fft_mod.prewarm_active_gemm(mesh) is False
    assert fft_mod.prewarm_lg_project(mesh) is False
    assert fft_mod._is_node_local_path("/local/scratch/foo") is True
    assert fft_mod._is_node_local_path("/lscratch/bar") is True

    # _drain_rtc_prewarm(platform="ROCM") invokes ROCM leg's drain symbol
    drained_rocm = [0]
    fake_rocm_lib = SimpleNamespace(
        lrx_kconv_prewarm_drain=lambda: drained_rocm.__setitem__(0, drained_rocm[0] + 1)
    )
    monkeypatch.setattr(ffi_loader, "loaded_lib", lambda p: fake_rocm_lib if p == "ROCM" else None)
    fft_mod._drain_rtc_prewarm(platform="ROCM")
    assert drained_rocm[0] == 1
    fft_mod._drain_rtc_prewarm()  # auto-detects loaded ROCM leg
    assert drained_rocm[0] == 2

    calls: list[tuple] = []
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    monkeypatch.setattr(fft_mod, "kconv_backend", lambda _m, _kg: "mathdx")
    monkeypatch.setattr(fft_mod, "_prewarm_mathdx", lambda _m, *a: calls.append(("mathdx",) + a))

    # Single-process: even when callers pass include_active_gemm/lg_project=True, only real mathdx runs
    fft_mod.prewarm_gw_kgrid(
        mesh, (4, 4, 4), 1, pair_variant=0, tangential=True, include_m7=True,
        include_active_gemm=True, include_lg_project=True,
    )
    assert [c[0] for c in calls] == ["mathdx"]

    # Multi-process (P=9): ALWAYS keeps exact K=7 real targets (no phantom active_gemm/lg_project!)
    # and tangential (16|4) + include_m7 (16|8) precede minimax (16|1, 16|2).
    monkeypatch.setattr(jax, "process_count", lambda: 9)
    monkeypatch.setattr(fft_mod, "cubin_cache_dir", lambda: "/tmp/fake-cubins")
    monkeypatch.setattr(fft_mod, "prewarm_plane_fft", lambda _m, *a, **_kw: calls.append(("plane",) + a))
    monkeypatch.setattr(fft_mod, "prewarm_fourier_pair", lambda _m, *a, **_kw: calls.append(("pair",) + a))
    monkeypatch.setattr(fft_mod, "_register_prewarm_coordination", lambda *_a, **_kw: None)

    for with_extra in (False, True):
        assigned: list[tuple] = []
        for r in range(9):
            calls.clear()
            monkeypatch.setattr(fft_mod, "_cubin_cache_locality", lambda _d, rr=r: (True, rr, 9, "shared"))
            fft_mod.prewarm_gw_kgrid(
                mesh, (4, 4, 4), 1, pair_variant=0, minimax=True, tangential=True, include_m7=True,
                plane_spec=(4, 4, 4), fourier_pair=(4, 4, 4, 4),
                include_active_gemm=with_extra, include_lg_project=with_extra,
            )
            assigned.extend(calls)
        assert len(assigned) == 7
        kinds = [c[0] for c in assigned]
        assert "active_gemm" not in kinds and "lg_project" not in kinds
        # Tangential (16|4 = 20) and m7 (16|8 = 24) MUST be ordered ahead of minimax (16|1 = 17)
        flags = [c[-1] for c in assigned if c[0] == "mathdx"]
        assert flags.index(20) < flags.index(17)
        assert flags.index(24) < flags.index(17)


def test_compile_cache_sets_min_entry_size_and_single_kv_writer_detect(tmp_path, monkeypatch):
    """ensure_jax_compile_cache sets min_entry_size_bytes=-1; _detect_cache_writer_info uses 1 KV exchange."""
    import jax
    from common import jax_compile_cache as jcc

    cache_dir = tmp_path / "xla_cache"
    cache_dir.mkdir()
    monkeypatch.delenv("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", raising=False)
    monkeypatch.delenv("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", raising=False)
    monkeypatch.setenv("ISDF_JAX_CACHE_DIR", str(cache_dir))

    saved_ready = jcc._COMPILATION_CACHE_READY
    saved_enabled = jcc._STATE.enabled
    saved_dir = jcc._STATE.dir
    saved_size = jax.config.jax_persistent_cache_min_entry_size_bytes
    saved_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    try:
        jcc._COMPILATION_CACHE_READY = False
        jcc._STATE.enabled = False
        jcc._STATE.dir = ""
        jcc.ensure_jax_compile_cache()
        assert Path(jcc._STATE.dir).is_relative_to(cache_dir), f"ISDF_JAX_CACHE_DIR not honored: {jcc._STATE.dir}"
        assert int(jax.config.jax_persistent_cache_min_entry_size_bytes) == -1
        assert float(jax.config.jax_persistent_cache_min_compile_time_secs) == 0.0
    finally:
        jcc._COMPILATION_CACHE_READY = saved_ready
        jcc._STATE.enabled = saved_enabled
        jcc._STATE.dir = saved_dir
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", saved_size)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", saved_secs)

    # _detect_cache_writer_info: 1 KV exchange, 0 peer files, 0 os.scandir calls
    probe_dir = tmp_path / "probe_cache"
    probe_dir.mkdir()
    kv = _FakeKV(n_ranks=2)
    scandir_calls = [0]
    orig_scandir = os.scandir

    def _no_scandir(*a, **kw):
        scandir_calls[0] += 1
        return orig_scandir(*a, **kw)

    monkeypatch.setattr(os, "scandir", _no_scandir)
    monkeypatch.setattr(jcc, "_is_single_node_job", lambda _n: False)
    results = {}

    def _worker(rank: int):
        results[rank] = jcc._detect_cache_writer_info(probe_dir, rank, 2, kv)

    t0 = threading.Thread(target=_worker, args=(0,))
    t1 = threading.Thread(target=_worker, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert not t0.is_alive() and not t1.is_alive()
    assert scandir_calls[0] == 0, "1-KV writer detection must not call os.scandir"
    assert list(probe_dir.iterdir()) == [], "1-KV writer detection must leave 0 probe/peer files"
    assert results[0] == (True, False, 0)
    assert results[1] == (False, False, 0)


def test_compile_cache_clean_divergence_predicate_and_top5_warm_miss(monkeypatch):
    """Divergence predicate stays silent on healthy writer-first dedup, warns on true skew,
    and compile_receipt reports top-5 warm-miss modules when delta_hits > 0 and delta_compiles > 0."""
    import json as _json
    from ffi.common.broadcast import publish_rank_record
    from common import jax_compile_cache as jcc

    def _run_predicate(rank_stats: list[tuple[int, int, int]]) -> list[str]:
        n_proc = len(rank_stats)
        kv = _FakeKV(n_ranks=n_proc)
        s = jcc._STATE
        saved = (
            s.n_proc, s.proc_idx, s.enabled, s._compile_client,
            s.is_cache_writer, s._receipt_seq, list(s.hit_divergence_events),
        )
        warnings_seen: list[str] = []
        try:
            s.n_proc = n_proc
            s.enabled = True
            s._compile_client = kv
            s._receipt_seq = 0
            s.hit_divergence_events.clear()
            prefix = "lorrax/compile_receipt/v1/1"
            # Pre-publish follower records (ranks 1..n_proc-1), then run rank 0 check
            for r in range(1, n_proc):
                h, c, w = rank_stats[r]
                payload = _json.dumps(
                    {"rank": r, "compiles": c, "hits": h, "writer": int(bool(w))},
                    sort_keys=True,
                ).encode("utf-8")
                publish_rank_record(kv, prefix, r, n_proc, payload)
            s.proc_idx = 0
            s.is_cache_writer = bool(rank_stats[0][2])
            jcc._check_cross_rank_hit_divergence(
                "unit",
                delta_compiles=rank_stats[0][1],
                delta_hits=rank_stats[0][0],
                emit=warnings_seen.append,
            )
            return warnings_seen
        finally:
            (
                s.n_proc, s.proc_idx, s.enabled, s._compile_client,
                s.is_cache_writer, s._receipt_seq, old_ev,
            ) = saved
            s.hit_divergence_events[:] = old_ev

    # 1. Healthy intra-node writer-first dedup: writer compiled 5, followers hit 5 from disk -> SILENT!
    assert _run_predicate([(0, 5, 1), (5, 0, 0), (5, 0, 0), (5, 0, 0)]) == []

    # 2. Healthy symmetric warm hits across 2 nodes -> SILENT!
    assert _run_predicate([(8, 0, 1), (8, 0, 0), (8, 0, 1), (8, 0, 0)]) == []

    # 3. True request-count divergence (h + c differs) -> WARNS!
    w_req = _run_predicate([(5, 0, 1), (4, 0, 0)])
    assert len(w_req) == 1 and "WARNING cross-rank cache hit divergence" in w_req[0]

    # 4. Cross-node writer skew (writer 0 hit 8, writer 2 hit 4) -> WARNS!
    w_node = _run_predicate([(8, 0, 1), (8, 0, 0), (4, 4, 1), (8, 0, 0)])
    assert len(w_node) == 1 and "WARNING cross-rank cache hit divergence" in w_node[0]

    # 5. Follower under-hit (follower hits < writer hits) -> WARNS!
    w_fol = _run_predicate([(6, 2, 1), (2, 6, 0)])
    assert len(w_fol) == 1 and "WARNING cross-rank cache hit divergence" in w_fol[0]

    # Top-5 warm-miss diagnostic in compile_receipt when delta_hits > 0 and delta_compiles > 0
    s = jcc._STATE
    saved_rcpt = (
        s.proc_idx, s.n_proc, s.enabled, s._compile_client,
        s.compiles, s.compile_secs, s.hits, s.receipt_mark,
        dict(s.window_miss_modules),
    )
    emitted: list[str] = []
    try:
        s.proc_idx = 0
        s.n_proc = 1
        s.enabled = True
        s._compile_client = None
        s.receipt_mark = (0, 0.0, 0)
        s.compiles = 4
        s.compile_secs = 1.5
        s.hits = 10
        s.window_miss_modules = {"gw.sigma_dispatch": [3, 1.2], "distrib_la.eigh": [1, 0.3]}
        line = jcc.compile_receipt("stage2", emit=emitted.append)
        assert "real 4" in line and "cache hits 10" in line
        assert any("warm-miss top-" in m and "gw.sigma_dispatch" in m for m in emitted), f"got {emitted}"

        # Cold run (delta_hits == 0, delta_compiles > 0) MUST ALSO emit top-5 compile modules!
        emitted.clear()
        s.receipt_mark = (0, 0.0, 0)
        s.compiles = 2
        s.compile_secs = 3.5
        s.hits = 0
        s.window_miss_modules = {"gw.chi0_panel": [2, 3.5]}
        line_cold = jcc.compile_receipt("stage1", emit=emitted.append)
        assert "real 2" in line_cold and "cache hits 0" in line_cold
        assert any("cold-compile top-" in m and "gw.chi0_panel" in m for m in emitted), f"got {emitted}"
    finally:
        (
            s.proc_idx, s.n_proc, s.enabled, s._compile_client,
            s.compiles, s.compile_secs, s.hits, s.receipt_mark,
            old_mods,
        ) = saved_rcpt
        s.window_miss_modules = old_mods


def test_compile_cache_writer_first_flock_dedup_and_exception_safety(tmp_path):
    """Node-local flock serializes follower until writer finishes, and _release_writer_lock cleans up on error."""
    import fcntl
    from common import jax_compile_cache as jcc

    lock_path = jcc._compile_lock_path(str(tmp_path / "cache"), "test_compile_key_abc123")
    assert lock_path is not None

    events: list[str] = []
    cache_written = threading.Event()
    writer_locked = threading.Event()

    def _writer():
        req = SimpleNamespace(writer_lock_fh=None)
        fh = open(lock_path, "a", encoding="utf-8")
        fcntl.flock(fh, fcntl.LOCK_EX)
        req.writer_lock_fh = fh
        try:
            events.append("writer_acquired")
            writer_locked.set()
            time.sleep(0.08)
            cache_written.set()
            events.append("writer_wrote")
        finally:
            jcc._release_writer_lock(req)
            assert req.writer_lock_fh is None
            events.append("writer_released")

    def _follower():
        assert writer_locked.wait(timeout=2.0)
        events.append("follower_waiting")
        fh = open(lock_path, "a", encoding="utf-8")
        try:
            fcntl.flock(fh, fcntl.LOCK_SH)
            assert cache_written.is_set(), "follower unblocked before writer finished writing"
            events.append("follower_unblocked")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()

    tw = threading.Thread(target=_writer)
    tf = threading.Thread(target=_follower)
    tw.start()
    tf.start()
    tw.join(timeout=5.0)
    tf.join(timeout=5.0)
    assert events.index("writer_wrote") < events.index("follower_unblocked")

    # Exception safety: writer raises inside try..finally -> _release_writer_lock unblocks follower immediately!
    fail_lock = jcc._compile_lock_path(str(tmp_path / "cache"), "test_compile_key_fail")
    assert fail_lock is not None
    writer_locked.clear()
    follower_done = threading.Event()

    def _failing_writer():
        req = SimpleNamespace(writer_lock_fh=None)
        fh = open(fail_lock, "a", encoding="utf-8")
        fcntl.flock(fh, fcntl.LOCK_EX)
        req.writer_lock_fh = fh
        try:
            writer_locked.set()
            time.sleep(0.05)
            raise RuntimeError("simulated compile failure")
        except RuntimeError:
            pass
        finally:
            jcc._release_writer_lock(req)
            assert req.writer_lock_fh is None

    def _peer_after_fail():
        assert writer_locked.wait(timeout=2.0)
        fh = open(fail_lock, "a", encoding="utf-8")
        try:
            fcntl.flock(fh, fcntl.LOCK_SH)
            follower_done.set()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()

    tw2 = threading.Thread(target=_failing_writer)
    tf2 = threading.Thread(target=_peer_after_fail)
    tw2.start()
    tf2.start()
    tw2.join(timeout=5.0)
    tf2.join(timeout=5.0)
    assert follower_done.is_set(), "follower deadlocked after writer failure"


def test_atomic_lru_cache_put_uses_tmp_and_os_replace_with_zero_residue(tmp_path, monkeypatch):
    """Patched LRUCache.put writes atomically via sibling .tmp.* + os.replace and cleans up on error."""
    from jax._src.lru_cache import LRUCache
    from common import jax_compile_cache as jcc

    jcc._install_atomic_lru_cache_put_patch()
    assert getattr(LRUCache, "_lorrax_atomic_put_installed", False) is True

    cache_dir = tmp_path / "lru_atomic"
    cache = LRUCache(str(cache_dir), max_size=-1)

    replace_calls: list[tuple[str, str]] = []
    orig_replace = os.replace

    def _spy_replace(src, dst):
        replace_calls.append((str(src), str(dst)))
        assert ".tmp." in os.path.basename(str(src)), f"expected sibling .tmp.*, got {src}"
        assert os.path.dirname(str(src)) == os.path.dirname(str(dst))
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)
    payload = b"compiled-xla-executable-bytes" * 64
    cache.put("key_alpha", payload)

    assert len(replace_calls) == 1
    assert cache.get("key_alpha") == payload
    names = [p.name for p in cache_dir.iterdir()]
    assert names == ["key_alpha-cache"], f"unexpected residue in cache_dir: {names}"

    # Simulated failure during os.replace MUST unlink the sibling .tmp.* file cleanly!
    def _fail_replace(src, dst):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated rename failure"):
        cache.put("key_fail", b"partial-bytes")
    names_after = [p.name for p in cache_dir.iterdir()]
    assert names_after == ["key_alpha-cache"], f".tmp.* residue leaked after error: {names_after}"


def test_await_writer_agreement_timeout_and_lazy_context_proxy_and_step5e_errors(monkeypatch):
    """Verify P1-2 (_await_writer_agreement_key honors timeout_s=0 & returns False on finite timeout),
    P0-1 (_LazyContextCompiledProxy defers ensure_traced_contexts to first __call__ while forwarding
    .memory_analysis), and P1-1 (_open_device_leg_before_collectives only swallows FfiLibraryNotBuilt)."""
    import contextlib
    import distrib_la
    import jax
    from common import jax_compile_cache as jcc
    from ffi.common import ffi_loader

    # 1. _await_writer_agreement_key honors timeout_s=0 (no 60s cutoff) & returns False on finite timeout
    s = jcc._STATE
    saved = (
        s.compile_agreement_enabled, s._compile_client,
        s.compile_agreement_timeout_s, s.node_writer_rank,
    )
    seen_wait_ms: list[int] = []
    try:
        import ffi.common.broadcast as bcast
        s.compile_agreement_enabled = True
        s._compile_client = object()
        s.node_writer_rank = 0
        req = SimpleNamespace(occurrence=7, module_name="mod_x")

        def _fake_wait(_client, _key, timeout_ms, *, what=""):
            seen_wait_ms.append(int(timeout_ms))
            raise TimeoutError("simulated timeout")

        monkeypatch.setattr(bcast, "wait_for_key", _fake_wait)
        s.compile_agreement_timeout_s = 0.0
        assert jcc._await_writer_agreement_key(req, "abc") is False
        assert seen_wait_ms[-1] == 0, f"timeout_s=0 must pass wait_ms=0, got {seen_wait_ms[-1]}"

        s.compile_agreement_timeout_s = 2.5
        assert jcc._await_writer_agreement_key(req, "abc") is False
        assert seen_wait_ms[-1] == 2500
    finally:
        (
            s.compile_agreement_enabled, s._compile_client,
            s.compile_agreement_timeout_s, s.node_writer_rank,
        ) = saved

    # 2. compile_ahead + _LazyContextCompiledProxy
    ensured_log: list[tuple] = []

    @contextlib.contextmanager
    def _fake_record():
        bag = []
        bag.append(("fake_mesh", True))
        yield bag

    monkeypatch.setattr(distrib_la, "record_traced_contexts", _fake_record, raising=False)
    monkeypatch.setattr(
        distrib_la, "ensure_traced_contexts",
        lambda ctxs: ensured_log.append(tuple(ctxs)),
        raising=False,
    )

    class _FakeCompiled:
        def memory_analysis(self):
            return {"temp_size_in_bytes": 1234}

        def __call__(self, x):
            return x + 1

    class _FakeLowered:
        def compiler_ir(self, *_a):
            return None

        def compile(self):
            return _FakeCompiled()

    class _FakeProgram:
        def lower(self, *_a):
            return _FakeLowered()

    compiled = jcc.compile_ahead(_FakeProgram(), 1).result(timeout=5.0)
    assert isinstance(compiled, jcc._LazyContextCompiledProxy)
    assert compiled.memory_analysis() == {"temp_size_in_bytes": 1234}
    assert ensured_log == [], ".memory_analysis() must NOT instantiate cuSOLVERMp contexts"
    assert compiled(41) == 42
    assert compiled(42) == 43
    assert ensured_log == [(("fake_mesh", True),)], "ensure_traced_contexts must run ONCE on first __call__"

    # 3. _open_device_leg_before_collectives swallows FfiLibraryNotBuilt ONLY
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(
        ffi_loader, "get_lib",
        lambda _p=None: (_ for _ in ()).throw(ffi_loader.FfiLibraryNotBuilt("not built")),
    )
    runtime._open_device_leg_before_collectives()  # returns cleanly

    monkeypatch.setattr(
        ffi_loader, "get_lib",
        lambda _p=None: (_ for _ in ()).throw(ffi_loader.FfiLibraryUnusable("closure mismatch")),
    )
    with pytest.raises(ffi_loader.FfiLibraryUnusable, match="closure mismatch"):
        runtime._open_device_leg_before_collectives()

    monkeypatch.setattr(
        ffi_loader, "get_lib",
        lambda _p=None: (_ for _ in ()).throw(ffi_loader.FfiAbiMismatch("abi 14 != 15")),
    )
    with pytest.raises(ffi_loader.FfiAbiMismatch, match="abi 14 != 15"):
        runtime._open_device_leg_before_collectives()


def test_ladder_extent_coarser_small_n_and_preserved_large_n():
    """ladder_extent uses 4 rungs/octave (<=25% pad) for n < 1024 and 8 rungs/octave for n >= 1024."""
    from runtime.padding import ladder_extent

    # Small n < 1024 -> bit_length() - 3 (4 rungs/octave)
    assert ladder_extent(17) == 20
    assert ladder_extent(33) == 40
    assert ladder_extent(65) == 80
    assert ladder_extent(513) == 640
    # Verify monotonicity and <= 25% pad bound across [1, 1024)
    prev = 0
    for n in range(1, 1024):
        got = ladder_extent(n)
        assert got >= n
        assert got >= prev
        if n >= 8:
            assert got <= int(np.ceil(1.25 * n)) + 1
        prev = got

    # Large n >= 1024 -> bit_length() - 4 (8 rungs/octave, <= 12.5% pad)
    assert ladder_extent(1024) == 1024
    assert ladder_extent(1025) == 1152
    assert ladder_extent(2049) == 2304


# ---------------------------------------------------------------------------
# (b) B-1: Rank-0 Broadcast qp_eigh & Zero Duplicate _small_host_qp
# ---------------------------------------------------------------------------

def test_qp_eigh_rank0_only_and_degenerate_gauge_invariance(monkeypatch):
    """qp_eigh runs np.linalg.eigh on rank 0 ONLY and broadcasts (E, U) bit-identically across ranks."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import common.collectives as col
    from gw.sc_iteration import qp_eigh

    jax.config.update("jax_enable_x64", True)
    dev0 = jax.devices()[0]
    mesh_xy = Mesh(np.array([[dev0]]), ("x", "y"))

    # Exact 2-fold degenerate Hermitian matrix rotated by a non-trivial unitary
    rng = np.random.default_rng(3401)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, _ = np.linalg.qr(A)
    eig_true = np.array([-1.0, 2.0, 2.0, 5.0])
    H_exact = (Q * eig_true[None, :]) @ Q.conj().T
    H_exact = 0.5 * (H_exact + H_exact.conj().T)

    # 1-ULP perturbation that rotates eigenvectors inside the 2-fold degenerate subspace by ~45 deg!
    pert = np.zeros_like(H_exact)
    pert[1, 2] = 1e-15 * (1.0 + 1j)
    pert[2, 1] = np.conj(pert[1, 2])
    H_r0_np = H_exact[None, :, :]
    H_r1_np = (H_exact + Q @ pert @ Q.conj().T)[None, :, :]

    # Verify raw np.linalg.eigh WOULD diverge on degenerate subspace between H_r0 and H_r1
    _, U_raw0 = np.linalg.eigh(H_r0_np)
    _, U_raw1 = np.linalg.eigh(H_r1_np)
    assert not np.allclose(U_raw0, U_raw1, atol=1e-6)

    # Now test qp_eigh across simulated rank 0 and rank 1
    bcast_buf: list[np.ndarray] = []
    eigh_calls = [0]
    orig_eigh = np.linalg.eigh

    def _spy_eigh(m):
        eigh_calls[0] += 1
        return orig_eigh(m)

    def _fake_broadcast(arr, src_rank=0, mesh=None):
        assert src_rank == 0
        if jax.process_index() == 0:
            copied = np.array(arr, copy=True)
            bcast_buf.append(copied)
            return copied
        return np.array(bcast_buf.pop(0), copy=True)

    monkeypatch.setattr(np.linalg, "eigh", _spy_eigh)
    monkeypatch.setattr(col, "broadcast_from_process", _fake_broadcast)

    cfg = SimpleNamespace(sc=SimpleNamespace(eigh="auto", force_distributed_eigh=False))
    sh_rep = NamedSharding(mesh_xy, P())

    # Rank 0 solves and broadcasts
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    H_r0 = jax.device_put(jnp.asarray(H_r0_np), sh_rep)
    E0, U0 = qp_eigh(H_r0, mesh_xy=mesh_xy, config=cfg, print_fn=lambda *a, **kw: None)
    assert eigh_calls[0] == 1

    # Rank 1 MUST NOT call np.linalg.eigh and MUST receive bit-identical (E0, U0)
    eigh_calls[0] = 0
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    H_r1 = jax.device_put(jnp.asarray(H_r1_np), sh_rep)
    E1, U1 = qp_eigh(H_r1, mesh_xy=mesh_xy, config=cfg, print_fn=lambda *a, **kw: None)
    assert eigh_calls[0] == 0, f"rank 1 must not call np.linalg.eigh, got {eigh_calls[0]}"
    assert np.array_equal(E1, E0)
    assert np.array_equal(U1, U0)

    # AST check: gw_jax.py has no duplicate _small_host_qp and zero unguarded
    # np.linalg.eigh calls outside the rank-0-only _host_eigh_broadcast_rank0 helper.
    gw_jax_src = (_REPO / "src" / "gw" / "gw_jax.py").read_text()
    tree = ast.parse(gw_jax_src)
    func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_small_host_qp" not in func_names

    def _check_no_unguarded_eigh(node: ast.AST) -> None:
        if isinstance(node, ast.FunctionDef) and node.name == "_host_eigh_broadcast_rank0":
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "eigh"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "linalg"
        ):
            raise AssertionError(f"unguarded linalg.eigh in gw_jax.py line {node.lineno}")
        for child in ast.iter_child_nodes(node):
            _check_no_unguarded_eigh(child)

    _check_no_unguarded_eigh(tree)


# ---------------------------------------------------------------------------
# (c) B-2: deflate_zero_rows Collective Reduction, checked_program.lower(), plan._measured_rounds
# ---------------------------------------------------------------------------

def test_deflate_zero_rows_reduces_has_dead_collectively_across_mesh(monkeypatch):
    """deflate_zero_rows calls _any_rank(jnp.any(dead), mesh) before branching so 1-ULP per-rank
    differences can never split ranks across _deflate_and_solve vs _plain."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from distrib_la import _result_check as rc

    jax.config.update("jax_enable_x64", True)
    devs = jax.devices()
    if len(devs) >= 4:
        mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    else:
        mesh = Mesh(np.array([[devs[0]]]), ("x", "y"))

    any_rank_calls = []
    orig_any_rank = rc._any_rank

    def _spy_any_rank(flag, m):
        any_rank_calls.append(m)
        return orig_any_rank(flag, m)

    monkeypatch.setattr(rc, "_any_rank", _spy_any_rank)

    def _dummy_eigh(a):
        return jnp.linalg.eigh(a)

    solve = rc.deflate_zero_rows(_dummy_eigh, mesh=mesh)
    A_np = np.diag([0.0, 1.0, 2.0, 3.0]).astype(np.complex128)
    A_d = jax.device_put(jnp.asarray(A_np), NamedSharding(mesh, P("x", "y")))

    # Eager invocation must reduce has_dead via _any_rank over mesh before branching
    w, v = solve(A_d)
    assert mesh in any_rank_calls, "deflate_zero_rows must reduce has_dead with _any_rank(..., mesh)"
    np.testing.assert_allclose(np.asarray(w), np.array([0.0, 1.0, 2.0, 3.0]), atol=1e-12)

    # Directly verify _any_rank reduces asymmetric shard flags (rank 0 True, others False) to uniform True
    if len(devs) >= 4:
        per_dev = [jax.device_put(jnp.bool_(i == 0), d) for i, d in enumerate(mesh.devices.flat)]
        asym_flag = jax.make_array_from_single_device_arrays((), NamedSharding(mesh, P()), per_dev)
        reduced = orig_any_rank(asym_flag, mesh)
        assert all(bool(np.asarray(s.data)) is True for s in reduced.addressable_shards)


def test_checked_program_lower_lowers_first_and_retries_only_on_failure():
    """checked_program.lower() lowers `first` (matching compiled()), reserving `again` strictly for retries."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from distrib_la import _result_check as rc

    jax.config.update("jax_enable_x64", True)
    dev0 = jax.devices()[0]
    mesh = Mesh(np.array([[dev0]]), ("x", "y"))

    trace_phases: list[str] = []

    def _body(a):
        phase = rc.traced_phase()
        trace_phases.append(phase)
        good = lambda x: jnp.linalg.eigh(x)
        attempts = [good] if phase == "first" else [good, good]
        (w, v), status = rc.checked_eigh(attempts, a, mesh=mesh, final=(phase != "first"))
        rc.raise_if_failed(status, "eigh", a.shape[-1], a.dtype, "unit_healthy")
        return w, v

    rep = NamedSharding(mesh, P())
    prog = rc.checked_program(_body, mesh=mesh, out_shardings=(rep, rep))
    A = jax.device_put(jnp.asarray(np.diag([1.0, 2.0, 3.0, 4.0]).astype(np.complex128)), rep)

    # lower() + compile() + finish() on healthy solve must trace ONLY "first" (NEVER "all"!)
    low = prog.lower(A)
    assert trace_phases == ["first"], f"lower() must lower first only, traced: {trace_phases}"
    exe = low.compile()
    w, v = prog.finish((A,), exe(A))
    assert trace_phases == ["first"], f"healthy finish() must not trace/compile retry, traced: {trace_phases}"
    np.testing.assert_allclose(np.asarray(w), [1.0, 2.0, 3.0, 4.0], atol=1e-12)

    # Inject broken first attempt + healthy retry -> lower() still traces ONLY "first",
    # and finish() triggers "all" retry lazily on failure and recovers exact eigenvalues!
    trace_phases_fail: list[str] = []

    def _body_retry(a):
        phase = rc.traced_phase()
        trace_phases_fail.append(phase)
        bad = lambda x: (jnp.zeros((x.shape[-1],), dtype=jnp.float64), jnp.zeros_like(x))
        good = lambda x: jnp.linalg.eigh(x)
        attempts = [bad] if phase == "first" else [bad, good]
        (w, v), status = rc.checked_eigh(attempts, a, mesh=mesh, final=(phase != "first"))
        rc.raise_if_failed(status, "eigh", a.shape[-1], a.dtype, "unit_retry")
        return w, v

    prog_retry = rc.checked_program(_body_retry, mesh=mesh, out_shardings=(rep, rep))
    exe_r = prog_retry.lower(A).compile()
    assert trace_phases_fail == ["first"]
    w_rec, _ = prog_retry.finish((A,), exe_r(A))
    assert trace_phases_fail == ["first", "all"]
    np.testing.assert_allclose(np.asarray(w_rec), [1.0, 2.0, 3.0, 4.0], atol=1e-12)


def test_distrib_la_plan_measured_rounds_uses_analytic_op_bytes_no_compile_probe(monkeypatch):
    """distrib_la.plan._measured_rounds uses analytic_op_bytes with ZERO _program_bytes compile probes."""
    import jax
    from jax.sharding import Mesh
    dla_plan = importlib.import_module("distrib_la.plan")

    plan_tree = ast.parse((_REPO / "services" / "distrib_la" / "src" / "distrib_la" / "plan.py").read_text())
    mr_fn = next(n for n in ast.walk(plan_tree) if isinstance(n, ast.FunctionDef) and n.name == "_measured_rounds")
    mr_calls = {
        n.func.id for n in ast.walk(mr_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "_program_bytes" not in mr_calls, "_measured_rounds must not call _program_bytes"
    assert "analytic_op_bytes" in mr_calls
    monkeypatch.setattr(
        dla_plan, "_program_bytes",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("_program_bytes must not be called")),
    )

    analytic_calls = []
    orig_analytic = dla_plan.analytic_op_bytes

    def _spy_analytic(*args, **kwargs):
        analytic_calls.append((args, kwargs))
        return orig_analytic(*args, **kwargs)

    monkeypatch.setattr(dla_plan, "analytic_op_bytes", _spy_analytic)

    devs = jax.devices()
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y")) if len(devs) >= 4 else Mesh(np.array([[devs[0]]]), ("x", "y"))
    # Construct a boundary-band budget where full-stack doesn't fit in 1 round but fits in multi-round local-batch
    A_stub = SimpleNamespace(shape=(16, 64, 64), dtype=np.dtype(np.complex128))
    one_round_ws = orig_analytic("eigh", 64, np.complex128, nb=16, ranks=int(mesh.devices.size), rounds=1, mesh=mesh)
    # Choose room strictly below full-stack so decide_route returns local_batch=False and _measured_rounds enters loop
    p_stub = SimpleNamespace(
        op="eigh",
        mesh=mesh,
        budget_bytes=max(1, int(one_round_ws // 2)),
        requested_batched_route="distributed",
        _library_plan=lambda: (_ for _ in ()).throw(RuntimeError("no lib")),
    )
    rounds = dla_plan._measured_rounds(p_stub, A_stub, (), single=False)
    assert len(analytic_calls) >= 2, f"expected closed-form analytic_op_bytes calls, got {len(analytic_calls)}"
    assert rounds is None or (isinstance(rounds, int) and rounds >= 1)


# ---------------------------------------------------------------------------
# (d) B-4 (fh_interp.py) & B-5 (downfold_run.py)
# ---------------------------------------------------------------------------

def test_put_ws_code_host_spill_zero_gpu_roundtrips_and_bit_exact(monkeypatch):
    """_put_ws_code_host_spill populates QHostSpill directly on host with ZERO GPU round-trips."""
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from bandstructure import fh_interp

    devs = jax.devices()
    if len(devs) >= 4:
        mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    else:
        mesh = Mesh(np.array([[devs[0]]]), ("x", "y"))
    sharding = NamedSharding(mesh, P(None, "x", "y"))
    shape = (6, 4, 8)

    rng = np.random.default_rng(3404)
    dev_map = sharding.addressable_devices_indices_map(shape)
    payload: dict[str, np.ndarray] = {}
    for dev, ix in dev_map.items():
        key = f"tile_{ix[1].start}_{ix[1].stop}_{ix[2].start}_{ix[2].stop}"
        if key not in payload:
            r0_len = ix[1].stop - ix[1].start
            r1_len = ix[2].stop - ix[2].start
            payload[key] = rng.integers(-100, 100, size=(shape[0], r0_len, r1_len), dtype=np.int16)

    def _key_fn(ix_12):
        return f"tile_{ix_12[0].start}_{ix_12[0].stop}_{ix_12[1].start}_{ix_12[1].stop}"

    # Hard-forbid any GPU round-trip / callback staging during host spill population!
    monkeypatch.setattr(
        jax, "make_array_from_callback",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("make_array_from_callback must NOT be called")),
    )
    monkeypatch.setattr(
        jax, "device_put",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("device_put must NOT be called")),
    )

    spill = fh_interp._put_ws_code_host_spill(shape, sharding, payload, _key_fn)
    assert len(spill.q_shards) == shape[0]
    for r in range(shape[0]):
        for dev, ix in dev_map.items():
            got = spill.q_shards[r][dev]
            expected = payload[_key_fn(ix[1:])][r:r + 1]
            assert got.dtype == np.int16
            assert np.array_equal(got, expected)


def test_window_density_on_grid_matches_reference_without_rho_k(monkeypatch):
    """_window_density_on_grid accumulates row_fields inside the lo loop without allocating rho_k."""
    from bandstructure import fh_interp
    from centroid import sampling_metric as sm
    from gw import qsgw_density as qd

    # AST check: rho_k is deleted from _window_density_on_grid
    src = (_REPO / "src" / "bandstructure" / "fh_interp.py").read_text()
    tree = ast.parse(src)
    fn_node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_window_density_on_grid"
    )
    names = {n.id for n in ast.walk(fn_node) if isinstance(n, ast.Name)}
    assert "rho_k" not in names, "rho_k array must be deleted from _window_density_on_grid"

    # Numerical parity test across 3 band chunks (band_range=(0, 7), band_chunk=3)
    fft_grid = (2, 2, 2)
    n_r = 8
    parents = [0, 2]
    star_plan = {
        0: (np.array([0, 1], dtype=np.int32), np.array([0.25, 0.25], dtype=np.float64)),
        2: (np.array([1, 2], dtype=np.int32), np.array([0.15, 0.35], dtype=np.float64)),
    }
    rng = np.random.default_rng(3405)
    band_rho = rng.uniform(0.1, 2.0, size=(len(parents), 7, *fft_grid))
    pullbacks = {
        0: np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32),
        1: np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int32),
        2: np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32),
    }

    class _FakeWfn:
        nspinor = 1
        cell_volume = 10.0

        def __init__(self):
            self.fft_grid = fft_grid

        def box_index(self, **kw):
            return None

        def load(self, bands, k, sharding):
            return bands  # pass (lo, hi) slice token through to stubbed rho_from_wfns

    class _FakeSym:
        def fft_grid_pullback(self, rows, grid, validate=True, cache=False):
            return np.stack([pullbacks[int(r)] for r in rows], axis=0)

    monkeypatch.setattr(sm, "_quadrature_tables", lambda w, s: (parents, star_plan, None))
    monkeypatch.setattr(
        qd, "rho_from_wfns",
        lambda psi_g, unit, wts, **kw: band_rho[:, psi_g[0]:psi_g[1]].sum(axis=1),
    )

    got = fh_interp._window_density_on_grid(
        _FakeWfn(), _FakeSym(), (0, 7), mesh_xy=None, band_chunk=3,
    )

    # Exact reference computed via full per-parent rho_k
    rho_k_ref = band_rho.sum(axis=1).reshape(len(parents), n_r)
    ref = np.zeros(n_r, dtype=np.float64)
    for i, p in enumerate(parents):
        for r, wt in zip(*star_plan[p]):
            ref += float(wt) * rho_k_ref[i][pullbacks[int(r)]]
    np.testing.assert_allclose(got, np.maximum(ref.reshape(fft_grid), 0.0), rtol=1e-14, atol=1e-14)


def test_downfold_project_lr_z_batches_k_reads_in_chunks(monkeypatch):
    """_project_lr_Z_distributed batches WFN reads over multi-k lists instead of O(N_k) single-k reads."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import ffi.fft as ffi_fft
    from common import gpu_utils
    from common.centroid_basis import PackedCentroidBasis
    from file_io.centroids import load_centroid_basis
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.downfold_run import _project_lr_Z_distributed
    from symmetry_maps import bgw_integer_q_to_fractional
    from vcoul import lr_channels as vc_lr_channels
    from wfn_loader import WfnLoader

    jax.config.update("jax_enable_x64", True)
    devices = jax.devices()[:4]
    if len(devices) < 4:
        pytest.skip(f"need 4 devices, got {len(devices)}")
    mesh_xy = Mesh(np.array(devices).reshape(2, 2), ("x", "y"))

    fixture_dir = _REPO / "tests" / "hsuite" / "fixture_na"
    wfn_path = fixture_dir / "WFN.h5"
    cent_path = fixture_dir / "centroids_frac_56.txt"
    if not wfn_path.exists() or not cent_path.exists():
        pytest.skip("fixture_na not present")

    with ffi_fft.xla_reference():
        wfn = WfnLoader(str(wfn_path), mesh=mesh_xy)
        try:
            nk = int(wfn.kvecs(k="full_bz").shape[0])
            kgrid = tuple(int(x) for x in wfn.kgrid)
            fft_grid = tuple(int(x) for x in wfn.fft_grid)
            sym = wfn.symmetry()
            centroids_L = load_centroid_basis(str(cent_path), fft_grid, sym=sym)
            parent_k_frac = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
            basis_L = PackedCentroidBasis.build(
                centroids_L.centroid_indices, sym, centroids_L.lattice, mesh_xy
            )
            mu_packed = int(basis_L.n_packed)
            plan_L = build_centroid_k_unfold_plan(
                sym, centroids_L.centroid_indices, centroids_L.lattice, mesh_xy,
                nspinor=int(wfn.nspinor), parent_k_frac=parent_k_frac, layout=basis_L.layout,
            )
            nk_p = int(parent_k_frac.shape[0])
            nb_tot = min(8, int(wfn.nbands))
            nb_pad = ((nb_tot + 3) // 4) * 4
            rng = np.random.default_rng(3406)
            psi_host = (
                rng.normal(size=(nk_p, nb_pad, int(wfn.nspinor), mu_packed))
                + 1j * rng.normal(size=(nk_p, nb_pad, int(wfn.nspinor), mu_packed))
            ).astype(np.complex128)
            psi_host[:, nb_tot:, :, :] = 0.0
            psi_all_packed = jax.device_put(
                jnp.asarray(psi_host), NamedSharding(mesh_xy, P(None, None, None, "x"))
            )
            bvec = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
            q_frac = bgw_integer_q_to_fractional(np.asarray(sym.q_irr_kgrid_int, dtype=np.int64), kgrid)
            gvec_lr_all = np.asarray(vc_lr_channels(q_frac, bvec=bvec, sys_dim=3, n_z=0).gvec, dtype=np.int64)

            orig_load = wfn.load
            seen_k_args: list = []

            def _spy_load(*args, **kwargs):
                seen_k_args.append(kwargs.get("k"))
                return orig_load(*args, **kwargs)

            monkeypatch.setattr(wfn, "load", _spy_load)
            monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 32.0 * (1 << 30))

            Z = _project_lr_Z_distributed(
                wfn=wfn, psi_all_packed=psi_all_packed, plan_L=plan_L, basis_L=basis_L,
                b0_p=0, left_abs=(0, 4), right_abs=(4, nb_tot), kgrid=kgrid,
                q_frac=q_frac, gvec_lr_all=gvec_lr_all, mesh_xy=mesh_xy,
            )
            assert np.all(np.isfinite(Z))
            assert nk > 1
            # With chunked k reads: BOTH c_L cache and c2 loop load multi-k chunks (len(seen_k_args) == 2 << 2*nk)!
            assert len(seen_k_args) < nk, f"expected batched k reads (< {nk} calls), got {len(seen_k_args)}: {seen_k_args}"
            assert all(isinstance(k_arg, list) and len(k_arg) > 1 for k_arg in seen_k_args)
        finally:
            wfn.close()


# ---------------------------------------------------------------------------
# (e) B-6: Zero Inline jax.jit(lambda ...) in centroid/refine_probes.py
# ---------------------------------------------------------------------------

def test_centroid_refine_zero_inline_jit_lambdas_and_helper_parity():
    """AST proves zero jax.jit(lambda ...) remain in refine_probes.py,
    and @lru_cache module-level helpers hit cache and produce exact results."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from centroid import refine_probes as rp

    for rel in ("src/centroid/refine_probes.py",):
        tree = ast.parse((_REPO / rel).read_text())
        bad_lines: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                is_jit = (
                    isinstance(fn, ast.Attribute)
                    and fn.attr == "jit"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "jax"
                )
                if is_jit and node.args and isinstance(node.args[0], ast.Lambda):
                    bad_lines.append(node.lineno)
        assert bad_lines == [], f"inline jax.jit(lambda ...) found in {rel} at lines {bad_lines}"

    jax.config.update("jax_enable_x64", True)
    dev0 = jax.devices()[0]
    mesh = Mesh(np.array([dev0]), ("d",))
    rep = P()
    arr4 = jax.device_put(jnp.arange(2 * 4 * 1 * 3, dtype=jnp.complex128).reshape(2, 4, 1, 3), NamedSharding(mesh, rep))

    rp.release_refine_caches()
    # Probe helpers: exact parity + cache hit on repeat call
    z1 = rp._jit_zeros(mesh, rep, (2, 3), "complex128")()
    z2 = rp._jit_zeros(mesh, rep, (2, 3), "complex128")()
    assert z1.shape == (2, 3) and np.all(np.asarray(z2) == 0)
    assert rp._jit_zeros.cache_info().hits >= 1

    sliced = rp._jit_slice_axis0(mesh, rep, 1)(arr4)
    np.testing.assert_array_equal(np.asarray(sliced), np.asarray(arr4)[:1])

    sliced1 = rp._jit_slice_axis1(mesh, rep, 1, 3)(arr4)
    np.testing.assert_array_equal(np.asarray(sliced1), np.asarray(arr4)[:, 1:3])

    s4_a = rp._jit_slice_4d_k_b(mesh, rep, 1, 1, 3, kpad=2)(arr4)
    s4_b = rp._jit_slice_4d_k_b(mesh, rep, 1, 1, 3, kpad=2)(arr4)
    assert s4_a.shape == (3, 2, 1, 3)
    np.testing.assert_array_equal(np.asarray(s4_a)[:1], np.asarray(arr4)[:1, 1:3])
    np.testing.assert_array_equal(np.asarray(s4_a), np.asarray(s4_b))
    assert rp._jit_slice_4d_k_b.cache_info().hits >= 1

    rp.release_refine_caches()
    assert rp._jit_zeros.cache_info().currsize == 0
    assert rp._jit_slice_4d_k_b.cache_info().currsize == 0


def test_w36_1_compile_cache_arm_and_writer_detect_no_60s_skew_cliff(tmp_path, monkeypatch):
    """Wave 36.1 P0: _agree_cache_arm_ok and _detect_cache_writer_info must inherit
    _STATE.compile_agreement_timeout_s (default 0 = unbounded heartbeat wait) instead
    of a hardcoded 60 s deadline, and an explicit finite timeout on _agree_cache_arm_ok
    must raise CompileAgreementError rather than silently split-braining arming."""
    import ffi.common.broadcast as _bcast
    from common import jax_compile_cache as jcc

    seen_timeouts: list[tuple[str, int]] = []
    orig_wait = _bcast.wait_for_key
    orig_collect = _bcast.collect_rank_records

    def _spy_wait(client, key, timeout_ms, *, what, pending=None):
        seen_timeouts.append((f"wait:{what}", int(timeout_ms)))
        return orig_wait(client, key, timeout_ms, what=what, pending=pending)

    def _spy_collect(client, directory, n_proc, timeout_ms, *, what):
        seen_timeouts.append((f"collect:{what}", int(timeout_ms)))
        return orig_collect(client, directory, n_proc, timeout_ms, what=what)

    monkeypatch.setattr(_bcast, "wait_for_key", _spy_wait)
    monkeypatch.setattr(_bcast, "collect_rank_records", _spy_collect)
    monkeypatch.setattr(jcc._STATE, "compile_agreement_timeout_s", 0.0)
    monkeypatch.setattr(jcc, "_is_single_node_job", lambda _n: False)

    # 1. Both _agree_cache_arm_ok and _detect_cache_writer_info pass timeout_ms=0 by default.
    kv_arm = _FakeKV(n_ranks=2)
    arm_res: dict[int, bool] = {}
    t0 = threading.Thread(
        target=lambda: arm_res.__setitem__(0, jcc._agree_cache_arm_ok(True, 0, 2, kv_arm)),
    )
    t1 = threading.Thread(
        target=lambda: arm_res.__setitem__(1, jcc._agree_cache_arm_ok(True, 1, 2, kv_arm)),
    )
    t0.start(); t1.start()
    t0.join(timeout=5.0); t1.join(timeout=5.0)
    assert arm_res == {0: True, 1: True}

    probe_dir = tmp_path / "probe_skew"
    probe_dir.mkdir()
    kv_scope = _FakeKV(n_ranks=2)
    scope_res: dict[int, tuple] = {}
    s0 = threading.Thread(
        target=lambda: scope_res.__setitem__(0, jcc._detect_cache_writer_info(probe_dir, 0, 2, kv_scope)),
    )
    s1 = threading.Thread(
        target=lambda: scope_res.__setitem__(1, jcc._detect_cache_writer_info(probe_dir, 1, 2, kv_scope)),
    )
    s0.start(); s1.start()
    s0.join(timeout=5.0); s1.join(timeout=5.0)
    assert scope_res[0] == (True, False, 0) and scope_res[1] == (False, False, 0)

    assert len(seen_timeouts) >= 4
    assert all(ms == 0 for _, ms in seen_timeouts), f"Hardcoded finite timeout leaked: {seen_timeouts}"

    # 2. Explicit finite timeout on a stalled peer raises CompileAgreementError (never silent split-brain).
    kv_stall = _FakeKV(n_ranks=2)
    with pytest.raises(jcc.CompileAgreementError, match="refusing to disarm asymmetrically"):
        jcc._agree_cache_arm_ok(True, 1, 2, kv_stall, kv_prefix="test/stall/v1", timeout_ms=30)
