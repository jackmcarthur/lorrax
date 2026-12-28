"""Wave 31.5 R1 unit tests: runtime gates, compile cache, packaging, chain, and hsuite fallbacks."""
from __future__ import annotations

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401

import argparse
import ast
import gc
import importlib
import json
import os
import queue
import sys
import threading
import tomllib
import weakref
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. jax_compile_cache._ffi_identity() / native_cache_tag() determinism
# ---------------------------------------------------------------------------

def test_ffi_identity_invariant_across_jax_import_and_slabio_host_load(tmp_path, monkeypatch):
    """_ffi_identity() never branches on 'jax' in sys.modules or host .so load state."""
    from common import jax_compile_cache as jcc
    from ffi.common import ffi_loader
    from lxkit import LEGS
    from lxkit import native_provider as np_mod

    cuda_so = tmp_path / "liblorrax_ffi.so"
    host_so = tmp_path / "liblorrax_ffi_host.so"
    cuda_so.write_bytes(b"cuda-so")
    host_so.write_bytes(b"host-so")

    jcc._FFI_IDENTITY_CACHE.clear()
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.setenv("JAX_PLATFORMS", "cuda,cpu")
    monkeypatch.setattr("lxkit.process_accelerator_leg", lambda **_kw: LEGS["CUDA"])
    monkeypatch.setattr(
        ffi_loader,
        "_candidate_paths",
        lambda plat: [cuda_so] if plat == "CUDA" else ([host_so] if plat == "cpu" else []),
    )

    loaded_map = {"CUDA": None, "cpu": None, "ROCM": None}
    monkeypatch.setattr(ffi_loader, "loaded_lib_path", lambda plat: loaded_map.get(plat))

    seen_platforms = []

    def fake_identity(platform, candidates):
        seen_platforms.append(platform)
        assert candidates, f"expected candidate for {platform}"
        return f"digest-{platform}-v1"

    monkeypatch.setattr(np_mod, "native_closure_content_identity_or_expected", fake_identity)

    # Case A: Pre-JAX ("jax" absent from sys.modules), neither .so loaded.
    saved_jax = sys.modules.pop("jax", None)
    try:
        tag_pre_jax = jcc.native_cache_tag()
    finally:
        if saved_jax is not None:
            sys.modules["jax"] = saved_jax

    # Case B: Post-JAX (with "jax" present in sys.modules), host .so still unloaded.
    fake_jax = SimpleNamespace(default_backend=lambda: "gpu")
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    tag_post_jax = jcc.native_cache_tag()

    # Case C: Post-SlabIO (liblorrax_ffi_host.so is now loaded!).
    loaded_map["cpu"] = str(host_so)
    tag_post_slabio = jcc.native_cache_tag()

    # Case D: Post-CUDA enforcement (liblorrax_ffi.so is now loaded).
    loaded_map["CUDA"] = str(cuda_so)
    tag_post_cuda_load = jcc.native_cache_tag()

    assert tag_pre_jax.startswith("ffi-")
    assert tag_pre_jax == tag_post_jax == tag_post_slabio == tag_post_cuda_load
    assert all(p == "CUDA" for p in seen_platforms)

    # Explicit platform overrides work deterministically too.
    tag_cpu = jcc.native_cache_tag(platform="cpu")
    assert tag_cpu.startswith("ffi-") and tag_cpu != tag_pre_jax


# ---------------------------------------------------------------------------
# 2. _observed_get zero-utime and thread-safe locking
# ---------------------------------------------------------------------------

def test_observed_get_no_utime_and_thread_safe_stats(monkeypatch):
    """Warm hits never call os.utime(), and concurrent probes + stats snapshots never race."""
    from common import jax_compile_cache as jcc

    fake_cc = SimpleNamespace(
        get_executable_and_time=lambda key, *a: (f"exe-{key}", 0.01),
    )
    fake_jax_src = SimpleNamespace(compilation_cache=fake_cc)
    monkeypatch.setitem(sys.modules, "jax._src.compilation_cache", fake_cc)
    monkeypatch.setitem(sys.modules, "jax._src", fake_jax_src)

    state = jcc._CacheState()
    state.enabled = True
    state.is_cache_writer = True
    state.namespace = "test-ns"
    state.dir = "/nonexistent/lustre/cache"
    monkeypatch.setattr(jcc, "_STATE", state)

    def forbid_utime(*_a, **_kw):
        raise AssertionError("os.utime() must NEVER be called synchronously on cache hits")

    monkeypatch.setattr(os, "utime", forbid_utime)

    jcc._install_observation_patch()
    observed = fake_cc.get_executable_and_time

    # Single warm hit verifies zero utime.
    exe, dt = observed("key-0")
    assert exe == "exe-key-0" and dt == 0.01
    assert state.probes == 1 and state.hits == 1

    # Concurrent threads mutating probe_keys while another calls compile_cache_stats().
    errors = []

    def worker(tid: int):
        try:
            for i in range(200):
                observed(f"t{tid}-k{i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader():
        try:
            for _ in range(200):
                snap = jcc.compile_cache_stats()
                assert isinstance(snap["keys"], list)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
    threads.append(threading.Thread(target=reader))
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert not errors, errors
    snap = jcc.compile_cache_stats()
    assert snap["probes"] == 1 + 4 * 200
    assert snap["hits"] == 1 + 4 * 200
    assert len(snap["keys"]) == 1 + 4 * 200


# ---------------------------------------------------------------------------
# 3. _publisher_worker logs errors & emits tombstone instead of silent pass
# ---------------------------------------------------------------------------

def test_publisher_worker_logs_and_publishes_tombstone_on_error(monkeypatch):
    from common import jax_compile_cache as jcc

    state = jcc._CacheState()
    state.proc_idx = 2
    state.n_proc = 4
    logged = []
    published = []

    monkeypatch.setattr(jcc, "_say", lambda msg: logged.append(msg))

    def fake_publish(module_name, key, occurrence, *, state=None, extra=None):
        published.append((module_name, key, occurrence, extra))
        if len(published) == 1:
            raise ConnectionError("kv write dropped")

    monkeypatch.setattr(jcc, "_publish_compile_record", fake_publish)

    q: queue.Queue = queue.Queue()
    q.put((state, "jit_step", "ck:abc", 7, {"warm": 1}))
    q.put(None)
    jcc._publisher_worker(q)

    assert len(logged) == 1 and "ERROR:" in logged[0] and "kv write dropped" in logged[0]
    assert len(state.publish_errors) == 1
    assert state.publish_errors[0]["occurrence"] == 7
    assert len(published) == 2
    assert published[0] == ("jit_step", "ck:abc", 7, {"warm": 1})
    assert published[1][0] == "jit_step"
    assert published[1][1].startswith("publish-error:ConnectionError:")
    assert published[1][2:] == (7, None)


# ---------------------------------------------------------------------------
# 4. compile_ahead_once weakref safety & clear_compile_ahead_once / release_stage_caches
# ---------------------------------------------------------------------------

def test_compile_ahead_once_weakref_and_stage_cache_release(monkeypatch):
    from common import jax_compile_cache as jcc

    state = jcc._CacheState()
    monkeypatch.setattr(jcc, "_STATE", state)

    calls = []

    def fake_compile_ahead(prog, *args):
        calls.append((prog, args))
        f: Future = Future()
        f.set_result(f"compiled-{len(calls)}")
        return f

    monkeypatch.setattr(jcc, "compile_ahead", fake_compile_ahead)

    class _DummyProg:
        pass

    p1 = _DummyProg()
    sig = SimpleNamespace(shape=(4, 4), dtype="float64", sharding=None)
    f1 = jcc.compile_ahead_once(p1, sig)
    f2 = jcc.compile_ahead_once(p1, SimpleNamespace(shape=(4, 4), dtype="float64", sharding=None))
    assert f1 is f2
    assert len(calls) == 1
    assert isinstance(state._ahead_once, weakref.WeakKeyDictionary)

    # Dropping strong reference automatically evicts the WeakKeyDictionary entry.
    wref = weakref.ref(p1)
    del p1
    calls.clear()
    gc.collect()
    assert wref() is None
    assert len(state._ahead_once) == 0

    # release_stage_caches() clears compile_ahead_once entries as well.
    p2 = _DummyProg()
    f3 = jcc.compile_ahead_once(p2, sig)
    assert len(state._ahead_once) == 1
    invoked = runtime.release_stage_caches()
    assert "common.jax_compile_cache.clear_compile_ahead_once" in invoked
    assert len(state._ahead_once) == 0
    f4 = jcc.compile_ahead_once(p2, sig)
    assert f4 is not f3


# ---------------------------------------------------------------------------
# 5. runtime.chain: --verbose stripping, release_stage_caches, exception propagation
# ---------------------------------------------------------------------------

def test_runtime_chain_verbose_stage_caches_and_exception_propagation(monkeypatch):
    from runtime import chain

    # --verbose is accepted and stripped cleanly in parse_chain_args.
    orig_verbose = list(runtime._VERBOSE)
    try:
        plan = chain.parse_chain_args(["--verbose", "-i", "deck.in", "--stages", "gw,bse"])
        assert plan == [("gw", ["-i", "deck.in"]), ("bse", ["-i", "deck.in"])]
    finally:
        runtime._VERBOSE[:] = orig_verbose

    # release_stage_caches() runs between stages (N-1 times).
    released = []
    monkeypatch.setattr(runtime, "release_stage_caches", lambda: released.append(1) or ())
    rc = chain.run_chain(
        [("kin_ion", []), ("gw", []), ("bse", [])],
        init_runtime=False,
        stage_runner=lambda _name, _argv: 0,
        log_fn=lambda *_: None,
    )
    assert rc == 0 and len(released) == 2

    # Unhandled RuntimeError propagates out of run_chain (never swallowed).
    def boom(name, _argv):
        if name == "gw":
            raise RuntimeError("rank-local boom")
        return 0

    with pytest.raises(RuntimeError, match="rank-local boom"):
        chain.run_chain(
            [("kin_ion", []), ("gw", []), ("bse", [])],
            init_runtime=False,
            stage_runner=boom,
            log_fn=lambda *_: None,
        )

    # __main__ block delegates to run_main_and_finalize(main), not hand-rolled finalize_process.
    tree = ast.parse((_REPO / "src" / "runtime" / "chain.py").read_text(encoding="utf-8"))
    main_ifs = [
        n for n in tree.body
        if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)
    ]
    assert len(main_ifs) == 1
    body_src = ast.unparse(main_ifs[0])
    assert "run_main_and_finalize" in body_src
    assert "finalize_process" not in body_src


# ---------------------------------------------------------------------------
# 6. runtime/__init__.py: Step 7b freeze isolation, MPI .lower(), GPU placement, ROCm telemetry
# ---------------------------------------------------------------------------

def test_step7b_freeze_process_environment_isolated_from_vendor_store_errors(monkeypatch):
    """Step 7b freeze_process_environment() runs even if arm_runtime_kernel_stores raises,
    and propagates loudly if freezing itself fails."""
    import jax
    from common import collectives, jax_compile_cache
    from runtime import env_guard, vendor_kernels

    class _StopAtStep8(Exception):
        pass

    def _wire(freeze_fn, store_fn):
        monkeypatch.setattr(runtime, "_STACK", None)
        monkeypatch.setattr(runtime, "_print_rank0", lambda *a, **kw: None)
        for name in (
            "install_failfast_excepthook",
            "bootstrap",
            "_enforce_supported_jax",
            "_enforce_cpu_mpi_thread_multiple",
            "_enforce_gpu_placement",
            "_open_device_leg_before_collectives",
            "_enforce_required_ffi",
        ):
            monkeypatch.setattr(runtime, name, lambda *a, **kw: None)
        monkeypatch.setattr(jax_compile_cache, "install_compile_agreement", lambda: None)
        monkeypatch.setattr(jax_compile_cache, "ensure_jax_compile_cache", lambda: None)
        monkeypatch.setattr(collectives, "prepare_mesh", lambda **_kw: object())
        monkeypatch.setattr(
            jax,
            "local_devices",
            lambda: [SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X")],
        )
        monkeypatch.setattr(jax, "process_index", lambda: 0)
        monkeypatch.setattr(vendor_kernels, "arm_runtime_kernel_stores", store_fn)
        monkeypatch.setattr(runtime, "default_blas_threads", lambda: None)
        monkeypatch.setattr(env_guard, "freeze_process_environment", freeze_fn)
        monkeypatch.setattr(
            runtime,
            "collect_startup_facts",
            lambda *_a, **_kw: (_ for _ in ()).throw(_StopAtStep8()),
        )

    # Case A: vendor store fails -> freeze_process_environment STILL executes!
    frozen_calls = []
    _wire(
        freeze_fn=lambda why="": frozen_calls.append(why),
        store_fn=lambda **_kw: (_ for _ in ()).throw(OSError("rocfft store read-only")),
    )
    with pytest.raises(_StopAtStep8):
        runtime.initialize_communicator_stack()
    assert len(frozen_calls) == 1

    # Case B: freeze_process_environment itself fails -> MUST propagate loudly!
    _wire(
        freeze_fn=lambda why="": (_ for _ in ()).throw(RuntimeError("GATE env-frozen failed")),
        store_fn=lambda **_kw: None,
    )
    with pytest.raises(RuntimeError, match="GATE env-frozen failed"):
        runtime.initialize_communicator_stack()


def test_runtime_mpi_case_insensitive_and_leg_aware_gpu_placement_and_rocm_telemetry(monkeypatch):
    import jax

    # 1. _enforce_cpu_mpi_thread_multiple honours uppercase 'MPI'
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setenv("JAX_CPU_COLLECTIVES_IMPLEMENTATION", " MPI ")
    monkeypatch.setenv("MPITRAMPOLINE_LIB", "/nonexistent/libmpiwrapper.so")
    with pytest.raises(RuntimeError, match="MPITRAMPOLINE_LIB"):
        runtime._enforce_cpu_mpi_thread_multiple(lambda *_: None)

    # 2. GATE one_gpu_per_process relaunch hint is leg-aware (CUDA vs ROCm)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setattr(
        jax,
        "local_devices",
        lambda: [
            SimpleNamespace(platform="gpu", device_kind="NVIDIA A100-SXM4-80GB"),
            SimpleNamespace(platform="gpu", device_kind="NVIDIA A100-SXM4-80GB"),
        ],
    )
    with pytest.raises(RuntimeError) as cuda_err:
        runtime._enforce_gpu_placement()
    assert "--gpus-per-node=4 src/ffi/cpp/select_gpu.sh" in str(cuda_err.value)
    assert "NCCL" in str(cuda_err.value)

    monkeypatch.setattr(
        jax,
        "local_devices",
        lambda: [
            SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X"),
            SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X"),
        ],
    )
    with pytest.raises(RuntimeError) as rocm_err:
        runtime._enforce_gpu_placement()
    assert "--gpus-per-task=1 --gpu-bind=closest" in str(rocm_err.value)
    assert "RCCL" in str(rocm_err.value)

    # 3. collect_startup_facts populates device_memory for ROCM (reads lxkit.LEGS['ROCM'])
    from runtime import xla_memory as _xm
    monkeypatch.setattr(_xm, "outside_pool_bytes", lambda _ord=None: 500_000_000)
    monkeypatch.setattr(_xm, "device_total_bytes", lambda _ord=None: 68_700_000_000)
    monkeypatch.setattr(runtime, "_cached_device_total_bytes", lambda _ord=0: 68_700_000_000)
    rocm_dev = SimpleNamespace(
        platform="gpu",
        device_kind="AMD Instinct MI250X",
        local_hardware_id=0,
        memory_stats=lambda: {"bytes_limit": 60_000_000_000, "bytes_in_use": 1_000, "peak_bytes_in_use": 2_000},
    )
    monkeypatch.setattr(jax, "default_backend", lambda: "rocm")
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setattr(jax, "devices", lambda: [rocm_dev])
    monkeypatch.setattr(jax, "local_devices", lambda: [rocm_dev])
    monkeypatch.setenv("JAX_PLATFORMS", "rocm,cpu")
    import numpy as np
    fake_mesh = SimpleNamespace(
        devices=np.array([[rocm_dev]], dtype=object),
        shape={"x": 1, "y": 1},
        axis_names=("x", "y"),
    )
    collected = runtime.collect_startup_facts(fake_mesh, verbose=True)
    assert collected["ffi_platform"] == "ROCM"
    assert "device_memory" in collected
    assert collected["device_memory"]["total"] == 68_700_000_000
    assert collected["device_memory"]["outside_max"] == 500_000_000

    # 4. ROCm canonical allocator & collective library in startup formatters
    total = 68_700_000_000
    monkeypatch.setenv("JAX_PLATFORMS", "rocm,cpu")
    policy = runtime.pool_fraction(total)
    rocm_facts = {
        "process_count": 4,
        "process_index": 0,
        "n_devices": 4,
        "n_local_devices": 1,
        "mesh_shape": (2, 2),
        "backend": "rocm",
        "ffi_platform": "ROCM",
        "device_kind": "AMD Instinct MI250X",
        "x64": True,
        "matmul_precision": "highest",
        "pool": {
            "stats": {"bytes_limit": int(float(policy) * total), "bytes_in_use": 0, "peak_bytes_in_use": 0},
            "env": {
                "allocator": "bfc",
                "allocator_raw": "bfc",
                "allocator_is_valid": True,
                "preallocate": True,
                "preallocate_raw": "true",
                "preallocate_looks_like_a_typo": False,
                "mem_fraction": policy,
                "mem_fraction_var": "XLA_CLIENT_MEM_FRACTION",
            },
            "device_total_bytes": total,
            "disagreement": "",
        },
        "compile_cache": {"enabled": True, "dir": "/tmp/c", "n_proc": 4, "compile_agreement_enabled": True},
        "threads": {},
    }
    prod_text = "\n".join(runtime.format_production_startup_report(rocm_facts))
    assert "RCCL collectives" in prod_text
    assert "NCCL collectives" not in prod_text

    verbose_text = "\n".join(runtime.format_startup_report(rocm_facts))
    assert "canonical=True" in verbose_text

    # CUDA still expects cuda_async and prints NCCL collectives
    monkeypatch.setenv("JAX_PLATFORMS", "cuda,cpu")
    cuda_policy = runtime.pool_fraction(80_000_000_000)
    cuda_facts = dict(rocm_facts, backend="cuda", ffi_platform="CUDA", device_kind="NVIDIA A100-SXM4-80GB")
    cuda_facts["pool"] = dict(
        rocm_facts["pool"],
        device_total_bytes=80_000_000_000,
        stats={"bytes_limit": int(float(cuda_policy) * 80_000_000_000), "bytes_in_use": 0, "peak_bytes_in_use": 0},
        env=dict(rocm_facts["pool"]["env"], allocator="cuda_async", allocator_raw="cuda_async", mem_fraction=cuda_policy),
    )
    assert "NCCL collectives" in "\n".join(runtime.format_production_startup_report(cuda_facts))
    assert "canonical=True" in "\n".join(runtime.format_startup_report(cuda_facts))


# ---------------------------------------------------------------------------
# 7. runtime.xla_memory: vmm & address allocators
# ---------------------------------------------------------------------------

def test_xla_memory_accepts_vmm_and_address(monkeypatch):
    from runtime import xla_memory

    assert "vmm" in xla_memory._XLA_ALLOCATORS
    assert "address" in xla_memory._XLA_ALLOCATORS
    for alloc in ("vmm", "address"):
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", alloc)
        env = xla_memory.resolve_xla_gpu_memory_env()
        assert env.allocator == alloc
        assert env.allocator_is_valid is True
        assert env.caveat() == ""
        reading = xla_memory.classify_xla_pool(
            {"bytes_limit": 10_000_000_000, "peak_bytes_in_use": 1_000_000},
            backend="cuda",
            env=env,
        )
        assert reading.env_agrees is True


# ---------------------------------------------------------------------------
# 8. pyproject.toml, runtime.renames.main_program(), and runtime.cli_seam.run_cli_main
# ---------------------------------------------------------------------------

def test_pyproject_packaging_and_renames_console_script_mapping(monkeypatch):
    from runtime import cli_seam, renames

    doc = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert doc["build-system"] == {
        "requires": ["setuptools>=61"],
        "build-backend": "setuptools.build_meta",
    }
    assert doc["tool"]["setuptools"]["packages"]["find"] == {"where": ["src"]}
    assert "package-data" not in doc["tool"]["setuptools"]

    import re
    assert re.fullmatch(r"1\.\d+\.\d+", doc["project"]["version"]), doc["project"]["version"]
    assert doc["project"]["scripts"] == {"lorrax": "cli:main"}

    # main_program() maps every console script basename (including legacy aliases) to its canonical driver module
    legacy_script_map = {
        "lorrax": "cli:main",
        "lorrax-gw": "gw.gw_jax:cli_main",
        "gw_jax": "gw.gw_jax:cli_main",
        "lorrax-interp-points": "centroid.kmeans_cli:cli_main",
        "lorrax-centroids": "centroid.kmeans_cli:cli_main",
        "lorrax-onebody": "psp.get_onebody_mtxels:cli_main",
        "lorrax-downfold": "gw.downfold_cli:cli_main",
        "lorrax-bse": "bse.bse_jax:cli_main",
        "lorrax-exciton-bands": "bse.exciton_bands:cli_main",
        "lorrax-htransform": "bandstructure.htransform:cli_main",
        "lorrax-qe2wfn": "file_io.qe2wfn:cli_main",
        "lorrax-dipole": "psp.get_dipole_mtxels:cli_main",
        "lorrax-kin-ion": "gw.kin_ion_io:cli_main",
        "lorrax-rotate-wfn": "postprocess.rotate_wfn_to_qp:cli_main",
        "lorrax-tdgw": "tdagw.tdgw_jax:cli_main",
        "lorrax-epsmat": "gw.epsmat_cli:cli_main",
        "lorrax-bsemat": "bse.bsemat_cli:cli_main",
    }
    monkeypatch.setattr(sys.modules["__main__"], "__spec__", None, raising=False)
    for script_name, target in legacy_script_map.items():
        mod_name = target.split(":", 1)[0]
        monkeypatch.setattr(sys, "argv", [f"/opt/venv/bin/{script_name}", "-i", "deck.in"])
        assert renames.main_program() == mod_name

    # Old BSE CLI flags are refused via console script basename just like python -m bse.bse_jax
    monkeypatch.setattr(sys, "argv", ["/opt/venv/bin/lorrax-bse", "--n-val", "4"])
    hits = renames.old_cli_flags(["--n-val", "4"])
    assert len(hits) == 1 and "number_val_bands_fine" in hits[0]

    # cli_seam.run_cli_main strips --verbose (even on tuple argv), validates parser, calls run_main_and_finalize
    captured = []
    monkeypatch.setattr(runtime, "run_main_and_finalize", lambda fn, argv=None: captured.append((fn, argv)))
    orig_verbose = list(runtime._VERBOSE)
    try:
        def _build():
            p = argparse.ArgumentParser(prog="dummy")
            p.add_argument("-i", "--input", required=True)
            return p

        def _dummy_main(argv=None):
            return 0

        cli_seam.run_cli_main(_dummy_main, build_parser=_build, argv=("--verbose", "-i", "cohsex.in"))
        assert len(captured) == 1
        assert captured[0][0] is _dummy_main
        assert captured[0][1] == ["-i", "cohsex.in"]
    finally:
        runtime._VERBOSE[:] = orig_verbose


# ---------------------------------------------------------------------------
# 9. tests/hsuite/rank_session.py local fallbacks (SCRATCH & mpirun job id)
# ---------------------------------------------------------------------------

def test_rank_session_local_fallbacks(tmp_path, monkeypatch):
    from tests.hsuite import rank_session

    monkeypatch.setattr(rank_session, "_ROOT", None)
    monkeypatch.setattr(rank_session, "apply_site_scratch", lambda: None)
    monkeypatch.delenv("SCRATCH", raising=False)
    monkeypatch.delenv("LORRAX_CACHE_ROOT", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert rank_session.run_root() == tmp_path / ".cache" / "lorrax" / "hsuite"

    # Multi-rank exchange falls back cleanly from SLURM_JOB_ID/SLURM_STEP_ID to OMPI/PMIX/local.
    import subprocess
    code = (
        "import os, json; "
        "from pathlib import Path; "
        "from tests.hsuite import rank_session; "
        "rank_session._ROOT = Path(os.environ['TEST_R_ROOT']); "
        "out = rank_session.exchange({'r': int(os.environ['JAX_PROCESS_INDEX'])}, timeout=10); "
        "print(json.dumps(out))"
    )
    base_env = {
        k: v for k, v in os.environ.items()
        if k not in (
            "SLURM_JOB_ID", "SLURM_STEP_ID", "PYTEST_XDIST_WORKER",
            "SLURM_PROCID", "SLURM_NTASKS", "OMPI_COMM_WORLD_JOBID", "PMIX_NAMESPACE",
        )
    }
    base_env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_REPO), base_env.get("PYTHONPATH", "")) if p
    )
    for label, extra in (
        ("ompi", {"OMPI_COMM_WORLD_JOBID": "998877"}),
        ("local", {}),
    ):
        env = {
            **base_env,
            **extra,
            "TEST_R_ROOT": str(tmp_path / f"mpirun_rdv_{label}"),
            "JAX_PROCESS_COUNT": "2",
        }
        p0 = subprocess.Popen(
            [sys.executable, "-c", code],
            env={**env, "JAX_PROCESS_INDEX": "0"},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        p1 = subprocess.Popen(
            [sys.executable, "-c", code],
            env={**env, "JAX_PROCESS_INDEX": "1"},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        o0, e0 = p0.communicate(timeout=20)
        o1, e1 = p1.communicate(timeout=20)
        assert p0.returncode == 0, o0 + e0
        assert p1.returncode == 0, o1 + e1
        assert json.loads(o0.strip().splitlines()[-1]) == [{"r": 0}, {"r": 1}]
        assert json.loads(o1.strip().splitlines()[-1]) == [{"r": 0}, {"r": 1}]


# ---------------------------------------------------------------------------
# 10. Tools hygiene: env_audit, deleted td_validation_cri3.py, scrubbed baselines
# ---------------------------------------------------------------------------

def test_tools_and_baselines_hygiene():
    assert not (_REPO / "tools" / "td_validation_cri3.py").exists()

    env_audit_src = (_REPO / "tools" / "env_audit.py").read_text(encoding="utf-8")
    env_audit_tree = ast.parse(env_audit_src)
    assert not any(
        isinstance(n, ast.Attribute) and n.attr == "Str"
        for n in ast.walk(env_audit_tree)
    )
    assert not any(
        isinstance(n, ast.Constant) and n.value == "Str"
        for n in ast.walk(env_audit_tree)
    )

    spec = importlib.util.spec_from_file_location("w31r1_env_audit", _REPO / "tools" / "env_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.selftest() == 0

    for svc in ("distrib_la", "zeta_loader"):
        for p in sorted((_REPO / "services" / svc / "bench" / "baselines").glob("*.json")):
            text = p.read_text(encoding="utf-8")
            assert "/pscratch/sd/" not in text, p
            assert "/global/homes/" not in text, p
