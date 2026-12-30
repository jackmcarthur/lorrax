"""Wave-46 unit tests: profiler clean flush, startup scaling, fast native_closure,
47.9 TF/s MI250X roofline suite, rocprof_analyze, roctx_driver, and Frontier configs.

Pure stdlib + lightweight mocks only (zero heavy JAX imports or GPU compilation).
"""
from __future__ import annotations

import atexit
import importlib.util
import json
import os
import re
import sqlite3
import struct
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
LXKIT_SRC = REPO_ROOT / "services" / "lxkit" / "src"
for _p in (str(SRC_DIR), str(LXKIT_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_tool(name: str):
    path = REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_w46_tool_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_elf64(path: Path, soname: bytes | None, *, sparse_size: int = 8192) -> Path:
    from lxkit import native_provider as npv

    load_vaddr = 0x4000
    dyn_off = 0x100
    strtab_off = 0x200
    strtab_vaddr = load_vaddr + strtab_off
    dyn_vaddr = load_vaddr + dyn_off

    dynstr = b"\x00" + (soname + b"\x00" if soname is not None else b"unused.so\x00")
    dyn_entries: list[tuple[int, int]] = [(npv._DT_STRTAB, strtab_vaddr)]
    if soname is not None:
        dyn_entries.append((npv._DT_SONAME, 1))
    dyn_entries.append((0, 0))
    dyn_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)

    load_filesz = max(0x1000, strtab_off + len(dynstr) + 16)
    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2
    ehdr[5] = 1
    ehdr[6] = 1
    struct.pack_into(
        "<HHIQQQIHHHHHH", ehdr, 16,
        3, 62, 1, 0, 64, 0, 0, 64, 56, 2, 0, 0, 0,
    )
    ph_load = struct.pack("<IIQQQQQQ", npv._PT_LOAD, 4, 0, load_vaddr, load_vaddr, load_filesz, load_filesz, 0x1000)
    ph_dyn = struct.pack("<IIQQQQQQ", npv._PT_DYNAMIC, 6, dyn_off, dyn_vaddr, dyn_vaddr, len(dyn_bytes), len(dyn_bytes), 8)

    buf = bytearray(load_filesz)
    buf[0:64] = ehdr
    buf[64:120] = ph_load
    buf[120:176] = ph_dyn
    buf[dyn_off : dyn_off + len(dyn_bytes)] = dyn_bytes
    buf[strtab_off : strtab_off + len(dynstr)] = dynstr

    with open(path, "wb") as fh:
        fh.write(buf)
        if sparse_size > len(buf):
            os.ftruncate(fh.fileno(), sparse_size)
    return path.resolve()


# ---------------------------------------------------------------------------
# 1. Profiler detection, clean flush in finalize_process & startup scaling
# ---------------------------------------------------------------------------


def test_active_profiler_detection():
    import runtime

    assert runtime._active_profiler(environ={}, maps_text="") is None
    assert runtime._active_profiler(
        environ={"ROCPROF_TOOL_LIBRARY": "/opt/rocm/lib/librocprofiler-sdk-tool.so"},
        maps_text="",
    ) == "rocprofv3"
    assert runtime._active_profiler(
        environ={"LD_PRELOAD": "/opt/rocm/lib/librocprofiler-sdk-tool.so"},
        maps_text="",
    ) == "rocprofv3"
    assert runtime._active_profiler(
        environ={},
        maps_text="7f0000-7f1000 r-xp 0000 00:00 1 /opt/rocm/lib/librocprofiler-sdk-tool.so\n",
    ) == "rocprofv3"
    assert runtime._active_profiler(
        environ={"NSYS_PROFILING_SESSION_ID": "42"},
        maps_text="",
    ) == "nsys"
    assert runtime._active_profiler(
        environ={"NVTX_INJECTION64_PATH": "/opt/nsys/libnvtx.so"},
        maps_text="",
    ) == "nsys"
    assert runtime._active_profiler(
        environ={"NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE": "1"},
        maps_text="",
    ) == "ncu"
    assert runtime._active_profiler(
        environ={"NCU_SECTION": "SpeedOfLight_RooflineChart"},
        maps_text="",
    ) == "ncu"
    assert runtime._active_profiler(
        environ={"LD_PRELOAD": "/usr/local/cuda/extras/CUPTI/lib64/libcupti.so"},
        maps_text="",
    ) == "ncu"


def test_finalize_process_profiler_p1_clean_exit_vs_multi_rank(monkeypatch):
    import runtime
    from runtime import pjrt_log_filter

    events: list[tuple] = []

    def _fake_stop(*, restore: bool = True) -> int:
        events.append(("stop_filter", restore))
        return 0

    def _fake_sync() -> None:
        events.append(("sync_gpu",))

    def _fake_os_exit(code: int) -> None:
        events.append(("os_exit", code))
        raise RuntimeError("OS_EXIT_CALLED")

    def _fake_sys_exit(code: int) -> None:
        events.append(("sys_exit", code))
        raise SystemExit(code)

    monkeypatch.setattr(pjrt_log_filter, "stop_pjrt_log_filter", _fake_stop)
    monkeypatch.setattr(runtime, "_sync_gpu_for_profiler_exit", _fake_sync)
    monkeypatch.setattr(runtime.os, "_exit", _fake_os_exit)
    monkeypatch.setattr(sys, "exit", _fake_sys_exit)
    monkeypatch.setattr(runtime, "_STACK", None)
    # finalize_process runs every registered exit hook: here that would tear down this pytest process
    # (h5py's hook, for one, unregisters its string converters), so record the call instead.
    monkeypatch.setattr(atexit, "_run_exitfuncs", lambda: events.append(("exit_hooks",)))
    monkeypatch.setattr(atexit, "unregister", lambda _fn: None)

    # (a) P=1 with active rocprofv3 -> GPU sync + restore=True + libc exit(0) (no Py_FinalizeEx)
    import ctypes

    class _FakeCFunc:
        def __call__(self, code: int) -> None:
            events.append(("libc_exit", code))
            raise RuntimeError("LIBC_EXIT_CALLED")

    class _FakeLibc:
        def __init__(self) -> None:
            self.exit = _FakeCFunc()

    events.clear()
    monkeypatch.setattr(runtime, "_FINALIZE_STARTED", False)
    monkeypatch.setattr(runtime, "_resolve_proc_count", lambda: 1)
    monkeypatch.setattr(runtime, "_active_profiler", lambda: "rocprofv3")
    monkeypatch.setattr(ctypes, "CDLL", lambda name=None, *a, **k: _FakeLibc())
    with pytest.raises(RuntimeError, match="LIBC_EXIT_CALLED"):
        runtime.finalize_process(0)
    assert events == [("exit_hooks",), ("sync_gpu",), ("stop_filter", True), ("libc_exit", 0)]

    # (b) P=4 with active rocprofv3 and default env -> preserves os._exit(0)
    events.clear()
    monkeypatch.setattr(runtime, "_FINALIZE_STARTED", False)
    monkeypatch.setattr(runtime, "_resolve_proc_count", lambda: 4)
    monkeypatch.delenv("LORRAX_PROFILER_LIBC_EXIT", raising=False)
    with pytest.raises(RuntimeError, match="OS_EXIT_CALLED"):
        runtime.finalize_process(0)
    assert events == [("exit_hooks",), ("stop_filter", False), ("os_exit", 0)]

    # (c) P=1 without profiler -> preserves os._exit(0) with restore=False
    events.clear()
    monkeypatch.setattr(runtime, "_FINALIZE_STARTED", False)
    monkeypatch.setattr(runtime, "_resolve_proc_count", lambda: 1)
    monkeypatch.setattr(runtime, "_active_profiler", lambda: None)
    with pytest.raises(RuntimeError, match="OS_EXIT_CALLED"):
        runtime.finalize_process(0)
    assert events == [("exit_hooks",), ("stop_filter", False), ("os_exit", 0)]

    # (d) P=4 with active rocprofv3 + LORRAX_PROFILER_LIBC_EXIT=1 -> calls libc exit()
    events.clear()
    monkeypatch.setattr(runtime, "_FINALIZE_STARTED", False)
    monkeypatch.setattr(runtime, "_resolve_proc_count", lambda: 4)
    monkeypatch.setattr(runtime, "_active_profiler", lambda: "rocprofv3")
    monkeypatch.setenv("LORRAX_PROFILER_LIBC_EXIT", "1")
    with pytest.raises(RuntimeError, match="LIBC_EXIT_CALLED"):
        runtime.finalize_process(3)
    assert events == [("exit_hooks",), ("sync_gpu",), ("stop_filter", True), ("libc_exit", 3)]
    monkeypatch.setattr(runtime, "_FINALIZE_STARTED", False)


def test_rlimit_nofile_4096_floor_bfc_override_and_split_timers(monkeypatch):
    import resource
    import runtime

    # (a) P=4096 floor is max(2*4096 + 2048, 16384) = 16384, target 65536
    set_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (1024, 131072))
    monkeypatch.setattr(resource, "setrlimit", lambda _k, v: set_calls.append(v))
    assert runtime._ensure_rlimit_nofile(4096, proc_id=0) == (65536, 131072)
    assert set_calls == [(65536, 131072)]

    # Hard limit 8192 < 16384 must fail closed at P=4096
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (4096, 8192))
    with pytest.raises(RuntimeError, match="GATE rlimit_nofile.*16384"):
        runtime._ensure_rlimit_nofile(4096, proc_id=0)

    # (b) LORRAX_ALLOW_MEM_FRACTION_OVERRIDE=1 bypasses BFC clamping
    from lxkit import LEGS
    monkeypatch.setattr(runtime, "_cached_device_total_bytes", lambda _ord=0: int(64e9))
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.9600")
    monkeypatch.setenv("LORRAX_ALLOW_MEM_FRACTION_OVERRIDE", "1")
    runtime._guard_bfc_mem_fraction(LEGS["ROCM"], allocator="bfc", prealloc="true")
    assert os.environ["XLA_CLIENT_MEM_FRACTION"] == "0.9600"

    # Without override, safety guard still clamps unsafe BFC cap
    monkeypatch.delenv("LORRAX_ALLOW_MEM_FRACTION_OVERRIDE", raising=False)
    with pytest.warns(RuntimeWarning, match="clamped"):
        runtime._guard_bfc_mem_fraction(LEGS["ROCM"], allocator="bfc", prealloc="true")
    assert float(os.environ["XLA_CLIENT_MEM_FRACTION"]) < 0.96

    # (c) Split startup timers render gpu_placement, native_closure, blas_warmup
    facts = {
        "process_count": 4,
        "process_index": 0,
        "n_devices": 4,
        "n_local_devices": 1,
        "mesh_shape": (2, 2),
        "backend": "rocm",
        "ffi_platform": "ROCM",
        "device_kind": "AMD MI250X",
        "x64": True,
        "matmul_precision": "highest",
        "elapsed": {
            "jax_import": 1.1,
            "dist_init": 0.4,
            "jax_support": 0.05,
            "gpu_placement": 0.12,
            "native_closure": 0.35,
            "blas_warmup": 1.85,
            "compile_cache": 0.02,
            "nccl_warmup": 0.90,
            "ffi_gates": 0.08,
            "measurement": 0.03,
            "total": 4.90,
        },
    }
    prod_text = "\n".join(runtime.format_production_startup_report(facts))
    verb_text = "\n".join(runtime.format_startup_report(facts))
    for tok in ("gpu_placement=0.12s", "native_closure=0.35s", "blas_warmup=1.85s"):
        assert tok in prod_text
        assert tok in verb_text


# ---------------------------------------------------------------------------
# 2. native_provider stat-validated SONAME cache & Python ext skip
# ---------------------------------------------------------------------------


def test_native_provider_soname_cache_pyext_skip_and_invalidation(tmp_path, monkeypatch):
    from lxkit import native_provider as npv

    assert npv._DISK_SHA_MIN_BYTES == 64 * 1024

    cache_file = tmp_path / "native_soname_v1.json"
    monkeypatch.setattr(npv, "_disk_soname_cache_path", lambda: cache_file)

    so_lib = _build_synthetic_elf64(tmp_path / "libw46_real.so.7.0", b"libw46_test.so.7")
    # Age mtime/ctime past _RACY_NS (50 ms) so the stat-validated SONAME cache accepts it.
    import time
    old_t = time.time() - 5.0
    os.utime(so_lib, (old_t, old_t))
    monkeypatch.setattr(npv, "_RACY_NS", 0)
    so_pyext = _build_synthetic_elf64(tmp_path / "ext.cpython-312-x86_64-linux-gnu.so", None)
    so_abi3 = _build_synthetic_elf64(tmp_path / "ext.abi3.so", None)

    saved_mem = dict(npv._SONAME_CACHE)
    saved_disk = dict(npv._DISK_SONAME_CACHE)
    saved_loaded = npv._DISK_SONAME_LOADED
    try:
        npv._SONAME_CACHE.clear()
        npv._DISK_SONAME_CACHE.clear()
        npv._DISK_SONAME_LOADED = False

        read_calls: list[Path] = []
        orig_read_at = npv._read_at

        def _spy_read_at(fh, size: int, offset: int) -> bytes:
            read_calls.append(Path(fh.name))
            return orig_read_at(fh, size, offset)

        monkeypatch.setattr(npv, "_read_at", _spy_read_at)

        # Python C extensions skip ELF reads entirely and are not persisted.
        assert npv._elf_phdr_soname(so_pyext) == so_pyext.name
        assert npv._elf_phdr_soname(so_abi3) == so_abi3.name
        assert read_calls == []
        assert not cache_file.exists()

        # First real DSO read populates atomic native_soname_v1.json.
        assert npv._elf_phdr_soname(so_lib) == "libw46_test.so.7"
        assert len(read_calls) >= 2
        assert cache_file.is_file()
        doc = json.loads(cache_file.read_text(encoding="utf-8"))
        assert doc["schema"] == 1
        assert "libw46_test.so.7" in doc["entries"].values()

        # Simulate fresh process: clear in-memory caches; second call must hit disk cache with 0 ELF reads.
        read_calls.clear()
        npv._SONAME_CACHE.clear()
        npv._DISK_SONAME_CACHE.clear()
        npv._DISK_SONAME_LOADED = False
        assert npv._elf_phdr_soname(so_lib) == "libw46_test.so.7"
        assert read_calls == [], "expected stat-validated disk cache hit with zero ELF reads"

        # Mutate file content & size/mtime -> stat key changes -> cache invalidates cleanly.
        _build_synthetic_elf64(so_lib, b"libw46_test_v8.so.8", sparse_size=12288)
        assert npv._elf_phdr_soname(so_lib) == "libw46_test_v8.so.8"
        assert len(read_calls) >= 2
    finally:
        npv._SONAME_CACHE.clear()
        npv._SONAME_CACHE.update(saved_mem)
        npv._DISK_SONAME_CACHE.clear()
        npv._DISK_SONAME_CACHE.update(saved_disk)
        npv._DISK_SONAME_LOADED = saved_loaded


# ---------------------------------------------------------------------------
# 3. Login-node Tensile staging fix & arch-filtered copy
# ---------------------------------------------------------------------------


def test_login_node_tensile_export_and_arch_filter_staging(tmp_path, monkeypatch):
    from runtime import launch_env

    # Build fake ROCm wheel layout with multiple GPU arches + non-gfx metadata.
    venv_dir = tmp_path / "fake_venv"
    sp = venv_dir / "lib" / "python3.12" / "site-packages"
    core_lib = sp / "_rocm_sdk_core" / "lib"
    core_lib.mkdir(parents=True)
    fake_hsa = core_lib / "libhsa-runtime64.so.1"
    fake_hsa.write_bytes(b"ELF")
    (sp / "_rocm_sdk_core" / "__init__.py").write_text("", encoding="utf-8")

    tensile_src = sp / "_rocm_sdk_libraries" / "lib" / "rocblas" / "library"
    tensile_src.mkdir(parents=True)
    (tensile_src / "TensileLibrary_lazy_gfx90a.dat").write_bytes(b"GFX90A_DAT")
    (tensile_src / "Kernels.so-000-gfx90a-xnack+.hsaco").write_bytes(b"GFX90A_HSACO")
    (tensile_src / "TensileLibrary_lazy_gfx942.dat").write_bytes(b"GFX942_SKIP")
    (tensile_src / "Kernels.so-000-gfx1100.hsaco").write_bytes(b"GFX1100_SKIP")
    (tensile_src / "TensileLibrary.dat").write_bytes(b"META_DAT")
    (tensile_src / "TensileManifest.txt").write_text("manifest\n", encoding="utf-8")

    # (a) rocm_env.sh on a login node (no NVMe) MUST still export LORRAX_TENSILE_SRC.
    rocm_env = REPO_ROOT / "config" / "frontier" / "rocm_env.sh"
    test_user = f"w46login_{os.getpid()}"
    base_env = {
        "PATH": f"{os.path.dirname(sys.executable)}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "PYTHONPATH": str(sp),
        "USER": test_user,
        "HOME": str(tmp_path / "home"),
    }
    try:
        out = subprocess.check_output(
            [
                "bash", "-euo", "pipefail", "-c",
                f'source "{rocm_env}" && printf "SRC=%s\\nSTAGE=%s\\nLIBPATH=%s\\n" '
                '"${LORRAX_TENSILE_SRC:-UNSET}" "${LORRAX_TENSILE_STAGE:-UNSET}" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}"',
            ],
            env=base_env,
            text=True,
        ).splitlines()
        kv = dict(line.split("=", 1) for line in out)
        assert kv["SRC"] == str(tensile_src)
        assert kv["STAGE"] == "UNSET"
        assert kv["LIBPATH"] == "UNSET"
    finally:
        import shutil
        shutil.rmtree(f"/tmp/lorrax-{test_user}", ignore_errors=True)

    # (b) select_gpu.sh on a compute node with writable BBPATH and UNSET LORRAX_TENSILE_STAGE
    #     auto-discovers via LORRAX_TENSILE_SRC and stages ONLY *gfx90a* + metadata.
    bb_select = tmp_path / "bb_select"
    bb_select.mkdir()
    select_gpu = REPO_ROOT / "src" / "ffi" / "cpp" / "select_gpu.sh"
    out_sel = subprocess.check_output(
        [
            "bash", str(select_gpu), "bash", "-c",
            'printf "%s" "${ROCBLAS_TENSILE_LIBPATH:-UNSET}"',
        ],
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "OMP_NUM_THREADS": "1",
            "SLURM_LOCALID": "0",
            "ROCR_VISIBLE_DEVICES": "0",
            "BBPATH": str(bb_select),
            "LORRAX_TENSILE_SRC": str(tensile_src),
        },
        text=True,
    ).strip()
    staged_sel = Path(out_sel)
    assert staged_sel.is_dir() and (staged_sel / ".ready").is_file()
    assert (staged_sel / "TensileLibrary_lazy_gfx90a.dat").is_file()
    assert (staged_sel / "Kernels.so-000-gfx90a-xnack+.hsaco").is_file()
    assert (staged_sel / "TensileLibrary.dat").is_file()
    assert (staged_sel / "TensileManifest.txt").is_file()
    assert not (staged_sel / "TensileLibrary_lazy_gfx942.dat").exists()
    assert not (staged_sel / "Kernels.so-000-gfx1100.hsaco").exists()

    # (c) launch_env.prepare_launch_environment auto-discovers via VIRTUAL_ENV + filters arch.
    bb_launch = tmp_path / "bb_launch"
    bb_launch.mkdir()
    fake_env = {
        "BBPATH": str(bb_launch),
        "VIRTUAL_ENV": str(venv_dir),
        "ROCR_VISIBLE_DEVICES": "0",
        "LMOD_SYSTEM_NAME": "frontier",
    }
    monkeypatch.setattr(launch_env.os, "environ", fake_env)
    monkeypatch.setattr(launch_env, "configure_line_buffering", lambda: None)
    res = launch_env.prepare_launch_environment(bind_gpu=False, tune_threads=False, has_kfd=True, has_nvidiactl=False)
    assert res["tensile_stage_applied"] is True
    staged_py = Path(fake_env["ROCBLAS_TENSILE_LIBPATH"])
    assert (staged_py / ".ready").is_file()
    assert (staged_py / "TensileLibrary_lazy_gfx90a.dat").is_file()
    assert (staged_py / "TensileLibrary.dat").is_file()
    assert not (staged_py / "TensileLibrary_lazy_gfx942.dat").exists()


# ---------------------------------------------------------------------------
# 4. frontier_profile_suite.py 47.9 TF/s MFMA vs 23.9 TF/s VALU & dry-run
# ---------------------------------------------------------------------------


def test_frontier_profile_suite_peaks_new_families_and_dry_run(tmp_path):
    suite = _load_tool("frontier_profile_suite")

    mi = suite.HARDWARE_PEAKS["MI250X_1GCD"]
    assert mi["fp64_mfma_tflops"] == pytest.approx(47.9)
    assert mi["fp64_vec_tflops"] == pytest.approx(23.9)
    assert mi["hbm_gb_s"] == pytest.approx(1638.4)
    assert not hasattr(suite, "_temp_env"), "_temp_env must be deleted (violates GATE env-frozen)"

    for fam in ("active_subspace", "native2d_calu", "lg_project", "plane_gather"):
        assert fam in suite.ALL_FAMILIES

    out_micro = tmp_path / "micro.json"
    out_p4 = tmp_path / "p4.json"
    subprocess.check_call(
        [sys.executable, str(REPO_ROOT / "tools" / "frontier_profile_suite.py"),
         "--mode", "micro", "--dry-run", "--out-json", str(out_micro)],
        stdout=subprocess.DEVNULL,
    )
    subprocess.check_call(
        [sys.executable, str(REPO_ROOT / "tools" / "frontier_profile_suite.py"),
         "--mode", "p4", "--dry-run", "--out-json", str(out_p4)],
        stdout=subprocess.DEVNULL,
    )
    micro_doc = json.loads(out_micro.read_text(encoding="utf-8"))
    p4_doc = json.loads(out_p4.read_text(encoding="utf-8"))
    keys_micro = {b["key"] for b in micro_doc["benchmarks"]}
    keys_p4 = {b["key"] for b in p4_doc["benchmarks"]}
    fams_micro = {b["family"] for b in micro_doc["benchmarks"]}
    assert {"active_subspace", "native2d_calu", "lg_project", "plane_gather"} <= fams_micro
    for k in (
        "kconv_outer/5x5x1_outer_dec_nc16",
        "kconv_outer/5x5x1_outer_dec_nc32",
        "kconv_outer/4x4x4_outer_dec_nc16",
        "kconv_outer/4x4x4_outer_dec_nc32",
    ):
        assert k in keys_micro
    assert "native2d_calu/solve_lu_c128_q4_n2048_rhs256" in keys_p4


# ---------------------------------------------------------------------------
# 5. rocprof_analyze.py synthetic SQLite + CSV hardware-PMU verification
# ---------------------------------------------------------------------------


def test_rocprof_analyze_sqlite_csv_and_pmc_input(tmp_path):
    an = _load_tool("rocprof_analyze")

    # (a) --emit-pmc-input writes all 3 passes cleanly
    pmc_path = tmp_path / "gfx90a_pmc.txt"
    an.emit_pmc_input(pmc_path)
    pmc_txt = pmc_path.read_text(encoding="utf-8")
    assert "SQ_INSTS_VALU_MFMA_MOPS_F64" in pmc_txt
    assert "FETCH_SIZE WRITE_SIZE" in pmc_txt
    assert "TCC_HIT TCC_MISS" in pmc_txt

    # (b) Synthetic SQLite DB with overlapping streams, DMA, ROCTX regions & PMC counters
    db_path = tmp_path / "synth_results.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE rocpd_string (id INTEGER PRIMARY KEY, string TEXT);
            CREATE TABLE rocpd_info_kernel (
                id INTEGER PRIMARY KEY, name_id INTEGER,
                vgpr_count INTEGER, accum_vgpr_count INTEGER, group_segment_size INTEGER
            );
            CREATE TABLE rocpd_kernel_dispatch (
                id INTEGER PRIMARY KEY, kernel_id INTEGER,
                start INTEGER, end INTEGER
            );
            CREATE TABLE rocpd_memory_copy (
                id INTEGER PRIMARY KEY, start INTEGER, end INTEGER
            );
            CREATE TABLE rocpd_region (
                id INTEGER PRIMARY KEY, name_id INTEGER,
                start INTEGER, end INTEGER
            );
            CREATE TABLE rocpd_info_pmc (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE rocpd_pmc_event (
                event_id INTEGER, pmc_id INTEGER, value REAL
            );
            """
        )
        conn.executemany(
            "INSERT INTO rocpd_string VALUES (?, ?)",
            [(1, "active_gemm_mfma"), (2, "kdft_m7_kernel"), (3, "stage_sigma")],
        )
        conn.executemany(
            "INSERT INTO rocpd_info_kernel VALUES (?, ?, ?, ?, ?)",
            [(10, 1, 96, 64, 32768), (20, 2, 80, 0, 16384)],
        )
        # Wall span: [0, 2000] ns via ROCTX region stage_sigma.
        # Kernel 1: [0, 1000] ns (dur = 1000 ns = 1e-6 s)
        # Kernel 2: [500, 1500] ns (overlaps [500, 1000] -> exact union = 1500 ns = 75.0% of 2000 ns!)
        conn.executemany(
            "INSERT INTO rocpd_kernel_dispatch VALUES (?, ?, ?, ?)",
            [(100, 10, 0, 1000), (101, 20, 500, 1500)],
        )
        # DMA copy: [1600, 1800] ns (200 ns = 10.0% of 2000 ns)
        conn.execute("INSERT INTO rocpd_memory_copy VALUES (1, 1600, 1800)")
        conn.execute("INSERT INTO rocpd_region VALUES (1, 3, 0, 2000)")

        pmcs = [
            (1, "SQ_INSTS_VALU_MFMA_MOPS_F64"),
            (2, "SQ_INSTS_VALU_ADD_F64"),
            (3, "SQ_INSTS_VALU_MUL_F64"),
            (4, "SQ_INSTS_VALU_FMA_F64"),
            (5, "FETCH_SIZE"),
            (6, "WRITE_SIZE"),
            (7, "TCC_HIT"),
            (8, "TCC_MISS"),
        ]
        conn.executemany("INSERT INTO rocpd_info_pmc VALUES (?, ?)", pmcs)
        # Dispatch 100 (active_gemm_mfma, dur=1000 ns = 1e-6 s):
        #   MFMA_MOPS = 50_000 -> 512 * 50_000 = 25.6e6 FLOPs -> 25.6 TF/s
        #   VALU: ADD=1000, MUL=1000, FMA=4000 -> 64 * 10000 = 0.64e6 FLOPs -> 0.64 TF/s
        #   FETCH=600, WRITE=400 -> 1000 * 1024 B = 1,024,000 B -> 1024.0 GB/s
        #   TCC_HIT=900, TCC_MISS=100 -> 90.0% L2 hit
        conn.executemany(
            "INSERT INTO rocpd_pmc_event VALUES (?, ?, ?)",
            [
                (100, 1, 50000.0),
                (100, 2, 1000.0),
                (100, 3, 1000.0),
                (100, 4, 4000.0),
                (100, 5, 600.0),
                (100, 6, 400.0),
                (100, 7, 900.0),
                (100, 8, 100.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    rep = an.analyze_sqlite(db_path)
    tl = rep["timeline"]
    assert tl["wall_ns"] == 2000
    assert tl["gpu_busy_ns"] == 1500
    assert tl["gpu_busy_pct"] == pytest.approx(75.0)
    assert tl["dma_ns"] == 200
    assert tl["dma_pct"] == pytest.approx(10.0)
    assert tl["gpu_or_dma_busy_pct"] == pytest.approx(85.0)

    by_k = {k["name"]: k for k in rep["kernels"]}
    gemm = by_k["active_gemm_mfma"]
    assert gemm["mfma_fp64_tflops"] == pytest.approx(25.6)
    assert gemm["mfma_peak_pct"] == pytest.approx(100.0 * 25.6 / 47.9)
    assert gemm["valu_fp64_tflops"] == pytest.approx(0.64)
    assert gemm["valu_peak_pct"] == pytest.approx(100.0 * 0.64 / 23.9)
    assert gemm["hbm_total_gb_s"] == pytest.approx(1024.0)
    assert gemm["hbm_peak_pct"] == pytest.approx(100.0 * 1024.0 / 1638.4)
    assert gemm["l2_hit_pct"] == pytest.approx(90.0)
    assert gemm["resources"]["vgpr"] == 96

    assert len(rep["roctx_stages"]) == 1
    st = rep["roctx_stages"][0]
    assert st["stage"] == "stage_sigma"
    assert st["gpu_busy_pct"] == pytest.approx(75.0)
    assert st["dma_pct"] == pytest.approx(10.0)
    md = an.render_markdown(rep)
    assert "active_gemm_mfma" in md and "stage_sigma" in md

    # (c) CSV wide counter ingestion check
    csv_path = tmp_path / "counters.csv"
    csv_path.write_text(
        "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp,SQ_INSTS_VALU_MFMA_MOPS_F64,FETCH_SIZE,WRITE_SIZE\n"
        "csv_gemm,1,0,1000,100000,500,500\n",
        encoding="utf-8",
    )
    rep_csv = an.analyze_csv(csv_path)
    k_csv = rep_csv["kernels"][0]
    assert k_csv["name"] == "csv_gemm"
    assert k_csv["mfma_fp64_tflops"] == pytest.approx(51.2)
    assert k_csv["hbm_total_gb_s"] == pytest.approx(1024.0)


def test_rocprof_analyze_multipass_duration_event_id_and_db_csv_dedup(tmp_path):
    """Critic-1 P0 regression: 3-pass PMC attribution uses per-counter pass dur_ns (not 3x total),
    joins via event_id when distinct from dispatch id, and deduplicates overlapping --db + --csv."""
    an = _load_tool("rocprof_analyze")
    db_path = tmp_path / "multipass.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE rocpd_string (id INTEGER PRIMARY KEY, string TEXT);
            CREATE TABLE rocpd_info_kernel (id INTEGER PRIMARY KEY, name_id INTEGER);
            CREATE TABLE rocpd_kernel_dispatch (
                id INTEGER PRIMARY KEY, event_id INTEGER, kernel_id INTEGER,
                start INTEGER, end INTEGER
            );
            CREATE TABLE rocpd_info_pmc (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE rocpd_pmc_event (
                event_id INTEGER, pmc_id INTEGER, value REAL
            );
            """
        )
        conn.execute("INSERT INTO rocpd_string VALUES (1, 'mp_gemm')")
        conn.execute("INSERT INTO rocpd_info_kernel VALUES (10, 1)")
        # 3 passes of 1000 ns each; event_id is deliberately distinct from dispatch id!
        conn.executemany(
            "INSERT INTO rocpd_kernel_dispatch VALUES (?, ?, ?, ?, ?)",
            [
                (1, 9001, 10, 0, 1000),      # pass 1: MFMA counter collected
                (2, 9002, 10, 2000, 3000),   # pass 2: HBM counters collected
                (3, 9003, 10, 4000, 5000),   # pass 3: L2 counters collected
            ],
        )
        conn.executemany(
            "INSERT INTO rocpd_info_pmc VALUES (?, ?)",
            [
                (1, "SQ_INSTS_VALU_MFMA_MOPS_F64"),
                (2, "FETCH_SIZE"),
                (3, "WRITE_SIZE"),
                (4, "TCC_HIT"),
                (5, "TCC_MISS"),
            ],
        )
        # Each pass measures ONLY its own PMC group over 1000 ns (1e-6 s):
        #   pass 1: MFMA=50_000 -> 25.6 TF/s (NOT 25.6/3 = 8.53 TF/s!)
        #   pass 2: FETCH=600, WRITE=400 -> 1024.0 GB/s (NOT 1024/3 = 341.3 GB/s!)
        #   pass 3: TCC_HIT=800, TCC_MISS=200 -> 80.0% L2 hit
        conn.executemany(
            "INSERT INTO rocpd_pmc_event VALUES (?, ?, ?)",
            [
                (9001, 1, 50000.0),
                (9002, 2, 600.0),
                (9002, 3, 400.0),
                (9003, 4, 800.0),
                (9003, 5, 200.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    rep = an.analyze_sqlite(db_path)
    k = rep["kernels"][0]
    assert k["name"] == "mp_gemm"
    assert k["calls"] == 3
    assert k["mfma_fp64_tflops"] == pytest.approx(25.6)
    assert k["hbm_total_gb_s"] == pytest.approx(1024.0)
    assert k["l2_hit_pct"] == pytest.approx(80.0)

    # Combined --db + --csv with duplicate MFMA + novel VALU column must NOT double-count MFMA!
    csv_path = tmp_path / "extra.csv"
    csv_path.write_text(
        "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp,"
        "SQ_INSTS_VALU_MFMA_MOPS_F64,SQ_INSTS_VALU_ADD_F64\n"
        "mp_gemm,1,0,1000,50000,10000\n",
        encoding="utf-8",
    )
    rep_both = an.analyze_inputs(db_paths=(db_path,), csv_paths=(csv_path,))
    kb = rep_both["kernels"][0]
    assert kb["mfma_fp64_tflops"] == pytest.approx(25.6)  # NOT 51.2!
    assert kb["valu_fp64_tflops"] == pytest.approx(0.64)  # Novel CSV counter ingested!
    # Round-2 Critic P1: --db + --csv must NOT double wall_ns or halve gpu_busy_pct!
    assert rep_both["timeline"]["wall_ns"] == rep["timeline"]["wall_ns"]
    assert rep_both["timeline"]["gpu_busy_pct"] == pytest.approx(rep["timeline"]["gpu_busy_pct"])

    # Multi-pass CSV-only analysis (--csv pass1.csv --csv pass2.csv) ingests BOTH passes!
    csv_p1 = tmp_path / "p1.csv"
    csv_p2 = tmp_path / "p2.csv"
    csv_p1.write_text(
        "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp,SQ_INSTS_VALU_MFMA_MOPS_F64\n"
        "csv_mp,1,0,1000,50000\n",
        encoding="utf-8",
    )
    csv_p2.write_text(
        "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp,FETCH_SIZE,WRITE_SIZE\n"
        "csv_mp,2,2000,3000,600,400\n",
        encoding="utf-8",
    )
    rep_mp_csv = an.analyze_inputs(csv_paths=(csv_p1, csv_p2))
    k_mp = rep_mp_csv["kernels"][0]
    assert k_mp["calls"] == 2
    assert rep_mp_csv["timeline"]["wall_ns"] == 2000
    assert rep_mp_csv["timeline"]["gpu_busy_pct"] == pytest.approx(100.0)
    assert k_mp["mfma_fp64_tflops"] == pytest.approx(25.6)
    assert k_mp["hbm_total_gb_s"] == pytest.approx(1024.0)


# ---------------------------------------------------------------------------
# 6. roctx_driver.py non-LIFO TimingSection hooks & P=1 gate
# ---------------------------------------------------------------------------


def test_roctx_driver_hooks_and_p1_gate(monkeypatch):
    drv = _load_tool("roctx_driver")

    calls: list[tuple[str, object]] = []
    next_id = [100]

    class _FakeRoctx:
        def roctxRangeStartA(self, name_b: bytes) -> int:
            next_id[0] += 1
            calls.append(("start", name_b.decode("utf-8"), next_id[0]))
            return next_id[0]

        def roctxRangeStop(self, rid: int) -> int:
            calls.append(("stop", rid))
            return 0

    class _FakeSection:
        __slots__ = ("node", "label")

        def __init__(self, name: str):
            self.node = SimpleNamespace(name=name)
            self.label = None

        def _display_name(self) -> str:
            return self.label or self.node.name

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_timing_mod = SimpleNamespace(TimingSection=_FakeSection)
    tracer = drv.RoctxTracer(lib=_FakeRoctx(), prefix="lx:")
    restore = drv.install_timing_hooks(tracer, timing_mod=fake_timing_mod)
    try:
        with _FakeSection("outer"):
            with _FakeSection("inner"):
                pass
    finally:
        restore()

    assert calls == [
        ("start", "lx:outer", 101),
        ("start", "lx:inner", 102),
        ("stop", 102),
        ("stop", 101),
    ]

    # Multi-rank launch must refuse with GATE roctx-p1 (rc=2).
    monkeypatch.setenv("SLURM_NTASKS", "4")
    assert drv.main(["gw_jax"]) == 2


# ---------------------------------------------------------------------------
# 7. Frontier shell script syntax, zero `find`, zero bare JAX_PLATFORMS=rocm,
#    and valid site.toml
# ---------------------------------------------------------------------------


def test_frontier_scripts_syntax_hygiene_and_site_toml():
    frontier_dir = REPO_ROOT / "config" / "frontier"
    scripts = sorted(frontier_dir.glob("*.sh")) + [REPO_ROOT / "src" / "ffi" / "cpp" / "select_gpu.sh"]
    assert len(scripts) >= 10

    find_cmd_re = re.compile(r"(?:^|[;|&(`]\s*)find\s")
    bare_rocm_re = re.compile(r"JAX_PLATFORMS=rocm(?:\s|$|['\"])")

    for sh in scripts:
        proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n failed on {sh}: {proc.stderr}"
        text = sh.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            code = line.split("#", 1)[0]
            assert not find_cmd_re.search(code), f"forbidden `find` command in {sh}:{lineno}: {line}"
            assert not bare_rocm_re.search(code), f"forbidden bare JAX_PLATFORMS=rocm in {sh}:{lineno}: {line}"

    # Verify new CPU-MPI & sbcast scripts exist and sbcast --dry-run succeeds.
    for req in ("cpu_mpi_config.sh", "build_mpiwrapper.sh", "cpu_mpi_env.sh", "sbcast_stage_frontier.sh"):
        assert (frontier_dir / req).is_file(), f"missing {req}"
    subprocess.check_call(
        ["bash", str(frontier_dir / "sbcast_stage_frontier.sh"), "--pack", "--dry-run"],
        stdout=subprocess.DEVNULL,
    )
    subprocess.check_call(
        ["bash", str(frontier_dir / "sbcast_stage_frontier.sh"), "--stage", "--dry-run"],
        stdout=subprocess.DEVNULL,
    )

    # Verify site.toml parses cleanly and preserves NCCL_NET_PLUGIN + 512-node CXI keys.
    site_doc = tomllib.loads((frontier_dir / "site.toml").read_text(encoding="utf-8"))
    rccl_env = site_doc["rccl"]["env"]
    assert rccl_env["NCCL_NET_PLUGIN"] == "/sw/frontier/rccl-plugins/aws-ofi-nccl/1.19.2/rocm/7.14.1/lib/librccl-net.so"
    assert rccl_env["FI_CXI_OFLOW_BUF_COUNT"] == "6"
    assert rccl_env["FI_CXI_REQ_BUF_SIZE"] == "12582912"
    assert rccl_env["FI_CXI_REQ_BUF_MIN_POSTED"] == "10"
    assert rccl_env["NCCL_LAUNCH_ORDER_IMPLICIT"] == "1"
    assert rccl_env["NCCL_LAUNCH_MODE"] == "GROUP"
    assert "/ccs/home" in site_doc["filesystems"]["compute_dvs_roots"]

    # Verify rocm_env.sh defaults SLURM_NETWORK=disable_rdzv_get outside a numeric step
    # and preserves explicit caller overrides (including empty string).
    rocm_env = frontier_dir / "rocm_env.sh"
    out_def = subprocess.check_output(
        ["bash", "-euo", "pipefail", "-c",
         f'unset SLURM_NETWORK SLURM_STEP_ID SLURM_STEPID; source "{rocm_env}" >/dev/null 2>&1; printf "%s" "${{SLURM_NETWORK:-UNSET}}"'],
        text=True,
    )
    assert out_def == "disable_rdzv_get"
    out_empty = subprocess.check_output(
        ["bash", "-euo", "pipefail", "-c",
         f'export SLURM_NETWORK=""; unset SLURM_STEP_ID SLURM_STEPID; source "{rocm_env}" >/dev/null 2>&1; printf "%s" "${{SLURM_NETWORK-UNSET}}"'],
        text=True,
    )
    assert out_empty == ""
    out_step = subprocess.check_output(
        ["bash", "-euo", "pipefail", "-c",
         f'unset SLURM_NETWORK; export SLURM_STEP_ID=3; source "{rocm_env}" >/dev/null 2>&1; printf "%s" "${{SLURM_NETWORK-UNSET}}"'],
        text=True,
    )
    assert out_step == "UNSET"


def test_w46_aqlprofile_sibling_shim_roctx_loader_and_multipass_yaml(tmp_path, monkeypatch):
    """Verify live Frontier profiler fixes:
    1. rocm_env.sh, select_gpu.sh, and launch_env.ensure_rocr_shim all materialize
       unversioned libhsa-amd-aqlprofile64.so -> .so.1 alongside libhsa-runtime64.so
       so rocprofv3 --pmc resolves kAqlProfileLib from ROCm wheels.
    2. roctx_driver.py searches librocprofiler-sdk-roctx.so.1 first and discovers
       ROCM_PATH/lib and _rocm_sdk_core/lib.
    3. rocprof_analyze.py emits YAML/JSON/TXT and ingests 1-level pass_*/*.db + regions view.
    """
    from runtime import launch_env

    # 1. Fake ROCm wheel with sibling libhsa-amd-aqlprofile64.so.1
    sp = tmp_path / "sp"
    core_lib = sp / "_rocm_sdk_core" / "lib"
    core_lib.mkdir(parents=True)
    fake_hsa = core_lib / "libhsa-runtime64.so.1"
    fake_aql = core_lib / "libhsa-amd-aqlprofile64.so.1"
    fake_hsa.write_bytes(b"ELF_HSA")
    fake_aql.write_bytes(b"ELF_AQL")
    (sp / "_rocm_sdk_core" / "__init__.py").write_text("", encoding="utf-8")

    shim_dir = tmp_path / "rocr_shim"
    rocm_env = REPO_ROOT / "config" / "frontier" / "rocm_env.sh"
    out = subprocess.check_output(
        [
            "bash", "-euo", "pipefail", "-c",
            f'source "{rocm_env}" && printf "%s\\n" "$LORRAX_ROCR_SHIM"',
        ],
        env={
            "PATH": f"{os.path.dirname(sys.executable)}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "PYTHONPATH": str(sp),
            "LORRAX_ROCR_SHIM_DIR": str(shim_dir),
            "USER": "w46aql",
            "HOME": str(tmp_path / "home"),
        },
        text=True,
    ).strip()
    link_path = Path(out.split("=", 1)[0])
    aql_link = link_path.parent / "libhsa-amd-aqlprofile64.so"
    assert link_path.is_symlink() and os.readlink(link_path) == str(fake_hsa)
    assert aql_link.is_symlink() and os.readlink(aql_link) == str(fake_aql)

    # Same sibling check in launch_env.ensure_rocr_shim & select_gpu.sh
    shim2 = tmp_path / "shim_py" / "libhsa-runtime64.so"
    assert launch_env.ensure_rocr_shim(f"{shim2}={fake_hsa}") is True
    assert os.readlink(shim2.parent / "libhsa-amd-aqlprofile64.so") == str(fake_aql)

    shim3 = tmp_path / "shim_sel" / "libhsa-runtime64.so"
    select_gpu = REPO_ROOT / "src" / "ffi" / "cpp" / "select_gpu.sh"
    subprocess.check_call(
        ["bash", str(select_gpu), "true"],
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "OMP_NUM_THREADS": "1",
            "SLURM_LOCALID": "0",
            "LORRAX_ROCR_SHIM": f"{shim3}={fake_hsa}",
        },
    )
    assert os.readlink(shim3.parent / "libhsa-amd-aqlprofile64.so") == str(fake_aql)

    # 2. roctx_driver.py searches .so.1 first and includes ROCM_PATH/lib
    drv = _load_tool("roctx_driver")
    assert drv._ROCTX_CANDIDATES[0] == "librocprofiler-sdk-roctx.so.1"
    fake_rocm = tmp_path / "opt_rocm"
    (fake_rocm / "lib").mkdir(parents=True)
    monkeypatch.setenv("ROCM_PATH", str(fake_rocm))
    tracer = drv.RoctxTracer(lib=SimpleNamespace(roctxRangeStartA=lambda b: 1, roctxRangeStop=lambda i: 0))
    assert (fake_rocm / "lib") in tracer._candidate_search_dirs()

    # 3. rocprof_analyze.py emits YAML/JSON/TXT and ingests 1-level pass_*/*.db + regions view
    ana = _load_tool("rocprof_analyze")
    yml = ana.emit_pmc_input(tmp_path / "pmc.yaml")
    js = ana.emit_pmc_input(tmp_path / "pmc.json")
    assert "jobs:" in yml.read_text(encoding="utf-8") and "SQ_INSTS_VALU_MFMA_MOPS_F64" in yml.read_text(encoding="utf-8")
    assert len(json.loads(js.read_text(encoding="utf-8"))["jobs"]) == 3

    mp_root = tmp_path / "mp_out"
    p1 = mp_root / "pass_1"
    p2 = mp_root / "pass_2"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)
    for idx, (pdir, cname, cval) in enumerate([(p1, "SQ_INSTS_VALU_MFMA_MOPS_F64", 1_000_000.0), (p2, "FETCH_SIZE", 1024.0)], 1):
        db = pdir / f"p{idx}_results.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE rocpd_info_kernel (id INT, name TEXT)")
        conn.execute("CREATE TABLE rocpd_kernel_dispatch (id INT, event_id INT, kernel_id INT, start INT, end INT)")
        conn.execute("CREATE TABLE rocpd_info_pmc (id INT, name TEXT)")
        conn.execute("CREATE TABLE rocpd_pmc_event (id INT, event_id INT, pmc_id INT, value REAL)")
        conn.execute("CREATE TABLE regions (id INT, name TEXT, start INT, end INT, extdata TEXT)")
        conn.execute("INSERT INTO rocpd_info_kernel VALUES (1, 'k_mfma')")
        conn.execute("INSERT INTO rocpd_kernel_dispatch VALUES (1, 10, 1, 1000, 1001000)")
        conn.execute("INSERT INTO rocpd_info_pmc VALUES (1, ?)", (cname,))
        conn.execute("INSERT INTO rocpd_pmc_event VALUES (1, 10, 1, ?)", (cval,))
        if idx == 1:
            conn.execute(
                "INSERT INTO regions VALUES (1, 'roctxProcessRangeA', 500, 1002000, ?)",
                (json.dumps({"message": "lorrax:bse_diag"}),),
            )
        conn.commit()
        conn.close()
    rep = ana.analyze_inputs(db_paths=[mp_root])
    assert rep["timeline"]["roctx_region_count"] == 1
    assert rep["roctx_stages"][0]["stage"] == "lorrax:bse_diag"
    k0 = rep["kernels"][0]
    assert k0["name"] == "k_mfma"
    assert k0["mfma_fp64_tflops"] is not None and k0["hbm_total_gb_s"] is not None
