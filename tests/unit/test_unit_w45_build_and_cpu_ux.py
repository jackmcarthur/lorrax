"""Pure-stdlib unit & contract tests for Wave 45-D build UX, single-node P=1 mode,
Frontier $HOME-safe defaults, dead ScaLAPACK cleanup, and CPU compute-node gate.

Zero JAX or NumPy imports — safe and fast on 8 GB WSL / login nodes.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CMAKE_PATH = ROOT / "src" / "ffi" / "cpp" / "CMakeLists.txt"
SOLVE_LU_PATH = ROOT / "src" / "ffi" / "cpp" / "scalapack" / "solve_lu_ffi.cc"
GETRF_GETRS_PATH = ROOT / "src" / "ffi" / "cpp" / "scalapack" / "getrf_getrs_ffi.cc"
BUILD_FFI_SH = ROOT / "scripts" / "build_ffi.sh"
BUILD_ELPA_SH = ROOT / "config" / "frontier" / "build_elpa_hip.sh"
SETUP_VENV_SH = ROOT / "config" / "frontier" / "setup_venv.sh"
LOCAL_DIR = ROOT / "config" / "local"
CPU_GATE_PATH = ROOT / "tests" / "gates" / "test_cpu_scalapack_and_lg_gate.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. CMakeLists.txt options, W45-B coordination, dead cleanup, auto-discovery
# ---------------------------------------------------------------------------


def test_cmake_options_and_defaults():
    cmake = _read(CMAKE_PATH)
    # Single-node P=1 option (default ON)
    assert re.search(
        r'option\s*\(\s*LORRAX_FFI_MPI\s+"[^"]*"\s+ON\s*\)', cmake, re.S
    ), "LORRAX_FFI_MPI option defaulting to ON missing from CMakeLists.txt"
    # Optional ELPA-less ROCm bring-up (default ON)
    assert re.search(
        r'option\s*\(\s*LORRAX_ROCM_HAVE_ELPA\s+"[^"]*"\s+ON\s*\)', cmake, re.S
    ), "LORRAX_ROCM_HAVE_ELPA option defaulting to ON missing from CMakeLists.txt"
    # CAL defaults to OFF (cuSOLVERMp 0.9.1 is NCCL-only)
    assert re.search(
        r'option\s*\(\s*LORRAX_FFI_HAVE_CAL\s+"[^"]*"\s+OFF\s*\)', cmake, re.S
    ), "LORRAX_FFI_HAVE_CAL must default to OFF"
    assert not re.search(
        r'option\s*\(\s*LORRAX_FFI_HAVE_CAL\s+"[^"]*"\s+ON\s*\)', cmake, re.S
    ), "LORRAX_FFI_HAVE_CAL must not default to ON"


def test_cmake_w45b_coordination_and_dead_scalapack_cleanup():
    cmake = _read(CMAKE_PATH)
    # W45-B coordination: active_eigh.cc removed, rocblas link decoupled, ELPA OpenMP macro passed
    assert "active_eigh.cc" not in cmake, "Deleted active_eigh.cc still referenced in CMakeLists.txt"
    assert "find_package(rocblas" not in cmake, "Link-time find_package(rocblas) must be removed"
    assert "roc::rocblas" not in cmake, "Link-time roc::rocblas must be removed"
    assert "LORRAX_ELPA_HAS_OPENMP=" in cmake, "LORRAX_ELPA_HAS_OPENMP compile definition missing"
    assert "elpa_openmp" in cmake, "ELPA OpenMP library detection missing"

    # Dead ScaLAPACK cleanup
    assert "getrf_getrs_ffi.cc" not in cmake, "Deleted getrf_getrs_ffi.cc still in CMakeLists.txt"
    assert not GETRF_GETRS_PATH.exists(), "src/ffi/cpp/scalapack/getrf_getrs_ffi.cc must be deleted"

    solve_lu = _read(SOLVE_LU_PATH)
    assert "ScalapackBatchedSolveLuFactorsHostFfi" in solve_lu
    assert "ScalapackBatchedSolveLuHostFfi" not in solve_lu


def test_cmake_pip_cuda_and_host_fallbacks():
    cmake = _read(CMAKE_PATH)
    # Pip CUDA 12 / 13 wheel auto-discovery
    for token in ("nvidia", "cu13", "cuda_runtime", "cublas", "cufft", "cusolver", "nccl", "nvrtc", "CUDAToolkit_ROOT"):
        assert token in cmake, f"Expected pip CUDA auto-discovery token {token!r} in CMakeLists.txt"
    # Netlib ScaLAPACK + OpenBLAS + FFTW3 fallbacks on host leg
    for token in ("scalapack-openmpi", "openblas", "libfftw3.so.3"):
        assert token in cmake, f"Expected host fallback token {token!r} in CMakeLists.txt"


# ---------------------------------------------------------------------------
# 2. Portable scripts/build_ffi.sh & canonical config/local/ scripts
# ---------------------------------------------------------------------------


def test_portable_build_ffi_script_syntax_and_help():
    assert BUILD_FFI_SH.is_file(), "scripts/build_ffi.sh missing"
    mode = BUILD_FFI_SH.stat().st_mode
    assert mode & stat.S_IXUSR, "scripts/build_ffi.sh must be executable"

    res_n = subprocess.run(["bash", "-n", str(BUILD_FFI_SH)], capture_output=True, text=True)
    assert res_n.returncode == 0, f"bash -n failed: {res_n.stderr}"

    res_h = subprocess.run(["bash", str(BUILD_FFI_SH), "--help"], capture_output=True, text=True)
    assert res_h.returncode == 0, f"--help failed: {res_h.stderr}"
    for flag in ("--leg", "--mpi", "--elpa", "--jobs", "--clean"):
        assert flag in res_h.stdout, f"{flag} missing from build_ffi.sh --help"

    text = _read(BUILD_FFI_SH)
    assert "build_host" in text and "build_rocm" in text and 'BUILD_DIR="$CPP_SRC/build"' in text


def test_config_local_canonical_paths_fftw_and_mpi_off():
    for sh in sorted(LOCAL_DIR.glob("*.sh")):
        res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed on {sh.name}: {res.stderr}"
        txt = _read(sh)
        assert "build_local" not in txt, f"stale build_local in {sh.name}"
        assert "build_host_local" not in txt, f"stale build_host_local in {sh.name}"

    readme = _read(LOCAL_DIR / "README.md")
    assert "build_local" not in readme and "build_host_local" not in readme
    assert "libfftw3-dev" in readme
    assert "--mpi off" in readme

    stack = _read(LOCAL_DIR / "stack.sh")
    assert "src/ffi/cpp/build\"" in stack or "src/ffi/cpp/build}" in stack
    assert "src/ffi/cpp/build_host" in stack

    for name in ("setup_env.sh", "build_ffi.sh", "build_ffi_host.sh"):
        txt = _read(LOCAL_DIR / name)
        assert "--mpi" in txt, f"config/local/{name} must support --mpi off"
    assert "libfftw3-dev" in _read(LOCAL_DIR / "setup_env.sh")
    assert "libfftw3-dev" in _read(LOCAL_DIR / "build_ffi_host.sh")


# ---------------------------------------------------------------------------
# 3. Frontier $HOME-safe defaults & config/frontier/setup_venv.sh
# ---------------------------------------------------------------------------


def test_frontier_setup_venv_script():
    assert SETUP_VENV_SH.is_file(), "config/frontier/setup_venv.sh missing"
    assert SETUP_VENV_SH.stat().st_mode & stat.S_IXUSR, "setup_venv.sh must be executable"

    res_n = subprocess.run(["bash", "-n", str(SETUP_VENV_SH)], capture_output=True, text=True)
    assert res_n.returncode == 0, f"bash -n failed: {res_n.stderr}"

    res_h = subprocess.run(["bash", str(SETUP_VENV_SH), "--help"], capture_output=True, text=True)
    assert res_h.returncode == 0, f"--help failed: {res_h.stderr}"
    assert "LORRAX_VENV_DIR" in res_h.stdout

    txt = _read(SETUP_VENV_SH)
    assert "constraints.txt" in txt
    assert "MEMBERWORK" in txt and "SCRATCH" in txt
    assert "jax_rocm7_plugin" in txt and "jax_rocm7_pjrt" in txt


def test_frontier_build_elpa_hip_non_home_default_and_portability(tmp_path: Path):
    res_n = subprocess.run(["bash", "-n", str(BUILD_ELPA_SH)], capture_output=True, text=True)
    assert res_n.returncode == 0, f"bash -n failed: {res_n.stderr}"

    txt = _read(BUILD_ELPA_SH)
    assert '$HOME/software/elpa_builds' not in txt, "Must not default ELPA root to NFS $HOME"
    assert "-march=znver3" not in txt, "Must not hardcode -march=znver3"
    assert "LORRAX_ELPA_ARCH_FLAGS" in txt and "-march=native" in txt
    assert "mpicc" in txt and "mpicxx" in txt and "mpif90" in txt

    # With neither LORRAX_ELPA_ROOT, MEMBERWORK, SCRATCH, nor /lustre/orion, script must refuse
    # rather than silently filling NFS $HOME.
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(fake_home)}
    res_refuse = subprocess.run(
        ["bash", str(BUILD_ELPA_SH), "--print-prefix"],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res_refuse.returncode != 0, "Expected non-zero exit when only $HOME is available"
    assert "HOME" in res_refuse.stderr and "LORRAX_ELPA_ROOT" in res_refuse.stderr

    # With MEMBERWORK set (and a stub OpenBLAS prefix), --print-prefix resolves under MEMBERWORK
    fake_mw = tmp_path / "memberwork"
    fake_mw.mkdir()
    blas_dir = tmp_path / "openblas"
    (blas_dir / "lib").mkdir(parents=True)
    (blas_dir / "lib" / "libopenblas.so").write_bytes(b"stub")
    (blas_dir / "LORRAX_BUILD_FLAGS").write_text("v0.3.28 USE_THREAD=0 USE_LOCKING=1\n", encoding="utf-8")
    mw_env = {
        **clean_env,
        "MEMBERWORK": str(fake_mw),
        "SLURM_JOB_ACCOUNT": "mat280",
        "LORRAX_ROCM_BLAS_DIR": str(blas_dir),
    }
    res_mw = subprocess.run(
        ["bash", str(BUILD_ELPA_SH), "--print-prefix"],
        env=mw_env,
        capture_output=True,
        text=True,
    )
    assert res_mw.returncode == 0, f"--print-prefix failed: {res_mw.stderr}"
    prefix = res_mw.stdout.strip()
    assert prefix.startswith(str(fake_mw / "mat280" / "lorrax" / "elpa_builds" / "elpa-"))
    assert str(fake_home) not in prefix


# ---------------------------------------------------------------------------
# 4. CPU compute-node gate importability & contract
# ---------------------------------------------------------------------------


def test_cpu_scalapack_and_lg_gate_importable_without_jax_init():
    assert CPU_GATE_PATH.is_file(), "tests/gates/test_cpu_scalapack_and_lg_gate.py missing"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    mod = importlib.import_module("tests.gates.test_cpu_scalapack_and_lg_gate")
    assert set(mod.REQUIRED_HOST_TARGETS) == {
        "lorrax_scalapack_eigh",
        "lorrax_scalapack_batched_solve_lu_factors",
        "lorrax_lg_project",
    }
    assert mod.TOL_EIGH <= 1e-12
    assert mod.TOL_SOLVE_LU <= 1e-11
    assert mod.TOL_LG_PROJECT <= 1e-13
    assert callable(mod.verify_host_targets)
    assert callable(mod.gate_cases)
    assert callable(mod.main)
    assert callable(mod._lg_project_reference)


# ---------------------------------------------------------------------------
# 5. Install docs alignment
# ---------------------------------------------------------------------------


def test_install_docs_aligned_with_w45d_changes():
    idx = _read(ROOT / "docs" / "installation" / "index.md")
    ffi = _read(ROOT / "docs" / "installation" / "ffi-build.md")
    frt = _read(ROOT / "docs" / "installation" / "frontier.md")
    readme = _read(ROOT / "README.md")

    for name, doc in (("index.md", idx), ("ffi-build.md", ffi), ("README.md", readme)):
        assert "scripts/build_ffi.sh" in doc, f"scripts/build_ffi.sh missing from {name}"
        assert "build_local" not in doc, f"stale build_local in {name}"
        assert "build_host_local" not in doc, f"stale build_host_local in {name}"

    assert "LORRAX_FFI_MPI" in ffi and "LORRAX_ROCM_HAVE_ELPA" in ffi
    assert "config/frontier/setup_venv.sh" in frt
    assert "LORRAX_ELPA_ROOT" in frt
    assert "--private-lib /path/to/recorded/libelpa.so.19" in frt
    assert "$HOME/software/elpa_builds" not in frt
