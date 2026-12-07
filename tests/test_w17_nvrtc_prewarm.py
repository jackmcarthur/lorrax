"""Wave 17 Lane 1 tests: headerless m1reg pow2 FFT, shared rtc::PrewarmPool,
variant-exact GW/Fourier-plan prewarming, and fast ctypes toolchain probe.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

REPO = Path(__file__).resolve().parents[1]
CPP_DIR = REPO / "src" / "ffi" / "cpp"
COMMON_DIR = CPP_DIR / "common"
CUFFT_DIR = CPP_DIR / "cufft"


def _find_ptxas() -> str | None:
    p = shutil.which("ptxas")
    if p:
        return p
    for base in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if base:
            cand = Path(base) / "bin" / "ptxas"
            if cand.exists():
                return str(cand)
    return None


def _load_nvrtc() -> ctypes.CDLL | None:
    cands = []
    if os.environ.get("CUDA_HOME"):
        cands.append(str(Path(os.environ["CUDA_HOME"]) / "lib64" / "libnvrtc.so"))
    cands.extend(["/usr/local/cuda/lib64/libnvrtc.so", "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"])
    for cand in cands:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


def _nvrtc_compile_to_ptx(src: str, name: str, opts: list[str],
                          headers: list[tuple[str, str]]) -> tuple[bytes, str] | None:
    nvrtc = _load_nvrtc()
    if nvrtc is None:
        return None
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    h_srcs = (ctypes.c_char_p * len(headers))(*[h[1].encode() for h in headers]) if headers else None
    h_names = (ctypes.c_char_p * len(headers))(*[h[0].encode() for h in headers]) if headers else None
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), name.encode(),
                                    len(headers), h_srcs, h_names) == 0
    opt_arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr)
    log = ""
    sz = ctypes.c_size_t()
    if nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz)) == 0 and sz.value > 1:
        buf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace").strip()
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        pytest.fail(f"NVRTC failed on {name}:\n{log}")
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.raw[:-1], log


# ---------------------------------------------------------------------------
# Task 1: Headerless m1reg pow2 radix-2/4/8 FFT parity, zero spills, & ROCm
# ---------------------------------------------------------------------------

def test_pow2_line_fft_exact_fp64_parity_and_rocm_clean():
    """kbox_stage.cuh pow2_line_fft<N, Dir> matches np.fft and dft::fft_pow2 to <1e-15."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    kbox = CUFFT_DIR / "kbox_stage.cuh"
    rng = np.random.default_rng(1701)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 1a. Build a small shared lib exposing pow2_line_fft & dft::fft_pow2 for N=1,2,4,8.
        cc_m1 = td / "pow2_m1.cc"
        cc_m1.write_text(f"""
#include <algorithm>
#define __CUDACC_RTC__ 1
#define __device__
#define __host__
#define __forceinline__ inline
struct dim3 {{ unsigned x, y, z; }};
static dim3 threadIdx{{0,0,0}}, blockDim{{1,1,1}}, blockIdx{{0,0,0}}, gridDim{{1,1,1}};
struct int2 {{ int x, y; }};
struct int4 {{ int x, y, z, w; }};
static inline void __syncthreads() {{}}
template <class T> static inline T __ldg(const T* p) {{ return *p; }}
template <class T> static inline T __shfl_sync(unsigned, T v, int) {{ return v; }}
template <class T> static inline T __shfl_xor_sync(unsigned, T v, int) {{ return v; }}
static inline unsigned __cvta_generic_to_shared(void*) {{ return 0; }}
using std::min;
#define LRX_M1_NO_CUFFTDX 1
#include "{kbox}"
struct C64 {{ double x, y; }};
extern "C" void run_pow2(int n, int fwd, int stride, double* buf) {{
    auto* p = reinterpret_cast<C64*>(buf);
    if (fwd) {{
        if (n == 1) lrx_kbox::line_fft<1, 800, lrx_kbox::fft_direction::forward>(p, stride);
        else if (n == 2) lrx_kbox::line_fft<2, 800, lrx_kbox::fft_direction::forward>(p, stride);
        else if (n == 4) lrx_kbox::line_fft<4, 800, lrx_kbox::fft_direction::forward>(p, stride);
        else if (n == 8) lrx_kbox::line_fft<8, 800, lrx_kbox::fft_direction::forward>(p, stride);
    }} else {{
        if (n == 1) lrx_kbox::line_fft<1, 800, lrx_kbox::fft_direction::inverse>(p, stride);
        else if (n == 2) lrx_kbox::line_fft<2, 800, lrx_kbox::fft_direction::inverse>(p, stride);
        else if (n == 4) lrx_kbox::line_fft<4, 800, lrx_kbox::fft_direction::inverse>(p, stride);
        else if (n == 8) lrx_kbox::line_fft<8, 800, lrx_kbox::fft_direction::inverse>(p, stride);
    }}
}}
""")
        so_m1 = td / "pow2_m1.so"
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function", "-Wno-unknown-pragmas", str(cc_m1), "-o", str(so_m1),
        ], check=True)

        # 1b. Compile ROCm LRX_KBOX_DIRECT_DFT=1 path with -Werror and compare against pow2_line_fft.
        cc_rocm = td / "pow2_rocm.cc"
        cc_rocm.write_text(f"""
#include <algorithm>
#include <cmath>
#define __HIPCC_RTC__ 1
#define __device__
#define __host__
#define __forceinline__ inline
struct dim3 {{ unsigned x, y, z; }};
static dim3 threadIdx{{0,0,0}}, blockDim{{1,1,1}}, blockIdx{{0,0,0}}, gridDim{{1,1,1}};
struct int2 {{ int x, y; }};
struct int4 {{ int x, y, z, w; }};
static inline void __syncthreads() {{}}
template <class T> static inline T __shfl(T v, int, int) {{ return v; }}
using std::min;
using std::fma;
#include "{kbox}"
struct C64 {{ double x, y; }};
extern "C" void run_dft(int n, int fwd, double* buf) {{
    auto* p = reinterpret_cast<C64*>(buf);
    if (fwd) {{
        if (n == 1) lrx_kbox::line_fft<1, 0, lrx_kbox::fft_direction::forward>(p, 1);
        else if (n == 2) lrx_kbox::line_fft<2, 0, lrx_kbox::fft_direction::forward>(p, 1);
        else if (n == 4) lrx_kbox::line_fft<4, 0, lrx_kbox::fft_direction::forward>(p, 1);
        else if (n == 8) lrx_kbox::line_fft<8, 0, lrx_kbox::fft_direction::forward>(p, 1);
    }} else {{
        if (n == 1) lrx_kbox::line_fft<1, 0, lrx_kbox::fft_direction::inverse>(p, 1);
        else if (n == 2) lrx_kbox::line_fft<2, 0, lrx_kbox::fft_direction::inverse>(p, 1);
        else if (n == 4) lrx_kbox::line_fft<4, 0, lrx_kbox::fft_direction::inverse>(p, 1);
        else if (n == 8) lrx_kbox::line_fft<8, 0, lrx_kbox::fft_direction::inverse>(p, 1);
    }}
}}
""")
        so_rocm = td / "pow2_rocm.so"
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function", "-Wno-unknown-pragmas", str(cc_rocm), "-o", str(so_rocm),
        ], check=True)

        lib_m1 = ctypes.CDLL(str(so_m1))
        lib_m1.run_pow2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib_rocm = ctypes.CDLL(str(so_rocm))
        lib_rocm.run_dft.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

        for n in (1, 2, 4, 8):
            for fwd in (1, 0):
                for stride in (1, 3):
                    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
                    ref = np.fft.fft(x) if fwd else (n * np.fft.ifft(x))
                    buf = np.zeros(n * stride, dtype=np.complex128)
                    buf[::stride] = x
                    lib_m1.run_pow2(n, fwd, stride, buf.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                    got = buf[::stride]
                    rel = float(np.linalg.norm(got - ref) / max(1.0, float(np.linalg.norm(ref))))
                    assert rel < 1e-15, f"N={n} fwd={fwd} stride={stride}: rel={rel}"
                    if stride == 1:
                        buf_d = x.copy()
                        lib_rocm.run_dft(n, fwd, buf_d.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                        np.testing.assert_allclose(got, buf_d, rtol=1e-15, atol=1e-15)


def test_headerless_m1reg_nvrtc_zero_spills_and_cache_key_guards():
    """m1reg compiles headerless (no <cufftdx.hpp>, no -I paths) with 0 spills / 0 stack frame on sm_80."""
    kconv_txt = (CUFFT_DIR / "kconv_mathdx_cuda_ffi.cc").read_text()
    kbox_txt = (CUFFT_DIR / "kbox_stage.cuh").read_text()
    abi_txt = (COMMON_DIR / "kconv_abi.h").read_text()

    # Source & cache-key invariants: LRX_M1_NO_CUFFTDX=1 keyed in defs, mathdx_toolchain & cutlass macro skipped.
    assert "#if !(LRX_MODE == 1 && LRX_M1_REG)\n#include <cufftdx.hpp>\n#include \"lrx_async_gather.cuh\"\n#endif" in kconv_txt
    assert 'defs.push_back("-DLRX_M1_NO_CUFFTDX=1");' in kconv_txt
    assert 'if (!m1_reg) defs.push_back("-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY");' in kconv_txt
    assert 'if (!m1_reg) rtc::mathdx_toolchain(root, cuda_inc, "cufftdx", &prog);' in kconv_txt
    assert "#if LRX_KBOX_DIRECT_DFT || defined(LRX_M1_NO_CUFFTDX)" in kbox_txt
    assert "#elif defined(LRX_M1_NO_CUFFTDX)" in kbox_txt
    assert "pow2_line_fft<N, Dir>(r + g);" in kbox_txt

    m = re.search(r'kSrc\s*=\s*R"([^(]*)\((.*?)\)\1"', kconv_txt, re.S)
    assert m is not None
    ksrc = m.group(2)

    headers = [("kconv_abi.h", abi_txt), ("kbox_stage.cuh", kbox_txt)]
    ptxas = _find_ptxas()
    for nx, ny, nz, ns, rb, thr, hwp, asplit, minb, eq_win, qsel, cc in [
        (4, 4, 4, 2, 4, 256, 1, 2, 4, 0, 1, 1),   # v=17
        (4, 4, 4, 2, 8, 256, 0, 2, 3, 1, 1, 1),   # v=19
        (8, 8, 1, 2, 4, 256, 1, 4, 3, 0, 1, 1),   # 8x8x1 ns=2 v=17
        (8, 8, 1, 1, 8, 128, 1, 1, 4, 0, 1, 1),   # 8x8x1 ns=1 v=17
        (2, 2, 2, 2, 16, 128, 1, 1, 8, 0, 1, 1),  # 2x2x2 ns=2 v=17
    ]:
        opts = [
            "--std=c++17", "--device-as-default-execution-space",
            "--gpu-architecture=compute_80",
            "-DLRX_MODE=1", f"-DLRX_NX={nx}", f"-DLRX_NY={ny}", f"-DLRX_NZ={nz}",
            f"-DLRX_NS={ns}", f"-DLRX_NSR={ns}", f"-DLRX_RB={rb}", "-DLRX_F32=0", "-DLRX_SM=800",
            "-DLRX_M1_STAGE=0", "-DLRX_M1_REG=1", "-DLRX_M1_NO_CUFFTDX=1",
            f"-DLRX_M1_THREADS={thr}", f"-DLRX_M1_HWP={hwp}", f"-DLRX_M1_ASPLIT={asplit}",
            f"-DLRX_PAIR_MINB={minb}",
        ]
        if cc:
            opts.append("-DLRX_CLOSE_CONJ=1")
        if eq_win:
            opts.append("-DLRX_EQ_WIN=1")
        if qsel:
            opts.append("-DLRX_QSEL=1")
        compiled = _nvrtc_compile_to_ptx(ksrc, f"m1reg_{nx}x{ny}x{nz}_ns{ns}.cu", opts, headers)
        if compiled is None:
            pytest.skip("libnvrtc.so not available")
        ptx, log = compiled
        assert log == "", f"unexpected NVRTC warning:\n{log}"
        if ptxas is not None:
            with tempfile.TemporaryDirectory() as td:
                pf = Path(td) / "k.ptx"
                cf = Path(td) / "k.cubin"
                pf.write_bytes(ptx)
                res = subprocess.run([ptxas, "-arch=sm_80", "-v", str(pf), "-o", str(cf)],
                                     capture_output=True, text=True, check=True)
                spills = [ln for ln in res.stderr.splitlines() if "spill stores" in ln]
                assert len(spills) == 1, res.stderr
                assert "0 bytes stack frame" in spills[0], spills[0]
                assert "0 bytes spill stores, 0 bytes spill loads" in spills[0], spills[0]


# ---------------------------------------------------------------------------
# Task 2: Shared rtc::PrewarmPool hoisted to rtc_build.{h,cc} (CUDA + ROCm)
# ---------------------------------------------------------------------------

def test_shared_prewarm_pool_hoisted_and_rocm_portable():
    """PrewarmPool lives in rtc_build.{h,cc} with 2 workers and compiles cleanly on ROCm."""
    rtc_h = (COMMON_DIR / "rtc_build.h").read_text()
    rtc_cc = (COMMON_DIR / "rtc_build.cc").read_text()
    kconv_cc = (CUFFT_DIR / "kconv_mathdx_cuda_ffi.cc").read_text()
    fplan_cc = (CUFFT_DIR / "fourier_plan_cuda_ffi.cc").read_text()

    assert "struct PrewarmTask" in rtc_h
    assert "void prewarm_enqueue(PrewarmTask task, bool urgent = false);" in rtc_h
    assert "void prewarm_drain();" in rtc_h
    assert "std::clamp(hw / 4u, 2u, 4u)" in rtc_cc
    assert "for (int i = 0; i < n_workers; ++i) workers_.emplace_back" in rtc_cc
    assert "class PrewarmPool" not in kconv_cc
    assert "rtc::prewarm_enqueue(" in kconv_cc
    assert "lorrax_ffi::rtc::prewarm_drain();" in kconv_cc
    assert "lorrax_ffi::rtc::prewarm_enqueue(" in fplan_cc

    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        hip = td / "hip"
        hip.mkdir()
        (hip / "hip_runtime_api.h").write_text(
            "#pragma once\n#define HIP_VERSION_MAJOR 6\n"
            "enum hipError_t { hipSuccess = 0 };\n"
            "typedef void* hipModule_t; typedef void* hipFunction_t; typedef void* hipStream_t;\n"
            "extern \"C\" {\n"
            "hipError_t hipModuleLoadData(hipModule_t*, const void*);\n"
            "hipError_t hipModuleGetFunction(hipFunction_t*, hipModule_t, const char*);\n"
            "hipError_t hipModuleLaunchKernel(hipFunction_t, unsigned, unsigned, unsigned, "
            "unsigned, unsigned, unsigned, unsigned, hipStream_t, void**, void**);\n"
            "const char* hipGetErrorName(hipError_t); const char* hipGetErrorString(hipError_t);\n}\n"
        )
        (hip / "hiprtc.h").write_text(
            "#pragma once\n#include <cstddef>\n"
            "enum hiprtcResult { HIPRTC_SUCCESS = 0 }; typedef void* hiprtcProgram;\n"
            "extern \"C\" {\n"
            "hiprtcResult hiprtcCreateProgram(hiprtcProgram*, const char*, const char*, int, "
            "const char* const*, const char* const*);\n"
            "hiprtcResult hiprtcCompileProgram(hiprtcProgram, int, const char* const*);\n"
            "hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram, size_t*);\n"
            "hiprtcResult hiprtcGetProgramLog(hiprtcProgram, char*);\n"
            "hiprtcResult hiprtcDestroyProgram(hiprtcProgram*);\n"
            "const char* hiprtcGetErrorString(hiprtcResult);\n"
            "hiprtcResult hiprtcVersion(int*, int*);\n"
            "hiprtcResult hiprtcGetCodeSize(hiprtcProgram, size_t*);\n"
            "hiprtcResult hiprtcGetCode(hiprtcProgram, char*);\n}\n"
        )
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-DLORRAX_FFI_ROCM=1", "-I", str(td), "-I", str(COMMON_DIR),
            "-c", str(COMMON_DIR / "rtc_build.cc"), "-o", str(td / "rtc_rocm.o"),
        ], check=True)


# ---------------------------------------------------------------------------
# Task 3: Variant-exact PrewarmPool & WFN-open prewarm_gw_kgrid
# ---------------------------------------------------------------------------

def test_pair_variant_prewarm_and_prewarm_gw_kgrid():
    """make_fused_conv_kparent/kplane pass exact pair_variant; prewarm_gw_kgrid encodes chi_flags."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    kconv_cc = (CUFFT_DIR / "kconv_mathdx_cuda_ffi.cc").read_text()
    assert "extern \"C\" void lrx_kconv_prewarm_grid(int dev, int mode, int nkx, int nky, int nkz, int ns," in kconv_cc
    assert "extern \"C\" void lrx_kconv_prewarm_run(int dev, int nkx, int nky, int nkz, int ns," in kconv_cc
    assert "enqueue_siblings(dp, mode, false, nkx, nky, nkz, ns, prep.variant_clean," in kconv_cc
    assert "specs.push_back({11, ns, ns, 1});" in kconv_cc
    assert "specs.push_back({11, ns, ns, 1 | kLiveBit});" in kconv_cc
    assert "specs.push_back({3, 1, 1, 0});" in kconv_cc
    assert "specs.push_back({11, ns, ns, 4});" in kconv_cc
    assert "specs.push_back({11, ns, ns, 4 | kLiveBit});" in kconv_cc

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=2, device_kind="NVIDIA A100")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))

    run_calls = []
    grid_calls = []

    class _FakeFn:
        def __init__(self, sink):
            self._sink = sink
        def __call__(self, *args):
            self._sink.append(args)

    fake_new_lib = SimpleNamespace(lrx_kconv_prewarm_run=_FakeFn(run_calls))
    fake_old_lib = SimpleNamespace(lrx_kconv_prewarm_grid=_FakeFn(grid_calls))

    # 3a. make_fused_conv_kparent & make_fused_conv_kplane exact pair_variant forwarding.
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(F, "pair_resident_refusal", return_value=""), \
         patch.object(F, "_require_target"), \
         patch.object(F, "_mathdx_common", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(ffi_loader, "get_lib", return_value=fake_new_lib):
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True, equal_windows=False)
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True, equal_windows=True)
        verts4 = [([0, 1], [1, 1], [0, 1], [1, 1])] * 4
        F.make_fused_conv_kplane(
            fake_mesh, (4, 4, 4), 2, vertices=verts4,
            close_conj=True, equal_windows=True, q_sel=np.array([0, 1], np.int32))
        F.make_fused_conv_kplane(
            fake_mesh, (4, 4, 4), 2,
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=False, equal_windows=False, q_sel=np.array([0], np.int32))

    assert run_calls == [
        (2, 4, 4, 4, 2, 17, 12, b"/m", b"/c"),   # mode 1 close_conj -> v=17, chi=4|8
        (2, 4, 4, 4, 2, 19, 12, b"/m", b"/c"),   # mode 1 close_conj + eq_win -> v=19
        (2, 4, 4, 4, 2, 31, 28, b"/m", b"/c"),   # mode 6 4-vtx + close_conj + eq_win + qsel -> v=31, trig6=16
        (2, 4, 4, 4, 2, 16, 28, b"/m", b"/c"),   # mode 6 qsel only -> v=16
    ]

    # 3b. Legacy .so fallback: when lrx_kconv_prewarm_run is absent, falls back to 8-arg lrx_kconv_prewarm_grid.
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(F, "pair_resident_refusal", return_value=""), \
         patch.object(F, "_require_target"), \
         patch.object(F, "_mathdx_common", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(ffi_loader, "get_lib", return_value=fake_old_lib):
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True)
    assert grid_calls == [(2, 1, 4, 4, 4, 2, b"/m", b"/c")]

    # 3c. prewarm_gw_kgrid chi_flags bitmask & CUDA-only non-fatal gating.
    run_calls.clear()
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(F, "_mathdx_common", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(ffi_loader, "get_lib", return_value=fake_new_lib):
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=True, tangential=False, include_m7=True)
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=False, tangential=True, include_m7=True)
        F.prewarm_gw_kgrid(fake_mesh, (6, 6, 1), 1, pair_variant=19, minimax=True, tangential=True, include_m7=False)
        F.prewarm_gw_kgrid(fake_mesh, (2, 1, 1), 2, pair_variant=0, minimax=True)  # nk <= 2 skipped
    assert run_calls == [
        (2, 4, 4, 4, 2, 17, 1 | 2 | 8, b"/m", b"/c"),
        (2, 4, 4, 4, 2, 17, 4 | 8, b"/m", b"/c"),
        (2, 6, 6, 1, 1, 19, 1 | 2 | 4, b"/m", b"/c"),
    ]

    # Non-CUDA / failing lib must silently no-op.
    run_calls.clear()
    with patch.object(F, "kconv_backend", return_value="plan"), \
         patch.object(ffi_loader, "get_lib", side_effect=AssertionError("must not touch CUDA lib")):
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=True)
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(ffi_loader, "get_lib", side_effect=RuntimeError("no lib")):
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=True)


# ---------------------------------------------------------------------------
# Task 4: fourier_plan fused pair prewarm
# ---------------------------------------------------------------------------

def test_fourier_plan_prewarm_pair_hook_and_cpp_invariants():
    """LocalFourierPlan.__init__ prewarms trailing fused cuBLASDx pair on CUDA only."""
    import common.fourier_plan as fp
    from ffi import fft as F
    from ffi.common import ffi_loader

    fplan_cc = (CUFFT_DIR / "fourier_plan_cuda_ffi.cc").read_text()
    assert "static bool prepare_pair_program(" in fplan_cc
    assert "extern \"C\" void lrx_fourier_plan_prewarm_pair(" in fplan_cc
    assert "pair_smem(n1, k1, n2, k2) > optin" in fplan_cc

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=1, device_kind="NVIDIA A100-SXM4-40GB")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))

    # 4a. Direct prewarm_fourier_pair ctypes dispatch & non-CUDA guard.
    pair_calls = []

    class _PairFn:
        def __call__(self, *args):
            pair_calls.append(args)

    fake_lib = SimpleNamespace(lrx_fourier_plan_prewarm_pair=_PairFn())

    with patch("ffi.gate.mesh_ffi_platform", return_value="CUDA"), \
         patch.object(F, "pair_build_attrs", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(F, "stage_nvrtc_headers"), \
         patch.object(ffi_loader, "get_lib", return_value=fake_lib):
        F.prewarm_fourier_pair(fake_mesh, 24, 11, 20, 9)
    assert pair_calls == [(1, 24, 11, 20, 9, b"/m", b"/c")]

    pair_calls.clear()
    with patch("ffi.gate.mesh_ffi_platform", return_value="ROCM"), \
         patch.object(ffi_loader, "get_lib", side_effect=AssertionError("ROCM must not call CUDA")):
        F.prewarm_fourier_pair(fake_mesh, 24, 11, 20, 9)
    assert pair_calls == []

    # 4b. LocalFourierPlan.__init__ triggers prewarm_fourier_pair iff CUDA + trailing (d-2, d-1) GEMM pair.
    hooked = []
    with patch.object(fp, "_leg_present", side_effect=lambda leg, m: leg == "CUDA"), \
         patch.object(F, "_require_target"), \
         patch.object(F, "fourier_plan_build_attrs",
                      side_effect=lambda leg, n_gemm: {"mathdx_root": "/m", "cubin_dir": "/c"} if n_gemm >= 2 else {"mathdx_root": "", "cubin_dir": ""}), \
         patch.object(F, "prewarm_fourier_pair", side_effect=lambda *a: hooked.append(a)):
        # 3D sphere->box (all 3 axes supported -> trailing pair (-2, -1) fuses with (24,11,20,9))
        fp.LocalFourierPlan(
            (28, 24, 20), (-3, -2, -1), sign=-1,
            in_support={-3: np.arange(13), -2: np.arange(11), -1: np.arange(9)},
            mesh=fake_mesh, device_kind="NVIDIA A100")
        # 3D box->sphere (all 3 axes out_support -> trailing pair (-2, -1) fuses with (11,24,9,20))
        fp.LocalFourierPlan(
            (28, 24, 20), (-3, -2, -1), sign=1,
            out_support={-3: np.arange(13), -2: np.arange(11), -1: np.arange(9)},
            mesh=fake_mesh, device_kind="NVIDIA A100")
        # 3D where only (-3, -1) are GEMMs and -2 is full FFT -> NOT trailing pair -> must NOT prewarm
        fp.LocalFourierPlan(
            (28, 24, 20), (-3, -2, -1), sign=-1,
            in_support={-3: np.arange(13), -1: np.arange(9)},
            mesh=fake_mesh, device_kind="NVIDIA A100")
        # 3D where -2 shrinks (ratio < 1) and -1 expands (ratio > 1) with -3 FFT between -> order [1, -1, 2] -> NOT back-to-back
        fp.LocalFourierPlan(
            (28, 24, 20), (-3, -2, -1), sign=-1,
            in_support={-1: np.arange(9)}, out_support={-2: np.arange(11)},
            mesh=fake_mesh, device_kind="NVIDIA A100")

    assert hooked == [
        (fake_mesh, 24, 11, 20, 9),
        (fake_mesh, 11, 24, 9, 20),
    ]


# ---------------------------------------------------------------------------
# Task 5: Fast ctypes toolchain probe (lrx_kconv_probe_toolchain)
# ---------------------------------------------------------------------------

def test_fast_ctypes_probe_success_failure_fallback_and_sm_check(tmp_path):
    """_probe_kconv_jit uses ctypes lrx_kconv_probe_toolchain (no XLA JIT), falls back on older .so."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    cdir = str(tmp_path / "cubin")
    os.makedirs(cdir, exist_ok=True)
    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=3, device_kind="NVIDIA A100",
                               compute_capability="8.0")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    stamp = {"schema": 1, "sm_arch": "8.0", "mathdx_version": "25.6.0|abcd",
             "nvrtc_version": "runtime=13.0", "liblorrax_ffi_sha256": "0" * 64}

    # 5a. Fast path succeeds (rc=0 -> returns None -> block_until_ready NOT called -> stamp cached).
    seen = []

    class _GoodProbeFn:
        def __call__(self, dev_id, root_b, err_buf, cap):
            seen.append((dev_id, root_b, cap))
            return 0

    good_lib = SimpleNamespace(lrx_kconv_probe_toolchain=_GoodProbeFn())

    with patch.object(F, "mathdx_root", return_value="/fake/mathdx"), \
         patch.object(F, "cubin_cache_dir", return_value=cdir), \
         patch.object(F, "_kconv_ready_stamp_payload", return_value=stamp), \
         patch.object(ffi_loader, "get_lib", return_value=good_lib), \
         patch.object(F.jax, "default_device", lambda _: contextlib.nullcontext()), \
         patch.object(F.jax, "local_devices", return_value=[fake_dev]), \
         patch.object(F.jax, "block_until_ready", side_effect=AssertionError("must not call block_until_ready(None)")):
        F._probe_kconv_compile(fake_mesh)
        F._probe_kconv_compile(fake_mesh)  # second call hits stamp!
    assert len(seen) == 1 and seen[0][:2] == (3, b"/fake/mathdx")

    # 5b. Fast path failure (rc=1 -> GATE mathdx-probe RuntimeError with C++ message).
    class _BadProbeFn:
        def __call__(self, dev_id, root_b, err_buf, cap):
            msg = b"cuFFTDx header sm.hpp does not list sm_120 (1200)"
            ctypes.memmove(err_buf, msg, len(msg))
            return 1

    bad_lib = SimpleNamespace(lrx_kconv_probe_toolchain=_BadProbeFn())

    cdir2 = str(tmp_path / "cubin2")
    os.makedirs(cdir2, exist_ok=True)
    with patch.object(F, "mathdx_root", return_value="/fake/mathdx"), \
         patch.object(F, "cubin_cache_dir", return_value=cdir2), \
         patch.object(F, "_kconv_ready_stamp_payload", return_value=stamp), \
         patch.object(ffi_loader, "get_lib", return_value=bad_lib), \
         patch.object(F.jax, "default_device", lambda _: contextlib.nullcontext()), \
         patch.object(F.jax, "local_devices", return_value=[fake_dev]):
        with pytest.raises(RuntimeError, match=r"GATE mathdx-probe.*sm_120"):
            F._probe_kconv_compile(fake_mesh)

    # 5c. Legacy fallback when older .so lacks lrx_kconv_probe_toolchain.
    class LegacyLib:
        pass

    sentinel = SimpleNamespace(ready=True)
    legacy_mock = Mock(return_value=sentinel)
    blocked = []
    cdir3 = str(tmp_path / "cubin3")
    os.makedirs(cdir3, exist_ok=True)
    with patch.object(F, "mathdx_root", return_value="/fake/mathdx"), \
         patch.object(F, "cubin_cache_dir", return_value=cdir3), \
         patch.object(F, "_kconv_ready_stamp_payload", return_value=stamp), \
         patch.object(ffi_loader, "get_lib", return_value=LegacyLib()), \
         patch.object(F, "_probe_kconv_jit_legacy", legacy_mock), \
         patch.object(F.jax, "default_device", lambda _: contextlib.nullcontext()), \
         patch.object(F.jax, "block_until_ready", side_effect=lambda x: blocked.append(x)):
        F._probe_kconv_compile(fake_mesh)
    assert legacy_mock.call_count == 1
    assert blocked == [sentinel]

    # 5d. Verify C++ static SM token check handles enumerated SM headers & tolerant fallback cleanly.
    kconv_cc = (CUFFT_DIR / "kconv_mathdx_cuda_ffi.cc").read_text()
    assert 'extern "C" int lrx_kconv_probe_toolchain(int dev, const char* mathdx_root, char* err_buf, int err_cap)' in kconv_cc
    assert 'extern \\"C\\" __global__ void _lrx_probe(){}' in kconv_cc
    if shutil.which("g++") is not None:
        m = re.search(r"static bool has_int_token\(.*?\n\}", kconv_cc, re.S)
        assert m is not None
        with tempfile.TemporaryDirectory() as td:
            cc = Path(td) / "tok.cc"
            exe = Path(td) / "tok"
            cc.write_text(
                "#include <cassert>\n#include <string>\n#include <string_view>\n"
                + m.group(0) + "\n"
                "int main() {\n"
                "  std::string hdr = \"(Arch == 700 || Arch == 800u || Arch == 860 || Arch == 890 || Arch == 900)\";\n"
                "  assert(has_int_token(hdr, 800) && has_int_token(hdr, 860) && has_int_token(hdr, 900));\n"
                "  assert(!has_int_token(hdr, 1200) && !has_int_token(hdr, 80) && !has_int_token(hdr, 8000));\n"
                "  std::string range_hdr = \"static_assert(Arch >= 700 && Arch <= 1200);\";\n"
                "  assert(!(has_int_token(range_hdr, 800) && has_int_token(range_hdr, 860) && has_int_token(range_hdr, 900)));\n"
                "  return 0;\n"
                "}\n"
            )
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cc), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
