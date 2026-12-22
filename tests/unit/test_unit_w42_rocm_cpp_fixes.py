"""Wave 42 unit tests (Builder W42-B): ROCm C++ FFI fixes for active_gemm LDS
occupancy and Mode-11/Mode-9 kbox_rspace hipRTC compile-time blowup.

Covers:
1. ``active_gemm_kernel.h``: AMDGCN ``lrx_bounds_valid`` uses caller's ``As`` LDS
   (0 extra LDS bytes, formally race-free ``atomicExch`` under ``__HIP_DEVICE_COMPILE__``,
   3 barriers) instead of HIP's hidden +256 B ``__syncthreads_and()``; CUDA/host path
   keeps ``__syncthreads_and``; ``active_gemm_device_ffi.cc`` bumps cache key to
   ``mfma-d128-v2`` and preserves ``d_big`` dispatch.
2. ``kbox_rspace_ffi.cc``: 3-tier ``gfx90a``-calibrated plane thread count
   (1024 for ``max_yz <= 8``, 512 for smooth composite ``<= 16``, 256 for Rader prime
   factors >= 11 or ``> 16`` or ``ss > 4``) via general ``has_rader_factor(n)``.
3. ``kbox_stage.cuh`` & ``kdft_core.h``: ``else if constexpr (M == P)`` in-place final
   Stockham stage in ``reg_stages`` (bitwise-identical ``max_diff == 0.0`` across
   ``N = 2..40``, forward & inverse), square-plane ``NY == NZ && NY > 8`` 2-pass
   ``#pragma unroll 1`` collapse in ``plane_zy`` (bitwise-identical), and
   ``#pragma unroll 1`` guards in ``kbox_rspace_kernel.h`` ``ChiLoad::direct`` &
   ``WedgeLoad::direct``.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]
_CPP = _REPO / "src" / "ffi" / "cpp"
_CXX = shutil.which("g++")


def _read(rel: str) -> str:
    return (_CPP / rel).read_text(encoding="utf-8")


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def _write_hip_mock_headers(tmp_path: pathlib.Path) -> None:
    (tmp_path / "hip").mkdir(parents=True, exist_ok=True)
    (tmp_path / "generated").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hip" / "hip_runtime_api.h").write_text(
        r"""#pragma once
#include <cstddef>
enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2 };
typedef void* hipStream_t; typedef void* hipEvent_t; typedef void* hipModule_t; typedef void* hipFunction_t;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
enum hipDeviceAttribute_t { hipDeviceAttributeMultiprocessorCount = 63 };
#define hipStreamNonBlocking 1u
#define hipEventDisableTiming 2u
#define hipHostMallocDefault 0u
struct hipDeviceProp_t { char gcnArchName[256]; };
extern "C" {
const char* hipGetErrorName(hipError_t); const char* hipGetErrorString(hipError_t);
hipError_t hipGetDevice(int*); hipError_t hipSetDevice(int);
hipError_t hipDeviceGetAttribute(int*, hipDeviceAttribute_t, int);
hipError_t hipStreamCreateWithFlags(hipStream_t*, unsigned); hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t); hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned);
hipError_t hipEventCreateWithFlags(hipEvent_t*, unsigned); hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipEventRecord(hipEvent_t, hipStream_t); hipError_t hipEventSynchronize(hipEvent_t);
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t);
hipError_t hipMalloc(void**, size_t); hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind);
hipError_t hipPeekAtLastError(); hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int);
hipError_t hipHostMalloc(void**, size_t, unsigned); hipError_t hipHostFree(void*);
}
""",
        encoding="utf-8",
    )
    for name, body in {
        "active_gemm_src.h": 'namespace lorrax_ffi::active_gemm { inline constexpr const char kKernelSrc[] = ""; }',
        "kbox_stage_src.h": (
            'namespace lorrax_ffi::kbox { inline constexpr const char kHeaderName[] = "kbox_stage.cuh"; '
            'inline constexpr const char kHeaderSrc[] = ""; }'
        ),
        "kbox_rspace_src.h": 'namespace lorrax_ffi::kbox_rspace { inline constexpr const char kKernelSrc[] = ""; }',
    }.items():
        (tmp_path / "generated" / name).write_text("#pragma once\n" + body + "\n", encoding="utf-8")


def _write_hiprtc_stub(tmp_path: pathlib.Path) -> None:
    (tmp_path / "hiprtc_stub.h").write_text(
        r"""#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#define __device__
#define __host__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __HIPCC_RTC__ 1
#define LRX_KBOX_DIRECT_DFT 1
struct dim3_s { unsigned x, y, z; };
inline dim3_s threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{256,1,1}, gridDim{1,1,1};
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct double2 { double x, y; };
inline void __syncthreads() {}
inline int __syncthreads_and(int p) { return p; }
inline double __shfl(double v, int, int) { return v; }
inline float __shfl(float v, int, int) { return v; }
inline void sincospi(double a, double* s, double* c) {
    *s = std::sin(3.14159265358979323846 * a);
    *c = std::cos(3.14159265358979323846 * a);
}
inline void sincospif(float a, float* s, float* c) {
    *s = std::sin(3.14159265f * a);
    *c = std::cos(3.14159265f * a);
}
using std::fma;
using std::min;
using std::max;
#if defined(__HIP_DEVICE_COMPILE__)
inline int atomicExch(int* p, int v) { int old = *p; *p = v; return old; }
#endif
#if defined(LRX_MFMA) && LRX_MFMA
typedef double lrx_d4_mock __attribute__((vector_size(32)));
inline lrx_d4_mock __builtin_amdgcn_mfma_f64_16x16x4f64(double a, double b, lrx_d4_mock c, int, int, int) {
    lrx_d4_mock r = c;
    for (int i = 0; i < 4; ++i) r[i] += a * b;
    return r;
}
#endif
""",
        encoding="utf-8",
    )


def test_w42_active_gemm_zero_extra_lds_source_and_cache_key_contract():
    """active_gemm_kernel.h eliminates AMDGCN __syncthreads_and (+256 B hidden LDS)
    and active_gemm_device_ffi.cc bumps the MFMA cache key to mfma-d128-v2."""
    kern = _read("active_gemm/active_gemm_kernel.h")
    ffi_cc = _read("active_gemm/active_gemm_device_ffi.cc")

    # Signature and AMDGCN vs CUDA/host split in lrx_bounds_valid.
    start = kern.index("bool lrx_bounds_valid(")
    end = kern.index("template <typename T, bool CJ>", start)
    fn_text = kern[start:end]
    assert "int* lds_ok" in fn_text
    assert "#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)" in fn_text
    amd_part, else_part = fn_text.split("#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)", 1)[1].split(
        "#else\n    (void)lds_ok;", 1
    )
    assert "__syncthreads_and" not in amd_part
    assert "if (t == 0) *lds_ok = 1;" in amd_part
    assert "atomicExch(lds_ok, 0);" in amd_part
    assert "const bool valid = (*lds_ok != 0);" in amd_part
    assert amd_part.count("__syncthreads();") == 3
    assert "__syncthreads_and(ok ? 1 : 0) != 0" in else_part

    # All 3 call sites pass the right LDS pointer (or nullptr on CUDA-only DMMA).
    assert "lrx_bounds_valid(bounds, nb, k, t, reinterpret_cast<int*>(&As[0][0]))" in kern
    assert "lrx_bounds_valid(bounds, nb, k, t, reinterpret_cast<int*>(&As[0][0][0]))" in kern
    assert "lrx_bounds_valid(bounds, nb, k, t, nullptr)" in kern

    # Cache key bumped to invalidate stale 33,024 B cached .hsaco images.
    assert 'prog.extra_key = "mfma-d128-v2";' in ffi_cc
    assert "mfma-d128-v1" not in ffi_cc
    assert "nq * ((m + 127) / 128) * ((n + 127) / 128) >= 2 * lrx::gpu::device_multiprocessor_count(dev)" in ffi_cc
    assert "useful(128) >= useful(64) - 0.05" in ffi_cc


def test_w42_active_gemm_bounds_valid_compile_and_multithread_behavior(tmp_path):
    """active_gemm_kernel.h compiles cleanly under mock AMDGCN/CUDA stubs and
    lrx_bounds_valid is race-free with exact 0/3 barrier counts across nb=1 and nb>1."""
    if _CXX is None:
        pytest.skip("g++ not available")
    _write_hiprtc_stub(tmp_path)

    tu = tmp_path / "ag_syntax.cc"
    tu.write_text(
        '#include "hiprtc_stub.h"\n'
        "#define ext_vector_type(n) vector_size((n)*8)\n"
        '#include "active_gemm_kernel.h"\n',
        encoding="utf-8",
    )
    configs = [
        ["-mavx", "-D__AMDGCN__=1", "-DLRX_MFMA=1", "-DLRX_DMMA=0"],
        ["-mavx", "-D__AMDGCN__=1", "-D__HIP_DEVICE_COMPILE__=1", "-DLRX_MFMA=1", "-DLRX_DMMA=0"],
        ["-D__AMDGCN__=1", "-D__HIP_DEVICE_COMPILE__=1", "-DLRX_MFMA=0", "-DLRX_DMMA=0"],
        ["-D__CUDA_ARCH__=800", "-DLRX_MFMA=0", "-DLRX_DMMA=0"],
    ]
    for defs in configs:
        _run([
            _CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-fsyntax-only",
            *defs, "-DLRX_TM=64", "-DLRX_TN=64", "-DLRX_TK=8",
            f"-I{tmp_path}", f"-I{_CPP / 'active_gemm'}", str(tu),
        ])

    # Behavioral multi-thread simulation of the AMDGCN lrx_bounds_valid block reduction.
    beh = tmp_path / "ag_bounds_beh.cc"
    beh.write_text(
        r"""#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

struct Barrier {
    int n;
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int gen = 0;
    std::atomic<int> count{0};
    explicit Barrier(int n_) : n(n_) {}
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        int g = gen;
        if (++arrived == n) {
            arrived = 0;
            ++gen;
            count.fetch_add(1, std::memory_order_relaxed);
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != g; });
        }
    }
};
static Barrier* g_bar = nullptr;
#define __device__
#define __host__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
struct dim3_s { unsigned x, y, z; };
inline thread_local dim3_s threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{256,1,1}, gridDim{1,1,1};
inline void __syncthreads() { g_bar->wait(); }
inline int atomicExch(int* p, int v) {
    return __atomic_exchange_n(p, v, __ATOMIC_RELAXED);
}
#define __AMDGCN__ 1
#define __HIP_DEVICE_COMPILE__ 1
#define LRX_MFMA 0
#define LRX_DMMA 0
#include "active_gemm_kernel.h"

static void run_case(const std::vector<int>& bnd, int nb, int k, bool want_valid, int want_barriers) {
    // Use an array of lrx_z exactly as As in the kernel, cast to int*.
    alignas(16) lrx_z As[8][65]{};
    int* lds_ok = reinterpret_cast<int*>(&As[0][0]);
    Barrier bar(LRX_NT);
    g_bar = &bar;
    std::vector<int> results(LRX_NT, -1);
    std::vector<std::thread> th;
    th.reserve(LRX_NT);
    for (int t = 0; t < LRX_NT; ++t) {
        th.emplace_back([&, t]() {
            bool v = lrx_bounds_valid(bnd.data(), nb, k, t, lds_ok);
            results[t] = v ? 1 : 0;
            // Immediately write As[0][0] after lrx_bounds_valid: 3rd barrier guarantees no race.
            if (t == 0) As[0][0] = lrx_z{42.0, -7.0};
        });
    }
    for (auto& x : th) x.join();
    if (bar.count.load() != want_barriers) {
        std::fprintf(stderr, "FAIL nb=%d barriers=%d want=%d\n", nb, bar.count.load(), want_barriers);
        std::exit(1);
    }
    for (int t = 0; t < LRX_NT; ++t) {
        if (results[t] != (want_valid ? 1 : 0)) {
            std::fprintf(stderr, "FAIL nb=%d t=%d got=%d want=%d\n", nb, t, results[t], want_valid ? 1 : 0);
            std::exit(1);
        }
    }
}

int main() {
    run_case({0, 10}, 1, 16, true, 0);
    run_case({5, 3}, 1, 16, false, 0);
    run_case({-1, 4}, 1, 16, false, 0);
    run_case({0, 17}, 1, 16, false, 0);
    run_case({0, 4, 2, 16, 8, 8, 1, 15}, 4, 16, true, 3);
    run_case({0, 4, 2, 17, 8, 8, 1, 15}, 4, 16, false, 3);
    // Strided loop nb > LRX_NT (300 pairs), bad pair at last index 299.
    std::vector<int> big(600, 0);
    for (int i = 0; i < 300; ++i) { big[2 * i] = 1; big[2 * i + 1] = 10; }
    run_case(big, 300, 16, true, 3);
    big[2 * 299] = -1;
    run_case(big, 300, 16, false, 3);
    // All 64 threads fail simultaneously (concurrent atomicExch stress).
    std::vector<int> all_bad(128, 0);
    for (int i = 0; i < 64; ++i) { all_bad[2 * i] = 10; all_bad[2 * i + 1] = 5; }
    run_case(all_bad, 64, 16, false, 3);
    std::printf("PASS_BOUNDS\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "ag_bounds_beh"
    _run([
        _CXX, "-std=c++17", "-O1", "-pthread", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
        f"-I{_CPP / 'active_gemm'}", str(beh), "-o", str(exe),
    ])
    assert "PASS_BOUNDS" in _run([str(exe)]).stdout


def test_w42_kbox_rspace_three_tier_threads_and_host_tus(tmp_path):
    """kbox_rspace_ffi.cc implements the 3-tier gfx90a thread rule via has_rader_factor(n)
    and both modified ROCm host FFI TUs compile cleanly with -Wall -Wextra -Werror."""
    ffi_cc = _read("kdft/kbox_rspace_ffi.cc")
    assert "static constexpr bool has_rader_factor(int n)" in ffi_cc
    assert "nky <= 20 && nkz <= 20 ? 1024" not in ffi_cc
    assert "(ss <= 4 && max_yz <= 12 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 1024" in ffi_cc
    assert "(ss <= 4 && max_yz <= 16 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 512" in ffi_cc

    if _CXX is None:
        pytest.skip("g++ not available")
    import jax.ffi

    _write_hip_mock_headers(tmp_path)
    jax_inc = jax.ffi.include_dir()
    for tu in ("active_gemm/active_gemm_device_ffi.cc", "kdft/kbox_rspace_ffi.cc"):
        _run([
            _CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-DLORRAX_FFI_ROCM=1", "-fsyntax-only",
            "-isystem", str(jax_inc), "-isystem", str(tmp_path),
            f"-I{_CPP}", f"-I{_CPP / 'common'}", f"-I{tmp_path}", str(_CPP / tu),
        ])

    # Verify exact C++ has_rader_factor(n) & 3-tier threads classification.
    probe = tmp_path / "tier_probe.cc"
    probe.write_text(
        r"""#include <algorithm>
#include <cstdio>
#include <cstdlib>

static constexpr bool has_rader_factor(int n) {
    if (n <= 1) return false;
    while ((n % 2) == 0) n /= 2;
    while ((n % 3) == 0) n /= 3;
    while ((n % 5) == 0) n /= 5;
    while ((n % 7) == 0) n /= 7;
    return n > 1;
}
static int plan_threads(int ss, int nky, int nkz) {
    const int max_yz = std::max(nky, nkz);
    return (ss <= 4 && max_yz <= 12 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 1024
        : (ss <= 4 && max_yz <= 16 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 512
        : 256;
}
int main() {
    auto is_rader_ref = [](int n) {
        if (n <= 1) return false;
        for (int p : {11, 13, 17, 19, 23, 29, 31, 37})
            if (n % p == 0) return true;
        return false;
    };
    for (int n = 1; n <= 40; ++n) {
        if (has_rader_factor(n) != is_rader_ref(n)) {
            std::fprintf(stderr, "FAIL has_rader_factor(%d)\n", n);
            return 1;
        }
    }
    struct Case { int ss, ny, nz, want; };
    Case cases[] = {
        {1, 8, 8, 1024}, {4, 8, 8, 1024}, {4, 6, 8, 1024},
        {4, 9, 9, 1024}, {4, 10, 10, 1024}, {4, 12, 12, 1024}, {4, 14, 14, 512},
        {4, 15, 15, 512}, {4, 16, 16, 512}, {1, 10, 16, 512},
        {4, 11, 11, 256}, {4, 13, 13, 256}, {4, 10, 11, 256}, {4, 13, 8, 256},
        {4, 17, 17, 256}, {4, 18, 18, 256}, {4, 20, 20, 256}, {1, 20, 20, 256},
        {16, 8, 8, 256}, {16, 10, 10, 256},
    };
    for (const auto& c : cases) {
        int got = plan_threads(c.ss, c.ny, c.nz);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL ss=%d (%d,%d) got=%d want=%d\n", c.ss, c.ny, c.nz, got, c.want);
            return 2;
        }
    }
    std::printf("PASS_TIERS\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "tier_probe"
    _run([_CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(probe), "-o", str(exe)])
    assert "PASS_TIERS" in _run([str(exe)]).stdout


def test_w42_reg_stages_inplace_final_stage_and_plane_zy_bitwise_parity(tmp_path):
    """M == P in-place final Stockham stage (kbox_stage.cuh & kdft_core.h) and square
    plane_zy collapse are bitwise-identical (max_diff == 0.0) across N = 2..40, and
    kbox_rspace_kernel.h compiles cleanly across 512/256/1024 thread tiers."""
    stage = _read("cufft/kbox_stage.cuh")
    core = _read("kdft/kdft_core.h")
    krn = _read("kdft/kbox_rspace_kernel.h")

    assert "else if constexpr (M == P)" in stage
    assert "else if constexpr (M == P)" in core
    assert "if constexpr (NY == NZ && NY > 8)" in stage
    assert "for (int pass = 0; pass < 2; ++pass)" in stage
    assert re.search(
        r"#pragma unroll 1\s+for \(int i = threadIdx\.x; i < \(k1 - k0\) \* groups; i \+= blockDim\.x\)",
        krn,
    )
    assert len(re.findall(
        r"#pragma unroll 1\s+for \(int i = threadIdx\.x; i < \(k1 - k0\) \* (?:groups|np); i \+= blockDim\.x\)",
        krn,
    )) >= 2

    if _CXX is None:
        pytest.skip("g++ not available")
    _write_hiprtc_stub(tmp_path)

    # Syntax-check kbox_rspace_kernel.h across 512, 256, and 1024 thread tiers + mode 9/11/split3/m11q.
    kdev = tmp_path / "kbox_dev.cc"
    kdev.write_text('#include "hiprtc_stub.h"\n#include "kbox_rspace_kernel.h"\n', encoding="utf-8")
    for defs in (
        ["-DLRX_MODE=11", "-DLRX_ARM=1", "-DLRX_M11F=0", "-DLRX_M11Q=0", "-DLRX_COMPLETE=1",
         "-DLRX_ACC_F64=0", "-DLRX_VTX=0", "-DLRX_NX=10", "-DLRX_NY=10", "-DLRX_NZ=10",
         "-DLRX_NS=2", "-DLRX_NSR=2", "-DLRX_TR=36", "-DLRX_NT=512", "-DLRX_NT2=256", "-DLRX_LIVE=1"],
        ["-DLRX_MODE=11", "-DLRX_ARM=1", "-DLRX_M11F=0", "-DLRX_M11Q=1", "-DLRX_COMPLETE=1",
         "-DLRX_ACC_F64=1", "-DLRX_VTX=0", "-DLRX_NX=11", "-DLRX_NY=11", "-DLRX_NZ=11",
         "-DLRX_NS=2", "-DLRX_NSR=2", "-DLRX_TR=32", "-DLRX_QTP=32", "-DLRX_NT=256", "-DLRX_NT2=256", "-DLRX_LIVE=1"],
        ["-DLRX_MODE=11", "-DLRX_ARM=2", "-DLRX_M11F=0", "-DLRX_M11Q=0", "-DLRX_COMPLETE=1",
         "-DLRX_ACC_F64=1", "-DLRX_VTX=0", "-DLRX_NX=20", "-DLRX_NY=20", "-DLRX_NZ=20",
         "-DLRX_NS=2", "-DLRX_NSR=2", "-DLRX_TR=192", "-DLRX_TRY=195", "-DLRX_NT=256", "-DLRX_NT2=256", "-DLRX_LIVE=1"],
        ["-DLRX_MODE=9", "-DLRX_ARM=1", "-DLRX_NX=10", "-DLRX_NY=10", "-DLRX_NZ=10",
         "-DLRX_NS=2", "-DLRX_NSR=2", "-DLRX_TR=36", "-DLRX_NT=512", "-DLRX_NT2=256", "-DLRX_LIVE=1"],
        ["-DLRX_MODE=11", "-DLRX_ARM=1", "-DLRX_M11F=0", "-DLRX_M11Q=0", "-DLRX_COMPLETE=1",
         "-DLRX_ACC_F64=0", "-DLRX_VTX=0", "-DLRX_NX=8", "-DLRX_NY=8", "-DLRX_NZ=8",
         "-DLRX_NS=2", "-DLRX_NSR=2", "-DLRX_TR=52", "-DLRX_NT=1024", "-DLRX_NT2=256", "-DLRX_LIVE=1"],
    ):
        _run([
            _CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-fsyntax-only",
            *defs, f"-I{tmp_path}", f"-I{_CPP / 'cufft'}", f"-I{_CPP / 'kdft'}", str(kdev),
        ])

    # Bitwise numerical parity for N = 2..40 (forward & inverse) + plane_zy square/non-square.
    parity = tmp_path / "fft_parity.cc"
    parity.write_text(
        r"""#include "hiprtc_stub.h"
#include "kbox_stage.cuh"
#include "kdft_core.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ref_dft {
using namespace lrx_kbox::dft;
template <int N, int ST, class R>
void reg_stages_ref(Cplx<R>* v, R sgn) {
    if constexpr (ST < PlanOf<N>::v.n) {
        constexpr int RAD = PlanOf<N>::v.r[ST], P = PlanOf<N>::v.p[ST], M = N / RAD;
        if constexpr (M == 1 && P == 1) {
            bfly<RAD>(v, sgn);
        } else {
            Cplx<R> y[N];
            For<0, M>::run([&](auto ii) {
                constexpr int i = decltype(ii)::value;
                constexpr int k = i % P;
                Cplx<R> u[RAD];
                For<0, RAD>::run([&](auto ri) {
                    constexpr int r = decltype(ri)::value;
                    if constexpr (r > 0 && k > 0) u[r] = apply_tw<N, (N / (P * RAD)) * r * k>(v[i + r * M], sgn);
                    else u[r] = v[i + r * M];
                });
                bfly<RAD>(u, sgn);
                for (int q = 0; q < RAD; ++q) y[(i - k) * RAD + k + q * P] = u[q];
            });
            for (int j = 0; j < N; ++j) v[j] = y[j];
        }
        reg_stages_ref<N, ST + 1>(v, sgn);
    }
}
}

namespace ref_kdft {
using namespace kdft;
template <int N, int ST>
void reg_stages_ref(cplx* v, real sgn) {
    if constexpr (ST < RegPlanOf<N>::v.n) {
        constexpr int R = RegPlanOf<N>::v.r[ST], P = RegPlanOf<N>::v.p[ST], M = N / R;
        if constexpr (M == 1 && P == 1) {
            bfly<R>(v, sgn);
        } else {
            cplx y[N];
            sfor<0, M>([&](auto ii) {
                constexpr int i = decltype(ii)::value;
                constexpr int k = i % P;
                cplx u[R];
                sfor<0, R>([&](auto ri) {
                    constexpr int r = decltype(ri)::value;
                    if constexpr (r > 0 && k > 0) u[r] = apply_tw<N, (N / (P * R)) * r * k>(v[i + r * M], sgn);
                    else u[r] = v[i + r * M];
                });
                bfly<R>(u, sgn);
                for (int q = 0; q < R; ++q) y[(i - k) * R + k + q * P] = u[q];
            });
            for (int j = 0; j < N; ++j) v[j] = y[j];
        }
        reg_stages_ref<N, ST + 1>(v, sgn);
    }
}
}

static double det_val(int seed, int idx) {
    unsigned long long x = (unsigned long long)(seed * 2654435761ULL) ^ (unsigned long long)(idx * 2246822519ULL + 12345ULL);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return (double)(long long)(x & 0xFFFFFFFFULL) / 4294967296.0 - 0.5;
}

template <int N>
void check_n() {
    for (int dir = 0; dir < 2; ++dir) {
        const double sgn = dir == 0 ? -1.0 : 1.0;
        lrx_kbox::dft::Cplx<double> a[N], b[N];
        ::cplx c[N], d[N];
        for (int j = 0; j < N; ++j) {
            double rx = det_val(N * 17 + dir, 2 * j);
            double ry = det_val(N * 17 + dir, 2 * j + 1);
            a[j] = b[j] = {rx, ry};
            c[j] = d[j] = {rx, ry};
        }
        lrx_kbox::dft::line_reg<N>(a, sgn);
        ref_dft::reg_stages_ref<N, 0>(b, sgn);
        kdft::line_reg<N>(c, sgn);
        ref_kdft::reg_stages_ref<N, 0>(d, sgn);
        for (int j = 0; j < N; ++j) {
            if (std::memcmp(&a[j], &b[j], sizeof(a[j])) != 0) std::exit(10 + N);
            if (std::memcmp(&c[j], &d[j], sizeof(c[j])) != 0) std::exit(100 + N);
        }
    }
}

template <int N>
void check_range() {
    if constexpr (N <= 40) { check_n<N>(); check_range<N + 1>(); }
}

struct C2 { double x, y; };

template <int NY, int NZ, int TP>
void check_plane() {
    using G = lrx_kbox::Geo<1, NY, NZ>;
    std::vector<C2> sm(TP * G::PR, C2{0.0, 0.0}), ref(TP * NY * NZ);
    for (int t = 0; t < TP; ++t) {
        for (int p = 0; p < NY * NZ; ++p) {
            C2 v{det_val(NY * 100 + NZ, 2 * (t * NY * NZ + p)),
                 det_val(NY * 100 + NZ, 2 * (t * NY * NZ + p) + 1)};
            sm[t * G::PR + G::plane_at(p)] = v;
            ref[t * NY * NZ + p] = v;
        }
    }
    threadIdx.x = 0;
    blockDim.x = 1;
    lrx_kbox::plane_zy<1, NY, NZ, TP, 0, lrx_kbox::fft_direction::inverse>(sm.data());
    for (int t = 0; t < TP; ++t) {
        for (int ky = 0; ky < NY; ++ky)
            lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::inverse>(ref.data() + t * NY * NZ + ky * NZ, 1);
        for (int kz = 0; kz < NZ; ++kz)
            lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::inverse>(ref.data() + t * NY * NZ + kz, NZ);
    }
    for (int t = 0; t < TP; ++t)
        for (int p = 0; p < NY * NZ; ++p)
            if (std::memcmp(&sm[t * G::PR + G::plane_at(p)], &ref[t * NY * NZ + p], sizeof(C2)) != 0)
                std::exit(200);
}

int main() {
    check_range<2>();
    check_plane<8, 8, 4>();
    check_plane<9, 9, 4>();
    check_plane<10, 10, 4>();
    check_plane<11, 11, 4>();
    check_plane<12, 12, 4>();
    check_plane<10, 12, 4>();
    check_plane<16, 16, 2>();
    std::printf("PASS_PARITY\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "fft_parity"
    _run([
        _CXX, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
        f"-I{tmp_path}", f"-I{_CPP / 'cufft'}", f"-I{_CPP / 'kdft'}", str(parity), "-o", str(exe),
    ])
    assert "PASS_PARITY" in _run([str(exe)]).stdout
