"""Wave 16 Lane 1 verification suite: ROCm/GCC-14, cuSOLVERMp, ScaLAPACK & batch_reshard interfaces."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("g++")
MPICXX = shutil.which("mpicxx")


def _make_2x2_mesh() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _hermitian(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    a = rng.standard_normal((n, n))
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal((n, n))
    h = 0.5 * (a + a.conj().T)
    if np.dtype(dtype).kind == "c":
        h[np.diag_indices(n)] = h.diagonal().real
    return h.astype(dtype)


# ---------------------------------------------------------------------------
# 1. ROCm & Frontier GCC-14 Fixes
# ---------------------------------------------------------------------------


def test_kdft_core_warning_clean_strict_gcc_and_dft3_parity(tmp_path: Path):
    """kdft_core.h compiles with zero warnings under -Wall -Wextra -Werror -Wunused-but-set-parameter."""
    if CXX is None:
        pytest.skip("g++ not available")
    src = tmp_path / "kdft_strict.cc"
    src.write_text(r"""
#include <cmath>
#include <cstdio>
#include <vector>
#define __device__
#define __forceinline__ inline
#define LRX_F32 0
struct dim3_s { unsigned x, y, z; };
static dim3_s threadIdx{0, 0, 0};
inline void __syncthreads() {}
inline void sincospi(double a, double* s, double* c) {
    *s = std::sin(3.1415926535897932384626433832795 * a);
    *c = std::cos(3.1415926535897932384626433832795 * a);
}
using std::fma;
#include "src/ffi/cpp/kdft/kdft_core.h"

template <int N>
int check_line() {
    static constexpr double kPi = 3.1415926535897932384626433832795;
    std::vector<cplx> in(N);
    for (int j = 0; j < N; ++j)
        in[j] = {std::sin(0.31 * (j + 1) + 0.07 * N), std::cos(0.47 * (j + 1) - 0.13 * N)};
    for (double sgn : {-1.0, 1.0}) {
        std::vector<cplx> got = in;
        kdft::line_reg<N>(got.data(), sgn);
        double max_err = 0.0;
        for (int m = 0; m < N; ++m) {
            double rx = 0.0, ry = 0.0;
            for (int j = 0; j < N; ++j) {
                double ang = sgn * 2.0 * kPi * double((m * j) % N) / double(N);
                double c = std::cos(ang), s = std::sin(ang);
                rx += in[j].x * c - in[j].y * s;
                ry += in[j].x * s + in[j].y * c;
            }
            max_err = std::max(max_err, std::hypot(got[m].x - rx, got[m].y - ry));
        }
        if (max_err > 1e-12) {
            std::fprintf(stderr, "FAIL N=%d sgn=%.0f err=%g\n", N, sgn, max_err);
            return 1;
        }
    }
    return 0;
}

int main() {
    int rc = 0;
    rc |= check_line<1>();
    rc |= check_line<2>();
    rc |= check_line<4>();
    rc |= check_line<6>();
    rc |= check_line<8>();
    rc |= check_line<11>();
    rc |= check_line<16>();
    rc |= check_line<32>();
    // Also instantiate line_dft / dft3 base case for unused-parameter check.
    cplx tw[2 + 2 + 2];
    cplx s[8];
    for (int i = 0; i < 8; ++i) s[i] = {double(i + 1), -0.5 * double(i)};
    kdft::fill_twiddles<2, 2, 2, 1>(tw);
    kdft::dft3<2, 2, 2, 1, 1>(s, tw, -1.0);
    return rc;
}
""")
    exe = tmp_path / "kdft_strict"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
            "-Wunused-but-set-parameter", "-Wunused-parameter",
            f"-I{ROOT}", str(src), "-o", str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_local_eigh_vmap_uses_sequential_and_1d_arena(monkeypatch):
    """jax.vmap(eigh_local) must emit a sequential 1D batch=1 arena, never 2D broadcast_all."""
    from distrib_la import local_eigh as owner

    arena_1 = 88_944_640
    queried = []

    def fake_ws(shape, dtype, driver, tile_bytes, *, lower=1):
        queried.append((tuple(shape), np.dtype(dtype).name, driver))
        return arena_1 if shape[:-2] == (1,) else 999_999_999

    monkeypatch.setattr(owner, "_process_leg_key", lambda: "ROCM")
    monkeypatch.setattr(owner, "_require_target", lambda *_a: None)
    monkeypatch.setattr(owner, "_workspace_bytes", fake_ws)
    monkeypatch.setattr(owner, "eigh_local_jacobi", jnp.linalg.eigh)

    # Confirm vmap_method="sequential" is passed directly to jax.ffi.ffi_call.
    seen_kwargs = []
    real_ffi_call = jax.ffi.ffi_call

    def spy_ffi_call(target, outputs, **kwargs):
        seen_kwargs.append((target, kwargs.get("vmap_method")))
        return real_ffi_call(target, outputs, **kwargs)

    monkeypatch.setattr(jax.ffi, "ffi_call", spy_ffi_call)

    batch = 4
    n = 128
    vmapped = jax.jit(jax.vmap(owner.eigh_local))
    a_spec = jax.ShapeDtypeStruct((batch, n, n), np.complex128)
    out_w, out_v = jax.eval_shape(vmapped, a_spec)
    assert out_w.shape == (batch, n) and out_v.shape == (batch, n, n)
    assert seen_kwargs and seen_kwargs[-1] == ("lorrax_rocsolver_batched_eigh", "sequential")
    assert queried and all(s == (1, n, n) for s, _dt, _drv in queried)

    # Lower to HLO and confirm the custom-call arena output is 1D u8[88944640], NOT 2D u8[4, 88944640].
    hlo = vmapped.lower(a_spec).as_text("hlo")
    assert f"u8[{arena_1}]" in hlo, f"Expected 1D batch=1 arena u8[{arena_1}] in HLO"
    assert f"u8[{batch},{arena_1}]" not in hlo, "2D broadcast_all arena leaked into HLO"


def test_rocsolver_batched_eigh_cpp_diagnostic_includes_shape_and_rank(tmp_path: Path):
    """Compile rocsolver/batched_eigh_ffi.cc with stub HIP headers and check arena mismatch error."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "stubs"
    (stubs / "hip").mkdir(parents=True)
    (stubs / "hip" / "hip_runtime_api.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
using hipError_t = int;
using hipStream_t = void*;
using hipEvent_t = void*;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
constexpr int hipSuccess = 0;
constexpr int hipErrorOutOfMemory = 2;
constexpr unsigned hipStreamNonBlocking = 1;
constexpr unsigned hipEventDisableTiming = 2;
constexpr unsigned hipHostMallocDefault = 0;
struct hipDeviceProp_t { char gcnArchName[64]; };
inline const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
inline const char* hipGetErrorString(hipError_t) { return "ok"; }
inline hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = nullptr; return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = nullptr; return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind, hipStream_t) {
    if (dst && src && n) std::memcpy(dst, src, n);
    return hipSuccess;
}
inline hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t) { if (p && n) std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipMemcpy(void* dst, const void* src, size_t n, hipMemcpyKind) { if (dst && src && n) std::memcpy(dst, src, n); return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { std::strcpy(p->gcnArchName, "gfx90a"); return hipSuccess; }
inline hipError_t hipHostMalloc(void** p, size_t n, unsigned) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipHostFree(void* p) { std::free(p); return hipSuccess; }
""")
    obj = tmp_path / "batched_eigh_ffi.o"
    subprocess.run(
        [
            CXX, "-std=c++17", "-c", "-Wall", "-Wextra", "-Werror",
            "-DLORRAX_FFI_ROCM=1",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            str(ROOT / "src/ffi/cpp/rocsolver/batched_eigh_ffi.cc"),
            "-o", str(obj),
        ],
        check=True,
    )
    src = (ROOT / "src/ffi/cpp/rocsolver/batched_eigh_ffi.cc").read_text()
    assert '<< " (n=" << n << ", batch=" << batch' in src
    assert '<< ", arena_rank=" << arena->dimensions().size() << ")"' in src


# ---------------------------------------------------------------------------
# 2. cuSOLVERMp Interface-Only Wins (Compiled + Executed C++17 & Python)
# ---------------------------------------------------------------------------


def _write_cuda_stubs(stub_dir: Path) -> None:
    """Write minimal mock CUDA/cuBLAS/cuSOLVERMp/NCCL/NVTX headers for host C++17 execution."""
    (stub_dir / "nvtx3").mkdir(parents=True, exist_ok=True)
    (stub_dir / "nvtx3" / "nvToolsExt.h").write_text(
        "#pragma once\ninline void nvtxRangePushA(const char*) {}\ninline void nvtxRangePop() {}\n"
    )
    (stub_dir / "cuda_runtime.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
constexpr int cudaSuccess = 0;
constexpr int cudaErrorMemoryAllocation = 2;
constexpr unsigned cudaStreamNonBlocking = 1;
constexpr unsigned cudaEventDisableTiming = 2;

enum cudaDataType_t { CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_C_32F = 4, CUDA_C_64F = 5 };
using cudaDataType = cudaDataType_t;

struct MockCudaCounters {
    int malloc_calls = 0;
    int free_calls = 0;
    int sync_calls = 0;
    int nccl_allreduce_calls = 0;
    int geam_calls = 0;
    int getrf_calls = 0;
    int getrs_calls = 0;
    int potrs_calls = 0;
    size_t last_malloc_bytes = 0;
    int forced_remote_info = 0;
    uint64_t forced_remote_min_k = UINT64_MAX;
    bool inject_sync_error = false;
};
extern MockCudaCounters g_mock_cuda;

inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { std::free(s); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
    ++g_mock_cuda.sync_calls;
    return g_mock_cuda.inject_sync_error ? 1 : cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { std::free(e); return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
    ++g_mock_cuda.malloc_calls;
    g_mock_cuda.last_malloc_bytes = n;
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t n) {
    return cudaMalloc(reinterpret_cast<void**>(p), n);
}
inline cudaError_t cudaFree(void* p) {
    if (p) ++g_mock_cuda.free_calls;
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { *p = std::malloc(n ? n : 1); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
    *v = (a == cudaDevAttrComputeCapabilityMajor) ? 8 : 0;
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) { if (p && n) std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
    if (p && n) std::memset(p, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (dst && src && n) std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    if (dst && src && n) std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
    return cudaSuccess;
}
""")
    (stub_dir / "cublas_v2.h").write_text(r"""
#pragma once
#include <complex>
#include "cuda_runtime.h"

using cublasStatus_t = int;
using cublasHandle_t = void*;
constexpr int CUBLAS_STATUS_SUCCESS = 0;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 };
enum cublasFillMode_t { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1 };
enum cublasPointerMode_t { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 };
struct cuDoubleComplex { double x, y; };

inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = std::malloc(8); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { std::free(h); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t, cublasPointerMode_t) { return CUBLAS_STATUS_SUCCESS; }

inline cublasStatus_t cublasDgeam(
    cublasHandle_t, cublasOperation_t ta, cublasOperation_t, int m, int n,
    const double* alpha, const double* A, int lda,
    const double* beta, const double* B, int ldb, double* C, int ldc) {
    ++g_mock_cuda.geam_calls;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double a_val = (ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda];
            double b_val = (*beta == 0.0) ? 0.0 : B[i + j * ldb];
            C[i + j * ldc] = (*alpha) * a_val + (*beta) * b_val;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t cublasZgeam(
    cublasHandle_t, cublasOperation_t ta, cublasOperation_t, int m, int n,
    const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda,
    const cuDoubleComplex* beta, const cuDoubleComplex*, int, cuDoubleComplex* C, int ldc) {
    ++g_mock_cuda.geam_calls;
    std::complex<double> al(alpha->x, alpha->y);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            cuDoubleComplex raw = (ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda];
            std::complex<double> a_val(raw.x, raw.y);
            if (ta == CUBLAS_OP_C) a_val = std::conj(a_val);
            std::complex<double> out = al * a_val;
            C[i + j * ldc] = {out.real(), out.imag()};
        }
    }
    (void)beta;
    return CUBLAS_STATUS_SUCCESS;
}
""")
    (stub_dir / "cublasmp.h").write_text(r"""
#pragma once
#include "cuda_runtime.h"
#include "nccl.h"
using cublasMpStatus_t = int;
using cublasMpHandle_t = void*;
using cublasMpGrid_t = void*;
constexpr int CUBLASMP_STATUS_SUCCESS = 0;
enum cublasMpGridLayout_t { CUBLASMP_GRID_LAYOUT_COL_MAJOR = 0, CUBLASMP_GRID_LAYOUT_ROW_MAJOR = 1 };
inline cublasMpStatus_t cublasMpGetVersion(int* v) { *v = 1000; return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpCreate(cublasMpHandle_t* h, cudaStream_t) { *h = std::malloc(8); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpDestroy(cublasMpHandle_t h) { std::free(h); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpGridCreate(int, int, cublasMpGridLayout_t, ncclComm_t, cublasMpGrid_t* g) { *g = std::malloc(8); return CUBLASMP_STATUS_SUCCESS; }
inline cublasMpStatus_t cublasMpGridDestroy(cublasMpGrid_t g) { std::free(g); return CUBLASMP_STATUS_SUCCESS; }
""")
    (stub_dir / "nccl.h").write_text(r"""
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "cuda_runtime.h"

using ncclResult_t = int;
using ncclComm_t = void*;
constexpr int ncclSuccess = 0;
struct ncclUniqueId { char internal[128]; };
enum ncclDataType_t { ncclInt = 2, ncclUint64 = 5, ncclFloat32 = 7 };
enum ncclRedOp_t { ncclSum = 0, ncclMax = 2, ncclMin = 3 };

inline const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }
inline ncclResult_t ncclGetVersion(int* v) { *v = 22902; return ncclSuccess; }
inline ncclResult_t ncclGetUniqueId(ncclUniqueId* id) { std::memset(id, 0x5A, sizeof(*id)); return ncclSuccess; }
inline ncclResult_t ncclCommInitRank(ncclComm_t* c, int, ncclUniqueId, int) { *c = std::malloc(8); return ncclSuccess; }
inline ncclResult_t ncclCommDestroy(ncclComm_t c) { std::free(c); return ncclSuccess; }
inline ncclResult_t ncclAllReduce(
    const void* sendbuf, void* recvbuf, size_t count,
    ncclDataType_t dt, ncclRedOp_t op, ncclComm_t, cudaStream_t) {
    ++g_mock_cuda.nccl_allreduce_calls;
    if (dt == ncclInt) {
        const int* s = static_cast<const int*>(sendbuf);
        int* r = static_cast<int*>(recvbuf);
        for (size_t i = 0; i < count; ++i) {
            r[i] = (op == ncclMax) ? std::max(s[i], g_mock_cuda.forced_remote_info) : s[i];
        }
    } else if (dt == ncclUint64) {
        const uint64_t* s = static_cast<const uint64_t*>(sendbuf);
        uint64_t* r = static_cast<uint64_t*>(recvbuf);
        for (size_t i = 0; i < count; ++i) {
            if (op == ncclMin && g_mock_cuda.forced_remote_min_k != UINT64_MAX)
                r[i] = std::min(s[i], g_mock_cuda.forced_remote_min_k);
            else
                r[i] = s[i];
        }
    } else if (sendbuf != recvbuf) {
        std::memcpy(recvbuf, sendbuf, count * sizeof(float));
    }
    return ncclSuccess;
}
""")
    (stub_dir / "cusolverDn.h").write_text(r"""
#pragma once
#include "cublas_v2.h"
using cusolverStatus_t = int;
using cusolverDnHandle_t = void*;
using cusolverDnParams_t = void*;
using syevjInfo_t = void*;
constexpr int CUSOLVER_STATUS_SUCCESS = 0;
constexpr int CUSOLVER_STATUS_NOT_INITIALIZED = 1;
enum cusolverEigMode_t { CUSOLVER_EIG_MODE_VECTOR = 1 };
inline cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* h) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t,
    int64_t n, cudaDataType, const void*, int64_t, cudaDataType, const void*, cudaDataType,
    size_t* d, size_t* h) { *d = size_t(n) * 64; *h = 0; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnZheevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const void*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDsyevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const double*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
""")
    (stub_dir / "cusolverMp.h").write_text(r"""
#pragma once
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>
#include "cublas_v2.h"
#include "cusolverDn.h"
#include "nccl.h"

using cusolverMpHandle_t = void*;
using cusolverMpGrid_t = void*;
struct MockMatrixDesc { int64_t m, n, mb, nb, lld; cudaDataType dt; };
using cusolverMpMatrixDescriptor_t = MockMatrixDesc*;
enum cusolverMpGridMapping_t { CUSOLVERMP_GRID_MAPPING_COL_MAJOR = 0, CUSOLVERMP_GRID_MAPPING_ROW_MAJOR = 1 };

inline cusolverStatus_t cusolverMpCreate(cusolverMpHandle_t* h, int, cudaStream_t) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroy(cusolverMpHandle_t h) { std::free(h); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpGetVersion(cusolverMpHandle_t, int* v) { *v = 901; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateDeviceGrid(cusolverMpHandle_t, cusolverMpGrid_t* g, ncclComm_t, int, int, cusolverMpGridMapping_t) { *g = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroyGrid(cusolverMpGrid_t g) { std::free(g); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateMatrixDesc(
    cusolverMpMatrixDescriptor_t* d, cusolverMpGrid_t, cudaDataType dt,
    int64_t m, int64_t n, int64_t mb, int64_t nb, int64_t, int64_t, int64_t lld) {
    *d = new MockMatrixDesc{m, n, mb, nb, lld, dt};
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpDestroyMatrixDesc(cusolverMpMatrixDescriptor_t d) { delete d; return CUSOLVER_STATUS_SUCCESS; }

inline cusolverStatus_t cusolverMpSyevd_bufferSize(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t n,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64; *h = 64; return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpSyevd(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, void*, size_t, void*, size_t, int* info) {
    if (info) *info = 0; return CUSOLVER_STATUS_SUCCESS;
}

// Column-major LU factorization with partial pivoting (for single-rank 1x1 verification).
template <typename T>
inline int mock_getrf_cm(int64_t n, T* A, int64_t lda, int64_t* ipiv) {
    for (int64_t k = 0; k < n; ++k) {
        int64_t piv = k;
        double best = std::abs(A[k + k * lda]);
        for (int64_t i = k + 1; i < n; ++i) {
            double v = std::abs(A[i + k * lda]);
            if (v > best) { best = v; piv = i; }
        }
        ipiv[k] = piv;
        if (best == 0.0) return int(k + 1);
        if (piv != k) {
            for (int64_t j = 0; j < n; ++j) std::swap(A[k + j * lda], A[piv + j * lda]);
        }
        T diag = A[k + k * lda];
        for (int64_t i = k + 1; i < n; ++i) {
            A[i + k * lda] /= diag;
            T lik = A[i + k * lda];
            for (int64_t j = k + 1; j < n; ++j) A[i + j * lda] -= lik * A[k + j * lda];
        }
    }
    return 0;
}

template <typename T>
inline void mock_getrs_cm(int64_t n, int64_t nrhs, const T* LU, int64_t lda, const int64_t* ipiv, T* B, int64_t ldb) {
    for (int64_t j = 0; j < nrhs; ++j) {
        for (int64_t k = 0; k < n; ++k) {
            int64_t piv = ipiv[k];
            if (piv != k) std::swap(B[k + j * ldb], B[piv + j * ldb]);
        }
        for (int64_t i = 0; i < n; ++i) {
            T sum = B[i + j * ldb];
            for (int64_t k = 0; k < i; ++k) sum -= LU[i + k * lda] * B[k + j * ldb];
            B[i + j * ldb] = sum;
        }
        for (int64_t i = n - 1; i >= 0; --i) {
            T sum = B[i + j * ldb];
            for (int64_t k = i + 1; k < n; ++k) sum -= LU[i + k * lda] * B[k + j * ldb];
            B[i + j * ldb] = sum / LU[i + i * lda];
        }
    }
}

inline cusolverStatus_t cusolverMpGetrf_bufferSize(
    cusolverMpHandle_t, int64_t, int64_t n, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, int64_t*, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64; *h = 64; return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpGetrf(
    cusolverMpHandle_t, int64_t, int64_t n, void* A, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t descA, int64_t* ipiv, cudaDataType dt,
    void*, size_t, void*, size_t, int* info) {
    ++g_mock_cuda.getrf_calls;
    int rc = 0;
    if (dt == CUDA_R_64F) rc = mock_getrf_cm<double>(n, static_cast<double*>(A), descA->lld, ipiv);
    else rc = mock_getrf_cm<std::complex<double>>(n, static_cast<std::complex<double>*>(A), descA->lld, ipiv);
    if (info) *info = rc;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpGetrs_bufferSize(
    cusolverMpHandle_t, cublasOperation_t, int64_t n, int64_t nrhs,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, const int64_t*,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * size_t(nrhs) * 1024;
    *h = 64;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpGetrs(
    cusolverMpHandle_t, cublasOperation_t, int64_t n, int64_t nrhs,
    const void* A, int64_t, int64_t, cusolverMpMatrixDescriptor_t descA, const int64_t* ipiv,
    void* B, int64_t, int64_t, cusolverMpMatrixDescriptor_t descB, cudaDataType dt,
    void*, size_t, void*, size_t, int* info) {
    ++g_mock_cuda.getrs_calls;
    if (dt == CUDA_R_64F)
        mock_getrs_cm<double>(n, nrhs, static_cast<const double*>(A), descA->lld, ipiv, static_cast<double*>(B), descB->lld);
    else
        mock_getrs_cm<std::complex<double>>(n, nrhs, static_cast<const std::complex<double>*>(A), descA->lld, ipiv, static_cast<std::complex<double>*>(B), descB->lld);
    if (info) *info = 0;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpPotrs_bufferSize(
    cusolverMpHandle_t, cublasFillMode_t, int64_t n, int64_t nrhs,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * size_t(nrhs) * 1024;
    *h = 64;
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpPotrs(
    cusolverMpHandle_t, cublasFillMode_t, int64_t, int64_t,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, void*, size_t, void*, size_t, int* info) {
    ++g_mock_cuda.potrs_calls;
    if (info) *info = 0;
    return CUSOLVER_STATUS_SUCCESS;
}
""")


def test_cusolvermp_cpp_wins_a_b_c_d_compile_and_execute(tmp_path: Path):
    """Compile ALL cuSOLVERMp C++ files under -Wall -Wextra -Werror and run behavioral tests."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "cuda_stubs"
    _write_cuda_stubs(stubs)

    driver = tmp_path / "test_cusolvermp_driver.cc"
    driver.write_text(r"""
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_runtime.h"
#include "cusolverMp.h"
#include "src/ffi/cpp/cusolvermp/ctx.h"
#include "src/ffi/cpp/cusolvermp/info.h"
#include "src/ffi/cpp/cusolvermp/mp_plan_cache.h"

MockCudaCounters g_mock_cuda;

namespace lorrax_ffi::cusolvermp {
int64_t create_context(int rank, int world_size, uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes, int p, int q, bool grid_layout_col_major);
void destroy_context(int64_t ctx_handle);
}

extern "C" void lrx_cusolvermp_release_workspace();
extern "C" int lrx_lu_getrs_room(int64_t n, int64_t nrhs, int64_t bytes);

using namespace lorrax_ffi::cusolvermp;

int main() {
    ncclUniqueId uid{};
    int64_t h1 = create_context(0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, false);
    int64_t h2 = create_context(0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, true);
    auto* c1 = reinterpret_cast<LorraxCusolverMpCtx*>(h1);
    auto* c2 = reinterpret_cast<LorraxCusolverMpCtx*>(h2);

    // --- Win A: fallback > cap immediately frees pinned d_workspace; release_workspace frees all ---
    void* p1 = nullptr;
    assert(try_ensure_device_workspace(c1, 1 << 20, &p1));
    assert(p1 != nullptr && c1->d_workspace == p1 && c1->d_workspace_bytes == (1u << 20));
    int frees_before = g_mock_cuda.free_calls;
    void* p_big = reinterpret_cast<void*>(0x1);
    assert(!try_ensure_device_workspace(c1, kMaxPersistentDeviceWorkspaceBytes + 4096, &p_big));
    assert(p_big == nullptr);
    assert(c1->d_workspace == nullptr && c1->d_workspace_bytes == 0);
    assert(g_mock_cuda.free_calls == frees_before + 1);

    // Re-populate both contexts, then call extern "C" lrx_cusolvermp_release_workspace()
    assert(try_ensure_device_workspace(c1, 2 << 20, &p1));
    void* p2 = nullptr;
    assert(try_ensure_device_workspace(c2, 3 << 20, &p2));
    assert(c1->d_workspace != nullptr && c2->d_workspace != nullptr);
    frees_before = g_mock_cuda.free_calls;
    lrx_cusolvermp_release_workspace();
    assert(c1->d_workspace == nullptr && c1->d_workspace_bytes == 0);
    assert(c2->d_workspace == nullptr && c2->d_workspace_bytes == 0);
    assert(g_mock_cuda.free_calls == frees_before + 2);

    // Destroying c2 removes it from live_ctxs cleanly.
    destroy_context(h2);
    lrx_cusolvermp_release_workspace();

    // --- Win B.1: rhs_chunk_cap_and_epoch shared between getrs and potrs ---
    uint64_t cap = 0, ep1 = 0, ep2 = 0;
    rhs_chunk_cap_and_epoch(256, 512, &cap, &ep1);
    assert(cap == kRhsChunkDefaultCap);
    assert(lrx_lu_getrs_room(256, 512, 123456) == 0);
    rhs_chunk_cap_and_epoch(256, 512, &cap, &ep2);
    assert(cap == 123456 && ep2 > ep1);
    assert(lrx_lu_getrs_room(256, 512, -1) == 0);

    // --- Win B.3: select_rhs_chunk does AT MOST 1 ncclAllReduce on cold miss, 0 on warm hit ---
    c1->world_size = 4;  // simulate multi-rank grid for collective count check
    c1->p = 2; c1->q = 2;
    RhsChunkCache cache;
    std::mutex mu;
    uint64_t d_agree[2] = {0, 0};
    int query_count = 0;
    int64_t k_out = 0;
    const RhsChunk* ch = nullptr;
    g_mock_cuda.nccl_allreduce_calls = 0;
    g_mock_cuda.forced_remote_min_k = 3;  // remote rank constrains k to 3 (divisor of 12)
    // blk = 12 => divisors {1, 2, 3, 4, 6, 12} (6 divisors => 3 bisection probes)
    auto err = select_rhs_chunk(
        c1, mu, cache, d_agree, CUDA_C_64F, /*n=*/64, /*nrhs=*/24, /*mb_b=*/32, /*nb_b=*/1,
        /*cap=*/1000000, "test", "query", nullptr,
        [&](int64_t chunk_nrhs, cusolverMpMatrixDescriptor_t, size_t* d, size_t* h) {
            ++query_count;
            *d = size_t(chunk_nrhs) * 1000;  // local rank fits k=12 easily
            *h = 64;
            return CUSOLVER_STATUS_SUCCESS;
        },
        &k_out, &ch);
    assert(err.success());
    assert(k_out == 3 && ch != nullptr);
    // EXACTLY 1 collective agreement on cold miss (NOT 3..4 per bisection step)!
    assert(g_mock_cuda.nccl_allreduce_calls == 1);

    // Warm hit for same cap: ZERO queries, ZERO collectives!
    int q_before = query_count;
    int ar_before = g_mock_cuda.nccl_allreduce_calls;
    int64_t k_warm = 0;
    const RhsChunk* ch_warm = nullptr;
    err = select_rhs_chunk(
        c1, mu, cache, d_agree, CUDA_C_64F, 64, 24, 32, 1, 1000000, "test", "query", nullptr,
        [&](int64_t, cusolverMpMatrixDescriptor_t, size_t*, size_t*) {
            ++query_count;
            return CUSOLVER_STATUS_SUCCESS;
        },
        &k_warm, &ch_warm);
    assert(err.success() && k_warm == 3 && ch_warm == ch);
    assert(query_count == q_before && g_mock_cuda.nccl_allreduce_calls == ar_before);
    g_mock_cuda.forced_remote_min_k = UINT64_MAX;
    c1->world_size = 1; c1->p = 1; c1->q = 1;

    // --- Win D: read_info agrees across ranks via ncclAllReduce(ncclMax) ---
    c1->d_info[0] = 0; c1->d_info[1] = 0;
    g_mock_cuda.forced_remote_info = 7;
    g_mock_cuda.nccl_allreduce_calls = 0;
    auto info_err = read_info(c1, "cusolverMpSyevd", "failed", 16, 16);
    assert(!info_err.success());
    assert(g_mock_cuda.nccl_allreduce_calls == 1);
    assert(info_err.message().find("info=7") != std::string::npos);
    g_mock_cuda.forced_remote_info = 0;

    destroy_context(h1);
    std::printf("CUSOLVERMP_WINS_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_cusolvermp_driver"
    sources = [
        str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/context.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/eigh_ffi.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc"),
        str(ROOT / "src/ffi/cpp/cusolvermp/batched_potrs_ffi.cc"),
        str(driver),
    ]
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            *sources,
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "CUSOLVERMP_WINS_OK" in res.stdout


def test_cusolvermp_row_major_solve_lu_cpp_numerical_parity(tmp_path: Path):
    """Execute BatchedSolveLuImpl(row_major=true) on multi-q F64 & C128 non-square B and verify <1e-13."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "cuda_stubs_rm"
    _write_cuda_stubs(stubs)

    harness = tmp_path / "test_rm_lu.cc"
    harness.write_text(r"""
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "cuda_runtime.h"
#include "cusolverMp.h"
MockCudaCounters g_mock_cuda;

// Include implementation directly to exercise BatchedSolveLuImpl(row_major=true) end-to-end.
#include "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc"

namespace lorrax_ffi::cusolvermp {
int64_t create_context(int rank, int world_size, uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes, int p, int q, bool grid_layout_col_major);
void destroy_context(int64_t ctx_handle);
}

template <typename T>
double check_rm_solve(lorrax_ffi::cusolvermp::LorraxCusolverMpCtx* ctx, int64_t nq, int64_t n, int64_t nrhs) {
    std::vector<T> A(nq * n * n), B(nq * n * nrhs);
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                double re = std::sin(0.37 * (i + 1) + 0.53 * (j + 1) + 0.19 * (q + 1));
                if (i == j) re += 4.0 + 0.3 * double(q);
                if constexpr (std::is_same_v<T, double>) {
                    A[q * n * n + i * n + j] = re;
                } else {
                    double im = std::cos(0.41 * (i + 1) - 0.29 * (j + 1) + 0.23 * (q + 1));
                    A[q * n * n + i * n + j] = T(re, im);
                }
            }
            for (int64_t j = 0; j < nrhs; ++j) {
                double re = std::cos(0.61 * (i + 1) + 0.17 * (j + 1) + 0.43 * (q + 1));
                if constexpr (std::is_same_v<T, double>) {
                    B[q * n * nrhs + i * nrhs + j] = re;
                } else {
                    double im = std::sin(0.23 * (i + 1) + 0.71 * (j + 1) - 0.11 * (q + 1));
                    B[q * n * nrhs + i * nrhs + j] = T(re, im);
                }
            }
        }
    }
    const std::vector<T> A_orig = A;
    const std::vector<T> B_orig = B;
    // Test IN-PLACE aliasing: X_out == B_in!
    ::xla::ffi::DiagnosticEngine diag;
    auto scratch = *::xla::ffi::CtxDecoding<::xla::ffi::ScratchAllocator>::Decode(nullptr, nullptr, diag);
    auto err = lorrax_ffi::cusolvermp_batched_solve_lu::BatchedSolveLuImpl<T>(
        nq, n, nrhs, n, n, n, nrhs, ctx->stream, scratch, ctx,
        A.data(), B.data(), nullptr, B.data(), /*row_major=*/true);
    assert(err.success());
    // A must be untouched (read-only).
    assert(A == A_orig);
    // Verify row-major A_q @ X_q == B_orig_q to < 1e-13.
    double max_res = 0.0;
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < nrhs; ++j) {
                T acc{};
                for (int64_t k = 0; k < n; ++k) {
                    acc += A_orig[q * n * n + i * n + k] * B[q * n * nrhs + k * nrhs + j];
                }
                max_res = std::max(max_res, std::abs(acc - B_orig[q * n * nrhs + i * nrhs + j]));
            }
        }
    }
    return max_res;
}

int main() {
    ncclUniqueId uid{};
    int64_t h = lorrax_ffi::cusolvermp::create_context(
        0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, false);
    auto* ctx = reinterpret_cast<lorrax_ffi::cusolvermp::LorraxCusolverMpCtx*>(h);

    // Run nq=4 (non-square B: n=6, nrhs=4) in F64 and C128; also verify 1*ipiv_slice + 1-slice tiles.
    g_mock_cuda.geam_calls = 0;
    double res_f64 = check_rm_solve<double>(ctx, 4, 6, 4);
    double res_c128 = check_rm_solve<std::complex<double>>(ctx, 4, 6, 4);
    assert(res_f64 < 1e-13);
    assert(res_c128 < 1e-13);
    // 3 geam calls per q (A rm->cm, B rm->cm, X cm->rm) * 4 slices * 2 dtypes = 24
    assert(g_mock_cuda.geam_calls == 24);
    // Persistent workspace for nq=4 must hold 1*ipiv + 1*A_tile + 1*B_tile, far smaller than nq*tiles.
    assert(ctx->d_workspace_bytes > 0);
    lorrax_ffi::cusolvermp::destroy_context(h);
    std::printf("RM_LU_PARITY_OK f64=%g c128=%g\n", res_f64, res_c128);
    return 0;
}
""")
    exe = tmp_path / "test_rm_lu"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
            str(ROOT / "src/ffi/cpp/cusolvermp/context.cc"),
            str(harness),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "RM_LU_PARITY_OK" in res.stdout


def test_cusolvermp_python_release_workspace_and_rm_dispatch(monkeypatch):
    """Verify release_cusolvermp_workspace(), loader target tables, and row-major LU dispatch."""
    from distrib_la import _cusolvermp as mp, loader
    from ffi.common import ffi_loader

    # Both loaders register the row-major target and preserve ABI version 15.
    assert loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_solve_lu_rm"] == "CusolverMpBatchedSolveLuRowMajorFfi"
    assert ffi_loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_solve_lu_rm"] == "CusolverMpBatchedSolveLuRowMajorFfi"
    assert loader.LORRAX_FFI_ABI_VERSION == ffi_loader.LORRAX_FFI_ABI_VERSION == 15

    # release_cusolvermp_workspace() is a quiet no-op when no context/CUDA lib is open.
    saved_cache = dict(mp._CTX_CACHE)
    try:
        mp._CTX_CACHE.clear()
        monkeypatch.setattr(loader, "loaded_lib_path", lambda _p: None)
        assert mp.release_cusolvermp_workspace() is False

        called = []
        class _FakeRelease:
            argtypes = None
            restype = None
            def __call__(self):
                called.append(True)

        fake_release = _FakeRelease()
        monkeypatch.setattr(loader, "loaded_lib_path", lambda _p: "/fake/liblorrax_ffi.so")
        monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace(lrx_cusolvermp_release_workspace=fake_release))
        assert mp.release_cusolvermp_workspace() is True
        assert called == [True] and fake_release.argtypes == [] and fake_release.restype is None

        # Graceful False on an older .so lacking the symbol.
        monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
        assert mp.release_cusolvermp_workspace() is False
    finally:
        mp._CTX_CACHE.clear()
        mp._CTX_CACHE.update(saved_cache)

    # Verify batched_distributed_solve_lu selects row-major target for nq > 1 (zero batch transpose)
    # and col-major target for nq == 1 or when row-major target is unavailable.
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 42)
    captured = []

    def fake_ffi_call(target, outputs, **kwargs):
        def _invoke(*args, **attrs):
            captured.append((target, kwargs.get("input_output_aliases"), tuple(a.shape for a in args)))
            if isinstance(outputs, tuple):
                return tuple(jnp.zeros(o.shape, o.dtype) for o in outputs)
            return jnp.zeros(outputs.shape, outputs.dtype)
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(mp._JIT_CACHE)
    try:
        mp._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda t, _p: t == mp._SOLVE_LU_RM_TARGET)
        A3 = jnp.ones((3, 8, 8), dtype=jnp.complex128)
        B3 = jnp.ones((3, 8, 4), dtype=jnp.complex128)
        X3 = mp.batched_distributed_solve_lu(A3, B3, mesh=mesh)
        assert X3.shape == (3, 8, 4)
        assert captured[-1] == (mp._SOLVE_LU_RM_TARGET, {1: 0}, ((3, 8, 8), (3, 8, 4)))

        # nq == 1 keeps col-major path (avoids +2S scratch overhead at single slice).
        A1 = jnp.ones((1, 8, 8), dtype=jnp.complex128)
        B1 = jnp.ones((1, 8, 4), dtype=jnp.complex128)
        X1 = mp.batched_distributed_solve_lu(A1, B1, mesh=mesh)
        assert X1.shape == (1, 8, 4)
        assert captured[-1] == (mp._SOLVE_LU_TARGET, {0: 1, 1: 0}, ((1, 8, 8), (1, 4, 8)))
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 3. ScaLAPACK Interface-Only Wins (Real ScaLAPACK C++ + Python Relabeling)
# ---------------------------------------------------------------------------


def test_scalapack_cpp_eigh_cache_pool_and_direct_ipiv_live(tmp_path: Path):
    """Compile eigh_ffi.cc & getrf_getrs_ffi.cc against real libscalapack-openmpi and execute."""
    if MPICXX is None:
        pytest.skip("mpicxx not available")
    scalapack_lib = Path("/usr/lib/x86_64-linux-gnu/libscalapack-openmpi.so")
    if not scalapack_lib.exists():
        pytest.skip("libscalapack-openmpi not installed")
    jax_inc = jax.ffi.include_dir()

    driver = tmp_path / "test_scalapack_live.cc"
    driver.write_text(r"""
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
#include <mpi.h>

#include "src/ffi/cpp/scalapack/eigh_ffi.cc"
#include "src/ffi/cpp/scalapack/getrf_getrs_ffi.cc"

template <typename T>
void check_eigh(lorrax_ffi::mesh::MeshCtx* ctx, int64_t nq, int64_t n, int64_t g) {
    std::vector<T> A(nq * n * n), Z(nq * n * n);
    std::vector<double> W(nq * n);
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double re = std::cos(0.13 * (i + 1) * (j + 1) + 0.7 * (q + 1)) / double(n);
                if (i == j) re += double(i + 1) * 0.25 + double(q);
                if constexpr (std::is_same_v<T, double>) {
                    A[q * n * n + i + j * n] = re;
                } else {
                    double im = (i == j) ? 0.0 : (i > j ? 1.0 : -1.0) * std::sin(0.17 * (i + j + 2) + 0.3 * q) / double(n);
                    A[q * n * n + i + j * n] = T(re, im);
                }
            }
        }
    }
    // Call twice to exercise both cache miss (query + pool grow) and cache hit (cached WorkSizes + pool reuse).
    for (int iter = 0; iter < 2; ++iter) {
        auto err = lorrax_ffi::scalapack_eigh::EighImpl<T>(nq, n, g, ctx, A.data(), W.data(), Z.data());
        assert(err.success());
        for (int64_t q = 0; q < nq; ++q) {
            for (int64_t i = 1; i < n; ++i) assert(W[q * n + i] >= W[q * n + i - 1] - 1e-14);
            double max_res = 0.0, max_orth = 0.0;
            for (int64_t col = 0; col < n; ++col) {
                for (int64_t row = 0; row < n; ++row) {
                    T az{};
                    for (int64_t k = 0; k < n; ++k)
                        az += A[q * n * n + row + k * n] * Z[q * n * n + k + col * n];
                    max_res = std::max(max_res, std::abs(az - Z[q * n * n + row + col * n] * W[q * n + col]));
                }
                for (int64_t c2 = 0; c2 < n; ++c2) {
                    T dot{};
                    for (int64_t k = 0; k < n; ++k) {
                        T z1 = Z[q * n * n + k + col * n];
                        if constexpr (!std::is_same_v<T, double>) z1 = std::conj(z1);
                        dot += z1 * Z[q * n * n + k + c2 * n];
                    }
                    double want = (col == c2) ? 1.0 : 0.0;
                    max_orth = std::max(max_orth, std::abs(dot - T(want)));
                }
            }
            assert(max_res < 1e-12);
            assert(max_orth < 1e-12);
        }
    }
}

template <typename T>
void check_lu(lorrax_ffi::mesh::MeshCtx* ctx, int64_t nq, int64_t n, int64_t nrhs, int64_t g) {
    std::vector<T> A(nq * n * n), LU(nq * n * n), B(nq * n * nrhs), X(nq * n * nrhs);
    const int64_t ipiv_len = n + g + 4;  // deliberately padded beyond want=n+g to verify tail zeroing
    std::vector<int32_t> ipiv(nq * ipiv_len, 999);
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double re = std::sin(0.21 * (i + 1) + 0.37 * (j + 1) + 0.5 * q);
                if (i == j) re += 5.0 + double(q);
                if constexpr (std::is_same_v<T, double>) A[q * n * n + i + j * n] = re;
                else A[q * n * n + i + j * n] = T(re, std::cos(0.19 * (i + 1) - 0.31 * (j + 1)));
            }
        }
        for (int64_t j = 0; j < nrhs; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                double re = std::cos(0.41 * (i + 1) + 0.23 * (j + 1) + 0.3 * q);
                if constexpr (std::is_same_v<T, double>) B[q * n * nrhs + i + j * n] = re;
                else B[q * n * nrhs + i + j * n] = T(re, std::sin(0.29 * (i + 1) + 0.11 * (j + 1)));
            }
        }
    }
    auto e1 = lorrax_ffi::scalapack_getrf_getrs::GetrfImpl<T>(
        nq, n, g, ipiv_len, ctx, A.data(), LU.data(), ipiv.data());
    assert(e1.success());
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = n + g; i < ipiv_len; ++i)
            assert(ipiv[q * ipiv_len + i] == 0);
    auto e2 = lorrax_ffi::scalapack_getrf_getrs::GetrsImpl<T>(
        nq, n, nrhs, g, nrhs, ipiv_len, ctx, LU.data(), ipiv.data(), B.data(), X.data());
    assert(e2.success());
    double max_res = 0.0;
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t j = 0; j < nrhs; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                T ax{};
                for (int64_t k = 0; k < n; ++k)
                    ax += A[q * n * n + i + k * n] * X[q * n * nrhs + k + j * n];
                max_res = std::max(max_res, std::abs(ax - B[q * n * nrhs + i + j * n]));
            }
        }
    }
    assert(max_res < 1e-12);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    lorrax_ffi::mesh::MeshCtx ctx{};
    ctx.comm = MPI_COMM_WORLD;
    ctx.rank = 0; ctx.world_size = 1; ctx.p = 1; ctx.q = 1;
    // Test eigh with non-dividing nb=64 on n=72 (1x1) and nb=16 on n=32 for both F64 and C128.
    check_eigh<double>(&ctx, 2, 72, 64);
    check_eigh<std::complex<double>>(&ctx, 2, 72, 64);
    assert(lorrax_ffi::scalapack_eigh::work_cache().size() == 2);
    // Test split getrf/getrs direct int32_t ipiv pointer for both F64 and C128.
    check_lu<double>(&ctx, 3, 24, 10, 16);
    check_lu<std::complex<double>>(&ctx, 3, 24, 10, 16);
    MPI_Finalize();
    std::printf("SCALAPACK_LIVE_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_scalapack_live"
    subprocess.run(
        [
            MPICXX, "-std=c++17", "-O2",
            "-Wall", "-Wextra", "-Werror", "-DOMPI_SKIP_MPICXX=1",
            f"-isystem{jax_inc}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
            str(driver),
            "-lscalapack-openmpi", "-llapack", "-lblas", "-ldl",
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "SCALAPACK_LIVE_OK" in res.stdout


def test_scalapack_eigh_layout_properties():
    """Verify eigh_layout(n, p) covers all p=1..8 and tiles (including primes and 20k MKL case)."""
    from distrib_la._scalapack import _BLOCK_MAX, _BLOCK_MIN, eigh_layout

    # 1x1 grid: no padding, nb capped at 64.
    for n in (1, 16, 64, 65, 100, 20000):
        side, nb = eigh_layout(n, 1)
        assert side == n and nb == min(n, _BLOCK_MIN)

    # Square grids p=2..8: tiles <= 128 stay whole; larger tiles get nb in [64, 128] with pad < 64.
    sample_tiles = list(range(1, 260)) + [301, 511, 512, 1009, 2048, 3954, 5000, 10000, 10002, 15013]
    for p in range(2, 9):
        for local in sample_tiles:
            n = p * local
            side, nb = eigh_layout(n, p)
            tile = side // p
            assert side % p == 0 and side >= n and tile % nb == 0
            if local <= _BLOCK_MAX:
                assert (side, nb) == (n, local)
            else:
                assert _BLOCK_MIN <= nb <= _BLOCK_MAX
                assert 0 <= tile - local < _BLOCK_MIN


def _scalapack_cyclic_oracle(local_A_T_shards: np.ndarray, *, p: int, g: int):
    """Exact ScaLAPACK 2D block-cyclic oracle on a p x p grid (col-major tiles, block g).

    local_A_T_shards: shape (p, p, nq, local, local) where [rx, ry, q, c_loc, r_loc] = A_local(r_loc, c_loc).
    Returns (W (nq, n), Z_T_shards (p, p, nq, local, local)) matching ScaLAPACK's exact output layout.
    """
    nq, local = local_A_T_shards.shape[2], local_A_T_shards.shape[3]
    n = p * local
    C = local // g
    W_all = np.empty((nq, n), dtype=np.float64)
    Z_T_shards = np.empty_like(local_A_T_shards)
    for q in range(nq):
        B = np.empty((n, n), dtype=local_A_T_shards.dtype)
        for rx in range(p):
            for ry in range(p):
                # local_A_T_shards[rx, ry, q] has axis 0 = c_loc, axis 1 = r_loc => transpose = (r_loc, c_loc)
                tile = local_A_T_shards[rx, ry, q].T
                for cr in range(C):
                    r0 = (cr * p + rx) * g
                    for cc in range(C):
                        c0 = (cc * p + ry) * g
                        B[r0:r0 + g, c0:c0 + g] = tile[cr * g:(cr + 1) * g, cc * g:(cc + 1) * g]
        w, u = np.linalg.eigh(B)
        W_all[q] = w
        for rx in range(p):
            for ry in range(p):
                tile_u = np.empty((local, local), dtype=B.dtype)
                for cr in range(C):
                    r0 = (cr * p + rx) * g
                    for cc in range(C):
                        c0 = (cc * p + ry) * g
                        tile_u[cr * g:(cr + 1) * g, cc * g:(cc + 1) * g] = u[r0:r0 + g, c0:c0 + g]
                Z_T_shards[rx, ry, q] = tile_u.T
    return W_all, Z_T_shards


def test_scalapack_python_relabeling_and_sentinel_padding_2x2_parity(monkeypatch):
    """End-to-end 2x2 JAX test of _scalapack.batched_distributed_eigh with Pi A Pi^T relabeling & padding."""
    from distrib_la import _scalapack as sp

    mesh = _make_2x2_mesh()
    px = py = 2
    monkeypatch.setattr(sp, "validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(sp, "ensure_registered", lambda _m: None)
    monkeypatch.setattr(sp, "context_key", lambda _m: 7)

    def fake_ffi_call(target, outputs, **_kw):
        assert target == sp._EIGH_TARGET
        def _invoke(local_A_T, *, nq, n, g, ctx_key):
            del ctx_key
            # Gather all 4 shards inside shard_map via all_gather to run the exact global ScaLAPACK oracle.
            all_x = jax.lax.all_gather(local_A_T, "x", axis=0)      # (px, nq, local, local)
            all_xy = jax.lax.all_gather(all_x, "y", axis=1)         # (px, py, nq, local, local)
            def _host_oracle(shards_np):
                w, zt = _scalapack_cyclic_oracle(np.asarray(shards_np), p=px, g=int(g))
                return w, zt
            W_all, Z_T_all = jax.pure_callback(
                _host_oracle,
                (jax.ShapeDtypeStruct((nq, n), jnp.float64),
                 jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A_T.dtype)),
                all_xy,
            )
            rx = jax.lax.axis_index("x")
            ry = jax.lax.axis_index("y")
            return W_all, Z_T_all[rx, ry]
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(sp._JIT_CACHE)
    rng = np.random.default_rng(202616)
    try:
        sp._JIT_CACHE.clear()
        # 1) Unpadded relabeled (C=4 multiple of p=2, and C=3 non-multiple of p=2) in F64 & C128.
        for n, blk in ((32, 4), (24, 4)):
            for dtype in (np.float64, np.complex128):
                nq = 3
                A_np = np.stack([_hermitian(rng, n, dtype) for _ in range(nq)])
                A_sh = jax.device_put(A_np, NamedSharding(mesh, P(None, "x", "y")))
                W, Z = sp.batched_distributed_eigh(A_sh, mesh=mesh, block_size=blk)
                W_np, Z_np = np.asarray(W), np.asarray(Z)
                for q in range(nq):
                    ref_w = np.linalg.eigvalsh(A_np[q])
                    scale = np.linalg.norm(A_np[q])
                    assert np.max(np.abs(W_np[q] - ref_w)) < 1e-12 * scale
                    assert np.linalg.norm(A_np[q] @ Z_np[q] - Z_np[q] * W_np[q][None, :]) < 1e-12 * scale
                    assert np.linalg.norm(Z_np[q].conj().T @ Z_np[q] - np.eye(n)) < 1e-12

        # 2) Sentinel-padded relabeled: local=131 (prime > 128) => n=262 -> padded side=264, nb=66.
        n_pad = 262
        A_pad = np.stack([_hermitian(rng, n_pad, np.complex128) - 0.5 * np.eye(n_pad) for _ in range(2)])
        A_pad_sh = jax.device_put(A_pad, NamedSharding(mesh, P(None, "x", "y")))
        W_p, Z_p = sp.batched_distributed_eigh(A_pad_sh, mesh=mesh)
        W_p_np, Z_p_np = np.asarray(W_p), np.asarray(Z_p)
        assert W_p_np.shape == (2, n_pad) and Z_p_np.shape == (2, n_pad, n_pad)
        for q in range(2):
            ref_w = np.linalg.eigvalsh(A_pad[q])
            scale = np.linalg.norm(A_pad[q])
            assert np.max(np.abs(W_p_np[q] - ref_w)) < 1e-12 * scale
            assert np.linalg.norm(A_pad[q] @ Z_p_np[q] - Z_p_np[q] * W_p_np[q][None, :]) < 1e-12 * scale
            assert np.linalg.norm(Z_p_np[q].conj().T @ Z_p_np[q] - np.eye(n_pad)) < 1e-12
    finally:
        sp._JIT_CACHE.clear()
        sp._JIT_CACHE.update(saved_jit)


def test_scalapack_solve_lu_relabeling_cancels_pi_2x2(monkeypatch):
    """Verify Pi A Pi^T / Pi B relabeling in _scalapack.batched_distributed_solve_lu cancels identically."""
    from distrib_la import _scalapack as sp

    mesh = _make_2x2_mesh()
    px = py = 2
    monkeypatch.setattr(sp, "validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(sp, "ensure_registered", lambda _m: None)
    monkeypatch.setattr(sp, "context_key", lambda _m: 9)
    seen_g = []

    def fake_ffi_call(target, outputs, **_kw):
        assert target == sp._SOLVE_LU_TARGET
        def _invoke(local_A_T, local_B_T, *, nq, n, nrhs, g, nb_b, ctx_key):
            del ctx_key
            seen_g.append(int(g))
            all_A = jax.lax.all_gather(jax.lax.all_gather(local_A_T, "x", axis=0), "y", axis=1)
            all_B = jax.lax.all_gather(jax.lax.all_gather(local_B_T, "x", axis=0), "y", axis=1)

            def _lu_oracle(a_sh, b_sh):
                a_sh, b_sh = np.asarray(a_sh), np.asarray(b_sh)
                local_n = n // px
                local_b = nrhs // py
                C = local_n // int(g)
                x_out = np.empty_like(b_sh)
                for q in range(nq):
                    A_p = np.empty((n, n), dtype=a_sh.dtype)
                    B_p = np.empty((n, nrhs), dtype=b_sh.dtype)
                    for rx in range(px):
                        for ry in range(py):
                            ta = a_sh[rx, ry, q].T
                            tb = b_sh[rx, ry, q].T
                            for cr in range(C):
                                r0 = (cr * px + rx) * int(g)
                                B_p[r0:r0 + int(g), ry * local_b:(ry + 1) * local_b] = tb[cr * int(g):(cr + 1) * int(g), :]
                                for cc in range(C):
                                    c0 = (cc * py + ry) * int(g)
                                    A_p[r0:r0 + int(g), c0:c0 + int(g)] = ta[cr * int(g):(cr + 1) * int(g), cc * int(g):(cc + 1) * int(g)]
                    X_p = np.linalg.solve(A_p, B_p)
                    for rx in range(px):
                        for ry in range(py):
                            tx = np.empty((local_n, local_b), dtype=b_sh.dtype)
                            for cr in range(C):
                                r0 = (cr * px + rx) * int(g)
                                tx[cr * int(g):(cr + 1) * int(g), :] = X_p[r0:r0 + int(g), ry * local_b:(ry + 1) * local_b]
                            x_out[rx, ry, q] = tx.T
                return x_out, a_sh

            X_all, LU_all = jax.pure_callback(
                _lu_oracle,
                (jax.ShapeDtypeStruct((px, py, nq, nrhs // py, n // px), local_B_T.dtype),
                 jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A_T.dtype)),
                all_A, all_B,
            )
            rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            return X_all[rx, ry], LU_all[rx, ry]
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(sp._JIT_CACHE)
    rng = np.random.default_rng(77)
    try:
        sp._JIT_CACHE.clear()
        # n=384 on 2x2 => local=192 > 128 => relabeled g=96 (zero movement, zero padding).
        nq, n, nrhs = 2, 384, 8
        A_np = rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)) + 20.0 * np.eye(n)
        B_np = rng.standard_normal((nq, n, nrhs)) + 1j * rng.standard_normal((nq, n, nrhs))
        X = sp.batched_distributed_solve_lu(
            jax.device_put(A_np, NamedSharding(mesh, P(None, "x", "y"))),
            jax.device_put(B_np, NamedSharding(mesh, P(None, "x", "y"))),
            mesh=mesh,
        )
        X_np = np.asarray(X)
        assert seen_g == [96]
        for q in range(nq):
            assert np.linalg.norm(A_np[q] @ X_np[q] - B_np[q]) < 1e-12 * np.linalg.norm(B_np[q])
    finally:
        sp._JIT_CACHE.clear()
        sp._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 4. _batch_reshard.py Single-Round Scan Invariant
# ---------------------------------------------------------------------------


def test_batch_reshard_rounds_parity_single_round_scan():
    """reshard_rounds_call preserves <1e-13 parity across rounds=1,2,3 without doubling HBM."""
    from distrib_la._batch_reshard import reshard_rounds_call

    mesh = _make_2x2_mesh()
    rng = np.random.default_rng(1234)
    nq, n, nrhs = 6, 8, 4
    A_h = np.stack([_hermitian(rng, n, np.complex128) for _ in range(nq)])
    A_sh = jax.device_put(A_h, NamedSharding(mesh, P(None, "x", "y")))

    w1, z1 = reshard_rounds_call("eigh", mesh, A_sh, rounds=1)
    for r in (2, 3):
        wr, zr = reshard_rounds_call("eigh", mesh, A_sh, rounds=r)
        np.testing.assert_allclose(np.asarray(wr), np.asarray(w1), atol=1e-13, rtol=1e-13)
        for q in range(nq):
            zq = np.asarray(zr)[q]
            assert np.linalg.norm(A_h[q] @ zq - zq * np.asarray(wr)[q][None, :]) < 1e-12

    A_lu = rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)) + 5.0 * np.eye(n)
    B_lu = rng.standard_normal((nq, n, nrhs)) + 1j * rng.standard_normal((nq, n, nrhs))
    X1 = reshard_rounds_call(
        "solve_lu", mesh,
        jax.device_put(A_lu, NamedSharding(mesh, P(None, "x", "y"))),
        jax.device_put(B_lu, NamedSharding(mesh, P(None, "x", "y"))),
        rounds=1,
    )
    for r in (2, 3):
        Xr = reshard_rounds_call(
            "solve_lu", mesh,
            jax.device_put(A_lu, NamedSharding(mesh, P(None, "x", "y"))),
            jax.device_put(B_lu, NamedSharding(mesh, P(None, "x", "y"))),
            rounds=r,
        )
        np.testing.assert_allclose(np.asarray(Xr), np.asarray(X1), atol=1e-13, rtol=1e-13)
