"""Workstream C2 & D CPU + mock-CUDA C++ unit tests.

Covers:
  - C2a: prime-``blk`` RHS chunking (``select_rhs_chunk``, ``BatchedSolveLuImpl``,
    ``BatchedGetrsImpl``, ``BatchedPotrsImpl``), ``_get_w_solve_fn`` ``chunk_room``
    posting, and ``_complete_ordered`` / ``_complete_ordered_self`` / ``_complete_ordered_pair``
    buffer donation & bit-exact parity.
  - C2b: 1-q streaming ``unpack_operator`` into ``SlabIO``, coalesced single
    rank-0 HDF5 commit in ``persist_w0_and_head``, and ``mpa.model`` donation/consume.
  - D1: ``BatchedEighImpl`` async ``h_workspace`` reuse event guard,
    ``lrx_lu_workspace_bytes`` collective cap agreement, and
    ``fourier_plan_cuda_ffi.cc`` per-device mutex cuBLAS handle + XLA scratch
    workspace bind/detach.
  - D2: registration and wiring of the 4 ROCm ``kdft/`` FFI symbols
    (``KDftKconvChiUnfoldQFfi``, ``KDftKconvKleadUnfoldWParentFfi``,
    ``KDftKconvParentConjFfi``, ``KDftKconvPlaneConjFfi``).
  - Sharded transpose safety in ``ppm_accumulators`` and ``qsgw_head``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[2]
CXX = shutil.which("g++")


def _mesh2x2() -> Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("requires 4 host CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _write_extended_cuda_stubs(stub_dir: Path) -> None:
    """Minimal mock CUDA/cuBLAS/cuFFT/cuSOLVERMp/NCCL headers for C++ verification."""
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "nvtx3").mkdir(exist_ok=True)
    (stub_dir / "nvtx3" / "nvToolsExt.h").write_text(
        "#pragma once\n"
        "inline void nvtxRangePushA(const char*) {}\n"
        "inline void nvtxRangePop() {}\n"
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
constexpr int cudaSuccess = 0;
constexpr int cudaErrorMemoryAllocation = 2;
constexpr int cudaErrorNotReady = 600;
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaEventDisableTiming = 2;
enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
};
enum cudaDataType_t { CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_C_32F = 4, CUDA_C_64F = 5 };
using cudaDataType = cudaDataType_t;
enum cudaDeviceAttr {
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrMaxThreadsPerMultiProcessor = 39,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};

struct MockCudaCounters {
    int malloc_calls = 0;
    int free_calls = 0;
    int stream_sync_calls = 0;
    int event_record_calls = 0;
    int event_sync_calls = 0;
    int nccl_allreduce_calls = 0;
    int getrf_calls = 0;
    int getrs_calls = 0;
    int potrs_calls = 0;
    int syevd_calls = 0;
    int geam_calls = 0;
    int cublas_create_calls = 0;
    int cublas_set_ws_calls = 0;
    int cublas_detach_ws_calls = 0;
    int cublas_gemm_calls = 0;
    size_t last_cublas_ws_bytes = 0;
    void* last_cublas_ws_ptr = nullptr;
    int forced_remote_info = 0;
    uint64_t forced_remote_min = UINT64_MAX;
    size_t last_getrs_ws_passed = 0;
};
extern MockCudaCounters g_mock_cuda;

inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
inline const char* cudaGetErrorString(cudaError_t) { return "no error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
    *s = std::malloc(8); return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { std::free(s); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
    ++g_mock_cuda.stream_sync_calls; return cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) {
    *e = std::malloc(8); return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { std::free(e); return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {
    ++g_mock_cuda.event_record_calls; return cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) {
    ++g_mock_cuda.event_sync_calls; return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
    ++g_mock_cuda.malloc_calls;
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : 2;
}
template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p) {
    if (p) ++g_mock_cuda.free_calls;
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { *p = std::malloc(n ? n : 1); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
    *v = (a == cudaDevAttrComputeCapabilityMajor) ? 8 : 0; return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) { if (p && n) std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
    if (p && n) std::memset(p, v, n); return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (dst && src && n) std::memcpy(dst, src, n); return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    if (dst && src && n) std::memcpy(dst, src, n); return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
    return cudaSuccess;
}
""")
    (stub_dir / "cuda_runtime_api.h").write_text('#pragma once\n#include "cuda_runtime.h"\n')
    (stub_dir / "cuda.h").write_text(r"""
#pragma once
using CUresult = int;
using CUfunction = void*;
using CUmodule = void*;
using CUcontext = void*;
using CUstream = void*;
enum CUfunction_attribute {
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8,
};
constexpr int CUDA_SUCCESS = 0;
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
inline cuDoubleComplex make_cuDoubleComplex(double r, double i) { return {r, i}; }

inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
    ++g_mock_cuda.cublas_create_calls;
    *h = std::malloc(8);
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { std::free(h); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t, cublasPointerMode_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void* ptr, size_t bytes) {
    if (ptr == nullptr && bytes == 0) {
        ++g_mock_cuda.cublas_detach_ws_calls;
    } else {
        ++g_mock_cuda.cublas_set_ws_calls;
        g_mock_cuda.last_cublas_ws_ptr = ptr;
        g_mock_cuda.last_cublas_ws_bytes = bytes;
    }
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasZgemm(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int m, int n, int,
    const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int,
    const cuDoubleComplex*, cuDoubleComplex* C, int ldc) {
    ++g_mock_cuda.cublas_gemm_calls;
    if (C && m > 0 && n > 0) std::memset(C, 0, size_t(ldc) * size_t(n) * sizeof(cuDoubleComplex));
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasZgemmStridedBatched(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const cuDoubleComplex*, const cuDoubleComplex*, int, long long, const cuDoubleComplex*, int, long long,
    const cuDoubleComplex*, cuDoubleComplex*, int, long long, int) {
    ++g_mock_cuda.cublas_gemm_calls;
    return CUBLAS_STATUS_SUCCESS;
}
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
    const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex* C, int ldc) {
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
    return CUBLAS_STATUS_SUCCESS;
}
""")
    (stub_dir / "cufft.h").write_text(r"""
#pragma once
#include "cublas_v2.h"
using cufftHandle = int;
using cufftResult = int;
using cufftDoubleComplex = cuDoubleComplex;
constexpr int CUFFT_SUCCESS = 0;
constexpr int CUFFT_Z2Z = 0x69;
constexpr int CUFFT_FORWARD = -1;
constexpr int CUFFT_INVERSE = 1;
inline cufftResult cufftCreate(cufftHandle* h) { static int next = 1; *h = next++; return CUFFT_SUCCESS; }
inline cufftResult cufftDestroy(cufftHandle) { return CUFFT_SUCCESS; }
inline cufftResult cufftSetAutoAllocation(cufftHandle, int) { return CUFFT_SUCCESS; }
inline cufftResult cufftMakePlanMany(cufftHandle, int, int*, int*, int, int, int*, int, int, int, int, size_t* ws) {
    *ws = 4096; return CUFFT_SUCCESS;
}
inline cufftResult cufftSetStream(cufftHandle, cudaStream_t) { return CUFFT_SUCCESS; }
inline cufftResult cufftSetWorkArea(cufftHandle, void*) { return CUFFT_SUCCESS; }
inline cufftResult cufftExecZ2Z(cufftHandle, cufftDoubleComplex*, cufftDoubleComplex*, int) { return CUFFT_SUCCESS; }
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
        for (size_t i = 0; i < count; ++i)
            r[i] = (op == ncclMax) ? std::max(s[i], g_mock_cuda.forced_remote_info) : s[i];
    } else if (dt == ncclUint64) {
        const uint64_t* s = static_cast<const uint64_t*>(sendbuf);
        uint64_t* r = static_cast<uint64_t*>(recvbuf);
        for (size_t i = 0; i < count; ++i) {
            if (op == ncclMin && g_mock_cuda.forced_remote_min != UINT64_MAX)
                r[i] = std::min(s[i], g_mock_cuda.forced_remote_min);
            else
                r[i] = s[i];
        }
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
    *d = size_t(n) * 64; *h = 128; return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpSyevd(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, void*, size_t, void*, size_t, int* info) {
    ++g_mock_cuda.syevd_calls;
    if (info) *info = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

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
    int rc = (dt == CUDA_R_64F)
        ? mock_getrf_cm<double>(n, static_cast<double*>(A), descA->lld, ipiv)
        : mock_getrf_cm<std::complex<double>>(n, static_cast<std::complex<double>*>(A), descA->lld, ipiv);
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
    void*, size_t ws_d, void*, size_t, int* info) {
    ++g_mock_cuda.getrs_calls;
    g_mock_cuda.last_getrs_ws_passed = ws_d;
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


# ===========================================================================
# C2a + D1: C++ compile & behavioral tests (cusolvermp + fourier_plan_cuda)
# ===========================================================================

def test_cusolvermp_prime_blk_eigh_race_and_workspace_agree_cpp(tmp_path: Path):
    """Compile and execute prime-blk chunking, BatchedEighImpl h_ws sync, and lrx_lu_workspace_bytes agree."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "cuda_stubs"
    _write_extended_cuda_stubs(stubs)

    driver = tmp_path / "test_w21_cusolvermp.cc"
    driver.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_runtime.h"
#include "cusolverMp.h"
#include "src/ffi/cpp/cusolvermp/ctx.h"
#include "src/ffi/cpp/cusolvermp/mp_plan_cache.h"

// Include implementations directly in one TU so we can exercise internal Impl functions
// alongside the extern "C" entry points under -Wall -Wextra -Werror.
#include "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc"
#include "src/ffi/cpp/cusolvermp/batched_potrs_ffi.cc"
#include "src/ffi/cpp/cusolvermp/eigh_ffi.cc"

MockCudaCounters g_mock_cuda;

namespace lorrax_ffi::cusolvermp {
int64_t create_context(int rank, int world_size, uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes, int p, int q, bool grid_layout_col_major);
void destroy_context(int64_t ctx_handle);
cudaError_t transpose_inplace_square_f64(int64_t n, double* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
cudaError_t transpose_inplace_square_c128(int64_t n, std::complex<double>* data, cudaStream_t) {
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j)
            std::swap(data[i * n + j], data[j * n + i]);
    return cudaSuccess;
}
}

using namespace lorrax_ffi::cusolvermp;

// Minimal ScratchAllocator backed by malloc via a mock XLA_FFI_Api.
struct TestScratch {
    XLA_FFI_Api api{};
    xla::ffi::DiagnosticEngine diag;
    static XLA_FFI_Error* alloc_fn(XLA_FFI_DeviceMemory_Allocate_Args* args) {
        args->data = std::malloc(args->size ? args->size : 1);
        return nullptr;
    }
    static XLA_FFI_Error* free_fn(XLA_FFI_DeviceMemory_Free_Args* args) {
        std::free(args->data);
        return nullptr;
    }
    TestScratch() {
        api.struct_size = XLA_FFI_Api_STRUCT_SIZE;
        api.XLA_FFI_DeviceMemory_Allocate = &alloc_fn;
        api.XLA_FFI_DeviceMemory_Free = &free_fn;
    }
    xla::ffi::ScratchAllocator make() {
        return *xla::ffi::CtxDecoding<xla::ffi::ScratchAllocator>::Decode(&api, nullptr, diag);
    }
};

int main() {
    ncclUniqueId uid{};
    int64_t h = create_context(0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, false);
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(h);

    // 1. Prime blk = 47: must pick k = 15, rem_k = 2 (NOT k = 1 -> 47 chunks!)
    {
        RhsChunkCache cache;
        std::mutex mu;
        uint64_t d_agree[2] = {0, 0};
        int64_t k = 0, rem_k = -1;
        const RhsChunk* ch = nullptr;
        const RhsChunk* rem = nullptr;
        // Py = 1, nb_b = 1, nrhs = 47 => blk = 47 (prime).
        // d_ws(k) = k * 1000; cap = 15500 => widest k <= 15 => k = 15, rem_k = 47 % 15 = 2.
        auto err = select_rhs_chunk(
            ctx, mu, cache, d_agree, CUDA_C_64F, /*n=*/64, /*nrhs=*/47, /*mb_b=*/64, /*nb_b=*/1,
            /*cap=*/15500, "prime47", "query", nullptr,
            [&](int64_t chunk_nrhs, cusolverMpMatrixDescriptor_t, size_t* d, size_t* hw) {
                *d = size_t(chunk_nrhs) * 1000;
                *hw = 64;
                return CUSOLVER_STATUS_SUCCESS;
            },
            &k, &ch, &rem_k, &rem);
        assert(err.success());
        assert(k == 15 && rem_k == 2);
        assert(ch != nullptr && rem != nullptr);
        assert(ch->descB->n == 15 && rem->descB->n == 2);
        assert((47 / k) + (rem_k > 0 ? 1 : 0) == 4);  // 4 chunks vs 47!

        // Warm hit returns identical main & remainder chunk pointers.
        int64_t kw = 0, rw = -1;
        const RhsChunk* chw = nullptr;
        const RhsChunk* remw = nullptr;
        err = select_rhs_chunk(
            ctx, mu, cache, d_agree, CUDA_C_64F, 64, 47, 64, 1, 15500, "prime47", "query", nullptr,
            [&](int64_t, cusolverMpMatrixDescriptor_t, size_t*, size_t*) {
                assert(false && "warm hit must not re-query");
                return CUSOLVER_STATUS_SUCCESS;
            },
            &kw, &chw, &rw, &remw);
        assert(err.success() && kw == 15 && rw == 2 && chw == ch && remw == rem);
        for (auto& kv : cache.chunks) cusolverMpDestroyMatrixDesc(kv.second.descB);
    }

    // 2. Numerical parity of BatchedSolveLuImpl (row_major=true & false) and BatchedGetrsImpl
    //    on prime blk = 13 (n = 8, nrhs = 13, nb_b = 1) with cap forcing k = 5, rem_k = 3 (3 chunks!).
    {
        const int64_t n = 8, nrhs = 13;
        // mock Getrs_bufferSize returns n * chunk_nrhs * 1024 = 8192 * k.
        // Posting cap = 5 * 8192 + 100 forces k = 5, rem_k = 3 (3 chunks: 5 + 5 + 3 = 13).
        assert(lrx_lu_getrs_room(n, nrhs, 5 * 8192 + 100) == 0);
        std::vector<std::complex<double>> A_rm(n * n), B_rm(n * nrhs), X_rm(n * nrhs);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                A_rm[i * n + j] = (i == j)
                    ? std::complex<double>(6.0 + 0.3 * i, 0.2 * i)
                    : std::complex<double>(0.07 * (i - j), -0.05 * (i + j + 1));
            }
            for (int64_t j = 0; j < nrhs; ++j) {
                B_rm[i * nrhs + j] = std::complex<double>(0.5 + 0.1 * i - 0.03 * j, 0.2 * j - 0.04 * i);
            }
        }
        TestScratch ts;
        auto sc = ts.make();
        g_mock_cuda.getrs_calls = 0;
        auto err = lorrax_ffi::cusolvermp_batched_solve_lu::BatchedSolveLuImpl<std::complex<double>>(
            /*nq=*/1, n, nrhs, n, n, n, /*nb_b=*/1,
            ctx->stream, sc, ctx, A_rm.data(), B_rm.data(), nullptr, X_rm.data(), /*row_major=*/true);
        assert(err.success());
        assert(g_mock_cuda.getrs_calls == 3);  // 5 + 5 + 3 = 13, NOT 13 calls!
        // Verify A * X == B to < 1e-13 across ALL 13 columns including the 3 remainder columns.
        double max_err = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < nrhs; ++j) {
                std::complex<double> ax(0.0, 0.0);
                for (int64_t k = 0; k < n; ++k) ax += A_rm[i * n + k] * X_rm[k * nrhs + j];
                max_err = std::max(max_err, std::abs(ax - B_rm[i * nrhs + j]));
            }
        }
        assert(max_err < 1e-13);

        // Split getrf + getrs on same prime blk = 13 (col-major tiles).
        std::vector<std::complex<double>> A_cm(n * n), LU_cm(n * n), B_cm(n * nrhs), X_cm(n * nrhs);
        std::vector<int64_t> ipiv(2 * n, 0);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) A_cm[i + j * n] = A_rm[i * n + j];
            for (int64_t j = 0; j < nrhs; ++j) B_cm[i + j * n] = B_rm[i * nrhs + j];
        }
        err = lorrax_ffi::cusolvermp_batched_solve_lu::BatchedGetrfImpl<std::complex<double>>(
            1, n, n, n, 2 * n, ctx->stream, sc, ctx, A_cm.data(), LU_cm.data(), ipiv.data());
        assert(err.success());
        g_mock_cuda.getrs_calls = 0;
        err = lorrax_ffi::cusolvermp_batched_solve_lu::BatchedGetrsImpl<std::complex<double>>(
            1, n, nrhs, n, n, n, 1, 2 * n, ctx->stream, sc, ctx, LU_cm.data(), ipiv.data(), B_cm.data(), X_cm.data());
        assert(err.success());
        assert(g_mock_cuda.getrs_calls == 3);
        double max_err_cm = 0.0;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < nrhs; ++j)
                max_err_cm = std::max(max_err_cm, std::abs(X_cm[i + j * n] - X_rm[i * nrhs + j]));
        assert(max_err_cm < 1e-13);

        // BatchedPotrsImpl on same prime blk = 13: also 3 chunks (5 + 5 + 3)!
        g_mock_cuda.potrs_calls = 0;
        err = lorrax_ffi::cusolvermp_batched_potrs::BatchedPotrsImpl<std::complex<double>>(
            1, n, nrhs, n, n, n, 1, ctx->stream, ctx, sc, LU_cm.data(), B_cm.data(), X_cm.data());
        assert(err.success());
        assert(g_mock_cuda.potrs_calls == 3);
        assert(lrx_lu_getrs_room(n, nrhs, -1) == 0);
    }

    // 3. D1: BatchedEighImpl async h_workspace reuse race guard.
    {
        const int64_t n = 4;
        std::vector<double> A(n * n, 1.0), W(n, 0.0), Q(n * n, 0.0);
        std::vector<int> infos(1, 0);
        TestScratch ts;
        auto sc = ts.make();
        // Drain any h_workspace event left in-flight by Section 2's async LU/Potrs calls.
        assert(ensure_host_workspace(ctx, 64).success());
        int rec_before = g_mock_cuda.event_record_calls;
        int sync_before = g_mock_cuda.event_sync_calls;
        auto err = BatchedEighImpl<double>(
            1, n, n, n, true, ctx->stream, sc, ctx, A.data(), W.data(), Q.data(), infos.data());
        assert(err.success());
        // BatchedEighImpl recorded the async h_workspace event (plus cross-stream events).
        assert(g_mock_cuda.event_record_calls > rec_before);
        assert(g_mock_cuda.event_sync_calls == sync_before);  // still async!

        // Next caller needing h_workspace <= current capacity MUST synchronize on ready_ev once.
        assert(ensure_host_workspace(ctx, 64).success());
        assert(g_mock_cuda.event_sync_calls == sync_before + 1);

        // Subsequent reuse with no intervening async eigh MUST NOT stall again.
        assert(ensure_host_workspace(ctx, 64).success());
        assert(g_mock_cuda.event_sync_calls == sync_before + 1);
    }

    // 4. D1: lrx_lu_workspace_bytes must collectively agree cap via ncclMin on multi-rank grids.
    {
        ctx->world_size = 4;
        ctx->p = 2;
        ctx->q = 2;
        // n = 16, nrhs = 26, Py = 2 => B_local_cols = 13, nb_b = 1 => blk = 13.
        // Local rank posts huge room (100 MiB), remote rank caps via forced_remote_min to 6 * 16 * 2 * 1024 = 196608.
        assert(lrx_lu_getrs_room(16, 26, 100 << 20) == 0);
        g_mock_cuda.nccl_allreduce_calls = 0;
        g_mock_cuda.forced_remote_min = 6ULL * 16ULL * 2ULL * 1024ULL;  // fits k=6 (d_ws=196608), not k=7
        uint64_t dev_b = 0, host_b = 0;
        int rc = lrx_lu_workspace_bytes(h, 16, 26, 8, 8, 8, 1, 1, &dev_b, &host_b);
        assert(rc == 0);
        // Must have run collective agreement for cap (and k): >= 2 ncclAllReduce calls!
        assert(g_mock_cuda.nccl_allreduce_calls >= 2);
        // Expected d_ws_f (16*64=1024) + d_ws_s (k=6 => chunk_nrhs=12 => 16*12*1024=196608) + ipiv (16*8=128)
        assert(dev_b == 1024ULL + 196608ULL + 128ULL);
        g_mock_cuda.forced_remote_min = UINT64_MAX;
        ctx->world_size = 1; ctx->p = 1; ctx->q = 1;
        assert(lrx_lu_getrs_room(16, 26, -1) == 0);
    }

    destroy_context(h);
    std::printf("W21_CUSOLVERMP_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_w21_cusolvermp"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
            str(ROOT / "src/ffi/cpp/cusolvermp/context.cc"),
            str(driver),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "W21_CUSOLVERMP_OK" in res.stdout


def test_fourier_plan_cuda_cublas_handle_and_workspace_cpp(tmp_path: Path):
    """Compile fourier_plan_cuda_ffi.cc under -Wall -Wextra -Werror and verify per-device cuBLAS handle + workspace."""
    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "fp_stubs"
    _write_extended_cuda_stubs(stubs)

    driver = tmp_path / "test_w21_fp_cuda.cc"
    driver.write_text(r"""
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

#include "cuda_runtime.h"
#include "cublas_v2.h"
#include "cufft.h"

MockCudaCounters g_mock_cuda;

// Stub remap launchers (defined in fourier_plan.cu in CUDA builds).
#include "src/ffi/cpp/cufft/fourier_plan.h"
namespace lorrax_ffi::fourier_plan {
void launch_remap(const void*, void*, const RemapShape&, double, double, cudaStream_t) {}
void launch_remap_phase(const void*, void*, const RemapShape&, double, double,
                        const double*, int64_t, double, double, double,
                        const int32_t*, const int32_t*, const int32_t*, cudaStream_t) {}
}
// Minimal rtc_build stubs (no NVRTC pair path triggered when mathdx_root="").
namespace lorrax_ffi::rtc {
bool exists(const std::string&) { return false; }
std::string err_string(int) { return "ok"; }
}

#include "src/ffi/cpp/cufft/fourier_plan_cuda_ffi.cc"

struct TestScratch {
    XLA_FFI_Api api{};
    xla::ffi::DiagnosticEngine diag;
    static XLA_FFI_Error* alloc_fn(XLA_FFI_DeviceMemory_Allocate_Args* args) {
        args->data = std::malloc(args->size ? args->size : 1);
        return nullptr;
    }
    static XLA_FFI_Error* free_fn(XLA_FFI_DeviceMemory_Free_Args* args) {
        std::free(args->data);
        return nullptr;
    }
    TestScratch() {
        api.struct_size = XLA_FFI_Api_STRUCT_SIZE;
        api.XLA_FFI_DeviceMemory_Allocate = &alloc_fn;
        api.XLA_FFI_DeviceMemory_Free = &free_fn;
    }
    xla::ffi::ScratchAllocator make() {
        return *xla::ffi::CtxDecoding<xla::ffi::ScratchAllocator>::Decode(&api, nullptr, diag);
    }
};

int main() {
    using namespace lorrax_ffi::fourier_plan;
    cudaStream_t stream = nullptr;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

    auto make_buf = [](cuDoubleComplex* ptr, int64_t* dims, int64_t rank) {
        XLA_FFI_Buffer b{};
        b.struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
        b.dtype = XLA_FFI_DataType_C128;
        b.data = ptr;
        b.rank = rank;
        b.dims = dims;
        return b;
    };

    // 1. Multi-thread GEMM plan: MUST create ONLY ONE per-device cuBLAS handle across threads,
    //    bind >= 32 MiB XLA scratch workspace, and detach (nullptr, 0) on every exit!
    auto run_gemm_plan = [&]() {
        std::vector<cuDoubleComplex> x_buf(4, {1.0, 0.0}), y_buf(4, {0.0, 0.0});
        int64_t dims[2] = {1, 4};
        XLA_FFI_Buffer xb = make_buf(x_buf.data(), dims, 2);
        XLA_FFI_Buffer yb = make_buf(y_buf.data(), dims, 2);
        xla::ffi::AnyBuffer x(&xb);
        xla::ffi::AnyBuffer y_buf_view(&yb);
        xla::ffi::Result<xla::ffi::AnyBuffer> y(y_buf_view);
        int64_t n[1] = {8}, kin[1] = {4}, kout[1] = {4};
        int64_t idx[4] = {0, 1, 2, 3}, sup[1] = {1}, gemm[1] = {1}, order[1] = {0};
        double scale[1] = {1.0};
        TestScratch ts;
        auto e = run_no_pair(
            stream, ts.make(), x, y,
            {n, 1}, {kin, 1}, {kout, 1}, {idx, 4}, {idx, 4}, {sup, 1}, {sup, 1},
            {gemm, 1}, {scale, 1}, {order, 1}, /*sign=*/-1);
        assert(e.success());
    };

    // Run from 2 distinct threads: handle must be created ONCE total (not per-thread!).
    std::thread t1(run_gemm_plan);
    t1.join();
    std::thread t2(run_gemm_plan);
    t2.join();
    assert(g_mock_cuda.cublas_create_calls == 1);
    assert(g_mock_cuda.cublas_gemm_calls == 2);
    assert(g_mock_cuda.cublas_set_ws_calls == 2);
    assert(g_mock_cuda.last_cublas_ws_ptr != nullptr);
    assert(g_mock_cuda.last_cublas_ws_bytes >= (size_t(32) << 20));
    // 1 initial (nullptr, 0) + 2 detach (nullptr, 0) = 3!
    assert(g_mock_cuda.cublas_detach_ws_calls == 3);

    // 2. Pure FFT plan (gemm=0): must NOT call cublasSetWorkspace or cublasZgemm.
    int ws_before = g_mock_cuda.cublas_set_ws_calls;
    int gemm_before = g_mock_cuda.cublas_gemm_calls;
    {
        std::vector<cuDoubleComplex> x_buf(8, {1.0, 0.0}), y_buf(8, {0.0, 0.0});
        int64_t dims[2] = {1, 8};
        XLA_FFI_Buffer xb = make_buf(x_buf.data(), dims, 2);
        XLA_FFI_Buffer yb = make_buf(y_buf.data(), dims, 2);
        xla::ffi::AnyBuffer x(&xb);
        xla::ffi::AnyBuffer y_buf_view(&yb);
        xla::ffi::Result<xla::ffi::AnyBuffer> y(y_buf_view);
        int64_t n[1] = {8}, kin[1] = {8}, kout[1] = {8};
        int64_t idx[8] = {0, 1, 2, 3, 4, 5, 6, 7}, sup[1] = {0}, gemm[1] = {0}, order[1] = {-1};
        double scale[1] = {1.0};
        TestScratch ts;
        auto e = run_no_pair(
            stream, ts.make(), x, y,
            {n, 1}, {kin, 1}, {kout, 1}, {idx, 8}, {idx, 8}, {sup, 1}, {sup, 1},
            {gemm, 1}, {scale, 1}, {order, 1}, /*sign=*/-1);
        assert(e.success());
    }
    assert(g_mock_cuda.cublas_set_ws_calls == ws_before);
    assert(g_mock_cuda.cublas_gemm_calls == gemm_before);

    cudaStreamDestroy(stream);
    std::printf("W21_FOURIER_PLAN_CUDA_OK\n");
    return 0;
}
""")
    # Stub out rtc_build.cc symbols that fourier_plan_cuda_ffi.cc references (unused on mathdx_root="").
    rtc_stub = tmp_path / "rtc_stub.cc"
    rtc_stub.write_text(r"""
#include <string>
#include <vector>
#include "src/ffi/cpp/common/rtc_build.h"
namespace lorrax_ffi::rtc {
const DriverApi& driver_api() { static DriverApi d{}; return d; }
std::string device_arch(int, std::string*) { return "sm_80"; }
std::string toolkit_include() { return ""; }
void mathdx_toolchain(const std::string&, const std::string&, const char*, Program*) {}
uint64_t key(const Program&, const char*) { return 0; }
std::string hex16(uint64_t) { return "0000000000000000"; }
bool build(const Program&, const std::string&, const std::string&, const std::string&, Image*, std::string*, std::string*) { return false; }
void prewarm_enqueue(PrewarmTask, bool) {}
}
""")
    exe = tmp_path / "test_w21_fp_cuda"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{ROOT}",
            f"-I{ROOT / 'src/ffi/cpp'}",
            f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(rtc_stub),
            str(driver),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "W21_FOURIER_PLAN_CUDA_OK" in res.stdout


# ===========================================================================
# C2a: Python w_isdf chunk_room & _complete_ordered donation tests
# ===========================================================================

def test_w_isdf_dyson_posts_chunk_room_and_cleans_up(monkeypatch):
    """Distributed _get_w_solve_fn posts real getrs chunk_room and withdraws it even on error."""
    import distrib_la
    from gw import w_isdf
    from lxkit import memory as _lx_mem

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    n_ext = 8
    V = jax.device_put(jnp.eye(n_ext, dtype=jnp.complex128)[None], sh)
    chi = jax.device_put(jnp.zeros((1, n_ext, n_ext), dtype=jnp.complex128), sh)
    pref = jnp.asarray(1.0, dtype=jnp.float64)

    events = []
    should_fail = [False]
    hi_query_bytes = [3 << 30]

    class FakePlan:
        backend = "cusolvermp"
        supports_chunk_room = True
        budget_bytes = 20 << 30

        def chunk_room(self, n, nrhs, nbytes):
            events.append(("chunk_room", n, nrhs, nbytes))

        def batched(self, A, B):
            events.append(("batched", tuple(A.shape)))
            if should_fail[0]:
                raise RuntimeError("boom")
            return B

    monkeypatch.setattr(_lx_mem, "_RUN", {})
    monkeypatch.setattr(distrib_la, "plan", lambda *a, **kw: FakePlan())
    monkeypatch.setattr(
        distrib_la, "lu_workspace_query",
        lambda m, n, nrhs, dt, cap, budget=None: (
            events.append(("query", n, nrhs, cap)),
            (3 << 30) if cap == 0 else hi_query_bytes[0],
        )[1],
    )
    w_isdf._w_solve_cache.clear()
    try:
        solve_fn = w_isdf._get_w_solve_fn(
            mesh, 1, n_ext, n_ext, mode="distributed", room=20 << 30)
        tile_bytes = (n_ext * n_ext * 16) // 4
        rm_scratch = 2 * tile_bytes
        avail_room = (20 << 30) - rm_scratch
        hi_cap = _lx_mem.bucket(avail_room, step=64 << 20, zero_below=True)

        # Fast path: single hi_cap query fits inside avail_room -> no cap=0 re-probe.
        out = solve_fn(V, chi, pref)
        out.block_until_ready()
        assert events == [
            ("chunk_room", 8, 8, hi_cap),
            ("query", 8, 8, hi_cap),
            ("batched", (1, 8, 8)),
            ("chunk_room", 8, 8, None),
        ]

        # Fallback path: hi_cap query exceeds avail_room -> probes cap=0 base and re-posts reduced cap.
        events.clear()
        hi_query_bytes[0] = 25 << 30
        chi_fb = jax.device_put(jnp.zeros((1, n_ext, n_ext), dtype=jnp.complex128), sh)
        out_fb = solve_fn(V, chi_fb, pref)
        out_fb.block_until_ready()
        expected_cap = _lx_mem.bucket(avail_room - (3 << 30), step=64 << 20, zero_below=True)
        assert events == [
            ("chunk_room", 8, 8, hi_cap),
            ("query", 8, 8, hi_cap),
            ("chunk_room", 8, 8, 0),
            ("query", 8, 8, 0),
            ("chunk_room", 8, 8, expected_cap),
            ("batched", (1, 8, 8)),
            ("chunk_room", 8, 8, None),
        ]

        # Exception during solve must still retract chunk_room(None).
        events.clear()
        hi_query_bytes[0] = 3 << 30
        should_fail[0] = True
        chi2 = jax.device_put(jnp.zeros((1, n_ext, n_ext), dtype=jnp.complex128), sh)
        with pytest.raises(RuntimeError, match="boom"):
            solve_fn(V, chi2, pref)
        assert events[-1] == ("chunk_room", 8, 8, None)
    finally:
        w_isdf._w_solve_cache.clear()


def test_complete_ordered_donates_and_matches_reference():
    """_complete_ordered / _self / _pair donate inputs cleanly and match F + conj(F[-q]) bit-exactly."""
    from gw.w_isdf import (
        _complete_ordered,
        _complete_ordered_pair,
        _complete_ordered_self,
        _q_negation_pairs,
    )

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(7)
    nq, n = 6, 8
    q_neg = np.array([0, 5, 4, 3, 2, 1], dtype=np.int32)
    a_np = rng.normal(size=(nq, n, n)) + 1j * rng.normal(size=(nq, n, n))
    b_np = rng.normal(size=(nq, n, n)) + 1j * rng.normal(size=(nq, n, n))

    # 1. Self-reflected (compute_chi0_imag_ordered): must NOT hit f(donate(a), a)!
    a_self = jax.device_put(jnp.asarray(a_np), sh)
    qs, ps = _q_negation_pairs(q_neg, nq, caller="test")
    got_self = _complete_ordered_self(a_self, qs, ps)
    assert a_self.is_deleted()
    ref_self = a_np + np.conj(a_np[q_neg])
    np.testing.assert_array_equal(np.asarray(got_self), ref_self)

    # 2. Distinct buffers (return_reflected=False): donates arg 0.
    a_dist = jax.device_put(jnp.asarray(a_np), sh)
    b_dist = jax.device_put(jnp.asarray(b_np), sh)
    got_dist = _complete_ordered(a_dist, b_dist, jnp.asarray(q_neg))
    assert a_dist.is_deleted()
    assert not b_dist.is_deleted()
    np.testing.assert_array_equal(np.asarray(got_dist), a_np + np.conj(b_np[q_neg]))

    # 3. Paired (return_reflected=True): donates both a and b in place.
    a_p = jax.device_put(jnp.asarray(a_np), sh)
    b_p = jax.device_put(jnp.asarray(b_np), sh)
    got_p, got_r = _complete_ordered_pair(a_p, b_p, qs, ps)
    assert a_p.is_deleted() and b_p.is_deleted()
    np.testing.assert_array_equal(np.asarray(got_p), a_np + np.conj(b_np[q_neg]))
    np.testing.assert_array_equal(np.asarray(got_r), b_np + np.conj(a_np[q_neg]))


# ===========================================================================
# C2b: Streaming 1-q W0 unpack, coalesced HDF5 metadata, and MPA donation
# ===========================================================================

def _non_identity_basis(mesh: Mesh, n_log: int = 6):
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from runtime.padding import padded_mu_extent

    # Non-contiguous orbit labels force a non-identity permutation on both axes.
    orbit_labels = [2, 0, 1, 2, 0, 1][:n_log]
    layout = build_square_grouped_shard_layout(orbit_labels, (2, 2))
    idx = np.zeros((n_log, 3), dtype=np.int32)
    basis = PackedCentroidBasis(mesh, layout, idx, int(padded_mu_extent(n_log, mesh)), (4, 4, 4))
    assert not basis.is_identity
    return basis


def test_stream_write_w0_slab_1q_unpack_matches_monolithic(tmp_path: Path):
    """_stream_write_w0_slab with chunk_bytes=1 unpacks 1 q at a time and matches monolithic output."""
    from file_io.commit_state import set_commit_state
    from gw.gw_output import _stream_write_w0_slab

    mesh = _mesh2x2()
    n_log = 6
    basis = _non_identity_basis(mesh, n_log=n_log)

    rng = np.random.default_rng(11)
    nq = 5
    w_can_np = np.zeros((nq, basis.n_canonical, basis.n_canonical), dtype=np.complex128)
    w_can_np[:, :n_log, :n_log] = (
        rng.normal(size=(nq, n_log, n_log)) + 1j * rng.normal(size=(nq, n_log, n_log))
    )
    sh = NamedSharding(mesh, P(None, "x", "y"))
    w_can = jax.device_put(jnp.asarray(w_can_np), sh)
    w_packed = basis.pack_operator(w_can)

    ref_h5 = str(tmp_path / "ref.h5")
    stream_h5 = str(tmp_path / "stream.h5")
    for p in (ref_h5, stream_h5):
        with h5py.File(p, "w") as f:
            set_commit_state(f, True)

    _stream_write_w0_slab(
        ref_h5, w_can, n_rmu_logical=n_log, mesh=mesh,
        name="W0_qmunu", chunk_bytes=1 << 30,
    )
    _stream_write_w0_slab(
        stream_h5, w_packed, n_rmu_logical=n_log, mesh=mesh,
        mu_basis=basis, name="W0_qmunu", chunk_bytes=1,  # forces q_chunk = 1!
    )
    # Must NOT delete caller's live packed W_static array.
    assert not w_packed.is_deleted()

    with h5py.File(ref_h5, "r") as fr, h5py.File(stream_h5, "r") as fs:
        np.testing.assert_array_equal(fs["W0_qmunu"][...], fr["W0_qmunu"][...])
        np.testing.assert_array_equal(fs["W0_qmunu"][...], w_can_np[:, :n_log, :n_log])


def test_persist_w0_and_head_coalesces_rank0_h5_reopens(tmp_path: Path, monkeypatch):
    """persist_w0_and_head performs ONE rank-0 h5py open for W0_ready + heads + stamps + wings."""
    import file_io.commit_state as cs
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.gw_output import persist_w0_and_head
    from gw.head_correction import HeadResponseKind, HeadSample

    mesh = _mesh2x2()
    n_log = 4
    sh = NamedSharding(mesh, P(None, "x", "y"))
    w0 = jax.device_put(jnp.ones((3, n_log, n_log), dtype=jnp.complex128) * (2.0 - 0.5j), sh)

    h5_path = str(tmp_path / "tensors.h5")
    with h5py.File(h5_path, "w") as f:
        cs.set_commit_state(f, True)

    config = SimpleNamespace(
        do_screened=True,
        write_restart_tensors=True,
        compute_mode=ComputeMode.COHSEX,
        qp_solver=SimpleNamespace(value="oneshot"),
        head=SimpleNamespace(correction=SimpleNamespace(value="full")),
        screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA),
        sc=SimpleNamespace(head_update="off"),
        restart_q_storage="auto",
        bispinor=False,
        bispinor_mode=False,
    )
    meta = SimpleNamespace(n_rmu=n_log, mu_basis=None)
    sample0 = HeadSample(
        vc0=1.25 + 0j, wcoul0=0.75 + 0j, omega=0.0 + 0j,
        S_cart=np.eye(3, dtype=np.complex128) * 0.5,
        source="unit_test", response_kind=HeadResponseKind.DIRECT_IRREDUCIBLE,
    )
    head_resolver = SimpleNamespace(at=lambda w: sample0)
    wings = {
        "S_direct": np.eye(3, dtype=np.complex128) * 0.25,
        "L": np.ones((3, n_log), dtype=np.complex128) * 0.1,
        "R": np.ones((n_log, 3), dtype=np.complex128) * 0.2,
    }

    # Count open_h5_settled(..., "a") opens across both SlabIO and rank-0 metadata commit
    # (patch imported module bindings too so the count is independent of test execution order).
    import file_io._slab_io_contig as _sio_contig
    import file_io._slab_io_serial as _sio_serial
    opens = []
    orig_open = cs.open_h5_settled

    def counting_open(path, mode="r", *a, **kw):
        opens.append((str(path), mode))
        return orig_open(path, mode, *a, **kw)

    monkeypatch.setattr(cs, "open_h5_settled", counting_open)
    monkeypatch.setattr(_sio_serial, "open_h5_settled", counting_open)
    monkeypatch.setattr(_sio_contig, "open_h5_settled", counting_open)
    persist_w0_and_head(
        w0, tensors_filename=h5_path, head_resolver=head_resolver,
        config=config, meta=meta, mesh_xy=mesh, sym=None,
        centroid_indices=None, head_wings=wings,
    )
    # Emulated SlabIO opens once (mode="a") + ONE coalesced rank-0 metadata transaction (NOT 4!).
    append_opens = [o for o in opens if o[1] == "a"]
    assert len(append_opens) == 2, f"expected SlabIO + 1 coalesced metadata open, got {opens}"

    with h5py.File(h5_path, "r") as f:
        assert bool(f["W0_qmunu"].attrs["W0_ready"]) is True
        assert f["W0_qmunu"].attrs["screening_diagrams"] == "w_rpa"
        assert f["whead"].attrs["screening_diagrams"] == "w_rpa"
        assert f["whead"].attrs["head_correction"] == "full"
        assert f["whead"].attrs["head_source"] == "unit_test"
        assert np.isclose(f["vhead"][()], 1.25)
        assert np.allclose(f["whead"][...], [0.75])
        assert np.allclose(f["S_cart_head"][...], np.eye(3) * 0.5)
        assert np.allclose(f["S_cart_head_direct"][...], np.eye(3) * 0.25)
        assert np.allclose(f["head_wing_L"][...], wings["L"])
        assert np.allclose(f["head_wing_R"][...], wings["R"])


# ===========================================================================
# D2: ROCm kdft 4-symbol registration, old-.so safety, and FFI wiring checks
# ===========================================================================

def test_rocm_kdft_four_symbols_registered_and_old_so_safe(monkeypatch):
    """All 4 kdft C++ symbols are registered in ffi_loader and gracefully skipped on older .so."""
    from ffi.common import ffi_loader

    expected = {
        "lorrax_kdft_kconv_chi_unfold_q": "KDftKconvChiUnfoldQFfi",
        "lorrax_kdft_kconv_klead_unfold_wparent": "KDftKconvKleadUnfoldWParentFfi",
        "lorrax_kdft_kconv_parent_conj": "KDftKconvParentConjFfi",
        "lorrax_kdft_kconv_plane_conj": "KDftKconvPlaneConjFfi",
    }
    for target, sym in expected.items():
        assert ffi_loader._ROCM_OWN_TARGET_SYMBOLS[target] == sym
        assert ffi_loader._ROCM_TARGET_SYMBOLS[target] == sym

    # Simulate an older .so lacking all 4 symbols: _register_ffi_targets must not raise,
    # and probe_target must report False cleanly.
    fake_old_lib = SimpleNamespace(KDftKconvParentFfi=object())
    monkeypatch.setattr(ffi_loader, "get_lib", lambda platform=None: fake_old_lib)
    for target in expected:
        ok, why = ffi_loader.probe_target(target, "ROCM")
        assert not ok
        assert expected[target] in why


def test_rocm_kdft_four_sites_routing_and_ffi_schema(monkeypatch):
    """Verify target routing, operand counts, exact C++ attrs, and xla_reference() escape for all 4 symbols."""
    from ffi import fft as F
    from ffi import gate as ffi_gate
    from ffi.common import ffi_loader

    mesh = _mesh2x2()
    kg = (2, 2, 2)
    nk = 8
    ns = 2

    monkeypatch.setattr(ffi_gate, "mesh_ffi_platform", lambda m: "ROCM")
    monkeypatch.setattr(F, "_KDFT_DOWN", [])
    monkeypatch.setattr(ffi_loader, "probe_target", lambda t, p: (True, "available"))
    monkeypatch.setattr(F, "_kbox_prebuild", lambda *a, **kw: None)

    # 1. Verify routers return the 4 targets and xla_reference() bypasses every one of them.
    assert F.rocm_parent_target(mesh, kg, ns, close_conj=True) == F.KDFT_KCONV_PARENT_CONJ_TARGET
    assert F.rocm_plane_target(mesh, kg, ns, close_conj=True) == F.KDFT_KCONV_PLANE_CONJ_TARGET
    assert F.rocm_kbox_target(mesh, kg, "kconv_chi_unfold_q", ns) == F.KDFT_KCONV_CHI_UNFOLD_Q_TARGET
    assert F.rocm_kbox_wparent_target(mesh, kg, ns, 2, 2) == F.KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET
    assert F.chi_q_store_ok(mesh, kg, ns, 1) is True

    with F.xla_reference():
        assert F.rocm_parent_target(mesh, kg, ns, close_conj=True) is None
        assert F.rocm_plane_target(mesh, kg, ns, close_conj=True) is None
        assert F.rocm_kbox_target(mesh, kg, "kconv_chi_unfold_q", ns) is None
        assert F.rocm_kbox_wparent_target(mesh, kg, ns, 2, 2) is None
        assert F.chi_q_store_ok(mesh, kg, ns, 1) is False

    # Capture jax.ffi.ffi_call invocations without invoking a ROCm device runtime.
    recorded = []

    def fake_ffi_call(target, out_type, **call_kw):
        def _invoke(*args, **attrs):
            recorded.append((target, out_type, len(args), sorted(attrs.keys()), attrs))
            return jnp.zeros(out_type.shape, dtype=out_type.dtype)
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)

    # 2. Mode 1 conj: KDftKconvParentConjFfi (12 buffers, attr conj_close=1)
    id_perm = np.arange(ns, dtype=np.int64)
    id_phase = np.ones(ns, dtype=np.complex128)
    fn_parent = F.make_fused_conv_kparent(
        mesh, kg, ns, (4, 4),
        perm_l=id_perm, phase_l=id_phase, perm_r=id_perm, phase_r=id_phase,
        close_conj=True,
    )
    D = jnp.zeros((2, ns, 4, ns, 4), jnp.complex128)
    tables_p = (
        jnp.zeros((nk,), jnp.int32), jnp.zeros((nk,), jnp.int32),
        jnp.zeros((1, 4), jnp.int32), jnp.zeros((1, 4), jnp.int32),
        jnp.zeros((1, 4, 3), jnp.float64), jnp.zeros((1, 4, 3), jnp.float64),
        jnp.zeros((2, 3), jnp.float64), jnp.zeros((nk,), jnp.int32),
        jnp.zeros((nk, ns * ns, ns * ns), jnp.complex128),
        jnp.zeros((nk, ns * ns, ns * ns), jnp.complex128),
    )
    recorded.clear()
    fn_parent(D, D, tables_p)
    assert len(recorded) == 1
    tgt, out_t, nargs, attr_keys, attrs = recorded[0]
    assert tgt == "lorrax_kdft_kconv_parent_conj"
    assert nargs == 12
    assert int(attrs["conj_close"]) == 1
    assert attr_keys == sorted([
        "nkx", "nky", "nkz", "scale", "centroid_major", "conj_close",
        "perm_l", "phase_l", "perm_r", "phase_r", "cubin_dir",
    ])

    # 3. Mode 6 conj: KDftKconvPlaneConjFfi (2 buffers ONLY — no CUDA extra buffers!, attr conj_close=1)
    fn_plane = F.make_fused_conv_kplane(
        mesh, kg, ns,
        perm_l=id_perm, phase_l=id_phase, perm_r=id_perm, phase_r=id_phase,
        close_conj=True,
    )
    Dp = jnp.zeros((nk, 2, ns, 6, ns, 3), jnp.complex128)
    Fp = jnp.zeros((nk, 2, 3), jnp.complex128)
    recorded.clear()
    fn_plane(Dp, Fp)
    assert len(recorded) == 1
    tgt, out_t, nargs, attr_keys, attrs = recorded[0]
    assert tgt == "lorrax_kdft_kconv_plane_conj"
    assert nargs == 2
    assert int(attrs["conj_close"]) == 1
    assert attr_keys == sorted([
        "nkx", "nky", "nkz", "scale", "conj_close",
        "perm_l", "phase_l", "perm_r", "phase_r", "cubin_dir",
    ])

    # Helper to construct minimal valid UnfoldLoadTables on the 2x2 mesh.
    from symmetry_maps import UnfoldLoadTables

    def _unfold_tab(mx_tot, my_tot, nsl, nsr=None, conj_trs=0):
        nsr = nsl if nsr is None else nsr
        return UnfoldLoadTables(
            row=np.zeros((nk,), np.int32),
            trs=np.zeros((nk,), np.int32),
            lsrc=np.zeros((nk, mx_tot * nsl), np.int32),
            rsrc=np.zeros((nk, my_tot * nsr), np.int32),
            mph=np.ones((nk, mx_tot * nsl), np.complex128),
            nph=np.ones((nk, my_tot * nsr), np.complex128),
            spin=np.broadcast_to(np.eye(nsl, dtype=np.complex128), (nk, nsl, nsl)).copy(),
            n_parent=2,
            mesh_shape=(2, 2),
            conj_trs=conj_trs,
            spin_r=(None if nsr == nsl else np.broadcast_to(np.eye(nsr, dtype=np.complex128), (nk, nsr, nsr)).copy()),
        )

    # 4. Mode 11 q-row store: KDftKconvChiUnfoldQFfi (13 buffers, exact 8 attrs)
    tab_g = _unfold_tab(4, 4, ns, conj_trs=0)
    fn_chi = F.make_kconv_chi_unfold(mesh, kg, tab_g, n_out=1, complete=True)
    assert fn_chi.q_store is True
    sh_g = NamedSharding(mesh, P(None, "x", None, "y", None))
    G = jax.device_put(jnp.zeros((2, 4, ns, 4, ns), jnp.complex128), sh_g)
    recorded.clear()
    fn_chi(None, G, G, jnp.ones((1,), jnp.complex128), rows=[0, 3, 5])
    assert len(recorded) == 1
    tgt, out_t, nargs, attr_keys, attrs = recorded[0]
    assert tgt == "lorrax_kdft_kconv_chi_unfold_q"
    assert nargs == 13
    assert out_t.shape == (1, 3, 2, 2)
    assert attr_keys == sorted(["nkx", "nky", "nkz", "si", "sf", "conj_trs", "complete", "cubin_dir"])

    # 5. Mode 7 fused W-parent (Lorentz): KDftKconvKleadUnfoldWParentFfi (20 buffers, exact 12 attrs)
    tab_w = _unfold_tab(4, 4, 2, 2, conj_trs=0)
    vtx = [(np.arange(ns), np.ones(ns)), (np.arange(ns)[::-1], np.ones(ns))]
    fn_lor = F.make_kconv_lorentz_unfold(
        mesh, kg, tab_g, w_tables=tab_w, left_vertices=vtx, right_vertices=vtx,
        store_rows=[0, 1, 2],
    )
    W_lor = jax.device_put(jnp.zeros((2, 4, 2, 4, 2), jnp.complex128), sh_g)
    recorded.clear()
    fn_lor(G, G, W_lor, W_lor)
    assert len(recorded) == 1
    tgt, out_t, nargs, attr_keys, attrs = recorded[0]
    assert tgt == "lorrax_kdft_kconv_klead_unfold_wparent"
    assert nargs == 20
    assert out_t.shape == (3, ns, 2, ns, 2)
    assert attr_keys == sorted([
        "nkx", "nky", "nkz", "scale", "scale_w", "conj_src", "w_conj_trs",
        "perm_l", "phase_l", "perm_r", "phase_r", "cubin_dir",
    ])


# ===========================================================================
# Task 5: Sharded transpose safety (ppm_accumulators & qsgw_head)
# ===========================================================================

def test_ppm_accumulators_sharded_transpose_parity_and_sharding():
    """_on_shell_antihermitian_delta and _grid_window_tail preserve P(..., 'x', 'y') without all-gather."""
    from gw.ppm_accumulators import _grid_window_tail, _on_shell_antihermitian_delta

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(29)
    m_np = rng.normal(size=(2, 3, 8, 8)) + 1j * rng.normal(size=(2, 3, 8, 8))
    d_np = rng.normal(size=(2, 3, 8, 2)) + 1j * rng.normal(size=(2, 3, 8, 2))
    m_sh = jax.device_put(jnp.asarray(m_np), sh)
    d_sh = jax.device_put(jnp.asarray(d_np), sh)

    @jax.jit
    def run_on_shell(m, d):
        return _on_shell_antihermitian_delta(((m,), (d,)), sh)

    (got_m,), (got_d,) = run_on_shell(m_sh, d_sh)
    ref_m0 = (m_np[0] - np.conj(np.swapaxes(m_np[1], -1, -2))) / 2j
    ref_m1 = (m_np[1] - np.conj(np.swapaxes(m_np[0], -1, -2))) / 2j
    np.testing.assert_allclose(np.asarray(got_m), np.stack([ref_m0, ref_m1]), atol=1e-14)
    np.testing.assert_allclose(np.asarray(got_d), (d_np - np.conj(d_np)) / 2j, atol=1e-14)
    assert got_m.sharding.spec == P(None, None, "x", "y")

    # Grid tail (reduce=None): preserves sharding and matches (Z - Z†)/(2i).
    z_np = rng.normal(size=(4, 2, 8, 8)) + 1j * rng.normal(size=(4, 2, 8, 8))
    tot_sh = jax.device_put(jnp.zeros((4, 2, 8, 8), dtype=jnp.complex128), sh)
    z_sh = jax.device_put(jnp.asarray(z_np), sh)

    @jax.jit
    def run_grid(total, z_val):
        return _grid_window_tail(
            total, lambda _: z_val, jnp.asarray(True), None, sh,
            lambda t: jax.tree.map(lambda a: jax.lax.with_sharding_constraint(a, sh), t))

    got_grid = run_grid(tot_sh, z_sh)
    np.testing.assert_allclose(
        np.asarray(got_grid),
        (z_np - np.conj(np.swapaxes(z_np, -1, -2))) / 2j,
        atol=1e-14,
    )
    assert got_grid.sharding.spec == P(None, None, "x", "y")


def test_qsgw_head_active_rotation_sharded_transpose_parity():
    """rotate_velocity_active_to_qp matches U^H v U when U_active is P(None, 'x', 'y') sharded."""
    from gw.qsgw_head import rotate_velocity_active_to_qp

    mesh = _mesh2x2()
    rng = np.random.default_rng(31)
    nk, nb, na = 2, 8, 4
    v_np = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    # Random unitary on active block (na x na).
    u_np = np.empty((nk, na, na), dtype=np.complex128)
    for k in range(nk):
        q, _ = np.linalg.qr(rng.normal(size=(na, na)) + 1j * rng.normal(size=(na, na)))
        u_np[k] = q
    u_full = np.broadcast_to(np.eye(nb, dtype=np.complex128), (nk, nb, nb)).copy()
    u_full[:, :na, :na] = u_np
    ref = np.einsum("kji,ckjl,klm->ckim", np.conj(u_full), v_np, u_full)

    v_sh = jax.device_put(jnp.asarray(v_np), NamedSharding(mesh, P(None, None, "x", "y")))
    u_sh = jax.device_put(jnp.asarray(u_np), NamedSharding(mesh, P(None, "x", "y")))
    got = rotate_velocity_active_to_qp(v_sh, u_sh, mesh=mesh)
    np.testing.assert_allclose(np.asarray(got), ref, atol=1e-13)
