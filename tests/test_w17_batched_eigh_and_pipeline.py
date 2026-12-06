"""Wave 17 Lane 3 verification suite:
- cuSOLVERMp BatchedEighImpl + async device d_infos[nq] (zero cudaStreamSynchronize, ABI-15 safe)
- ELPA batched eigh (ROCm/C++ amortization + multi-rank MPI_Allreduce deadlock guard, rank-agnostic tail swap)
- _batch_reshard fused solve_lu all_to_all & HBM-safe 1-stage software-pipelined reshard_rounds_call
- plan.py many='batched_distributed_eigh' & _columns=True wiring
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("g++")


def _make_2x2_mesh() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_1x1_mesh() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _hermitian(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    a = rng.standard_normal((n, n))
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal((n, n))
    h = 0.5 * (a + a.conj().T)
    if np.dtype(dtype).kind == "c":
        h[np.diag_indices(n)] = h.diagonal().real
    return h.astype(dtype)


def _cyclic_eigh_oracle(local_A_col_shards: np.ndarray, *, p: int, mb: int):
    """Exact 2D block-cyclic Hermitian eigh oracle on a p x p grid.

    ``local_A_col_shards``: shape ``(p, p, nq, local, local)`` where
    ``[rx, ry, q, c_loc, r_loc] = A_local(r_loc, c_loc)`` (i.e. col-major bytes viewed row-major).
    Returns ``W (nq, n)`` and ``Q_col_shards (p, p, nq, local, local)`` where
    ``[rx, ry, q, c_loc, r_loc] = V_local(r_loc, c_loc)`` (same col-major convention as
    cuSOLVERMp and ELPA).
    """
    nq, local = local_A_col_shards.shape[2], local_A_col_shards.shape[3]
    n = p * local
    C = local // mb
    W_all = np.empty((nq, n), dtype=np.float64)
    Q_col = np.empty_like(local_A_col_shards)
    for q in range(nq):
        B = np.empty((n, n), dtype=local_A_col_shards.dtype)
        for rx in range(p):
            for ry in range(p):
                tile = local_A_col_shards[rx, ry, q].T
                for cr in range(C):
                    r0 = (cr * p + rx) * mb
                    for cc in range(C):
                        c0 = (cc * p + ry) * mb
                        B[r0:r0 + mb, c0:c0 + mb] = tile[cr * mb:(cr + 1) * mb, cc * mb:(cc + 1) * mb]
        w, v = np.linalg.eigh(B)
        W_all[q] = w
        for rx in range(p):
            for ry in range(p):
                tile_v = np.empty((local, local), dtype=B.dtype)
                for cr in range(C):
                    r0 = (cr * p + rx) * mb
                    for cc in range(C):
                        c0 = (cc * p + ry) * mb
                        tile_v[cr * mb:(cr + 1) * mb, cc * mb:(cc + 1) * mb] = v[r0:r0 + mb, c0:c0 + mb]
                Q_col[rx, ry, q] = tile_v.T
    return W_all, Q_col


# ---------------------------------------------------------------------------
# 1. C++ Static Assertions + Compiled & Executed cuSOLVERMp BatchedEighImpl
# ---------------------------------------------------------------------------


def _write_cusolvermp_stubs(stub_dir: Path) -> None:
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
#include <vector>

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

struct MockW17Cuda {
    int sync_calls = 0;
    int geam_calls = 0;
    int syevd_calls = 0;
    int event_wait_calls = 0;
    int memset_calls = 0;
    std::vector<void*> seen_h_ws;
    std::vector<void*> seen_d_a;
    std::vector<int> injected_infos;
    int injected_status_q = -1;
};
extern MockW17Cuda g_w17_cuda;

inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 13000; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { std::free(s); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { ++g_w17_cuda.sync_calls; return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = std::malloc(8); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { std::free(e); return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { ++g_w17_cuda.sync_calls; return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) {
    ++g_w17_cuda.event_wait_calls;
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
template <typename T> inline cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** p, size_t n) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, n ? n : 64) != 0) return cudaErrorMemoryAllocation;
    *p = ptr;
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) { *v = (a == cudaDevAttrComputeCapabilityMajor) ? 8 : 0; return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { if (p && n) std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
    ++g_w17_cuda.memset_calls;
    if (p && n) std::memset(p, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { if (d && s && n) std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { if (d && s && n) std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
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
    const double* alpha, const double* A, int lda, const double* beta, const double*, int, double* C, int ldc) {
    ++g_w17_cuda.geam_calls;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            C[i + j * ldc] = (*alpha) * ((ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda]);
    (void)beta;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasZgeam(
    cublasHandle_t, cublasOperation_t ta, cublasOperation_t, int m, int n,
    const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex* C, int ldc) {
    ++g_w17_cuda.geam_calls;
    std::complex<double> al(alpha->x, alpha->y);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            cuDoubleComplex raw = (ta == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda];
            std::complex<double> out = al * std::complex<double>(raw.x, raw.y);
            C[i + j * ldc] = {out.real(), out.imag()};
        }
    return CUBLAS_STATUS_SUCCESS;
}
""")
    (stub_dir / "nccl.h").write_text(r"""
#pragma once
#include "cuda_runtime.h"
using ncclResult_t = int;
using ncclComm_t = void*;
constexpr int ncclSuccess = 0;
struct ncclUniqueId { char internal[128]; };
enum ncclDataType_t { ncclInt = 2, ncclUint64 = 5, ncclFloat32 = 7 };
enum ncclRedOp_t { ncclSum = 0, ncclMax = 2, ncclMin = 3 };
inline const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }
inline ncclResult_t ncclGetVersion(int* v) { *v = 22902; return ncclSuccess; }
inline ncclResult_t ncclGetUniqueId(ncclUniqueId* id) { std::memset(id, 0, sizeof(*id)); return ncclSuccess; }
inline ncclResult_t ncclCommInitRank(ncclComm_t* c, int, ncclUniqueId, int) { *c = std::malloc(8); return ncclSuccess; }
inline ncclResult_t ncclCommDestroy(ncclComm_t c) { std::free(c); return ncclSuccess; }
inline ncclResult_t ncclAllReduce(const void* s, void* r, size_t n, ncclDataType_t dt, ncclRedOp_t, ncclComm_t, cudaStream_t) {
    size_t sz = dt == ncclInt ? sizeof(int) : (dt == ncclUint64 ? sizeof(uint64_t) : sizeof(float));
    if (s != r) std::memcpy(r, s, n * sz);
    return ncclSuccess;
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
    (stub_dir / "cusolverDn.h").write_text(r"""
#pragma once
#include "cublas_v2.h"
using cusolverStatus_t = int;
using cusolverDnHandle_t = void*;
using cusolverDnParams_t = void*;
using syevjInfo_t = void*;
constexpr int CUSOLVER_STATUS_SUCCESS = 0;
constexpr int CUSOLVER_STATUS_NOT_INITIALIZED = 1;
constexpr int CUSOLVER_STATUS_INTERNAL_ERROR = 7;
enum cusolverEigMode_t { CUSOLVER_EIG_MODE_VECTOR = 1 };
inline cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* h) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t,
    int64_t n, cudaDataType, const void*, int64_t, cudaDataType, const void*, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64; *h = 96; return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* p) { *p = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t p) { std::free(p); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnZheevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const void*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverDnDsyevj_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, const double*, int, const double*, int* l, syevjInfo_t) { *l = 0; return CUSOLVER_STATUS_SUCCESS; }
""")
    (stub_dir / "cusolverMp.h").write_text(r"""
#pragma once
#include <complex>
#include <cstdint>
#include <cstring>
#include "cublas_v2.h"
#include "cusolverDn.h"
#include "nccl.h"

using cusolverMpHandle_t = void*;
using cusolverMpGrid_t = void*;
struct MockDesc { int64_t m, n, mb, nb, lld; cudaDataType dt; };
using cusolverMpMatrixDescriptor_t = MockDesc*;
enum cusolverMpGridMapping_t { CUSOLVERMP_GRID_MAPPING_COL_MAJOR = 0, CUSOLVERMP_GRID_MAPPING_ROW_MAJOR = 1 };

inline cusolverStatus_t cusolverMpCreate(cusolverMpHandle_t* h, int, cudaStream_t) { *h = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroy(cusolverMpHandle_t h) { std::free(h); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpGetVersion(cusolverMpHandle_t, int* v) { *v = 901; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateDeviceGrid(cusolverMpHandle_t, cusolverMpGrid_t* g, ncclComm_t, int, int, cusolverMpGridMapping_t) { *g = std::malloc(8); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpDestroyGrid(cusolverMpGrid_t g) { std::free(g); return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpCreateMatrixDesc(
    cusolverMpMatrixDescriptor_t* d, cusolverMpGrid_t, cudaDataType dt,
    int64_t m, int64_t n, int64_t mb, int64_t nb, int64_t, int64_t, int64_t lld) {
    *d = new MockDesc{m, n, mb, nb, lld, dt};
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpDestroyMatrixDesc(cusolverMpMatrixDescriptor_t d) { delete d; return CUSOLVER_STATUS_SUCCESS; }
inline cusolverStatus_t cusolverMpSyevd_bufferSize(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t n,
    void*, int64_t, int64_t, cusolverMpMatrixDescriptor_t, void*, void*, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType, size_t* d, size_t* h) {
    *d = size_t(n) * 64;
    *h = 100;  // deliberately non-multiple of 64 to verify align64 per-q stride
    return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverMpSyevd(
    cusolverMpHandle_t, const char*, cublasFillMode_t, int64_t n,
    void* A, int64_t, int64_t, cusolverMpMatrixDescriptor_t descA, void* W, void* Q, int64_t, int64_t,
    cusolverMpMatrixDescriptor_t, cudaDataType dt, void*, size_t, void* h_ws, size_t, int* info) {
    int idx = g_w17_cuda.syevd_calls++;
    g_w17_cuda.seen_h_ws.push_back(h_ws);
    g_w17_cuda.seen_d_a.push_back(A);
    if (g_w17_cuda.injected_status_q == idx) return CUSOLVER_STATUS_INTERNAL_ERROR;
    // Copy col-major diagonal into W and overwrite A (proving caller's A stays untouched if scratch is used).
    auto* w = static_cast<double*>(W);
    if (dt == CUDA_R_64F) {
        auto* a = static_cast<double*>(A);
        auto* q = static_cast<double*>(Q);
        for (int64_t j = 0; j < n; ++j) w[j] = a[j + j * descA->lld];
        std::memcpy(q, a, size_t(descA->lld) * size_t(descA->lld) * sizeof(double));
        a[0] = -9999.0;  // clobber operand in place like real cuSOLVERMp
    } else {
        auto* a = static_cast<std::complex<double>*>(A);
        auto* q = static_cast<std::complex<double>*>(Q);
        for (int64_t j = 0; j < n; ++j) w[j] = a[j + j * descA->lld].real();
        std::memcpy(q, a, size_t(descA->lld) * size_t(descA->lld) * sizeof(std::complex<double>));
        a[0] = std::complex<double>(-9999.0, 9999.0);
    }
    if (info) {
        *info = (idx < int(g_w17_cuda.injected_infos.size())) ? g_w17_cuda.injected_infos[idx] : 0;
    }
    return CUSOLVER_STATUS_SUCCESS;
}
""")


def test_cusolvermp_batched_eigh_cpp_async_infos_and_host_ws_isolation(tmp_path: Path):
    """Compile & run cuSOLVERMp BatchedEighImpl under -Wall -Wextra -Werror + static checks."""
    # Static assertions on C++ source contracts
    eigh_src = (ROOT / "src/ffi/cpp/cusolvermp/eigh_ffi.cc").read_text()
    ctx_src = (ROOT / "src/ffi/cpp/cusolvermp/ctx.h").read_text()
    lu_src = (ROOT / "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc").read_text()
    info_src = (ROOT / "src/ffi/cpp/cusolvermp/info.h").read_text()

    assert "CusolverMpBatchedEighFfi" in eigh_src
    assert "template <typename T>\ninline ::xla::ffi::Error transpose_tile(" in ctx_src
    assert "static ffi::Error transpose_tile(" not in lu_src
    assert "using lorrax_ffi::cusolvermp::transpose_tile;" in lu_src
    assert "read_info(" in info_src and "read_infos_agreed(" in info_src and "reset_infos(" in info_src
    # BatchedEighImpl must have ZERO cudaStreamSynchronize calls!
    batched_block = eigh_src.split("BatchedEighImpl(")[1].split("BatchedEighDispatch(")[0]
    assert "cudaStreamSynchronize" not in batched_block
    assert "read_info(" not in batched_block

    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "cuda_stubs"
    _write_cusolvermp_stubs(stubs)

    harness = tmp_path / "test_batched_eigh.cc"
    harness.write_text(r"""
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

#include "cuda_runtime.h"
#include "cusolverMp.h"
MockW17Cuda g_w17_cuda;

#include "src/ffi/cpp/cusolvermp/eigh_ffi.cc"

namespace lorrax_ffi::cusolvermp {
int64_t create_context(int rank, int world_size, uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes, int p, int q, bool grid_layout_col_major);
void destroy_context(int64_t ctx_handle);
}

int main() {
    using namespace lorrax_ffi::cusolvermp;
    ncclUniqueId uid{};
    int64_t h = create_context(0, 1, reinterpret_cast<uintptr_t>(&uid), sizeof(uid), 1, 1, false);
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(h);

    ::xla::ffi::DiagnosticEngine diag;
    auto scratch = *::xla::ffi::CtxDecoding<::xla::ffi::ScratchAllocator>::Decode(nullptr, nullptr, diag);

    constexpr int64_t nq = 4, n = 4;
    // 1) F64 test with mixed info = {0, +3, -5, 0} -> ZERO cudaStreamSynchronize!
    std::vector<double> A_f64(nq * n * n, 0.0), Q_f64(nq * n * n, 0.0), W_f64(nq * n, 0.0);
    std::vector<int> infos(nq, 99);
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                A_f64[q * n * n + i * n + j] = (i == j) ? double(10 * q + i + 1) : 0.1 * double(i + 2 * j);
    const auto A_f64_orig = A_f64;

    g_w17_cuda = MockW17Cuda{};
    g_w17_cuda.injected_infos = {0, 3, -5, 0};
    auto err = BatchedEighImpl<double>(nq, n, n, n, true, ctx->stream, scratch, ctx,
                                       A_f64.data(), W_f64.data(), Q_f64.data(), infos.data());
    assert(err.success());
    assert(g_w17_cuda.sync_calls == 0);          // ZERO cudaStreamSynchronize!
    assert(g_w17_cuda.event_wait_calls == 2);    // ONE in-wait before loop, ONE out-wait after loop
    assert(g_w17_cuda.geam_calls == nq);         // 1 transpose_tile per q
    assert(g_w17_cuda.syevd_calls == nq);
    assert(A_f64 == A_f64_orig);                 // Input A stays 100% read-only!
    assert(infos[0] == 0 && infos[1] == 3 && infos[2] == -5 && infos[3] == 0);
    // Verify ONE reusable d_A_col scratch tile across all q!
    for (int64_t q = 1; q < nq; ++q) assert(g_w17_cuda.seen_d_a[q] == g_w17_cuda.seen_d_a[0]);
    // Verify per-q distinct 64B-aligned host workspace slices (align64(100) == 128)!
    assert(ctx->h_workspace_bytes >= size_t(nq) * 128);
    std::set<uintptr_t> h_ptrs;
    for (int64_t q = 0; q < nq; ++q) {
        uintptr_t p = reinterpret_cast<uintptr_t>(g_w17_cuda.seen_h_ws[q]);
        assert(p % 64 == 0);
        assert(p == reinterpret_cast<uintptr_t>(ctx->h_workspace) + size_t(q) * 128);
        h_ptrs.insert(p);
    }
    assert(h_ptrs.size() == size_t(nq));
    // Verify Q_f64 received transposed (col-major) A_f64 per q and W_f64 got diagonal!
    for (int64_t q = 0; q < nq; ++q) {
        for (int64_t i = 0; i < n; ++i) {
            assert(std::abs(W_f64[q * n + i] - double(10 * q + i + 1)) < 1e-14);
            for (int64_t j = 0; j < n; ++j) {
                // Q_f64 stores col-major A_q: Q_f64[q, j, i] == A_q[i, j]
                assert(std::abs(Q_f64[q * n * n + j * n + i] - A_f64_orig[q * n * n + i * n + j]) < 1e-14);
            }
        }
    }

    // 2) C128 test: zero sync + read-only A + distinct h_ws_q
    std::vector<std::complex<double>> A_c(nq * n * n), Q_c(nq * n * n);
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                A_c[q * n * n + i * n + j] = std::complex<double>(double(q + i + 1), double(j - i));
    const auto A_c_orig = A_c;
    g_w17_cuda = MockW17Cuda{};
    err = BatchedEighImpl<std::complex<double>>(nq, n, n, n, true, ctx->stream, scratch, ctx,
                                                A_c.data(), W_f64.data(), Q_c.data(), infos.data());
    assert(err.success());
    assert(g_w17_cuda.sync_calls == 0);
    assert(A_c == A_c_orig);

    // 3) nq == 0 is a clean no-op
    g_w17_cuda = MockW17Cuda{};
    err = BatchedEighImpl<double>(0, n, n, n, true, ctx->stream, scratch, ctx,
                                  A_f64.data(), W_f64.data(), Q_f64.data(), infos.data());
    assert(err.success() && g_w17_cuda.sync_calls == 0 && g_w17_cuda.syevd_calls == 0);

    destroy_context(h);
    std::printf("CUSOLVERMP_BATCHED_EIGH_CPP_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_batched_eigh"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-isystem{jax_inc}", f"-isystem{stubs}",
            f"-I{ROOT}", f"-I{ROOT / 'src/ffi/cpp'}", f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
            str(ROOT / "src/ffi/cpp/cusolvermp/context.cc"),
            str(harness),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "CUSOLVERMP_BATCHED_EIGH_CPP_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. Compiled & Executed ELPA Batched eigh (Amortization + Multi-Rank Deadlock Guard)
# ---------------------------------------------------------------------------


def _write_elpa_rocm_stubs(stub_dir: Path) -> None:
    (stub_dir / "hip").mkdir(parents=True, exist_ok=True)
    (stub_dir / "elpa").mkdir(parents=True, exist_ok=True)
    (stub_dir / "rocblas").mkdir(parents=True, exist_ok=True)

    (stub_dir / "mpi.h").write_text(r"""
#pragma once
#include <cstdint>
using MPI_Comm = int;
using MPI_Datatype = int;
using MPI_Op = int;
constexpr MPI_Comm MPI_COMM_NULL = 0;
constexpr MPI_Comm MPI_COMM_WORLD = 1;
constexpr MPI_Datatype MPI_INT = 1;
constexpr MPI_Op MPI_LOR = 1;
constexpr int MPI_SUCCESS = 0;
#define MPI_IN_PLACE reinterpret_cast<void*>(1)

struct MockElpaState {
    int stream_syncs = 0;
    int device_syncs = 0;
    int alloc_hook_sets = 0;
    int rb_attach_calls = 0;
    int rb_detach_calls = 0;
    int elpa_calls = 0;
    int mpi_allreduce_calls = 0;
    int fail_local_at_q = -1;
    int fail_remote_at_q = -1;
    int memcpy_calls = 0;
    size_t last_memcpy_bytes = 0;
};
extern MockElpaState g_elpa;

inline int MPI_Comm_split(MPI_Comm c, int, int, MPI_Comm* out) { *out = c; return MPI_SUCCESS; }
inline int MPI_Comm_c2f(MPI_Comm c) { return c; }
inline int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype, MPI_Op, MPI_Comm) {
    ++g_elpa.mpi_allreduce_calls;
    int* out = static_cast<int*>(recvbuf);
    const int* in = (sendbuf == MPI_IN_PLACE) ? out : static_cast<const int*>(sendbuf);
    for (int i = 0; i < count; ++i) {
        int remote = (g_elpa.fail_remote_at_q == g_elpa.elpa_calls - 1) ? 1 : 0;
        out[i] = (in[i] || remote) ? 1 : 0;
    }
    return MPI_SUCCESS;
}
""")
    (stub_dir / "hip" / "hip_runtime_api.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include "mpi.h"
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
inline hipError_t hipStreamSynchronize(hipStream_t) { ++g_elpa.stream_syncs; return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { ++g_elpa.device_syncs; return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = nullptr; return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind, hipStream_t) {
    ++g_elpa.memcpy_calls;
    g_elpa.last_memcpy_bytes = n;
    if (d && s && n) std::memcpy(d, s, n);
    return hipSuccess;
}
inline hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t) { if (p && n) std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipFree(void* p) { std::free(p); return hipSuccess; }
inline hipError_t hipMemcpy(void* d, const void* s, size_t n, hipMemcpyKind) { if (d && s && n) std::memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { std::strcpy(p->gcnArchName, "gfx90a"); return hipSuccess; }
inline hipError_t hipHostMalloc(void** p, size_t n, unsigned) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipHostFree(void* p) { std::free(p); return hipSuccess; }
""")
    (stub_dir / "rocblas" / "rocblas.h").write_text(r"""
#pragma once
#include <cstddef>
#include "mpi.h"
using rocblas_handle = void*;
using rocblas_status = int;
constexpr rocblas_status rocblas_status_success = 0;
constexpr rocblas_status rocblas_status_memory_error = 3;
inline rocblas_status rocblas_set_workspace(rocblas_handle, void* p, size_t sz) {
    if (p && sz) ++g_elpa.rb_attach_calls;
    else ++g_elpa.rb_detach_calls;
    return rocblas_status_success;
}
inline rocblas_status rocblas_get_device_memory_size(rocblas_handle, size_t* sz) { *sz = 0; return rocblas_status_success; }
""")
    (stub_dir / "elpa" / "elpa.h").write_text(r"""
#pragma once
#include <complex>
#include <cstring>
#include "mpi.h"
struct ElpaMockObj { int na = 0; int solver = 1; };
using elpa_t = ElpaMockObj*;
constexpr int ELPA_OK = 0;
constexpr int ELPA_ERROR = -1;
constexpr int ELPA_API_VERSION = 20260201;
constexpr int ELPA_SOLVER_1STAGE = 1;
inline int elpa_init(int) { return ELPA_OK; }
inline const char* elpa_strerr(int e) { return e == ELPA_OK ? "OK" : "ERR"; }
inline elpa_t elpa_allocate(int* err) { *err = ELPA_OK; return new ElpaMockObj{}; }
inline void elpa_deallocate(elpa_t h, int* err) { delete h; *err = ELPA_OK; }
inline void elpa_set(elpa_t h, const char* k, int v, int* err) {
    if (std::strcmp(k, "na") == 0) h->na = v;
    if (std::strcmp(k, "solver") == 0) h->solver = v;
    *err = ELPA_OK;
}
inline void elpa_get(elpa_t h, const char* k, int* v, int* err) {
    *v = (std::strcmp(k, "solver") == 0) ? h->solver : h->na;
    *err = ELPA_OK;
}
inline int elpa_setup(elpa_t) { return ELPA_OK; }
inline int elpa_setup_gpu(elpa_t) { return ELPA_OK; }
inline void elpa_eigenvectors_double(elpa_t h, double* a, double* w, double* q, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na];
    std::memcpy(q, a, size_t(h->na) * size_t(h->na) * sizeof(double));
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
inline void elpa_eigenvalues_double(elpa_t h, double* a, double* w, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na];
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
inline void elpa_eigenvectors_double_complex(elpa_t h, std::complex<double>* a, double* w, std::complex<double>* q, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na].real();
    std::memcpy(q, a, size_t(h->na) * size_t(h->na) * sizeof(std::complex<double>));
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
inline void elpa_eigenvalues_double_complex(elpa_t h, std::complex<double>* a, double* w, int* err) {
    int idx = g_elpa.elpa_calls++;
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na].real();
    *err = (idx == g_elpa.fail_local_at_q) ? ELPA_ERROR : ELPA_OK;
}
""")


def test_elpa_batched_eigh_cpp_amortization_and_multirank_deadlock_guard(tmp_path: Path):
    """Compile & run ELPA EighImpl(nq) under -Wall -Wextra -Werror + verify multi-rank MPI_Allreduce break."""
    src = (ROOT / "src/ffi/cpp/elpa/eigh_ffi.cc").read_text()
    assert "ElpaBatchedEighFfi" in src
    assert "MPI_Allreduce(MPI_IN_PLACE, &fail, 1, MPI_INT, MPI_LOR, H->comm);" in src

    if CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()
    stubs = tmp_path / "rocm_stubs"
    _write_elpa_rocm_stubs(stubs)

    harness = tmp_path / "test_elpa_batched.cc"
    harness.write_text(r"""
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
#include "mpi.h"

MockElpaState g_elpa;

// Stub patched-ELPA hooks expected by eigh_ffi.cc
static void* g_fake_rb[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000)};
static int g_fake_kinds[2] = {0, 1};
extern "C" {
typedef int (*lorrax_elpa_alloc_fn)(void**, std::size_t, void*);
typedef int (*lorrax_elpa_free_fn)(void*, void*);
void lorrax_elpa_set_device_allocator(lorrax_elpa_alloc_fn fn, lorrax_elpa_free_fn, void*) {
    if (fn != nullptr) ++g_elpa.alloc_hook_sets;
}
void lorrax_elpa_gpu_status(long* f, long* d, int* last) { *f = 0; *d = 0; *last = 0; }
int lorrax_elpa_rocblas_handles(void** hs, int* ks, int cap) {
    int n = cap < 2 ? cap : 2;
    for (int i = 0; i < n; ++i) { hs[i] = g_fake_rb[i]; ks[i] = g_fake_kinds[i]; }
    return n;
}
}

#include "src/ffi/cpp/elpa/eigh_ffi.cc"

int main() {
    using namespace lorrax_ffi::elpa_ffi;
    lorrax_ffi::mesh::MeshCtx ctx{};
    ctx.comm = MPI_COMM_WORLD;
    ctx.rank = 0; ctx.world_size = 1; ctx.p = 1; ctx.q = 1;

    constexpr int64_t nq = 4, n = 4, nb = 2;
    std::vector<char> ws(4 << 20);
    WsAttrs wa{2 << 20, 64 << 10, 64 << 10, 64 << 10};

    // 1) Batched F64 aliased: amortized ONCE per batch (not nq times)!
    std::vector<double> A(nq * n * n, 0.0), W(nq * n, 0.0), Q(nq * n * n, 0.0);
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            A[q * n * n + i + i * n] = double(10 * q + i + 1);

    // First call creates the cached ELPA handle (detaches 2 handles at setup).
    g_elpa = MockElpaState{};
    auto e1 = EighImpl<double>(nq, n, nb, true, nullptr, &ctx, A.data(), A.data(),
                               W.data(), Q.data(), ws.data(), ws.size(), wa);
    assert(e1.success());
    assert(g_elpa.elpa_calls == nq);
    assert(g_elpa.stream_syncs == 1);           // ONCE outside loop!
    assert(g_elpa.device_syncs == 1);           // ONCE after loop!
    assert(g_elpa.alloc_hook_sets == 1);        // ONE PoolScope for the batch!
    assert(g_elpa.rb_attach_calls == 2);        // 2 handles attached ONCE, not 2*nq!
    assert(g_elpa.mpi_allreduce_calls == nq - 1);
    for (int64_t q = 0; q < nq; ++q)
        for (int64_t i = 0; i < n; ++i)
            assert(std::abs(W[q * n + i] - double(10 * q + i + 1)) < 1e-14);

    // 2) Unaliased copy copies nq * abytes ONCE!
    std::vector<double> A_io(nq * n * n, 0.0);
    g_elpa = MockElpaState{};
    auto e2 = EighImpl<double>(nq, n, nb, true, nullptr, &ctx, A.data(), A_io.data(),
                               W.data(), Q.data(), ws.data(), ws.size(), wa);
    assert(e2.success());
    assert(g_elpa.memcpy_calls == 1);
    assert(g_elpa.last_memcpy_bytes == size_t(nq * n * n) * sizeof(double));
    assert(g_elpa.rb_attach_calls == 2 && g_elpa.rb_detach_calls == 2);

    // 3) Multi-rank deadlock guard: peer rank fails at q=1 -> local rank breaks cleanly after q=1!
    g_elpa = MockElpaState{};
    g_elpa.fail_remote_at_q = 1;
    auto e3 = EighImpl<double>(nq, n, nb, true, nullptr, &ctx, A.data(), A.data(),
                               W.data(), Q.data(), ws.data(), ws.size(), wa);
    assert(e3.failure());
    assert(g_elpa.elpa_calls == 2);             // executed q=0, q=1 then broke before q=2,3!
    assert(g_elpa.mpi_allreduce_calls == 2);    // checked q=0 (ok) and q=1 (remote fail -> break)
    assert(g_elpa.rb_detach_calls == 2);        // rocBLAS handles cleanly detached!

    // 4) Single-matrix nq=1 skips MPI_Allreduce (ABI-15 compatible).
    g_elpa = MockElpaState{};
    auto e4 = EighImpl<double>(1, n, nb, true, nullptr, &ctx, A.data(), A.data(),
                               W.data(), Q.data(), ws.data(), ws.size(), wa);
    assert(e4.success() && g_elpa.elpa_calls == 1 && g_elpa.mpi_allreduce_calls == 0);

    std::printf("ELPA_BATCHED_EIGH_CPP_OK\n");
    return 0;
}
""")
    exe = tmp_path / "test_elpa_batched"
    subprocess.run(
        [
            CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DLORRAX_FFI_ROCM=1",
            f"-isystem{jax_inc}", f"-isystem{stubs}",
            f"-I{ROOT}", f"-I{ROOT / 'src/ffi/cpp'}", f"-I{ROOT / 'src/ffi/cpp/common'}",
            str(ROOT / "src/ffi/cpp/common/ctx_registry.cc"),
            str(harness),
            "-ldl",
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "ELPA_BATCHED_EIGH_CPP_OK" in res.stdout


# ---------------------------------------------------------------------------
# 3. Loader Registrations, ABI-15 Safety, and plan.py Wiring
# ---------------------------------------------------------------------------


def test_loader_registrations_and_plan_wiring():
    import importlib
    from distrib_la import loader, _cusolvermp, _elpa
    from ffi.common import ffi_loader
    pm = importlib.import_module("distrib_la.plan")

    # Both loaders register the two new optional targets while preserving ABI 15.
    assert loader.LORRAX_FFI_ABI_VERSION == ffi_loader.LORRAX_FFI_ABI_VERSION == 15
    assert loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_eigh"] == "CusolverMpBatchedEighFfi"
    assert ffi_loader._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_eigh"] == "CusolverMpBatchedEighFfi"
    assert loader._ROCM_TARGET_SYMBOLS["lorrax_elpa_batched_eigh"] == "ElpaBatchedEighFfi"
    assert ffi_loader._ROCM_TARGET_SYMBOLS["lorrax_elpa_batched_eigh"] == "ElpaBatchedEighFfi"
    assert "build_elpa_hip.sh" in loader.target_build_hint("ROCM", "lorrax_elpa_batched_eigh")

    assert "batched_distributed_eigh" in _cusolvermp.__all__
    assert "batched_distributed_eigh" in _elpa.__all__

    # plan.py _IMPL wiring and ROUTE_BACKEND_BATCHED
    assert pm._IMPL[("eigh", "cusolvermp")]["many"] == "batched_distributed_eigh"
    assert pm._IMPL[("eigh", "elpa")]["many"] == "batched_distributed_eigh"

    mesh = _make_1x1_mesh()
    base = pm.plan("eigh", mesh, backend="off", batched_route="auto")
    mp_plan = replace(base, requested="distributed", backend="cusolvermp")
    elpa_plan = replace(base, requested="distributed", backend="elpa")
    assert mp_plan.batched_route == pm.ROUTE_BACKEND_BATCHED
    assert elpa_plan.batched_route == pm.ROUTE_BACKEND_BATCHED

    # CRITICAL: _entry("one") and _entry("many") for cusolvermp both pass _columns=True!
    for key in ("one", "many"):
        seen_cols = []
        # Inspect inner partial created by Plan._entry by patching _checked_eigh temporarily.
        orig = pm.Plan._checked_eigh
        def _spy(self, call, post):
            seen_cols.append((call.keywords.get("_columns"), post("cusolvermp", "W", "Q")))
            return orig(self, call, post)
        try:
            pm.Plan._checked_eigh = _spy
            mp_plan._entry(key)
        finally:
            pm.Plan._checked_eigh = orig
        assert seen_cols == [(True, ("W", "Q"))], f"key={key} failed _columns=True wiring: {seen_cols}"


# ---------------------------------------------------------------------------
# 4. _cusolvermp.py Batched Wrapper, Single Reuse, Fallback, & Async infos
# ---------------------------------------------------------------------------


def test_cusolvermp_batched_eigh_2x2_parity_columns_fallback_and_async_infos(monkeypatch):
    from distrib_la import _cusolvermp as mp, loader
    from distrib_la._result_check import eigh_errors

    mesh = _make_2x2_mesh()
    px = py = 2
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 77)

    called_targets: list[str] = []
    # Inject per-(rank_x, rank_y, q) info values: tests both positive (>0) and negative (<0) on a single rank.
    inject_info: dict[tuple[int, int, int], int] = {}

    def fake_ffi_call(target, outputs, **_kw):
        called_targets.append(target)

        if target == mp._BATCHED_EIGH_TARGET:
            def _invoke_batched(local_A, *, nq, n, mb, nb, ctx_key, compute_evecs):
                del nb, ctx_key, compute_evecs
                # Handler transposes row-major local_A into col-major internally.
                local_A_col = jnp.transpose(local_A, (0, 2, 1))
                all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_col, "x", axis=0), "y", axis=1)

                def _host_oracle(shards_np):
                    w, q_col = _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(mb))
                    infos_grid = np.zeros((px, py, int(nq)), dtype=np.int32)
                    for (rx, ry, q_idx), val in inject_info.items():
                        infos_grid[rx, ry, q_idx] = val
                    return w, q_col, infos_grid

                W_all, Q_all, I_all = jax.pure_callback(
                    _host_oracle,
                    (
                        jax.ShapeDtypeStruct((nq, n), jnp.float64),
                        jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A.dtype),
                        jax.ShapeDtypeStruct((px, py, nq), jnp.int32),
                    ),
                    all_xy,
                )
                rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
                return W_all, Q_all[rx, ry], I_all[rx, ry]

            return _invoke_batched

        assert target == mp._EIGH_TARGET

        def _invoke_single(local_A_T, *, n, mb, nb, ctx_key, compute_evecs):
            del nb, ctx_key, compute_evecs
            all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_T[None], "x", axis=0), "y", axis=1)

            def _host_oracle(shards_np):
                w, q_col = _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(mb))
                return w[0], q_col[:, :, 0]

            W_all, Q_all = jax.pure_callback(
                _host_oracle,
                (
                    jax.ShapeDtypeStruct((n,), jnp.float64),
                    jax.ShapeDtypeStruct((px, py, n // py, n // px), local_A_T.dtype),
                ),
                all_xy,
            )
            rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            return W_all, Q_all[rx, ry], local_A_T

        return _invoke_single

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(mp._JIT_CACHE)
    rng = np.random.default_rng(1703)
    try:
        mp._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda t, _p: t == mp._BATCHED_EIGH_TARGET)

        # 1) Batched F64 & C128, _columns=True and _columns=False, unpadded relabeled (C=3, C=4)
        for n, blk in ((24, 4), (32, 4)):
            for dtype in (np.float64, np.complex128):
                nq = 3
                A_np = np.stack([_hermitian(rng, n, dtype) for _ in range(nq)])
                A_sh = jax.device_put(A_np, NamedSharding(mesh, P(None, "x", "y")))
                for cols in (True, False):
                    W, Q = mp.batched_distributed_eigh(A_sh, mesh=mesh, block=blk, _columns=cols)
                    W_np, Q_np = np.asarray(W), np.asarray(Q)
                    for q in range(nq):
                        V = Q_np[q] if cols else Q_np[q].conj().T
                        scale = np.linalg.norm(A_np[q])
                        assert np.max(np.abs(W_np[q] - np.linalg.eigvalsh(A_np[q]))) < 1e-12 * scale
                        assert np.linalg.norm(A_np[q] @ V - V * W_np[q][None, :]) < 1e-12 * scale
                        assert np.linalg.norm(V.conj().T @ V - np.eye(n)) < 1e-12

        # 2) Sentinel-padded batched solve (side > n) for both _columns=True and _columns=False
        n_pad, side_pad = 12, 16
        A_p = np.stack([_hermitian(rng, n_pad, np.complex128) - 0.5 * np.eye(n_pad) for _ in range(2)])
        A_p_sh = jax.device_put(A_p, NamedSharding(mesh, P(None, "x", "y")))
        for cols in (True, False):
            Wp, Qp = mp.batched_distributed_eigh(A_p_sh, mesh=mesh, side=side_pad, block=4, _columns=cols)
            Wp_np, Qp_np = np.asarray(Wp), np.asarray(Qp)
            assert Wp_np.shape == (2, n_pad) and Qp_np.shape == (2, n_pad, n_pad)
            for q in range(2):
                V = Qp_np[q] if cols else Qp_np[q].conj().T
                scale = np.linalg.norm(A_p[q])
                assert np.max(np.abs(Wp_np[q] - np.linalg.eigvalsh(A_p[q]))) < 1e-12 * scale
                assert np.linalg.norm(A_p[q] @ V - V * Wp_np[q][None, :]) < 1e-12 * scale

        # 3) Single-matrix distributed_eigh delegates to batched_distributed_eigh when available
        called_targets.clear()
        mp._JIT_CACHE.clear()
        A_one = _hermitian(rng, 16, np.complex128)
        A_one_sh = jax.device_put(A_one, NamedSharding(mesh, P("x", "y")))
        W1, Q1 = mp.distributed_eigh(A_one_sh, mesh=mesh, block=4, _columns=True)
        assert called_targets == [mp._BATCHED_EIGH_TARGET]
        assert np.linalg.norm(A_one @ np.asarray(Q1) - np.asarray(Q1) * np.asarray(W1)[None, :]) < 1e-12 * np.linalg.norm(A_one)

        # 4) Async device infos: single-rank info > 0 AND info < 0 poison W with NaN across ALL ranks
        #    and trip eigh_errors to (inf, inf)!
        mp._JIT_CACHE.clear()
        A_err = np.stack([_hermitian(rng, 16, np.complex128) for _ in range(3)])
        A_err_sh = jax.device_put(A_err, NamedSharding(mesh, P(None, "x", "y")))
        inject_info.clear()
        inject_info[(1, 0, 1)] = 4    # positive non-convergence on rank (1,0) slice 1
        inject_info[(0, 1, 2)] = -7   # negative invalid-arg on rank (0,1) slice 2
        W_bad, Q_bad = mp.batched_distributed_eigh(A_err_sh, mesh=mesh, block=4, _columns=True)
        W_bad_np = np.asarray(W_bad)
        assert np.all(np.isfinite(W_bad_np[0]))
        assert np.all(np.isnan(W_bad_np[1]))
        assert np.all(np.isnan(W_bad_np[2]))
        res_err, orth_err = eigh_errors(A_err_sh, W_bad, Q_bad, mesh=mesh)
        assert np.isinf(float(res_err)) and np.isinf(float(orth_err))
        inject_info.clear()

        # 5) Fallback to lax.scan over distributed_eigh when batched target is absent
        called_targets.clear()
        mp._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda _t, _p: False)
        W_fb, Q_fb = mp.batched_distributed_eigh(A_err_sh, mesh=mesh, block=4, _columns=True)
        assert called_targets == [mp._EIGH_TARGET]
        for q in range(3):
            V = np.asarray(Q_fb)[q]
            assert np.linalg.norm(A_err[q] @ V - V * np.asarray(W_fb)[q][None, :]) < 1e-12 * np.linalg.norm(A_err[q])
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 5. _elpa.py Rank-Agnostic Tail Swap, Batched Wrapper, Padding, & Fallback
# ---------------------------------------------------------------------------


def test_elpa_batched_eigh_2x2_tail_swap_padding_o1_ws_and_fallback(monkeypatch):
    from distrib_la import _elpa as elpa, _mesh_ctx, loader

    mesh = _make_2x2_mesh()
    px = py = 2
    monkeypatch.setattr(_mesh_ctx, "validate_mesh", lambda m, require_square=False: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(_mesh_ctx, "ensure_registered", lambda _m, _t=None: None)
    monkeypatch.setattr(_mesh_ctx, "context_key", lambda _m: 88)

    # 1) Rank-agnostic _last_row_coupled & _swap on 2D and 3D with heterogeneous decoupled tails
    rng = np.random.default_rng(1704)
    n = 12
    A3 = np.zeros((3, n, n), dtype=np.complex128)
    # q=0: coupled up to row 7, decoupled diagonal tail [8..11]
    A3[0, :8, :8] = _hermitian(rng, 8, np.complex128)
    A3[0, 8:, 8:] = np.diag([-10.0, -11.0, -12.0, -13.0])
    # q=1: fully coupled (no swap needed; j = n - 1)
    A3[1] = _hermitian(rng, n, np.complex128)
    # q=2: purely diagonal (all rows decoupled; j = n - 1)
    A3[2] = np.diag(np.linspace(-2.0, 5.0, n))

    seen_last_coupled = []
    def _mock_solve_3d(a):
        # Verify q=0 moved a coupled row into the last row!
        a_np = np.asarray(a)
        seen_last_coupled.append(bool(np.any(a_np[0, -1, :-1] != 0)))
        return jnp.linalg.eigh(a)

    A3_sh = jax.device_put(A3, NamedSharding(mesh, P(None, "x", "y")))
    W_s, Q_s = elpa._last_row_coupled(_mock_solve_3d, mesh=mesh)(A3_sh)
    assert seen_last_coupled == [True]
    for q in range(3):
        V = np.asarray(Q_s)[q]
        W = np.asarray(W_s)[q]
        assert np.linalg.norm(A3[q] @ V - V * W[None, :]) < 1e-12 * max(1.0, np.linalg.norm(A3[q]))
        assert np.linalg.norm(V.conj().T @ V - np.eye(n)) < 1e-12

    # 2D still works identically
    W_2d, Q_2d = elpa._last_row_coupled(jnp.linalg.eigh, mesh=mesh)(
        jax.device_put(A3[0], NamedSharding(mesh, P("x", "y")))
    )
    assert np.linalg.norm(A3[0] @ np.asarray(Q_2d) - np.asarray(Q_2d) * np.asarray(W_2d)[None, :]) < 1e-12 * np.linalg.norm(A3[0])

    # 2) Full 2x2 batched_distributed_eigh with cyclic oracle + O(1) WS_out check + padding + fallback
    seen_calls: list[tuple[str, tuple]] = []

    def fake_ffi_call(target, outputs, **_kw):
        ws_shape = outputs[2].shape
        seen_calls.append((target, ws_shape))
        if target == elpa._BATCHED_EIGH_FFI_TARGET:
            def _invoke_batched(local_A_T, *, nq, n, nb, ctx_key, compute_evecs,
                                pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes):
                del ctx_key, compute_evecs, pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes
                all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_T, "x", axis=0), "y", axis=1)

                def _oracle(shards_np):
                    return _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(nb))

                W_all, Q_all = jax.pure_callback(
                    _oracle,
                    (
                        jax.ShapeDtypeStruct((nq, n), jnp.float64),
                        jax.ShapeDtypeStruct((px, py, nq, n // py, n // px), local_A_T.dtype),
                    ),
                    all_xy,
                )
                rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
                return W_all, Q_all[rx, ry], jnp.zeros(ws_shape, jnp.uint8), local_A_T

            return _invoke_batched

        assert target == elpa._EIGH_FFI_TARGET

        def _invoke_single(local_A_T, *, n, nb, ctx_key, compute_evecs,
                           pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes):
            del ctx_key, compute_evecs, pool_bytes, rb_back_bytes, rb_stedc_bytes, rb_other_bytes
            all_xy = jax.lax.all_gather(jax.lax.all_gather(local_A_T[None], "x", axis=0), "y", axis=1)

            def _oracle(shards_np):
                w, q_col = _cyclic_eigh_oracle(np.asarray(shards_np), p=px, mb=int(nb))
                return w[0], q_col[:, :, 0]

            W_all, Q_all = jax.pure_callback(
                _oracle,
                (
                    jax.ShapeDtypeStruct((n,), jnp.float64),
                    jax.ShapeDtypeStruct((px, py, n // py, n // px), local_A_T.dtype),
                ),
                all_xy,
            )
            rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            return W_all, Q_all[rx, ry], jnp.zeros(ws_shape, jnp.uint8), local_A_T

        return _invoke_single

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_jit = dict(elpa._JIT_CACHE)
    try:
        elpa._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda t, _p: t == elpa._BATCHED_EIGH_FFI_TARGET)

        for dtype in (np.float64, np.complex128):
            nq, n_e = 3, 16
            Ae = np.stack([_hermitian(rng, n_e, dtype) for _ in range(nq)])
            Ae_sh = jax.device_put(Ae, NamedSharding(mesh, P(None, "x", "y")))
            W, Q = elpa.batched_distributed_eigh(Ae_sh, mesh=mesh, block_size=2)
            assert seen_calls[-1] == (
                elpa._BATCHED_EIGH_FFI_TARGET,
                (elpa.workspace_bytes(n_e, px, dtype),),
            )
            for q in range(nq):
                V = np.asarray(Q)[q]
                scale = np.linalg.norm(Ae[q])
                assert np.max(np.abs(np.asarray(W)[q] - np.linalg.eigvalsh(Ae[q]))) < 1e-12 * scale
                assert np.linalg.norm(Ae[q] @ V - V * np.asarray(W)[q][None, :]) < 1e-12 * scale
                assert np.linalg.norm(V.conj().T @ V - np.eye(n_e)) < 1e-12

        # Sentinel-padded ELPA batched solve (n=12 -> side=16, nb=4)
        Ap = np.stack([_hermitian(rng, 12, np.complex128) - 0.5 * np.eye(12) for _ in range(2)])
        Ap_sh = jax.device_put(Ap, NamedSharding(mesh, P(None, "x", "y")))
        Wp, Qp = elpa.batched_distributed_eigh(Ap_sh, mesh=mesh, side=16, block_size=4)
        assert Wp.shape == (2, 12) and Qp.shape == (2, 12, 12)
        for q in range(2):
            V = np.asarray(Qp)[q]
            assert np.linalg.norm(Ap[q] @ V - V * np.asarray(Wp)[q][None, :]) < 1e-12 * np.linalg.norm(Ap[q])

        # Fallback when batched target is absent
        seen_calls.clear()
        elpa._JIT_CACHE.clear()
        monkeypatch.setattr(loader, "has_target", lambda _t, _p: False)
        W_fb, Q_fb = elpa.batched_distributed_eigh(Ap_sh, mesh=mesh, side=16, block_size=4)
        assert seen_calls == [(elpa._EIGH_FFI_TARGET, (elpa.workspace_bytes(16, px, np.complex128),))]
        for q in range(2):
            V = np.asarray(Q_fb)[q]
            assert np.linalg.norm(Ap[q] @ V - V * np.asarray(W_fb)[q][None, :]) < 1e-12 * np.linalg.norm(Ap[q])
    finally:
        elpa._JIT_CACHE.clear()
        elpa._JIT_CACHE.update(saved_jit)


# ---------------------------------------------------------------------------
# 6. _batch_reshard Fused solve_lu Exchange & Software-Pipelined Rounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("nb,nrhs", [(1, 4), (3, 6), (4, 8), (7, 12)])
def test_batch_reshard_fused_solve_lu_hlo_and_parity(dtype, nb, nrhs):
    """solve_lu fuses A & B into ONE input all_to_all (2 total, not 3) with <1e-13 parity."""
    from distrib_la import _batch_reshard as br

    mesh = _make_2x2_mesh()
    n = 8
    rng = np.random.default_rng(1705 + nb * 17 + nrhs)
    A = rng.standard_normal((nb, n, n)) + 6.0 * np.eye(n)
    B = rng.standard_normal((nb, n, nrhs))
    if np.dtype(dtype).kind == "c":
        A = A + 1j * rng.standard_normal((nb, n, n))
        B = B + 1j * rng.standard_normal((nb, n, nrhs))
    A, B = A.astype(dtype), B.astype(dtype)

    face = NamedSharding(mesh, P(None, "x", "y"))
    A_sh, B_sh = jax.device_put(A, face), jax.device_put(B, face)

    sig = (((nb, n, n), str(A.dtype)), ((nb, n, nrhs), str(B.dtype)))
    prog = br.reshard_program("solve_lu", mesh, sig)
    stablehlo = prog.lower(A_sh, B_sh).as_text()
    # Fused pair: exactly 1 input all_to_all + 1 output all_to_all = 2 (was 3).
    assert len(re.findall(r"stablehlo\.all_to_all\b", stablehlo)) == 2

    X = prog(A_sh, B_sh)
    X_np = np.asarray(X)
    ref = np.linalg.solve(A, B)
    np.testing.assert_allclose(X_np, ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("nb", [5, 6, 7, 10, 11, 16])
def test_batch_reshard_pipelined_rounds_parity_nondivisible_and_hbm_halving(mesh_kind, nb):
    """Pipelined reshard_rounds_call gives <1e-13 parity across rounds=1,2,3 & halves micro-slice."""
    from distrib_la import _batch_reshard as br

    mesh = _make_1x1_mesh() if mesh_kind == "1x1" else _make_2x2_mesh()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1706 + nb * 13 + (0 if mesh_kind == "1x1" else 1))
    n, nrhs = 8, 6

    A_h = np.stack([_hermitian(rng, n, np.complex128) for _ in range(nb)])
    A_h_sh = jax.device_put(A_h, face)
    w1, z1 = br.reshard_rounds_call("eigh", mesh, A_h_sh, rounds=1)
    for r in (2, 3):
        wr, zr = br.reshard_rounds_call("eigh", mesh, A_h_sh, rounds=r)
        np.testing.assert_allclose(np.asarray(wr), np.asarray(w1), atol=1e-13, rtol=1e-13)
        for q in range(nb):
            zq = np.asarray(zr)[q]
            scale = np.linalg.norm(A_h[q])
            assert np.linalg.norm(A_h[q] @ zq - zq * np.asarray(wr)[q][None, :]) < 1e-12 * scale
            assert np.linalg.norm(zq.conj().T @ zq - np.eye(n)) < 1e-12

    # Shifted=True remains on non-pipelined path and matches exact parity
    if nb == 6 and mesh_kind == "2x2":
        ws, zs = br.reshard_rounds_call("eigh", mesh, A_h_sh, rounds=2, shifted=True)
        np.testing.assert_allclose(np.asarray(ws), np.asarray(w1), atol=1e-12, rtol=1e-12)
        for q in range(nb):
            zq = np.asarray(zs)[q]
            assert np.linalg.norm(A_h[q] @ zq - zq * np.asarray(ws)[q][None, :]) < 1e-12 * np.linalg.norm(A_h[q])

    # solve_lu pipelined across rounds=1,2,3 (non-square NRHS=6, non-divisible nb)
    A_lu = (rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n)) + 6.0 * np.eye(n))
    B_lu = rng.standard_normal((nb, n, nrhs)) + 1j * rng.standard_normal((nb, n, nrhs))
    A_lu_sh, B_lu_sh = jax.device_put(A_lu, face), jax.device_put(B_lu, face)
    X1 = br.reshard_rounds_call("solve_lu", mesh, A_lu_sh, B_lu_sh, rounds=1)
    ref_x = np.linalg.solve(A_lu, B_lu)
    np.testing.assert_allclose(np.asarray(X1), ref_x, atol=1e-13, rtol=1e-13)
    for r in (2, 3):
        Xr = br.reshard_rounds_call("solve_lu", mesh, A_lu_sh, B_lu_sh, rounds=r)
        np.testing.assert_allclose(np.asarray(Xr), ref_x, atol=1e-13, rtol=1e-13)


def test_batch_reshard_pipelined_hlo_single_shard_map_and_halved_microslice():
    """Verify HBM-safe micro-slice halving (m=4 instead of 8 for nb=16, P=4, rounds=2) & 1 outer shard_map."""
    from distrib_la import _batch_reshard as br

    mesh = _make_2x2_mesh()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nb, n, nrhs = 16, 8, 6
    A_sh = jax.ShapeDtypeStruct((nb, n, n), np.complex128, sharding=face)
    B_sh = jax.ShapeDtypeStruct((nb, n, nrhs), np.complex128, sharding=face)

    # Trigger cache build via jax.jit lowering for eigh and solve_lu (nb=16, P=4, rounds=2 -> m0=8, local_share0=2 -> halved m=4!)
    low_eigh = jax.jit(lambda a: br.reshard_rounds_call("eigh", mesh, a, rounds=2)).lower(A_sh).as_text()
    low_lu = jax.jit(lambda a, b: br.reshard_rounds_call("solve_lu", mesh, a, b, rounds=2)).lower(A_sh, B_sh).as_text()

    # Micro-slice m=4 -> all_to_all operand has leading dim 4 (NOT 8!), and lax.scan while loop is present (n_rounds=4 > 2).
    assert "stablehlo.while" in low_eigh
    assert "stablehlo.while" in low_lu
    eigh_a2a = re.findall(r"stablehlo\.all_to_all.*tensor<(\d+)x", low_eigh)
    lu_a2a = re.findall(r"stablehlo\.all_to_all.*tensor<(\d+)x", low_lu)
    assert eigh_a2a and all(int(dim) == 4 for dim in eigh_a2a), f"Expected halved micro-slice 4, got {eigh_a2a}"
    assert lu_a2a and all(int(dim) == 4 for dim in lu_a2a), f"Expected halved micro-slice 4, got {lu_a2a}"
    # No nested call boundary around the scan body (single outer shard_map inlined cleanly).
    assert "call @reshard" not in low_eigh and "call @reshard" not in low_lu
