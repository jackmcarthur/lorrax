// ctx.h — shared cuSOLVERMp/NCCL context and common FFI helpers.
// cuSOLVERMp >= 0.9.1 and cuBLASMp >= 0.10.0 are strictly NCCL-native.
#pragma once

#include <climits>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <cublas_v2.h>
#include <cublasmp.h>
#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <nccl.h>
#include <nvtx3/nvToolsExt.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ctx_registry.h"
#include "transpose_inplace.h"

namespace lorrax_ffi::cusolvermp {

struct LorraxCusolverMpCtx {
    int rank = -1;
    int world_size = 0;
    int p = 0, q = 0;
    bool grid_layout_col_major = true;
    int local_device_id = 0;
    int cusolvermp_version = 0;  // MAJOR*10000 + MINOR*100 + PATCH

    // Owned NCCL / CUDA / cuSOLVERMp resources.
    ncclComm_t         nccl_comm = nullptr;
    cudaStream_t       stream    = nullptr;
    cusolverMpHandle_t handle    = nullptr;
    cusolverMpGrid_t   grid      = nullptr;

    // Pooled cross-stream events (created once in create_context; avoids
    // per-call cudaEventDestroy stalls under cuda_malloc_async).
    cudaEvent_t ev_xla_in  = nullptr;
    cudaEvent_t ev_ctx_out = nullptr;

    // Persistent high-water-mark workspaces + single-int device info buffer.
    void*  d_workspace       = nullptr;
    size_t d_workspace_bytes = 0;
    void*  h_workspace       = nullptr;
    size_t h_workspace_bytes = 0;
    int*   d_info            = nullptr;

    // Guards mutable workspace, stream submission, and lazy handle state on this ctx.
    mutable std::mutex ws_mu;

    // Lazily initialised cuBLASMp handle + grid sharing nccl_comm and stream.
    cublasMpHandle_t cublasmp_handle   = nullptr;
    cublasHandle_t   local_blas_handle = nullptr;
    cublasMpGrid_t   cublasmp_grid     = nullptr;

    // Dedicated event pair + mutex for distributed active-subspace collectives.
    cudaEvent_t active_subspace_ev_xla_in  = nullptr;
    cudaEvent_t active_subspace_ev_ctx_out = nullptr;
    std::mutex  active_subspace_mutex;
    std::vector<int32_t> active_subspace_host_ranges;
};

// Cap on persistent cudaMalloc device workspace retained on Ctx across calls
// (2 GiB; keeps stable addresses for NCCL VMM window caching without pinning
// multi-GB memory permanently outside XLA's pool).
inline constexpr size_t kMaxPersistentDeviceWorkspaceBytes = size_t(2) << 30;

using CtxCleanupFn = void (*)(LorraxCusolverMpCtx*);
void register_ctx_cleanup_hook(CtxCleanupFn fn);

void ensure_workspace_locked(LorraxCusolverMpCtx* ctx, size_t d_need, size_t h_need);
bool try_ensure_device_workspace_locked(LorraxCusolverMpCtx* ctx, size_t d_need, void** d_out);
bool release_device_workspace_locked(LorraxCusolverMpCtx* ctx);

void ensure_workspace(LorraxCusolverMpCtx* ctx, size_t d_need, size_t h_need);
bool try_ensure_device_workspace(LorraxCusolverMpCtx* ctx, size_t d_need, void** d_out);
bool release_device_workspace(LorraxCusolverMpCtx* ctx);
void release_all_device_workspaces();
void ensure_cublasmp(LorraxCusolverMpCtx* ctx);
cudaError_t mark_host_workspace_async_locked(LorraxCusolverMpCtx* ctx);

inline ::xla::ffi::Error ensure_local_blas(LorraxCusolverMpCtx* ctx)
{
    if (!ctx->local_blas_handle) {
        cublasStatus_t st = cublasCreate(&ctx->local_blas_handle);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                     "cublasCreate(local_blas_handle) failed: status=" +
                                     std::to_string(int(st)));
        }
    }
    cublasStatus_t st = cublasSetStream(ctx->local_blas_handle, ctx->stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 "cublasSetStream(local_blas_handle) failed: status=" +
                                 std::to_string(int(st)));
    }
    st = cublasSetPointerMode(ctx->local_blas_handle, CUBLAS_POINTER_MODE_HOST);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 "cublasSetPointerMode(local_blas_handle) failed: status=" +
                                 std::to_string(int(st)));
    }
    return ::xla::ffi::Error::Success();
}

// Non-conjugate transpose of a col-major (n x m, lda=n) tile into a col-major
// (m x n, ldc=m) tile via cuBLAS geam: maps row-major (m x n) <-> col-major (m x n).
template <typename T>
inline ::xla::ffi::Error transpose_tile(LorraxCusolverMpCtx* ctx, int64_t m, int64_t n,
                                        const T* src, T* dst)
{
    if (m <= 0 || n <= 0) return ::xla::ffi::Error::Success();
    if (m > INT32_MAX || n > INT32_MAX) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument,
                                 "cuSOLVERMp transpose tile exceeds int32 cuBLAS extent");
    }
    const int mi = static_cast<int>(m), ni = static_cast<int>(n);
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
    if constexpr (std::is_same_v<T, double>) {
        const double alpha = 1.0, beta = 0.0;
        st = cublasDgeam(ctx->local_blas_handle, CUBLAS_OP_T, CUBLAS_OP_T,
                         mi, ni, &alpha, src, ni, &beta, src, ni, dst, mi);
    } else {
        const cuDoubleComplex alpha = {1.0, 0.0}, beta = {0.0, 0.0};
        st = cublasZgeam(ctx->local_blas_handle, CUBLAS_OP_T, CUBLAS_OP_T,
                         mi, ni, &alpha,
                         reinterpret_cast<const cuDoubleComplex*>(src), ni,
                         &beta,
                         reinterpret_cast<const cuDoubleComplex*>(src), ni,
                         reinterpret_cast<cuDoubleComplex*>(dst), mi);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 "cublasGeam(tile transpose) failed: status=" +
                                 std::to_string(int(st)));
    }
    return ::xla::ffi::Error::Success();
}

// Zero-allocation in-place transpose of a square (n x n) tile on ctx->stream:
// maps row-major (n x n) <-> col-major (n x n) with zero extra GPU HBM.
template <typename T>
inline ::xla::ffi::Error transpose_tile_inplace(LorraxCusolverMpCtx* ctx, int64_t n, T* data)
{
    if (n < 0) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument,
                                 "transpose_tile_inplace: n must be >= 0");
    }
    if (n <= 1) return ::xla::ffi::Error::Success();
    const cudaError_t st = transpose_inplace_square<T>(n, data, ctx->stream);
    if (st != cudaSuccess) {
        std::ostringstream os;
        os << "CUDA error (transpose_inplace_square): " << cudaGetErrorName(st)
           << " -- " << cudaGetErrorString(st);
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal, os.str());
    }
    return ::xla::ffi::Error::Success();
}

// ---- Shared FFI helpers (header-only, hidden via exports_cuda.map *lorrax_ffi*) ----
struct NvtxRange {
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

inline bool checked_add(size_t a, size_t b, size_t* out) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    *out = a + b;
    return true;
}

inline bool checked_mul(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    *out = a * b;
    return true;
}

inline bool checked_align_up(size_t n, size_t alignment, size_t* out) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) return false;
    const size_t mask = alignment - 1;
    if (n > std::numeric_limits<size_t>::max() - mask) return false;
    *out = (n + mask) & ~mask;
    return true;
}

inline size_t align256(size_t n) {
    if (n > std::numeric_limits<size_t>::max() - size_t(255)) {
        return std::numeric_limits<size_t>::max();
    }
    return (n + size_t(255)) & ~size_t(255);
}
inline size_t align64(size_t n) {
    if (n > std::numeric_limits<size_t>::max() - size_t(63)) {
        return std::numeric_limits<size_t>::max();
    }
    return (n + size_t(63)) & ~size_t(63);
}

inline ::xla::ffi::Error cuda_err(const char* what, cudaError_t st)
{
    std::ostringstream os;
    os << "CUDA error (" << what << "): " << cudaGetErrorName(st)
       << " -- " << cudaGetErrorString(st);
    return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal, os.str());
}

inline ::xla::ffi::Error cross_stream_wait_pooled(
    cudaStream_t waiter, cudaStream_t signaller, cudaEvent_t ev,
    const char* nvtx_tag = nullptr)
{
    if (nvtx_tag) nvtxRangePushA(nvtx_tag);
    cudaError_t st = cudaEventRecord(ev, signaller);
    if (st == cudaSuccess) st = cudaStreamWaitEvent(waiter, ev, 0);
    if (nvtx_tag) nvtxRangePop();
    return st == cudaSuccess ? ::xla::ffi::Error::Success()
                             : cuda_err("cross_stream_wait_pooled", st);
}

// RAII cross-stream fence between XLA's execution stream and ctx->stream.
// Once started, guarantees xla_stream waits on ctx->ev_ctx_out even on early
// error returns so XLA cannot recycle operand/result/scratch buffers while
// already-enqueued cuSOLVERMp/CUDA work on ctx->stream is still in flight.
// Must be constructed AFTER locking ctx->ws_mu so its destructor runs while
// ctx->ws_mu is still held.
class ContextStreamJoin {
public:
    ContextStreamJoin(cudaStream_t xla_stream, LorraxCusolverMpCtx* ctx,
                      const char* nvtx_tag = nullptr)
        : xla_stream_(xla_stream), ctx_(ctx), nvtx_tag_(nvtx_tag) {}

    ::xla::ffi::Error start() {
        auto err = cross_stream_wait_pooled(ctx_->stream, xla_stream_, ctx_->ev_xla_in, nvtx_tag_);
        if (err.success()) armed_ = true;
        return err;
    }

    ::xla::ffi::Error finish() {
        armed_ = false;
        return cross_stream_wait_pooled(xla_stream_, ctx_->stream, ctx_->ev_ctx_out, nvtx_tag_);
    }

    ~ContextStreamJoin() {
        if (armed_) {
            (void)cross_stream_wait_pooled(xla_stream_, ctx_->stream, ctx_->ev_ctx_out);
        }
    }

    ContextStreamJoin(const ContextStreamJoin&) = delete;
    ContextStreamJoin& operator=(const ContextStreamJoin&) = delete;

private:
    cudaStream_t xla_stream_;
    LorraxCusolverMpCtx* ctx_;
    const char* nvtx_tag_;
    bool armed_ = false;
};

// RAII host-workspace async-use guard. Must be constructed AFTER locking
// ctx->ws_mu so any early error return after enqueueing a host-workspace user
// records ctx's host-workspace readiness event on ctx->stream before unlock.
class AsyncHostWsGuard {
public:
    explicit AsyncHostWsGuard(LorraxCusolverMpCtx* ctx) : ctx_(ctx) {}

    void mark_active() { active_ = true; }

    ::xla::ffi::Error finish() {
        if (!active_) return ::xla::ffi::Error::Success();
        active_ = false;
        const cudaError_t st = mark_host_workspace_async_locked(ctx_);
        return st == cudaSuccess ? ::xla::ffi::Error::Success()
                                 : cuda_err("mark_host_workspace_async_locked", st);
    }

    ~AsyncHostWsGuard() {
        if (active_) {
            (void)mark_host_workspace_async_locked(ctx_);
        }
    }

    AsyncHostWsGuard(const AsyncHostWsGuard&) = delete;
    AsyncHostWsGuard& operator=(const AsyncHostWsGuard&) = delete;

private:
    LorraxCusolverMpCtx* ctx_;
    bool active_ = false;
};

inline ::xla::ffi::Error resolve_ctx(int64_t ctx_key, const char* who,
                                     LorraxCusolverMpCtx** out)
{
    const int64_t h = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "cusolvermp");
    *out = reinterpret_cast<LorraxCusolverMpCtx*>(h);
    if (*out == nullptr) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument,
                                 std::string(who) + ": ctx_handle is null");
    }
    return ::xla::ffi::Error::Success();
}

inline ::xla::ffi::Error ensure_host_workspace_locked(LorraxCusolverMpCtx* ctx, size_t h_need)
{
    try {
        ensure_workspace_locked(ctx, 0, h_need);
    } catch (const std::exception& ex) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kResourceExhausted, ex.what());
    }
    return ::xla::ffi::Error::Success();
}

inline ::xla::ffi::Error ensure_host_workspace(LorraxCusolverMpCtx* ctx, size_t h_need)
{
    std::lock_guard<std::mutex> lock(ctx->ws_mu);
    return ensure_host_workspace_locked(ctx, h_need);
}

inline ::xla::ffi::Error acquire_device_workspace_locked(
    LorraxCusolverMpCtx* ctx, ::xla::ffi::ScratchAllocator& scratch,
    size_t total_bytes, const char* who, void** d_out)
{
    *d_out = nullptr;
    if (total_bytes == 0) return ::xla::ffi::Error::Success();
    if (!try_ensure_device_workspace_locked(ctx, total_bytes, d_out)) {
        auto ws_opt = scratch.Allocate(total_bytes);
        if (!ws_opt.has_value()) {
            std::ostringstream os;
            os << who << ": XLA scratch allocator failed to provide "
               << total_bytes << " bytes (rank " << ctx->rank << ")";
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kResourceExhausted, os.str());
        }
        *d_out = *ws_opt;
    }
    return ::xla::ffi::Error::Success();
}

inline ::xla::ffi::Error acquire_device_workspace(
    LorraxCusolverMpCtx* ctx, ::xla::ffi::ScratchAllocator& scratch,
    size_t total_bytes, const char* who, void** d_out)
{
    std::lock_guard<std::mutex> lock(ctx->ws_mu);
    return acquire_device_workspace_locked(ctx, scratch, total_bytes, who, d_out);
}

// Acquire device workspace + 2*n_slots device int info buffer (zeroed on ctx->stream).
inline ::xla::ffi::Error acquire_device_workspace_and_infos_locked(
    LorraxCusolverMpCtx* ctx, ::xla::ffi::ScratchAllocator& scratch,
    size_t d_ws, int64_t n_slots, const char* who,
    void** d_work_out, int** d_infos_out)
{
    *d_work_out = nullptr;
    *d_infos_out = nullptr;
    if (n_slots < 0) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument,
                                 std::string(who) + ": n_slots must be >= 0");
    }
    size_t work_aligned = 0;
    if (!checked_align_up(d_ws, 256, &work_aligned)) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kResourceExhausted,
                                 std::string(who) + ": device workspace size overflow");
    }
    size_t info_bytes = 0;
    if (n_slots > 0) {
        if (!checked_mul(static_cast<size_t>(n_slots), size_t(2) * sizeof(int), &info_bytes)) {
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kResourceExhausted,
                                     std::string(who) + ": info buffer size overflow");
        }
    }
    size_t total = 0;
    if (!checked_add(work_aligned, info_bytes, &total)) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kResourceExhausted,
                                 std::string(who) + ": total workspace size overflow");
    }
    if (total == 0) return ::xla::ffi::Error::Success();
    void* dev_buf = nullptr;
    if (auto err = acquire_device_workspace_locked(ctx, scratch, total, who, &dev_buf); !err.success())
        return err;
    char* base = static_cast<char*>(dev_buf);
    if (d_ws > 0) *d_work_out = base;
    if (info_bytes > 0) {
        *d_infos_out = reinterpret_cast<int*>(base + work_aligned);
        if (cudaError_t st = cudaMemsetAsync(*d_infos_out, 0, info_bytes, ctx->stream);
            st != cudaSuccess)
            return cuda_err("cudaMemsetAsync(d_infos)", st);
    }
    return ::xla::ffi::Error::Success();
}

inline ::xla::ffi::Error acquire_device_workspace_and_infos(
    LorraxCusolverMpCtx* ctx, ::xla::ffi::ScratchAllocator& scratch,
    size_t d_ws, int64_t n_slots, const char* who,
    void** d_work_out, int** d_infos_out)
{
    std::lock_guard<std::mutex> lock(ctx->ws_mu);
    return acquire_device_workspace_and_infos_locked(
        ctx, scratch, d_ws, n_slots, who, d_work_out, d_infos_out);
}

template <typename Fn>
inline ::xla::ffi::Error dispatch_f64_c128(::xla::ffi::DataType dtype,
                                           const char* who, Fn&& fn)
{
    switch (dtype) {
        case ::xla::ffi::DataType::F64:
            return fn(static_cast<double*>(nullptr));
        case ::xla::ffi::DataType::C128:
            return fn(static_cast<std::complex<double>*>(nullptr));
        default: {
            std::ostringstream os;
            os << who << ": unsupported dtype " << static_cast<int>(dtype)
               << " (supported: F64, C128)";
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
}

}  // namespace lorrax_ffi::cusolvermp
