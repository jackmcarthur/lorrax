// batched_potrf_ffi.cc — XLA FFI handler for a stack of cusolverMpPotrf
// calls sharing the full (Px, Py) process grid.
//
// No native batched potrf in cuSOLVERMp (confirmed through v0.8.0).
// The "batching" is a C++ for-loop over q; the handle, grid, matrix
// descriptor, and workspace are built once per FFI call and reused.
//
// Sharding contract (matches distributed_eigh):
//   A : shape (Nq, N, N), P(None, 'x', 'y') on (Px, Py) mesh.
//       Per-rank local: (Nq, N/Px, N/Py) row-major.
//       Python pre-transposes the inner two dims → (Nq, N/Py, N/Px)
//       row-major ≡ (N/Px, N/Py) col-major per slice, which is what
//       cuSOLVERMp's grid (Px, Py) expects with mb=N/Px, nb=N/Py,
//       lld=N/Px.
//
// Context (`ctx_handle`) is the world-wide LorraxCusolverMpCtx (the
// same one used by distributed_eigh).  Must be created with
// `grid_layout_col_major=false` so cuSOLVERMp's rank→tile mapping
// matches JAX's row-major mesh reshape (rank = x_idx*Py + y_idx).

#include "../common/ctx_registry.h"
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <vector>

#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <nvtx3/nvToolsExt.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "cusolvermp_interface.h"
#include "ctx.h"
#include "mp_plan_cache.h"
#include "info.h"

namespace lorrax_ffi::cusolvermp_batched_potrf {

namespace ffi = ::xla::ffi;
using lorrax_ffi::cusolvermp::LorraxCusolverMpCtx;
using lorrax_ffi::cusolvermp::ensure_workspace;
namespace mp = lorrax_ffi::cusolvermp::mp;
using lorrax_ffi::cusolvermp::MpPlan;
using lorrax_ffi::cusolvermp::MpPlanKey;
using lorrax_ffi::cusolvermp::mp_plan;
using lorrax_ffi::cusolvermp::kMpPotrf;

struct NvtxRange {
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

static ffi::Error cross_stream_wait_pooled(cudaStream_t waiter,
                                           cudaStream_t signaller,
                                           cudaEvent_t  ev) {
    NvtxRange range("potrf.cross_stream_wait");
    LORRAX_GPU_CHECK(cudaEventRecord(ev, signaller));
    LORRAX_GPU_CHECK(cudaStreamWaitEvent(waiter, ev, 0));
    return ffi::Error::Success();
}

template <typename T>
static ffi::Error BatchedPotrfImpl(
    int64_t nq, int64_t n, int64_t mb, int64_t nb,
    cudaStream_t xla_stream,
    LorraxCusolverMpCtx* ctx,
    ffi::ScratchAllocator& scratch,
    const T* d_A_in, T* d_L_out)
{
    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(
        ctx->stream, xla_stream, ctx->ev_xla_in));

    const int Px = ctx->p;
    const int Py = ctx->q;
    const int64_t lld_A      = (n + Px - 1) / Px;   // local rows per rank
    const int64_t local_cols = (n + Py - 1) / Py;   // local cols per rank
    const int64_t slice_elems = lld_A * local_cols;

    // Copy full batch into output, then factor each slice in place.
    // When the caller declares input_output_aliases={0: 0} on the
    // ffi_call, XLA reuses A's buffer for L and the pointers are
    // equal — skip the memcpy entirely.  At Si scale this saves ~1 GB
    // of transient VRAM per rank for potrf and ~1.7 GB for potrs.
    if (d_L_out != static_cast<const T*>(d_A_in)) {
        NvtxRange range("potrf.copy_A_to_L");
        LORRAX_GPU_CHECK(cudaMemcpyAsync(
            d_L_out, d_A_in,
            nq * slice_elems * sizeof(T),
            cudaMemcpyDeviceToDevice, ctx->stream));
    }

    // The descriptor and the Potrf workspace sizes, once per shape (mp_plan_cache.h).
    const MpPlan* plan = nullptr;
    const int plan_rc = mp_plan(MpPlanKey{kMpPotrf, reinterpret_cast<int64_t>(ctx),
            int64_t(mp::CudaDataTypeOf<T>::value), n, mb, nb, lld_A, 0, 0, 0, 0},
        &plan, [&](MpPlan& p) -> int {
            NvtxRange range("potrf.plan");
            auto st = cusolverMpCreateMatrixDesc(&p.desc[0], ctx->grid, mp::CudaDataTypeOf<T>::value,
                                                 n, n, mb, nb, 0, 0, lld_A);
            if (st == CUSOLVER_STATUS_SUCCESS)
                st = mp::PotrfBufferSize<T>(ctx->handle, CUBLAS_FILL_MODE_LOWER, n,
                                            d_L_out, 1, 1, p.desc[0], &p.d_ws, &p.h_ws);
            return int(st);
        });
    if (plan_rc) {
        std::ostringstream os;
        os << "cusolverMp potrf plan (descriptor, Potrf_bufferSize) failed: status=" << plan_rc;
        return ffi::Error(ffi::ErrorCode::kInternal, os.str());
    }
    cusolverMpMatrixDescriptor_t descA = plan->desc[0];
    size_t d_ws = plan->d_ws, h_ws = plan->h_ws;
    cusolverStatus_t mp_st = CUSOLVER_STATUS_SUCCESS;
    // Device workspace from XLA's scratch allocator (inside the pool, released
    // when the call's stream work is done -- the exit cross-stream wait orders
    // it), as eigh_ffi.cc does.  The context's grow-only cudaMalloc workspace
    // used here before stayed resident outside the pool after the call:
    // 23.5 GB/rank after a one-tile 51200 c128 potrf on 2x2, which every later
    // op in the process then ran out of memory against.  Host side unchanged.
    try {
        NvtxRange range("potrf.ensure_workspace");
        ensure_workspace(ctx, 0, h_ws);
    } catch (const std::exception& ex) {
        return ffi::Error(ffi::ErrorCode::kResourceExhausted, ex.what());
    }
    const size_t work_aligned = (d_ws + 255) & ~size_t(255);
    const size_t info_bytes = nq > 0 ? static_cast<size_t>(2 * nq) * sizeof(int) : 0;
    void* d_work = nullptr;
    int* d_infos = nullptr;
    if (work_aligned + info_bytes > 0) {
        auto ws_opt = scratch.Allocate(work_aligned + info_bytes);
        if (!ws_opt.has_value()) {
            std::ostringstream os;
            os << "cuSOLVERMp potrf: XLA scratch allocator failed to provide "
               << (work_aligned + info_bytes) << " bytes of workspace (n=" << n << ")";
            return ffi::Error(ffi::ErrorCode::kResourceExhausted, os.str());
        }
        char* base = static_cast<char*>(*ws_opt);
        if (d_ws > 0) d_work = base;
        if (info_bytes > 0) {
            d_infos = reinterpret_cast<int*>(base + work_aligned);
            LORRAX_GPU_CHECK(cudaMemsetAsync(d_infos, 0, info_bytes, ctx->stream));
        }
    }

    for (int64_t q = 0; q < nq; ++q) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "potrf.Potrf[q=%lld]",
                      static_cast<long long>(q));
        NvtxRange range(tag);
        T* slice_ptr = d_L_out + q * slice_elems;
        mp_st = mp::Potrf<T>(
            ctx->handle, CUBLAS_FILL_MODE_LOWER, n,
            slice_ptr, 1, 1, descA,
            d_work, d_ws,
            ctx->h_workspace, ctx->h_workspace_bytes,
            d_infos + q);
        if (mp_st != CUSOLVER_STATUS_SUCCESS) {
            std::ostringstream os;
            os << "cusolverMpPotrf (q=" << q << ") failed: status=" << (int)mp_st;
            return ffi::Error(ffi::ErrorCode::kInternal, os.str());
        }
    }

    if (nq > 0) {
        int* d_max = d_infos + nq;
        if (ncclAllReduce(d_infos, d_max, static_cast<size_t>(nq), ncclInt, ncclMax,
                          ctx->nccl_comm, ctx->stream) != ncclSuccess) {
            return ffi::Error(ffi::ErrorCode::kInternal, "cuSOLVERMp potrf: ncclAllReduce(infos) failed");
        }
        std::vector<int> both(static_cast<size_t>(2 * nq), 0);
        LORRAX_GPU_CHECK(cudaMemcpyAsync(both.data(), d_infos, info_bytes,
                                         cudaMemcpyDeviceToHost, ctx->stream));
        LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
        for (int64_t q = 0; q < nq; ++q) {
            const int info = both[q] != 0 ? both[q] : both[nq + q];
            if (info != 0)
                return info_error(ctx, "cusolverMpPotrf",
                                  "the leading minor is not positive definite",
                                  info, n, mb, q);
        }
    }

    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(
        xla_stream, ctx->stream, ctx->ev_ctx_out));
    return ffi::Error::Success();
}

static ffi::Error BatchedPotrfDispatch(
    cudaStream_t stream,
    ffi::ScratchAllocator scratch,
    ffi::AnyBuffer A,
    ffi::Result<ffi::AnyBuffer> L_out,
    int64_t nq, int64_t n, int64_t mb, int64_t nb,
    int64_t ctx_key)
{
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "cusolvermp");
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(ctx_handle);
    if (ctx == nullptr) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrf: ctx_handle is null");
    }
    const auto dtype = A.element_type();
    if (L_out->element_type() != dtype) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrf: L output dtype must match A");
    }
    switch (dtype) {
        case ffi::DataType::F64:
            return BatchedPotrfImpl<double>(
                nq, n, mb, nb, stream, ctx, scratch,
                static_cast<const double*>(A.untyped_data()),
                static_cast<double*>(L_out->untyped_data()));
        case ffi::DataType::C128:
            using C128 = std::complex<double>;
            return BatchedPotrfImpl<C128>(
                nq, n, mb, nb, stream, ctx, scratch,
                static_cast<const C128*>(A.untyped_data()),
                static_cast<C128*>(L_out->untyped_data()));
        default: {
            std::ostringstream os;
            os << "batched_potrf: unsupported dtype " << (int)dtype
               << " (supported: F64, C128)";
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
}

}  // namespace lorrax_ffi::cusolvermp_batched_potrf

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedPotrfFfi,
    lorrax_ffi::cusolvermp_batched_potrf::BatchedPotrfDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()      // A
        .Ret<xla::ffi::AnyBuffer>()      // L
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("mb")
        .Attr<int64_t>("nb")
        .Attr<int64_t>("ctx_key"));
