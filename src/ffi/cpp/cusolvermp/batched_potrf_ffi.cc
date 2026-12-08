// batched_potrf_ffi.cc — per-q cuSOLVERMp Cholesky factorization on the (Px, Py)
// grid with square block-cyclic relabeling (mp_plan_cache.h) for O(1) workspace.

#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>
#include <cusolverMp.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "ctx.h"
#include "cusolvermp_interface.h"
#include "info.h"
#include "mp_plan_cache.h"

namespace lorrax_ffi::cusolvermp_batched_potrf {

namespace ffi = ::xla::ffi;
namespace mp = lorrax_ffi::cusolvermp::mp;
using namespace lorrax_ffi::cusolvermp;

static void debug_potrf_layout(int64_t n, int64_t mb_in, int64_t mb_eff, int64_t nb_eff,
                               size_t d_ws) {
    static std::mutex mu;
    static std::set<std::tuple<int64_t, int64_t, int64_t>> seen;
    const char* dbg = std::getenv("LORRAX_DEBUG_PRINT");
    if (!dbg || !*dbg || *dbg == '0') return;
    std::lock_guard<std::mutex> lock(mu);
    if (!seen.insert({n, mb_eff, nb_eff}).second) return;
    std::fprintf(stderr, "[cusolvermp potrf] n=%lld tile=%lld -> mb/nb %lld/%lld (%s); "
                 "workspace %.4f GB\n", (long long)n, (long long)mb_in, (long long)mb_eff,
                 (long long)nb_eff, mb_eff == mb_in ? "one-tile" : "relabeled block-cyclic",
                 double(d_ws) / 1e9);
}

template <typename T>
static ffi::Error BatchedPotrfImpl(
    int64_t nq, int64_t n, int64_t mb, int64_t nb,
    cudaStream_t xla_stream, LorraxCusolverMpCtx* ctx,
    ffi::ScratchAllocator& scratch, const T* d_A_in, T* d_L_out)
{
    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(
        ctx->stream, xla_stream, ctx->ev_xla_in, "potrf.cross_stream_wait"));

    const int Px = ctx->p, Py = ctx->q;
    const int64_t lld_A = (n + Px - 1) / Px;
    const int64_t local_cols = (n + Py - 1) / Py;
    const int64_t slice_elems = lld_A * local_cols;
    int64_t mb_eff = mb, nb_eff = nb;
    if (should_relabel_square(n, mb, nb, Px, Py)) {
        const int64_t b = relabel_block(n / Px);
        mb_eff = nb_eff = b;
    }

    if (d_L_out != d_A_in) {
        NvtxRange range("potrf.copy_A_to_L");
        LORRAX_GPU_CHECK(cudaMemcpyAsync(d_L_out, d_A_in, nq * slice_elems * sizeof(T),
                                         cudaMemcpyDeviceToDevice, ctx->stream));
    }

    const MpPlan* plan = nullptr;
    const int plan_rc = mp_plan(
        MpPlanKey{kMpPotrf, reinterpret_cast<int64_t>(ctx),
                  int64_t(mp::CudaDataTypeOf<T>::value), n, mb_eff, nb_eff, lld_A, 0, 0, 0, 0},
        &plan, [&](MpPlan& p) -> int {
            NvtxRange range("potrf.plan");
            auto st = cusolverMpCreateMatrixDesc(&p.desc[0], ctx->grid, mp::CudaDataTypeOf<T>::value,
                                                 n, n, mb_eff, nb_eff, 0, 0, lld_A);
            if (st == CUSOLVER_STATUS_SUCCESS)
                st = mp::PotrfBufferSize<T>(ctx->handle, CUBLAS_FILL_MODE_LOWER, n,
                                            d_L_out, 1, 1, p.desc[0], &p.d_ws, &p.h_ws);
            return int(st);
        });
    if (plan_rc) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "cusolverMp potrf plan (descriptor, Potrf_bufferSize) failed: status=" +
                          std::to_string(plan_rc));
    }
    debug_potrf_layout(n, mb, mb_eff, nb_eff, plan->d_ws);

    const size_t h_ws_stride = align256(plan->h_ws);
    {
        NvtxRange range("potrf.ensure_workspace");
        FFI_RETURN_IF_ERROR(ensure_host_workspace_locked(ctx, static_cast<size_t>(nq) * h_ws_stride));
    }
    void* d_work = nullptr;
    int* d_infos = nullptr;
    FFI_RETURN_IF_ERROR(acquire_device_workspace_and_infos_locked(
        ctx, scratch, plan->d_ws, nq, "cuSOLVERMp potrf", &d_work, &d_infos));

    for (int64_t q = 0; q < nq; ++q) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "potrf.Potrf[q=%lld]", static_cast<long long>(q));
        NvtxRange range(tag);
        void* h_ws_q = plan->h_ws > 0
            ? (static_cast<char*>(ctx->h_workspace) + static_cast<size_t>(q) * h_ws_stride)
            : nullptr;
        cusolverStatus_t mp_st = mp::Potrf<T>(
            ctx->handle, CUBLAS_FILL_MODE_LOWER, n, d_L_out + q * slice_elems, 1, 1,
            plan->desc[0], d_work, plan->d_ws,
            h_ws_q, plan->h_ws, d_infos + q);
        if (mp_st != CUSOLVER_STATUS_SUCCESS) {
            std::ostringstream os;
            os << "cusolverMpPotrf (q=" << q << ") failed: status=" << int(mp_st);
            return ffi::Error(ffi::ErrorCode::kInternal, os.str());
        }
    }

    if (nq > 0) {
        std::vector<int> infos;
        FFI_RETURN_IF_ERROR(read_infos_agreed(ctx, d_infos, nq, "cuSOLVERMp potrf", &infos));
        for (int64_t q = 0; q < nq; ++q) {
            if (infos[q] != 0)
                return info_error(ctx, "cusolverMpPotrf",
                                  "the leading minor is not positive definite",
                                  infos[q], n, mb_eff, q);
        }
    }

    return cross_stream_wait_pooled(xla_stream, ctx->stream, ctx->ev_ctx_out, "potrf.cross_stream_wait");
}

static ffi::Error BatchedPotrfDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch,
    ffi::AnyBuffer A, ffi::Result<ffi::AnyBuffer> L_out,
    int64_t nq, int64_t n, int64_t mb, int64_t nb, int64_t ctx_key)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "batched_potrf", &ctx));
    const auto dtype = A.element_type();
    if (L_out->element_type() != dtype)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrf: L output dtype must match A");
    return dispatch_f64_c128(dtype, "batched_potrf", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedPotrfImpl<T>(nq, n, mb, nb, stream, ctx, scratch,
                                   static_cast<const T*>(A.untyped_data()),
                                   static_cast<T*>(L_out->untyped_data()));
    });
}

}  // namespace lorrax_ffi::cusolvermp_batched_potrf

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedPotrfFfi,
    lorrax_ffi::cusolvermp_batched_potrf::BatchedPotrfDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n")
        .Attr<int64_t>("mb").Attr<int64_t>("nb")
        .Attr<int64_t>("ctx_key"));
