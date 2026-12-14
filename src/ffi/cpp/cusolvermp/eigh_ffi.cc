// eigh_ffi.cc — XLA FFI handler and workspace query for cusolverMpSyevd
// (Hermitian / real-symmetric eigensolver across a 2-D process grid).

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <type_traits>

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cusolverMp.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "ctx.h"
#include "cusolvermp_interface.h"
#include "info.h"
#include "mp_plan_cache.h"

namespace lorrax_ffi::cusolvermp {

namespace ffi = ::xla::ffi;

static inline bool profile_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("LORRAX_DEBUG_PRINT");
        return e != nullptr && *e != '\0' && *e != '0';
    }();
    return v;
}

template <typename T>
static int get_eigh_plan(LorraxCusolverMpCtx* ctx, int64_t n, int64_t mb, int64_t nb,
                         int64_t llda, char jobz, const T* d_A,
                         mp::RealOf_t<T>* d_W, T* d_Q, const MpPlan** plan_out) {
    return mp_plan(
        MpPlanKey{kMpEigh, reinterpret_cast<int64_t>(ctx),
                  int64_t(mp::CudaDataTypeOf<T>::value), n, mb, nb, llda, int64_t(jobz), 0, 0, 0},
        plan_out, [&](MpPlan& p) -> int {
            auto st = cusolverMpCreateMatrixDesc(&p.desc[0], ctx->grid, mp::CudaDataTypeOf<T>::value,
                                                 n, n, mb, nb, 0, 0, llda);
            if (st == CUSOLVER_STATUS_SUCCESS)
                st = cusolverMpCreateMatrixDesc(&p.desc[1], ctx->grid, mp::CudaDataTypeOf<T>::value,
                                                n, n, mb, nb, 0, 0, llda);
            if (st == CUSOLVER_STATUS_SUCCESS)
                st = mp::SyevdBufferSize<T>(ctx->handle, jobz, CUBLAS_FILL_MODE_LOWER, n,
                                            d_A, 1, 1, p.desc[0], d_W, d_Q, 1, 1, p.desc[1],
                                            &p.d_ws, &p.h_ws);
            return int(st);
        });
}

template <typename T>
static ffi::Error EighImpl(
    int64_t n, int64_t mb, int64_t nb, bool compute_evecs,
    cudaStream_t xla_stream, ffi::ScratchAllocator& scratch,
    LorraxCusolverMpCtx* ctx,
    const T* d_A, T* d_operand, mp::RealOf_t<T>* d_W, T* d_Q)
{
    if (n < 1 || mb < 1 || nb < 1 || ctx->p <= 0 || ctx->q <= 0 ||
        n % ctx->p != 0 || n % ctx->q != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "eigh: invalid matrix/block/grid geometry");
    if (static_cast<const void*>(d_operand) == static_cast<const void*>(d_Q))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "eigh: A_out and Q_out must be distinct buffers");

    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    ContextStreamJoin stream_join(xla_stream, ctx);
    AsyncHostWsGuard h_ws_guard(ctx);
    const bool prof = profile_enabled();
    struct EventGuard {
        cudaEvent_t ev[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        ~EventGuard() {
            for (cudaEvent_t& e : ev) {
                if (e != nullptr) {
                    (void)cudaEventDestroy(e);
                    e = nullptr;
                }
            }
        }
    } prof_ev;
    if (prof) {
        for (int i = 0; i < 6; ++i) LORRAX_GPU_CHECK(cudaEventCreate(&prof_ev.ev[i]));
        LORRAX_GPU_CHECK(cudaEventRecord(prof_ev.ev[0], ctx->stream));
    }

    FFI_RETURN_IF_ERROR(stream_join.start());
    if (prof) LORRAX_GPU_CHECK(cudaEventRecord(prof_ev.ev[1], ctx->stream));

    const int64_t llda = n / ctx->p;
    const int64_t lldc = n / ctx->q;
    const char jobz = compute_evecs ? 'V' : 'N';
    const MpPlan* plan = nullptr;
    if (const int rc = get_eigh_plan<T>(ctx, n, mb, nb, llda, jobz, d_A, d_W, d_Q, &plan)) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "cusolverMp eigh plan (descriptors, Syevd_bufferSize) failed: status=" +
                          std::to_string(rc));
    }
    if (prof) {
        LORRAX_GPU_CHECK(cudaEventRecord(prof_ev.ev[2], ctx->stream));
        LORRAX_GPU_CHECK(cudaEventRecord(prof_ev.ev[3], ctx->stream));
    }

    size_t d_ws_aligned = 0;
    if (!checked_align_up(plan->d_ws, 256, &d_ws_aligned)) {
        return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                          "eigh: device workspace size overflow");
    }
    void* d_workspace = nullptr;
    FFI_RETURN_IF_ERROR(acquire_device_workspace_locked(
        ctx, scratch, d_ws_aligned, "eigh", &d_workspace));
    if (static_cast<const void*>(d_operand) != static_cast<const void*>(d_A)) {
        const size_t operand_bytes = static_cast<size_t>(llda) * static_cast<size_t>(lldc) * sizeof(T);
        LORRAX_GPU_CHECK(cudaMemcpyAsync(d_operand, d_A, operand_bytes,
                                         cudaMemcpyDeviceToDevice, ctx->stream));
    }
    FFI_RETURN_IF_ERROR(ensure_host_workspace_locked(ctx, plan->h_ws));
    FFI_RETURN_IF_ERROR(reset_info(ctx));

    if (plan->h_ws > 0) h_ws_guard.mark_active();
    const cusolverStatus_t mp_st = mp::Syevd<T>(
        ctx->handle, jobz, CUBLAS_FILL_MODE_LOWER, n,
        d_operand, 1, 1, plan->desc[0], d_W, d_Q, 1, 1, plan->desc[1],
        d_workspace, plan->d_ws, ctx->h_workspace, plan->h_ws, ctx->d_info);
    if (prof) LORRAX_GPU_CHECK(cudaEventRecord(prof_ev.ev[4], ctx->stream));
    if (mp_st != CUSOLVER_STATUS_SUCCESS)
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "cusolverMpSyevd failed: status=" + std::to_string(int(mp_st)));

    FFI_RETURN_IF_ERROR(read_info(ctx, "cusolverMpSyevd",
                                  "the tridiagonal eigensolver did not converge", n, mb));
    FFI_RETURN_IF_ERROR(h_ws_guard.finish());
    FFI_RETURN_IF_ERROR(stream_join.finish());

    if (prof) {
        LORRAX_GPU_CHECK(cudaEventRecord(prof_ev.ev[5], ctx->stream));
        LORRAX_GPU_CHECK(cudaEventSynchronize(prof_ev.ev[5]));
        float ts[5];
        for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&ts[i], prof_ev.ev[i], prof_ev.ev[i + 1]);
        if (ctx->rank == 0) {
            std::fprintf(stderr,
                "[lorrax.ffi.prof] eigh n=%ld mb=%ld nb=%ld  "
                "cross-wait=%.2f ms  desc=%.2f ms  bufferSize=%.2f ms  "
                "syevd=%.2f ms  tail=%.2f ms  TOTAL(events)=%.2f ms\n",
                (long)n, (long)mb, (long)nb, ts[0], ts[1], ts[2], ts[3], ts[4],
                ts[0] + ts[1] + ts[2] + ts[3] + ts[4]);
        }
    }
    return ffi::Error::Success();
}

static ffi::Error EighDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch,
    ffi::AnyBuffer A,
    ffi::Result<ffi::AnyBuffer> W_out,
    ffi::Result<ffi::AnyBuffer> Q_out,
    ffi::Result<ffi::AnyBuffer> A_out,
    int64_t n, int64_t mb, int64_t nb, int64_t ctx_key, bool compute_evecs)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "eigh", &ctx));
    const auto dtype = A.element_type();
    if (A_out->element_type() != dtype || A_out->size_bytes() != A.size_bytes())
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "eigh: the destroyed-operand result must match A (aliased to it)");
    if (Q_out->element_type() != dtype)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "eigh: output Q and input A must have matching element type");
    if (W_out->element_type() != ffi::DataType::F64)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "eigh: eigenvalue output W must be F64 (cuSOLVERMp convention)");
    if (n < 1 || mb < 1 || nb < 1 || ctx->p <= 0 || ctx->q <= 0 ||
        n % ctx->p != 0 || n % ctx->q != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "eigh: invalid matrix/block/grid geometry");
    size_t expected_a = 0;
    if (!checked_mul(static_cast<size_t>(n / ctx->p), static_cast<size_t>(n / ctx->q), &expected_a))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "eigh: tile extent overflow");
    if (A.element_count() != expected_a || A_out->element_count() != expected_a ||
        Q_out->element_count() != expected_a || W_out->element_count() != static_cast<size_t>(n))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "eigh: operand/result buffer extents do not match (n, p, q)");
    return dispatch_f64_c128(dtype, "eigh", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return EighImpl<T>(n, mb, nb, compute_evecs, stream, scratch, ctx,
                           static_cast<const T*>(A.untyped_data()),
                           static_cast<T*>(A_out->untyped_data()),
                           static_cast<double*>(W_out->untyped_data()),
                           static_cast<T*>(Q_out->untyped_data()));
    });
}

// Batched row-major eigh with async device infos[nq] and zero cudaStreamSynchronize:
// when d_A_out is provided (donated/aliased A on a square grid), each (llda x llda)
// tile transposes in-place with zero d_A_col scratch (-1M GPU HBM) while keeping
// d_A != d_Q (required by cusolverMpSyevd), and optional transpose_q transposes Q
// back in-place after Syevd.  When d_A_out is null, a reusable scratch tile leaves
// A read-only.  Per-q aligned host-workspace slices prevent async host races across q.
template <typename T>
static ffi::Error BatchedEighImpl(
    int64_t nq, int64_t n, int64_t mb, int64_t nb, bool compute_evecs,
    cudaStream_t xla_stream, ffi::ScratchAllocator& scratch,
    LorraxCusolverMpCtx* ctx,
    const T* d_A, mp::RealOf_t<T>* d_W, T* d_Q, int* d_infos_out,
    T* d_A_out = nullptr, bool transpose_q = false)
{
    if (nq < 0 || n <= 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: nq must be >= 0 and n must be > 0");
    if (ctx->p <= 0 || ctx->p != ctx->q || n % ctx->p != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: requires a square grid dividing n");
    const int64_t llda = n / ctx->p;
    if (mb < 1 || nb != mb || llda % mb != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: mb == nb must divide n / p");
    if (nq == 0) return ffi::Error::Success();

    const bool inplace_a = (d_A_out != nullptr);
    if (inplace_a && static_cast<const void*>(d_A_out) == static_cast<const void*>(d_Q))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh_donated: A_out and Q_out must be distinct buffers");

    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    ContextStreamJoin stream_join(xla_stream, ctx);
    FFI_RETURN_IF_ERROR(stream_join.start());
    AsyncHostWsGuard h_ws_guard(ctx);
    const bool needs_local_blas =
        !inplace_a || (static_cast<const void*>(d_A_out) != static_cast<const void*>(d_A));
    if (needs_local_blas) {
        FFI_RETURN_IF_ERROR(ensure_local_blas(ctx));
    }

    const char jobz = compute_evecs ? 'V' : 'N';
    const MpPlan* plan = nullptr;
    if (const int rc = get_eigh_plan<T>(ctx, n, mb, nb, llda, jobz, d_A, d_W, d_Q, &plan)) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "cusolverMp batched_eigh plan (descriptors, Syevd_bufferSize) failed: status=" +
                          std::to_string(rc));
    }

    const int64_t tile_elems = llda * llda;
    const size_t tile_bytes = inplace_a ? size_t(0) : (static_cast<size_t>(tile_elems) * sizeof(T));
    size_t ws_aligned = 0, total_dev_bytes = 0;
    if (!checked_align_up(plan->d_ws, 256, &ws_aligned) ||
        !checked_add(ws_aligned, tile_bytes, &total_dev_bytes)) {
        return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                          "batched_eigh: device workspace size overflow");
    }
    void* dev_buf = nullptr;
    FFI_RETURN_IF_ERROR(acquire_device_workspace_locked(
        ctx, scratch, total_dev_bytes,
        inplace_a ? "batched_eigh_donated" : "batched_eigh", &dev_buf));
    void* d_workspace = plan->d_ws > 0 ? dev_buf : nullptr;
    T* d_A_col = tile_bytes > 0
        ? reinterpret_cast<T*>(static_cast<char*>(dev_buf) + ws_aligned)
        : nullptr;

    size_t h_ws_stride = 0, total_host_bytes = 0;
    if (!checked_align_up(plan->h_ws, 64, &h_ws_stride) ||
        !checked_mul(static_cast<size_t>(nq), h_ws_stride, &total_host_bytes)) {
        return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                          "batched_eigh: host workspace size overflow");
    }
    FFI_RETURN_IF_ERROR(ensure_host_workspace_locked(ctx, total_host_bytes));
    FFI_RETURN_IF_ERROR(reset_infos(ctx, d_infos_out, nq));

    for (int64_t q = 0; q < nq; ++q) {
        T* A_q = inplace_a ? (d_A_out + q * tile_elems) : d_A_col;
        T* Q_q = d_Q + q * tile_elems;
        if (inplace_a) {
            if (static_cast<const void*>(d_A_out) == static_cast<const void*>(d_A)) {
                FFI_RETURN_IF_ERROR(transpose_tile_inplace<T>(ctx, llda, A_q));
            } else {
                FFI_RETURN_IF_ERROR(transpose_tile<T>(ctx, llda, llda, d_A + q * tile_elems, A_q));
            }
        } else {
            FFI_RETURN_IF_ERROR(transpose_tile<T>(ctx, llda, llda, d_A + q * tile_elems, d_A_col));
        }
        void* h_ws_q = plan->h_ws > 0
            ? (static_cast<char*>(ctx->h_workspace) + static_cast<size_t>(q) * h_ws_stride)
            : nullptr;
        if (plan->h_ws > 0) h_ws_guard.mark_active();
        const cusolverStatus_t mp_st = mp::Syevd<T>(
            ctx->handle, jobz, CUBLAS_FILL_MODE_LOWER, n,
            A_q, 1, 1, plan->desc[0], d_W + q * n, Q_q, 1, 1, plan->desc[1],
            d_workspace, plan->d_ws, h_ws_q, plan->h_ws, d_infos_out + q);
        if (mp_st != CUSOLVER_STATUS_SUCCESS) {
            std::ostringstream os;
            os << "cusolverMpSyevd (q=" << q << ") failed: status=" << int(mp_st);
            return ffi::Error(ffi::ErrorCode::kInternal, os.str());
        }
        if (transpose_q) {
            FFI_RETURN_IF_ERROR(transpose_tile_inplace<T>(ctx, llda, Q_q));
        }
    }
    FFI_RETURN_IF_ERROR(h_ws_guard.finish());

    return stream_join.finish();
}

static ffi::Error BatchedEighDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch,
    ffi::AnyBuffer A,
    ffi::Result<ffi::AnyBuffer> W_out,
    ffi::Result<ffi::AnyBuffer> Q_out,
    ffi::Result<ffi::AnyBuffer> infos_out,
    int64_t nq, int64_t n, int64_t mb, int64_t nb, int64_t ctx_key, bool compute_evecs)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "batched_eigh", &ctx));
    const auto dtype = A.element_type();
    if (Q_out->element_type() != dtype || Q_out->size_bytes() != A.size_bytes())
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: output Q and input A must have matching dtype and size");
    if (W_out->element_type() != ffi::DataType::F64)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: eigenvalue output W must be F64");
    if (infos_out->element_type() != ffi::DataType::S32)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: infos output must be S32");
    if (nq < 0 || n <= 0 || ctx->p <= 0 || ctx->p != ctx->q || n % ctx->p != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: invalid batch/matrix geometry for square grid");
    const size_t llda = static_cast<size_t>(n / ctx->p);
    if (A.element_count() != static_cast<size_t>(nq) * llda * llda ||
        W_out->element_count() != static_cast<size_t>(nq) * static_cast<size_t>(n) ||
        infos_out->element_count() != static_cast<size_t>(nq))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh: operand/result buffer extents do not match (nq, n, llda)");
    return dispatch_f64_c128(dtype, "batched_eigh", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedEighImpl<T>(nq, n, mb, nb, compute_evecs, stream, scratch, ctx,
                                  static_cast<const T*>(A.untyped_data()),
                                  static_cast<double*>(W_out->untyped_data()),
                                  static_cast<T*>(Q_out->untyped_data()),
                                  static_cast<int*>(infos_out->untyped_data()));
    });
}

static ffi::Error BatchedEighDonatedDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch,
    ffi::AnyBuffer A,
    ffi::Result<ffi::AnyBuffer> W_out,
    ffi::Result<ffi::AnyBuffer> Q_out,
    ffi::Result<ffi::AnyBuffer> infos_out,
    ffi::Result<ffi::AnyBuffer> A_out,
    int64_t nq, int64_t n, int64_t mb, int64_t nb, int64_t ctx_key,
    bool compute_evecs, bool transpose_q)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "batched_eigh_donated", &ctx));
    const auto dtype = A.element_type();
    if (A_out->element_type() != dtype || A_out->size_bytes() != A.size_bytes())
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh_donated: A_out must match A dtype and size");
    if (Q_out->element_type() != dtype || Q_out->size_bytes() != A.size_bytes())
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh_donated: output Q and input A must have matching dtype and size");
    if (W_out->element_type() != ffi::DataType::F64)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh_donated: eigenvalue output W must be F64");
    if (infos_out->element_type() != ffi::DataType::S32)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh_donated: infos output must be S32");
    if (nq < 0 || n <= 0 || ctx->p <= 0 || ctx->p != ctx->q || n % ctx->p != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh_donated: invalid batch/matrix geometry for square grid");
    const size_t llda = static_cast<size_t>(n / ctx->p);
    if (A.element_count() != static_cast<size_t>(nq) * llda * llda ||
        W_out->element_count() != static_cast<size_t>(nq) * static_cast<size_t>(n) ||
        infos_out->element_count() != static_cast<size_t>(nq))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_eigh_donated: operand/result buffer extents do not match (nq, n, llda)");
    return dispatch_f64_c128(dtype, "batched_eigh_donated", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedEighImpl<T>(nq, n, mb, nb, compute_evecs, stream, scratch, ctx,
                                  static_cast<const T*>(A.untyped_data()),
                                  static_cast<double*>(W_out->untyped_data()),
                                  static_cast<T*>(Q_out->untyped_data()),
                                  static_cast<int*>(infos_out->untyped_data()),
                                  static_cast<T*>(A_out->untyped_data()),
                                  transpose_q);
    });
}

}  // namespace lorrax_ffi::cusolvermp

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    EighMpFfi, lorrax_ffi::cusolvermp::EighDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("n").Attr<int64_t>("mb").Attr<int64_t>("nb")
        .Attr<int64_t>("ctx_key").Attr<bool>("compute_evecs"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedEighFfi, lorrax_ffi::cusolvermp::BatchedEighDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n")
        .Attr<int64_t>("mb").Attr<int64_t>("nb")
        .Attr<int64_t>("ctx_key").Attr<bool>("compute_evecs"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedEighDonatedFfi, lorrax_ffi::cusolvermp::BatchedEighDonatedDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n")
        .Attr<int64_t>("mb").Attr<int64_t>("nb")
        .Attr<int64_t>("ctx_key").Attr<bool>("compute_evecs")
        .Attr<bool>("transpose_q"));

extern "C" int lrx_eigh_workspace_bytes_block(
    int64_t ctx_handle, int64_t n, int64_t mb, int complex128,
    uint64_t* device_bytes, uint64_t* host_bytes);

extern "C" int lrx_eigh_workspace_bytes(
    int64_t ctx_handle, int64_t n, int complex128,
    uint64_t* device_bytes, uint64_t* host_bytes) {
    int64_t mb = n;
    if (ctx_handle != 0) {
        auto* ctx = reinterpret_cast<lorrax_ffi::cusolvermp::LorraxCusolverMpCtx*>(ctx_handle);
        mb = ctx->p > 0 ? n / ctx->p : n;
    }
    return lrx_eigh_workspace_bytes_block(ctx_handle, n, mb, complex128,
                                          device_bytes, host_bytes);
}

extern "C" int lrx_eigh_workspace_bytes_block(
    int64_t ctx_handle, int64_t n, int64_t mb, int complex128,
    uint64_t* device_bytes, uint64_t* host_bytes) {
    if (!device_bytes || !host_bytes || n < 1 || n > INT32_MAX ||
        (complex128 != 0 && complex128 != 1)) return -1;
    *device_bytes = 0; *host_bytes = 0;
    if (ctx_handle == 0) {
        static std::mutex dn_mu;
        static cusolverDnHandle_t handle = nullptr;
        std::lock_guard<std::mutex> dn_lock(dn_mu);
        if (!handle) {
            cusolverDnHandle_t h = nullptr;
            if (cusolverDnCreate(&h) == CUSOLVER_STATUS_SUCCESS) handle = h;
        }
        if (!handle) return int(CUSOLVER_STATUS_NOT_INITIALIZED);
        cusolverDnParams_t params = nullptr;
        size_t ws_device = 0, ws_host = 0;
        const cudaDataType type = complex128 ? CUDA_C_64F : CUDA_R_64F;
        cusolverStatus_t status = cusolverDnCreateParams(&params);
        if (status == CUSOLVER_STATUS_SUCCESS)
            status = cusolverDnXsyevd_bufferSize(
                handle, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                n, type, nullptr, n, CUDA_R_64F, nullptr, type, &ws_device, &ws_host);
        if (params) cusolverDnDestroyParams(params);
        int lwork = 0;
        if (status == CUSOLVER_STATUS_SUCCESS && n <= 32) {
            syevjInfo_t info = nullptr;
            status = cusolverDnCreateSyevjInfo(&info);
            int jacobi = 0;
            if (status == CUSOLVER_STATUS_SUCCESS) {
                status = complex128
                    ? cusolverDnZheevj_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR,
                          CUBLAS_FILL_MODE_LOWER, int(n), nullptr, int(n), nullptr, &jacobi, info)
                    : cusolverDnDsyevj_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR,
                          CUBLAS_FILL_MODE_LOWER, int(n), nullptr, int(n), nullptr, &jacobi, info);
                cusolverDnDestroySyevjInfo(info);
                lwork = std::max(lwork, jacobi);
            }
        }
        if (status == CUSOLVER_STATUS_SUCCESS) {
            *device_bytes = std::max<uint64_t>(ws_device, uint64_t(lwork) * (complex128 ? 16 : 8));
            *host_bytes = ws_host;
        }
        return int(status);
    }
    using namespace lorrax_ffi::cusolvermp;
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(ctx_handle);
    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    if (ctx->p <= 0 || ctx->q <= 0 || ctx->p != ctx->q || n % ctx->p || n % ctx->q ||
        mb < 1 || (n / ctx->p) % mb)
        return -2;
    const int64_t llda = n / ctx->p;
    const MpPlan* plan = nullptr;
    const int rc = complex128
        ? get_eigh_plan<std::complex<double>>(
              ctx, n, mb, mb, llda, 'V',
              reinterpret_cast<const std::complex<double>*>(ctx->d_info),
              reinterpret_cast<double*>(ctx->d_info),
              reinterpret_cast<std::complex<double>*>(ctx->d_info), &plan)
        : get_eigh_plan<double>(
              ctx, n, mb, mb, llda, 'V',
              reinterpret_cast<const double*>(ctx->d_info),
              reinterpret_cast<double*>(ctx->d_info),
              reinterpret_cast<double*>(ctx->d_info), &plan);
    if (rc) return rc;
    *device_bytes = align256(plan->d_ws);
    *host_bytes = plan->h_ws;
    return 0;
}
