// batched_potrs_ffi.cc — per-q cuSOLVERMp Cholesky triangular solve on the
// (Px, Py) grid using shared block-cyclic relabeling and chunked RHS selection.

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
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

namespace lorrax_ffi::cusolvermp_batched_potrs {

namespace ffi = ::xla::ffi;
namespace mp = lorrax_ffi::cusolvermp::mp;
using namespace lorrax_ffi::cusolvermp;

struct PotrsPlan {
    cusolverMpMatrixDescriptor_t descA = nullptr;
    RhsChunkCache rhs_chunks;
    uint64_t* d_agree = nullptr;
    uint64_t agreed_cap_epoch = 0;
    uint64_t agreed_cap = 0;
};

using PotrsPlanKey = std::tuple<const void*, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
static std::mutex plan_mu;
static std::map<PotrsPlanKey, PotrsPlan> potrs_plans;

static void purge_potrs_plans_for_ctx(LorraxCusolverMpCtx* ctx) {
    std::lock_guard<std::mutex> lock(plan_mu);
    for (auto it = potrs_plans.begin(); it != potrs_plans.end(); ) {
        if (std::get<0>(it->first) == static_cast<const void*>(ctx)) {
            PotrsPlan& p = it->second;
            for (auto& kv : p.rhs_chunks.chunks) {
                if (kv.second.descB) {
                    cusolverMpDestroyMatrixDesc(kv.second.descB);
                    kv.second.descB = nullptr;
                }
            }
            if (p.descA) { cusolverMpDestroyMatrixDesc(p.descA); p.descA = nullptr; }
            if (p.d_agree) { (void)cudaFree(p.d_agree); p.d_agree = nullptr; }
            it = potrs_plans.erase(it);
        } else {
            ++it;
        }
    }
}

template <typename T>
static ffi::Error potrs_plan(LorraxCusolverMpCtx* ctx, int64_t n, int64_t mrhs,
                             int64_t mb_a, int64_t nb_a, int64_t mb_b, int64_t nb_b,
                             PotrsPlan** out) {
    static std::once_flag reg_flag;
    std::call_once(reg_flag, [] { register_ctx_cleanup_hook(&purge_potrs_plans_for_ctx); });
    std::lock_guard<std::mutex> lock(plan_mu);
    PotrsPlan& p = potrs_plans[PotrsPlanKey{ctx, int(mp::CudaDataTypeOf<T>::value), n, mrhs, mb_a, nb_a, mb_b, nb_b}];
    const int64_t lld_A = (n + ctx->p - 1) / ctx->p;
    if (!p.descA) {
        NvtxRange range("potrs.plan");
        cusolverMpMatrixDescriptor_t d = nullptr;
        if (cusolverMpCreateMatrixDesc(&d, ctx->grid, mp::CudaDataTypeOf<T>::value,
                                       n, n, mb_a, nb_a, 0, 0, lld_A) != CUSOLVER_STATUS_SUCCESS)
            return ffi::Error(ffi::ErrorCode::kInternal, "cusolverMpCreateMatrixDesc(A)");
        cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&p.d_agree), 2 * sizeof(uint64_t));
        if (ce != cudaSuccess) {
            cusolverMpDestroyMatrixDesc(d);
            return cuda_err("cudaMalloc(d_agree)", ce);
        }
        p.descA = d;
    }
    *out = &p;
    return ffi::Error::Success();
}

static void debug_potrs_layout(int64_t n, int64_t mrhs, int64_t mb_a, int64_t nb_a,
                               int64_t mb_b, int64_t nb_b, int64_t n_chunks, int64_t chunk_cols,
                               size_t d_ws) {
    static std::mutex mu;
    static std::set<std::tuple<int64_t, int64_t, int64_t, int64_t>> seen;
    const char* dbg = std::getenv("LORRAX_DEBUG_PRINT");
    if (!dbg || !*dbg || *dbg == '0') return;
    std::lock_guard<std::mutex> lock(mu);
    if (!seen.insert({n, mrhs, mb_a, n_chunks}).second) return;
    std::fprintf(stderr, "[cusolvermp potrs] n=%lld mrhs=%lld A mb/nb %lld/%lld B mb/nb %lld/%lld: "
                 "%lld chunk(s) of %lld local columns; workspace %.4f GB\n",
                 (long long)n, (long long)mrhs, (long long)mb_a, (long long)nb_a,
                 (long long)mb_b, (long long)nb_b, (long long)n_chunks, (long long)chunk_cols,
                 double(d_ws) / 1e9);
}

template <typename T>
static ffi::Error BatchedPotrsImpl(
    int64_t nq, int64_t n, int64_t mrhs,
    int64_t mb_a, int64_t nb_a, int64_t mb_b, int64_t nb_b,
    cudaStream_t xla_stream, LorraxCusolverMpCtx* ctx,
    ffi::ScratchAllocator& scratch, const T* d_L, const T* d_B_in, T* d_X_out)
{
    if (ctx->p <= 0 || ctx->q <= 0 || nq < 0 || n < 1 || mrhs < 1 ||
        mb_a < 1 || nb_a < 1 || mb_b < 1 || nb_b < 1 ||
        n % ctx->p != 0 || n % ctx->q != 0 || mrhs % ctx->q != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: invalid batch/matrix/RHS/block/grid geometry");
    if (nq == 0) return ffi::Error::Success();
    if (static_cast<const void*>(d_X_out) == static_cast<const void*>(d_L))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: X_out and L must be distinct buffers");

    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    ContextStreamJoin stream_join(xla_stream, ctx, "potrs.cross_stream_wait");
    FFI_RETURN_IF_ERROR(stream_join.start());
    AsyncHostWsGuard h_ws_guard(ctx);

    const int Px = ctx->p, Py = ctx->q;
    const int64_t lld_A = n / Px;
    const int64_t A_local_cols = n / Py;
    const int64_t B_local_cols = mrhs / Py;
    const int64_t A_slice = lld_A * A_local_cols;
    const int64_t B_slice = lld_A * B_local_cols;

    int64_t mb_a_eff = mb_a, nb_a_eff = nb_a, mb_b_eff = mb_b, nb_b_eff = nb_b;
    if (should_relabel_square(n, mb_a, nb_a, Px, Py)) {
        const int64_t b = relabel_block(n / Px);
        mb_a_eff = nb_a_eff = b;
        if (mb_b == mb_a) mb_b_eff = b;
    }
    if (mrhs % Py == 0 && nb_b == B_local_cols && B_local_cols > kPotrfBlockMax) {
        nb_b_eff = relabel_block(B_local_cols);
    }

    if (d_X_out != d_B_in) {
        NvtxRange range("potrs.copy_B_to_X");
        LORRAX_GPU_CHECK(cudaMemcpyAsync(d_X_out, d_B_in, nq * B_slice * sizeof(T),
                                         cudaMemcpyDeviceToDevice, ctx->stream));
    }

    PotrsPlan* plan = nullptr;
    const int64_t blk = B_local_cols / std::max<int64_t>(1, nb_b_eff);
    uint64_t cap = 0;
    int64_t kc = 1, rem_k = 0;
    const RhsChunk* chunk = nullptr;
    const RhsChunk* rem_chunk = nullptr;
    FFI_RETURN_IF_ERROR(potrs_plan<T>(ctx, n, mrhs, mb_a_eff, nb_a_eff, mb_b_eff, nb_b_eff, &plan));
    FFI_RETURN_IF_ERROR(agree_rhs_cap(
        ctx, plan_mu, plan->d_agree, plan->agreed_cap_epoch, plan->agreed_cap,
        n, mrhs, blk, "cusolvermp potrs", &cap));
    FFI_RETURN_IF_ERROR(select_rhs_chunk(
        ctx, plan_mu, plan->rhs_chunks, plan->d_agree, mp::CudaDataTypeOf<T>::value,
        n, mrhs, mb_b_eff, nb_b_eff, cap,
        "cusolvermp potrs", "cusolverMpPotrs_bufferSize", "potrs.plan_chunk",
        [&](int64_t chunk_nrhs, cusolverMpMatrixDescriptor_t dB, size_t* d, size_t* h) {
            return mp::PotrsBufferSize<T>(
                ctx->handle, CUBLAS_FILL_MODE_LOWER, n, chunk_nrhs,
                const_cast<T*>(d_L), 1, 1, plan->descA, d_X_out, 1, 1, dB, d, h);
        },
        &kc, &chunk, &rem_k, &rem_chunk));
    const size_t d_ws_s = std::max(chunk->d_ws, rem_chunk ? rem_chunk->d_ws : size_t(0));
    const size_t h_ws_s = std::max(chunk->h_ws, rem_chunk ? rem_chunk->h_ws : size_t(0));
    const int64_t chunk_cols = kc * nb_b_eff;
    const int64_t n_full = blk / kc;
    const int64_t n_chunks = n_full + (rem_k > 0 ? 1 : 0);
    debug_potrs_layout(n, mrhs, mb_a_eff, nb_a_eff, mb_b_eff, nb_b_eff, n_chunks, chunk_cols, d_ws_s);

    const int64_t n_slots = nq * n_chunks;
    size_t h_ws_stride = 0, h_total = 0;
    if (!checked_align_up(h_ws_s, 256, &h_ws_stride) ||
        !checked_mul(static_cast<size_t>(n_slots), h_ws_stride, &h_total)) {
        return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                          "cuSOLVERMp potrs: host workspace size overflow");
    }
    {
        NvtxRange range("potrs.ensure_workspace");
        FFI_RETURN_IF_ERROR(ensure_host_workspace_locked(ctx, h_total));
    }
    void* d_work = nullptr;
    int* d_infos = nullptr;
    FFI_RETURN_IF_ERROR(acquire_device_workspace_and_infos_locked(
        ctx, scratch, d_ws_s, n_slots, "cuSOLVERMp potrs", &d_work, &d_infos));

    for (int64_t q = 0; q < nq; ++q) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "potrs.Potrs[q=%lld]", static_cast<long long>(q));
        NvtxRange range(tag);
        T* A_q = const_cast<T*>(d_L) + q * A_slice;
        T* X_q = d_X_out + q * B_slice;
        int* info_q = d_infos + q * n_chunks;
        for (int64_t c = 0; c < n_chunks; ++c) {
            const bool is_rem = (rem_k > 0 && c == n_full);
            const RhsChunk* cur_chunk = is_rem ? rem_chunk : chunk;
            const int64_t cur_cols = (is_rem ? rem_k : kc) * nb_b_eff;
            const int64_t col_off = c * chunk_cols;
            const size_t slot = static_cast<size_t>(q * n_chunks + c);
            void* h_ws_qc = cur_chunk->h_ws > 0
                ? (static_cast<char*>(ctx->h_workspace) + slot * h_ws_stride)
                : nullptr;
            if (cur_chunk->h_ws > 0) h_ws_guard.mark_active();
            cusolverStatus_t mp_st = mp::Potrs<T>(
                ctx->handle, CUBLAS_FILL_MODE_LOWER, n, cur_cols * Py,
                A_q, 1, 1, plan->descA, X_q + col_off * lld_A, 1, 1, cur_chunk->descB,
                cur_chunk->d_ws > 0 ? d_work : nullptr, cur_chunk->d_ws,
                h_ws_qc, cur_chunk->h_ws, info_q + c);
            if (mp_st != CUSOLVER_STATUS_SUCCESS) {
                std::ostringstream os;
                os << "cusolverMpPotrs (q=" << q << ", chunk " << c << ") failed: status=" << int(mp_st);
                return ffi::Error(ffi::ErrorCode::kInternal, os.str());
            }
        }
    }

    if (n_slots > 0) {
        std::vector<int> infos;
        FFI_RETURN_IF_ERROR(read_infos_agreed(ctx, d_infos, n_slots, "cuSOLVERMp potrs", &infos));
        for (int64_t q = 0; q < nq; ++q)
            for (int64_t c = 0; c < n_chunks; ++c)
                if (int info = infos[q * n_chunks + c]; info != 0)
                    return info_error(ctx, "cusolverMpPotrs", "the solve failed", info, n, mb_a_eff, q);
    }

    FFI_RETURN_IF_ERROR(h_ws_guard.finish());
    return stream_join.finish();
}

static ffi::Error BatchedPotrsDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch,
    ffi::AnyBuffer L, ffi::AnyBuffer B, ffi::Result<ffi::AnyBuffer> X_out,
    int64_t nq, int64_t n, int64_t mrhs,
    int64_t mb_a, int64_t nb_a, int64_t mb_b, int64_t nb_b, int64_t ctx_key)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "batched_potrs", &ctx));
    const auto dtype = L.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: L, B, X must share dtype");
    if (ctx->p <= 0 || ctx->q <= 0 || nq < 0 || n < 1 || mrhs < 1 ||
        mb_a < 1 || nb_a < 1 || mb_b < 1 || nb_b < 1 ||
        n % ctx->p != 0 || n % ctx->q != 0 || mrhs % ctx->q != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: invalid batch/matrix/RHS/block/grid geometry");
    size_t l_tile = 0, l_expected = 0, b_tile = 0, b_expected = 0;
    if (!checked_mul(static_cast<size_t>(n / ctx->p), static_cast<size_t>(n / ctx->q), &l_tile) ||
        !checked_mul(static_cast<size_t>(nq), l_tile, &l_expected) ||
        !checked_mul(static_cast<size_t>(n / ctx->p), static_cast<size_t>(mrhs / ctx->q), &b_tile) ||
        !checked_mul(static_cast<size_t>(nq), b_tile, &b_expected))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: buffer element count overflow");
    if (L.element_count() != l_expected || B.element_count() != b_expected ||
        X_out->element_count() != b_expected)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: L/B/X buffer extents do not match (nq, n, mrhs, Px, Py)");
    return dispatch_f64_c128(dtype, "batched_potrs", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedPotrsImpl<T>(nq, n, mrhs, mb_a, nb_a, mb_b, nb_b, stream, ctx, scratch,
                                   static_cast<const T*>(L.untyped_data()),
                                   static_cast<const T*>(B.untyped_data()),
                                   static_cast<T*>(X_out->untyped_data()));
    });
}

}  // namespace lorrax_ffi::cusolvermp_batched_potrs

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedPotrsFfi,
    lorrax_ffi::cusolvermp_batched_potrs::BatchedPotrsDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("mrhs")
        .Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")
        .Attr<int64_t>("mb_b").Attr<int64_t>("nb_b")
        .Attr<int64_t>("ctx_key"));
