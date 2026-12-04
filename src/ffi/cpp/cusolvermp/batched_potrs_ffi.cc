// batched_potrs_ffi.cc — per-q cuSOLVERMp potrs on the world-wide
// (Px, Py) grid.  See batched_potrf_ffi.cc for the rationale for the
// plain C++ for-loop + reused descriptors pattern.
//
// Sharding contract:
//   L : (Nq, N, N)        P(None, 'y', 'x')  — batched_cholesky output
//                         (inner dims pre-transposed, col-major bytes).
//   B : (Nq, N, Mrhs)     P(None, 'x', 'y')  — Python transposes inner
//                         dims → (Nq, Mrhs/Py, N/Px) row-major ≡
//                         (N/Px × Mrhs/Py) col-major per slice.
//   X : same shape/layout as B; overwritten in place by potrs.
//
// descA : (N, N) with mb=N/Px, nb=N/Py, lld=N/Px.
// descB : (N, Mrhs) with mb_B=N/Px (= A's local row block — inner-dim
//         alignment for the forward solve), nb_B=Mrhs/Py (one col-tile
//         per rank → matches JAX's contiguous P(None, 'x', 'y') slab),
//         lld=N/Px.

#include "../common/ctx_registry.h"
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
#include <vector>

#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <nvtx3/nvToolsExt.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "cusolvermp_interface.h"
#include "ctx.h"
#include "info.h"

namespace lorrax_ffi::cusolvermp_batched_potrs {

namespace ffi = ::xla::ffi;
using lorrax_ffi::cusolvermp::LorraxCusolverMpCtx;
using lorrax_ffi::cusolvermp::ensure_workspace;
using lorrax_ffi::cusolvermp::try_ensure_device_workspace;
namespace mp = lorrax_ffi::cusolvermp::mp;

struct NvtxRange {
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

static ffi::Error cross_stream_wait_pooled(cudaStream_t waiter,
                                           cudaStream_t signaller,
                                           cudaEvent_t  ev) {
    NvtxRange range("potrs.cross_stream_wait");
    LORRAX_GPU_CHECK(cudaEventRecord(ev, signaller));
    LORRAX_GPU_CHECK(cudaStreamWaitEvent(waiter, ev, 0));
    return ffi::Error::Success();
}

// Block-cyclic relabeling + chunked RHS cap (matching batched_potrf_ffi.cc and batched_solve_lu_ffi.cc):
// Applies the exact same square block b as batched_potrf_ffi.cc to descA and descB rows so the
// block permutation Pi cancels identically in X = A^{-1} B with zero data movement, and chunks
// wide RHS matrices into column blocks whose cusolverMpPotrs workspace fits kPotrsDefaultCap.
static constexpr int64_t kPotrfBlockMax = 256;
static constexpr int64_t kPotrfBlockMin = 32;
static constexpr int64_t kPotrfForceRelabelAbove = 2048;
static constexpr size_t kPotrsDefaultCap = size_t(2) << 30;

static int64_t relabel_block(int64_t local) {
    if (local <= kPotrfBlockMax) return local;
    int64_t best = 1;
    for (int64_t b = kPotrfBlockMax; b >= 1; --b) {
        if (local % b == 0) { best = b; break; }
    }
    return (best >= kPotrfBlockMin || local > kPotrfForceRelabelAbove) ? best : local;
}

static bool should_relabel_square(int64_t n, int64_t mb, int64_t nb, int Px, int Py) {
    if (Px != Py || Px <= 1 || n % Px != 0) return false;
    const int64_t local = n / Px;
    return mb == local && nb == local && local > kPotrfBlockMax;
}

static ffi::Error agree(LorraxCusolverMpCtx* ctx, uint64_t* d, uint64_t* v, size_t count,
                        ncclRedOp_t op) {
    LORRAX_GPU_CHECK(cudaMemcpyAsync(d, v, count * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                     ctx->stream));
    if (ncclAllReduce(d, d, count, ncclUint64, op, ctx->nccl_comm, ctx->stream) != ncclSuccess)
        return ffi::Error(ffi::ErrorCode::kInternal, "cusolvermp potrs: ncclAllReduce (agree) failed");
    LORRAX_GPU_CHECK(cudaMemcpyAsync(v, d, count * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                     ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    return ffi::Error::Success();
}

struct PotrsChunk {
    cusolverMpMatrixDescriptor_t descB = nullptr;       // n x (k * nb_b * Py)
    size_t d_ws = 0, h_ws = 0;                          // max across ranks
};

struct PotrsPlan {
    cusolverMpMatrixDescriptor_t descA = nullptr;
    std::map<int64_t, PotrsChunk> chunks;               // k -> chunk descriptor + agreed workspace
    uint64_t* d_agree = nullptr;                        // two device words for agree()
};

static std::mutex plan_mu;

template <typename T>
static ffi::Error potrs_plan(LorraxCusolverMpCtx* ctx, int64_t n, int64_t mrhs,
                             int64_t mb_a, int64_t nb_a, int64_t mb_b, int64_t nb_b,
                             PotrsPlan** out) {
    using Key = std::tuple<const void*, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    static std::map<Key, PotrsPlan> plans;              // node-based: references stay valid
    std::lock_guard<std::mutex> lock(plan_mu);
    PotrsPlan& p = plans[Key{ctx, int(mp::CudaDataTypeOf<T>::value), n, mrhs, mb_a, nb_a,
                             mb_b, nb_b}];
    const int64_t lld_A = (n + ctx->p - 1) / ctx->p;
    if (!p.descA) {
        NvtxRange range("potrs.plan");
        cusolverMpMatrixDescriptor_t d = nullptr;
        if (cusolverMpCreateMatrixDesc(&d, ctx->grid, mp::CudaDataTypeOf<T>::value,
                                       n, n, mb_a, nb_a, 0, 0, lld_A) != CUSOLVER_STATUS_SUCCESS)
            return ffi::Error(ffi::ErrorCode::kInternal, "cusolverMpCreateMatrixDesc(A)");
        LORRAX_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&p.d_agree), 2 * sizeof(uint64_t)));
        p.descA = d;
    }
    *out = &p;
    return ffi::Error::Success();
}

template <typename T>
static ffi::Error potrs_chunk(LorraxCusolverMpCtx* ctx, PotrsPlan& p, int64_t n, int64_t mrhs,
                              int64_t mb_b, int64_t nb_b, const T* d_L, T* d_X,
                              uint64_t cap, int64_t* k_out, const PotrsChunk** out) {
    const int Py = ctx->q;
    const int64_t lld = (n + ctx->p - 1) / ctx->p;
    const int64_t local = (mrhs + Py - 1) / Py, blk = local / nb_b;
    if (blk < 1 || local % nb_b)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "cusolvermp potrs: nb_b must divide the local RHS columns");
    std::lock_guard<std::mutex> lock(plan_mu);
    auto size = [&](int64_t k) -> ffi::Error {
        if (p.chunks.count(k)) return ffi::Error::Success();
        NvtxRange range("potrs.plan_chunk");
        cusolverMpMatrixDescriptor_t dB = nullptr;
        if (cusolverMpCreateMatrixDesc(&dB, ctx->grid, mp::CudaDataTypeOf<T>::value,
                                       n, k * nb_b * Py, mb_b, nb_b, 0, 0, lld)
                != CUSOLVER_STATUS_SUCCESS)
            return ffi::Error(ffi::ErrorCode::kInternal, "cusolverMpCreateMatrixDesc(B chunk)");
        size_t d = 0, h = 0;
        cusolverStatus_t st = mp::PotrsBufferSize<T>(
            ctx->handle, CUBLAS_FILL_MODE_LOWER, n, k * nb_b * Py,
            const_cast<T*>(d_L), 1, 1, p.descA, d_X, 1, 1, dB, &d, &h);
        uint64_t ws[2] = {d, h};
        ffi::Error e = st == CUSOLVER_STATUS_SUCCESS
            ? agree(ctx, p.d_agree, ws, 2, ncclMax)
            : ffi::Error(ffi::ErrorCode::kInternal,
                         "cusolverMpPotrs_bufferSize failed: status=" + std::to_string(int(st)));
        if (!e.success()) { cusolverMpDestroyMatrixDesc(dB); return e; }
        p.chunks[k] = PotrsChunk{dB, size_t(ws[0]), size_t(ws[1])};
        return ffi::Error::Success();
    };
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= blk; ++k)
        if (blk % k == 0) ks.push_back(k);
    size_t lo = 0, hi = ks.size();          // ks[lo] is taken (k = 1 always); ks[hi] does not fit
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (auto e = size(ks[mid]); !e.success()) return e;
        (p.chunks[ks[mid]].d_ws <= cap ? lo : hi) = mid;
    }
    if (auto e = size(ks[lo]); !e.success()) return e;
    *k_out = ks[lo];
    *out = &p.chunks[ks[lo]];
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
    cudaStream_t xla_stream,
    LorraxCusolverMpCtx* ctx,
    ffi::ScratchAllocator& scratch,
    const T* d_L, const T* d_B_in, T* d_X_out)
{
    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(
        ctx->stream, xla_stream, ctx->ev_xla_in));

    const int Px = ctx->p;
    const int Py = ctx->q;
    const int64_t lld_A = (n + Px - 1) / Px;
    const int64_t lld_B = lld_A;             // B rows distributed same way as A
    const int64_t A_local_cols = (n    + Py - 1) / Py;
    const int64_t B_local_cols = (mrhs + Py - 1) / Py;
    const int64_t A_slice = lld_A * A_local_cols;
    const int64_t B_slice = lld_B * B_local_cols;

    int64_t mb_a_eff = mb_a, nb_a_eff = nb_a, mb_b_eff = mb_b, nb_b_eff = nb_b;
    if (should_relabel_square(n, mb_a, nb_a, Px, Py)) {
        const int64_t b = relabel_block(n / Px);
        mb_a_eff = b;
        nb_a_eff = b;
        if (mb_b == mb_a) mb_b_eff = b;
    }
    if (mrhs % Py == 0 && nb_b == B_local_cols && B_local_cols > kPotrfBlockMax) {
        nb_b_eff = relabel_block(B_local_cols);
    }

    // Skip the memcpy when input_output_aliases={1: 0} on the
    // ffi_call gives us B === X (XLA reuses the buffer).  See
    // batched_potrf_ffi.cc for the rationale.
    if (d_X_out != static_cast<const T*>(d_B_in)) {
        NvtxRange range("potrs.copy_B_to_X");
        LORRAX_GPU_CHECK(cudaMemcpyAsync(
            d_X_out, d_B_in,
            nq * B_slice * sizeof(T),
            cudaMemcpyDeviceToDevice, ctx->stream));
    }

    // Cached descriptors and chunked Potrs workspace sizes (O(1) workspace cap).
    PotrsPlan* plan = nullptr;
    int64_t kc = 1;
    const PotrsChunk* chunk = nullptr;
    FFI_RETURN_IF_ERROR(potrs_plan<T>(ctx, n, mrhs, mb_a_eff, nb_a_eff, mb_b_eff, nb_b_eff, &plan));
    FFI_RETURN_IF_ERROR(potrs_chunk<T>(ctx, *plan, n, mrhs, mb_b_eff, nb_b_eff, d_L, d_X_out,
                                       kPotrsDefaultCap, &kc, &chunk));
    cusolverMpMatrixDescriptor_t descA = plan->descA, descB = chunk->descB;
    const size_t d_ws = chunk->d_ws, h_ws = chunk->h_ws;
    const int64_t chunk_cols = kc * nb_b_eff;
    const int64_t n_chunks = (B_local_cols / nb_b_eff) / kc;
    debug_potrs_layout(n, mrhs, mb_a_eff, nb_a_eff, mb_b_eff, nb_b_eff, n_chunks, chunk_cols, d_ws);

    cusolverStatus_t mp_st = CUSOLVER_STATUS_SUCCESS;
    try {
        NvtxRange range("potrs.ensure_workspace");
        ensure_workspace(ctx, 0, h_ws);
    } catch (const std::exception& ex) {
        return ffi::Error(ffi::ErrorCode::kResourceExhausted, ex.what());
    }
    const int64_t n_slots = nq * n_chunks;
    const size_t work_aligned = (d_ws + 255) & ~size_t(255);
    const size_t info_bytes = n_slots > 0 ? static_cast<size_t>(2 * n_slots) * sizeof(int) : 0;
    void* d_work = nullptr;
    int* d_infos = nullptr;
    if (work_aligned + info_bytes > 0) {
        void* dev_buf = nullptr;
        if (!try_ensure_device_workspace(ctx, work_aligned + info_bytes, &dev_buf)) {
            auto ws_opt = scratch.Allocate(work_aligned + info_bytes);
            if (!ws_opt.has_value()) {
                std::ostringstream os;
                os << "cuSOLVERMp potrs: XLA scratch allocator failed to provide "
                   << (work_aligned + info_bytes) << " bytes of workspace (n=" << n
                   << ", mrhs=" << mrhs << ", chunk_cols=" << chunk_cols << ")";
                return ffi::Error(ffi::ErrorCode::kResourceExhausted, os.str());
            }
            dev_buf = *ws_opt;
        }
        char* base = static_cast<char*>(dev_buf);
        if (d_ws > 0) d_work = base;
        if (info_bytes > 0) {
            d_infos = reinterpret_cast<int*>(base + work_aligned);
            LORRAX_GPU_CHECK(cudaMemsetAsync(d_infos, 0, info_bytes, ctx->stream));
        }
    }

    for (int64_t q = 0; q < nq; ++q) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "potrs.Potrs[q=%lld]",
                      static_cast<long long>(q));
        NvtxRange range(tag);
        T* A_slice_ptr = const_cast<T*>(d_L) + q * A_slice;
        T* X_slice_ptr = d_X_out + q * B_slice;
        int* info_q = d_infos + q * n_chunks;
        for (int64_t c = 0; c < n_chunks; ++c) {
            mp_st = mp::Potrs<T>(
                ctx->handle, CUBLAS_FILL_MODE_LOWER, n, chunk_cols * Py,
                A_slice_ptr, 1, 1, descA,
                X_slice_ptr + c * chunk_cols * lld_B, 1, 1, descB,
                d_work, d_ws,
                ctx->h_workspace, ctx->h_workspace_bytes,
                info_q + c);
            if (mp_st != CUSOLVER_STATUS_SUCCESS) {
                std::ostringstream os;
                os << "cusolverMpPotrs (q=" << q << ", chunk " << c << ") failed: status="
                   << (int)mp_st;
                return ffi::Error(ffi::ErrorCode::kInternal, os.str());
            }
        }
    }

    if (n_slots > 0) {
        int* d_max = d_infos + n_slots;
        if (ncclAllReduce(d_infos, d_max, static_cast<size_t>(n_slots), ncclInt, ncclMax,
                          ctx->nccl_comm, ctx->stream) != ncclSuccess) {
            return ffi::Error(ffi::ErrorCode::kInternal, "cuSOLVERMp potrs: ncclAllReduce(infos) failed");
        }
        std::vector<int> both(static_cast<size_t>(2 * n_slots), 0);
        LORRAX_GPU_CHECK(cudaMemcpyAsync(both.data(), d_infos, info_bytes,
                                         cudaMemcpyDeviceToHost, ctx->stream));
        LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
        for (int64_t q = 0; q < nq; ++q) {
            for (int64_t c = 0; c < n_chunks; ++c) {
                const int64_t s = q * n_chunks + c;
                const int info = both[s] != 0 ? both[s] : both[n_slots + s];
                if (info != 0)
                    return info_error(ctx, "cusolverMpPotrs", "the solve failed",
                                      info, n, mb_a_eff, q);
            }
        }
    }

    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(
        xla_stream, ctx->stream, ctx->ev_ctx_out));
    return ffi::Error::Success();
}

static ffi::Error BatchedPotrsDispatch(
    cudaStream_t stream,
    ffi::ScratchAllocator scratch,
    ffi::AnyBuffer L,
    ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out,
    int64_t nq, int64_t n, int64_t mrhs,
    int64_t mb_a, int64_t nb_a, int64_t mb_b, int64_t nb_b,
    int64_t ctx_key)
{
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "cusolvermp");
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(ctx_handle);
    if (ctx == nullptr) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: ctx_handle is null");
    }
    const auto dtype = L.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_potrs: L, B, X must share dtype");
    }
    switch (dtype) {
        case ffi::DataType::F64:
            return BatchedPotrsImpl<double>(
                nq, n, mrhs, mb_a, nb_a, mb_b, nb_b, stream, ctx, scratch,
                static_cast<const double*>(L.untyped_data()),
                static_cast<const double*>(B.untyped_data()),
                static_cast<double*>(X_out->untyped_data()));
        case ffi::DataType::C128:
            using C128 = std::complex<double>;
            return BatchedPotrsImpl<C128>(
                nq, n, mrhs, mb_a, nb_a, mb_b, nb_b, stream, ctx, scratch,
                static_cast<const C128*>(L.untyped_data()),
                static_cast<const C128*>(B.untyped_data()),
                static_cast<C128*>(X_out->untyped_data()));
        default: {
            std::ostringstream os;
            os << "batched_potrs: unsupported dtype " << (int)dtype
               << " (supported: F64, C128)";
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
}

}  // namespace lorrax_ffi::cusolvermp_batched_potrs

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedPotrsFfi,
    lorrax_ffi::cusolvermp_batched_potrs::BatchedPotrsDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()      // L
        .Arg<xla::ffi::AnyBuffer>()      // B
        .Ret<xla::ffi::AnyBuffer>()      // X
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("mrhs")
        .Attr<int64_t>("mb_a")
        .Attr<int64_t>("nb_a")
        .Attr<int64_t>("mb_b")
        .Attr<int64_t>("nb_b")
        .Attr<int64_t>("ctx_key"));
