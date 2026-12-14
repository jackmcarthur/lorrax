// batched_solve_lu_ffi.cc — per-q cuSOLVERMp LU factor+solve (fused getrf+getrs
// and split getrf / getrs) on the world-wide (Px, Py) grid.
//
// Sharding contract: A (Nq, N, N) and B (Nq, N, NRHS) are pre-transposed in
// Python so each rank's row-major tile is column-major (N/Px x col/Py).
// cuSOLVERMp requires LOCr(M_A) + MB_A local pivot entries per rank.

#include <algorithm>
#include <climits>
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

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverMp.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "ctx.h"
#include "cusolvermp_interface.h"
#include "info.h"
#include "mp_plan_cache.h"

namespace lorrax_ffi::cusolvermp_batched_solve_lu {

namespace ffi = ::xla::ffi;
namespace mp = lorrax_ffi::cusolvermp::mp;
using lorrax_ffi::cusolvermp::LorraxCusolverMpCtx;
using lorrax_ffi::cusolvermp::RhsChunk;
using lorrax_ffi::cusolvermp::RhsChunkCache;
using lorrax_ffi::cusolvermp::acquire_device_workspace_locked;
using lorrax_ffi::cusolvermp::acquire_device_workspace_and_infos_locked;
using lorrax_ffi::cusolvermp::agree;
using lorrax_ffi::cusolvermp::agree_rhs_cap;
using lorrax_ffi::cusolvermp::align256;
using lorrax_ffi::cusolvermp::cross_stream_wait_pooled;
using lorrax_ffi::cusolvermp::dispatch_f64_c128;
using lorrax_ffi::cusolvermp::ensure_host_workspace_locked;
using lorrax_ffi::cusolvermp::ensure_local_blas;
using lorrax_ffi::cusolvermp::info_error;
using lorrax_ffi::cusolvermp::kRhsChunkDefaultCap;
using lorrax_ffi::cusolvermp::read_infos_agreed;
using lorrax_ffi::cusolvermp::register_ctx_cleanup_hook;
using lorrax_ffi::cusolvermp::resolve_ctx;
using lorrax_ffi::cusolvermp::select_rhs_chunk;
using lorrax_ffi::cusolvermp::transpose_tile;
using lorrax_ffi::cusolvermp::transpose_tile_inplace;

static std::mutex room_mu;
static std::map<std::pair<int64_t, int64_t>, uint64_t> posted_rooms;
static uint64_t room_epoch = 1;

static void getrs_cap_and_epoch(int64_t n, int64_t nrhs, uint64_t* cap_out, uint64_t* epoch_out) {
    std::lock_guard<std::mutex> lock(room_mu);
    auto it = posted_rooms.find({n, nrhs});
    *cap_out = it == posted_rooms.end() ? uint64_t(kRhsChunkDefaultCap) : it->second;
    *epoch_out = room_epoch;
}

struct LuPlan {
    cusolverMpMatrixDescriptor_t descA = nullptr;
    size_t d_ws_f = 0, h_ws_f = 0;
    bool getrf = false;
    RhsChunkCache rhs_chunks;
    uint64_t* d_agree = nullptr;
    uint64_t agreed_cap_epoch = 0;
    uint64_t agreed_cap = 0;
};

using LuPlanKey = std::tuple<const void*, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
static std::mutex plan_mu;
static std::map<LuPlanKey, LuPlan> lu_plans;

static void purge_lu_plans_for_ctx(LorraxCusolverMpCtx* ctx) {
    std::lock_guard<std::mutex> lock(plan_mu);
    for (auto it = lu_plans.begin(); it != lu_plans.end(); ) {
        if (std::get<0>(it->first) == static_cast<const void*>(ctx)) {
            LuPlan& p = it->second;
            for (auto& kv : p.rhs_chunks.chunks) {
                if (kv.second.descB) {
                    cusolverMpDestroyMatrixDesc(kv.second.descB);
                    kv.second.descB = nullptr;
                }
            }
            if (p.descA) { cusolverMpDestroyMatrixDesc(p.descA); p.descA = nullptr; }
            if (p.d_agree) { (void)cudaFree(p.d_agree); p.d_agree = nullptr; }
            it = lu_plans.erase(it);
        } else {
            ++it;
        }
    }
}

template <typename T>
static ffi::Error lu_plan(LorraxCusolverMpCtx* ctx, int64_t n, int64_t nrhs, int64_t mb_a,
                          int64_t nb_a, int64_t mb_b, int64_t nb_b, bool getrf, bool getrs,
                          T* d_A, int64_t* d_ipiv, LuPlan** out) {
    static std::once_flag reg_flag;
    std::call_once(reg_flag, [] { register_ctx_cleanup_hook(&purge_lu_plans_for_ctx); });
    std::lock_guard<std::mutex> lock(plan_mu);
    LuPlan& p = lu_plans[LuPlanKey{ctx, int(mp::CudaDataTypeOf<T>::value), n, getrs ? nrhs : 0, mb_a, nb_a,
                                   getrs ? mb_b : 0, getrs ? nb_b : 0}];
    const int64_t lld_A = (n + ctx->p - 1) / ctx->p;
    if (!p.descA) {
        cusolverMpMatrixDescriptor_t d = nullptr;
        if (cusolverMpCreateMatrixDesc(&d, ctx->grid, mp::CudaDataTypeOf<T>::value,
                                       n, n, mb_a, nb_a, 0, 0, lld_A) != CUSOLVER_STATUS_SUCCESS)
            return ffi::Error(ffi::ErrorCode::kInternal, "cusolverMpCreateMatrixDesc(A)");
        cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&p.d_agree), 2 * sizeof(uint64_t));
        if (ce != cudaSuccess) {
            cusolverMpDestroyMatrixDesc(d);
            return lorrax_ffi::cusolvermp::cuda_err("cudaMalloc(d_agree)", ce);
        }
        p.descA = d;
    }
    if (getrf && !p.getrf) {
        cusolverStatus_t st = mp::GetrfBufferSize<T>(ctx->handle, n, n, d_A, 1, 1, p.descA, d_ipiv,
                                                     &p.d_ws_f, &p.h_ws_f);
        if (st != CUSOLVER_STATUS_SUCCESS) {
            return ffi::Error(ffi::ErrorCode::kInternal,
                              "cusolverMpGetrf_bufferSize failed: status=" + std::to_string(int(st)));
        }
        p.getrf = true;
    }
    *out = &p;
    return ffi::Error::Success();
}

template <typename T>
static ffi::Error getrs_chunk(LorraxCusolverMpCtx* ctx, LuPlan& p, int64_t n, int64_t nrhs,
                              int64_t mb_b, int64_t nb_b, T* d_A, int64_t* d_ipiv, T* d_X,
                              uint64_t cap, int64_t* k_out, const RhsChunk** out,
                              int64_t* rem_k_out, const RhsChunk** rem_out) {
    return select_rhs_chunk(
        ctx, plan_mu, p.rhs_chunks, p.d_agree, mp::CudaDataTypeOf<T>::value,
        n, nrhs, mb_b, nb_b, cap, "cusolvermp getrs", "cusolverMpGetrs_bufferSize", nullptr,
        [&](int64_t chunk_nrhs, cusolverMpMatrixDescriptor_t dB, size_t* d, size_t* h) {
            return mp::GetrsBufferSize<T>(ctx->handle, CUBLAS_OP_N, n, chunk_nrhs,
                                          d_A, 1, 1, p.descA, d_ipiv, d_X, 1, 1, dB, d, h);
        },
        k_out, out, rem_k_out, rem_out);
}

static void debug_lu_layout(const char* kind, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a,
                            int64_t mb_b, int64_t nb_b, int64_t n_chunks, int64_t chunk_cols,
                            double ws_f, double ws_s) {
    static std::mutex mu;
    static std::set<std::tuple<std::string, int64_t, int64_t, int64_t>> seen;
    const char* dbg = std::getenv("LORRAX_DEBUG_PRINT");
    if (!dbg || !*dbg || *dbg == '0') return;
    std::lock_guard<std::mutex> lock(mu);
    if (!seen.insert({kind, n, nrhs, n_chunks}).second) return;
    std::fprintf(stderr, "[cusolvermp %s] n=%lld nrhs=%lld A mb/nb %lld/%lld B mb/nb %lld/%lld: getrs "
                 "%lld chunk(s) of %lld local columns; workspace getrf %s GB, getrs %.2f GB\n", kind,
                 (long long)n, (long long)nrhs, (long long)mb_a, (long long)nb_a, (long long)mb_b,
                 (long long)nb_b, (long long)n_chunks, (long long)chunk_cols,
                 ws_f < 0 ? "n/a" : std::to_string(ws_f / 1e9).substr(0, 5).c_str(), ws_s / 1e9);
}

template <typename T>
static ffi::Error BatchedSolveLuImpl(
    int64_t nq, int64_t n, int64_t nrhs,
    int64_t mb_a, int64_t nb_a, int64_t mb_b, int64_t nb_b,
    cudaStream_t xla_stream, ffi::ScratchAllocator& scratch,
    LorraxCusolverMpCtx* ctx,
    const T* d_A_in, const T* d_B_in, T* d_A_factored_out, T* d_X_out,
    bool row_major = false)
{
    if (nq == 0) return ffi::Error::Success();
    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(ctx->stream, xla_stream, ctx->ev_xla_in));

    const int Px = ctx->p, Py = ctx->q;
    const int64_t lld_A = (n + Px - 1) / Px;
    const int64_t A_local_cols = (n + Py - 1) / Py;
    const int64_t B_local_cols = (nrhs + Py - 1) / Py;
    const int64_t A_slice = lld_A * A_local_cols;
    const int64_t B_slice = lld_A * B_local_cols;
    const int64_t ipiv_slice = lld_A + mb_a;

    const bool a_square = (lld_A == A_local_cols);
    const bool b_square = (lld_A == B_local_cols);
    const bool inplace_a = row_major && (d_A_factored_out != nullptr) && a_square;
    const bool inplace_b = row_major && b_square;

    if (inplace_a &&
        (static_cast<const void*>(d_A_factored_out) == static_cast<const void*>(d_X_out) ||
         static_cast<const void*>(d_A_factored_out) == static_cast<const void*>(d_B_in))) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_solve_lu_rm_donated: A and B/X must be distinct buffers");
    }
    if (inplace_b &&
        static_cast<const void*>(d_X_out) == static_cast<const void*>(d_A_in)) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_solve_lu_rm: X_out and A_in must be distinct buffers");
    }

    if (!row_major) {
        if (d_A_factored_out != d_A_in) {
            LORRAX_GPU_CHECK(cudaMemcpyAsync(d_A_factored_out, d_A_in, nq * A_slice * sizeof(T),
                                             cudaMemcpyDeviceToDevice, ctx->stream));
        }
        if (d_X_out != d_B_in) {
            LORRAX_GPU_CHECK(cudaMemcpyAsync(d_X_out, d_B_in, nq * B_slice * sizeof(T),
                                             cudaMemcpyDeviceToDevice, ctx->stream));
        }
    } else if (nq > 0) {
        const bool needs_out_of_place_a =
            !inplace_a || (static_cast<const void*>(d_A_factored_out) != static_cast<const void*>(d_A_in));
        const bool needs_out_of_place_b =
            !inplace_b || (static_cast<const void*>(d_X_out) != static_cast<const void*>(d_B_in));
        if (needs_out_of_place_a || needs_out_of_place_b) {
            FFI_RETURN_IF_ERROR(ensure_local_blas(ctx));
        }
    }

    int64_t* piv_tok = reinterpret_cast<int64_t*>(ctx->d_info);
    T* d_A_tok = (row_major && !inplace_a) ? const_cast<T*>(d_A_in) : d_A_factored_out;
    LuPlan* plan = nullptr;
    const int64_t blk = B_local_cols / std::max<int64_t>(1, nb_b);
    uint64_t cap = 0;
    int64_t kc = 1, rem_k = 0;
    const RhsChunk* chunk = nullptr;
    const RhsChunk* rem_chunk = nullptr;
    FFI_RETURN_IF_ERROR(lu_plan<T>(ctx, n, nrhs, mb_a, nb_a, mb_b, nb_b, true, true,
                                   d_A_tok, piv_tok, &plan));
    FFI_RETURN_IF_ERROR(agree_rhs_cap(
        ctx, plan_mu, plan->d_agree, plan->agreed_cap_epoch, plan->agreed_cap,
        n, nrhs, blk, "cusolvermp LU", &cap));
    FFI_RETURN_IF_ERROR(getrs_chunk<T>(ctx, *plan, n, nrhs, mb_b, nb_b, d_A_tok,
                                       piv_tok, d_X_out, cap, &kc, &chunk, &rem_k, &rem_chunk));
    cusolverMpMatrixDescriptor_t descA = plan->descA;
    const size_t d_ws_f = plan->d_ws_f, h_ws_f = plan->h_ws_f;
    const size_t d_ws_s = std::max(chunk->d_ws, rem_chunk ? rem_chunk->d_ws : size_t(0));
    const size_t h_ws_s = std::max(chunk->h_ws, rem_chunk ? rem_chunk->h_ws : size_t(0));
    const int64_t chunk_cols = kc * nb_b;
    const int64_t n_full = blk / kc;
    const int64_t n_chunks = n_full + (rem_k > 0 ? 1 : 0);
    const char* dbg_kind = !row_major ? "solve_lu"
                         : (inplace_a ? "solve_lu_rm_donated" : "solve_lu_rm");
    debug_lu_layout(dbg_kind, n, nrhs, mb_a, nb_a, mb_b, nb_b,
                    n_chunks, chunk_cols, double(d_ws_f), double(d_ws_s));

    // Separate non-overlapping getrf and getrs device/host workspaces (sharing
    // one buffer gave wrong answers on 2D grids).  ipiv is internal and reused
    // serially across q (1 * ipiv_slice instead of nq * ipiv_slice).  For square
    // local tiles in row_major mode, donated A and/or B/X transpose in-place with
    // zero tile scratch (-1M each); non-square tiles fall back to d_A_col/d_B_col.
    const int64_t n_slots = nq * (1 + n_chunks);
    const size_t ipiv_bytes = nq > 0 ? static_cast<size_t>(ipiv_slice) * sizeof(int64_t) : 0;
    const size_t info_bytes = n_slots > 0 ? static_cast<size_t>(2 * n_slots) * sizeof(int) : 0;
    const size_t tile_a_bytes =
        (row_major && !inplace_a && nq > 0) ? static_cast<size_t>(A_slice) * sizeof(T) : 0;
    const size_t tile_b_bytes =
        (row_major && !inplace_b && nq > 0) ? static_cast<size_t>(B_slice) * sizeof(T) : 0;
    const size_t ipiv_aligned = align256(ipiv_bytes);
    const size_t info_aligned = align256(info_bytes);
    const size_t wsf_aligned = align256(d_ws_f);
    const size_t wss_aligned = align256(d_ws_s);
    const size_t tile_a_aligned = align256(tile_a_bytes);
    const size_t total_dev =
        ipiv_aligned + info_aligned + wsf_aligned + wss_aligned + tile_a_aligned + tile_b_bytes;

    int64_t* d_ipiv = nullptr;
    int* d_infos = nullptr;
    void *d_ws_f_buf = nullptr, *d_ws_s_buf = nullptr;
    T *d_A_col = nullptr, *d_B_col = nullptr;
    if (total_dev > 0) {
        void* dev_buf = nullptr;
        FFI_RETURN_IF_ERROR(acquire_device_workspace_locked(ctx, scratch, total_dev, "cuSOLVERMp LU", &dev_buf));
        char* base = static_cast<char*>(dev_buf);
        if (ipiv_bytes > 0) d_ipiv = reinterpret_cast<int64_t*>(base);
        if (info_bytes > 0) d_infos = reinterpret_cast<int*>(base + ipiv_aligned);
        if (d_ws_f > 0) d_ws_f_buf = base + ipiv_aligned + info_aligned;
        if (d_ws_s > 0) d_ws_s_buf = base + ipiv_aligned + info_aligned + wsf_aligned;
        if (tile_a_bytes > 0)
            d_A_col = reinterpret_cast<T*>(base + ipiv_aligned + info_aligned + wsf_aligned + wss_aligned);
        if (tile_b_bytes > 0)
            d_B_col = reinterpret_cast<T*>(base + ipiv_aligned + info_aligned + wsf_aligned + wss_aligned + tile_a_aligned);
        if (ipiv_aligned + info_bytes > 0)
            LORRAX_GPU_CHECK(cudaMemsetAsync(base, 0, ipiv_aligned + info_bytes, ctx->stream));
    }

    // Disjoint per-q / per-chunk host workspace slices so async getrf/getrs calls never race on ctx->h_workspace.
    const size_t hwsf_stride = align256(h_ws_f);
    const size_t hwss_stride = align256(h_ws_s);
    const size_t h_per_q = hwsf_stride + static_cast<size_t>(n_chunks) * hwss_stride;
    FFI_RETURN_IF_ERROR(ensure_host_workspace_locked(ctx, static_cast<size_t>(nq) * h_per_q));

    for (int64_t q = 0; q < nq; ++q) {
        if (q > 0 && ipiv_bytes > 0)
            LORRAX_GPU_CHECK(cudaMemsetAsync(d_ipiv, 0, ipiv_bytes, ctx->stream));
        T* A_q = (row_major && !inplace_a) ? d_A_col : (d_A_factored_out + q * A_slice);
        T* X_q = (row_major && !inplace_b) ? d_B_col : (d_X_out + q * B_slice);
        if (row_major) {
            if (inplace_a) {
                if (static_cast<const void*>(d_A_factored_out) == static_cast<const void*>(d_A_in)) {
                    FFI_RETURN_IF_ERROR(transpose_tile_inplace<T>(ctx, lld_A, A_q));
                } else {
                    FFI_RETURN_IF_ERROR(transpose_tile<T>(ctx, lld_A, A_local_cols, d_A_in + q * A_slice, A_q));
                }
            } else {
                FFI_RETURN_IF_ERROR(transpose_tile<T>(ctx, lld_A, A_local_cols, d_A_in + q * A_slice, d_A_col));
            }
            if (inplace_b) {
                if (static_cast<const void*>(d_X_out) == static_cast<const void*>(d_B_in)) {
                    FFI_RETURN_IF_ERROR(transpose_tile_inplace<T>(ctx, lld_A, X_q));
                } else {
                    FFI_RETURN_IF_ERROR(transpose_tile<T>(ctx, lld_A, B_local_cols, d_B_in + q * B_slice, X_q));
                }
            } else {
                FFI_RETURN_IF_ERROR(transpose_tile<T>(ctx, lld_A, B_local_cols, d_B_in + q * B_slice, d_B_col));
            }
        }
        char* h_q_base = static_cast<char*>(ctx->h_workspace) + static_cast<size_t>(q) * h_per_q;
        void* h_ws_f_buf = h_ws_f > 0 ? h_q_base : nullptr;
        int* info_q = d_infos + q * (1 + n_chunks);
        cusolverStatus_t mp_st = mp::Getrf<T>(
            ctx->handle, n, n, A_q, 1, 1, descA, d_ipiv,
            d_ws_f_buf, d_ws_f, h_ws_f_buf, h_ws_f, info_q);
        if (mp_st != CUSOLVER_STATUS_SUCCESS) {
            std::ostringstream os;
            os << "cusolverMpGetrf (q=" << q << ") failed: status=" << int(mp_st);
            return ffi::Error(ffi::ErrorCode::kInternal, os.str());
        }
        for (int64_t c = 0; c < n_chunks; ++c) {
            const bool is_rem = (rem_k > 0 && c == n_full);
            const RhsChunk* cur_chunk = is_rem ? rem_chunk : chunk;
            const int64_t cur_cols = (is_rem ? rem_k : kc) * nb_b;
            const int64_t col_off = c * chunk_cols;
            void* h_ws_s_buf = cur_chunk->h_ws > 0
                ? (h_q_base + hwsf_stride + static_cast<size_t>(c) * hwss_stride)
                : nullptr;
            mp_st = mp::Getrs<T>(
                ctx->handle, CUBLAS_OP_N, n, cur_cols * Py,
                A_q, 1, 1, descA, d_ipiv, X_q + col_off * lld_A, 1, 1, cur_chunk->descB,
                cur_chunk->d_ws > 0 ? d_ws_s_buf : nullptr, cur_chunk->d_ws,
                h_ws_s_buf, cur_chunk->h_ws, info_q + 1 + c);
            if (mp_st != CUSOLVER_STATUS_SUCCESS) {
                std::ostringstream os;
                os << "cusolverMpGetrs (q=" << q << ", chunk " << c << ") failed: status=" << int(mp_st);
                return ffi::Error(ffi::ErrorCode::kInternal, os.str());
            }
        }
        if (row_major) {
            if (inplace_b) {
                FFI_RETURN_IF_ERROR(transpose_tile_inplace<T>(ctx, lld_A, X_q));
            } else {
                FFI_RETURN_IF_ERROR(transpose_tile<T>(ctx, B_local_cols, lld_A, d_B_col, d_X_out + q * B_slice));
            }
        }
    }

    if (n_slots > 0) {
        std::vector<int> infos;
        FFI_RETURN_IF_ERROR(read_infos_agreed(ctx, d_infos, n_slots, "cuSOLVERMp LU", &infos));
        for (int64_t q = 0; q < nq; ++q)
            for (int64_t c = 0; c <= n_chunks; ++c)
                if (int info = infos[q * (1 + n_chunks) + c]; info != 0)
                    return c == 0
                        ? info_error(ctx, "cusolverMpGetrf", "U has an exactly zero diagonal entry", info, n, mb_a, q)
                        : info_error(ctx, "cusolverMpGetrs", "the solve failed", info, n, mb_a, q);
    }

    return cross_stream_wait_pooled(xla_stream, ctx->stream, ctx->ev_ctx_out);
}

template <typename T>
static ffi::Error BatchedGetrfImpl(
    int64_t nq, int64_t n, int64_t mb, int64_t nb, int64_t ipiv_len,
    cudaStream_t xla_stream, ffi::ScratchAllocator& scratch, LorraxCusolverMpCtx* ctx,
    const T* d_A_in, T* d_LU_out, int64_t* d_ipiv_out)
{
    if (nq == 0) return ffi::Error::Success();
    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(ctx->stream, xla_stream, ctx->ev_xla_in));
    const int64_t lld_A = (n + ctx->p - 1) / ctx->p;
    const int64_t local_cols = (n + ctx->q - 1) / ctx->q;
    if (ipiv_len != lld_A + mb) {
        std::ostringstream os;
        os << "cusolvermp.getrf: ipiv_len=" << ipiv_len << " != LOCr(M_A)+MB_A=" << (lld_A + mb);
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    const int64_t A_slice = lld_A * local_cols;
    if (d_LU_out != d_A_in) {
        LORRAX_GPU_CHECK(cudaMemcpyAsync(d_LU_out, d_A_in, nq * A_slice * sizeof(T),
                                         cudaMemcpyDeviceToDevice, ctx->stream));
    }
    LORRAX_GPU_CHECK(cudaMemsetAsync(d_ipiv_out, 0, nq * ipiv_len * sizeof(int64_t), ctx->stream));

    LuPlan* plan = nullptr;
    FFI_RETURN_IF_ERROR(lu_plan<T>(ctx, n, 0, mb, nb, 0, 0, true, false, d_LU_out, d_ipiv_out, &plan));
    const size_t h_ws_stride = align256(plan->h_ws_f);
    FFI_RETURN_IF_ERROR(ensure_host_workspace_locked(ctx, static_cast<size_t>(nq) * h_ws_stride));
    void* d_work = nullptr;
    int* d_infos = nullptr;
    FFI_RETURN_IF_ERROR(acquire_device_workspace_and_infos_locked(
        ctx, scratch, plan->d_ws_f, nq, "cuSOLVERMp getrf", &d_work, &d_infos));

    for (int64_t q = 0; q < nq; ++q) {
        void* h_ws_q = plan->h_ws_f > 0
            ? (static_cast<char*>(ctx->h_workspace) + static_cast<size_t>(q) * h_ws_stride)
            : nullptr;
        cusolverStatus_t mp_st = mp::Getrf<T>(
            ctx->handle, n, n, d_LU_out + q * A_slice, 1, 1, plan->descA, d_ipiv_out + q * ipiv_len,
            d_work, plan->d_ws_f, h_ws_q, plan->h_ws_f, d_infos + q);
        if (mp_st != CUSOLVER_STATUS_SUCCESS) {
            std::ostringstream os;
            os << "cusolverMpGetrf (q=" << q << ") failed: status=" << int(mp_st);
            return ffi::Error(ffi::ErrorCode::kInternal, os.str());
        }
    }
    if (nq > 0) {
        std::vector<int> infos;
        FFI_RETURN_IF_ERROR(read_infos_agreed(ctx, d_infos, nq, "cuSOLVERMp getrf", &infos));
        for (int64_t q = 0; q < nq; ++q)
            if (infos[q] != 0)
                return info_error(ctx, "cusolverMpGetrf",
                                  "U has an exactly zero diagonal entry", infos[q], n, mb, q);
    }
    return cross_stream_wait_pooled(xla_stream, ctx->stream, ctx->ev_ctx_out);
}

template <typename T>
static ffi::Error BatchedGetrsImpl(
    int64_t nq, int64_t n, int64_t nrhs,
    int64_t mb_a, int64_t nb_a, int64_t mb_b, int64_t nb_b,
    int64_t ipiv_len, cudaStream_t xla_stream, ffi::ScratchAllocator& scratch,
    LorraxCusolverMpCtx* ctx,
    const T* d_LU, const int64_t* d_ipiv, const T* d_B_in, T* d_X_out)
{
    if (nq == 0) return ffi::Error::Success();
    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    FFI_RETURN_IF_ERROR(cross_stream_wait_pooled(ctx->stream, xla_stream, ctx->ev_xla_in));
    const int Py = ctx->q;
    const int64_t lld_A = (n + ctx->p - 1) / ctx->p;
    const int64_t A_local_cols = (n + Py - 1) / Py;
    const int64_t B_local_cols = (nrhs + Py - 1) / Py;
    if (ipiv_len != lld_A + mb_a) {
        std::ostringstream os;
        os << "cusolvermp.getrs: ipiv_len=" << ipiv_len << " != LOCr(M_A)+MB_A=" << (lld_A + mb_a);
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    const int64_t A_slice = lld_A * A_local_cols;
    const int64_t B_slice = lld_A * B_local_cols;
    if (d_X_out != d_B_in) {
        LORRAX_GPU_CHECK(cudaMemcpyAsync(d_X_out, d_B_in, nq * B_slice * sizeof(T),
                                         cudaMemcpyDeviceToDevice, ctx->stream));
    }
    int64_t* piv0 = const_cast<int64_t*>(d_ipiv);
    LuPlan* plan = nullptr;
    const int64_t blk = B_local_cols / std::max<int64_t>(1, nb_b);
    uint64_t cap = 0;
    int64_t kc = 1, rem_k = 0;
    const RhsChunk* chunk = nullptr;
    const RhsChunk* rem_chunk = nullptr;
    FFI_RETURN_IF_ERROR(lu_plan<T>(ctx, n, nrhs, mb_a, nb_a, mb_b, nb_b, false, true,
                                   const_cast<T*>(d_LU), piv0, &plan));
    FFI_RETURN_IF_ERROR(agree_rhs_cap(
        ctx, plan_mu, plan->d_agree, plan->agreed_cap_epoch, plan->agreed_cap,
        n, nrhs, blk, "cusolvermp getrs", &cap));
    FFI_RETURN_IF_ERROR(getrs_chunk<T>(ctx, *plan, n, nrhs, mb_b, nb_b, const_cast<T*>(d_LU),
                                       piv0, d_X_out, cap, &kc, &chunk, &rem_k, &rem_chunk));
    const size_t d_ws_s = std::max(chunk->d_ws, rem_chunk ? rem_chunk->d_ws : size_t(0));
    const size_t h_ws_s = std::max(chunk->h_ws, rem_chunk ? rem_chunk->h_ws : size_t(0));
    const int64_t chunk_cols = kc * nb_b;
    const int64_t n_full = blk / kc;
    const int64_t n_chunks = n_full + (rem_k > 0 ? 1 : 0);
    debug_lu_layout("getrs", n, nrhs, mb_a, nb_a, mb_b, nb_b, n_chunks, chunk_cols, -1.0, double(d_ws_s));

    const int64_t n_slots = nq * n_chunks;
    const size_t h_ws_stride = align256(h_ws_s);
    FFI_RETURN_IF_ERROR(ensure_host_workspace_locked(ctx, static_cast<size_t>(n_slots) * h_ws_stride));
    void* d_work = nullptr;
    int* d_infos = nullptr;
    FFI_RETURN_IF_ERROR(acquire_device_workspace_and_infos_locked(
        ctx, scratch, d_ws_s, n_slots, "cuSOLVERMp getrs", &d_work, &d_infos));

    for (int64_t q = 0; q < nq; ++q) {
        T* LU_q = const_cast<T*>(d_LU) + q * A_slice;
        T* X_q = d_X_out + q * B_slice;
        int64_t* piv_q = const_cast<int64_t*>(d_ipiv) + q * ipiv_len;
        int* info_q = d_infos + q * n_chunks;
        for (int64_t c = 0; c < n_chunks; ++c) {
            const bool is_rem = (rem_k > 0 && c == n_full);
            const RhsChunk* cur_chunk = is_rem ? rem_chunk : chunk;
            const int64_t cur_cols = (is_rem ? rem_k : kc) * nb_b;
            const int64_t col_off = c * chunk_cols;
            const size_t slot = static_cast<size_t>(q * n_chunks + c);
            void* h_ws_qc = cur_chunk->h_ws > 0
                ? (static_cast<char*>(ctx->h_workspace) + slot * h_ws_stride)
                : nullptr;
            cusolverStatus_t mp_st = mp::Getrs<T>(
                ctx->handle, CUBLAS_OP_N, n, cur_cols * Py, LU_q, 1, 1, plan->descA, piv_q,
                X_q + col_off * lld_A, 1, 1, cur_chunk->descB,
                cur_chunk->d_ws > 0 ? d_work : nullptr, cur_chunk->d_ws,
                h_ws_qc, cur_chunk->h_ws, info_q + c);
            if (mp_st != CUSOLVER_STATUS_SUCCESS) {
                std::ostringstream os;
                os << "cusolverMpGetrs (q=" << q << ", chunk " << c << ") failed: status=" << int(mp_st);
                return ffi::Error(ffi::ErrorCode::kInternal, os.str());
            }
        }
    }
    if (n_slots > 0) {
        std::vector<int> infos;
        FFI_RETURN_IF_ERROR(read_infos_agreed(ctx, d_infos, n_slots, "cuSOLVERMp getrs", &infos));
        for (int64_t q = 0; q < nq; ++q)
            for (int64_t c = 0; c < n_chunks; ++c)
                if (int info = infos[q * n_chunks + c]; info != 0)
                    return info_error(ctx, "cusolverMpGetrs", "the solve failed", info, n, mb_a, q);
    }
    return cross_stream_wait_pooled(xla_stream, ctx->stream, ctx->ev_ctx_out);
}

static ffi::Error check_ipiv_dims(const ffi::AnyBuffer& ipiv, int64_t nq, int64_t ipiv_len,
                                  const char* who) {
    const auto d = ipiv.dimensions();
    if (d.size() != 2 || d[0] != nq || d[1] != ipiv_len) {
        std::ostringstream os;
        os << who << ": local ipiv buffer must be (" << nq << ", " << ipiv_len << ") int64";
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    return ffi::Error::Success();
}

static ffi::Error BatchedGetrfDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer A,
    ffi::Result<ffi::AnyBuffer> LU_out, ffi::Result<ffi::AnyBuffer> ipiv_out,
    int64_t nq, int64_t n, int64_t mb, int64_t nb, int64_t ipiv_len, int64_t ctx_key)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "cusolvermp.getrf", &ctx));
    const auto dtype = A.element_type();
    if (LU_out->element_type() != dtype || ipiv_out->element_type() != ffi::DataType::S64)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "cusolvermp.getrf: LU must match A and ipiv must be int64");
    FFI_RETURN_IF_ERROR(check_ipiv_dims(*ipiv_out, nq, ipiv_len, "cusolvermp.getrf"));
    return dispatch_f64_c128(dtype, "cusolvermp.getrf", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedGetrfImpl<T>(nq, n, mb, nb, ipiv_len, stream, scratch, ctx,
                                   static_cast<const T*>(A.untyped_data()),
                                   static_cast<T*>(LU_out->untyped_data()),
                                   static_cast<int64_t*>(ipiv_out->untyped_data()));
    });
}

static ffi::Error BatchedGetrsDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer LU, ffi::AnyBuffer ipiv,
    ffi::AnyBuffer B, ffi::Result<ffi::AnyBuffer> X_out,
    int64_t nq, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a,
    int64_t mb_b, int64_t nb_b, int64_t ipiv_len, int64_t ctx_key)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "cusolvermp.getrs", &ctx));
    const auto dtype = LU.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype ||
        ipiv.element_type() != ffi::DataType::S64)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "cusolvermp.getrs: LU/B/X must share dtype and ipiv must be int64");
    FFI_RETURN_IF_ERROR(check_ipiv_dims(ipiv, nq, ipiv_len, "cusolvermp.getrs"));
    return dispatch_f64_c128(dtype, "cusolvermp.getrs", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedGetrsImpl<T>(nq, n, nrhs, mb_a, nb_a, mb_b, nb_b, ipiv_len,
                                   stream, scratch, ctx,
                                   static_cast<const T*>(LU.untyped_data()),
                                   static_cast<const int64_t*>(ipiv.untyped_data()),
                                   static_cast<const T*>(B.untyped_data()),
                                   static_cast<T*>(X_out->untyped_data()));
    });
}

static ffi::Error BatchedSolveLu(
    cudaStream_t stream, ffi::ScratchAllocator& scratch, ffi::AnyBuffer A, ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out, void* lu, ffi::DataType lu_type,
    int64_t nq, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a,
    int64_t mb_b, int64_t nb_b, int64_t ctx_key)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "batched_solve_lu", &ctx));
    const auto dtype = A.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype || lu_type != dtype)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_solve_lu: A, B, X_out, LU_out must share dtype");
    return dispatch_f64_c128(dtype, "batched_solve_lu", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedSolveLuImpl<T>(nq, n, nrhs, mb_a, nb_a, mb_b, nb_b, stream, scratch, ctx,
                                     static_cast<const T*>(A.untyped_data()),
                                     static_cast<const T*>(B.untyped_data()),
                                     static_cast<T*>(lu),
                                     static_cast<T*>(X_out->untyped_data()));
    });
}

static ffi::Error BatchedSolveLuFactorsDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer A, ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out, ffi::Result<ffi::AnyBuffer> LU_out,
    int64_t nq, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a,
    int64_t mb_b, int64_t nb_b, int64_t ctx_key)
{
    return BatchedSolveLu(stream, scratch, A, B, X_out, LU_out->untyped_data(),
                          LU_out->element_type(), nq, n, nrhs, mb_a, nb_a, mb_b, nb_b, ctx_key);
}

static ffi::Error BatchedSolveLuDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer A, ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out,
    int64_t nq, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a,
    int64_t mb_b, int64_t nb_b, int64_t ctx_key)
{
    return BatchedSolveLu(stream, scratch, A, B, X_out, A.untyped_data(), A.element_type(),
                          nq, n, nrhs, mb_a, nb_a, mb_b, nb_b, ctx_key);
}

static ffi::Error BatchedSolveLuRowMajorDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer A, ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out,
    int64_t nq, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a,
    int64_t mb_b, int64_t nb_b, int64_t ctx_key)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "batched_solve_lu_rm", &ctx));
    const auto dtype = A.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_solve_lu_rm: A, B, X_out must share dtype");
    return dispatch_f64_c128(dtype, "batched_solve_lu_rm", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedSolveLuImpl<T>(nq, n, nrhs, mb_a, nb_a, mb_b, nb_b, stream, scratch, ctx,
                                     static_cast<const T*>(A.untyped_data()),
                                     static_cast<const T*>(B.untyped_data()),
                                     nullptr,
                                     static_cast<T*>(X_out->untyped_data()),
                                     /*row_major=*/true);
    });
}

static ffi::Error BatchedSolveLuRowMajorDonatedDispatch(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer A, ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out, ffi::Result<ffi::AnyBuffer> A_out,
    int64_t nq, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a,
    int64_t mb_b, int64_t nb_b, int64_t ctx_key)
{
    LorraxCusolverMpCtx* ctx = nullptr;
    FFI_RETURN_IF_ERROR(resolve_ctx(ctx_key, "batched_solve_lu_rm_donated", &ctx));
    const auto dtype = A.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype || A_out->element_type() != dtype)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_solve_lu_rm_donated: A, B, X_out, A_out must share dtype");
    if (A_out->size_bytes() != A.size_bytes())
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "batched_solve_lu_rm_donated: A_out must match A size");
    return dispatch_f64_c128(dtype, "batched_solve_lu_rm_donated", [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        return BatchedSolveLuImpl<T>(nq, n, nrhs, mb_a, nb_a, mb_b, nb_b, stream, scratch, ctx,
                                     static_cast<const T*>(A.untyped_data()),
                                     static_cast<const T*>(B.untyped_data()),
                                     static_cast<T*>(A_out->untyped_data()),
                                     static_cast<T*>(X_out->untyped_data()),
                                     /*row_major=*/true);
    });
}

template <typename T>
static int lu_workspace(LorraxCusolverMpCtx* ctx, int64_t n, int64_t nrhs, int64_t mb_a,
                        int64_t nb_a, int64_t mb_b, int64_t nb_b,
                        uint64_t* device_bytes, uint64_t* host_bytes) {
    std::lock_guard<std::mutex> ctx_lock(ctx->ws_mu);
    T* token = reinterpret_cast<T*>(ctx->d_info);
    int64_t* piv = reinterpret_cast<int64_t*>(ctx->d_info);
    LuPlan* plan = nullptr;
    const int64_t B_local_cols = (nrhs + ctx->q - 1) / ctx->q;
    const int64_t blk = B_local_cols / std::max<int64_t>(1, nb_b);
    uint64_t cap = 0;
    int64_t k = 1, rem_k = 0;
    const RhsChunk* chunk = nullptr;
    const RhsChunk* rem_chunk = nullptr;
    if (!lu_plan<T>(ctx, n, nrhs, mb_a, nb_a, mb_b, nb_b, true, true, token, piv, &plan).success()
        || !agree_rhs_cap(ctx, plan_mu, plan->d_agree, plan->agreed_cap_epoch, plan->agreed_cap,
                          n, nrhs, blk, "cusolvermp LU workspace", &cap, /*force_agree=*/true).success()
        || !getrs_chunk<T>(ctx, *plan, n, nrhs, mb_b, nb_b, token, piv, token, cap,
                           &k, &chunk, &rem_k, &rem_chunk).success())
        return -3;
    const int64_t lld_A = (n + ctx->p - 1) / ctx->p;
    const size_t d_ws_s = std::max(chunk->d_ws, rem_chunk ? rem_chunk->d_ws : size_t(0));
    const size_t h_ws_s = std::max(chunk->h_ws, rem_chunk ? rem_chunk->h_ws : size_t(0));
    *device_bytes = uint64_t(plan->d_ws_f + d_ws_s) + uint64_t(lld_A + mb_a) * sizeof(int64_t);
    *host_bytes = uint64_t(plan->h_ws_f + h_ws_s);
    return 0;
}

}  // namespace lorrax_ffi::cusolvermp_batched_solve_lu

namespace lorrax_ffi::cusolvermp {
void rhs_chunk_cap_and_epoch(int64_t n, int64_t nrhs, uint64_t* cap_out, uint64_t* epoch_out) {
    lorrax_ffi::cusolvermp_batched_solve_lu::getrs_cap_and_epoch(n, nrhs, cap_out, epoch_out);
}
}  // namespace lorrax_ffi::cusolvermp

extern "C" int lrx_lu_workspace_bytes(
    int64_t ctx_handle, int64_t n, int64_t nrhs, int64_t mb_a, int64_t nb_a, int64_t mb_b,
    int64_t nb_b, int complex128, uint64_t* device_bytes, uint64_t* host_bytes) {
    if (!device_bytes || !host_bytes || ctx_handle == 0 || n < 1 || nrhs < 1 || mb_a < 1 ||
        nb_a < 1 || mb_b < 1 || nb_b < 1 || (complex128 != 0 && complex128 != 1)) return -1;
    *device_bytes = 0; *host_bytes = 0;
    auto* ctx = reinterpret_cast<lorrax_ffi::cusolvermp::LorraxCusolverMpCtx*>(ctx_handle);
    namespace lu = lorrax_ffi::cusolvermp_batched_solve_lu;
    return complex128
        ? lu::lu_workspace<std::complex<double>>(ctx, n, nrhs, mb_a, nb_a, mb_b, nb_b, device_bytes, host_bytes)
        : lu::lu_workspace<double>(ctx, n, nrhs, mb_a, nb_a, mb_b, nb_b, device_bytes, host_bytes);
}

extern "C" int lrx_lu_getrs_room(int64_t n, int64_t nrhs, int64_t bytes) {
    namespace lu = lorrax_ffi::cusolvermp_batched_solve_lu;
    if (n < 1 || nrhs < 1) return -1;
    std::lock_guard<std::mutex> lock(lu::room_mu);
    if (bytes < 0) lu::posted_rooms.erase({n, nrhs});
    else lu::posted_rooms[{n, nrhs}] = uint64_t(bytes);
    ++lu::room_epoch;
    return 0;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedSolveLuFactorsFfi,
    lorrax_ffi::cusolvermp_batched_solve_lu::BatchedSolveLuFactorsDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")
        .Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")
        .Attr<int64_t>("mb_b").Attr<int64_t>("nb_b")
        .Attr<int64_t>("ctx_key"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedSolveLuFfi,
    lorrax_ffi::cusolvermp_batched_solve_lu::BatchedSolveLuDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")
        .Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")
        .Attr<int64_t>("mb_b").Attr<int64_t>("nb_b")
        .Attr<int64_t>("ctx_key"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedSolveLuRowMajorFfi,
    lorrax_ffi::cusolvermp_batched_solve_lu::BatchedSolveLuRowMajorDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")
        .Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")
        .Attr<int64_t>("mb_b").Attr<int64_t>("nb_b")
        .Attr<int64_t>("ctx_key"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedSolveLuRowMajorDonatedFfi,
    lorrax_ffi::cusolvermp_batched_solve_lu::BatchedSolveLuRowMajorDonatedDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")
        .Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")
        .Attr<int64_t>("mb_b").Attr<int64_t>("nb_b")
        .Attr<int64_t>("ctx_key"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedGetrfFfi,
    lorrax_ffi::cusolvermp_batched_solve_lu::BatchedGetrfDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n")
        .Attr<int64_t>("mb").Attr<int64_t>("nb")
        .Attr<int64_t>("ipiv_len").Attr<int64_t>("ctx_key"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CusolverMpBatchedGetrsFfi,
    lorrax_ffi::cusolvermp_batched_solve_lu::BatchedGetrsDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")
        .Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")
        .Attr<int64_t>("mb_b").Attr<int64_t>("nb_b")
        .Attr<int64_t>("ipiv_len").Attr<int64_t>("ctx_key"));
