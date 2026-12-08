// Process-lifetime cuSOLVERMp plan cache, block-cyclic relabeling rules,
// collective scalar agreement, and chunked RHS descriptor selection.
//
// cuSOLVERMp 0.9.1 bufferSize queries create internal cuBLASMp/NCCL subgrids;
// caching descriptors and sizes per shape avoids per-call communicator creation.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <nccl.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "ctx.h"

namespace lorrax_ffi::cusolvermp {

struct MpPlan {
    cusolverMpMatrixDescriptor_t desc[2] = {nullptr, nullptr};
    size_t d_ws = 0, h_ws = 0;
    bool built = false;
};

// [0] MpSite, [1] ctx pointer, [2] cudaDataType, then shape fields.
using MpPlanKey = std::array<int64_t, 11>;
enum MpSite : int64_t { kMpEigh = 1, kMpPotrf = 2, kMpPotrs = 3 };

inline std::mutex& mp_plan_mu() {
    static std::mutex mu;
    return mu;
}

inline std::map<MpPlanKey, MpPlan>& mp_plans() {
    static std::map<MpPlanKey, MpPlan> plans;  // node-based: addresses stay stable
    return plans;
}

inline void purge_mp_plans_for_ctx(LorraxCusolverMpCtx* ctx) {
    const int64_t ctx_id = reinterpret_cast<int64_t>(ctx);
    std::lock_guard<std::mutex> lock(mp_plan_mu());
    auto& plans = mp_plans();
    for (auto it = plans.begin(); it != plans.end(); ) {
        if (it->first[1] == ctx_id) {
            for (auto& d : it->second.desc) {
                if (d) { cusolverMpDestroyMatrixDesc(d); d = nullptr; }
            }
            it = plans.erase(it);
        } else {
            ++it;
        }
    }
}

inline int mp_plan(const MpPlanKey& key, const MpPlan** out,
                   const std::function<int(MpPlan&)>& build) {
    static std::once_flag reg_flag;
    std::call_once(reg_flag, [] { register_ctx_cleanup_hook(&purge_mp_plans_for_ctx); });
    std::lock_guard<std::mutex> lock(mp_plan_mu());
    MpPlan& p = mp_plans()[key];
    if (!p.built) {
        if (const int rc = build(p)) {
            for (auto& d : p.desc)
                if (d) { cusolverMpDestroyMatrixDesc(d); d = nullptr; }
            p.d_ws = p.h_ws = 0;
            return rc;
        }
        p.built = true;
    }
    *out = &p;
    return 0;
}

// Block-cyclic relabeling constants & predicates shared by potrf and potrs so
// Pi cancels identically in X = A^{-1} B with zero data movement.
inline constexpr int64_t kPotrfBlockMax = 256;
inline constexpr int64_t kPotrfBlockMin = 32;
inline constexpr int64_t kPotrfForceRelabelAbove = 2048;
inline constexpr size_t  kRhsChunkDefaultCap = size_t(2) << 30;

inline int64_t relabel_block(int64_t local) {
    if (local <= kPotrfBlockMax) return local;
    int64_t best = 1;
    for (int64_t b = kPotrfBlockMax; b >= 1; --b) {
        if (local % b == 0) { best = b; break; }
    }
    return (best >= kPotrfBlockMin || local > kPotrfForceRelabelAbove) ? best : local;
}

inline bool should_relabel_square(int64_t n, int64_t mb, int64_t nb, int Px, int Py) {
    if (Px != Py || Px <= 1 || n % Px != 0) return false;
    const int64_t local = n / Px;
    return mb == local && nb == local && local > kPotrfBlockMax;
}

// Collective uint64 reduction (ncclMax or ncclMin) across the grid via device words d.
inline ::xla::ffi::Error agree(LorraxCusolverMpCtx* ctx, uint64_t* d, uint64_t* v,
                               size_t count, ncclRedOp_t op, const char* who) {
    LORRAX_GPU_CHECK(cudaMemcpyAsync(d, v, count * sizeof(uint64_t),
                                     cudaMemcpyHostToDevice, ctx->stream));
    if (ncclAllReduce(d, d, count, ncclUint64, op, ctx->nccl_comm, ctx->stream) != ncclSuccess) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 std::string(who) + ": ncclAllReduce (agree) failed");
    }
    LORRAX_GPU_CHECK(cudaMemcpyAsync(v, d, count * sizeof(uint64_t),
                                     cudaMemcpyDeviceToHost, ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    return ::xla::ffi::Error::Success();
}

// Shared posted-room query implemented in batched_solve_lu_ffi.cc (backed by lrx_lu_getrs_room).
void rhs_chunk_cap_and_epoch(int64_t n, int64_t nrhs, uint64_t* cap_out, uint64_t* epoch_out);

struct RhsChunk {
    cusolverMpMatrixDescriptor_t descB = nullptr;  // n x (k * nb_b * Py)
    size_t d_ws = 0, h_ws = 0;                     // rank-local queried workspace
};

struct RhsChunkCache {
    std::map<int64_t, RhsChunk> chunks;
    std::map<uint64_t, int64_t> by_cap;            // grid-agreed cap -> grid-agreed k
};

// Bisect divisors k of local RHS column blocks locally to pick each rank's
// widest chunk fitting `cap`, then perform ONE ncclMin agreement across the
// grid (zero collective syncs on warm hits or single-divisor shapes).
template <typename QueryFn>
inline ::xla::ffi::Error select_rhs_chunk(
    LorraxCusolverMpCtx* ctx, std::mutex& mu, RhsChunkCache& cache,
    uint64_t* d_agree, cudaDataType dtype, int64_t n, int64_t nrhs,
    int64_t mb_b, int64_t nb_b, uint64_t cap, const char* who,
    const char* query_name, const char* nvtx_tag, QueryFn&& query_ws,
    int64_t* k_out, const RhsChunk** out)
{
    const int Py = ctx->q;
    const int64_t lld = (n + ctx->p - 1) / ctx->p;
    const int64_t local = (nrhs + Py - 1) / Py, blk = local / nb_b;
    if (blk < 1 || local % nb_b) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument,
                                 std::string(who) + ": nb_b must divide the local RHS columns");
    }
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = cache.by_cap.find(cap); it != cache.by_cap.end()) {
        *k_out = it->second;
        *out = &cache.chunks.at(it->second);
        return ::xla::ffi::Error::Success();
    }
    auto query_local = [&](int64_t k) -> ::xla::ffi::Error {
        if (cache.chunks.count(k)) return ::xla::ffi::Error::Success();
        if (nvtx_tag) nvtxRangePushA(nvtx_tag);
        cusolverMpMatrixDescriptor_t dB = nullptr;
        cusolverStatus_t st = cusolverMpCreateMatrixDesc(
            &dB, ctx->grid, dtype, n, k * nb_b * Py, mb_b, nb_b, 0, 0, lld);
        if (st != CUSOLVER_STATUS_SUCCESS) {
            if (nvtx_tag) nvtxRangePop();
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                     "cusolverMpCreateMatrixDesc(B chunk)");
        }
        size_t d = 0, h = 0;
        st = query_ws(k * nb_b * Py, dB, &d, &h);
        if (nvtx_tag) nvtxRangePop();
        if (st != CUSOLVER_STATUS_SUCCESS) {
            cusolverMpDestroyMatrixDesc(dB);
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                     std::string(query_name) + " failed: status=" +
                                     std::to_string(int(st)));
        }
        cache.chunks[k] = RhsChunk{dB, d, h};
        return ::xla::ffi::Error::Success();
    };
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= blk; ++k)
        if (blk % k == 0) ks.push_back(k);
    size_t lo = 0, hi = ks.size();
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (auto e = query_local(ks[mid]); !e.success()) return e;
        (cache.chunks[ks[mid]].d_ws <= cap ? lo : hi) = mid;
    }
    if (auto e = query_local(ks[lo]); !e.success()) return e;
    int64_t chosen = ks[lo];
    if (ks.size() > 1 && ctx->world_size > 1) {
        uint64_t k_agreed = static_cast<uint64_t>(chosen);
        if (auto e = agree(ctx, d_agree, &k_agreed, 1, ncclMin, who); !e.success()) return e;
        chosen = static_cast<int64_t>(k_agreed);
        if (auto e = query_local(chosen); !e.success()) return e;
    }
    cache.by_cap[cap] = chosen;
    *k_out = chosen;
    *out = &cache.chunks.at(chosen);
    return ::xla::ffi::Error::Success();
}

}  // namespace lorrax_ffi::cusolvermp
