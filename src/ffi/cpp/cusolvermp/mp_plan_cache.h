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

// Record ctx->stream completion event after an async host-workspace user (e.g.
// BatchedEighImpl) so ensure_workspace_locked waits before reusing ctx->h_workspace.
// Implemented in context.cc.
cudaError_t mark_host_workspace_async_locked(LorraxCusolverMpCtx* ctx);

// Grid-agreed RHS chunk cap via ncclMin whenever blk > 1 on a multi-rank grid
// and either room_epoch changed, cap was never agreed, or force_agree is set.
inline ::xla::ffi::Error agree_rhs_cap(
    LorraxCusolverMpCtx* ctx, std::mutex& mu, uint64_t* d_agree,
    uint64_t& agreed_cap_epoch, uint64_t& agreed_cap,
    int64_t n, int64_t nrhs, int64_t blk, const char* who, uint64_t* cap_out,
    bool force_agree = false)
{
    uint64_t cap = 0, cap_epoch = 0;
    rhs_chunk_cap_and_epoch(n, nrhs, &cap, &cap_epoch);
    if (blk > 1 && ctx->world_size > 1) {
        bool cap_hit = false;
        if (!force_agree) {
            std::lock_guard<std::mutex> lock(mu);
            if (agreed_cap_epoch != 0 && agreed_cap_epoch == cap_epoch) {
                cap = agreed_cap;
                cap_hit = true;
            }
        }
        if (!cap_hit) {
            if (auto e = agree(ctx, d_agree, &cap, 1, ncclMin, who); !e.success()) return e;
            std::lock_guard<std::mutex> lock(mu);
            agreed_cap = cap;
            agreed_cap_epoch = cap_epoch;
        }
    }
    *cap_out = cap;
    return ::xla::ffi::Error::Success();
}

struct RhsChunk {
    cusolverMpMatrixDescriptor_t descB = nullptr;  // n x (k * nb_b * Py)
    size_t d_ws = 0, h_ws = 0;                     // rank-local queried workspace
};

struct RhsChunkCache {
    std::map<int64_t, RhsChunk> chunks;
    std::map<uint64_t, int64_t> by_cap;            // grid-agreed cap -> grid-agreed k
};

// Bisect k in [1, blk] (arbitrary width, not restricted to exact divisors of blk
// so prime blk such as 47 never collapses to k = 1) locally to pick each rank's
// widest chunk fitting `cap`, perform ONE ncclMin agreement across the grid, and
// also cache the trailing remainder chunk `rem_k = blk % chosen` when non-zero.
template <typename QueryFn>
inline ::xla::ffi::Error select_rhs_chunk(
    LorraxCusolverMpCtx* ctx, std::mutex& mu, RhsChunkCache& cache,
    uint64_t* d_agree, cudaDataType dtype, int64_t n, int64_t nrhs,
    int64_t mb_b, int64_t nb_b, uint64_t cap, const char* who,
    const char* query_name, const char* nvtx_tag, QueryFn&& query_ws,
    int64_t* k_out, const RhsChunk** out,
    int64_t* rem_k_out = nullptr, const RhsChunk** rem_out = nullptr)
{
    const int Py = ctx->q;
    const int64_t lld = (n + ctx->p - 1) / ctx->p;
    const int64_t local = (nrhs + Py - 1) / Py;
    if (nb_b < 1) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument,
                                 std::string(who) + ": nb_b must be >= 1");
    }
    const int64_t blk = local / nb_b;
    if (blk < 1 || local % nb_b) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInvalidArgument,
                                 std::string(who) + ": nb_b must divide the local RHS columns");
    }
    std::lock_guard<std::mutex> lock(mu);
    auto set_outputs = [&](int64_t chosen) {
        *k_out = chosen;
        *out = &cache.chunks.at(chosen);
        const int64_t rk = blk % chosen;
        if (rem_k_out) *rem_k_out = rk;
        if (rem_out) *rem_out = rk > 0 ? &cache.chunks.at(rk) : nullptr;
    };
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
    if (auto it = cache.by_cap.find(cap); it != cache.by_cap.end()) {
        const int64_t chosen = it->second;
        const int64_t rk = blk % chosen;
        if (rk > 0 && !cache.chunks.count(rk)) {
            if (auto e = query_local(rk); !e.success()) return e;
        }
        set_outputs(chosen);
        return ::xla::ffi::Error::Success();
    }
    // Check full width k = blk first (1 query on the fits-in-one-shot path);
    // otherwise bisect [1, blk - 1] for the widest chunk fitting `cap`.
    // Never return early before collective agreement when world_size > 1, or
    // one failing rank would leave peers hanging indefinitely in ncclAllReduce.
    int64_t chosen = blk;
    ::xla::ffi::Error local_err = query_local(blk);
    if (local_err.success() && blk > 1 && cache.chunks[blk].d_ws > cap) {
        int64_t lo = 1, hi = blk;
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo) / 2;
            local_err = query_local(mid);
            if (!local_err.success()) break;
            (cache.chunks[mid].d_ws <= cap ? lo : hi) = mid;
        }
        if (local_err.success()) {
            local_err = query_local(lo);
        }
        if (local_err.success()) {
            chosen = lo;
        }
    }
    if (ctx->world_size > 1) {
        // Use sentinel 0 on local error so ncclMin across uint64_t always
        // propagates any rank's failure to every peer without hanging.
        uint64_t k_agreed = local_err.success() ? static_cast<uint64_t>(chosen) : uint64_t(0);
        if (auto e = agree(ctx, d_agree, &k_agreed, 1, ncclMin, who); !e.success()) return e;
        if (!local_err.success()) return local_err;
        if (k_agreed == 0) {
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                     std::string(who) + ": peer rank failed during " +
                                     query_name + " chunk selection");
        }
        chosen = static_cast<int64_t>(k_agreed);
        if (chosen < 1) chosen = 1;
        if (chosen > blk) chosen = blk;
        ::xla::ffi::Error post_err = query_local(chosen);
        const int64_t rk = blk % chosen;
        if (post_err.success() && rk > 0) {
            post_err = query_local(rk);
        }
        uint64_t post_ok = post_err.success() ? uint64_t(1) : uint64_t(0);
        if (auto e = agree(ctx, d_agree, &post_ok, 1, ncclMin, who); !e.success()) return e;
        if (!post_err.success()) return post_err;
        if (post_ok == 0) {
            return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                     std::string(who) + ": peer rank failed during " +
                                     query_name + " agreed chunk setup");
        }
    } else {
        if (!local_err.success()) return local_err;
        const int64_t rk = blk % chosen;
        if (rk > 0) {
            if (auto e = query_local(rk); !e.success()) return e;
        }
    }
    cache.by_cap[cap] = chosen;
    set_outputs(chosen);
    return ::xla::ffi::Error::Success();
}

}  // namespace lorrax_ffi::cusolvermp
