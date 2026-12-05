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

inline int mp_plan(const MpPlanKey& key, const MpPlan** out,
                   const std::function<int(MpPlan&)>& build) {
    static std::mutex mu;
    static std::map<MpPlanKey, MpPlan> plans;  // node-based: addresses stay stable
    std::lock_guard<std::mutex> lock(mu);
    MpPlan& p = plans[key];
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

struct RhsChunk {
    cusolverMpMatrixDescriptor_t descB = nullptr;  // n x (k * nb_b * Py)
    size_t d_ws = 0, h_ws = 0;                     // max across ranks
};

// Bisect divisors k of local RHS column blocks to pick the widest chunk whose
// grid-agreed device workspace fits `cap`.  Shared by getrs and potrs.
template <typename QueryFn>
inline ::xla::ffi::Error select_rhs_chunk(
    LorraxCusolverMpCtx* ctx, std::mutex& mu, std::map<int64_t, RhsChunk>& chunks,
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
    auto size = [&](int64_t k) -> ::xla::ffi::Error {
        if (chunks.count(k)) return ::xla::ffi::Error::Success();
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
        uint64_t ws[2] = {d, h};
        ::xla::ffi::Error e = st == CUSOLVER_STATUS_SUCCESS
            ? agree(ctx, d_agree, ws, 2, ncclMax, who)
            : ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                std::string(query_name) + " failed: status=" +
                                std::to_string(int(st)));
        if (nvtx_tag) nvtxRangePop();
        if (!e.success()) { cusolverMpDestroyMatrixDesc(dB); return e; }
        chunks[k] = RhsChunk{dB, size_t(ws[0]), size_t(ws[1])};
        return ::xla::ffi::Error::Success();
    };
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= blk; ++k)
        if (blk % k == 0) ks.push_back(k);
    size_t lo = 0, hi = ks.size();
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (auto e = size(ks[mid]); !e.success()) return e;
        (chunks[ks[mid]].d_ws <= cap ? lo : hi) = mid;
    }
    if (auto e = size(ks[lo]); !e.success()) return e;
    *k_out = ks[lo];
    *out = &chunks[ks[lo]];
    return ::xla::ffi::Error::Success();
}

}  // namespace lorrax_ffi::cusolvermp
