// info.h — cuSOLVERMp device info reset, single-slot read, and grid-agreed
// multi-slot read (ncclMax so rank-local pivot failures abort all ranks alike).
#pragma once

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <nccl.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "ctx.h"

namespace lorrax_ffi::cusolvermp {

inline ::xla::ffi::Error reset_info(LorraxCusolverMpCtx* ctx) {
    LORRAX_GPU_CHECK(cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream));
    return ::xla::ffi::Error::Success();
}

inline ::xla::ffi::Error reset_infos(LorraxCusolverMpCtx* ctx, int* d_infos, int64_t n_slots) {
    if (n_slots > 0) {
        LORRAX_GPU_CHECK(cudaMemsetAsync(
            d_infos, 0, static_cast<size_t>(n_slots) * sizeof(int), ctx->stream));
    }
    return ::xla::ffi::Error::Success();
}

inline ::xla::ffi::Error info_error(LorraxCusolverMpCtx* ctx, const char* routine,
                                    const char* positive, int info, int64_t n, int64_t mb,
                                    int64_t q = -1) {
    std::ostringstream os;
    os << routine << " returned info=" << info << " (n=" << n << ", block=" << mb;
    if (q >= 0) os << ", q=" << q;
    os << ", rank " << ctx->rank << "): ";
    if (info > 0) os << positive << " at index " << info;
    else os << "argument " << -info << " is invalid";
    os << "; the result is not returned";
    return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal, os.str());
}

inline ::xla::ffi::Error read_info(LorraxCusolverMpCtx* ctx, const char* routine,
                                   const char* positive, int64_t n, int64_t mb,
                                   int64_t q = -1) {
    // Agree across the grid via ncclAllReduce(ncclMax) so a single-rank failure
    // never deadlocks peer ranks entering the next collective.
    if (ncclAllReduce(ctx->d_info, ctx->d_info + 1, 1, ncclInt, ncclMax,
                      ctx->nccl_comm, ctx->stream) != ncclSuccess) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 std::string(routine) + ": ncclAllReduce(info) failed");
    }
    int both[2] = {0, 0};
    LORRAX_GPU_CHECK(cudaMemcpyAsync(both, ctx->d_info, 2 * sizeof(int),
                                     cudaMemcpyDeviceToHost, ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    const int info = both[0] != 0 ? both[0] : both[1];
    if (info == 0) return ::xla::ffi::Error::Success();
    return info_error(ctx, routine, positive, info, n, mb, q);
}

// Reduce n_slots per-call device infos across the grid with ncclMax into
// d_infos[n_slots..2*n_slots) and read both halves in one D2H + sync.
// Prefers local nonzero (which may be negative) over positive remote max.
inline ::xla::ffi::Error read_infos_agreed(LorraxCusolverMpCtx* ctx, int* d_infos,
                                           int64_t n_slots, const char* who,
                                           std::vector<int>* out) {
    out->assign(static_cast<size_t>(n_slots), 0);
    if (n_slots <= 0) return ::xla::ffi::Error::Success();
    int* d_max = d_infos + n_slots;
    if (ncclAllReduce(d_infos, d_max, static_cast<size_t>(n_slots), ncclInt, ncclMax,
                      ctx->nccl_comm, ctx->stream) != ncclSuccess) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 std::string(who) + ": ncclAllReduce(infos) failed");
    }
    std::vector<int> both(static_cast<size_t>(2 * n_slots), 0);
    LORRAX_GPU_CHECK(cudaMemcpyAsync(both.data(), d_infos,
                                     static_cast<size_t>(2 * n_slots) * sizeof(int),
                                     cudaMemcpyDeviceToHost, ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    for (int64_t i = 0; i < n_slots; ++i) {
        (*out)[static_cast<size_t>(i)] =
            both[static_cast<size_t>(i)] != 0 ? both[static_cast<size_t>(i)]
                                              : both[static_cast<size_t>(n_slots + i)];
    }
    return ::xla::ffi::Error::Success();
}

}  // namespace lorrax_ffi::cusolvermp
