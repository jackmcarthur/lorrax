// info.h — cuSOLVERMp device info reset, single-slot read, and grid-agreed
// multi-slot read (dual-sign ncclMax so both positive pivot/convergence errors
// and negative invalid-argument errors abort all ranks alike without deadlock).
#pragma once

#include <climits>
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
    LORRAX_GPU_CHECK(cudaMemsetAsync(ctx->d_info, 0, 2 * sizeof(int), ctx->stream));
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
    else os << "argument " << -(static_cast<int64_t>(info)) << " is invalid";
    os << "; the result is not returned";
    return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal, os.str());
}

inline int resolve_agreed_info(int local, int max_pos, int max_neg) {
    if (local != 0) return local;
    if (max_pos > 0) return max_pos;
    if (max_neg > 0) return -max_neg;
    return 0;
}

inline ::xla::ffi::Error read_info(LorraxCusolverMpCtx* ctx, const char* routine,
                                   const char* positive, int64_t n, int64_t mb,
                                   int64_t q = -1) {
    // Agree both positive (info > 0) and negative (info < 0) failures across the grid
    // in ONE ncclAllReduce(ncclMax) over {local, -local} (ctx->d_info holds 2 ints).
    int local = 0;
    LORRAX_GPU_CHECK(cudaMemcpyAsync(&local, ctx->d_info, sizeof(int),
                                     cudaMemcpyDeviceToHost, ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    int buf[2] = {local, local == INT_MIN ? INT_MAX : -local};
    LORRAX_GPU_CHECK(cudaMemcpyAsync(ctx->d_info, buf, 2 * sizeof(int),
                                     cudaMemcpyHostToDevice, ctx->stream));
    if (ncclAllReduce(ctx->d_info, ctx->d_info, 2, ncclInt, ncclMax,
                      ctx->nccl_comm, ctx->stream) != ncclSuccess) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 std::string(routine) + ": ncclAllReduce(info) failed");
    }
    LORRAX_GPU_CHECK(cudaMemcpyAsync(buf, ctx->d_info, 2 * sizeof(int),
                                     cudaMemcpyDeviceToHost, ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    const int info = resolve_agreed_info(local, buf[0], buf[1]);
    if (info == 0) return ::xla::ffi::Error::Success();
    return info_error(ctx, routine, positive, info, n, mb, q);
}

// Reduce n_slots per-call device infos across the grid in ONE ncclAllReduce(ncclMax)
// over {local[i], -local[i]} stored in the 2*n_slots d_infos buffer so any rank with
// info < 0 OR info > 0 forces every rank to agree on failure (zero collective deadlock).
inline ::xla::ffi::Error read_infos_agreed(LorraxCusolverMpCtx* ctx, int* d_infos,
                                           int64_t n_slots, const char* who,
                                           std::vector<int>* out) {
    out->assign(static_cast<size_t>(n_slots), 0);
    if (n_slots <= 0) return ::xla::ffi::Error::Success();
    const size_t n = static_cast<size_t>(n_slots);
    std::vector<int> local(n, 0);
    LORRAX_GPU_CHECK(cudaMemcpyAsync(local.data(), d_infos, n * sizeof(int),
                                     cudaMemcpyDeviceToHost, ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    std::vector<int> buf(2 * n, 0);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = local[i];
        buf[n + i] = local[i] == INT_MIN ? INT_MAX : -local[i];
    }
    LORRAX_GPU_CHECK(cudaMemcpyAsync(d_infos, buf.data(), 2 * n * sizeof(int),
                                     cudaMemcpyHostToDevice, ctx->stream));
    if (ncclAllReduce(d_infos, d_infos, 2 * n, ncclInt, ncclMax,
                      ctx->nccl_comm, ctx->stream) != ncclSuccess) {
        return ::xla::ffi::Error(::xla::ffi::ErrorCode::kInternal,
                                 std::string(who) + ": ncclAllReduce(infos) failed");
    }
    LORRAX_GPU_CHECK(cudaMemcpyAsync(buf.data(), d_infos, 2 * n * sizeof(int),
                                     cudaMemcpyDeviceToHost, ctx->stream));
    LORRAX_GPU_CHECK(cudaStreamSynchronize(ctx->stream));
    for (size_t i = 0; i < n; ++i) {
        (*out)[i] = resolve_agreed_info(local[i], buf[i], buf[n + i]);
    }
    return ::xla::ffi::Error::Success();
}

}  // namespace lorrax_ffi::cusolvermp
