#include "../common/ctx_registry.h"
#include "xla/ffi/api/ffi.h"
#include <climits>
#include <complex>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <mutex>
#include <nccl.h>
#include <string>

#include "../cusolvermp/ctx.h"
namespace ffi = xla::ffi;
namespace lorrax_ffi::active_subspace {
using B = ffi::BufferR2<ffi::C128>;
using C = ffi::BufferR1<ffi::C128>;
using I = ffi::BufferR1<ffi::S32>;
using R = ffi::Result<B>;
using CR = ffi::Result<C>;
using IR = ffi::Result<I>;
using Scratch = ffi::BufferR1<ffi::U8>;
using ScratchResult = ffi::Result<Scratch>;
using lorrax_ffi::cusolvermp::LorraxCusolverMpCtx;
#define CUDA(call)                                                             \
  do {                                                                         \
    auto rc = (call);                                                          \
    if (rc != cudaSuccess)                                                     \
      return ffi::Error::Internal(cudaGetErrorString(rc));                     \
  } while (0)
#define BLAS(call)                                                             \
  do {                                                                         \
    auto rc = (call);                                                          \
    if (rc != CUBLAS_STATUS_SUCCESS)                                           \
      return ffi::Error::Internal("cublas " + std::to_string(rc));             \
  } while (0)
#define NCCL(call)                                                             \
  do {                                                                         \
    auto rc = (call);                                                          \
    if (rc != ncclSuccess)                                                     \
      return ffi::Error::Internal(std::string("nccl ") +                      \
                                  ncclGetErrorString(rc));                     \
  } while (0)
struct BlasHandle {
  cublasHandle_t h = nullptr;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  BlasHandle() { status = cublasCreate(&h); }
  // Intentionally do not call cublasDestroy in a thread_local destructor:
  // at process exit the CUDA driver may already be torn down, causing a crash
  // during TLS teardown.
  ~BlasHandle() = default;
};
static ffi::Error get_handle(cublasHandle_t *out) {
  thread_local BlasHandle state;
  if (state.status != CUBLAS_STATUS_SUCCESS || state.h == nullptr)
    return ffi::Error::Internal("cublasCreate failed: status " +
                                std::to_string(static_cast<int>(state.status)));
  *out = state.h;
  return ffi::Error::Success();
}
static cuDoubleComplex *ptr(B a) {
  return reinterpret_cast<cuDoubleComplex *>(a.typed_data());
}
static cuDoubleComplex *ptr(R a) {
  return reinterpret_cast<cuDoubleComplex *>(a->typed_data());
}
static cuDoubleComplex *ptr(CR a) {
  return reinterpret_cast<cuDoubleComplex *>(a->typed_data());
}

// A cuSolverMp context owns a private stream and pooled events.  Once armed,
// this guard makes XLA wait for that stream even when a later library call
// returns an error, so XLA-owned scratch cannot be recycled while native work
// is still using it.
class ContextStreamJoin {
public:
  ContextStreamJoin(cudaStream_t xla_stream, LorraxCusolverMpCtx *ctx)
      : xla_stream_(xla_stream), ctx_(ctx) {}

  ffi::Error start() {
    CUDA(cudaEventRecord(ctx_->active_subspace_ev_xla_in, xla_stream_));
    CUDA(cudaStreamWaitEvent(ctx_->stream,
                             ctx_->active_subspace_ev_xla_in, 0));
    armed_ = true;
    return ffi::Error::Success();
  }

  ffi::Error finish() {
    CUDA(cudaEventRecord(ctx_->active_subspace_ev_ctx_out, ctx_->stream));
    CUDA(cudaStreamWaitEvent(xla_stream_,
                             ctx_->active_subspace_ev_ctx_out, 0));
    armed_ = false;
    return ffi::Error::Success();
  }

  ~ContextStreamJoin() {
    if (armed_) {
      // Error recovery is best effort: destructors cannot return an FFI
      // error, but retaining the dependency is safer than letting XLA reuse
      // result scratch while already-enqueued context work is in flight.
      if (cudaEventRecord(ctx_->active_subspace_ev_ctx_out,
                          ctx_->stream) == cudaSuccess)
        (void)cudaStreamWaitEvent(xla_stream_,
                                  ctx_->active_subspace_ev_ctx_out, 0);
    }
  }

private:
  cudaStream_t xla_stream_;
  LorraxCusolverMpCtx *ctx_;
  bool armed_ = false;
};
// Local active-subspace handlers (project/reconstruct/ortho/subtract/gram/store)
// live in active_devsize.cc (device-side descriptors, zero host sync); this TU
// retains only the NCCL-coupled distributed_orthogonalize handler.

// Two-pass classical Gram-Schmidt for a vector block distributed over every
// process.  V and P remain process-local; only the count-by-block overlap
// coefficients cross the all-process NCCL communicator.  A fixed-size range
// exchange precedes the variable-size reductions so one disagreeing rank is
// rejected by every peer before any peer can enter a different collective.
static ffi::Error distributed_orthogonalize(
    cudaStream_t xla_stream, B v, B p, I range, R out, CR coefficients,
    IR gathered_ranges, ScratchResult scratch, int64_t ctx_key) {
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "cusolvermp");
  if (!ctx_handle)
    return ffi::Error::InvalidArgument(
        "distributed orthogonalize context is null");
  auto *ctx = reinterpret_cast<LorraxCusolverMpCtx *>(ctx_handle);
  if (!ctx->nccl_comm || !ctx->stream ||
      !ctx->active_subspace_ev_xla_in ||
      !ctx->active_subspace_ev_ctx_out || ctx->world_size < 1 || ctx->rank < 0 ||
      ctx->rank >= ctx->world_size || ctx->world_size > INT_MAX / 2)
    return ffi::Error::InvalidArgument(
        "distributed orthogonalize context geometry");
  if (range.dimensions()[0] != 2 || v.dimensions()[0] < 1 ||
      v.dimensions()[0] > INT_MAX || v.dimensions()[1] < 1 ||
      v.dimensions()[1] > INT_MAX || p.dimensions()[0] < 1 ||
      p.dimensions()[0] > INT_MAX)
    return ffi::Error::InvalidArgument(
        "distributed orthogonalize descriptor/dimension overflow");

  const int64_t cap = v.dimensions()[0], d = v.dimensions()[1];
  const int64_t b = p.dimensions()[0];
  if (p.dimensions()[1] != d || out->dimensions()[0] != b ||
      out->dimensions()[1] != d ||
      coefficients->dimensions()[0] != cap * b ||
      gathered_ranges->dimensions()[0] != int64_t(2) * ctx->world_size)
    return ffi::Error::InvalidArgument(
        "distributed orthogonalize buffer geometry");
  // XLA gives every rank the same static descriptor geometry.  Serialize
  // this context's stream/NCCL/active-subspace submissions locally with the
  // same lock hierarchy as cusolvermp/context.cc (ws_mu before
  // active_subspace_mutex); the fixed-size first collective then makes the
  // dynamic range agreement explicit globally.
  std::scoped_lock lock(ctx->ws_mu, ctx->active_subspace_mutex);
  auto &host_ranges = ctx->active_subspace_host_ranges;
  if (host_ranges.size() != static_cast<size_t>(2) *
                                static_cast<size_t>(ctx->world_size))
    return ffi::Error::InvalidArgument(
        "distributed orthogonalize host range buffer geometry");
  ContextStreamJoin streams(xla_stream, ctx);
  auto error = streams.start();
  if (!error.success())
    return error;
  if (out->typed_data() != p.typed_data()) {
    CUDA(cudaMemcpyAsync(out->typed_data(), p.typed_data(), p.size_bytes(),
                         cudaMemcpyDeviceToDevice, ctx->stream));
  }
  NCCL(ncclAllGather(range.typed_data(), gathered_ranges->typed_data(), 2,
                     ncclInt32, ctx->nccl_comm, ctx->stream));
  CUDA(cudaMemcpyAsync(host_ranges.data(), gathered_ranges->typed_data(),
                       host_ranges.size() * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, ctx->stream));
  CUDA(cudaStreamSynchronize(ctx->stream));

  const int64_t start = host_ranges[0], count = host_ranges[1];
  for (int rank = 1; rank < ctx->world_size; ++rank) {
    if (host_ranges[2 * rank] != start ||
        host_ranges[2 * rank + 1] != count)
      return ffi::Error::InvalidArgument(
          "distributed orthogonalize range differs across ranks");
  }
  if (start < 0 || count < 0 || start + count > cap)
    return ffi::Error::InvalidArgument(
        "distributed orthogonalize range outside capacity");
  if (!count)
    return streams.finish();

  cublasHandle_t h = nullptr;
  if (auto herr = get_handle(&h); !herr.success())
    return herr;
  BLAS(cublasSetStream(h, ctx->stream));
  BLAS(cublasSetWorkspace(h, scratch->typed_data(), scratch->dimensions()[0]));
  struct WorkspaceDetachGuard {
    cublasHandle_t handle = nullptr;
    ~WorkspaceDetachGuard() {
      if (handle != nullptr)
        (void)cublasSetWorkspace(handle, nullptr, 0);
    }
  } ws_detach{h};
  const cuDoubleComplex one{1, 0}, zero{0, 0}, minus{-1, 0};
  auto *c = ptr(coefficients);
  const size_t coefficient_count = static_cast<size_t>(count * b);
  for (int pass = 0; pass < 2; ++pass) {
    BLAS(cublasZgemm(h, CUBLAS_OP_C, CUBLAS_OP_N,
                     static_cast<int>(count), static_cast<int>(b),
                     static_cast<int>(d), &one,
                     ptr(v) + start * d, static_cast<int>(d), ptr(out),
                     static_cast<int>(d), &zero, c,
                     static_cast<int>(count)));
    NCCL(ncclAllReduce(c, c, 2 * coefficient_count, ncclDouble, ncclSum,
                       ctx->nccl_comm, ctx->stream));
    BLAS(cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                     static_cast<int>(d), static_cast<int>(b),
                     static_cast<int>(count), &minus,
                     ptr(v) + start * d, static_cast<int>(d), c,
                     static_cast<int>(count), &one, ptr(out),
                     static_cast<int>(d)));
  }
  return streams.finish();
}

} // namespace lorrax_ffi::active_subspace
using namespace lorrax_ffi::active_subspace;

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ActiveSubspaceDistributedOrthoFfi, distributed_orthogonalize,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<B>()
        .Arg<B>()
        .Arg<I>()
        .Ret<B>()
        .Ret<C>()
        .Ret<I>()
        .Ret<Scratch>()
        .Attr<int64_t>("ctx_key"));
