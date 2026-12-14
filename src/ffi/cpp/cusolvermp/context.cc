// context.cc — NCCL + cuSOLVERMp / cuBLASMp context construction and teardown.
// Requires released cuSOLVERMp >= 0.9.1 (NCCL-native; legacy CAL shim removed).

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <cublasmp.h>
#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <nccl.h>

#include "ctx.h"

namespace lorrax_ffi::cusolvermp {

static std::mutex live_ctx_mu;
static std::set<LorraxCusolverMpCtx*> live_ctxs;
static std::mutex cleanup_hooks_mu;
static std::vector<CtxCleanupFn> cleanup_hooks;

struct HostWsSync {
    cudaEvent_t ready_ev = nullptr;
    bool pending = false;
};
static std::mutex h_ws_sync_mu;
static std::map<LorraxCusolverMpCtx*, HostWsSync> h_ws_syncs;

cudaError_t mark_host_workspace_async_locked(LorraxCusolverMpCtx* ctx) {
    if (ctx == nullptr || ctx->stream == nullptr) return cudaSuccess;
    std::lock_guard<std::mutex> lock(h_ws_sync_mu);
    auto it = h_ws_syncs.find(ctx);
    if (it == h_ws_syncs.end() || it->second.ready_ev == nullptr) return cudaSuccess;
    cudaError_t st = cudaEventRecord(it->second.ready_ev, ctx->stream);
    if (st == cudaSuccess) it->second.pending = true;
    return st;
}

void register_ctx_cleanup_hook(CtxCleanupFn fn) {
    if (fn == nullptr) return;
    std::lock_guard<std::mutex> lock(cleanup_hooks_mu);
    for (CtxCleanupFn existing : cleanup_hooks) {
        if (existing == fn) return;
    }
    cleanup_hooks.push_back(fn);
}

static void throw_if_cuda(cudaError_t st, const char* what) {
    if (st == cudaSuccess) return;
    std::ostringstream os;
    os << what << ": " << cudaGetErrorName(st) << " (" << cudaGetErrorString(st) << ")";
    throw std::runtime_error(os.str());
}
static void throw_if_nccl(ncclResult_t st, const char* what) {
    if (st == ncclSuccess) return;
    throw std::runtime_error(std::string(what) + ": nccl=" + ncclGetErrorString(st));
}
static void throw_if_cusolver(cusolverStatus_t st, const char* what) {
    if (st == CUSOLVER_STATUS_SUCCESS) return;
    throw std::runtime_error(std::string(what) + ": cusolver status=" + std::to_string(int(st)));
}
static void throw_if_cublasmp(cublasMpStatus_t st, const char* what) {
    if (st == CUBLASMP_STATUS_SUCCESS) return;
    throw std::runtime_error(std::string(what) + ": cublasmp status=" + std::to_string(int(st)));
}

int64_t create_context(int rank, int world_size,
                       uintptr_t nccl_unique_id_addr,
                       int nccl_unique_id_nbytes,
                       int p, int q,
                       bool grid_layout_col_major)
{
    if (p <= 0 || q <= 0 || world_size <= 0 || rank < 0 || rank >= world_size ||
        static_cast<int64_t>(p) * static_cast<int64_t>(q) != static_cast<int64_t>(world_size)) {
        std::ostringstream os;
        os << "create_cusolvermp_context: invalid grid/rank geometry (rank=" << rank
           << ", world_size=" << world_size << ", p=" << p << ", q=" << q << ")";
        throw std::runtime_error(os.str());
    }
    if (nccl_unique_id_addr == 0 ||
        nccl_unique_id_nbytes != static_cast<int>(sizeof(ncclUniqueId))) {
        std::ostringstream os;
        os << "create_cusolvermp_context: nccl_unique_id_nbytes ("
           << nccl_unique_id_nbytes << ") != sizeof(ncclUniqueId) ("
           << sizeof(ncclUniqueId) << ")";
        throw std::runtime_error(os.str());
    }

    auto* ctx = new LorraxCusolverMpCtx{};
    struct CreateGuard {
        LorraxCusolverMpCtx* ctx = nullptr;
        cudaEvent_t h_ws_ready_ev = nullptr;
        bool h_ws_registered = false;
        bool committed = false;
        ~CreateGuard() {
            if (committed || ctx == nullptr) return;
            if (h_ws_registered) {
                std::lock_guard<std::mutex> lock(h_ws_sync_mu);
                h_ws_syncs.erase(ctx);
            }
            if (ctx->grid)   { (void)cusolverMpDestroyGrid(ctx->grid); ctx->grid = nullptr; }
            if (ctx->handle) { (void)cusolverMpDestroy(ctx->handle); ctx->handle = nullptr; }
            for (cudaEvent_t* ev : {&ctx->ev_xla_in, &ctx->ev_ctx_out,
                                    &ctx->active_subspace_ev_xla_in,
                                    &ctx->active_subspace_ev_ctx_out}) {
                if (*ev) { (void)cudaEventDestroy(*ev); *ev = nullptr; }
            }
            if (h_ws_ready_ev) { (void)cudaEventDestroy(h_ws_ready_ev); h_ws_ready_ev = nullptr; }
            if (ctx->stream) {
                (void)cudaStreamSynchronize(ctx->stream);
                (void)cudaStreamDestroy(ctx->stream);
                ctx->stream = nullptr;
            }
            if (ctx->nccl_comm) { (void)ncclCommDestroy(ctx->nccl_comm); ctx->nccl_comm = nullptr; }
            if (ctx->d_info)    { (void)cudaFree(ctx->d_info); ctx->d_info = nullptr; }
            delete ctx;
        }
    } guard{ctx, nullptr, false, false};

    ctx->rank       = rank;
    ctx->world_size = world_size;
    ctx->p          = p;
    ctx->q          = q;
    ctx->grid_layout_col_major = grid_layout_col_major;

    int current_device = 0;
    throw_if_cuda(cudaGetDevice(&current_device), "cudaGetDevice");
    throw_if_cuda(cudaSetDevice(current_device), "cudaSetDevice");
    throw_if_cuda(cudaFree(nullptr), "cudaFree(nullptr)");
    ctx->local_device_id = current_device;

    ncclUniqueId uid;
    std::memcpy(&uid, reinterpret_cast<void*>(nccl_unique_id_addr), sizeof(ncclUniqueId));
    throw_if_nccl(ncclCommInitRank(&ctx->nccl_comm, world_size, uid, rank),
                  "ncclCommInitRank");

    throw_if_cuda(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking),
                  "cudaStreamCreate");
    throw_if_cusolver(cusolverMpCreate(&ctx->handle, ctx->local_device_id, ctx->stream),
                      "cusolverMpCreate");

    int mp_version = 0;
    throw_if_cusolver(cusolverMpGetVersion(ctx->handle, &mp_version),
                      "cusolverMpGetVersion");
    ctx->cusolvermp_version = mp_version;
    const int mp_major = mp_version / 10000;
    const int mp_minor = (mp_version / 100) % 100;
    const int mp_patch = mp_version % 100;

    int nccl_version = 0;
    (void)ncclGetVersion(&nccl_version);
    const int nccl_major = nccl_version / 10000;
    const int nccl_minor = (nccl_version / 100) % 100;
    const int nccl_patch = nccl_version % 100;

    if (rank == 0) {
        std::fprintf(stderr,
            "[lorrax cusolverMp] library %d.%d.%d, NCCL %d.%d.%d, "
            "comm path: NCCL, grid: %dx%d (%s)\n",
            mp_major, mp_minor, mp_patch, nccl_major, nccl_minor, nccl_patch,
            p, q, grid_layout_col_major ? "col-major" : "row-major");
    }

    // Supported-release floor (tested by tests/test_cusolvermp_release_floor.py).
    if (mp_version < 901) {
        std::ostringstream os;
        os << "GATE cusolvermp_2d_grid_version: got cuSOLVERMp " << mp_major
           << "." << mp_minor << "." << mp_patch << " on a " << p << "x" << q
           << " process grid; want released cuSOLVERMp >= 0.9.1 for the supported"
           << " distributed provider (0.4.2--0.9.0 can return silently incorrect"
           << " eigenvectors at large N); fix: stage the released cuSOLVERMp"
           << " 0.9.1/cuBLASMp pair and rebuild the CUDA leg; doc: "
           << "docs/architecture/ffi_layout.md §4.";
        throw std::runtime_error(os.str());
    }
    if (rank == 0 && nccl_version < 22700) {
        std::fprintf(stderr,
            "[lorrax cusolverMp] WARNING: cuSolverMp %d.%d.%d expects "
            "NCCL >= 2.27 (ncclCommWindowRegister); loaded NCCL %d.%d.%d.\n",
            mp_major, mp_minor, mp_patch, nccl_major, nccl_minor, nccl_patch);
    }

    cusolverMpGridMapping_t layout = grid_layout_col_major
        ? CUSOLVERMP_GRID_MAPPING_COL_MAJOR
        : CUSOLVERMP_GRID_MAPPING_ROW_MAJOR;
    throw_if_cusolver(
        cusolverMpCreateDeviceGrid(ctx->handle, &ctx->grid, ctx->nccl_comm, p, q, layout),
        "cusolverMpCreateDeviceGrid");

    throw_if_cuda(cudaMalloc(&ctx->d_info, 2 * sizeof(int)), "cudaMalloc(d_info)");
    throw_if_cuda(cudaMemset(ctx->d_info, 0, 2 * sizeof(int)), "cudaMemset(d_info)");

    for (auto [ev, label] : {
             std::pair{&ctx->ev_xla_in, "cudaEventCreate(ev_xla_in)"},
             std::pair{&ctx->ev_ctx_out, "cudaEventCreate(ev_ctx_out)"},
             std::pair{&ctx->active_subspace_ev_xla_in, "cudaEventCreate(active_subspace_ev_xla_in)"},
             std::pair{&ctx->active_subspace_ev_ctx_out, "cudaEventCreate(active_subspace_ev_ctx_out)"}}) {
        throw_if_cuda(cudaEventCreateWithFlags(ev, cudaEventDisableTiming), label);
    }
    throw_if_cuda(cudaEventCreateWithFlags(&guard.h_ws_ready_ev, cudaEventDisableTiming),
                  "cudaEventCreate(h_ws_ready_ev)");
    ctx->active_subspace_host_ranges.resize(size_t(2) * size_t(world_size));
    {
        std::lock_guard<std::mutex> lock(h_ws_sync_mu);
        h_ws_syncs[ctx] = HostWsSync{guard.h_ws_ready_ev, false};
        guard.h_ws_registered = true;
    }
    {
        std::lock_guard<std::mutex> lock(live_ctx_mu);
        live_ctxs.insert(ctx);
    }
    guard.committed = true;

    return reinterpret_cast<int64_t>(ctx);
}

void destroy_context(int64_t ctx_handle) {
    if (ctx_handle == 0) return;
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(ctx_handle);
    {
        std::lock_guard<std::mutex> lock(live_ctx_mu);
        live_ctxs.erase(ctx);
    }
    {
        std::lock_guard<std::mutex> ws_lock(ctx->ws_mu);
        if (ctx->stream) (void)cudaStreamSynchronize(ctx->stream);

        // Purge all per-ctx cached descriptors & device buffers BEFORE destroying grid/handle.
        std::vector<CtxCleanupFn> hooks;
        {
            std::lock_guard<std::mutex> hlock(cleanup_hooks_mu);
            hooks = cleanup_hooks;
        }
        for (CtxCleanupFn fn : hooks) fn(ctx);

        if (ctx->local_blas_handle) { cublasDestroy(ctx->local_blas_handle); ctx->local_blas_handle = nullptr; }
        if (ctx->cublasmp_grid)     { cublasMpGridDestroy(ctx->cublasmp_grid); ctx->cublasmp_grid = nullptr; }
        if (ctx->cublasmp_handle)   { cublasMpDestroy(ctx->cublasmp_handle); ctx->cublasmp_handle = nullptr; }
        if (ctx->grid)              { cusolverMpDestroyGrid(ctx->grid); ctx->grid = nullptr; }
        if (ctx->handle)            { cusolverMpDestroy(ctx->handle); ctx->handle = nullptr; }
        for (cudaEvent_t* ev : {&ctx->ev_xla_in, &ctx->ev_ctx_out,
                                &ctx->active_subspace_ev_xla_in, &ctx->active_subspace_ev_ctx_out}) {
            if (*ev) { cudaEventDestroy(*ev); *ev = nullptr; }
        }
        {
            cudaEvent_t h_ev = nullptr;
            {
                std::lock_guard<std::mutex> lock(h_ws_sync_mu);
                if (auto it = h_ws_syncs.find(ctx); it != h_ws_syncs.end()) {
                    h_ev = it->second.ready_ev;
                    h_ws_syncs.erase(it);
                }
            }
            if (h_ev) (void)cudaEventDestroy(h_ev);
        }
        if (ctx->stream) {
            (void)cudaStreamSynchronize(ctx->stream);
            cudaStreamDestroy(ctx->stream);
            ctx->stream = nullptr;
        }
        if (ctx->nccl_comm)   { ncclCommDestroy(ctx->nccl_comm); ctx->nccl_comm = nullptr; }
        if (ctx->d_info)      { cudaFree(ctx->d_info); ctx->d_info = nullptr; }
        if (ctx->d_workspace) { cudaFree(ctx->d_workspace); ctx->d_workspace = nullptr; }
        ctx->d_workspace_bytes = 0;
        if (ctx->h_workspace) { free(ctx->h_workspace); ctx->h_workspace = nullptr; }
        ctx->h_workspace_bytes = 0;
    }
    delete ctx;
}

void ensure_cublasmp(LorraxCusolverMpCtx* ctx) {
    std::lock_guard<std::mutex> ws_lock(ctx->ws_mu);
    if (ctx->cublasmp_handle && ctx->cublasmp_grid) return;
    int blasmp_version = 0;
    throw_if_cublasmp(cublasMpGetVersion(&blasmp_version), "cublasMpGetVersion");
    if (ctx->rank == 0) {
        std::fprintf(stderr, "[lorrax cuBLASMp] library %d.%d.%d, comm path: NCCL\n",
                     blasmp_version / 10000, (blasmp_version / 100) % 100, blasmp_version % 100);
    }
    if (blasmp_version < 500) {
        throw std::runtime_error(
            "ensure_cublasmp: loaded cuBLASMp " + std::to_string(blasmp_version) +
            " predates the NCCL comm ABI (requires cuBLASMp >= 0.5.0).");
    }
    if (!ctx->nccl_comm) {
        throw std::runtime_error("ensure_cublasmp: ctx->nccl_comm is null");
    }
    if (!ctx->cublasmp_handle) {
        throw_if_cublasmp(cublasMpCreate(&ctx->cublasmp_handle, ctx->stream), "cublasMpCreate");
    }
    if (!ctx->cublasmp_grid) {
        cublasMpGridLayout_t layout = ctx->grid_layout_col_major
            ? CUBLASMP_GRID_LAYOUT_COL_MAJOR
            : CUBLASMP_GRID_LAYOUT_ROW_MAJOR;
        throw_if_cublasmp(
            cublasMpGridCreate(ctx->p, ctx->q, layout, ctx->nccl_comm, &ctx->cublasmp_grid),
            "cublasMpGridCreate");
    }
}

void ensure_workspace_locked(LorraxCusolverMpCtx* ctx, size_t d_need, size_t h_need) {
    if (d_need > ctx->d_workspace_bytes) {
        if (ctx->d_workspace) {
            if (ctx->stream)
                throw_if_cuda(cudaStreamSynchronize(ctx->stream), "cudaStreamSynchronize(d_workspace grow)");
            cudaFree(ctx->d_workspace);
            ctx->d_workspace = nullptr;
            ctx->d_workspace_bytes = 0;
        }
        throw_if_cuda(cudaMalloc(&ctx->d_workspace, d_need), "cudaMalloc(d_workspace)");
        ctx->d_workspace_bytes = d_need;
    }
    if (h_need > 0) {
        cudaEvent_t h_ev = nullptr;
        bool pending = false;
        {
            std::lock_guard<std::mutex> lock(h_ws_sync_mu);
            if (auto it = h_ws_syncs.find(ctx); it != h_ws_syncs.end()) {
                h_ev = it->second.ready_ev;
                pending = it->second.pending;
            }
        }
        if (pending && h_ev != nullptr) {
            // Wait for any prior async host-workspace user (e.g. BatchedEighImpl)
            // on ctx->stream before reusing or reallocating ctx->h_workspace.
            // Zero GPU stall when the prior event has already completed.
            throw_if_cuda(cudaEventSynchronize(h_ev), "cudaEventSynchronize(h_workspace reuse)");
            std::lock_guard<std::mutex> lock(h_ws_sync_mu);
            if (auto it = h_ws_syncs.find(ctx); it != h_ws_syncs.end()) {
                it->second.pending = false;
            }
        }
    }
    if (h_need > ctx->h_workspace_bytes) {
        if (ctx->h_workspace) {
            if (ctx->stream)
                throw_if_cuda(cudaStreamSynchronize(ctx->stream), "cudaStreamSynchronize(h_workspace grow)");
            free(ctx->h_workspace);
            ctx->h_workspace = nullptr;
            ctx->h_workspace_bytes = 0;
        }
        ctx->h_workspace = malloc(h_need);
        if (!ctx->h_workspace) throw std::runtime_error("malloc(h_workspace) failed");
        ctx->h_workspace_bytes = h_need;
    }
}

void ensure_workspace(LorraxCusolverMpCtx* ctx, size_t d_need, size_t h_need) {
    std::lock_guard<std::mutex> lock(ctx->ws_mu);
    ensure_workspace_locked(ctx, d_need, h_need);
}

bool release_device_workspace_locked(LorraxCusolverMpCtx* ctx) {
    if (ctx == nullptr || ctx->d_workspace == nullptr) return true;
    if (ctx->stream != nullptr && cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    (void)cudaFree(ctx->d_workspace);
    ctx->d_workspace = nullptr;
    ctx->d_workspace_bytes = 0;
    return true;
}

bool release_device_workspace(LorraxCusolverMpCtx* ctx) {
    if (ctx == nullptr) return true;
    std::lock_guard<std::mutex> lock(ctx->ws_mu);
    return release_device_workspace_locked(ctx);
}

void release_all_device_workspaces() {
    std::lock_guard<std::mutex> lock(live_ctx_mu);
    for (LorraxCusolverMpCtx* ctx : live_ctxs) {
        (void)release_device_workspace(ctx);
    }
}

bool try_ensure_device_workspace_locked(LorraxCusolverMpCtx* ctx, size_t d_need, void** d_out) {
    if (d_need == 0) { *d_out = nullptr; return true; }
    const size_t aligned = align256(d_need);
    if (aligned < d_need || aligned > kMaxPersistentDeviceWorkspaceBytes) {
        // Reclaim any pinned persistent workspace before falling back to XLA's pool.
        (void)release_device_workspace_locked(ctx);
        *d_out = nullptr;
        return false;
    }
    if (aligned <= ctx->d_workspace_bytes && ctx->d_workspace != nullptr) {
        *d_out = ctx->d_workspace;
        return true;
    }
    if (!release_device_workspace_locked(ctx)) {
        *d_out = nullptr;
        return false;
    }
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, aligned) != cudaSuccess || ptr == nullptr) {
        (void)cudaGetLastError();
        *d_out = nullptr;
        return false;
    }
    ctx->d_workspace = ptr;
    ctx->d_workspace_bytes = aligned;
    *d_out = ptr;
    return true;
}

bool try_ensure_device_workspace(LorraxCusolverMpCtx* ctx, size_t d_need, void** d_out) {
    std::lock_guard<std::mutex> lock(ctx->ws_mu);
    return try_ensure_device_workspace_locked(ctx, d_need, d_out);
}

int smoke_allreduce_sum(int64_t ctx_handle, uintptr_t device_ptr, int nelems) {
    auto* ctx = reinterpret_cast<LorraxCusolverMpCtx*>(ctx_handle);
    std::lock_guard<std::mutex> lock(ctx->ws_mu);
    ncclResult_t st = ncclAllReduce(
        reinterpret_cast<const void*>(device_ptr),
        reinterpret_cast<void*>(device_ptr),
        static_cast<size_t>(nelems), ncclFloat32, ncclSum, ctx->nccl_comm, ctx->stream);
    if (st != ncclSuccess) return static_cast<int>(st);
    cudaError_t ce = cudaStreamSynchronize(ctx->stream);
    return ce == cudaSuccess ? 0 : 1000 + static_cast<int>(ce);
}

}  // namespace lorrax_ffi::cusolvermp

extern "C" void lrx_cusolvermp_release_workspace() {
    lorrax_ffi::cusolvermp::release_all_device_workspaces();
}
