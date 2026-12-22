// context.cc — lifecycle, staging, metadata, and posted-control registry for
// the parallel-HDF5 FFI.  Env tunables (docs/reference/env_vars.md):
//   LORRAX_PHDF5_STRIPE_COUNT     Lustre striping_factor (default: clamp(P,4,128))
//   LORRAX_PHDF5_STRIPE_SIZE_FS   Lustre striping_unit (default: 1->4 MiB ramp)
//   LORRAX_PHDF5_CB_BUFFER_SIZE   ROMIO cb_buffer_size (default: 33554432 = 32 MiB)
//   LORRAX_PHDF5_CB_NODES         ROMIO cb_nodes (default: clamp(stripe_count,1,P), never 0)
//   LORRAX_PHDF5_RO_COLL_METADATA Collective metadata on read-only opens (default: 0 for P<64, 1 for P>=64)
//   LORRAX_DEBUG_PRINT            native diagnostic/timing output

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unordered_set>
#include <vector>

#include "../common/leg.h"
#if LRX_LEG_DEVICE
#include "gpu_runtime.h"
#endif
#include <hdf5.h>
#include <mpi.h>

#include "../common/mpi_thread_guard.h"
#include "ctx.h"
#include "phdf5_interface.h"

namespace lorrax_ffi::phdf5 {

static void throw_if(hid_t id, const char* what)
{
    if (id < 0) {
        std::ostringstream os;
        os << "HDF5 error in " << what << " (returned " << id << ")";
        throw std::runtime_error(os.str());
    }
}

static void throw_ds_err(const char* who, const char* op, const std::string& ds)
{
    throw std::runtime_error(std::string("phdf5 ") + who + ": " + op +
                             " failed for '" + ds + "'");
}

#if LRX_LEG_DEVICE
static void throw_if_cuda(lrx::gpu::Error st, const char* what)
{
    if (st != lrx::gpu::kSuccess) {
        std::ostringstream os;
        os << what << ": " << lrx::gpu::error_name(st) << " ("
           << lrx::gpu::error_string(st) << ")";
        throw std::runtime_error(os.str());
    }
}
#endif

// MPI_THREAD_MULTIPLE is mandatory: ctx->writer_thread drives collective
// MPI-IO concurrently with main/XLA-thread MPI traffic.  Checked on both the
// first-init and already-initialized paths via mpiguard.
void ensure_mpi_initialized()
{
    int inited = 0;
    MPI_Initialized(&inited);
    if (!inited) {
        int provided = 0;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_MULTIPLE, &provided);
    }
    lorrax_ffi::mpiguard::require_thread_multiple(
        "phdf5", "the phdf5 writer thread's collective MPI-IO");
}

// Lustre stripe defaults (integer transcription of
// file_io/_slab_io_ffi.py::_stripe_policy so C++ and Python never disagree).
static long stripe_policy_count(int world_size)
{
    long n = world_size > 1 ? (long)world_size : 1L;
    return std::clamp(n, 4L, 128L);
}

static long stripe_policy_unit(int world_size)
{
    const long n = world_size > 1 ? (long)world_size : 1L;
    constexpr long kMin = 1L << 20, kMax = 4L << 20;
    long unit = kMin;
    while (unit < kMax) {
        const long anchor = (unit / kMin) * 32L;
        if (2L * n * n <= anchor * anchor) break;
        unit *= 2;
    }
    return unit;
}

static long parse_byte_size_env(const char* name, const char* raw)
{
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    long mult = 1;
    if (end == raw) {
        throw std::runtime_error(
            std::string(name) + "=\"" + raw +
            "\" is not a valid byte size: expected a number with an "
            "optional K/M/G suffix (e.g. 4M, 32M).");
    }
    if (end && *end) {
        switch (*end) {
            case 'k': case 'K': mult = 1L << 10; break;
            case 'm': case 'M': mult = 1L << 20; break;
            case 'g': case 'G': mult = 1L << 30; break;
            default: mult = 0; break;
        }
        const char* tail = end + 1;
        while (*tail && std::isspace((unsigned char)*tail)) ++tail;
        if (*tail) mult = 0;
    }
    if (mult == 0) {
        throw std::runtime_error(
            std::string(name) + "=\"" + raw +
            "\" has an unrecognised suffix.  Accepted: K, M, G (e.g. 4M), "
            "or a bare byte count.");
    }
    const double scaled = v * (double)mult;
    if (!std::isfinite(v) || !std::isfinite(scaled) || scaled <= 0.0 ||
        scaled > (double)(std::numeric_limits<long>::max() / 2)) {
        throw std::runtime_error(
            std::string(name) + "=\"" + raw +
            "\" resolves to a non-positive or out-of-range byte size.");
    }
    const long bytes = (long)scaled;
    if (bytes <= 0) {
        throw std::runtime_error(
            std::string(name) + "=\"" + raw +
            "\" resolves to a non-positive byte size.");
    }
    return bytes;
}

static void populate_stripe_hints(int world_size, int mode_flag, MPI_Info info, int nnodes = 0)
{
    auto info_set = [&](const char* key, const char* val) {
        MPI_Info_set(info, const_cast<char*>(key), const_cast<char*>(val));
    };

    long stripe_count = stripe_policy_count(world_size);
    if (const char* sc = std::getenv("LORRAX_PHDF5_STRIPE_COUNT"); sc && *sc) {
        char* end = nullptr;
        const long parsed = std::strtol(sc, &end, 10);
        while (end && *end && std::isspace((unsigned char)*end)) ++end;
        if (end == sc || (end && *end)) {
            throw std::runtime_error(
                std::string("LORRAX_PHDF5_STRIPE_COUNT=\"") + sc +
                "\" is not a valid stripe count: expected a plain integer "
                "(e.g. 16; 0 disables the striping hints).");
        }
        if (parsed < 0) {
            throw std::runtime_error(
                std::string("LORRAX_PHDF5_STRIPE_COUNT=\"") + sc +
                "\" is refused (negative striping_factor spans every OST). "
                "Pass a positive count, or unset it.");
        }
        stripe_count = parsed;
        info_set("striping_factor", sc);
    } else {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%ld", stripe_count);
        info_set("striping_factor", buf);
    }

    long stripe_bytes = stripe_policy_unit(world_size);
    if (const char* fs = std::getenv("LORRAX_PHDF5_STRIPE_SIZE_FS"); fs && *fs) {
        stripe_bytes = parse_byte_size_env("LORRAX_PHDF5_STRIPE_SIZE_FS", fs);
    }
    if (stripe_bytes <= 0) stripe_bytes = stripe_policy_unit(world_size);
    {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%ld", stripe_bytes);
        info_set("striping_unit", buf);
    }

    if (world_size > 1) {
        info_set("romio_cb_read", "enable");
        if (mode_flag != 2) {
            info_set("romio_cb_write", "enable");
        }
        long cb_buf_bytes = 33554432L;  // 32 MiB ROMIO two-phase collective buffer
        if (const char* cbs = std::getenv("LORRAX_PHDF5_CB_BUFFER_SIZE"); cbs && *cbs) {
            cb_buf_bytes = parse_byte_size_env("LORRAX_PHDF5_CB_BUFFER_SIZE", cbs);
        }
        {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%ld", cb_buf_bytes);
            info_set("cb_buffer_size", buf);
        }
        // Align ROMIO aggregator count with Lustre stripe count (never 0, even when
        // LORRAX_PHDF5_STRIPE_COUNT=0 disables striping hints).
        const long base_cb = (stripe_count > 0) ? stripe_count : stripe_policy_count(world_size);
        long cb_nodes = std::clamp(base_cb, 1L, static_cast<long>(world_size));
        if (const char* cn = std::getenv("LORRAX_PHDF5_CB_NODES"); cn && *cn) {
            char* end = nullptr;
            const long parsed = std::strtol(cn, &end, 10);
            while (end && *end && std::isspace((unsigned char)*end)) ++end;
            if (end == cn || (end && *end) || parsed <= 0) {
                throw std::runtime_error(
                    std::string("LORRAX_PHDF5_CB_NODES=\"") + cn +
                    "\" is not a valid aggregator count: expected a positive integer (>= 1).");
            }
            cb_nodes = std::clamp(parsed, 1L, static_cast<long>(world_size));
        }
        {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%ld", cb_nodes);
            info_set("cb_nodes", buf);
        }
        // At P >= 64 across multiple nodes, spread ROMIO aggregators evenly across nodes
        // (*:<ceil(cb_nodes / nnodes)>) so cb_nodes / LORRAX_PHDF5_CB_NODES is honored
        // without clustering aggregators onto the first few nodes or collapsing 1-node jobs.
        if (world_size >= 64) {
            if (nnodes > 1) {
                const long per_node = std::max(1L, (cb_nodes + nnodes - 1) / nnodes);
                char cfg[32];
                std::snprintf(cfg, sizeof(cfg), "*:%ld", per_node);
                info_set("cb_config_list", cfg);
            } else if (nnodes <= 0 && world_size >= 512) {
                // Fallback when called without MPI topology (e.g. unit harness at P >= 512).
                info_set("cb_config_list", "*:1");
            }
        }
    }
}

// -----------------------------------------------------------------
//  Staging buffers (see ctx.h OWNERSHIP)
// -----------------------------------------------------------------
static void staging_free(void* p)
{
    if (!p) return;
#if !LRX_LEG_DEVICE
    std::free(p);
#else
    (void)lrx::gpu::free_host(p);
#endif
}

static bool ensure_staging(void** slot, std::atomic<size_t>* capacity,
                           size_t need_bytes, const char* who)
{
    if (capacity->load(std::memory_order_acquire) >= need_bytes) return true;
    constexpr size_t kChunk = size_t{2} << 20;
    if (need_bytes > SIZE_MAX - (kChunk - 1)) {
        std::fprintf(stderr,
            "[phdf5 ERROR] %s: staging request of %zu bytes overflows size_t\n",
            who, need_bytes);
        std::fflush(stderr);
        return false;
    }
    staging_free(*slot);
    *slot = nullptr;
    capacity->store(0, std::memory_order_release);
    const size_t rounded = ((need_bytes + kChunk - 1) / kChunk) * kChunk;
#if !LRX_LEG_DEVICE
    *slot = std::aligned_alloc(64, rounded);
    if (*slot == nullptr) return false;
#else
    if (lrx::gpu::malloc_host(slot, rounded) != lrx::gpu::kSuccess) {
        *slot = nullptr;
        return false;
    }
#endif
    capacity->store(rounded, std::memory_order_release);
    return true;
}

static constexpr size_t kMaxRetainedPinnedStaging = size_t{64} << 20;

void wait_writer_idle(PhdfCtx* ctx)
{
    if (!ctx) return;
    if (ctx->writer_thread.joinable() &&
        ctx->writer_thread.get_id() == std::this_thread::get_id()) {
        return;
    }
    std::unique_lock<std::mutex> lk(ctx->queue_mu);
    ctx->idle_cv.wait(lk, [ctx] {
        return !ctx->worker_busy && ctx->task_queue.empty();
    });
}

bool ensure_pinned(PhdfCtx* ctx, size_t need_bytes)
{
#if !LRX_LEG_DEVICE
    const unsigned long long me =
        (unsigned long long)std::hash<std::thread::id>{}(
            std::this_thread::get_id());
    const unsigned long long owner =
        ctx->writer_tid_hash.load(std::memory_order_acquire);
    if (owner == 0 || owner != me) {
        std::fprintf(stderr,
            "[phdf5 ERROR rank=%d] ensure_pinned called off the writer thread "
            "(ctx->pinned_buf is writer-thread-only on host; use ensure_read_buf).\n",
            ctx->rank);
        std::fflush(stderr);
        return false;
    }
#else
    // On device legs WriteDispatchImpl stages D2H from the XLA thread into
    // ctx->pinned_buf; drain any in-flight/queued writer_thread job first so
    // pinned_buf is never freed, reallocated, or overwritten under the worker.
    wait_writer_idle(ctx);
#endif
    std::lock_guard<std::mutex> plk(ctx->pinned_mu);
    const size_t cap = ctx->pinned_capacity.load(std::memory_order_acquire);
    const size_t floor_bytes = std::max(need_bytes, kMaxRetainedPinnedStaging);
    if (cap > (size_t{256} << 20) && cap >= 4 * floor_bytes) {
        staging_free(ctx->pinned_buf);
        ctx->pinned_buf = nullptr;
        ctx->pinned_capacity.store(0, std::memory_order_release);
    }
    return ensure_staging(&ctx->pinned_buf, &ctx->pinned_capacity,
                          need_bytes, "ensure_pinned");
}

void settle_pinned_buf(PhdfCtx* ctx)
{
    if (!ctx) return;
    std::lock_guard<std::mutex> plk(ctx->pinned_mu);
    if (!ctx->pinned_buf) return;
    if (ctx->pinned_capacity.load(std::memory_order_acquire) <= kMaxRetainedPinnedStaging)
        return;
    staging_free(ctx->pinned_buf);
    ctx->pinned_buf = nullptr;
    ctx->pinned_capacity.store(0, std::memory_order_release);
}

static constexpr size_t kMaxRetainedReadStaging = size_t{32} << 20;
static constexpr size_t kReadRetainBudget = size_t{256} << 20;
static std::atomic<size_t> g_read_reserved{0};
static std::atomic<size_t> g_retired_read_bytes{0};

static void release_read_reservation(PhdfCtx* ctx)
{
    if (ctx->read_reserved) {
        g_read_reserved.fetch_sub(ctx->read_reserved, std::memory_order_acq_rel);
        ctx->read_reserved = 0;
    }
}

bool ensure_read_buf(PhdfCtx* ctx, size_t need_bytes)
{
#if LRX_LEG_DEVICE
    if (ctx->read_buf &&
        lrx::gpu::event_synchronize(ctx->h2d_event) != lrx::gpu::kSuccess)
        return false;
#endif
    if (ctx->read_capacity.load(std::memory_order_acquire) < need_bytes)
        release_read_reservation(ctx);
    return ensure_staging(&ctx->read_buf, &ctx->read_capacity,
                          need_bytes, "ensure_read_buf");
}

void retire_read_buf(PhdfCtx* ctx)
{
    void* retired = ctx->read_buf;
    if (!retired) return;
    release_read_reservation(ctx);
#if LRX_LEG_DEVICE
    const size_t capacity = ctx->read_capacity.load(std::memory_order_acquire);
#endif
    ctx->read_buf = nullptr;
    ctx->read_capacity.store(0, std::memory_order_release);
#if !LRX_LEG_DEVICE
    staging_free(retired);
#else
    g_retired_read_bytes.fetch_add(capacity, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(ctx->queue_mu);
        ctx->task_queue.emplace_back([ctx, retired, capacity]() {
            const lrx::gpu::Error st = lrx::gpu::stream_synchronize(ctx->stream);
            if (st != lrx::gpu::kSuccess) {
                std::fprintf(stderr,
                    "[phdf5 ERROR rank=%d] retired read H2D failed: %s\n",
                    ctx->rank, lrx::gpu::error_string(st));
                std::fflush(stderr);
                return;
            }
            staging_free(retired);
            g_retired_read_bytes.fetch_sub(capacity, std::memory_order_acq_rel);
        });
    }
    ctx->queue_cv.notify_one();
#endif
}

void settle_read_buf(PhdfCtx* ctx)
{
    const size_t cap = ctx->read_capacity.load(std::memory_order_acquire);
    if (cap <= kMaxRetainedReadStaging || ctx->read_reserved == cap) return;
    release_read_reservation(ctx);
    size_t cur = g_read_reserved.load(std::memory_order_acquire);
    while (cur + cap <= kReadRetainBudget) {
        if (g_read_reserved.compare_exchange_weak(cur, cur + cap,
                                                  std::memory_order_acq_rel)) {
            ctx->read_reserved = cap;
            return;
        }
    }
    retire_read_buf(ctx);
}

// -----------------------------------------------------------------
//  Live-ctx registry (B2 guard; function-local statics avoid SIOF)
// -----------------------------------------------------------------
static std::mutex& live_ctx_mu() { static std::mutex m; return m; }
static std::unordered_set<const PhdfCtx*>& live_ctx_set()
{
    static std::unordered_set<const PhdfCtx*> s;
    return s;
}

void register_live_ctx(PhdfCtx* ctx)
{
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(live_ctx_mu());
    live_ctx_set().insert(ctx);
}

bool unregister_live_ctx(PhdfCtx* ctx)
{
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(live_ctx_mu());
    return live_ctx_set().erase(ctx) != 0;
}

bool ctx_is_live(const PhdfCtx* ctx, size_t* n_live)
{
    std::lock_guard<std::mutex> lk(live_ctx_mu());
    const auto& s = live_ctx_set();
    if (n_live) *n_live = s.size();
    return ctx && s.count(ctx) != 0;
}

bool staging_totals(const PhdfCtx* /*ctx*/, size_t* n_live, size_t* pinned_bytes)
{
    std::lock_guard<std::mutex> lk(live_ctx_mu());
    const auto& s = live_ctx_set();
    if (n_live) *n_live = s.size();
    if (pinned_bytes) {
        size_t total = g_retired_read_bytes.load(std::memory_order_acquire);
        for (const PhdfCtx* live : s) {
            total += live->pinned_capacity.load(std::memory_order_acquire)
                   + live->read_capacity.load(std::memory_order_acquire);
        }
        *pinned_bytes = total;
    }
    return true;
}

// -----------------------------------------------------------------
//  open_ctx / close_ctx
// -----------------------------------------------------------------
// mode_flag: 0 = 'w' (truncate), 1 = 'a' (append/create), 2 = 'r' (readonly)
static hid_t h5_open_or_create(const std::string& path, int mode_flag,
                               hid_t fapl, MPI_Comm comm)
{
    switch (mode_flag) {
        case 0: return H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
        case 1: {
            int rank = 0;
            MPI_Comm_rank(comm, &rank);
            int status[2] = {0, 0};  // {exists, stat errno}
            if (rank == 0) {
                struct stat info;
                if (::stat(path.c_str(), &info) == 0) status[0] = 1;
                else if (errno != ENOENT) status[1] = errno;
            }
            MPI_Bcast(status, 2, MPI_INT, 0, comm);
            if (status[1] != 0) {
                throw std::runtime_error("phdf5 append stat failed for '" + path +
                                         "': " + std::strerror(status[1]));
            }
            return status[0]
                ? H5Fopen(path.c_str(), H5F_ACC_RDWR, fapl)
                : H5Fcreate(path.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, fapl);
        }
        case 2: return H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl);
        default: return H5I_INVALID_HID;
    }
}

static void release_plists_and_gpu(PhdfCtx* ctx) noexcept
{
    if (ctx->dxpl_coll  >= 0) H5Pclose(ctx->dxpl_coll);
    if (ctx->dxpl_indep >= 0) H5Pclose(ctx->dxpl_indep);
    if (ctx->dcpl_id    >= 0) H5Pclose(ctx->dcpl_id);
    if (ctx->fapl_id    >= 0) H5Pclose(ctx->fapl_id);
    if (ctx->fcpl_id    >= 0) H5Pclose(ctx->fcpl_id);
#if LRX_LEG_DEVICE
    if (ctx->d2h_event)   (void)lrx::gpu::event_destroy(ctx->d2h_event);
    if (ctx->h2d_event)   (void)lrx::gpu::event_destroy(ctx->h2d_event);
    if (ctx->order_event) (void)lrx::gpu::event_destroy(ctx->order_event);
    if (ctx->stream)      (void)lrx::gpu::stream_destroy(ctx->stream);
#endif
}

static void abandon_partial_ctx(PhdfCtx* ctx, MPI_Info* info) noexcept
{
    if (info && *info != MPI_INFO_NULL) MPI_Info_free(info);
    if (!ctx) return;
    if (ctx->file_id >= 0) H5Fclose(ctx->file_id);
    release_plists_and_gpu(ctx);
    delete ctx;
}

static int detect_node_count(MPI_Comm comm, int world_size)
{
    if (world_size <= 1) return 1;
    static std::mutex g_node_mu;
    static int g_cached_world = -1;
    static int g_cached_nodes = 1;
    {
        std::lock_guard<std::mutex> lk(g_node_mu);
        if (g_cached_world == world_size) return g_cached_nodes;
    }
    int is_node_root = 1;
    MPI_Comm shm = MPI_COMM_NULL;
    if (MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm) == MPI_SUCCESS &&
        shm != MPI_COMM_NULL) {
        int shm_rank = 0;
        MPI_Comm_rank(shm, &shm_rank);
        is_node_root = (shm_rank == 0) ? 1 : 0;
        MPI_Comm_free(&shm);
    }
    int nodes = 1;
    if (MPI_Allreduce(&is_node_root, &nodes, 1, MPI_INT, MPI_SUM, comm) != MPI_SUCCESS) {
        nodes = 1;
    }
    nodes = std::max(1, nodes);
    {
        std::lock_guard<std::mutex> lk(g_node_mu);
        g_cached_world = world_size;
        g_cached_nodes = nodes;
    }
    return nodes;
}

static PhdfCtx* open_ctx_impl(const std::string& path, int p, int q,
                              int rank, int world_size, int mode_flag,
                              PhdfCtx** ctx_out, MPI_Info* info_out)
{
    ensure_mpi_initialized();

    auto* ctx = new PhdfCtx{};
    *ctx_out = ctx;
    ctx->path = path;
    ctx->p = p;
    ctx->q = q;
    ctx->rank = rank;
    ctx->world_size = world_size;
    ctx->timing_enabled = env_flag("LORRAX_DEBUG_PRINT", false);
    ctx->use_collective_read  = true;
    ctx->use_collective_write = true;
    // Collective metadata for writable opens avoids MDS storms; at P >= 64 default
    // read-only opens to collective metadata too (opt-out via LORRAX_PHDF5_RO_COLL_METADATA=0),
    // while smaller jobs stay independent by default (opt-in via LORRAX_PHDF5_RO_COLL_METADATA=1).
    const bool ro_coll_metadata =
        (ctx->world_size >= 64)
            ? env_flag("LORRAX_PHDF5_RO_COLL_METADATA", true)
            : env_flag("LORRAX_PHDF5_RO_COLL_METADATA", false);
    ctx->coll_metadata        = (mode_flag != 2) || ro_coll_metadata;
    ctx->align_threshold      = size_t{4} << 20;
    ctx->align_length         = ctx->align_threshold;
    // HDF5's MPI-IO VFD internally dups MPI_COMM_WORLD; no outer dup needed.
    ctx->comm = MPI_COMM_WORLD;
    ctx->owns_comm = false;

    MPI_Info info = MPI_INFO_NULL;
    MPI_Info_create(&info);
    *info_out = info;
    const int nnodes = detect_node_count(ctx->comm, ctx->world_size);
    populate_stripe_hints(ctx->world_size, mode_flag, info, nnodes);

    ctx->fapl_id = H5Pcreate(H5P_FILE_ACCESS);
    throw_if(ctx->fapl_id, "H5Pcreate(FILE_ACCESS)");
    if (H5Pset_fapl_mpio(ctx->fapl_id, ctx->comm, info) < 0) {
        throw std::runtime_error("H5Pset_fapl_mpio failed");
    }
    MPI_Info_free(&info);
    *info_out = MPI_INFO_NULL;
    H5Pset_libver_bounds(ctx->fapl_id, H5F_LIBVER_LATEST, H5F_LIBVER_LATEST);
#if H5_VERSION_GE(1, 10, 0)
    if (ctx->coll_metadata) {
        if (mode_flag != 2) {
            throw_if(H5Pset_coll_metadata_write(ctx->fapl_id, true),
                     "H5Pset_coll_metadata_write");
        }
        throw_if(H5Pset_all_coll_metadata_ops(ctx->fapl_id, true),
                 "H5Pset_all_coll_metadata_ops");
    }
#endif
    if (ctx->align_threshold > 0) {
        H5Pset_alignment(ctx->fapl_id, (hsize_t)ctx->align_threshold,
                         (hsize_t)ctx->align_length);
    }

    ctx->fcpl_id = H5Pcreate(H5P_FILE_CREATE);
    throw_if(ctx->fcpl_id, "H5Pcreate(FILE_CREATE)");

    ctx->dcpl_id = H5Pcreate(H5P_DATASET_CREATE);
    throw_if(ctx->dcpl_id, "H5Pcreate(DATASET_CREATE)");
    H5Pset_fill_time(ctx->dcpl_id, H5D_FILL_TIME_NEVER);
    H5Pset_alloc_time(ctx->dcpl_id, H5D_ALLOC_TIME_EARLY);

    ctx->file_id = h5_open_or_create(path, mode_flag, ctx->fapl_id, ctx->comm);
    if (ctx->file_id < 0) {
        std::ostringstream os;
        os << "H5Fcreate/H5Fopen failed for '" << path
           << "' (mode=" << mode_flag << ")";
        throw std::runtime_error(os.str());
    }

    if (ctx->rank == 0 && ctx->timing_enabled) {
        void* vfd_handle = nullptr;
        if (H5Fget_vfd_handle(ctx->file_id, ctx->fapl_id, &vfd_handle) >= 0 &&
            vfd_handle != nullptr) {
            MPI_File mpi_fh = *static_cast<MPI_File*>(vfd_handle);
            MPI_Info retained = MPI_INFO_NULL;
            if (MPI_File_get_info(mpi_fh, &retained) == MPI_SUCCESS) {
                int nkeys = 0;
                MPI_Info_get_nkeys(retained, &nkeys);
                std::fprintf(stderr, "[phdf5.hints %s] %d hints retained by ROMIO:\n",
                             path.c_str(), nkeys);
                for (int k = 0; k < nkeys; ++k) {
                    char key[MPI_MAX_INFO_KEY + 1] = {0};
                    MPI_Info_get_nthkey(retained, k, key);
                    int vlen = 0, flag = 0;
                    MPI_Info_get_valuelen(retained, key, &vlen, &flag);
                    std::string val((size_t)vlen + 1, '\0');
                    MPI_Info_get(retained, key, vlen + 1, val.data(), &flag);
                    val.resize((size_t)vlen);
                    std::fprintf(stderr, "  %-40s = %s\n", key, val.c_str());
                }
                std::fflush(stderr);
                MPI_Info_free(&retained);
            }
        }
    }

    ctx->dxpl_coll = H5Pcreate(H5P_DATASET_XFER);
    throw_if(ctx->dxpl_coll, "H5Pcreate(DATASET_XFER coll)");
    H5Pset_dxpl_mpio(ctx->dxpl_coll, H5FD_MPIO_COLLECTIVE);

    ctx->dxpl_indep = H5Pcreate(H5P_DATASET_XFER);
    throw_if(ctx->dxpl_indep, "H5Pcreate(DATASET_XFER indep)");
    H5Pset_dxpl_mpio(ctx->dxpl_indep, H5FD_MPIO_INDEPENDENT);

#if LRX_LEG_DEVICE
    throw_if_cuda(lrx::gpu::get_device(&ctx->cuda_device),
                  LRX_GPU_API "GetDevice(phdf5 ctx)");
    throw_if_cuda(lrx::gpu::stream_create_with_flags(&ctx->stream,
                                                     lrx::gpu::kStreamNonBlocking),
                  LRX_GPU_API "StreamCreate(phdf5 ctx)");
    throw_if_cuda(lrx::gpu::event_create_with_flags(&ctx->d2h_event,
                                                    lrx::gpu::kEventDisableTiming),
                  LRX_GPU_API "EventCreate(phdf5 d2h_event)");
    throw_if_cuda(lrx::gpu::event_create_with_flags(&ctx->h2d_event,
                                                    lrx::gpu::kEventDisableTiming),
                  LRX_GPU_API "EventCreate(phdf5 h2d_event)");
    throw_if_cuda(lrx::gpu::event_create_with_flags(&ctx->order_event,
                                                    lrx::gpu::kEventDisableTiming),
                  LRX_GPU_API "EventCreate(phdf5 order_event)");
#endif

    // Single FIFO worker thread per ctx guarantees identical MPI-IO collective
    // rendezvous order across all ranks.
    ctx->writer_thread = std::thread([ctx]() {
#if LRX_LEG_DEVICE
        (void)lrx::gpu::set_device(ctx->cuda_device);
#endif
        ctx->writer_tid_hash.store(
            (unsigned long long)std::hash<std::thread::id>{}(
                std::this_thread::get_id()),
            std::memory_order_release);
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(ctx->queue_mu);
                ctx->queue_cv.wait(lk, [&] {
                    return ctx->shutdown_flag || !ctx->task_queue.empty();
                });
                if (ctx->task_queue.empty()) return;
                task = std::move(ctx->task_queue.front());
                ctx->task_queue.pop_front();
                ctx->worker_busy = true;
            }
            struct IdleGuard {
                PhdfCtx* c;
                ~IdleGuard() {
                    bool notify = false;
                    {
                        std::lock_guard<std::mutex> lk(c->queue_mu);
                        c->worker_busy = false;
                        notify = c->task_queue.empty();
                    }
                    if (notify) c->idle_cv.notify_all();
                }
            } idle_guard{ctx};
            try {
                task();
            } catch (const std::exception& e) {
                std::fprintf(stderr,
                    "[phdf5 ERROR rank=%d] writer-thread task threw: %s\n",
                    ctx->rank, e.what());
                std::fflush(stderr);
                throw;
            }
        }
    });

    register_live_ctx(ctx);
    return ctx;
}

PhdfCtx* open_ctx(const std::string& path, int p, int q,
                  int rank, int world_size, int mode_flag)
{
    PhdfCtx* ctx = nullptr;
    MPI_Info info = MPI_INFO_NULL;
    try {
        return open_ctx_impl(path, p, q, rank, world_size, mode_flag,
                             &ctx, &info);
    } catch (...) {
        abandon_partial_ctx(ctx, &info);
        throw;
    }
}

// -----------------------------------------------------------------
//  Dataset cache, ensure_dataset, open_dataset_ro, metadata, read_whole
// -----------------------------------------------------------------
template <typename T>
static std::string dims_to_string(const T* p, size_t n)
{
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < n; ++i) { if (i) os << ","; os << p[i]; }
    os << "]";
    return os.str();
}

static hid_t lookup_cached_dataset(PhdfCtx* ctx, const std::string& ds_name)
{
    std::lock_guard<std::mutex> g(ctx->datasets_mu);
    auto it = ctx->open_datasets.find(ds_name);
    return (it != ctx->open_datasets.end() && it->second >= 0) ? it->second
                                                               : H5I_INVALID_HID;
}

static void cache_dataset(PhdfCtx* ctx, const std::string& ds_name, hid_t dset)
{
    std::lock_guard<std::mutex> g(ctx->datasets_mu);
    ctx->open_datasets[ds_name] = dset;
}

static void check_existing_geometry(hid_t dset, const std::string& ds_name,
                                    const int64_t* shape, int ndim, hid_t native)
{
    hid_t space = H5Dget_space(dset);
    if (space < 0) throw_ds_err("ensure_dataset", "H5Dget_space", ds_name);
    const int have_ndim = H5Sget_simple_extent_ndims(space);
    std::vector<hsize_t> have((size_t)(have_ndim > 0 ? have_ndim : 0), 0);
    if (have_ndim > 0 && H5Sget_simple_extent_dims(space, have.data(), nullptr) < 0) {
        H5Sclose(space);
        throw_ds_err("ensure_dataset", "H5Sget_simple_extent_dims", ds_name);
    }
    H5Sclose(space);

    bool shape_ok = (have_ndim == ndim);
    for (int i = 0; shape_ok && i < ndim; ++i) {
        if (have[(size_t)i] != (hsize_t)shape[i]) shape_ok = false;
    }
    hid_t have_type = H5Dget_type(dset);
    const htri_t same_type = (have_type < 0) ? -1 : H5Tequal(have_type, native);
    if (have_type >= 0) H5Tclose(have_type);
    if (shape_ok && same_type > 0) return;

    std::ostringstream os;
    os << "phdf5 ensure_dataset: dataset '" << ds_name
       << "' already exists with shape " << dims_to_string(have.data(), have.size())
       << (same_type > 0 ? "" : " and a DIFFERENT dtype")
       << ", but was requested at shape " << dims_to_string(shape, (size_t)ndim)
       << ".  Open with mode='w', use a different dataset name, or delete the "
          "file.  Refused identically on every rank.";
    throw std::runtime_error(os.str());
}

hid_t ensure_dataset(PhdfCtx* ctx, const std::string& ds_name,
                     const int64_t* shape, int ndim, int dtype_tag)
{
    hid_t native = dt::h5_native_for_tag(dtype_tag);
    if (native < 0)
        throw std::runtime_error("phdf5 ensure_dataset: unsupported dtype_tag " +
                                 std::to_string(dtype_tag));
    if (ndim <= 0)
        throw std::runtime_error("phdf5 ensure_dataset: ndim must be >= 1");
    if (ndim > H5S_MAX_RANK)
        throw std::runtime_error("phdf5 ensure_dataset: ndim " + std::to_string(ndim) +
                                 " exceeds H5S_MAX_RANK " + std::to_string((int)H5S_MAX_RANK));
    if (shape == nullptr)
        throw std::runtime_error("phdf5 ensure_dataset: shape is null");
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] < 0) {
            throw std::runtime_error("phdf5 ensure_dataset: negative extent " +
                                     std::to_string((long long)shape[i]) +
                                     " at dim " + std::to_string(i) +
                                     " of '" + ds_name + "'");
        }
    }

    if (hid_t cached = lookup_cached_dataset(ctx, ds_name); cached >= 0) {
        check_existing_geometry(cached, ds_name, shape, ndim, native);
        return cached;
    }

    hid_t dset = -1;
    H5E_BEGIN_TRY {
        dset = H5Dopen(ctx->file_id, ds_name.c_str(), H5P_DEFAULT);
    } H5E_END_TRY;
    if (dset < 0) {
        std::vector<hsize_t> dims((size_t)ndim);
        for (int i = 0; i < ndim; ++i) dims[(size_t)i] = (hsize_t)shape[i];
        hid_t filespace = H5Screate_simple(ndim, dims.data(), nullptr);
        if (filespace < 0) throw_ds_err("ensure_dataset", "H5Screate_simple", ds_name);
        hid_t lcpl = H5Pcreate(H5P_LINK_CREATE);
        if (lcpl < 0 || H5Pset_create_intermediate_group(lcpl, 1) < 0) {
            if (lcpl >= 0) H5Pclose(lcpl);
            H5Sclose(filespace);
            throw_ds_err("ensure_dataset", "parent-group property creation", ds_name);
        }
        dset = H5Dcreate(ctx->file_id, ds_name.c_str(), native,
                         filespace, lcpl, ctx->dcpl_id, H5P_DEFAULT);
        H5Pclose(lcpl);
        H5Sclose(filespace);
        if (dset < 0) throw_ds_err("ensure_dataset", "H5Dcreate", ds_name);
    } else {
        try {
            check_existing_geometry(dset, ds_name, shape, ndim, native);
        } catch (...) {
            H5Dclose(dset);
            throw;
        }
    }
    cache_dataset(ctx, ds_name, dset);
    return dset;
}

hid_t open_dataset_ro(PhdfCtx* ctx, const std::string& ds_name)
{
    if (hid_t cached = lookup_cached_dataset(ctx, ds_name); cached >= 0)
        return cached;
    hid_t dset = H5Dopen(ctx->file_id, ds_name.c_str(), H5P_DEFAULT);
    if (dset < 0) throw_ds_err("open_dataset_ro", "H5Dopen", ds_name);
    cache_dataset(ctx, ds_name, dset);
    return dset;
}

static int tag_for_h5_type(hid_t t)
{
    if (t < 0) return -1;
    static constexpr int kTags[] = {dt::kF32, dt::kF64, dt::kS32,
                                    dt::kS64, dt::kC64, dt::kC128};
    for (int tag : kTags) {
        hid_t native = dt::h5_native_for_tag(tag);
        if (native >= 0 && H5Tequal(t, native) > 0) return tag;
    }
    return -1;
}

void dataset_geometry(PhdfCtx* ctx, const std::string& ds_name,
                      int64_t* shape_out, int cap_ndim,
                      int* ndim_out, int* dtype_tag_out)
{
    if (!ctx) throw std::runtime_error("phdf5 dataset_geometry: null ctx");
    hid_t dset = open_dataset_ro(ctx, ds_name);
    hid_t space = H5Dget_space(dset);
    if (space < 0) throw_ds_err("dataset_geometry", "H5Dget_space", ds_name);
    const int ndim = H5Sget_simple_extent_ndims(space);
    if (ndim < 0) {
        H5Sclose(space);
        throw_ds_err("dataset_geometry", "H5Sget_simple_extent_ndims", ds_name);
    }
    if (ndim > cap_ndim) {
        H5Sclose(space);
        throw std::runtime_error("phdf5 dataset_geometry: dataset '" + ds_name +
                                 "' has rank " + std::to_string(ndim) +
                                 ", above buffer capacity " + std::to_string(cap_ndim));
    }
    if (ndim > 0) {
        std::vector<hsize_t> dims((size_t)ndim, 0);
        if (H5Sget_simple_extent_dims(space, dims.data(), nullptr) < 0) {
            H5Sclose(space);
            throw_ds_err("dataset_geometry", "H5Sget_simple_extent_dims", ds_name);
        }
        for (int d = 0; d < ndim; ++d) shape_out[d] = (int64_t)dims[(size_t)d];
    }
    H5Sclose(space);

    hid_t dtype = H5Dget_type(dset);
    if (dtype < 0) throw_ds_err("dataset_geometry", "H5Dget_type", ds_name);
    hid_t native = H5Tget_native_type(dtype, H5T_DIR_DEFAULT);
    int tag = tag_for_h5_type(native >= 0 ? native : dtype);
    if (native >= 0) H5Tclose(native);
    if (tag < 0) tag = tag_for_h5_type(dtype);  // compound complex types
    H5Tclose(dtype);
    if (tag < 0) {
        throw std::runtime_error(
            "phdf5 dataset_geometry: dataset '" + ds_name + "' has an unsupported "
            "datatype (supported: f32 f64 i32 i64 c64 c128).");
    }
    *ndim_out = ndim;
    *dtype_tag_out = tag;
}

void read_whole(PhdfCtx* ctx, const std::string& ds_name, int dtype_tag,
                void* out, int64_t out_nelem)
{
    if (!ctx) throw std::runtime_error("phdf5 read_whole: null ctx");
    if (!out) throw std::runtime_error("phdf5 read_whole: null output buffer");
    hid_t native = dt::h5_native_for_tag(dtype_tag);
    if (native < 0)
        throw std::runtime_error("phdf5 read_whole: unsupported dtype_tag " +
                                 std::to_string(dtype_tag));
    hid_t dset = open_dataset_ro(ctx, ds_name);
    hid_t space = H5Dget_space(dset);
    if (space < 0) throw_ds_err("read_whole", "H5Dget_space", ds_name);
    const hssize_t npoints = H5Sget_simple_extent_npoints(space);
    H5Sclose(space);
    if (npoints < 0)
        throw_ds_err("read_whole", "H5Sget_simple_extent_npoints", ds_name);
    if ((int64_t)npoints != out_nelem) {
        throw std::runtime_error(
            "phdf5 read_whole: dataset '" + ds_name + "' holds " +
            std::to_string((long long)npoints) + " elements; buffer sized for " +
            std::to_string((long long)out_nelem));
    }

    const size_t total_bytes =
        static_cast<size_t>(npoints) * static_cast<size_t>(H5Tget_size(native));
    bool use_rank0_bcast = (ctx->world_size > 1);
    if (use_rank0_bcast && ctx->coll_metadata) {
        hid_t dcpl = H5Dget_create_plist(dset);
        if (dcpl >= 0) {
            if (H5Pget_layout(dcpl) == H5D_CHUNKED) use_rank0_bcast = false;
            H5Pclose(dcpl);
        } else {
            use_rank0_bcast = false;
        }
    }
    const auto native_t0 = ctx->timing_enabled
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    herr_t st = 0;
    if (use_rank0_bcast) {
        int read_ok = 1;
        if (ctx->rank == 0) {
            st = H5Dread(dset, native, H5S_ALL, H5S_ALL, ctx->dxpl_indep, out);
            read_ok = (st >= 0) ? 1 : 0;
        }
        MPI_Bcast(&read_ok, 1, MPI_INT, 0, ctx->comm);
        if (!read_ok) {
            st = -1;
        } else if (total_bytes > 0) {
            constexpr size_t kMaxBcastChunk = size_t{1} << 30;
            auto* dst = static_cast<char*>(out);
            for (size_t sent = 0; sent < total_bytes; ) {
                const int chunk = static_cast<int>(
                    std::min(kMaxBcastChunk, total_bytes - sent));
                if (MPI_Bcast(dst + sent, chunk, MPI_BYTE, 0, ctx->comm) != MPI_SUCCESS)
                    throw_ds_err("read_whole", "MPI_Bcast", ds_name);
                sent += static_cast<size_t>(chunk);
            }
        }
    } else {
        st = H5Dread(dset, native, H5S_ALL, H5S_ALL, ctx->dxpl_indep, out);
    }
    if (ctx->timing_enabled && st >= 0) {
        ctx->read_calls.fetch_add(1, std::memory_order_relaxed);
        ctx->read_bytes.fetch_add(static_cast<uint64_t>(total_bytes),
                                  std::memory_order_relaxed);
        ctx->read_ns.fetch_add(static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - native_t0).count()),
            std::memory_order_relaxed);
    }
    if (st < 0) throw_ds_err("read_whole", "H5Dread", ds_name);
}

void close_ctx(PhdfCtx* ctx, int64_t* timing_out)
{
    if (!ctx) return;
    if (!unregister_live_ctx(ctx)) {
        std::fprintf(stderr,
            "[phdf5 ERROR rank=-1] phdf5 close: stale or foreign ctx handle "
            "-- double close or stream race.  got=%p.\n",
            (const void*)ctx);
        std::fflush(stderr);
        return;
    }

    if (ctx->writer_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(ctx->queue_mu);
            ctx->shutdown_flag = true;
        }
        ctx->queue_cv.notify_all();
        ctx->writer_thread.join();
    }

    if (timing_out) {
        timing_out[0] = static_cast<int64_t>(ctx->read_calls.load());
        timing_out[1] = static_cast<int64_t>(ctx->read_bytes.load());
        timing_out[2] = static_cast<int64_t>(ctx->read_ns.load());
        timing_out[3] = static_cast<int64_t>(ctx->write_calls.load());
        timing_out[4] = static_cast<int64_t>(ctx->write_bytes.load());
        timing_out[5] = static_cast<int64_t>(ctx->write_ns.load());
    }

    auto closed_ok = [ctx](herr_t st, const char* what) {
        if (st >= 0) return;
        std::fprintf(stderr,
            "[phdf5 ERROR rank=%d] %s failed while closing '%s'; data may "
            "not have reached the file\n",
            ctx->rank, what, ctx->path.c_str());
        std::fflush(stderr);
    };
    {
        std::lock_guard<std::mutex> g(ctx->datasets_mu);
        std::vector<std::string> names;
        names.reserve(ctx->open_datasets.size());
        for (const auto& kv : ctx->open_datasets) names.push_back(kv.first);
        std::sort(names.begin(), names.end());
        for (const auto& name : names) {
            hid_t dset = ctx->open_datasets[name];
            if (dset >= 0) closed_ok(H5Dclose(dset), "H5Dclose");
        }
        ctx->open_datasets.clear();
    }

    if (ctx->file_id >= 0) closed_ok(H5Fclose(ctx->file_id), "H5Fclose");
#if LRX_LEG_DEVICE
    // Drain any in-flight async H2D/D2H transfers on ctx->stream (e.g. from a
    // synchronous ReadSlabsImpl using ctx->read_buf) BEFORE destroying GPU
    // events/stream or freeing host pinned staging buffers.
    if (ctx->stream) {
        const lrx::gpu::Error st = lrx::gpu::stream_synchronize(ctx->stream);
        if (st != lrx::gpu::kSuccess) {
            std::fprintf(stderr,
                "[phdf5 ERROR rank=%d] " LRX_GPU_API "StreamSynchronize(close_ctx) "
                "failed while closing '%s': %s\n",
                ctx->rank, ctx->path.c_str(), lrx::gpu::error_string(st));
            std::fflush(stderr);
        }
    }
#endif
    release_plists_and_gpu(ctx);

    staging_free(ctx->pinned_buf);
    ctx->pinned_buf = nullptr;
    ctx->pinned_capacity.store(0, std::memory_order_release);
    release_read_reservation(ctx);
    staging_free(ctx->read_buf);
    ctx->read_buf = nullptr;
    ctx->read_capacity.store(0, std::memory_order_release);

    if (ctx->owns_comm && ctx->comm != MPI_COMM_NULL) {
        MPI_Comm_free(&ctx->comm);
    }
    delete ctx;
}

// -----------------------------------------------------------------
//  Posted control registry (ctx.h POSTED CONTROL)
// -----------------------------------------------------------------
namespace {
std::mutex g_control_mu;
std::map<std::pair<uint64_t, int64_t>, std::vector<int64_t>> g_controls;
}  // namespace

int post_control(uint64_t addr, int64_t kind, const int64_t* v, int64_t n)
{
    std::lock_guard<std::mutex> lock(g_control_mu);
    auto key = std::make_pair(addr, kind);
    if (g_controls.count(key)) return 1;
    g_controls.emplace(key, std::vector<int64_t>(v, v + (n > 0 ? n : 0)));
    return 0;
}

bool retract_control(uint64_t addr, int64_t kind)
{
    std::lock_guard<std::mutex> lock(g_control_mu);
    return g_controls.erase(std::make_pair(addr, kind)) > 0;
}

bool take_control(uint64_t addr, int64_t kind, std::vector<int64_t>* out,
                  std::string* err)
{
    std::lock_guard<std::mutex> lock(g_control_mu);
    auto it = g_controls.find(std::make_pair(addr, kind));
    if (it == g_controls.end()) {
        std::ostringstream os;
        os << "GATE phdf5_posted_control: got: no control posted for kind " << kind
           << " at buffer 0x" << std::hex << addr << std::dec << " ("
           << g_controls.size() << " pending); want: SlabIO's post for this "
           << "call's own buffer (alias not honoured or missing post)";
        *err = os.str();
        return false;
    }
    *out = std::move(it->second);
    g_controls.erase(it);
    return true;
}

size_t pending_controls()
{
    std::lock_guard<std::mutex> lock(g_control_mu);
    return g_controls.size();
}

}  // namespace lorrax_ffi::phdf5
