// elpa/eigh_ffi.cc -- XLA FFI handler for ELPA's Hermitian eigensolver on the ROCM leg:
// the ONE-stage path only (GPU tridiagonalization, GPU divide-and-conquer, GPU
// back-transformation), ELPA 2026.02.001 built by config/frontier/build_elpa_hip.sh.
// ELPA's two-stage path is unreachable: the handle is pinned to ELPA_SOLVER_1STAGE and
// read back after setup, and every call refuses ELPA_FORCE_* environment variables
// (ELPA lets them override any elpa_set at each read).  Two-stage was slower everywhere
// measured and returns non-orthonormal eigenvectors on the 4x4 grid at n >= 47104
// (ELPA_TWO_STAGE_UPSTREAM_REPORT.md).
//
// Operand contract (distrib_la._elpa; relabeled block-cyclic layout, distrib_la._cyclic):
//   A (input):   the rank's (N/p, N/p) block, LOCALLY TRANSPOSED by the Python
//                wrapper, i.e. column-major bytes; read as ELPA's block-cyclic
//                local array with tile nb | N/p on the p x p grid, so ELPA
//                solves Pi A Pi^T.  Never written (copied into the workspace).
//   W (output):  (N,) real eigenvalues, ascending, replicated -- ELPA writes
//                them on the device (device-pointer API).
//   Q (output):  ELPA's local eigenvector array (col-major, lld = N/p): rows
//                in A's order, columns block-cyclic (the wrapper permutes them).
//   WS (output): u8 workspace, an XLA buffer: [ELPA's device pool | rocBLAS regions].
//   A_io (output, ALIASED to A): ELPA's input, destroyed in place.  A is the wrapper's
//                transposed temporary (input_output_aliases {0: 3}), never the caller's.
//
// Grid: ELPA takes the process coordinates explicitly.  Rank r of the mesh's
// MPI mesh context (cpp/mesh/; JAX process index, mesh shard (r / q, r % q)) is ELPA process
// (row r / q, col r % q) on a parent communicator in JAX rank order -- the
// mapping the standalone benchmark validated (ELPA_ROCM_REPORT.md).
//
// Device memory.  ELPA allocates every buffer through hipMallocFromC, which
// the build patch (config/frontier/build_elpa_hip.sh) routes to
// lorrax_elpa_set_device_allocator.  During the solve this handler installs a
// first-fit allocator over the workspace's pool region (buffers of at least
// n * 64 elements; smaller ones are device mallocs, see kSmallMin), so ELPA's large buffers are
// XLA's (in memory_analysis, inside the arena); past its end the allocator
// falls back to a device malloc (counted; LORRAX_DEBUG_PRINT=1 prints it).
// The free callback synchronizes the device first: hipFree does, and ELPA
// relies on that before a buffer is reused.  The ELPA handle (GPU setup:
// BLAS handles, streams) is created once per (context, N, nb, dtype) with the
// hook UNSET, so its persistent allocations never land in a per-call buffer.
//
// rocBLAS / rocSOLVER.  ELPA creates 2 * omp_get_max_threads() (+1 measured) rocBLAS
// handles per object; the patched library records them (lorrax_elpa_rocblas_handles).
// At creation each is detached (rocblas_set_workspace(h, nullptr, 0): its 32 MiB default
// is freed).  For each solve every handle of the object gets a user-owned region of the
// workspace's tail (BLAS handle 0: rb_back_bytes, solver handle 0 -- rocsolver stedc --
// rb_stedc_bytes, every other handle rb_other_bytes; distrib_la._elpa.rocblas_regions)
// and is detached again after it, so rocBLAS holds no device memory between calls.  A
// region too small makes rocBLAS/rocSOLVER return rocblas_status_memory_error without
// computing; ELPA drops most statuses, so the patched library counts every failed status
// (lorrax_elpa_gpu_status) and this handler refuses any solve during which the count
// moved: never a silent result.
//
// Threads: ELPA's OpenMP regions run with omp_threads = the process's CPU
// affinity count capped by its OpenMP runtime's maximum for float64, and 1 for
// complex128 (the configuration measured and gated; ELPA_ROCM_REPORT.md).
#include "../common/ctx_registry.h"
#include "../common/mkl_thread_pin.h"

#include <sched.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <tuple>
#include <utility>
#include <vector>

#include <mpi.h>
#include "../common/gpu_runtime.h"
#include "../common/gpu_blas.h"
#include <elpa/elpa.h>

#include "xla/ffi/api/ffi.h"
#include "../common/ffi_helpers.h"
#include "../mesh/ctx.h"

extern "C" {
typedef int (*lorrax_elpa_alloc_fn)(void** ptr, std::size_t bytes, void* ctx);
typedef int (*lorrax_elpa_free_fn)(void* ptr, void* ctx);
// Exported by the patched libelpa (config/frontier/build_elpa_hip.sh, patches 1 and 2).
void lorrax_elpa_set_device_allocator(lorrax_elpa_alloc_fn, lorrax_elpa_free_fn, void*);
void lorrax_elpa_gpu_status(long* failures, long* degraded, int* last_status);
int lorrax_elpa_rocblas_handles(void** handles, int* kinds, int cap);
}

namespace lorrax_ffi::elpa_ffi {

namespace ffi = ::xla::ffi;

static double now_s() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
//  The pool & per-Handle persistent small-buffer slab: first-fit with coalescing.
// ---------------------------------------------------------------------------
constexpr std::size_t kAlign = 256;
// Allocations below compute_small_cap(n, local, itemsize) are served from the Handle's
// persistent SmallSlab (outside XLA's per-call workspace), never from per-call pool blocks.
// Capping small_cap by max(kSmallMin, local_matrix_bytes / 4) prevents large-P (e.g. P=4096)
// small local tiles from bypassing XLA's workspace pool and leaking multi-GB slabs.
constexpr std::size_t kSmallMin = std::size_t(1) << 20;
constexpr std::size_t kSmallPerRow = 64;
constexpr std::size_t kSmallSlabMin = std::size_t(16) << 20;

static bool checked_mul_size(std::size_t a, std::size_t b, std::size_t* out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) return false;
    *out = a * b;
    return true;
}

static std::size_t compute_small_cap(int64_t n, int64_t local, std::size_t itemsize) {
    std::size_t small_cap = kSmallMin;
    std::size_t row_cap = 0;
    if (checked_mul_size(static_cast<std::size_t>(n), kSmallPerRow * itemsize, &row_cap)) {
        small_cap = std::max(kSmallMin, row_cap);
    }
    std::size_t local_elems = 0, local_matrix_bytes = 0;
    if (checked_mul_size(static_cast<std::size_t>(local),
                         static_cast<std::size_t>(local), &local_elems) &&
        checked_mul_size(local_elems, itemsize, &local_matrix_bytes)) {
        small_cap = std::min(small_cap, std::max(kSmallMin, local_matrix_bytes / 4));
    }
    return small_cap;
}

// Synchronize the device before reclaiming quarantined pending_free_ spans mid-solve.
// ELPA owns internal RCCL and custom HIP streams outside XLA's stream and H->rb handles;
// reclaiming on a partial stream set risks GPU use-before-complete corruption. Reclaim is a
// cold-path fallback only when the workspace pool needs coalescing under pressure.
static lrx::gpu::Error sync_reclaim_streams(
    const std::vector<lrx::blas::Handle>* rb_handles, lrx::gpu::Stream xla_stream) {
    (void)rb_handles;
    (void)xla_stream;
    return LRX_GPU_SYM(DeviceSynchronize)();
}

static void coalesce_span(std::map<std::size_t, std::size_t>& free_map,
                          std::size_t off, std::size_t sz) {
    auto nx = free_map.lower_bound(off);
    if (nx != free_map.end() && off + sz == nx->first) {
        sz += nx->second;
        nx = free_map.erase(nx);
    }
    if (nx != free_map.begin()) {
        auto pv = std::prev(nx);
        if (pv->first + pv->second == off) {
            pv->second += sz;
            return;
        }
    }
    free_map[off] = sz;
}

struct SmallSlab {
    char* base = nullptr;
    std::size_t size = 0;
    std::map<std::size_t, std::size_t> free_;
    std::vector<std::pair<std::size_t, std::size_t>> pending_free_;
    std::map<void*, std::size_t> live_;
    std::size_t used = 0;
    std::size_t hw = 0;
    long hits = 0;
    long misses = 0;

    SmallSlab() = default;
    SmallSlab(const SmallSlab&) = delete;
    SmallSlab& operator=(const SmallSlab&) = delete;
    SmallSlab(SmallSlab&& o)
        : base(o.base), size(o.size), free_(std::move(o.free_)),
          pending_free_(std::move(o.pending_free_)), live_(std::move(o.live_)),
          used(o.used), hw(o.hw), hits(o.hits), misses(o.misses) {
        o.base = nullptr;
        o.size = 0;
        o.used = 0;
        o.hw = 0;
        o.hits = 0;
        o.misses = 0;
    }
    SmallSlab& operator=(SmallSlab&& o) {
        if (this != &o) {
            release();
            base = o.base;
            size = o.size;
            free_ = std::move(o.free_);
            pending_free_ = std::move(o.pending_free_);
            live_ = std::move(o.live_);
            used = o.used;
            hw = o.hw;
            hits = o.hits;
            misses = o.misses;
            o.base = nullptr;
            o.size = 0;
            o.used = 0;
            o.hw = 0;
            o.hits = 0;
            o.misses = 0;
        }
        return *this;
    }
    // Intentionally abandon (never call hipFree) in static teardown at __cxa_finalize,
    // matching Handle::h/comm; live releases run explicitly in purge_elpa_for_ctx
    // and move-assignment.
    ~SmallSlab() { abandon(); }

    void init(std::size_t bytes) {
        if (base != nullptr || bytes == 0) return;
        if (bytes > std::numeric_limits<std::size_t>::max() - (kAlign - 1)) return;
        const std::size_t aligned = (bytes + kAlign - 1) / kAlign * kAlign;
        void* p = nullptr;
        if (lrx::gpu::device_malloc(&p, aligned) == lrx::gpu::kSuccess && p != nullptr) {
            base = static_cast<char*>(p);
            size = aligned;
            free_.clear();
            pending_free_.clear();
            live_.clear();
            free_[0] = aligned;
            used = 0;
            hw = 0;
        }
    }

    bool owns(void* p) const {
        if (base == nullptr || p == nullptr) return false;
        const auto addr = reinterpret_cast<std::uintptr_t>(p);
        const auto lo = reinterpret_cast<std::uintptr_t>(base);
        return addr >= lo && (addr - lo) < size;
    }

    void* take_free(std::size_t want) {
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second < want) continue;
            const std::size_t off = it->first, len = it->second;
            free_.erase(it);
            if (len > want) free_[off + want] = len - want;
            void* p = base + off;
            live_[p] = want;
            used += want;
            hw = std::max(hw, used);
            ++hits;
            return p;
        }
        return nullptr;
    }

    void* alloc(std::size_t want, const std::vector<lrx::blas::Handle>* rb_handles = nullptr,
                lrx::gpu::Stream xla_stream = nullptr) {
        if (base == nullptr || want > size) {
            ++misses;
            return nullptr;
        }
        if (void* p = take_free(want)) return p;
        if (!pending_free_.empty() && want <= size - used) {
            if (sync_reclaim_streams(rb_handles, xla_stream) != lrx::gpu::kSuccess) {
                ++misses;
                return nullptr;
            }
            reclaim_pending();
            if (void* p = take_free(want)) return p;
        }
        ++misses;
        return nullptr;
    }

    bool free_ptr(void* p) {
        if (!owns(p)) return false;
        auto it = live_.find(p);
        if (it != live_.end()) {
            const std::size_t len = it->second;
            live_.erase(it);
            used -= len;
            const std::size_t off = static_cast<std::size_t>(static_cast<char*>(p) - base);
            pending_free_.emplace_back(off, len);
        }
        return true;
    }

    void reclaim_pending() {
        for (const auto& span : pending_free_) coalesce_span(free_, span.first, span.second);
        pending_free_.clear();
    }

    void release() {
        if (base != nullptr) {
            (void)LRX_GPU_SYM(Free)(base);
            base = nullptr;
            size = 0;
        }
        free_.clear();
        pending_free_.clear();
        live_.clear();
        used = 0;
    }

    void abandon() {
        base = nullptr;
        size = 0;
        free_.clear();
        pending_free_.clear();
        live_.clear();
        used = 0;
    }
};

struct Pool {
    char* base = nullptr;
    std::size_t size = 0;
    SmallSlab* small_slab = nullptr;
    const std::vector<lrx::blas::Handle>* rb_handles = nullptr;
    lrx::gpu::Stream stream = nullptr;
    std::map<std::size_t, std::size_t> free_;      // offset -> length
    // Freed pooled spans awaiting one stream sync before reuse (avoids per-free DeviceSynchronize).
    std::vector<std::pair<std::size_t, std::size_t>> pending_free_;
    std::map<void*, std::pair<std::size_t, bool>> live;   // ptr -> (bytes, pooled)
    std::size_t used = 0, hw = 0, fb_bytes = 0, fb_hw = 0, small = 0, small_hw = 0;
    long fallbacks = 0, allocs = 0;
    std::size_t small_cap = kSmallMin;
    std::mutex mu;
    Pool(void* b, std::size_t n, std::size_t cap, SmallSlab* slab = nullptr,
         const std::vector<lrx::blas::Handle>* rb = nullptr, lrx::gpu::Stream s = nullptr)
        : base(static_cast<char*>(b)), size(n), small_slab(slab), rb_handles(rb), stream(s),
          small_cap(std::max(kSmallMin, cap)) {
        if (n) free_[0] = n;
    }
};

static void coalesce_free_locked(Pool* P, std::size_t off, std::size_t sz) {
    coalesce_span(P->free_, off, sz);
}

static void* take_free_locked(Pool* P, std::size_t want) {
    for (auto it = P->free_.begin(); it != P->free_.end(); ++it) {
        if (it->second < want) continue;
        const std::size_t off = it->first, len = it->second;
        P->free_.erase(it);
        if (len > want) P->free_[off + want] = len - want;
        void* p = P->base + off;
        P->live[p] = {want, true};
        P->used += want;
        P->hw = std::max(P->hw, P->used);
        return p;
    }
    return nullptr;
}

static int pool_alloc(void** out, std::size_t bytes, void* vp) {
    auto* P = static_cast<Pool*>(vp);
    if (bytes > std::numeric_limits<std::size_t>::max() - (kAlign - 1)) return 0;
    std::size_t want = (bytes + kAlign - 1) / kAlign * kAlign;
    if (want == 0) want = kAlign;
    std::lock_guard<std::mutex> lk(P->mu);
    ++P->allocs;
    if (want < P->small_cap) {
        if (P->small_slab != nullptr) {
            if (void* p = P->small_slab->alloc(want, P->rb_handles, P->stream)) {
                *out = p;
                return 1;
            }
        }
        void* p = nullptr;
        if (lrx::gpu::device_malloc(&p, want) != lrx::gpu::kSuccess) return 0;
        P->live[p] = {want, false};
        P->small += want;
        P->small_hw = std::max(P->small_hw, P->small);
        *out = p;
        return 1;
    }
    if (void* p = take_free_locked(P, want)) {
        *out = p;
        return 1;
    }
    // Only synchronize active stream(s) when reclaiming quarantined pooled frees can fit `want`.
    if (!P->pending_free_.empty() && want <= P->size - P->used) {
        if (sync_reclaim_streams(P->rb_handles, P->stream) != lrx::gpu::kSuccess) return 0;
        for (const auto& span : P->pending_free_) coalesce_free_locked(P, span.first, span.second);
        P->pending_free_.clear();
        if (void* p = take_free_locked(P, want)) {
            *out = p;
            return 1;
        }
    }
    void* p = nullptr;
    if (lrx::gpu::device_malloc(&p, want) != lrx::gpu::kSuccess) return 0;
    P->live[p] = {want, false};             // past the pool's end: counted fallback
    ++P->fallbacks;
    P->fb_bytes += want;
    P->fb_hw = std::max(P->fb_hw, P->fb_bytes);
    *out = p;
    return 1;
}

static int pool_free(void* p, void* vp) {
    if (p == nullptr) return 1;
    auto* P = static_cast<Pool*>(vp);
    bool do_gpu_free = false;
    {
        std::lock_guard<std::mutex> lk(P->mu);
        if (P->small_slab != nullptr && P->small_slab->free_ptr(p)) {
            return 1;
        }
        auto it = P->live.find(p);
        if (it == P->live.end()) {
            do_gpu_free = true;             // not ours: an allocation from before the hook
        } else {
            const auto [len, pooled] = it->second;
            P->live.erase(it);
            if (!pooled) {
                if (len < P->small_cap) P->small -= len; else P->fb_bytes -= len;
                do_gpu_free = true;
            } else {
                P->used -= len;
                const std::size_t off = static_cast<std::size_t>(static_cast<char*>(p) - P->base);
                P->pending_free_.emplace_back(off, len);
                return 1;
            }
        }
    }
    return do_gpu_free ? (LRX_GPU_SYM(Free)(p) == lrx::gpu::kSuccess) : 1;
}

// Intercepts sub-slice frees inside elpa_deallocate so interior slab pointers are never
// handed directly to hipFree before SmallSlab::release() frees the slab base pointer.
static int slab_teardown_free(void* p, void* vp) {
    if (p == nullptr) return 1;
    auto* slab = static_cast<SmallSlab*>(vp);
    if (slab != nullptr && slab->free_ptr(p)) return 1;
    return LRX_GPU_SYM(Free)(p) == lrx::gpu::kSuccess;
}

// Installs the pool for one solve; always uninstalls.
struct PoolScope {
    explicit PoolScope(Pool* p) { lorrax_elpa_set_device_allocator(pool_alloc, pool_free, p); }
    ~PoolScope() { lorrax_elpa_set_device_allocator(nullptr, nullptr, nullptr); }
};

// ---------------------------------------------------------------------------
//  ELPA handles: one per (context, N, nb, complex), created collectively on
//  first use and bounded per-MeshCtx* by a collective-safe LRU cap (default 8
//  at P < 64, 4 at 64 <= P < 1024, 2 at P >= 1024; env LORRAX_ELPA_HANDLE_CACHE_MAX >= 1).
// ---------------------------------------------------------------------------
static constexpr std::size_t kMaxHandlesPerCtx = 8;

static std::size_t default_max_handles_per_ctx(int nprocs) {
    if (nprocs >= 1024) return 2;
    if (nprocs >= 64) return 4;
    return kMaxHandlesPerCtx;
}

static std::size_t max_handles_per_ctx(int nprocs = 1) {
    const std::size_t base = default_max_handles_per_ctx(nprocs);
    const char* env = std::getenv("LORRAX_ELPA_HANDLE_CACHE_MAX");
    if (!env || !*env) return base;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || (end && *end != '\0')) return base;
    return static_cast<std::size_t>(std::max<long>(1L, v));
}

static bool has_openmp_build() {
#ifdef LORRAX_ELPA_HAS_OPENMP
    return (LORRAX_ELPA_HAS_OPENMP) != 0;
#else
    return true;
#endif
}

static void try_set_int(elpa_t h, const char* k, int v) {
    int err = ELPA_OK;
    elpa_set(h, k, v, &err);
}

static bool agree_any_error(MPI_Comm comm, bool local_fail, int* mpi_rc_out = nullptr) {
    int flag = local_fail ? 1 : 0;
    const int rc = MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_LOR, comm);
    if (mpi_rc_out) *mpi_rc_out = rc;
    return rc != MPI_SUCCESS || flag != 0;
}

static bool mpi_is_finalized() {
    using finalized_fn = int (*)(int*);
    static const auto fn_finalized = reinterpret_cast<finalized_fn>(
        lorrax_ffi::mklpin::resolve_sym("MPI_Finalized"));
    int finalized = 0;
    if (fn_finalized) (void)fn_finalized(&finalized);
    return finalized != 0;
}

struct Handle {
    elpa_t h = nullptr;
    MPI_Comm comm = MPI_COMM_NULL;
    std::vector<lrx::blas::Handle> rb;  // this object's rocBLAS handles, creation order
    std::vector<int> rb_kind;           // 0 BLAS, 1 solver (rocsolverCreateFromC)
    SmallSlab small_slab;               // persistent scratch slab for < small_cap allocations
    uint64_t last_used = 0;             // monotonic per-MeshCtx* logical clock (rank-identical)

    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&&) = default;
    Handle& operator=(Handle&&) = default;
    ~Handle() = default;
};

// The registry's handles (creation order) and kinds, dynamically sized (no fixed cap).
static int rb_registry(std::vector<lrx::blas::Handle>* hs, std::vector<int>* kinds) {
    constexpr int kMaxGrowthCap = 1 << 20;
    int cap = 64;
    std::vector<void*> h;
    std::vector<int> k;
    int n = 0;
    for (;;) {
        h.resize(static_cast<std::size_t>(cap));
        k.resize(static_cast<std::size_t>(cap));
        n = lorrax_elpa_rocblas_handles(h.data(), k.data(), cap);
        if (n < 0) { n = 0; break; }
        if (n < cap || cap >= kMaxGrowthCap) break;
        cap = (n > cap) ? std::min(n + 1, kMaxGrowthCap) : std::min(cap * 2, kMaxGrowthCap);
    }
    const int take = std::min(n, cap);
    hs->clear();
    kinds->clear();
    hs->reserve(static_cast<std::size_t>(take));
    kinds->reserve(static_cast<std::size_t>(take));
    for (int i = 0; i < take; ++i) {
        hs->push_back(static_cast<lrx::blas::Handle>(h[static_cast<std::size_t>(i)]));
        kinds->push_back(k[static_cast<std::size_t>(i)]);
    }
    return take;
}

// Returns a handle to rocBLAS management with no memory (its managed buffer is freed).
static bool rb_detach(lrx::blas::Handle h) {
    return lrx::blas::set_workspace(h, nullptr, 0) == lrx::blas::kSuccess;
}
// Lock order: ALWAYS g_call_mu -> g_mu.
// g_call_mu serializes ELPA solves against each other (protecting the process-global
// lorrax_elpa_set_device_allocator hook, lorrax_elpa_gpu_status counters, and Handle* H)
// and against purge_elpa_for_ctx so a cached Handle* is never destroyed mid-solve.
static std::mutex g_call_mu;
static std::mutex g_mu;
static std::map<std::tuple<const void*, int64_t, int64_t, bool>, Handle> g_handles;
static std::map<lrx::blas::Handle, bool> g_rb_owned;   // every rocBLAS handle some Handle owns
static std::map<const void*, MPI_Comm> g_comms;
static std::map<const void*, uint64_t> g_ctx_seq;
static std::once_flag g_init;
static int g_init_status = ELPA_ERROR;

static void destroy_handle_locked(Handle& H, bool finalized) {
    const bool blas_ok = lrx::blas::available();
    for (lrx::blas::Handle rh : H.rb) {
        if (blas_ok) (void)rb_detach(rh);
        g_rb_owned.erase(rh);
    }
    H.rb.clear();
    H.rb_kind.clear();
    if (!finalized && H.h != nullptr) {
        lorrax_elpa_set_device_allocator(nullptr, slab_teardown_free, &H.small_slab);
        int e2 = 0;
        elpa_deallocate(H.h, &e2);
        lorrax_elpa_set_device_allocator(nullptr, nullptr, nullptr);
    }
    H.h = nullptr;
    if (!finalized) {
        H.small_slab.release();
    } else {
        H.small_slab.abandon();
    }
}

static void purge_elpa_for_ctx(lorrax_ffi::mesh::MeshCtx* ctx) {
    using comm_free_fn = int (*)(MPI_Comm*);
    static const auto fn_comm_free = reinterpret_cast<comm_free_fn>(
        lorrax_ffi::mklpin::resolve_sym("MPI_Comm_free"));
    const bool finalized = mpi_is_finalized();
    const void* ctx_ptr = static_cast<const void*>(ctx);

    std::scoped_lock lk(g_call_mu, g_mu);
    for (auto it = g_handles.begin(); it != g_handles.end(); ) {
        if (std::get<0>(it->first) == ctx_ptr) {
            destroy_handle_locked(it->second, finalized);
            it = g_handles.erase(it);
        } else {
            ++it;
        }
    }
    g_ctx_seq.erase(ctx_ptr);
    auto cit = g_comms.find(ctx_ptr);
    if (cit != g_comms.end()) {
        if (!finalized && cit->second != MPI_COMM_NULL && fn_comm_free) {
            (void)fn_comm_free(&cit->second);
        }
        g_comms.erase(cit);
    }
}

static int affinity_threads() {
    using max_threads_fn = int (*)();
    static const auto get_max = reinterpret_cast<max_threads_fn>(
        lorrax_ffi::mklpin::resolve_sym("omp_get_max_threads"));
    // ELPA validates this option against its OpenMP maximum, not CPU affinity.
    // With no mapped query, retain ELPA's sequential default.
    const int maximum = get_max ? std::max(1, get_max()) : 1;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return maximum;
    return std::max(1, std::min(maximum, CPU_COUNT(&set)));
}

static int get_int_opt(elpa_t h, const char* k, int fallback = -1) {
    int val = fallback, err = ELPA_OK;
    elpa_get(h, k, &val, &err);
    return (err == ELPA_OK) ? val : fallback;
}

static std::string set_int(elpa_t h, const char* k, int v) {
    int err = ELPA_OK;
    elpa_set(h, k, v, &err);
    if (err != ELPA_OK) {
        std::ostringstream os;
        os << "elpa_set(" << k << "=" << v << "): " << elpa_strerr(err);
        return os.str();
    }
    return "";
}

// ELPA_FORCE_<option> overrides any elpa_set value at every read (elpa_index.c); one
// could re-select the two-stage solver or move kernels to the host.  Refused.
static std::string forced_option() {
    for (char** e = ::environ; e && *e; ++e)
        if (std::strncmp(*e, "ELPA_FORCE_", 11) == 0) return std::string(*e);
    return "";
}

static ffi::Error get_handle(lorrax_ffi::mesh::MeshCtx* ctx, int64_t n, int64_t nb,
                             bool cplx, Handle** out) {
    static std::once_flag g_cleanup_reg;
    std::call_once(g_cleanup_reg, [] {
        lorrax_ffi::mesh::register_mesh_cleanup_hook(&purge_elpa_for_ctx);
    });
    std::lock_guard<std::mutex> lk(g_mu);
    const void* ctx_ptr = static_cast<const void*>(ctx);
    const auto key = std::make_tuple(ctx_ptr, n, nb, cplx);
    auto it = g_handles.find(key);
    if (it != g_handles.end()) {
        it->second.last_used = ++g_ctx_seq[ctx_ptr];
        *out = &it->second;
        return ffi::Error::Success();
    }

    std::call_once(g_init, [] { g_init_status = elpa_init(ELPA_API_VERSION); });
    if (agree_any_error(ctx->comm, g_init_status != ELPA_OK)) {
        return ffi::Error(
            ffi::ErrorCode::kInternal,
            g_init_status != ELPA_OK
                ? "elpa.eigh: elpa_init(ELPA_API_VERSION) failed (library/header mismatch)"
                : "elpa.eigh: peer rank failed elpa_init(ELPA_API_VERSION)");
    }
    auto c = g_comms.find(ctx_ptr);
    if (c == g_comms.end()) {
        MPI_Comm jc = MPI_COMM_NULL;    // the context's ranks in JAX order
        if (MPI_Comm_split(ctx->comm, 0, ctx->rank, &jc) != MPI_SUCCESS)
            return ffi::Error(ffi::ErrorCode::kInternal, "elpa.eigh: MPI_Comm_split failed");
        c = g_comms.emplace(ctx_ptr, jc).first;
    }

    // Collective-safe per-MeshCtx* LRU eviction BEFORE creating a new handle (under
    // g_call_mu -> g_mu): strictly scoped to ctx_ptr, ordered by rank-identical logical
    // clock g_ctx_seq[ctx_ptr] with deterministic (n, nb, cplx) tie-break, and guarded by
    // !finalized + slab_teardown_free during elpa_deallocate.
    const int nprocs = std::max(1, ctx->p * ctx->q);
    const std::size_t max_cap = max_handles_per_ctx(nprocs);
    const bool finalized = mpi_is_finalized();
    for (;;) {
        std::size_t ctx_count = 0;
        auto victim = g_handles.end();
        for (auto hit = g_handles.begin(); hit != g_handles.end(); ++hit) {
            if (std::get<0>(hit->first) != ctx_ptr) continue;
            ++ctx_count;
            if (victim == g_handles.end() ||
                std::make_tuple(hit->second.last_used,
                                std::get<1>(hit->first),
                                std::get<2>(hit->first),
                                std::get<3>(hit->first)) <
                std::make_tuple(victim->second.last_used,
                                std::get<1>(victim->first),
                                std::get<2>(victim->first),
                                std::get<3>(victim->first))) {
                victim = hit;
            }
        }
        if (ctx_count < max_cap || victim == g_handles.end()) break;
        destroy_handle_locked(victim->second, finalized);
        g_handles.erase(victim);
    }

    auto abort_handle_create = [&](elpa_t& h_ref, Handle& H_ref,
                                   const std::string& err_msg,
                                   const char* fallback_msg) -> ffi::Error {
        const bool fin = mpi_is_finalized();
        const bool blas_ok = lrx::blas::available();
        for (lrx::blas::Handle rh : H_ref.rb) {
            if (blas_ok) (void)rb_detach(rh);
        }
        elpa_t target_h = (H_ref.h != nullptr) ? H_ref.h : h_ref;
        if (!fin && target_h != nullptr) {
            lorrax_elpa_set_device_allocator(nullptr, slab_teardown_free, &H_ref.small_slab);
            int e2 = 0;
            elpa_deallocate(target_h, &e2);
            lorrax_elpa_set_device_allocator(nullptr, nullptr, nullptr);
        }
        h_ref = nullptr;
        H_ref.h = nullptr;
        if (!fin) H_ref.small_slab.release();
        else H_ref.small_slab.abandon();
        if (!err_msg.empty())
            return ffi::Error(ffi::ErrorCode::kInternal, "elpa.eigh: " + err_msg);
        return ffi::Error(ffi::ErrorCode::kInternal, fallback_msg);
    };

    const int p = ctx->p, q = ctx->q;
    const int local = static_cast<int>(n / p);
    std::string e;
    Handle H;
    H.comm = c->second;
    int dev = 0;
    if (lrx::gpu::get_device(&dev) != lrx::gpu::kSuccess) e = "get_device failed";
    int err = ELPA_OK;
    elpa_t h = nullptr;
    if (e.empty()) {
        h = elpa_allocate(&err);
        if (h == nullptr || err != ELPA_OK) {
            h = nullptr;
            e = "elpa_allocate failed";
        }
    }
    if (e.empty()) {
        const std::pair<const char*, int> pre[] = {
            {"na", (int) n}, {"nev", (int) n}, {"local_nrows", local}, {"local_ncols", local},
            {"nblk", (int) nb}, {"mpi_comm_parent", (int) MPI_Comm_c2f(c->second)},
            {"process_row", ctx->rank / q}, {"process_col", ctx->rank % q}};
        for (const auto& kv : pre) if (e.empty()) e = set_int(h, kv.first, kv.second);
    }
    // Collective gate BEFORE elpa_setup(h) (which enters MPI collectives on c->second):
    // if any rank failed local setup, abort cleanly on all ranks instead of deadlocking.
    if (agree_any_error(c->second, !e.empty())) {
        return abort_handle_create(h, H, e, "elpa.eigh: peer rank failed pre-setup");
    }
    if (elpa_setup(h) != ELPA_OK) e = "elpa_setup failed";
    if (e.empty()) {
        const std::pair<const char*, int> post[] = {
            {"solver", ELPA_SOLVER_1STAGE}, {"amd-gpu", 1}, {"use_gpu_id", dev}};
        for (const auto& kv : post) if (e.empty()) e = set_int(h, kv.first, kv.second);
        if (e.empty()) {
            // Explicitly request GPU execution for all 1-stage phases + GPU CCL (RCCL).
            try_set_int(h, "gpu_tridiag", 1);
            try_set_int(h, "gpu_solve_tridi", 1);
            try_set_int(h, "gpu_trans_ev", 1);
            if (!has_openmp_build()) {
                try_set_int(h, "gpu_ccl", 1);
                try_set_int(h, "use_ccl", 1);
            }
        }
    }
    // omp_threads is only mutable when ELPA is built with OpenMP (LORRAX_ELPA_OPENMP=1).
    // In non-OpenMP RCCL builds (--disable-openmp), "omp_threads" may be absent or read-only
    // at 1; never fail or warn when ELPA is configured without OpenMP.
    int cur_omp = 1;
    int omp_gerr = ELPA_OK;
    if (e.empty()) {
        elpa_get(h, "omp_threads", &cur_omp, &omp_gerr);
        if (omp_gerr == ELPA_OK) {
            const int want_omp = cplx ? 1 : affinity_threads();
            if (want_omp != cur_omp) {
                int serr = ELPA_OK;
                elpa_set(h, "omp_threads", want_omp, &serr);
                if (serr == ELPA_OK) {
                    cur_omp = want_omp;
                } else {
                    int after_omp = 0, aerr = ELPA_OK;
                    elpa_get(h, "omp_threads", &after_omp, &aerr);
                    if (aerr == ELPA_OK && after_omp >= 1) {
                        cur_omp = after_omp;
                    } else {
                        std::ostringstream os;
                        os << "elpa_set(omp_threads=" << want_omp << "): " << elpa_strerr(serr);
                        e = os.str();
                    }
                }
            }
        }
    }
    if (e.empty()) {
        int got = -1, gerr = ELPA_OK;
        elpa_get(h, "solver", &got, &gerr);
        if (gerr != ELPA_OK || got != ELPA_SOLVER_1STAGE)
            e = "the handle's solver reads back as " + std::to_string(got) +
                ", not ELPA_SOLVER_1STAGE (two-stage is not supported)";
    }
    // Collective gate BEFORE elpa_setup_gpu(h) (which initializes RCCL/GPU collectives):
    // if any rank failed elpa_setup or post-setup options, abort on all ranks together.
    if (agree_any_error(c->second, !e.empty())) {
        return abort_handle_create(h, H, e, "elpa.eigh: peer rank failed post-setup");
    }
    std::vector<lrx::blas::Handle> before, after;
    std::vector<int> kb, ka;
    rb_registry(&before, &kb);
    if (elpa_setup_gpu(h) != ELPA_OK) e = "elpa_setup_gpu failed";
    int got_amd_gpu = -1, got_tridiag = -1, got_solve_tridi = -1, got_trans_ev = -1, got_gpu_ccl = -1;
    if (e.empty()) {
        got_amd_gpu = get_int_opt(h, "amd-gpu");
        got_tridiag = get_int_opt(h, "gpu_tridiag");
        got_solve_tridi = get_int_opt(h, "gpu_solve_tridi");
        got_trans_ev = get_int_opt(h, "gpu_trans_ev");
        got_gpu_ccl = get_int_opt(
            h, "use_ccl",
            get_int_opt(h, "gpu_ccl", get_int_opt(h, "use_gpu_ccl", get_int_opt(h, "rccl"))));
        if (got_amd_gpu == 0) {
            e = "the handle's amd-gpu reads back as 0 after elpa_setup_gpu (host fallback refused)";
        } else if (got_tridiag == 0 || got_solve_tridi == 0 || got_trans_ev == 0) {
            e = "1-stage GPU phase disabled after elpa_setup_gpu (gpu_tridiag=" +
                std::to_string(got_tridiag) + " gpu_solve_tridi=" +
                std::to_string(got_solve_tridi) + " gpu_trans_ev=" +
                std::to_string(got_trans_ev) + "; host fallback refused)";
        } else if (!has_openmp_build() && (p * q > 1) && got_gpu_ccl == 0) {
            e = "gpu_ccl reads back as 0 on RCCL build (host-MPI collective fallback refused)";
        }
    }
    H.h = h;
    bool detach_ok = true;
    if (e.empty()) {
        rb_registry(&after, &ka);
        for (std::size_t i = 0; i < after.size(); ++i) {
            if (g_rb_owned.count(after[i])) continue;      // another object's
            H.rb.push_back(after[i]);
            H.rb_kind.push_back(ka[i]);
            if (!rb_detach(after[i])) detach_ok = false;
        }
    }
    const bool create_failed = !e.empty() || !detach_ok;
    if (agree_any_error(c->second, create_failed)) {
        return abort_handle_create(
            h, H, e,
            !detach_ok
                ? "elpa.eigh: rocblas_set_workspace(h, nullptr, 0) failed at setup"
                : "elpa.eigh: peer rank failed handle initialization");
    }
    const std::size_t itemsize = cplx ? sizeof(std::complex<double>) : sizeof(double);
    const std::size_t small_cap = compute_small_cap(n, local, itemsize);
    std::size_t slab_bytes = kSmallSlabMin;
    std::size_t two_cap = 0;
    if (checked_mul_size(small_cap, std::size_t(2), &two_cap)) {
        slab_bytes = std::max(slab_bytes, two_cap);
    }
    H.small_slab.init(slab_bytes);
    if (ctx->rank == 0) {
        static std::once_flag g_log_init;
        std::call_once(g_log_init, [&] {
            std::fprintf(stderr,
                "[elpa.eigh] init: solver=1stage amd_gpu=%d gpu_tridiag=%d "
                "gpu_solve_tridi=%d gpu_trans_ev=%d gpu_ccl=%d omp_threads=%d "
                "rb_handles=%zu small_slab=%.1fMiB n=%lld nb=%lld %s\n",
                got_amd_gpu, got_tridiag, got_solve_tridi, got_trans_ev,
                got_gpu_ccl, (omp_gerr == ELPA_OK ? cur_omp : 0),
                H.rb.size(), H.small_slab.size / double(1 << 20),
                (long long) n, (long long) nb, cplx ? "c128" : "f64");
            if (got_tridiag == 0 || got_solve_tridi == 0 || got_trans_ev == 0) {
                std::fprintf(stderr,
                    "[elpa.eigh] WARNING: 1-stage GPU phase disabled after setup "
                    "(gpu_tridiag=%d gpu_solve_tridi=%d gpu_trans_ev=%d)\n",
                    got_tridiag, got_solve_tridi, got_trans_ev);
            }
        });
    }
    H.last_used = ++g_ctx_seq[ctx_ptr];
    for (lrx::blas::Handle rh : H.rb) g_rb_owned[rh] = true;
    auto& slot = g_handles[key];
    slot = std::move(H);
    *out = &slot;
    return ffi::Error::Success();
}

// The workspace tail's region for each of H's rocBLAS handles: BLAS handle 0 -> back,
// solver handle 0 -> stedc, every other -> other.  False if they do not fit in `room`.
static bool rb_layout(const Handle& H, std::size_t back, std::size_t stedc, std::size_t other,
                      std::size_t room, std::vector<std::size_t>* off, std::vector<std::size_t>* len,
                      std::size_t* need) {
    bool blas0 = false, solver0 = false;
    std::size_t at = 0;
    off->clear(); len->clear();
    for (std::size_t i = 0; i < H.rb.size(); ++i) {
        std::size_t b = other;
        if (H.rb_kind[i] == 0 && !blas0) { b = back; blas0 = true; }
        else if (H.rb_kind[i] == 1 && !solver0) { b = stedc; solver0 = true; }
        if (b > std::numeric_limits<std::size_t>::max() - (kAlign - 1)) {
            *need = std::numeric_limits<std::size_t>::max();
            return false;
        }
        b = (b + kAlign - 1) / kAlign * kAlign;
        if (b > std::numeric_limits<std::size_t>::max() - at) {
            *need = std::numeric_limits<std::size_t>::max();
            return false;
        }
        off->push_back(at);
        len->push_back(b);
        at += b;
    }
    *need = at;
    return at <= room;
}

struct WsAttrs {
    std::size_t pool, back, stedc, other;
};

template <typename T>
static ffi::Error EighImpl(int64_t nq, int64_t n, int64_t nb, bool compute_evecs,
                           lrx::gpu::Stream stream, lorrax_ffi::mesh::MeshCtx* ctx,
                           const T* d_A, std::size_t a_count,
                           T* d_Aio, std::size_t aio_count,
                           double* d_W, std::size_t w_count,
                           T* d_Q, std::size_t q_count,
                           void* d_ws, std::size_t ws_bytes, WsAttrs wa) {
    constexpr bool cplx = !std::is_same_v<T, double>;
    if (!lrx::blas::available()) {
        const char* why = lrx::blas::unavailable();
        return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                          why ? std::string("elpa.eigh: ") + why
                              : std::string("elpa.eigh: rocBLAS is not mapped in this process"));
    }
    const int p = ctx->p;
    if (nq < 0 || n <= 0 || n > INT_MAX)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "elpa.eigh: nq must be >= 0 and n in [1, INT_MAX]");
    if (p <= 0 || ctx->q != p || ctx->comm == MPI_COMM_NULL)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "elpa.eigh: needs a valid square mesh");
    // Check nb < 1 BEFORE (n / p) % nb to avoid integer division by zero (SIGFPE).
    if (nb < 1 || nb > INT_MAX || (nb & (nb - 1)) != 0 || (n % p) != 0 || ((n / p) % nb) != 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "elpa.eigh: nb must be a power of two in [1, INT_MAX] dividing N/p "
                          "(ELPA's GPU kernels; otherwise it silently runs them on the host)");
    const int64_t local = n / p;
    std::size_t a_elems = 0, abytes = 0, need_a = 0, need_w = 0, total_abytes = 0;
    if (!checked_mul_size(static_cast<std::size_t>(local), static_cast<std::size_t>(local), &a_elems) ||
        !checked_mul_size(a_elems, sizeof(T), &abytes) ||
        !checked_mul_size(static_cast<std::size_t>(nq), a_elems, &need_a) ||
        !checked_mul_size(static_cast<std::size_t>(nq), static_cast<std::size_t>(n), &need_w) ||
        !checked_mul_size(static_cast<std::size_t>(nq), abytes, &total_abytes)) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "elpa.eigh: matrix/buffer extent overflow");
    }
    if (a_count != need_a || q_count != need_a || aio_count != need_a || w_count != need_w) {
        std::ostringstream os;
        os << "elpa.eigh: buffer element_count mismatch (got A=" << a_count
           << " Q=" << q_count << " A_io=" << aio_count << " W=" << w_count
           << ", expected A/Q/A_io=" << need_a << " W=" << need_w << ")";
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    if (nq > 0 && static_cast<const void*>(d_Aio) == static_cast<const void*>(d_Q))
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "elpa.eigh: A_io must not alias Q_out");
    if (wa.pool > ws_bytes)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "elpa.eigh: workspace smaller than its pool_bytes attribute");
    if (nq == 0) return ffi::Error::Success();

    // Serialize the full ELPA call (global allocator hook, Handle* H, rocBLAS attachments).
    std::lock_guard<std::mutex> call_lk(g_call_mu);

    // Check whether the handle is already cached (rank-identical under collective LRU):
    // on cache hits, hoist pre-solve + setup error agreement into ONE MPI_Allreduce
    // instead of three separate barriers.
    bool cache_hit = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        cache_hit = g_handles.count(std::make_tuple(static_cast<const void*>(ctx), n, nb, cplx)) > 0;
    }

    // Rank-local preflight checks (env override + XLA stream sync).
    ffi::Error pre_err = ffi::Error::Success();
    if (const std::string f = forced_option(); !f.empty()) {
        pre_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                             "elpa.eigh: refusing ELPA_FORCE_ environment override '" + f +
                             "' (it overrides the handler's pinned one-stage GPU settings); unset it");
    }
    if (!pre_err.failure()) {
        auto ce = lrx::gpu::stream_synchronize(stream);
        if (ce != lrx::gpu::kSuccess) {
            pre_err = ffi::Error(ffi::ErrorCode::kInternal,
                                 std::string("elpa.eigh: StreamSynchronize(xla) failed: ") +
                                 lrx::gpu::error_string(ce));
        }
    }
    if (!cache_hit && agree_any_error(ctx->comm, pre_err.failure())) {
        if (pre_err.failure()) return pre_err;
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: peer rank failed pre-handle check (env/stream sync)");
    }

    Handle* H = nullptr;
    ffi::Error handle_err = get_handle(ctx, n, nb, cplx, &H);
    elpa_t h = (!handle_err.failure() && H != nullptr) ? H->h : nullptr;

    // ELPA destroys its input: A_io is A's buffer (input_output_aliases); copy only if XLA
    // did not alias them (no extra memory: A_io is a separate output then).
    ffi::Error setup_err = pre_err.failure() ? pre_err : handle_err;
    bool rb_attached = false;
    if (!setup_err.failure() && static_cast<const void*>(d_Aio) != static_cast<const void*>(d_A)) {
        auto ce = lrx::gpu::memcpy_async(d_Aio, d_A, total_abytes,
                                         lrx::gpu::kDeviceToDevice, stream);
        if (ce == lrx::gpu::kSuccess) ce = lrx::gpu::stream_synchronize(stream);
        if (ce != lrx::gpu::kSuccess) {
            setup_err = ffi::Error(ffi::ErrorCode::kInternal,
                                   std::string("elpa.eigh: A copy failed: ") + lrx::gpu::error_string(ce));
        }
    }

    // rocBLAS: every handle of this object gets its region of the workspace's tail once per batch.
    std::vector<std::size_t> roff, rlen;
    std::size_t rneed = 0;
    if (!setup_err.failure()) {
        if (!rb_layout(*H, wa.back, wa.stedc, wa.other, ws_bytes - wa.pool, &roff, &rlen, &rneed)) {
            setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                   "elpa.eigh: ELPA created " + std::to_string(H->rb.size()) +
                                   " rocBLAS handles needing " + std::to_string(rneed) +
                                   " workspace bytes; the workspace's rocBLAS tail holds " +
                                   std::to_string(ws_bytes - wa.pool) +
                                   " (distrib_la._elpa.rocblas_bytes counts 2 * elpa_threads() + 1 handles; "
                                   "check OMP_NUM_THREADS)");
        }
    }
    if (!setup_err.failure()) {
        char* rb_base = static_cast<char*>(d_ws) + wa.pool;
        for (std::size_t i = 0; i < H->rb.size(); ++i) {
            if (lrx::blas::set_workspace(H->rb[i], rb_base + roff[i], rlen[i]) != lrx::blas::kSuccess) {
                for (auto rh : H->rb) (void)rb_detach(rh);
                setup_err = ffi::Error(ffi::ErrorCode::kInternal, "elpa.eigh: rocblas_set_workspace failed");
                break;
            }
        }
        rb_attached = !setup_err.failure();
    }
    // Single batched pre-solve collective agreement on ctx->comm (valid on all ranks
    // even if get_handle failed on a subset of ranks; covers pre_err + handle_err + setup_err).
    if (agree_any_error(ctx->comm, setup_err.failure())) {
        if (rb_attached && H != nullptr) {
            for (auto rh : H->rb) (void)rb_detach(rh);
        }
        if (setup_err.failure()) return setup_err;
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: peer rank failed pre-solve check/handle/rocBLAS workspace setup");
    }

    std::vector<lrx::blas::Handle> reg_before;
    std::vector<int> kind_before;
    rb_registry(&reg_before, &kind_before);
    long f0 = 0, d0 = 0, f1 = 0, d1 = 0;
    int last0 = 0, last1 = 0;
    lorrax_elpa_gpu_status(&f0, &d0, &last0);

    const std::size_t small_cap = compute_small_cap(n, local, sizeof(T));
    Pool pool(d_ws, wa.pool, small_cap, &H->small_slab, &H->rb, stream);
    const double t0 = now_s();
    int err = ELPA_OK;
    int fail_any = 0;
    int64_t fail_q = -1;
    lrx::gpu::Error ce = lrx::gpu::kSuccess;
    {
        PoolScope scope(&pool);
        for (int64_t q = 0; q < nq; ++q) {
            T* A_q = d_Aio + static_cast<std::size_t>(q) * a_elems;
            double* W_q = d_W + static_cast<std::size_t>(q) * static_cast<std::size_t>(n);
            T* Q_q = d_Q + static_cast<std::size_t>(q) * a_elems;
            if constexpr (cplx) {
                if (compute_evecs) elpa_eigenvectors_double_complex(h, A_q, W_q, Q_q, &err);
                else               elpa_eigenvalues_double_complex(h, A_q, W_q, &err);
            } else {
                if (compute_evecs) elpa_eigenvectors_double(h, A_q, W_q, Q_q, &err);
                else               elpa_eigenvalues_double(h, A_q, W_q, &err);
            }
            // Agree mid-batch only before entering another collective slice; the final
            // slice (including nq == 1) folds err != ELPA_OK into the post-solve agreement.
            if (q + 1 < nq && agree_any_error(H->comm, err != ELPA_OK)) {
                fail_any = 1;
                fail_q = q;
                break;
            }
        }
        // ELPA's last kernels and copies (eigenvalues, eigenvectors) are on its own
        // streams: complete before XLA reads W and Q or reuses the workspace.
        ce = LRX_GPU_SYM(DeviceSynchronize)();
    }
    if (ce == lrx::gpu::kSuccess) {
        H->small_slab.reclaim_pending();
    }
    const double t1 = now_s();
    lorrax_elpa_gpu_status(&f1, &d1, &last1);
    // Detach: rocBLAS must not keep pointers into the workspace past the call.  Handles
    // that appeared during the solve were unattached (rocBLAS-managed, outside the arena):
    // detached (freed) here, counted, and owned by this object from the next call.
    std::size_t rb_unattached_bytes = 0;
    int rb_new = 0;
    bool detach_failed = false;
    for (auto rh : H->rb) {
        if (!rb_detach(rh)) detach_failed = true;
    }
    {
        std::vector<lrx::blas::Handle> reg_after;
        std::vector<int> kind_after;
        rb_registry(&reg_after, &kind_after);
        std::lock_guard<std::mutex> lk(g_mu);
        for (std::size_t i = 0; i < reg_after.size(); ++i) {
            if (g_rb_owned.count(reg_after[i])) continue;
            std::size_t sz = 0;
            (void)lrx::blas::get_device_memory_size(reg_after[i], &sz);
            rb_unattached_bytes += sz;
            ++rb_new;
            H->rb.push_back(reg_after[i]);
            H->rb_kind.push_back(kind_after[i]);
            g_rb_owned[reg_after[i]] = true;
            if (!rb_detach(reg_after[i])) detach_failed = true;
        }
    }
    // Check live_pooled BEFORE returning on err != ELPA_OK so a pooled buffer
    // outliving the call (aliasing XLA memory) is never masked by an ELPA error.
    std::size_t live_pooled = 0;
    for (const auto& kv : pool.live) if (kv.second.second) live_pooled += kv.second.first;

    const bool local_post_fail = (live_pooled != 0) || detach_failed ||
                                 (err != ELPA_OK) || (fail_any != 0) ||
                                 (ce != lrx::gpu::kSuccess) || (f1 != f0);
    int mpi_post_rc = MPI_SUCCESS;
    const bool any_post_fail = agree_any_error(H->comm, local_post_fail, &mpi_post_rc);

    if (live_pooled)      // a pooled buffer outliving the call would alias XLA memory
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: ELPA kept " + std::to_string(live_pooled) +
                          " pooled bytes past the call" +
                          (err != ELPA_OK ? " (elpa_eigen* also returned: " +
                                                std::string(elpa_strerr(err)) + ")"
                                          : ""));
    if (detach_failed)
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: rocblas_set_workspace(h, nullptr, 0) detach failed after solve");
    if (err != ELPA_OK)
        return ffi::Error(ffi::ErrorCode::kInternal,
                          std::string("elpa.eigh: elpa_eigen* returned: ") + elpa_strerr(err));
    if (fail_any)
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: peer rank failed in elpa_eigen* at q=" +
                          std::to_string(fail_q));
    if (ce != lrx::gpu::kSuccess)
        return ffi::Error(ffi::ErrorCode::kInternal,
                          std::string("elpa.eigh: DeviceSynchronize failed: ") +
                          lrx::gpu::error_string(ce));
    if (f1 != f0)       // ELPA would have returned a result computed past a failed call
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: " + std::to_string(f1 - f0) +
                          " rocBLAS/rocSOLVER call(s) failed during the solve (last status " +
                          std::to_string(last1) + "; " + std::to_string((int) lrx::blas::kMemoryError) +
                          " = rocblas_status_memory_error: a rocBLAS workspace region was too small, "
                          "see distrib_la._elpa.rocblas_regions); the result is discarded");
    if (mpi_post_rc != MPI_SUCCESS)
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: MPI_Allreduce failed during post-solve error agreement");
    if (any_post_fail)
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "elpa.eigh: peer rank failed post-solve verification "
                          "(ELPA status, DeviceSynchronize, rocBLAS status, live_pooled, or detach)");
    const char* rep = std::getenv("LORRAX_DEBUG_PRINT");
    if (rep && rep[0] && rep[0] != '0') {
        std::fprintf(stderr,
            "[elpa.eigh] rank=%d nq=%lld n=%lld nb=%lld %s wall=%.2f pool=%.3fGB pool_hw=%.3fGB "
            "fallbacks=%ld fallback_hw=%.3fGB small_hw=%.6fGB small_live=%.6fGB "
            "slab_hw=%.6fGB slab_live=%.6fGB slab_hits=%ld slab_misses=%ld allocs=%ld "
            "rocblas_handles=%zu rocblas_ws=%.3fGB rocblas_new=%d rocblas_unattached=%.3fGB "
            "degraded=%ld aliased=%d\n",
            ctx->rank, (long long) nq, (long long) n, (long long) nb, cplx ? "c128" : "f64", t1 - t0,
            pool.size / 1e9, pool.hw / 1e9, pool.fallbacks, pool.fb_hw / 1e9, pool.small_hw / 1e9,
            pool.small / 1e9, H->small_slab.hw / 1e9, H->small_slab.used / 1e9,
            H->small_slab.hits, H->small_slab.misses, pool.allocs, H->rb.size() - rb_new,
            rneed / 1e9, rb_new, rb_unattached_bytes / 1e9, d1 - d0,
            static_cast<const void*>(d_Aio) == static_cast<const void*>(d_A) ? 1 : 0);
    }
    return ffi::Error::Success();
}

static ffi::Error DispatchCommon(int64_t nq, lrx::gpu::Stream stream, ffi::AnyBuffer A,
                                 ffi::Result<ffi::AnyBuffer> W_out,
                                 ffi::Result<ffi::AnyBuffer> Q_out,
                                 ffi::Result<ffi::AnyBuffer> WS_out,
                                 ffi::Result<ffi::AnyBuffer> A_io,
                                 int64_t n, int64_t nb, int64_t ctx_key,
                                 bool compute_evecs, int64_t pool_bytes, int64_t rb_back_bytes,
                                 int64_t rb_stedc_bytes, int64_t rb_other_bytes) {
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "mesh");
    auto* ctx = reinterpret_cast<lorrax_ffi::mesh::MeshCtx*>(ctx_handle);
    if (ctx == nullptr)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "elpa.eigh: ctx_handle is null (context not initialized?)");
    const auto dt = A.element_type();
    if (Q_out->element_type() != dt || A_io->element_type() != dt ||
        W_out->element_type() != ffi::DataType::F64)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "elpa.eigh: Q must match A's dtype and W must be float64");
    if (Q_out->size_bytes() != A.size_bytes() || A_io->size_bytes() != A.size_bytes())
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "elpa.eigh: Q and A_io must match A's byte size");
    void* ws = WS_out->untyped_data();
    const std::size_t wsb = WS_out->size_bytes();
    auto* W = static_cast<double*>(W_out->untyped_data());
    if (pool_bytes < 0 || rb_back_bytes < 0 || rb_stedc_bytes < 0 || rb_other_bytes < 0)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "elpa.eigh: negative workspace attribute");
    const WsAttrs wa{static_cast<std::size_t>(pool_bytes), static_cast<std::size_t>(rb_back_bytes),
                     static_cast<std::size_t>(rb_stedc_bytes), static_cast<std::size_t>(rb_other_bytes)};
    switch (dt) {
        case ffi::DataType::F64:
            return EighImpl<double>(nq, n, nb, compute_evecs, stream, ctx,
                                    static_cast<const double*>(A.untyped_data()),
                                    static_cast<std::size_t>(A.element_count()),
                                    static_cast<double*>(A_io->untyped_data()),
                                    static_cast<std::size_t>(A_io->element_count()),
                                    W, static_cast<std::size_t>(W_out->element_count()),
                                    static_cast<double*>(Q_out->untyped_data()),
                                    static_cast<std::size_t>(Q_out->element_count()),
                                    ws, wsb, wa);
        case ffi::DataType::C128:
            return EighImpl<std::complex<double>>(
                nq, n, nb, compute_evecs, stream, ctx,
                static_cast<const std::complex<double>*>(A.untyped_data()),
                static_cast<std::size_t>(A.element_count()),
                static_cast<std::complex<double>*>(A_io->untyped_data()),
                static_cast<std::size_t>(A_io->element_count()),
                W, static_cast<std::size_t>(W_out->element_count()),
                static_cast<std::complex<double>*>(Q_out->untyped_data()),
                static_cast<std::size_t>(Q_out->element_count()),
                ws, wsb, wa);
        default:
            return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                              "elpa.eigh: unsupported dtype (supported: F64, C128)");
    }
}

static ffi::Error EighDispatch(lrx::gpu::Stream stream, ffi::AnyBuffer A,
                               ffi::Result<ffi::AnyBuffer> W_out,
                               ffi::Result<ffi::AnyBuffer> Q_out,
                               ffi::Result<ffi::AnyBuffer> WS_out,
                               ffi::Result<ffi::AnyBuffer> A_io,
                               int64_t n, int64_t nb, int64_t ctx_key,
                               bool compute_evecs, int64_t pool_bytes, int64_t rb_back_bytes,
                               int64_t rb_stedc_bytes, int64_t rb_other_bytes) {
    return DispatchCommon(1, stream, A, W_out, Q_out, WS_out, A_io,
                          n, nb, ctx_key, compute_evecs, pool_bytes,
                          rb_back_bytes, rb_stedc_bytes, rb_other_bytes);
}

static ffi::Error BatchedEighDispatch(lrx::gpu::Stream stream, ffi::AnyBuffer A,
                                      ffi::Result<ffi::AnyBuffer> W_out,
                                      ffi::Result<ffi::AnyBuffer> Q_out,
                                      ffi::Result<ffi::AnyBuffer> WS_out,
                                      ffi::Result<ffi::AnyBuffer> A_io,
                                      int64_t nq, int64_t n, int64_t nb, int64_t ctx_key,
                                      bool compute_evecs, int64_t pool_bytes, int64_t rb_back_bytes,
                                      int64_t rb_stedc_bytes, int64_t rb_other_bytes) {
    return DispatchCommon(nq, stream, A, W_out, Q_out, WS_out, A_io,
                          n, nb, ctx_key, compute_evecs, pool_bytes,
                          rb_back_bytes, rb_stedc_bytes, rb_other_bytes);
}

}  // namespace lorrax_ffi::elpa_ffi

extern "C" int lrx_elpa_has_openmp(void) {
#ifdef LORRAX_ELPA_HAS_OPENMP
    return (LORRAX_ELPA_HAS_OPENMP) ? 1 : 0;
#else
    return 1;
#endif
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ElpaEighFfi, lorrax_ffi::elpa_ffi::EighDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Arg<xla::ffi::AnyBuffer>()              // A (local block, col-major bytes)
        .Ret<xla::ffi::AnyBuffer>()              // W (N,) float64, replicated
        .Ret<xla::ffi::AnyBuffer>()              // Q (local block, A's dtype)
        .Ret<xla::ffi::AnyBuffer>()              // workspace (u8): ELPA's pool + rocBLAS regions
        .Ret<xla::ffi::AnyBuffer>()              // A_io: aliased to A, destroyed by ELPA
        .Attr<int64_t>("n")
        .Attr<int64_t>("nb")
        .Attr<int64_t>("ctx_key")
        .Attr<bool>("compute_evecs")
        .Attr<int64_t>("pool_bytes")
        .Attr<int64_t>("rb_back_bytes")
        .Attr<int64_t>("rb_stedc_bytes")
        .Attr<int64_t>("rb_other_bytes"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ElpaBatchedEighFfi, lorrax_ffi::elpa_ffi::BatchedEighDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Arg<xla::ffi::AnyBuffer>()              // A (nq, local, local) col-major bytes
        .Ret<xla::ffi::AnyBuffer>()              // W (nq, N) float64, replicated
        .Ret<xla::ffi::AnyBuffer>()              // Q (nq, local, local) A's dtype
        .Ret<xla::ffi::AnyBuffer>()              // workspace (u8): single-matrix pool + rocBLAS regions
        .Ret<xla::ffi::AnyBuffer>()              // A_io: aliased to A, destroyed by ELPA
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("nb")
        .Attr<int64_t>("ctx_key")
        .Attr<bool>("compute_evecs")
        .Attr<int64_t>("pool_bytes")
        .Attr<int64_t>("rb_back_bytes")
        .Attr<int64_t>("rb_stedc_bytes")
        .Attr<int64_t>("rb_other_bytes"));
