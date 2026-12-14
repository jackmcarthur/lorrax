// eigh_ffi.cc — batched distributed Hermitian eigendecomposition on the
// world-wide (Px, Py) grid via ScaLAPACK's divide & conquer solver
// (pzheevd / pdsyevd), HOST platform (JAX CPU backend).
//
// This is the CPU-permanent distributed eigh for LORRAX.  ScaLAPACK comes
// from MKL, already linked for
// solve_lu (see src/ffi/cpp/CMakeLists.txt) — this handler
// adds ZERO link dependencies.
//
// Why pzheevd and not pzheevx / pzheevr:
//   * we always want ALL eigenpairs, which is exactly D&C's regime;
//   * pzheevx needs ORFAC/cluster heuristics and can return
//     non-orthogonal vectors for tight clusters without extra workspace
//     (the ζ-fit charge CCT is precisely a clustered spectrum);
//   * pzheevr (MRRR) is the documented fallback if a pzheevd bug shows
//     up — same descriptor contract, JOBZ='V', RANGE='A'.
// JOBZ is hard-wired to 'V': netlib PxHEEVD does not implement 'N', and
// every consumer here needs the eigenvectors.
//
// Layout contract (same family as the other host handlers):
//   A : (Nq, N, N)  P(None,'x','y'), inner dims pre-transposed by the
//                   Python wrapper -> per-slice col-major local block.
//   W : (Nq, N)     REPLICATED float64, ascending.  ScaLAPACK computes W
//                   on every process of the grid.
//   Z : same layout as A; eigenvectors as COLUMNS of the global matrix.
// descA == descZ, square blocks g = N / max(Px, Py) (pXheevd requires
// MB_A == NB_A), which restricts meshes to square or 1-D — on those the
// block-cyclic distribution IS JAX's contiguous shard layout.  The
// wrapper validates the geometry.
//
// A is NOT donated: pXheevd destroys its input, and XLA input buffers
// must not be mutated, so each q is memcpy'd into a scratch block first
// (one local block, N^2/P elements — 6 MB at N=2448 on 16 ranks).
//
// Concurrency: XLA's CPU runtime executes independent ffi_calls on its
// intra-op thread pool, so every collective here serializes on
// host_collective_mutex() (cpp/mesh/ctx.h) exactly like the other
// ScaLAPACK handlers — they share the same comms.

#include "../common/ctx_registry.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <tuple>
#include <type_traits>

#include <mpi.h>

#include "xla/ffi/api/ffi.h"

#include "blacs_grid.h"

namespace lorrax_ffi::scalapack_eigh {

namespace ffi = ::xla::ffi;
using lorrax_ffi::mesh::MeshCtx;

// Workspace sizes for one pXheevd call on this descriptor.  The three
// lengths are taken as max(vendor query, the documented netlib lower
// bound) — the query is authoritative when it is right and the formula
// covers implementations whose query returns a stale minimum.  All three
// are O(N^2/P) at worst, so over-allocating is cheap insurance against a
// silent workspace overrun.
struct WorkSizes {
    int lwork  = 1;   // WORK  (complex for pzheevd, real for pdsyevd)
    int lrwork = 1;   // RWORK (pzheevd only)
    int liwork = 1;   // IWORK
};

struct AlignedFree {
    void operator()(void* p) const noexcept { std::free(p); }
};

static inline size_t align64(size_t n) { return (n + 63) & ~size_t(63); }

// Process-lifetime 64-byte-aligned uninitialized host scratch pool, serialized
// by host_collective_mutex() in EighDispatch.  Avoids per-call vector zero-fill
// and mmap/munmap page-fault churn.
static ffi::Error ensure_aligned_pool(size_t need, char** out) {
    static std::unique_ptr<char, AlignedFree> buf;
    static size_t cap = 0;
    const size_t aligned = std::max<size_t>(align64(need), size_t(64));
    if (aligned < need) {
        return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                          "scalapack.eigh: aligned workspace byte span overflow");
    }
    if (aligned > cap) {
        buf.reset();
        cap = 0;
        void* p = std::aligned_alloc(64, aligned);
        if (p == nullptr) {
            std::ostringstream os;
            os << "scalapack.eigh: std::aligned_alloc(" << aligned << " B) failed";
            return ffi::Error(ffi::ErrorCode::kResourceExhausted, os.str());
        }
        buf.reset(static_cast<char*>(p));
        cap = aligned;
    }
    *out = buf.get();
    return ffi::Error::Success();
}

using WorkKey = std::tuple<const void*, int, int, int, int>;  // (ctx, ictxt, is_complex, n, g)
static std::mutex& work_cache_mu() {
    static std::mutex mu;
    return mu;
}
static std::map<WorkKey, WorkSizes>& work_cache() {
    static std::map<WorkKey, WorkSizes> cache;
    return cache;
}
static void purge_work_cache_for(lorrax_ffi::mesh::MeshCtx* ctx) {
    if (ctx == nullptr) return;
    std::lock_guard<std::mutex> lk(work_cache_mu());
    auto& cache = work_cache();
    for (auto it = cache.begin(); it != cache.end(); ) {
        if (std::get<0>(it->first) == static_cast<const void*>(ctx)) {
            it = cache.erase(it);
        } else {
            ++it;
        }
    }
}

// One templated seam over the two ABIs.  pdsyevd has NO RWORK argument,
// so the real specialisation ignores rwork/lrwork entirely.
template <typename T>
static void call_evd(const int* n, T* a, const int* desca, double* w,
                     T* z, const int* descz,
                     T* work, const int* lwork,
                     double* rwork, const int* lrwork,
                     int* iwork, const int* liwork, int* info)
{
    const int ione = 1;
    if constexpr (std::is_same_v<T, double>) {
        (void)rwork; (void)lrwork;
        pdsyevd_("V", "L", n, a, &ione, &ione, desca, w,
                 z, &ione, &ione, descz,
                 work, lwork, iwork, liwork, info);
    } else {
        pzheevd_("V", "L", n, a, &ione, &ione, desca, w,
                 z, &ione, &ione, descz,
                 work, lwork, rwork, lrwork, iwork, liwork, info);
    }
}

// Real part of a queried WORK(1), for both element types.
template <typename T>
static inline double work_query_value(const T& v) {
    if constexpr (std::is_same_v<T, double>) return v;
    else return std::real(v);
}

template <typename T>
static ffi::Error EighImpl(
    int64_t nq, int64_t n, int64_t g,
    MeshCtx* ctx,
    const T* A_in, int64_t A_elems,
    double* W_out, int64_t W_elems,
    T* Z_out, int64_t Z_elems)
{
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (ctx->p <= 0 || ctx->q <= 0 || ctx->comm == MPI_COMM_NULL) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.eigh: invalid mesh context (p/q/comm)");
    }
    if (nq < 0) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.eigh: nq must be >= 0");
    }
    if (n < 1 || n > kMaxInt || g < 1 || g > kMaxInt) {
        std::ostringstream os;
        os << "GATE scalapack_eigh_int32_overflow: got n=" << n << ", g=" << g
           << "; want 1 <= n, g <= " << kMaxInt << " (LP64 Fortran int32 ABI)";
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    if (nq == 0) return ffi::Error::Success();

    static std::once_flag work_cleanup_reg;
    std::call_once(work_cleanup_reg, [] {
        lorrax_ffi::mesh::register_mesh_cleanup_hook(&purge_work_cache_for);
    });

    const int p = ctx->p;
    const int q = ctx->q;
    const int ictxt = lorrax_ffi::scalapack::blacs_ctxt_for(ctx);

    int nprow = 0, npcol = 0, myrow = 0, mycol = 0;
    Cblacs_gridinfo(ictxt, &nprow, &npcol, &myrow, &mycol);

    int local_setup_code = 0;
    ffi::Error local_setup_err = ffi::Error::Success();
    const int i_n = static_cast<int>(n);
    const int i_g = static_cast<int>(g);
    const int izero = 0;
    int np = 0, nq_lc = 0, lld = 1;
    int64_t slice = 0, need_A = 0, need_W = 0;
    int desc[9] = {};
    int info = 0;

    if (nprow != p || npcol != q) {
        std::ostringstream os;
        os << "scalapack.eigh: BLACS grid " << nprow << "x" << npcol
           << " != ctx grid " << p << "x" << q;
        local_setup_code = 1;
        local_setup_err = ffi::Error(ffi::ErrorCode::kInternal, os.str());
    } else {
        np    = numroc_(&i_n, &i_g, &myrow, &izero, &nprow);
        nq_lc = numroc_(&i_n, &i_g, &mycol, &izero, &npcol);
        lld   = std::max(np, 1);
        slice = static_cast<int64_t>(np) * static_cast<int64_t>(nq_lc);
        if (!lorrax_ffi::scalapack::checked_mul_i64(nq, slice, &need_A) ||
            !lorrax_ffi::scalapack::checked_mul_i64(nq, n, &need_W)) {
            local_setup_code = -1;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                         "scalapack.eigh: buffer element count overflow");
        } else if (A_elems < need_A || Z_elems < need_A || W_elems < need_W) {
            std::ostringstream os;
            os << "scalapack.eigh: buffer element_count too small (got A=" << A_elems
               << " Z=" << Z_elems << " W=" << W_elems << ", need A/Z>=" << need_A
               << " W>=" << need_W << ")";
            local_setup_code = -2;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        } else {
            descinit_(desc, &i_n, &i_n, &i_g, &i_g, &izero, &izero, &ictxt,
                      &lld, &info);
            if (info != 0) {
                std::ostringstream os;
                os << "scalapack.eigh: descinit info=" << info;
                local_setup_code = info < 0 ? info : -3;
                local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
            }
        }
    }
    if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, local_setup_code);
        ag.any()) {
        if (local_setup_err.failure()) return local_setup_err;
        return ffi::Error(ag.neg_abs ? ffi::ErrorCode::kInvalidArgument
                                     : ffi::ErrorCode::kInternal,
                          "scalapack.eigh: peer rank failed descriptor/buffer setup");
    }

    // ---- workspace: cached per (ctx, ictxt, dtype, n, g), floored by netlib ----
    if (slice > 0 &&
        static_cast<size_t>(slice) > std::numeric_limits<size_t>::max() / sizeof(T)) {
        // Collective agreement below handles any single-rank overflow cleanly.
    }
    const size_t a_bytes = (slice > 0 && static_cast<size_t>(slice) <= std::numeric_limits<size_t>::max() / sizeof(T))
                               ? static_cast<size_t>(slice) * sizeof(T)
                               : sizeof(T);
    const WorkKey wkey{static_cast<const void*>(ctx), ictxt,
                       std::is_same_v<T, double> ? 0 : 1, i_n, i_g};
    WorkSizes ws;
    bool have_cached = false;
    {
        std::lock_guard<std::mutex> lk(work_cache_mu());
        if (auto it = work_cache().find(wkey); it != work_cache().end()) {
            ws = it->second;
            have_cached = true;
        }
    }
    if (!have_cached) {
        char* query_buf = nullptr;
        ffi::Error local_qprep_err = ffi::Error::Success();
        int local_qprep_code = 0;
        if (slice > 0 &&
            static_cast<size_t>(slice) > std::numeric_limits<size_t>::max() / sizeof(T)) {
            local_qprep_code = 1;
            local_qprep_err = ffi::Error(ffi::ErrorCode::kResourceExhausted,
                                         "scalapack.eigh: local block byte size overflow");
        } else {
            local_qprep_err = ensure_aligned_pool(a_bytes, &query_buf);
            if (!local_qprep_err.success()) local_qprep_code = 1;
        }
        if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, local_qprep_code);
            ag.any()) {
            if (local_qprep_err.failure()) return local_qprep_err;
            return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                              "scalapack.eigh: peer rank failed query buffer allocation");
        }
        T* A_query = reinterpret_cast<T*>(query_buf);
        // NP0/MQ0/NQ0 are the "worst rank" local extents the reference
        // formulas are written against (row/col origin 0).  Compute every
        // size in int64_t and guard before narrowing to LP64 Fortran int32.
        const int nmax = std::max<int>(i_n, std::max(i_g, 2));
        const int64_t np0 = numroc_(&nmax, &i_g, &izero, &izero, &nprow);
        const int64_t mq0 = numroc_(&nmax, &i_g, &izero, &izero, &npcol);
        int64_t lwork64 = 1;
        int64_t lrwork64 = 1;
        int64_t liwork64 = 7LL * n + 8LL * npcol + 2LL;
        if constexpr (std::is_same_v<T, double>) {
            const int64_t trilwmin =
                3LL * n + std::max<int64_t>(g * (static_cast<int64_t>(np) + 1), 3LL * g);
            lwork64 = std::max<int64_t>(
                1LL + 6LL * n + 2LL * static_cast<int64_t>(np) * nq_lc, trilwmin) + 2LL * n;
        } else {
            lwork64 = n + (np0 + mq0 + g) * g;
            lrwork64 = 1LL + 9LL * n + 3LL * np0 * mq0;
        }

        const int64_t unmtr =
            std::max<int64_t>(g * (g - 1) / 2, (np0 + mq0) * g) + g * g;
        lwork64 = std::max<int64_t>(lwork64, unmtr + 8LL * n);

        // Vendor query (LWORK = -1): mandatory on MKL (rejects LWMIN with info=-16).
        T      wq{};
        double rq = 0.0;
        int    iq = 0;
        const int minus1 = -1;
        info = 0;
        call_evd<T>(&i_n, A_query, desc, W_out,
                    Z_out, desc, &wq, &minus1, &rq, &minus1, &iq, &minus1,
                    &info);
        int local_q_code = 0;
        ffi::Error local_q_err = ffi::Error::Success();
        if (info != 0) {
            std::ostringstream os;
            os << "scalapack.eigh: pXheevd workspace query failed, info="
               << info << " (the query is mandatory — MKL rejects the "
                          "reference LWMIN with info=-16)";
            local_q_code = info;
            local_q_err = ffi::Error(ffi::ErrorCode::kInternal, os.str());
        } else {
            const double wqd = work_query_value<T>(wq);
            const double kMaxIntD = static_cast<double>(kMaxInt);
            if (!std::isfinite(wqd) || wqd < 0.0 || wqd > kMaxIntD ||
                !std::isfinite(rq)  || rq  < 0.0 || rq  > kMaxIntD) {
                std::ostringstream os;
                os << "GATE scalapack_eigh_int32_overflow: pXheevd workspace query exceeds LP64 int32 ("
                   << kMaxInt << "): n=" << n << " g=" << g << " grid=" << nprow << "x" << npcol
                   << " wq=" << wqd << " rq=" << rq << " iq=" << iq;
                local_q_code = 1;
                local_q_err = ffi::Error(ffi::ErrorCode::kResourceExhausted, os.str());
            } else {
                lwork64  = std::max<int64_t>(lwork64,  static_cast<int64_t>(std::ceil(wqd)));
                lrwork64 = std::max<int64_t>(lrwork64, static_cast<int64_t>(std::ceil(rq)));
                liwork64 = std::max<int64_t>(liwork64, static_cast<int64_t>(iq));
                if (lwork64 > kMaxInt || lrwork64 > kMaxInt || liwork64 > kMaxInt) {
                    std::ostringstream os;
                    os << "GATE scalapack_eigh_int32_overflow: pXheevd workspace exceeds LP64 int32 ("
                       << kMaxInt << "): n=" << n << " g=" << g << " grid=" << nprow << "x" << npcol
                       << " lwork=" << lwork64 << " lrwork=" << lrwork64 << " liwork=" << liwork64
                       << "; increase the processor grid so local workspace fits int32.";
                    local_q_code = 2;
                    local_q_err = ffi::Error(ffi::ErrorCode::kResourceExhausted, os.str());
                }
            }
        }
        if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, local_q_code);
            ag.any()) {
            if (local_q_err.failure()) return local_q_err;
            return ffi::Error(ffi::ErrorCode::kInternal,
                              "scalapack.eigh: peer rank failed pXheevd workspace query");
        }
        ws.lwork  = static_cast<int>(std::max<int64_t>(lwork64, 1));
        ws.lrwork = static_cast<int>(std::max<int64_t>(lrwork64, 1));
        ws.liwork = static_cast<int>(std::max<int64_t>(liwork64, 1));
        {
            std::lock_guard<std::mutex> lk(work_cache_mu());
            work_cache().emplace(wkey, ws);
        }

        // Workspace can dwarf the local matrix block on a small grid, and
        // it is invisible to the JAX-side memory planner (it is malloc'd
        // here, not an XLA buffer).  Driver debug prints it once per shape so
        // a planner surprise is diagnosable.
        static const bool log_ws = mklpin::debug_print_here();
        if (log_ws) {
            const double gib = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(
                stderr,
                "[scalapack.eigh] n=%d g=%d grid=%dx%d loc=%dx%d "
                "lwork=%d (%.4f GiB) lrwork=%d (%.4f GiB) liwork=%d\n",
                i_n, i_g, nprow, npcol, np, nq_lc,
                ws.lwork,  ws.lwork * sizeof(T) / gib,
                ws.lrwork, ws.lrwork * sizeof(double) / gib,
                ws.liwork);
        }
    }

    const size_t w_bytes  = static_cast<size_t>(ws.lwork) * sizeof(T);
    const size_t rw_bytes = static_cast<size_t>(ws.lrwork) * sizeof(double);
    const size_t iw_bytes = static_cast<size_t>(ws.liwork) * sizeof(int);
    const size_t a_span   = align64(a_bytes);
    const size_t w_span   = align64(w_bytes);
    const size_t rw_span  = align64(rw_bytes);
    const size_t iw_span  = align64(iw_bytes);
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    char* pool_base = nullptr;
    ffi::Error local_pool_err = ffi::Error::Success();
    int local_pool_code = 0;
    if ((slice > 0 && static_cast<size_t>(slice) > kMaxSz / sizeof(T)) ||
        a_span < a_bytes || w_span < w_bytes || rw_span < rw_bytes || iw_span < iw_bytes ||
        a_span > kMaxSz - w_span || a_span + w_span > kMaxSz - rw_span ||
        a_span + w_span + rw_span > kMaxSz - iw_span) {
        local_pool_code = 1;
        local_pool_err = ffi::Error(ffi::ErrorCode::kResourceExhausted,
                                    "scalapack.eigh: pooled host workspace byte span overflow");
    } else {
        local_pool_err = ensure_aligned_pool(a_span + w_span + rw_span + iw_span, &pool_base);
        if (!local_pool_err.success()) local_pool_code = 2;
    }
    if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, local_pool_code);
        ag.any()) {
        if (local_pool_err.failure()) return local_pool_err;
        return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                          "scalapack.eigh: peer rank failed host workspace allocation");
    }
    T*      A_scratch = reinterpret_cast<T*>(pool_base);
    T*      work      = reinterpret_cast<T*>(pool_base + a_span);
    double* rwork     = reinterpret_cast<double*>(pool_base + a_span + w_span);
    int*    iwork     = reinterpret_cast<int*>(pool_base + a_span + w_span + rw_span);

    for (int64_t iq = 0; iq < nq; ++iq) {
        // pXheevd destroys A; stage the (read-only) XLA input.
        if (slice > 0) {
            std::memcpy(A_scratch, A_in + iq * slice,
                        static_cast<size_t>(slice) * sizeof(T));
        }
        info = 0;
        call_evd<T>(&i_n, A_scratch, desc, W_out + iq * n,
                    Z_out + iq * slice, desc,
                    work, &ws.lwork,
                    rwork, &ws.lrwork,
                    iwork, &ws.liwork, &info);
        if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, info);
            ag.any()) {
            if (info != 0) {
                std::ostringstream os;
                os << "scalapack pXheevd (q=" << iq << ") info=" << info
                   << (info > 0
                       ? " (the algorithm failed to converge / the eigenvector"
                         " back-transform failed on that block)"
                       : " (bad argument)");
                return ffi::Error(info > 0 ? ffi::ErrorCode::kInternal
                                           : ffi::ErrorCode::kInvalidArgument,
                                  os.str());
            }
            std::ostringstream os;
            os << "scalapack pXheevd (q=" << iq << "): peer rank failed (max_pos="
               << ag.pos << ", max_neg=-" << ag.neg_abs << ")";
            return ffi::Error(ag.neg_abs && !ag.pos ? ffi::ErrorCode::kInvalidArgument
                                                    : ffi::ErrorCode::kInternal,
                              os.str());
        }
    }

    return ffi::Error::Success();
}

static ffi::Error EighDispatch(
    ffi::AnyBuffer A,
    ffi::Result<ffi::AnyBuffer> W_out,
    ffi::Result<ffi::AnyBuffer> Z_out,
    int64_t nq, int64_t n, int64_t g,
    int64_t ctx_key)
{
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "mesh");
    auto* ctx = reinterpret_cast<MeshCtx*>(ctx_handle);
    if (ctx == nullptr) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.eigh: ctx_handle is null");
    }
    // Same-comm collective serialization vs the other ScaLAPACK host
    // handlers — see host_collective_mutex() in cpp/mesh/ctx.h.
    std::lock_guard<std::mutex> lock(
        lorrax_ffi::mesh::host_collective_mutex());

    // Pin the MKL team for the pXheevd calls.  At the production grid
    // (12x12, g=204) the harness-wide MKL_NUM_THREADS=28 is CATASTROPHIC
    // for this solver: 11.28 s/q at 14 threads vs 0.463 s/q at 4 (24x,
    // measured — see blacs_grid.h).  The pin is
    // min(current, 4).  Thread-local, restored on
    // scope exit — the global setting (right for the local zheevd_
    // plan-A route) is untouched.
    lorrax_ffi::scalapack::MklThreadScope mkl_scope(
        lorrax_ffi::scalapack::scalapack_mkl_threads());

    const auto dtype = A.element_type();
    if (Z_out->element_type() != dtype) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.eigh: Z output dtype must match A");
    }
    if (W_out->element_type() != ffi::DataType::F64) {
        return ffi::Error(
            ffi::ErrorCode::kInvalidArgument,
            "scalapack.eigh: W output must be float64 (real eigenvalues)");
    }

    lorrax_ffi::scalapack::scalapack_log_providers_once();   // LORRAX_DEBUG_PRINT

    switch (dtype) {
        case ffi::DataType::F64:
            return EighImpl<double>(
                nq, n, g, ctx,
                static_cast<const double*>(A.untyped_data()),
                static_cast<int64_t>(A.element_count()),
                static_cast<double*>(W_out->untyped_data()),
                static_cast<int64_t>(W_out->element_count()),
                static_cast<double*>(Z_out->untyped_data()),
                static_cast<int64_t>(Z_out->element_count()));
        case ffi::DataType::C128:
            using C128 = std::complex<double>;
            return EighImpl<C128>(
                nq, n, g, ctx,
                static_cast<const C128*>(A.untyped_data()),
                static_cast<int64_t>(A.element_count()),
                static_cast<double*>(W_out->untyped_data()),
                static_cast<int64_t>(W_out->element_count()),
                static_cast<C128*>(Z_out->untyped_data()),
                static_cast<int64_t>(Z_out->element_count()));
        default: {
            std::ostringstream os;
            os << "scalapack.eigh: unsupported dtype " << (int)dtype
               << " (supported: F64, C128)";
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
}

}  // namespace lorrax_ffi::scalapack_eigh

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ScalapackEighHostFfi,
    lorrax_ffi::scalapack_eigh::EighDispatch,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()      // A (Nq local blocks, col-major)
        .Ret<xla::ffi::AnyBuffer>()      // W (Nq, N) float64, replicated
        .Ret<xla::ffi::AnyBuffer>()      // Z (Nq local blocks, col-major)
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("g")              // square block: N / max(Px, Py)
        .Attr<int64_t>("ctx_key"));   // MeshCtx (cpp/mesh/)
