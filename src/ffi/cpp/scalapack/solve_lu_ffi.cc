// solve_lu_ffi.cc — per-q ScaLAPACK LU factor+solve (pXgetrf + pXgetrs)
// on the world-wide (Px, Py) grid, HOST platform (JAX CPU backend).
//
// This is the host twin of cpp/cusolvermp/batched_solve_lu_ffi.cc — the
// portable backend for the ``distributed_lu`` axis.  ScaLAPACK comes
// from Cray LibSci (libsci_gnu_mpi) or MKL.  The
// pXgetrf/pXgetrs and C-BLACS symbols are declared below by hand; libsci
// ships no C header for them.
//
// Grid: reuses the MeshCtx (pure MPI, cpp/mesh/ctx.h).  Its comm is
// rank-remapped so that BLACS "C" (column-major) grid order puts comm
// rank (mx + my*Px) at grid coords (mx, my) = the JAX mesh coords — the
// pairing context.cc builds.  The grid
// and the Fortran-ABI prototypes live in ``blacs_grid.h``, shared with
// the other ScaLAPACK handlers.
//
// Layout contract (shared by the ScaLAPACK host handlers):
//   A : (Nq, N, N)     P(None,'x','y'), inner dims pre-transposed by the
//                      Python wrapper → per-slice col-major local block.
//   B : (Nq, N, NRHS)  same treatment.
//   X : same layout as B; solved in place (wrapper aliases B → X).
//   LU: same layout as A; the factors (wrapper aliases A → LU).  The ABI-6
//       target has no LU output and writes the factors into A.
// descA/descB use SQUARE blocks g = N / max(Px, Py) — pXgetrf requires
// MB_A == NB_A, which restricts meshes to square or 1-D (the wrapper
// validates; on those meshes block-cyclic == JAX's contiguous shards).
// Both writes are declared outputs, so XLA copies A or B only while
// something still reads it; ipiv stays internal.

#include "../common/ctx_registry.h"
#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <mpi.h>

#include "xla/ffi/api/ffi.h"

// blacs_grid.h happens to pull both of these in, but this TU uses
// std::string (the refusal) and MeshCtx/host_collective_mutex directly —
// name the dependencies instead of leaning on transitive includes
// (2026-08-01 seam-audit leftover).
#include "../mesh/ctx.h"
#include "blacs_grid.h"

namespace lorrax_ffi::scalapack_solve_lu {

namespace ffi = ::xla::ffi;
using lorrax_ffi::mesh::MeshCtx;

template <typename T> struct Getrf;
template <> struct Getrf<double> {
    static void call(const int* m, const int* n, double* a, const int* ia,
                     const int* ja, const int* desca, int* ipiv, int* info)
    { pdgetrf_(m, n, a, ia, ja, desca, ipiv, info); }
};
template <> struct Getrf<std::complex<double>> {
    static void call(const int* m, const int* n, std::complex<double>* a,
                     const int* ia, const int* ja, const int* desca,
                     int* ipiv, int* info)
    { pzgetrf_(m, n, a, ia, ja, desca, ipiv, info); }
};

template <typename T> struct Getrs;
template <> struct Getrs<double> {
    static void call(const char* tr, const int* n, const int* nrhs,
                     const double* a, const int* ia, const int* ja,
                     const int* desca, const int* ipiv, double* b,
                     const int* ib, const int* jb, const int* descb,
                     int* info)
    { pdgetrs_(tr, n, nrhs, a, ia, ja, desca, ipiv, b, ib, jb, descb, info); }
};
template <> struct Getrs<std::complex<double>> {
    static void call(const char* tr, const int* n, const int* nrhs,
                     const std::complex<double>* a, const int* ia,
                     const int* ja, const int* desca, const int* ipiv,
                     std::complex<double>* b, const int* ib, const int* jb,
                     const int* descb, int* info)
    { pzgetrs_(tr, n, nrhs, a, ia, ja, desca, ipiv, b, ib, jb, descb, info); }
};

template <typename T>
static ffi::Error SolveLuImpl(
    int64_t nq, int64_t n, int64_t nrhs,
    int64_t g, int64_t nb_b,
    MeshCtx* ctx,
    const T* A_in, int64_t A_elems,
    const T* B_in, int64_t B_elems,
    T* LU_out, int64_t LU_elems,
    T* X_out, int64_t X_elems)
{
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (ctx->p <= 0 || ctx->q <= 0 || ctx->comm == MPI_COMM_NULL) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.solve_lu: invalid mesh context (p/q/comm)");
    }
    if (nq < 0) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.solve_lu: nq must be >= 0");
    }
    if (n < 1 || n > kMaxInt || nrhs < 1 || nrhs > kMaxInt ||
        g < 1 || g > kMaxInt || nb_b < 1 || nb_b > kMaxInt) {
        std::ostringstream os;
        os << "scalapack.solve_lu: n=" << n << ", nrhs=" << nrhs
           << ", g=" << g << ", nb_b=" << nb_b
           << " out of LP64 int32 bounds [1, " << kMaxInt << "]";
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    if (nq == 0) return ffi::Error::Success();

    const int p = ctx->p;
    const int q = ctx->q;
    const int ictxt = lorrax_ffi::scalapack::blacs_ctxt_for(ctx);

    int nprow = 0, npcol = 0, myrow = 0, mycol = 0;
    Cblacs_gridinfo(ictxt, &nprow, &npcol, &myrow, &mycol);

    const int i_n = static_cast<int>(n);
    const int i_nrhs = static_cast<int>(nrhs);
    const int i_g = static_cast<int>(g);
    const int i_nb_b = static_cast<int>(nb_b);
    const int izero = 0, ione = 1;

    int loc_rows = 0, lld_a = 1, a_loc_cols = 0, b_loc_cols = 0;
    int64_t A_slice = 0, B_slice = 0, need_A = 0, need_B = 0;
    int desca[9] = {}, descb[9] = {}, info = 0;
    int local_setup_code = 0;
    ffi::Error local_setup_err = ffi::Error::Success();

    if (nprow != p || npcol != q) {
        std::ostringstream os;
        os << "scalapack.solve_lu: BLACS grid " << nprow << "x" << npcol
           << " != ctx grid " << p << "x" << q;
        local_setup_code = 1;
        local_setup_err = ffi::Error(ffi::ErrorCode::kInternal, os.str());
    } else {
        // Local extents from the block-cyclic distribution (== the JAX shard
        // extents on the square / 1-D meshes the wrapper allows).
        loc_rows = numroc_(&i_n, &i_g, &myrow, &izero, &nprow);
        lld_a = std::max(loc_rows, 1);
        a_loc_cols = numroc_(&i_n, &i_g, &mycol, &izero, &npcol);
        b_loc_cols = numroc_(&i_nrhs, &i_nb_b, &mycol, &izero, &npcol);
        A_slice = static_cast<int64_t>(loc_rows) * static_cast<int64_t>(a_loc_cols);
        B_slice = static_cast<int64_t>(loc_rows) * static_cast<int64_t>(b_loc_cols);

        if (!lorrax_ffi::scalapack::checked_mul_i64(nq, A_slice, &need_A) ||
            !lorrax_ffi::scalapack::checked_mul_i64(nq, B_slice, &need_B)) {
            local_setup_code = -1;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                         "scalapack.solve_lu: buffer element count overflow");
        } else if (A_elems < need_A || LU_elems < need_A ||
                   B_elems < need_B || X_elems < need_B) {
            std::ostringstream os;
            os << "scalapack.solve_lu: buffer element_count too small (got A=" << A_elems
               << " LU=" << LU_elems << " B=" << B_elems << " X=" << X_elems
               << ", need A/LU>=" << need_A << " B/X>=" << need_B << ")";
            local_setup_code = -2;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        } else if (need_A > 0 && need_B > 0 &&
                   (static_cast<const void*>(LU_out) == static_cast<const void*>(X_out) ||
                    static_cast<const void*>(LU_out) == static_cast<const void*>(B_in))) {
            local_setup_code = -3;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                         "scalapack.solve_lu: LU_out must not alias X_out or B_in");
        } else {
            descinit_(desca, &i_n, &i_n, &i_g, &i_g, &izero, &izero, &ictxt,
                      &lld_a, &info);
            if (info != 0) {
                std::ostringstream os;
                os << "scalapack.solve_lu: descinit(A) info=" << info;
                local_setup_code = info < 0 ? info : -4;
                local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
            } else {
                descinit_(descb, &i_n, &i_nrhs, &i_g, &i_nb_b, &izero, &izero, &ictxt,
                          &lld_a, &info);
                if (info != 0) {
                    std::ostringstream os;
                    os << "scalapack.solve_lu: descinit(B) info=" << info;
                    local_setup_code = info < 0 ? info : -5;
                    local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
                }
            }
        }
    }
    if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, local_setup_code);
        ag.any()) {
        if (local_setup_err.failure()) return local_setup_err;
        return ffi::Error(ag.neg_abs ? ffi::ErrorCode::kInvalidArgument
                                     : ffi::ErrorCode::kInternal,
                          "scalapack.solve_lu: peer rank failed setup/validation");
    }

    // In-place staging, same convention as the cusolvermp handler: A is
    // copied to the factor output and B to X unless the wrapper aliased them.
    if (LU_out != static_cast<const T*>(A_in) && need_A > 0) {
        std::memcpy(LU_out, A_in, static_cast<size_t>(need_A) * sizeof(T));
    }
    if (X_out != static_cast<const T*>(B_in) && need_B > 0) {
        std::memcpy(X_out, B_in, static_cast<size_t>(need_B) * sizeof(T));
    }

    // ipiv: LOCr(M_A) + MB_A per the ScaLAPACK spec; reused across q.
    const size_t ipiv_sz = std::max<size_t>(
        static_cast<size_t>(loc_rows) + static_cast<size_t>(i_g), size_t(1));
    std::vector<int> ipiv(ipiv_sz);

    for (int64_t iq = 0; iq < nq; ++iq) {
        T* A_slice_ptr = LU_out + iq * A_slice;
        T* X_slice_ptr = X_out + iq * B_slice;

        info = 0;
        Getrf<T>::call(&i_n, &i_n, A_slice_ptr, &ione, &ione, desca,
                       ipiv.data(), &info);
        if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, info);
            ag.any()) {
            if (info != 0) {
                std::ostringstream os;
                os << "scalapack pXgetrf (q=" << iq << ") info=" << info
                   << (info > 0 ? " (U singular at that pivot)" : " (bad argument)");
                return ffi::Error(info > 0 ? ffi::ErrorCode::kFailedPrecondition
                                           : ffi::ErrorCode::kInvalidArgument,
                                  os.str());
            }
            std::ostringstream os;
            os << "scalapack pXgetrf (q=" << iq << "): peer rank failed (max_pos="
               << ag.pos << ", max_neg=-" << ag.neg_abs << ")";
            return ffi::Error(ag.pos ? ffi::ErrorCode::kFailedPrecondition
                                     : ffi::ErrorCode::kInvalidArgument,
                              os.str());
        }

        info = 0;
        Getrs<T>::call("N", &i_n, &i_nrhs, A_slice_ptr, &ione, &ione, desca,
                       ipiv.data(), X_slice_ptr, &ione, &ione, descb, &info);
        if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, info);
            ag.any()) {
            if (info != 0) {
                std::ostringstream os;
                os << "scalapack pXgetrs (q=" << iq << ") info=" << info;
                return ffi::Error(ffi::ErrorCode::kInternal, os.str());
            }
            std::ostringstream os;
            os << "scalapack pXgetrs (q=" << iq << "): peer rank failed (max_pos="
               << ag.pos << ", max_neg=-" << ag.neg_abs << ")";
            return ffi::Error(ffi::ErrorCode::kInternal, os.str());
        }
    }

    return ffi::Error::Success();
}

static ffi::Error SolveLu(
    ffi::AnyBuffer A,
    ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out,
    void* lu, int64_t lu_elems, ffi::DataType lu_type,
    int64_t nq, int64_t n, int64_t nrhs,
    int64_t g, int64_t nb_b,
    int64_t ctx_key)
{
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "mesh");
    auto* ctx = reinterpret_cast<MeshCtx*>(ctx_handle);
    if (ctx == nullptr) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.solve_lu: ctx_handle is null");
    }
    // Same-comm collective serialization vs the other ScaLAPACK host
    // handlers — see host_collective_mutex() in cpp/mesh/ctx.h.
    std::lock_guard<std::mutex> lock(
        lorrax_ffi::mesh::host_collective_mutex());
    // MKL team pin, same rationale + cap as the eigh handler
    // (measured matrix in blacs_grid.h).
    lorrax_ffi::scalapack::MklThreadScope mkl_scope(
        lorrax_ffi::scalapack::scalapack_mkl_threads());
    const auto dtype = A.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype || lu_type != dtype) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.solve_lu: A, B, X, LU must share dtype");
    }
    lorrax_ffi::scalapack::scalapack_log_providers_once();   // LORRAX_DEBUG_PRINT
    switch (dtype) {
        case ffi::DataType::F64:
            return SolveLuImpl<double>(
                nq, n, nrhs, g, nb_b, ctx,
                static_cast<const double*>(A.untyped_data()),
                static_cast<int64_t>(A.element_count()),
                static_cast<const double*>(B.untyped_data()),
                static_cast<int64_t>(B.element_count()),
                static_cast<double*>(lu), lu_elems,
                static_cast<double*>(X_out->untyped_data()),
                static_cast<int64_t>(X_out->element_count()));
        case ffi::DataType::C128:
            using C128 = std::complex<double>;
            return SolveLuImpl<C128>(
                nq, n, nrhs, g, nb_b, ctx,
                static_cast<const C128*>(A.untyped_data()),
                static_cast<int64_t>(A.element_count()),
                static_cast<const C128*>(B.untyped_data()),
                static_cast<int64_t>(B.element_count()),
                static_cast<C128*>(lu), lu_elems,
                static_cast<C128*>(X_out->untyped_data()),
                static_cast<int64_t>(X_out->element_count()));
        default: {
            std::ostringstream os;
            os << "scalapack.solve_lu: unsupported dtype " << (int)dtype
               << " (supported: F64, C128)";
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
}

static ffi::Error SolveLuFactorsDispatch(
    ffi::AnyBuffer A, ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out, ffi::Result<ffi::AnyBuffer> LU_out,
    int64_t nq, int64_t n, int64_t nrhs, int64_t g, int64_t nb_b, int64_t ctx_key)
{
    return SolveLu(A, B, X_out, LU_out->untyped_data(),
                   static_cast<int64_t>(LU_out->element_count()),
                   LU_out->element_type(),
                   nq, n, nrhs, g, nb_b, ctx_key);
}

// The factors land in A, which this target does not declare as an output.
static ffi::Error SolveLuDispatch(
    ffi::AnyBuffer A, ffi::AnyBuffer B, ffi::Result<ffi::AnyBuffer> X_out,
    int64_t nq, int64_t n, int64_t nrhs, int64_t g, int64_t nb_b, int64_t ctx_key)
{
    return SolveLu(A, B, X_out, A.untyped_data(),
                   static_cast<int64_t>(A.element_count()),
                   A.element_type(),
                   nq, n, nrhs, g, nb_b, ctx_key);
}

}  // namespace lorrax_ffi::scalapack_solve_lu

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ScalapackBatchedSolveLuFactorsHostFfi,
    lorrax_ffi::scalapack_solve_lu::SolveLuFactorsDispatch,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()      // A
        .Arg<xla::ffi::AnyBuffer>()      // B
        .Ret<xla::ffi::AnyBuffer>()      // X (aliased to B)
        .Ret<xla::ffi::AnyBuffer>()      // LU factors (aliased to A)
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("nrhs")
        .Attr<int64_t>("g")              // square block: N / max(Px, Py)
        .Attr<int64_t>("nb_b")           // B col block: NRHS/Py (or NRHS if Py==1)
        .Attr<int64_t>("ctx_key"));   // MeshCtx (cpp/mesh/)

// Replaced by lorrax_scalapack_batched_solve_lu_factors; kept for ABI-6 trees, deleted at the next ABI bump.
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ScalapackBatchedSolveLuHostFfi,
    lorrax_ffi::scalapack_solve_lu::SolveLuDispatch,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()      // A (the factors overwrite it)
        .Arg<xla::ffi::AnyBuffer>()      // B
        .Ret<xla::ffi::AnyBuffer>()      // X (aliased to B)
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("nrhs")
        .Attr<int64_t>("g")
        .Attr<int64_t>("nb_b")
        .Attr<int64_t>("ctx_key"));
