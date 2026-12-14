// getrf_getrs_ffi.cc — the ScaLAPACK LU pair SPLIT into its two halves,
// HOST platform (JAX CPU backend): per-q pXgetrf (factor ONCE per
// transverse ζ channel, factors + ipiv returned) and per-q pXgetrs
// (back-solve per r-chunk against the stored factors).
//
// Twin of solve_lu_ffi.cc (the FUSED factor+solve handler, kept for the
// legacy passthrough path); every convention — grid, descriptors,
// layout, provenance guard, thread pin — is identical, and pXgetrf on a
// given matrix is bit-identical whether or not the pXgetrs follows
// immediately (same descriptors, same grid), which is the whole
// correctness claim of the split.  See solve_lu_ffi.cc for the layout
// contract prose; deltas only:
//
//   getrf:  A (Nq, N, N) donated → LU in place; ipiv OUT as an int32
//           buffer (Nq, ipiv_len), ipiv_len = LOCr(M_A) + MB_A — each
//           rank writes ITS OWN local ipiv rows (ScaLAPACK distributes
//           ipiv over process rows, replicated across columns; we store
//           each rank's copy verbatim, opaque to Python).
//   getrs:  LU + ipiv arrive exactly as getrf left them; B donated → X.
//
// ipiv dtype: the lp64 ScaLAPACK ABI's int is 32-bit, so the buffer is
// int32 end to end (no conversion).

#include "../common/ctx_registry.h"
#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>

#include <mpi.h>

#include "xla/ffi/api/ffi.h"

// blacs_grid.h happens to pull both of these in, but this TU uses
// std::string (the refusal) and MeshCtx/host_collective_mutex directly —
// name the dependencies instead of leaning on transitive includes
// (same seam-audit convention as solve_lu_ffi.cc, 2026-08-01).
#include "../mesh/ctx.h"
#include "blacs_grid.h"

namespace lorrax_ffi::scalapack_getrf_getrs {

static_assert(sizeof(int) == sizeof(int32_t) && alignof(int) == alignof(int32_t),
              "LP64 ScaLAPACK Fortran int must match int32_t");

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

// Shared descriptor/grid prologue.  Fills desca and local extents; returns a
// non-empty error string on failure.  Uses lld_a = std::max(loc_rows, 1) for
// descinit_ while returning exact loc_rows for slice/ipiv sizing.
static std::string GridPrologue(
    MeshCtx* ctx, int64_t n, int64_t g,
    int* ictxt_out, int* loc_rows_out, int* lld_a_out, int* a_loc_cols_out, int desca[9])
{
    const int p = ctx->p;
    const int q = ctx->q;
    const int ictxt = lorrax_ffi::scalapack::blacs_ctxt_for(ctx);
    int nprow = 0, npcol = 0, myrow = 0, mycol = 0;
    Cblacs_gridinfo(ictxt, &nprow, &npcol, &myrow, &mycol);
    if (nprow != p || npcol != q) {
        std::ostringstream os;
        os << "scalapack.getrf_getrs: BLACS grid " << nprow << "x" << npcol
           << " != ctx grid " << p << "x" << q;
        return os.str();
    }
    const int i_n = static_cast<int>(n);
    const int i_g = static_cast<int>(g);
    const int izero = 0;
    const int loc_rows = numroc_(&i_n, &i_g, &myrow, &izero, &nprow);
    const int lld_a = std::max(loc_rows, 1);
    const int a_loc_cols = numroc_(&i_n, &i_g, &mycol, &izero, &npcol);
    int info = 0;
    descinit_(desca, &i_n, &i_n, &i_g, &i_g, &izero, &izero, &ictxt,
              &lld_a, &info);
    if (info != 0) {
        std::ostringstream os;
        os << "scalapack.getrf_getrs: descinit(A) info=" << info;
        return os.str();
    }
    *ictxt_out = ictxt;
    *loc_rows_out = loc_rows;
    *lld_a_out = lld_a;
    *a_loc_cols_out = a_loc_cols;
    return std::string();
}

// ---------------------------------------------------------------------------
// getrf: factor once, return LU (in place) + this rank's ipiv rows.
// ---------------------------------------------------------------------------

template <typename T>
static ffi::Error GetrfImpl(
    int64_t nq, int64_t n, int64_t g, int64_t ipiv_len,
    MeshCtx* ctx,
    const T* A_in, int64_t A_elems,
    T* LU_out, int64_t LU_elems,
    int32_t* ipiv_out, int64_t ipiv_elems)
{
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (ctx->p <= 0 || ctx->q <= 0 || ctx->comm == MPI_COMM_NULL) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrf: invalid mesh context (p/q/comm)");
    }
    if (nq < 0 || ipiv_len < 0) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrf: nq and ipiv_len must be >= 0");
    }
    if (n < 1 || n > kMaxInt || g < 1 || g > kMaxInt) {
        std::ostringstream os;
        os << "scalapack.getrf: n=" << n << ", g=" << g
           << " out of LP64 int32 bounds [1, " << kMaxInt << "]";
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    if (nq == 0) return ffi::Error::Success();

    int ictxt = 0, loc_rows = 0, lld_a = 1, a_loc_cols = 0;
    int desca[9] = {};
    int local_setup_code = 0;
    ffi::Error local_setup_err = ffi::Error::Success();
    int64_t want = 0, A_slice = 0, need_A = 0, need_ipiv = 0;

    const std::string err = GridPrologue(ctx, n, g, &ictxt, &loc_rows, &lld_a,
                                         &a_loc_cols, desca);
    if (!err.empty()) {
        local_setup_code = 1;
        local_setup_err = ffi::Error(ffi::ErrorCode::kInternal, err);
    } else {
        // The ScaLAPACK spec sizes ipiv as LOCr(M_A) + MB_A; refuse on mismatch.
        want = static_cast<int64_t>(loc_rows) + static_cast<int64_t>(g);
        A_slice = static_cast<int64_t>(loc_rows) * static_cast<int64_t>(a_loc_cols);
        if (want > ipiv_len) {
            std::ostringstream os;
            os << "scalapack.getrf: ipiv_len=" << ipiv_len
               << " smaller than LOCr+MB=" << want;
            local_setup_code = -1;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        } else if (!lorrax_ffi::scalapack::checked_mul_i64(nq, A_slice, &need_A) ||
                   !lorrax_ffi::scalapack::checked_mul_i64(nq, ipiv_len, &need_ipiv)) {
            local_setup_code = -2;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                         "scalapack.getrf: buffer element count overflow");
        } else if (A_elems < need_A || LU_elems < need_A || ipiv_elems < need_ipiv) {
            std::ostringstream os;
            os << "scalapack.getrf: buffer element_count too small (got A=" << A_elems
               << " LU=" << LU_elems << " ipiv=" << ipiv_elems
               << ", need A/LU>=" << need_A << " ipiv>=" << need_ipiv << ")";
            local_setup_code = -3;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
    if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, local_setup_code);
        ag.any()) {
        if (local_setup_err.failure()) return local_setup_err;
        return ffi::Error(ag.neg_abs ? ffi::ErrorCode::kInvalidArgument
                                     : ffi::ErrorCode::kInternal,
                          "scalapack.getrf: peer rank failed setup/validation");
    }

    if (LU_out != static_cast<const T*>(A_in) && need_A > 0) {
        std::memcpy(LU_out, A_in, static_cast<size_t>(need_A) * sizeof(T));
    }

    const int i_n = static_cast<int>(n);
    const int ione = 1;
    for (int64_t iq = 0; iq < nq; ++iq) {
        T* A_slice_ptr = LU_out + iq * A_slice;
        int32_t* out_row = ipiv_out + iq * ipiv_len;
        int info = 0;
        Getrf<T>::call(&i_n, &i_n, A_slice_ptr, &ione, &ione, desca,
                       reinterpret_cast<int*>(out_row), &info);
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
        if (ipiv_len > want) {
            std::memset(out_row + want, 0, static_cast<size_t>(ipiv_len - want) * sizeof(int32_t));
        }
    }
    return ffi::Error::Success();
}

static ffi::Error GetrfDispatch(
    ffi::AnyBuffer A,
    ffi::Result<ffi::AnyBuffer> LU_out,
    ffi::Result<ffi::AnyBuffer> ipiv_out,
    int64_t nq, int64_t n, int64_t g, int64_t ipiv_len,
    int64_t ctx_key)
{
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "mesh");
    auto* ctx = reinterpret_cast<MeshCtx*>(ctx_handle);
    if (ctx == nullptr) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrf: ctx_handle is null");
    }
    std::lock_guard<std::mutex> lock(
        lorrax_ffi::mesh::host_collective_mutex());
    lorrax_ffi::scalapack::MklThreadScope mkl_scope(
        lorrax_ffi::scalapack::scalapack_mkl_threads());
    const auto dtype = A.element_type();
    if (LU_out->element_type() != dtype) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrf: A and LU must share dtype");
    }
    if (ipiv_out->element_type() != ffi::DataType::S32) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrf: ipiv output must be int32");
    }
    lorrax_ffi::scalapack::scalapack_log_providers_once();   // LORRAX_DEBUG_PRINT
    switch (dtype) {
        case ffi::DataType::F64:
            return GetrfImpl<double>(
                nq, n, g, ipiv_len, ctx,
                static_cast<const double*>(A.untyped_data()),
                static_cast<int64_t>(A.element_count()),
                static_cast<double*>(LU_out->untyped_data()),
                static_cast<int64_t>(LU_out->element_count()),
                static_cast<int32_t*>(ipiv_out->untyped_data()),
                static_cast<int64_t>(ipiv_out->element_count()));
        case ffi::DataType::C128: {
            using C128 = std::complex<double>;
            return GetrfImpl<C128>(
                nq, n, g, ipiv_len, ctx,
                static_cast<const C128*>(A.untyped_data()),
                static_cast<int64_t>(A.element_count()),
                static_cast<C128*>(LU_out->untyped_data()),
                static_cast<int64_t>(LU_out->element_count()),
                static_cast<int32_t*>(ipiv_out->untyped_data()),
                static_cast<int64_t>(ipiv_out->element_count()));
        }
        default: {
            std::ostringstream os;
            os << "scalapack.getrf: unsupported dtype " << (int)dtype
               << " (supported: F64, C128)";
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
}

// ---------------------------------------------------------------------------
// getrs: back-solve against stored factors, per r-chunk.
// ---------------------------------------------------------------------------

template <typename T>
static ffi::Error GetrsImpl(
    int64_t nq, int64_t n, int64_t nrhs, int64_t g, int64_t nb_b,
    int64_t ipiv_len,
    MeshCtx* ctx,
    const T* LU_in, int64_t LU_elems,
    const int32_t* ipiv_in, int64_t ipiv_elems,
    const T* B_in, int64_t B_elems,
    T* X_out, int64_t X_elems)
{
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (ctx->p <= 0 || ctx->q <= 0 || ctx->comm == MPI_COMM_NULL) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrs: invalid mesh context (p/q/comm)");
    }
    if (nq < 0 || ipiv_len < 0) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrs: nq and ipiv_len must be >= 0");
    }
    if (n < 1 || n > kMaxInt || nrhs < 1 || nrhs > kMaxInt ||
        g < 1 || g > kMaxInt || nb_b < 1 || nb_b > kMaxInt) {
        std::ostringstream os;
        os << "scalapack.getrs: n=" << n << ", nrhs=" << nrhs
           << ", g=" << g << ", nb_b=" << nb_b
           << " out of LP64 int32 bounds [1, " << kMaxInt << "]";
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    if (nq == 0) return ffi::Error::Success();

    int ictxt = 0, loc_rows = 0, lld_a = 1, a_loc_cols = 0;
    int desca[9] = {}, descb[9] = {};
    const int i_n = static_cast<int>(n);
    const int i_nrhs = static_cast<int>(nrhs);
    const int i_g = static_cast<int>(g);
    const int i_nb_b = static_cast<int>(nb_b);
    const int izero = 0, ione = 1;
    int64_t A_slice = 0, B_slice = 0, need_A = 0, need_B = 0, need_ipiv = 0;
    int local_setup_code = 0;
    ffi::Error local_setup_err = ffi::Error::Success();

    const std::string err = GridPrologue(ctx, n, g, &ictxt, &loc_rows, &lld_a,
                                         &a_loc_cols, desca);
    if (!err.empty()) {
        local_setup_code = 1;
        local_setup_err = ffi::Error(ffi::ErrorCode::kInternal, err);
    } else {
        int nprow = 0, npcol = 0, myrow = 0, mycol = 0;
        Cblacs_gridinfo(ictxt, &nprow, &npcol, &myrow, &mycol);
        const int b_loc_cols = numroc_(&i_nrhs, &i_nb_b, &mycol, &izero, &npcol);
        int info = 0;
        descinit_(descb, &i_n, &i_nrhs, &i_g, &i_nb_b, &izero, &izero, &ictxt,
                  &lld_a, &info);
        A_slice = static_cast<int64_t>(loc_rows) * static_cast<int64_t>(a_loc_cols);
        B_slice = static_cast<int64_t>(loc_rows) * static_cast<int64_t>(b_loc_cols);
        const int64_t want = static_cast<int64_t>(loc_rows) + static_cast<int64_t>(g);
        if (info != 0) {
            std::ostringstream os;
            os << "scalapack.getrs: descinit(B) info=" << info;
            local_setup_code = info < 0 ? info : -1;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        } else if (want > ipiv_len) {
            std::ostringstream os;
            os << "scalapack.getrs: ipiv_len=" << ipiv_len
               << " smaller than LOCr+MB=" << want;
            local_setup_code = -2;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        } else if (!lorrax_ffi::scalapack::checked_mul_i64(nq, A_slice, &need_A) ||
                   !lorrax_ffi::scalapack::checked_mul_i64(nq, B_slice, &need_B) ||
                   !lorrax_ffi::scalapack::checked_mul_i64(nq, ipiv_len, &need_ipiv)) {
            local_setup_code = -3;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                         "scalapack.getrs: buffer element count overflow");
        } else if (LU_elems < need_A || ipiv_elems < need_ipiv ||
                   B_elems < need_B || X_elems < need_B) {
            std::ostringstream os;
            os << "scalapack.getrs: buffer element_count too small (got LU=" << LU_elems
               << " ipiv=" << ipiv_elems << " B=" << B_elems << " X=" << X_elems
               << ", need LU>=" << need_A << " ipiv>=" << need_ipiv
               << " B/X>=" << need_B << ")";
            local_setup_code = -4;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        } else if (need_A > 0 && need_B > 0 &&
                   static_cast<const void*>(X_out) == static_cast<const void*>(LU_in)) {
            local_setup_code = -5;
            local_setup_err = ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                         "scalapack.getrs: X_out must not alias LU_in");
        }
    }
    if (auto ag = lorrax_ffi::scalapack::agree_mpi_error(ctx->comm, local_setup_code);
        ag.any()) {
        if (local_setup_err.failure()) return local_setup_err;
        return ffi::Error(ag.neg_abs ? ffi::ErrorCode::kInvalidArgument
                                     : ffi::ErrorCode::kInternal,
                          "scalapack.getrs: peer rank failed setup/validation");
    }

    if (X_out != static_cast<const T*>(B_in) && need_B > 0) {
        std::memcpy(X_out, B_in, static_cast<size_t>(need_B) * sizeof(T));
    }

    for (int64_t iq = 0; iq < nq; ++iq) {
        const T* LU_slice_ptr = LU_in + iq * A_slice;
        T* X_slice_ptr = X_out + iq * B_slice;
        const int* piv_row = reinterpret_cast<const int*>(ipiv_in + iq * ipiv_len);
        int info = 0;
        Getrs<T>::call("N", &i_n, &i_nrhs, LU_slice_ptr, &ione, &ione, desca,
                       piv_row, X_slice_ptr, &ione, &ione, descb, &info);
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

static ffi::Error GetrsDispatch(
    ffi::AnyBuffer LU,
    ffi::AnyBuffer ipiv,
    ffi::AnyBuffer B,
    ffi::Result<ffi::AnyBuffer> X_out,
    int64_t nq, int64_t n, int64_t nrhs,
    int64_t g, int64_t nb_b, int64_t ipiv_len,
    int64_t ctx_key)
{
    const int64_t ctx_handle = ::lorrax_ffi::ctx_registry::resolve(ctx_key, "mesh");
    auto* ctx = reinterpret_cast<MeshCtx*>(ctx_handle);
    if (ctx == nullptr) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrs: ctx_handle is null");
    }
    std::lock_guard<std::mutex> lock(
        lorrax_ffi::mesh::host_collective_mutex());
    lorrax_ffi::scalapack::MklThreadScope mkl_scope(
        lorrax_ffi::scalapack::scalapack_mkl_threads());
    const auto dtype = LU.element_type();
    if (B.element_type() != dtype || X_out->element_type() != dtype) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrs: LU, B, X must share dtype");
    }
    if (ipiv.element_type() != ffi::DataType::S32) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "scalapack.getrs: ipiv must be int32");
    }
    lorrax_ffi::scalapack::scalapack_log_providers_once();   // LORRAX_DEBUG_PRINT
    switch (dtype) {
        case ffi::DataType::F64:
            return GetrsImpl<double>(
                nq, n, nrhs, g, nb_b, ipiv_len, ctx,
                static_cast<const double*>(LU.untyped_data()),
                static_cast<int64_t>(LU.element_count()),
                static_cast<const int32_t*>(ipiv.untyped_data()),
                static_cast<int64_t>(ipiv.element_count()),
                static_cast<const double*>(B.untyped_data()),
                static_cast<int64_t>(B.element_count()),
                static_cast<double*>(X_out->untyped_data()),
                static_cast<int64_t>(X_out->element_count()));
        case ffi::DataType::C128: {
            using C128 = std::complex<double>;
            return GetrsImpl<C128>(
                nq, n, nrhs, g, nb_b, ipiv_len, ctx,
                static_cast<const C128*>(LU.untyped_data()),
                static_cast<int64_t>(LU.element_count()),
                static_cast<const int32_t*>(ipiv.untyped_data()),
                static_cast<int64_t>(ipiv.element_count()),
                static_cast<const C128*>(B.untyped_data()),
                static_cast<int64_t>(B.element_count()),
                static_cast<C128*>(X_out->untyped_data()),
                static_cast<int64_t>(X_out->element_count()));
        }
        default: {
            std::ostringstream os;
            os << "scalapack.getrs: unsupported dtype " << (int)dtype
               << " (supported: F64, C128)";
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
}

}  // namespace lorrax_ffi::scalapack_getrf_getrs

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ScalapackBatchedGetrfHostFfi,
    lorrax_ffi::scalapack_getrf_getrs::GetrfDispatch,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()      // A (donated; LU factored in place)
        .Ret<xla::ffi::AnyBuffer>()      // LU (aliased to A)
        .Ret<xla::ffi::AnyBuffer>()      // ipiv (int32, per-rank rows)
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("g")              // square block: N / max(Px, Py)
        .Attr<int64_t>("ipiv_len")       // per-rank ipiv extent: LOCr + MB
        .Attr<int64_t>("ctx_key"));   // MeshCtx (cpp/mesh/)

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ScalapackBatchedGetrsHostFfi,
    lorrax_ffi::scalapack_getrf_getrs::GetrsDispatch,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()      // LU (as getrf returned it)
        .Arg<xla::ffi::AnyBuffer>()      // ipiv (int32, per-rank rows)
        .Arg<xla::ffi::AnyBuffer>()      // B (donated — solved in place)
        .Ret<xla::ffi::AnyBuffer>()      // X (aliased to B)
        .Attr<int64_t>("nq")
        .Attr<int64_t>("n")
        .Attr<int64_t>("nrhs")
        .Attr<int64_t>("g")
        .Attr<int64_t>("nb_b")           // B col block: NRHS/Py (or NRHS)
        .Attr<int64_t>("ipiv_len")
        .Attr<int64_t>("ctx_key"));
