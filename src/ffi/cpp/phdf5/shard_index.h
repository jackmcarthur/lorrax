// shard_index.h — shared sharding-encoding arithmetic, posted-control prologue,
// dtype lookup, and rank-invariant safety predicates for phdf5 handlers.
//
// Rank-invariance: every check here consumes only XLA FFI Attrs (identical on
// every rank by SPMD construction), replicated control values, or ctx->rank /
// ctx->world_size, so every refusal fires identically on every rank or none.
//
// Internal linkage (anonymous namespace) is deliberate: both CUDA/ROCm and host
// .so libraries are loaded RTLD_GLOBAL in dual-platform processes, so helpers
// here must export zero dynamic symbols.

#pragma once

#include <climits>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include <hdf5.h>

#include "xla/ffi/api/ffi.h"

#include "ctx.h"
#include "phdf5_interface.h"

namespace lorrax_ffi::phdf5 {

namespace ffi = ::xla::ffi;

namespace {

[[maybe_unused]] std::vector<int64_t> unravel_rank(
    int64_t rank, ffi::Span<const int64_t> mesh_shape)
{
    std::vector<int64_t> coord(mesh_shape.size(), 0);
    int64_t r = rank;
    for (ssize_t i = (ssize_t)mesh_shape.size() - 1; i >= 0; --i) {
        coord[i] = r % mesh_shape[i];
        r /= mesh_shape[i];
    }
    return coord;
}

template <typename Seq>
std::string seq_to_string(const Seq& v)
{
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
    return os.str();
}

template <typename T>
std::string vec_to_string(const std::vector<T>& v) { return seq_to_string(v); }

[[maybe_unused]] std::string span_to_string(ffi::Span<const int64_t> v) {
    return seq_to_string(v);
}

// Reinterpret an impossible int64 descriptor as f64 to flag stale physics data.
[[maybe_unused]] std::string descriptor_forensics(int64_t v)
{
    double as_f64 = 0.0;
    std::memcpy(&as_f64, &v, sizeof(double));
    const double mag = as_f64 < 0 ? -as_f64 : as_f64;
    const bool plausible_float = (as_f64 == 0.0) || (mag > 1e-30 && mag < 1e30);
    std::ostringstream os;
    os << "  [descriptor forensics] raw=0x" << std::hex << (uint64_t)v
       << std::dec << " reinterpreted as f64 = " << as_f64;
    if (plausible_float) {
        os << " -- a SMALL-MAGNITUDE DOUBLE (likely stale/raced buffer or "
              "cross-.so PhdfCtx ODR mismatch).  CHECK: `strings -a "
              "\"$LORRAX_FFI_SO\" | grep -q 'stale or foreign ctx handle'` and "
              "disjoint lrx_/lorrax_ffi symbols across legs.";
    } else {
        os << " -- NOT a plausible double; check int64 marshalling with "
              "LORRAX_DEBUG_PRINT=1.";
    }
    return os.str();
}

// Flushed stderr banner on error paths only so refusals survive srun abort.
[[maybe_unused]] void announce_error(const PhdfCtx* ctx, const std::string& msg)
{
    std::fprintf(stderr, "[phdf5 ERROR rank=%d] %s\n",
                 ctx ? ctx->rank : -1, msg.c_str());
    std::fflush(stderr);
}

[[maybe_unused]] ffi::Future make_error_future(ffi::ErrorCode code,
                                               const std::string& msg)
{
    ffi::Promise p;
    ffi::Future f(p);
    p.SetError(ffi::Error(code, msg));
    return f;
}

[[maybe_unused]] bool check_live_ctx(
    const PhdfCtx* ctx, int64_t raw_handle, const char* who, std::string* err)
{
    size_t n_live = 0;
    if (ctx_is_live(ctx, &n_live)) return true;
    std::ostringstream os;
    os << who << ": stale or foreign ctx handle -- stream race or double close."
       << "  got=0x" << std::hex << (unsigned long long)raw_handle << std::dec
       << " (not in this library's live-ctx registry; " << n_live
       << " context(s) currently open)."
       << "  want= a handle returned by lrx_phdf5_open on THIS platform leg "
          "and not yet closed.";
    *err = os.str();
    announce_error(nullptr, *err);
    return false;
}

[[maybe_unused]] bool checked_buffer_bytes(const std::vector<hsize_t>& dims,
                                           size_t elt_bytes, const char* who,
                                           size_t* out_bytes, std::string* err)
{
    size_t n = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
        size_t d = (size_t)dims[i];
        if (d != 0 && n > SIZE_MAX / d) {
            std::ostringstream os;
            os << who << ": element count overflows size_t at dim " << i
               << " (shape " << vec_to_string(dims) << ")";
            *err = os.str();
            return false;
        }
        n *= d;
    }
    if (elt_bytes != 0 && n > SIZE_MAX / elt_bytes) {
        std::ostringstream os;
        os << who << ": buffer size overflows size_t ("
           << n << " elements x " << elt_bytes << " bytes)";
        *err = os.str();
        return false;
    }
    *out_bytes = n * elt_bytes;
    return true;
}

[[maybe_unused]] bool validate_shard_encoding(
    const PhdfCtx* ctx, const char* who,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat,
    std::string* err)
{
    std::ostringstream os;
    if (mesh_shape.size() == 0) {
        os << who << ": mesh_shape attr is empty; there is no mesh to "
           << "un-ravel rank " << (ctx ? ctx->rank : -1) << " through";
        *err = os.str();
        return false;
    }
    int64_t prod = 1;
    for (size_t i = 0; i < mesh_shape.size(); ++i) {
        const int64_t m = mesh_shape[i];
        if (m <= 0) {
            os << who << ": mesh_shape" << span_to_string(mesh_shape)
               << " has a non-positive entry at axis " << i
               << "; the rank un-ravel divides by it";
            *err = os.str();
            return false;
        }
        if (prod > INT64_MAX / m) {
            os << who << ": mesh_shape" << span_to_string(mesh_shape)
               << " overflows int64 at axis " << i;
            *err = os.str();
            return false;
        }
        prod *= m;
    }
    if (ctx != nullptr) {
        if (ctx->world_size > 0 && prod != (int64_t)ctx->world_size) {
            os << who << ": mesh_shape" << span_to_string(mesh_shape)
               << " has " << prod << " slots but this context was opened for "
               << ctx->world_size << " processes.  Refused identically on every rank.";
            *err = os.str();
            return false;
        }
        if (ctx->rank < 0 || (int64_t)ctx->rank >= prod) {
            os << who << ": rank " << ctx->rank << " is outside mesh_shape"
               << span_to_string(mesh_shape) << " (" << prod << " slots)";
            *err = os.str();
            return false;
        }
    }
    int64_t total = 0;
    for (size_t d = 0; d < axis_count_per_dim.size(); ++d) {
        const int64_t na = axis_count_per_dim[d];
        if (na < 0) {
            os << who << ": axis_count_per_dim" << span_to_string(axis_count_per_dim)
               << " is negative at dim " << d;
            *err = os.str();
            return false;
        }
        if (na > (int64_t)mesh_shape.size()) {
            os << who << ": axis_count_per_dim[" << d << "]=" << na
               << " exceeds the mesh rank " << mesh_shape.size();
            *err = os.str();
            return false;
        }
        total += na;
    }
    if ((size_t)total != axis_flat.size()) {
        os << who << ": axis_count_per_dim" << span_to_string(axis_count_per_dim)
           << " sums to " << total << " but axis_flat" << span_to_string(axis_flat)
           << " has " << axis_flat.size() << " entries";
        *err = os.str();
        return false;
    }
    return true;
}

[[maybe_unused]] bool check_dataset_rank(hid_t filespace, int want_rank,
                                         const char* who, int* file_rank_out,
                                         std::string* err)
{
    const int file_rank = H5Sget_simple_extent_ndims(filespace);
    if (file_rank_out) *file_rank_out = file_rank;
    if (file_rank == want_rank) return true;
    std::ostringstream os;
    os << who << ": dataset rank mismatch file_rank=" << file_rank
       << " request_rank=" << want_rank
       << " -- refused identically on every rank";
    *err = os.str();
    return false;
}

[[maybe_unused]] bool native_type_of(ffi::DataType t, hid_t* type, size_t* size)
{
    switch (t) {
        case ffi::DataType::F32:  *type = dt::h5_native_type<float>();   *size = sizeof(float);   return true;
        case ffi::DataType::F64:  *type = dt::h5_native_type<double>();  *size = sizeof(double);  return true;
        case ffi::DataType::S32:  *type = dt::h5_native_type<int32_t>(); *size = sizeof(int32_t); return true;
        case ffi::DataType::S64:  *type = dt::h5_native_type<int64_t>(); *size = sizeof(int64_t); return true;
        case ffi::DataType::C64:  *type = dt::h5_native_type<std::complex<float>>();
                                  *size = sizeof(std::complex<float>);  return true;
        case ffi::DataType::C128: *type = dt::h5_native_type<std::complex<double>>();
                                  *size = sizeof(std::complex<double>); return true;
        default: return false;
    }
}

// Unified posted-control + live-ctx + shard-encoding prologue shared by all
// phdf5 handlers (read, read_multi, read_kchunk_union, write[_independent]).
// Announces through ctx once liveness is proven.
[[maybe_unused]] bool take_validated_control(
    uint64_t key_addr, ControlKind kind, const char* who,
    size_t min_words, size_t max_words, size_t expected_ndim,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat,
    std::vector<int64_t>* control_out,
    PhdfCtx** ctx_out,
    std::string* err)
{
    *ctx_out = nullptr;
    std::string perr;
    if (!take_control(key_addr, kind, control_out, &perr)) {
        *err = std::string(who) + ": " + perr;
        return false;
    }
    if (control_out->size() < min_words || control_out->size() > max_words) {
        std::ostringstream os;
        os << who << ": posted control has " << control_out->size()
           << " values; want " << min_words;
        if (max_words != min_words && max_words != SIZE_MAX)
            os << ".." << max_words;
        else if (max_words == SIZE_MAX)
            os << "+";
        *err = os.str();
        return false;
    }
    auto* ctx = reinterpret_cast<PhdfCtx*>((*control_out)[0]);
    if (!ctx) {
        *err = std::string(who) + ": ctx_handle is null";
        return false;
    }
    if (!check_live_ctx(ctx, (*control_out)[0], who, err)) {
        return false;
    }
    *ctx_out = ctx;
    if (expected_ndim > 0 && axis_count_per_dim.size() != expected_ndim) {
        std::ostringstream os;
        os << who << ": rank mismatch  ndim=" << expected_ndim
           << " axis_count_per_dim.size=" << axis_count_per_dim.size();
        *err = os.str();
        announce_error(ctx, *err);
        return false;
    }
    if (!validate_shard_encoding(ctx, who, mesh_shape, axis_count_per_dim,
                                 axis_flat, err)) {
        announce_error(ctx, *err);
        return false;
    }
    return true;
}

// Compute per-dim linearized rank coordinate from (ctx->rank, mesh_shape,
// axis_count_per_dim, axis_flat). Optionally also returns unravelled mesh coords.
[[maybe_unused]] bool compute_rank_coords(
    const PhdfCtx* ctx, const char* who,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat,
    std::vector<int64_t>* rank_coords_out,
    std::vector<int64_t>* mesh_coord_out,
    std::string* err)
{
    std::vector<int64_t> coord = unravel_rank(ctx->rank, mesh_shape);
    const size_t N = axis_count_per_dim.size();
    rank_coords_out->assign(N, 0);
    size_t flat_idx = 0;
    for (size_t d = 0; d < N; ++d) {
        const int64_t na = axis_count_per_dim[d];
        int64_t rc = 0, stride = 1;
        for (int64_t k = na - 1; k >= 0; --k) {
            const int64_t ax = axis_flat[flat_idx + k];
            if (ax < 0 || (size_t)ax >= mesh_shape.size()) {
                std::ostringstream os;
                os << who << ": bad axis " << ax
                   << " at dim " << d << " axis " << k;
                *err = os.str();
                return false;
            }
            rc += coord[(size_t)ax] * stride;
            stride *= mesh_shape[(size_t)ax];
        }
        (*rank_coords_out)[d] = rc;
        flat_idx += (size_t)na;
    }
    if (mesh_coord_out) *mesh_coord_out = std::move(coord);
    return true;
}

// Derive this rank's (offset, file_count, mem_dims) for an equal-block sharded
// slab clipped against valid_shape. Shared by read, read_multi, and write.
[[maybe_unused]] bool rank_hyperslab(
    const PhdfCtx* ctx, const char* who,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat,
    const int64_t* dims, size_t N,
    const int64_t* offset_host, const int64_t* valid_shape_host,
    std::vector<hsize_t>* offset_out, std::vector<hsize_t>* count_out,
    std::vector<hsize_t>* mem_dims_out, std::string* err,
    std::vector<int64_t>* mesh_coord_out = nullptr)
{
    std::vector<int64_t> rank_coords;
    if (!compute_rank_coords(ctx, who, mesh_shape, axis_count_per_dim,
                             axis_flat, &rank_coords, mesh_coord_out, err)) {
        return false;
    }
    offset_out->assign(N, 0);
    count_out->assign(N, 0);
    mem_dims_out->assign(N, 0);
    for (size_t d = 0; d < N; ++d) {
        if (offset_host[d] < 0 || valid_shape_host[d] < 0) {
            std::ostringstream os;
            os << who << ": negative offset/valid_shape at dim " << d
               << " offset=" << offset_host[d]
               << " valid_shape=" << valid_shape_host[d] << "\n"
               << descriptor_forensics(
                      offset_host[d] < 0 ? offset_host[d]
                                         : valid_shape_host[d]);
            *err = os.str();
            return false;
        }
        if (offset_host[d] > INT64_MAX - valid_shape_host[d]) {
            std::ostringstream os;
            os << who << ": offset+valid_shape overflows int64 at dim " << d
               << " (" << offset_host[d] << "+" << valid_shape_host[d] << ")";
            *err = os.str();
            return false;
        }
        const hsize_t md = (hsize_t)dims[d];
        (*mem_dims_out)[d] = md;
        const int64_t local_start = rank_coords[d] * (int64_t)md;
        if (local_start >= valid_shape_host[d]) {
            (*count_out)[d] = 0;
        } else {
            const int64_t rem = valid_shape_host[d] - local_start;
            (*count_out)[d] = (hsize_t)(rem < (int64_t)md ? rem : (int64_t)md);
        }
        (*offset_out)[d] = (hsize_t)offset_host[d] + (hsize_t)local_start;
    }
    return true;
}

// Safe single-transfer byte ceiling below MPI-IO's signed 32-bit int count limit
// (2 GiB - 1 MiB).
inline constexpr size_t kMaxMpioTransferBytes = (size_t{1} << 31) - (size_t{1} << 20);

// Execute an HDF5 hyperslab read or write in rank-invariant chunks strictly below
// kMaxMpioTransferBytes.  Because `mem_dims` and `elt_bytes` are SPMD-replicated,
// every rank executes the exact same number of collective H5Dread/H5Dwrite calls.
template <typename XferFn>
[[maybe_unused]] herr_t run_chunked_hyperslab_xfer(
    hid_t filespace,
    hid_t memspace,
    const std::vector<hsize_t>& file_offset,
    const std::vector<hsize_t>& file_count,
    const std::vector<hsize_t>& mem_dims,
    size_t elt_bytes,
    bool force_empty,
    XferFn&& xfer_fn)
{
    const size_t rank = mem_dims.size();
    if (rank == 0) return -1;
    bool local_empty = force_empty;
    for (size_t d = 0; d < rank; ++d) {
        if (file_count[d] == 0) { local_empty = true; break; }
    }
    std::vector<size_t> tail_bytes(rank, elt_bytes);
    for (size_t d = rank; d-- > 1; ) {
        const size_t md = (size_t)mem_dims[d];
        if (md > 0 && tail_bytes[d] <= SIZE_MAX / md) {
            tail_bytes[d - 1] = tail_bytes[d] * md;
        } else {
            tail_bytes[d - 1] = SIZE_MAX;
        }
    }
    size_t sd = rank - 1;
    for (size_t d = 0; d < rank; ++d) {
        if (tail_bytes[d] <= kMaxMpioTransferBytes) {
            sd = d;
            break;
        }
    }
    const size_t slice_bytes = tail_bytes[sd] > 0 ? tail_bytes[sd] : size_t{1};
    const hsize_t step = (kMaxMpioTransferBytes / slice_bytes) > 0
        ? (hsize_t)(kMaxMpioTransferBytes / slice_bytes) : hsize_t{1};

    std::vector<hsize_t> outer(sd, 0);
    std::vector<hsize_t> f_off(rank, 0), f_cnt(rank, 0), m_off(rank, 0);
    for (;;) {
        bool outer_in_range = !local_empty;
        for (size_t d = 0; d < sd && outer_in_range; ++d) {
            if (outer[d] >= file_count[d]) outer_in_range = false;
        }
        const hsize_t dim_len = mem_dims[sd];
        for (hsize_t s = 0; s < dim_len; s += step) {
            const hsize_t s_end = (s + step < dim_len) ? (s + step) : dim_len;
            const bool chunk_empty = !outer_in_range || s >= file_count[sd];
            if (chunk_empty) {
                if (H5Sselect_none(filespace) < 0 || H5Sselect_none(memspace) < 0)
                    return -1;
            } else {
                for (size_t d = 0; d < sd; ++d) {
                    f_off[d] = file_offset[d] + outer[d];
                    f_cnt[d] = 1;
                    m_off[d] = outer[d];
                }
                const hsize_t hi = (s_end < file_count[sd]) ? s_end : file_count[sd];
                f_off[sd] = file_offset[sd] + s;
                f_cnt[sd] = hi - s;
                m_off[sd] = s;
                for (size_t d = sd + 1; d < rank; ++d) {
                    f_off[d] = file_offset[d];
                    f_cnt[d] = file_count[d];
                    m_off[d] = 0;
                }
                if (H5Sselect_hyperslab(filespace, H5S_SELECT_SET,
                                        f_off.data(), nullptr, f_cnt.data(), nullptr) < 0 ||
                    H5Sselect_hyperslab(memspace, H5S_SELECT_SET,
                                        m_off.data(), nullptr, f_cnt.data(), nullptr) < 0) {
                    return -1;
                }
            }
            const herr_t st = xfer_fn(memspace, filespace);
            if (st < 0) return st;
        }
        if (sd == 0) break;
        size_t d = sd;
        while (d-- > 0) {
            if (++outer[d] < mem_dims[d]) break;
            outer[d] = 0;
            if (d == 0) return 0;
        }
    }
    return 0;
}

}  // namespace

}  // namespace lorrax_ffi::phdf5
