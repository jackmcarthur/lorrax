// read_ffi.cc — parallel-HDF5 XLA FFI read handlers (PhdfRead, PhdfReadMulti,
// PhdfReadKchunkUnion).  Compiles unchanged for CUDA, ROCm, and host legs via
// platform_seam.h (LRX_LEG_DEVICE).
//
// Synchronous slab reads (PhdfRead / PhdfReadMulti) share ReadSlabsImpl:
//   - Host leg: zero-copy H5Dread[_multi] directly into XLA host output buffers.
//   - Device leg: H5Dread[_multi] into ctx->read_buf -> async H2D on ctx->stream
//     fenced with pooled order_event / h2d_event (no per-call event create/destroy).
// Asynchronous union reads (PhdfReadKchunkUnion) run on ctx->writer_thread
// using ctx->pinned_buf as a 2-chunk ring (see ctx.h OWNERSHIP).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../common/leg.h"
#if LRX_LEG_DEVICE
#include "gpu_runtime.h"
#endif

#include <hdf5.h>

#include "xla/ffi/api/ffi.h"

#include "../common/ffi_helpers.h"
#include "ctx.h"
#include "phdf5_interface.h"
#include "platform_seam.h"
#include "shard_index.h"

namespace lorrax_ffi::phdf5 {

namespace ffi = ::xla::ffi;

// Declared in ctx.h (settle_pinned_buf).

static inline bool selection_fills(hid_t memspace,
                                   const std::vector<hsize_t>& mem_dims)
{
    hsize_t n = 1;
    for (hsize_t d : mem_dims) n *= d;
    const hssize_t got = H5Sget_select_npoints(memspace);
    return got >= 0 && static_cast<hsize_t>(got) == n;
}

// Build file/memory dataspaces for one equal-block read with a rank-invariant
// logical bounds test (offset_base + valid_shape <= extent).  An empty rank
// selection selects H5S_NONE and stays inside the collective.
static bool select_rank_slab(
    PhdfCtx* ctx, const char* who, hid_t dset, int rank,
    const std::vector<hsize_t>& offset,
    const std::vector<hsize_t>& file_count,
    const std::vector<hsize_t>& mem_dims,
    const int64_t* offset_base,   // replicated
    const int64_t* valid_shape,   // replicated
    hid_t* filespace_out, hid_t* memspace_out,
    ffi::ErrorCode* code, std::string* err)
{
    auto refuse = [&](ffi::ErrorCode c, const std::string& msg) {
        *code = c;
        *err = msg;
        return false;
    };
    const std::string w(who);
    if (dset < 0 || H5Iis_valid(dset) <= 0) {
        return refuse(ffi::ErrorCode::kInvalidArgument, w + ": ds_id is invalid");
    }
    hid_t filespace = H5Dget_space(dset);
    if (filespace < 0) {
        return refuse(ffi::ErrorCode::kInternal, w + ": H5Dget_space failed");
    }
    {
        std::string rank_err;
        if (!check_dataset_rank(filespace, rank, who, nullptr, &rank_err)) {
            H5Sclose(filespace);
            return refuse(ffi::ErrorCode::kInvalidArgument, rank_err);
        }
    }
    hid_t memspace = H5Screate_simple(rank, mem_dims.data(), nullptr);
    if (memspace < 0) {
        H5Sclose(filespace);
        return refuse(ffi::ErrorCode::kInternal,
                      w + ": H5Screate_simple(memspace) failed");
    }
    auto close_refuse = [&](ffi::ErrorCode c, const std::string& msg) {
        H5Sclose(memspace);
        H5Sclose(filespace);
        return refuse(c, msg);
    };
    std::vector<hsize_t> extent((size_t)rank, 0);
    if (H5Sget_simple_extent_dims(filespace, extent.data(), nullptr) < 0) {
        return close_refuse(ffi::ErrorCode::kInternal,
                            w + ": H5Sget_simple_extent_dims failed");
    }
    bool globally_empty = false;
    for (int d = 0; d < rank; ++d) {
        if (valid_shape[d] == 0) { globally_empty = true; break; }
    }
    if (!globally_empty) {
        int bad_dim = -1;
        for (int d = 0; d < rank; ++d) {
            if ((hsize_t)(offset_base[d] + valid_shape[d]) > extent[(size_t)d]) {
                bad_dim = d;
                break;
            }
        }
        if (bad_dim >= 0) {
            std::vector<int64_t> ob(offset_base, offset_base + rank);
            std::vector<int64_t> vs(valid_shape, valid_shape + rank);
            std::ostringstream os;
            os << who << ": logical slab out of bounds"
               << " extent=" << vec_to_string(extent)
               << " offset_base=" << vec_to_string(ob)
               << " valid_shape=" << vec_to_string(vs)
               << " rank=" << ctx->rank
               << " -- refused identically on every rank\n"
               << descriptor_forensics(offset_base[bad_dim] != 0
                                           ? offset_base[bad_dim]
                                           : valid_shape[bad_dim]);
            return close_refuse(ffi::ErrorCode::kInvalidArgument, os.str());
        }
    }
    bool empty_selection = false;
    for (auto c : file_count) {
        if (c == 0) { empty_selection = true; break; }
    }
    if (empty_selection) {
        if (H5Sselect_none(filespace) < 0 || H5Sselect_none(memspace) < 0) {
            return close_refuse(ffi::ErrorCode::kInternal,
                                w + ": H5Sselect_none failed");
        }
    } else if (H5Sselect_hyperslab(filespace, H5S_SELECT_SET,
                                   offset.data(), nullptr,
                                   file_count.data(), nullptr) < 0) {
        return close_refuse(ffi::ErrorCode::kInternal,
                            w + ": H5Sselect_hyperslab failed");
    } else {
        std::vector<hsize_t> mem_start((size_t)rank, 0);
        if (H5Sselect_hyperslab(memspace, H5S_SELECT_SET,
                                mem_start.data(), nullptr,
                                file_count.data(), nullptr) < 0) {
            return close_refuse(ffi::ErrorCode::kInternal,
                                w + ": H5Sselect_hyperslab(mem) failed");
        }
    }
    *filespace_out = filespace;
    *memspace_out = memspace;
    return true;
}

struct ReadSlabReq {
    hid_t ds = H5I_INVALID_HID;
    hid_t type = H5I_INVALID_HID;
    void* dst = nullptr;
    size_t bytes = 0;
    size_t stage_off = 0;
    std::vector<hsize_t> offset, count, mem_dims;
    const int64_t* offset_base = nullptr;
    const int64_t* valid_shape = nullptr;
};

// Unified type-erased synchronous slab reader backing both PhdfRead (N=1) and
// PhdfReadMulti (N>=1).
static ffi::Error ReadSlabsImpl(
    LRX_STREAM_PARAM
    PhdfCtx* ctx,
    const char* who,
    size_t ndim,
    const std::vector<ReadSlabReq>& req,
    size_t total_stage_bytes,
    bool is_multi)
{
    auto fail = [ctx](ffi::ErrorCode code, const std::string& msg) {
        announce_error(ctx, msg);
        return ffi::Error(code, msg);
    };

    // Serialize synchronous slab reads with ctx->writer_thread (async writes
    // and async union reads) before touching HDF5 handles, ctx->h2d_event, or
    // ctx->stream.
    wait_writer_idle(ctx);

#if LRX_LEG_DEVICE
    if (!ensure_read_buf(ctx, total_stage_bytes ? total_stage_bytes : 1)) {
        std::ostringstream os;
        os << who << ": staging-buffer alloc of " << total_stage_bytes
           << " bytes failed";
        return fail(ffi::ErrorCode::kResourceExhausted, os.str());
    }
    char* stage = static_cast<char*>(ctx->read_buf);
#else
    (void)total_stage_bytes;
#endif

    const size_t n_out = req.size();
    std::vector<hid_t> dsets, types, mems, files;
    std::vector<void*> bufs;
    std::vector<size_t> req_idx;
    dsets.reserve(n_out);
    types.reserve(n_out);
    mems.reserve(n_out);
    files.reserve(n_out);
    bufs.reserve(n_out);
    req_idx.reserve(n_out);
    auto close_all = [&]() {
        for (hid_t m : mems) H5Sclose(m);
        for (hid_t f : files) H5Sclose(f);
    };
    static uint64_t kEmptySelectionDummy = 0;
    bool need_chunked = (total_stage_bytes > kMaxMpioTransferBytes);

    for (size_t i = 0; i < n_out; ++i) {
        if (req[i].bytes == 0) {
            if (!ctx->use_collective_read) continue;
            // Collective reads MUST participate with H5Sselect_none + a valid
            // dummy pointer even when this request has 0 bytes so all ranks
            // stay in lockstep on H5Dread / H5Dread_multi.
            if (req[i].ds < 0 || H5Iis_valid(req[i].ds) <= 0) {
                close_all();
                return fail(ffi::ErrorCode::kInvalidArgument,
                            std::string(who) + ": ds_id is invalid");
            }
            hid_t fs = H5Dget_space(req[i].ds);
            if (fs < 0) {
                close_all();
                return fail(ffi::ErrorCode::kInternal,
                            std::string(who) + ": H5Dget_space failed");
            }
            std::string rank_err;
            if (!check_dataset_rank(fs, (int)ndim, who, nullptr, &rank_err)) {
                H5Sclose(fs);
                close_all();
                return fail(ffi::ErrorCode::kInvalidArgument, rank_err);
            }
            const hsize_t one = 1;
            hid_t ms = H5Screate_simple(1, &one, nullptr);
            if (ms < 0 || H5Sselect_none(fs) < 0 || H5Sselect_none(ms) < 0) {
                if (ms >= 0) H5Sclose(ms);
                H5Sclose(fs);
                close_all();
                return fail(ffi::ErrorCode::kInternal,
                            std::string(who) + ": H5Sselect_none(empty) failed");
            }
            dsets.push_back(req[i].ds);
            types.push_back(req[i].type);
            mems.push_back(ms);
            files.push_back(fs);
            bufs.push_back(&kEmptySelectionDummy);
            req_idx.push_back(i);
            continue;
        }
        if (req[i].bytes > kMaxMpioTransferBytes) need_chunked = true;
        hid_t fs = H5I_INVALID_HID, ms = H5I_INVALID_HID;
        ffi::ErrorCode code = ffi::ErrorCode::kInternal;
        std::string err;
        if (!select_rank_slab(ctx, who, req[i].ds, (int)ndim, req[i].offset,
                              req[i].count, req[i].mem_dims,
                              req[i].offset_base, req[i].valid_shape,
                              &fs, &ms, &code, &err)) {
            close_all();
            if (is_multi) {
                std::ostringstream os;
                os << err << " (request " << i << " of " << n_out << ")";
                err = os.str();
            }
            return fail(code, err);
        }
#if LRX_LEG_DEVICE
        void* dst_buf = stage + req[i].stage_off;
#else
        void* dst_buf = req[i].dst;
#endif
        if (!selection_fills(ms, req[i].mem_dims)) {
            std::memset(dst_buf, 0, req[i].bytes);
        }
        dsets.push_back(req[i].ds);
        types.push_back(req[i].type);
        mems.push_back(ms);
        files.push_back(fs);
        bufs.push_back(dst_buf);
        req_idx.push_back(i);
    }

    hid_t dxpl = ctx->use_collective_read ? ctx->dxpl_coll : ctx->dxpl_indep;
    const auto native_t0 = ctx->timing_enabled
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    uint64_t selected_bytes = 0;
    if (ctx->timing_enabled) {
        for (size_t j = 0; j < files.size(); ++j) {
            selected_bytes += static_cast<uint64_t>(H5Sget_select_npoints(files[j]))
                            * H5Tget_size(types[j]);
        }
    }
    herr_t st = 0;
    if (need_chunked) {
        for (size_t j = 0; j < dsets.size() && st >= 0; ++j) {
            const ReadSlabReq& r = req[req_idx[j]];
            if (r.bytes > kMaxMpioTransferBytes) {
                st = run_chunked_hyperslab_xfer(
                    files[j], mems[j], r.offset, r.count, r.mem_dims,
                    H5Tget_size(types[j]), /*force_empty=*/false,
                    [&](hid_t ms, hid_t fs) {
                        return H5Dread(dsets[j], types[j], ms, fs, dxpl, bufs[j]);
                    });
            } else {
                st = H5Dread(dsets[j], types[j], mems[j], files[j], dxpl, bufs[j]);
            }
        }
    } else if (dsets.size() == 1) {
        st = H5Dread(dsets[0], types[0], mems[0], files[0], dxpl, bufs[0]);
    } else if (!dsets.empty()) {
#if H5_VERSION_GE(1, 14, 0)
        st = H5Dread_multi(dsets.size(), dsets.data(), types.data(),
                           mems.data(), files.data(), dxpl, bufs.data());
#else
        close_all();
        return fail(ffi::ErrorCode::kUnimplemented,
                    std::string(who) + ": H5Dread_multi requires HDF5 >= 1.14");
#endif
    }
    if (ctx->timing_enabled && st >= 0) {
        ctx->read_calls.fetch_add(1, std::memory_order_relaxed);
        ctx->read_bytes.fetch_add(selected_bytes, std::memory_order_relaxed);
        ctx->read_ns.fetch_add(static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - native_t0).count()),
            std::memory_order_relaxed);
    }
    close_all();
    if (st < 0) {
        return fail(ffi::ErrorCode::kInternal,
                    std::string(who) + (is_multi ? ": H5Dread_multi failed"
                                                 : ": H5Dread failed"));
    }

#if LRX_LEG_DEVICE
    LORRAX_GPU_CHECK(lrx::gpu::event_record(ctx->order_event, xla_stream));
    LORRAX_GPU_CHECK(lrx::gpu::stream_wait_event(ctx->stream, ctx->order_event, 0));
    for (const auto& r : req) {
        if (r.bytes == 0) continue;
        LORRAX_GPU_CHECK(lrx::gpu::memcpy_async(
            r.dst, stage + r.stage_off, r.bytes,
            lrx::gpu::kHostToDevice, ctx->stream));
    }
    LORRAX_GPU_CHECK(lrx::gpu::event_record(ctx->h2d_event, ctx->stream));
    LORRAX_GPU_CHECK(lrx::gpu::stream_wait_event(xla_stream, ctx->h2d_event, 0));
    settle_read_buf(ctx);
#endif
    return ffi::Error::Success();
}

static ffi::Error ReadDispatch(
    LRX_STREAM_PARAM
    ffi::AnyBuffer dst,
    ffi::Result<ffi::AnyBuffer> A_out,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat)
{
    static constexpr const char* kWho = "phdf5 read";
    const auto dims = A_out->dimensions();
    const size_t N = dims.size();
    if (N == 0) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "phdf5 read: output is 0-D; there is no hyperslab to read");
    }
    if (dst.untyped_data() != A_out->untyped_data()) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
            "GATE phdf5_posted_control: phdf5 read: output is not the aliased "
            "destination SlabIO posted for (input_output_aliases not honoured)");
    }
    std::vector<int64_t> control;
    PhdfCtx* ctx = nullptr;
    std::string err;
    if (!take_validated_control(
            reinterpret_cast<uint64_t>(A_out->untyped_data()),
            kCtlRead, kWho, 2 + 2 * N, 2 + 2 * N, N,
            mesh_shape, axis_count_per_dim, axis_flat,
            &control, &ctx, &err)) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, err);
    }

    auto fail = [ctx](ffi::ErrorCode code, const std::string& msg) {
        announce_error(ctx, msg);
        return ffi::Error(code, msg);
    };

    std::vector<ReadSlabReq> req(1);
    size_t elsize = 0;
    if (!native_type_of(A_out->element_type(), &req[0].type, &elsize)) {
        std::ostringstream os;
        os << kWho << ": unsupported dtype "
           << static_cast<int>(A_out->element_type());
        return fail(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    req[0].ds = (hid_t)control[1];
    req[0].dst = A_out->untyped_data();
    req[0].offset_base = control.data() + 2;
    req[0].valid_shape = control.data() + 2 + N;
    if (!rank_hyperslab(ctx, kWho, mesh_shape, axis_count_per_dim, axis_flat,
                        dims.begin(), N, req[0].offset_base, req[0].valid_shape,
                        &req[0].offset, &req[0].count, &req[0].mem_dims, &err) ||
        !checked_buffer_bytes(req[0].mem_dims, elsize, kWho, &req[0].bytes, &err)) {
        return fail(ffi::ErrorCode::kInvalidArgument, err);
    }
    return ReadSlabsImpl(LRX_STREAM_ARG ctx, kWho, N, req, req[0].bytes, false);
}

#if H5_VERSION_GE(1, 14, 0)
static ffi::Error ReadMultiDispatch(
    LRX_STREAM_PARAM
    ffi::RemainingArgs dsts,
    ffi::RemainingRets outs,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat)
{
    static constexpr const char* kWho = "phdf5 read_multi";
    const size_t n_out = outs.size();
    const size_t ndim = axis_count_per_dim.size();
    const size_t want = 2 + n_out * (2 + 2 * ndim);
    if (n_out == 0 || ndim == 0 || dsts.size() != n_out) {
        std::ostringstream os;
        os << kWho << ": " << dsts.size() << " destinations for " << n_out
           << " outputs of ndim " << ndim;
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    auto r0 = outs.get<ffi::AnyBuffer>(0);
    if (!r0.has_value()) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          std::string(kWho) + ": output decode failed");
    }
    std::vector<int64_t> control;
    PhdfCtx* ctx = nullptr;
    std::string err;
    if (!take_validated_control(
            reinterpret_cast<uint64_t>(r0.value()->untyped_data()),
            kCtlReadMulti, kWho, want, want, ndim,
            mesh_shape, axis_count_per_dim, axis_flat,
            &control, &ctx, &err)) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, err);
    }
    auto fail = [ctx](ffi::ErrorCode code, const std::string& msg) {
        announce_error(ctx, msg);
        return ffi::Error(code, msg);
    };
    if ((size_t)control[1] != n_out) {
        std::ostringstream os;
        os << kWho << ": control names " << control[1] << " requests for "
           << n_out << " outputs";
        return fail(ffi::ErrorCode::kInvalidArgument, os.str());
    }

    const int64_t* ds_ids  = control.data() + 2;
    const int64_t* offsets = ds_ids + n_out;
    const int64_t* valids  = offsets + n_out * ndim;
    const int64_t* addrs   = valids + n_out * ndim;

    std::vector<ReadSlabReq> req(n_out);
    size_t total = 0;
    for (size_t i = 0; i < n_out; ++i) {
        auto ri = outs.get<ffi::AnyBuffer>(i);
        auto di = dsts.get<ffi::AnyBuffer>(i);
        const uint64_t posted = (uint64_t)addrs[i];
        if (!ri.has_value() || !di.has_value() ||
            ri.value()->untyped_data() != di.value().untyped_data() ||
            reinterpret_cast<uint64_t>(ri.value()->untyped_data()) != posted) {
            std::ostringstream os;
            os << "GATE phdf5_posted_control: " << kWho << ": output " << i
               << " is not the aliased destination SlabIO posted (0x"
               << std::hex << posted << std::dec << ")";
            return fail(ffi::ErrorCode::kInvalidArgument, os.str());
        }
        ffi::Result<ffi::AnyBuffer> out = ri.value();
        const auto dims = out->dimensions();
        if (dims.size() != ndim) {
            std::ostringstream os;
            os << kWho << ": output " << i << " is " << dims.size()
               << "-D; the sharding encoding is " << ndim << "-D";
            return fail(ffi::ErrorCode::kInvalidArgument, os.str());
        }
        size_t elsize = 0;
        if (!native_type_of(out->element_type(), &req[i].type, &elsize)) {
            std::ostringstream os;
            os << kWho << ": output " << i << " unsupported dtype "
               << static_cast<int>(out->element_type());
            return fail(ffi::ErrorCode::kInvalidArgument, os.str());
        }
        req[i].ds = (hid_t)ds_ids[i];
        req[i].dst = out->untyped_data();
        req[i].offset_base = offsets + i * ndim;
        req[i].valid_shape = valids + i * ndim;
        if (!rank_hyperslab(ctx, kWho, mesh_shape, axis_count_per_dim, axis_flat,
                            dims.begin(), ndim, req[i].offset_base,
                            req[i].valid_shape, &req[i].offset, &req[i].count,
                            &req[i].mem_dims, &err) ||
            !checked_buffer_bytes(req[i].mem_dims, elsize, kWho,
                                  &req[i].bytes, &err)) {
            return fail(ffi::ErrorCode::kInvalidArgument, err);
        }
        req[i].stage_off = total;
        if (req[i].bytes > SIZE_MAX - 255) {
            return fail(ffi::ErrorCode::kInvalidArgument,
                        std::string(kWho) + ": aligned staging size overflow");
        }
        const size_t aligned = (req[i].bytes + 255) & ~size_t{255};
        if (total > SIZE_MAX - aligned) {
            return fail(ffi::ErrorCode::kInvalidArgument,
                        std::string(kWho) + ": total staging size overflow");
        }
        total += aligned;
    }
    return ReadSlabsImpl(LRX_STREAM_ARG ctx, kWho, ndim, req, total, true);
}
#endif  // H5_VERSION_GE(1, 14, 0)

// ────────────────────────────────────────────────────────────────────────────
//  Read-kchunk-UNION handler — pulls n_kchunk disjoint hyperslabs via
//  H5S_SELECT_OR compound selections, chunked by output rows on writer_thread.
// ────────────────────────────────────────────────────────────────────────────

template <typename Emit>
static void for_each_union_run(const std::vector<hsize_t>& shape, int wax,
                               const std::vector<std::vector<hsize_t>>& off,
                               const std::vector<std::vector<hsize_t>>& cnt,
                               Emit&& emit)
{
    const int N = (int)shape.size();
    if (off.empty()) return;
    std::vector<hsize_t> stride((size_t)N, 1);
    for (int d = N - 2; d >= 0; --d) stride[d] = stride[d + 1] * shape[d + 1];
    std::vector<hsize_t> lo((size_t)wax), hi((size_t)wax), o((size_t)wax);
    for (int d = 0; d < wax; ++d) {
        lo[d] = off[0][d];
        hi[d] = off[0][d] + cnt[0][d];
        for (size_t b = 1; b < off.size(); ++b) {
            lo[d] = std::min(lo[d], off[b][d]);
            hi[d] = std::max(hi[d], off[b][d] + cnt[b][d]);
        }
        o[d] = lo[d];
    }
    std::vector<hsize_t> j((size_t)N, 0);
    for (;;) {
        hsize_t base = 0;
        for (int d = 0; d < wax; ++d) base += o[d] * stride[d];
        for (size_t b = 0; b < off.size(); ++b) {
            bool in = true;
            for (int d = 0; d < wax && in; ++d)
                in = o[d] >= off[b][d] && o[d] < off[b][d] + cnt[b][d];
            if (!in) continue;
            const hsize_t kbase = base + off[b][wax] * stride[wax];
            if (wax == N - 1) { emit(kbase, (hsize_t)1); continue; }
            int t = wax + 1;
            for (int d = N - 1; d > wax; --d)
                if (cnt[b][d] != shape[d] || off[b][d] != 0) { t = d; break; }
            const hsize_t run = cnt[b][t] * stride[t];
            for (int d = wax + 1; d < t; ++d) j[d] = off[b][d];
            for (;;) {
                hsize_t at = kbase + off[b][t] * stride[t];
                for (int d = wax + 1; d < t; ++d) at += j[d] * stride[d];
                emit(at, run);
                int d = t - 1;
                for (; d > wax; --d) {
                    if (++j[d] < off[b][d] + cnt[b][d]) break;
                    j[d] = off[b][d];
                }
                if (d == wax) break;
            }
        }
        int d = wax - 1;
        for (; d >= 0; --d) {
            if (++o[d] < hi[d]) break;
            o[d] = lo[d];
        }
        if (d < 0) break;
    }
}

static void async_read_kchunk_union_worker(
    LRX_STREAM_PARAM
    PhdfCtx* ctx,
    hid_t ds_id,
    hid_t native_type,
    void* d_dst,
    size_t element_size,
    std::vector<std::vector<hsize_t>> file_offsets,
    std::vector<std::vector<hsize_t>> file_counts,
    std::vector<hsize_t> per_rank_max_shape,
    std::vector<char> sharded_dim,
    int kchunk_axis,
    ffi::Promise promise)
{
    const int n_kchunk = (int)file_offsets.size();
    const int N_file = (int)per_rank_max_shape.size();
    const int N_out = N_file + 1;
    const bool do_time = env_flag("LORRAX_DEBUG_PRINT", false);
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t0 = now();

    auto fail_task = [&](ffi::ErrorCode code, const std::string& msg) {
        announce_error(ctx, msg);
        promise.SetError(ffi::Error(code, msg));
    };

#if LRX_LEG_DEVICE
    if (lrx::gpu::Error ce = lrx::gpu::event_synchronize(ctx->h2d_event);
        ce != lrx::gpu::kSuccess) {
        fail_task(ffi::ErrorCode::kInternal,
            std::string("phdf5 read_kchunk_union: " LRX_GPU_API "EventSynchronize(prev h2d_event): ") +
            lrx::gpu::error_string(ce));
        return;
    }
#endif
    auto t_prev_h2d_done = now();

    if (n_kchunk <= 0 || N_file <= 0) {
        fail_task(ffi::ErrorCode::kInvalidArgument,
                  "phdf5 read_kchunk_union: n_kchunk and N_file must be >= 1");
        return;
    }
    if (ds_id < 0 || H5Iis_valid(ds_id) <= 0) {
        fail_task(ffi::ErrorCode::kInvalidArgument,
                  "phdf5 read_kchunk_union: ds_id is invalid");
        return;
    }

    size_t bytes = 0;
    {
        std::string ov_err;
        std::vector<hsize_t> all = per_rank_max_shape;
        all.push_back((hsize_t)n_kchunk);
        if (!checked_buffer_bytes(all, element_size,
                                  "phdf5 read_kchunk_union", &bytes, &ov_err)) {
            fail_task(ffi::ErrorCode::kInvalidArgument, ov_err);
            return;
        }
    }

    std::vector<hsize_t> mem_shape(N_out);
    for (int d = 0, fi = 0; d < N_out; ++d) {
        mem_shape[d] = (d == kchunk_axis) ? (hsize_t)n_kchunk : per_rank_max_shape[fi++];
    }

    // Row-chunked packed read: file -> 2-chunk pinned ring -> output runs.
    // Whole trailing dims (WFN band blocks) read independently; short strided
    // windows stay collective.
    constexpr size_t kUnionChunkBytes = size_t{256} << 20;
    const hsize_t n_rows = mem_shape[0];
    size_t row_bytes = 0;
    {
        std::string rb_err;
        std::vector<hsize_t> row_dims(mem_shape.begin() + 1, mem_shape.end());
        if (!checked_buffer_bytes(row_dims, element_size,
                                  "phdf5 read_kchunk_union(row)", &row_bytes, &rb_err)) {
            fail_task(ffi::ErrorCode::kInvalidArgument, rb_err);
            return;
        }
    }
    if (row_bytes > kMaxMpioTransferBytes) {
        std::ostringstream os;
        os << "phdf5 read_kchunk_union: single row slice (" << row_bytes
           << " bytes) exceeds MPI-IO safe transfer limit ("
           << kMaxMpioTransferBytes << " bytes)";
        fail_task(ffi::ErrorCode::kInvalidArgument, os.str());
        return;
    }
    hsize_t rows_per_chunk = (hsize_t)std::max<size_t>(
        1, kUnionChunkBytes / std::max<size_t>(row_bytes, 1));
    if (rows_per_chunk > n_rows) rows_per_chunk = std::max<hsize_t>(n_rows, 1);
    const size_t chunk_cap = (size_t)rows_per_chunk * row_bytes;
    const bool rows_are_windows = (kchunk_axis == 0);

#if !LRX_LEG_DEVICE
    constexpr int kStagingChunks = 2;
#else
    constexpr int kStagingChunks = 3;  // +1 padded chunk for short-run coalesce
#endif
    if (chunk_cap > SIZE_MAX / (size_t)kStagingChunks ||
        !ensure_pinned(ctx, (size_t)kStagingChunks * chunk_cap)) {
        std::ostringstream os;
        os << "phdf5 read_kchunk_union: staging-buffer alloc of "
           << (size_t)kStagingChunks * chunk_cap << " bytes failed";
        fail_task(ffi::ErrorCode::kResourceExhausted, os.str());
        return;
    }
    char* ring[2] = {static_cast<char*>(ctx->pinned_buf),
                     static_cast<char*>(ctx->pinned_buf) + chunk_cap};
#if !LRX_LEG_DEVICE
    std::memset(d_dst, 0, bytes);
#else
    if (lrx::gpu::Error ce = lrx::gpu::memset_async(d_dst, 0, bytes, ctx->stream);
        ce != lrx::gpu::kSuccess) {
        fail_task(ffi::ErrorCode::kInternal,
            std::string("phdf5 read_kchunk_union: " LRX_GPU_API "MemsetAsync: ") +
            lrx::gpu::error_string(ce));
        return;
    }
#endif
    auto t_pin = now();

    hid_t memspace = H5Screate_simple(N_out, mem_shape.data(), nullptr);
    if (memspace < 0) {
        fail_task(ffi::ErrorCode::kInternal,
                  "phdf5 read_kchunk_union: H5Screate_simple(memspace) failed");
        return;
    }
    hid_t filespace = H5Dget_space(ds_id);
    if (filespace < 0) {
        H5Sclose(memspace);
        fail_task(ffi::ErrorCode::kInternal,
                  "phdf5 read_kchunk_union: H5Dget_space failed");
        return;
    }
    auto fail_spaces = [&](ffi::ErrorCode code, const std::string& msg) {
        H5Sclose(memspace);
        H5Sclose(filespace);
        fail_task(code, msg);
    };
    {
        std::string rank_err;
        if (!check_dataset_rank(filespace, N_file, "phdf5 read_kchunk_union",
                                nullptr, &rank_err)) {
            fail_spaces(ffi::ErrorCode::kInvalidArgument, rank_err);
            return;
        }
    }
    std::vector<hsize_t> extent(N_file, 0);
    if (H5Sget_simple_extent_dims(filespace, extent.data(), nullptr) < 0) {
        fail_spaces(ffi::ErrorCode::kInternal,
                    "phdf5 read_kchunk_union: H5Sget_simple_extent_dims failed");
        return;
    }

    // Decide independent vs collective strictly from rank-invariant replicated
    // dims (never per-rank file_counts[k][d]) so every rank always enters the
    // exact same HDF5/MPI-IO transfer mode.  When collective metadata ops are
    // enabled on a chunked dataset, force collective data xfer (dxpl_coll) so
    // B-tree chunk metadata reads never deadlock inside an independent H5Dread.
    bool independent = (kchunk_axis + 1 < N_file);
    for (int d = kchunk_axis + 1; d < N_file && independent; ++d) {
        if (sharded_dim[d] || per_rank_max_shape[d] != extent[d]) {
            independent = false;
        }
    }
    if (independent && ctx->coll_metadata) {
        hid_t dcpl = H5Dget_create_plist(ds_id);
        if (dcpl >= 0) {
            if (H5Pget_layout(dcpl) == H5D_CHUNKED) independent = false;
            H5Pclose(dcpl);
        } else {
            independent = false;
        }
    }
    const hid_t dxpl = independent ? ctx->dxpl_indep
        : (ctx->use_collective_read ? ctx->dxpl_coll : ctx->dxpl_indep);
    const bool collective = (dxpl == ctx->dxpl_coll);

    std::vector<hsize_t> f_off(N_file), f_cnt(N_file);
    std::vector<hsize_t> m_off(N_out), m_cnt(N_out);
    std::vector<std::vector<hsize_t>> box_off, box_cnt;
    std::vector<std::pair<size_t, size_t>> runs;
    size_t n_padded = 0, n_chunks = 0, n_runs = 0;
    hsize_t npts_total = 0;
    double sel_ms = 0.0, read_ms = 0.0, h2d_ms = 0.0;
    bool copies_in_flight = false;
    struct PinnedBufSettler {
        PhdfCtx* ctx;
        bool* in_flight;
        ~PinnedBufSettler() {
#if LRX_LEG_DEVICE
            if (*in_flight) {
                const lrx::gpu::Error st = lrx::gpu::event_synchronize(ctx->h2d_event);
                if (st != lrx::gpu::kSuccess) {
                    std::fprintf(stderr,
                        "[phdf5 ERROR rank=%d] " LRX_GPU_API "EventSynchronize(PinnedBufSettler) failed: %s\n",
                        ctx->rank, lrx::gpu::error_string(st));
                    std::fflush(stderr);
                    return;
                }
            }
#else
            (void)in_flight;
#endif
            settle_pinned_buf(ctx);
        }
    } pinned_settler{ctx, &copies_in_flight};

    for (hsize_t r0 = 0; r0 < n_rows; r0 += rows_per_chunk, ++n_chunks) {
        const hsize_t r1 = std::min<hsize_t>(n_rows, r0 + rows_per_chunk);
        auto t_c0 = now();
        H5Sselect_none(filespace);
        H5Sselect_none(memspace);
        box_off.clear();
        box_cnt.clear();
        for (int k = 0; k < n_kchunk; ++k) {
            for (int d = 0, fi = 0; d < N_out; ++d) {
                if (d == kchunk_axis) { m_off[d] = (hsize_t)k; m_cnt[d] = 1; }
                else { m_off[d] = 0; m_cnt[d] = file_counts[k][fi++]; }
            }
            const hsize_t lo = std::max<hsize_t>(m_off[0], r0);
            const hsize_t hi = std::min<hsize_t>(m_off[0] + m_cnt[0], r1);
            if (hi <= lo) continue;
            f_off = file_offsets[k];
            f_cnt = file_counts[k];
            if (!rows_are_windows) {
                f_off[0] += lo - m_off[0];
                f_cnt[0] = hi - lo;
            }
            m_off[0] = lo;
            m_cnt[0] = hi - lo;
            bool empty = false;
            for (auto c : f_cnt) if (c == 0) empty = true;
            if (empty) continue;
            if (H5Sselect_hyperslab(filespace, H5S_SELECT_OR, f_off.data(),
                                    nullptr, f_cnt.data(), nullptr) < 0) {
                std::ostringstream os;
                os << "phdf5 read_kchunk_union: file H5Sselect_hyperslab(OR) "
                   << "failed at k=" << k;
                fail_spaces(ffi::ErrorCode::kInternal, os.str());
                return;
            }
            if (H5Sselect_hyperslab(memspace, H5S_SELECT_OR, m_off.data(),
                                    nullptr, m_cnt.data(), nullptr) < 0) {
                std::ostringstream os;
                os << "phdf5 read_kchunk_union: mem H5Sselect_hyperslab(OR) "
                   << "failed at k=" << k;
                fail_spaces(ffi::ErrorCode::kInternal, os.str());
                return;
            }
            box_off.push_back(m_off);
            box_cnt.push_back(m_cnt);
        }
        const hssize_t npts_file = H5Sget_select_npoints(filespace);
        const hssize_t npts_mem  = H5Sget_select_npoints(memspace);
        if (npts_file != npts_mem || npts_file < 0) {
            std::ostringstream os;
            os << "phdf5 read_kchunk_union: selection size mismatch — "
               << "filespace=" << npts_file << " memspace=" << npts_mem
               << " (overlapping per-k slabs?)";
            fail_spaces(ffi::ErrorCode::kInvalidArgument, os.str());
            return;
        }
        const size_t chunk_bytes = (size_t)npts_file * element_size;
        if (chunk_bytes > chunk_cap) {
            std::ostringstream os;
            os << "phdf5 read_kchunk_union: chunk of " << chunk_bytes
               << " bytes exceeds its staging (" << chunk_cap << ")";
            fail_spaces(ffi::ErrorCode::kInternal, os.str());
            return;
        }
        char* buf = ring[n_chunks & 1];
        auto t_c1 = now();
        if (npts_file > 0 || collective) {
            const hsize_t n1 = std::max<hsize_t>((hsize_t)npts_file, 1);
            hid_t packed = H5Screate_simple(1, &n1, nullptr);
            if (packed < 0 || (npts_file == 0 && H5Sselect_none(packed) < 0)) {
                if (packed >= 0) H5Sclose(packed);
                fail_spaces(ffi::ErrorCode::kInternal,
                            "phdf5 read_kchunk_union: packed memory space failed");
                return;
            }
            herr_t st = H5Dread(ds_id, native_type, packed, filespace, dxpl, buf);
            H5Sclose(packed);
            if (st < 0) {
                fail_spaces(ffi::ErrorCode::kInternal,
                            "phdf5 read_kchunk_union: H5Dread failed");
                return;
            }
        }
        auto t_c2 = now();
#if LRX_LEG_DEVICE
        if (copies_in_flight) {
            if (lrx::gpu::Error se = lrx::gpu::event_synchronize(ctx->h2d_event);
                se != lrx::gpu::kSuccess) {
                fail_spaces(ffi::ErrorCode::kInternal,
                    std::string("phdf5 read_kchunk_union: " LRX_GPU_API "EventSynchronize(h2d_event): ") +
                    lrx::gpu::error_string(se));
                return;
            }
            copies_in_flight = false;
        }
#endif
        if (npts_file > 0) {
            runs.clear();
            for_each_union_run(mem_shape, kchunk_axis, box_off, box_cnt,
                               [&](hsize_t at, hsize_t len) {
                const size_t a = (size_t)at * element_size;
                const size_t l = (size_t)len * element_size;
                if (!runs.empty() && runs.back().first + runs.back().second == a)
                    runs.back().second += l;
                else
                    runs.emplace_back(a, l);
            });
            size_t cursor = 0;
            for (const auto& r : runs) cursor += r.second;
            if (cursor != chunk_bytes) {
                std::ostringstream os;
                os << "phdf5 read_kchunk_union: runs cover " << cursor
                   << " bytes of a " << chunk_bytes << "-byte chunk";
                fail_spaces(ffi::ErrorCode::kInternal, os.str());
                return;
            }
            n_runs += runs.size();
            cursor = 0;
#if !LRX_LEG_DEVICE
            for (const auto& r : runs) {
                std::memcpy(static_cast<char*>(d_dst) + r.first, buf + cursor,
                            r.second);
                cursor += r.second;
            }
#else
            lrx::gpu::Error ce = lrx::gpu::kSuccess;
            if (chunk_bytes >= runs.size() * (size_t{64} << 10)) {
                for (const auto& r : runs) {
                    if (ce == lrx::gpu::kSuccess)
                        ce = lrx::gpu::memcpy_async(
                            static_cast<char*>(d_dst) + r.first, buf + cursor,
                            r.second, lrx::gpu::kHostToDevice, ctx->stream);
                    cursor += r.second;
                }
            } else {
                char* pad = static_cast<char*>(ctx->pinned_buf) + 2 * chunk_cap;
                const size_t base = (size_t)r0 * row_bytes;
                const size_t span = (size_t)(r1 - r0) * row_bytes;
                std::memset(pad, 0, span);
                for (const auto& r : runs) {
                    std::memcpy(pad + (r.first - base), buf + cursor, r.second);
                    cursor += r.second;
                }
                ++n_padded;
                ce = lrx::gpu::memcpy_async(static_cast<char*>(d_dst) + base, pad,
                                            span, lrx::gpu::kHostToDevice,
                                            ctx->stream);
            }
            if (ce != lrx::gpu::kSuccess) {
                fail_spaces(ffi::ErrorCode::kInternal,
                    std::string("phdf5 read_kchunk_union: " LRX_GPU_API "MemcpyAsync: ") +
                    lrx::gpu::error_string(ce));
                return;
            }
            if (lrx::gpu::Error re = lrx::gpu::event_record(ctx->h2d_event, ctx->stream);
                re != lrx::gpu::kSuccess) {
                fail_spaces(ffi::ErrorCode::kInternal,
                    std::string("phdf5 read_kchunk_union: " LRX_GPU_API "EventRecord(h2d_event): ") +
                    lrx::gpu::error_string(re));
                return;
            }
            copies_in_flight = true;
#endif
        }
        auto t_c3 = now();
        npts_total += (hsize_t)npts_file;
        sel_ms  += ms(t_c0, t_c1);
        read_ms += ms(t_c1, t_c2);
        h2d_ms  += ms(t_c2, t_c3);
    }
    H5Sclose(memspace);
    H5Sclose(filespace);
    if (ctx->timing_enabled) {
        ctx->read_calls.fetch_add(1, std::memory_order_relaxed);
        ctx->read_bytes.fetch_add(static_cast<uint64_t>(npts_total) * element_size,
                                  std::memory_order_relaxed);
        ctx->read_ns.fetch_add(static_cast<uint64_t>(read_ms * 1.0e6),
                               std::memory_order_relaxed);
    }

#if LRX_LEG_DEVICE
    {
        lrx::gpu::Error fe = lrx::gpu::event_record(ctx->h2d_event, ctx->stream);
        if (fe == lrx::gpu::kSuccess)
            fe = lrx::gpu::stream_wait_event(xla_stream, ctx->h2d_event, 0);
        if (fe != lrx::gpu::kSuccess) {
            fail_task(ffi::ErrorCode::kInternal,
                std::string("phdf5 read_kchunk_union: " LRX_GPU_API " h2d fence failed: ") +
                lrx::gpu::error_string(fe));
            return;
        }
    }
#endif
    auto t_h2d = now();

    if (do_time && ctx->rank == 0) {
        std::fprintf(stderr,
            "[phdf5 kchunk-union r0] n_k=%d bytes/rank=%zu chunks=%zu "
            "rows/chunk=%llu staging=%zu  prev_h2d_wait=%.2f  zero=%.2f  "
            "select=%.2f  read=%.2f  scatter=%.2f (runs=%zu, padded chunks=%zu)"
            "  total=%.2f (ms)  [selected_elts=%lld, %s]\n",
            n_kchunk, bytes, n_chunks, (unsigned long long)rows_per_chunk,
            (size_t)kStagingChunks * chunk_cap,
            ms(t0, t_prev_h2d_done), ms(t_prev_h2d_done, t_pin),
            sel_ms, read_ms, h2d_ms, n_runs, n_padded, ms(t0, t_h2d),
            (long long)npts_total, collective ? "collective" : "independent");
    }
    promise.SetAvailable();
}

static ffi::Future ReadKchunkUnionDispatch(
    LRX_STREAM_PARAM
    ffi::AnyBuffer dst,
    ffi::Result<ffi::AnyBuffer> A_out,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat,
    int64_t n_kchunk_attr,
    int64_t kchunk_axis_attr)
{
    static constexpr const char* kWho = "phdf5 read_kchunk_union";
    if (dst.untyped_data() != A_out->untyped_data()) {
        return make_error_future(ffi::ErrorCode::kInvalidArgument,
            "GATE phdf5_posted_control: phdf5 read_kchunk_union: output is not "
            "the aliased destination SlabIO posted for (input_output_aliases "
            "not honoured)");
    }
    std::vector<int64_t> control;
    PhdfCtx* ctx = nullptr;
    std::string err;
    if (!take_validated_control(
            reinterpret_cast<uint64_t>(A_out->untyped_data()),
            kCtlReadKchunkUnion, kWho, 4, SIZE_MAX, 0,
            mesh_shape, axis_count_per_dim, axis_flat,
            &control, &ctx, &err)) {
        return make_error_future(ffi::ErrorCode::kInvalidArgument, err);
    }
    auto fail = [ctx](ffi::ErrorCode code, const std::string& msg) {
        announce_error(ctx, msg);
        return make_error_future(code, msg);
    };

    const hid_t ds_id = (hid_t)control[1];
    const auto dims = A_out->dimensions();
    if (dims.size() < 2) {
        return fail(ffi::ErrorCode::kInvalidArgument,
                    "phdf5 read_kchunk_union: output must have >= 2 dims");
    }
    const size_t N_out = dims.size();
    const size_t N_file = N_out - 1;
    if (kchunk_axis_attr < 0 || (size_t)kchunk_axis_attr >= N_out) {
        return fail(ffi::ErrorCode::kInvalidArgument,
                    "phdf5 read_kchunk_union: kchunk_axis out of range");
    }
    const int kax = (int)kchunk_axis_attr;
    const int64_t n_kchunk = (int64_t)dims[kax];
    if (n_kchunk != n_kchunk_attr) {
        return fail(ffi::ErrorCode::kInvalidArgument,
                    "phdf5 read_kchunk_union: dims[kchunk_axis] mismatch vs n_kchunk attr");
    }
    if (axis_count_per_dim.size() != N_file) {
        return fail(ffi::ErrorCode::kInvalidArgument,
                    "phdf5 read_kchunk_union: axis_count_per_dim / N_file mismatch");
    }
    if (control[2] != n_kchunk || control[3] != (int64_t)N_file ||
        control.size() != 4 + 2 * (size_t)n_kchunk * N_file) {
        std::ostringstream os;
        os << "phdf5 read_kchunk_union: posted control names n_kchunk="
           << control[2] << " N_file=" << control[3] << " in " << control.size()
           << " values; want " << 4 + 2 * (size_t)n_kchunk * N_file;
        return fail(ffi::ErrorCode::kInvalidArgument, os.str());
    }

    std::vector<int64_t> rank_coord_per_dim;
    if (!compute_rank_coords(ctx, kWho, mesh_shape, axis_count_per_dim,
                             axis_flat, &rank_coord_per_dim, nullptr, &err)) {
        return fail(ffi::ErrorCode::kInvalidArgument, err);
    }
    std::vector<char> sharded(N_file, 0);
    for (size_t d = 0; d < N_file; ++d) sharded[d] = axis_count_per_dim[d] > 0;
    std::vector<hsize_t> per_rank_max(N_file);
    for (size_t d = 0, di = 0; d < N_out; ++d) {
        if ((int)d != kax) per_rank_max[di++] = (hsize_t)dims[d];
    }

    const int64_t* off_host = control.data() + 4;
    const int64_t* cnt_host = off_host + (size_t)n_kchunk * N_file;
    std::vector<std::vector<hsize_t>> offsets((size_t)n_kchunk, std::vector<hsize_t>(N_file, 0));
    std::vector<std::vector<hsize_t>> counts((size_t)n_kchunk, std::vector<hsize_t>(N_file, 0));
    for (int64_t k = 0; k < n_kchunk; ++k) {
        for (size_t d = 0; d < N_file; ++d) {
            const int64_t off = off_host[(size_t)k * N_file + d]
                              + rank_coord_per_dim[d] * (int64_t)per_rank_max[d];
            const int64_t cnt = cnt_host[(size_t)k * N_file + d];
            if (off < 0 || cnt < 0 || cnt > (int64_t)per_rank_max[d]) {
                std::ostringstream os;
                os << "phdf5 read_kchunk_union: bad (off,cnt) at k=" << k
                   << " d=" << d << " off=" << off << " cnt=" << cnt
                   << " max=" << per_rank_max[d];
                return fail(ffi::ErrorCode::kInvalidArgument, os.str());
            }
            offsets[(size_t)k][d] = (hsize_t)off;
            counts[(size_t)k][d] = (hsize_t)cnt;
        }
    }

    // Validate strictly monotonic, non-overlapping file_offsets across k so
    // H5S_SELECT_OR file order matches for_each_union_run's k=0..n_kchunk-1 unpack order.
    for (int64_t k = 1; k < n_kchunk; ++k) {
        const int64_t* prev_off = off_host + (size_t)(k - 1) * N_file;
        const int64_t* cur_off  = off_host + (size_t)k * N_file;
        size_t diff_d = N_file;
        for (size_t d = 0; d < N_file; ++d) {
            if (prev_off[d] != cur_off[d]) {
                diff_d = d;
                break;
            }
        }
        if (diff_d == N_file || prev_off[diff_d] > cur_off[diff_d]) {
            std::ostringstream os;
            os << "phdf5 read_kchunk_union: file_offsets must be strictly monotonic "
               << "and non-overlapping at k=" << (k - 1) << " -> " << k;
            return fail(ffi::ErrorCode::kInvalidArgument, os.str());
        }
        bool prev_empty = false, cur_empty = false;
        for (size_t d = 0; d < N_file; ++d) {
            if (counts[(size_t)(k - 1)][d] == 0) prev_empty = true;
            if (counts[(size_t)k][d] == 0) cur_empty = true;
        }
        if (!prev_empty && !cur_empty) {
            for (size_t d = (size_t)kax; d < diff_d; ++d) {
                if (counts[(size_t)(k - 1)][d] > 1 || counts[(size_t)k][d] > 1) {
                    std::ostringstream os;
                    os << "phdf5 read_kchunk_union: interleaved windows along dim " << d
                       << " at k=" << (k - 1) << " -> " << k;
                    return fail(ffi::ErrorCode::kInvalidArgument, os.str());
                }
            }
            const hsize_t gap = offsets[(size_t)k][diff_d] - offsets[(size_t)(k - 1)][diff_d];
            if (counts[(size_t)(k - 1)][diff_d] > gap) {
                std::ostringstream os;
                os << "phdf5 read_kchunk_union: overlapping file_offsets at dim " << diff_d
                   << " between k=" << (k - 1) << " and k=" << k;
                return fail(ffi::ErrorCode::kInvalidArgument, os.str());
            }
        }
    }

    size_t element_size = 0;
    hid_t native_type = H5I_INVALID_HID;
    if (!native_type_of(A_out->element_type(), &native_type, &element_size)) {
        return fail(ffi::ErrorCode::kInvalidArgument,
                    "phdf5 read_kchunk_union: unsupported dtype");
    }

    ffi::Promise promise;
    ffi::Future future(promise);
    auto task = [ctx,
#if LRX_LEG_DEVICE
                 xla_stream,
#endif
                 ds_id, native_type, d_dst = A_out->untyped_data(), element_size,
                 offsets = std::move(offsets), counts = std::move(counts),
                 per_rank_max = std::move(per_rank_max),
                 sharded = std::move(sharded), kax,
                 promise = std::move(promise)]() mutable
    {
        async_read_kchunk_union_worker(
            LRX_STREAM_ARG
            ctx, ds_id, native_type, d_dst, element_size,
            std::move(offsets), std::move(counts),
            std::move(per_rank_max), std::move(sharded), kax,
            std::move(promise));
    };
#if LRX_LEG_DEVICE
    {
        lrx::gpu::Error oe = lrx::gpu::event_record(ctx->order_event, xla_stream);
        if (oe == lrx::gpu::kSuccess)
            oe = lrx::gpu::stream_wait_event(ctx->stream, ctx->order_event, 0);
        if (oe != lrx::gpu::kSuccess) {
            return fail(ffi::ErrorCode::kInternal,
                std::string("phdf5 read_kchunk_union: " LRX_GPU_API " order fence failed: ") +
                lrx::gpu::error_string(oe));
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lk(ctx->queue_mu);
        ctx->task_queue.emplace_back(std::move(task));
    }
    ctx->queue_cv.notify_one();
    return future;
}

}  // namespace lorrax_ffi::phdf5

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LRX_PHDF_HANDLER(PhdfRead), lorrax_ffi::phdf5::ReadDispatch,
    xla::ffi::Ffi::Bind()
        LRX_PHDF_STREAM_CTX
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<xla::ffi::Span<const int64_t>>("mesh_shape")
        .Attr<xla::ffi::Span<const int64_t>>("axis_count_per_dim")
        .Attr<xla::ffi::Span<const int64_t>>("axis_flat"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LRX_PHDF_HANDLER(PhdfReadKchunkUnion),
    lorrax_ffi::phdf5::ReadKchunkUnionDispatch,
    xla::ffi::Ffi::Bind()
        LRX_PHDF_STREAM_CTX
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<xla::ffi::Span<const int64_t>>("mesh_shape")
        .Attr<xla::ffi::Span<const int64_t>>("axis_count_per_dim")
        .Attr<xla::ffi::Span<const int64_t>>("axis_flat")
        .Attr<int64_t>("n_kchunk")
        .Attr<int64_t>("kchunk_axis"));

#if H5_VERSION_GE(1, 14, 0)
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LRX_PHDF_HANDLER(PhdfReadMulti), lorrax_ffi::phdf5::ReadMultiDispatch,
    xla::ffi::Ffi::Bind()
        LRX_PHDF_STREAM_CTX
        .RemainingArgs()
        .RemainingRets()
        .Attr<xla::ffi::Span<const int64_t>>("mesh_shape")
        .Attr<xla::ffi::Span<const int64_t>>("axis_count_per_dim")
        .Attr<xla::ffi::Span<const int64_t>>("axis_flat"));
#endif
