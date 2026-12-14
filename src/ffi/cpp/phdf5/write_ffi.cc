// write_ffi.cc — parallel-HDF5 XLA FFI async write handlers (PhdfWrite,
// PhdfWriteIndependent).  Compiles unchanged for CUDA, ROCm, and host legs via
// platform_seam.h (LRX_LEG_DEVICE).
//
// Work split:
//   - XLA thread: validate posted control + hyperslab; on device legs stage D2H
//     into ctx->pinned_buf via pooled order_event / d2h_event (no per-call
//     event create/destroy); on host leg read the XLA operand in place.
//   - ctx->writer_thread (single FIFO thread per file so collective H5Dwrite
//     rendezvous order matches across ranks): sync d2h_event, optional
//     require_finite scan, H5Dwrite, promise.SetAvailable().

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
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

static bool write_debug_enabled() { return env_flag("LORRAX_DEBUG_PRINT", false); }

static std::string h5_object_name(hid_t id)
{
    ssize_t n = H5Iget_name(id, nullptr, 0);
    if (n <= 0) return "<unknown>";
    std::string name((size_t)n + 1, '\0');
    H5Iget_name(id, name.data(), (size_t)n + 1);
    name.resize((size_t)n);
    return name;
}

// First NaN/Inf scalar of width 4 or 8 in ``bytes``, or SIZE_MAX.
static size_t first_nonfinite(const void* p, size_t bytes, int width)
{
    const unsigned char* b = static_cast<const unsigned char*>(p);
    if (width == 8) {
        constexpr uint64_t mask = 0x7ff0000000000000ULL;
        for (size_t i = 0, n = bytes / 8; i < n; ++i) {
            uint64_t u; std::memcpy(&u, b + 8 * i, 8);
            if ((u & mask) == mask) return i;
        }
    } else if (width == 4) {
        constexpr uint32_t mask = 0x7f800000u;
        for (size_t i = 0, n = bytes / 4; i < n; ++i) {
            uint32_t u; std::memcpy(&u, b + 4 * i, 4);
            if ((u & mask) == mask) return i;
        }
    }
    return SIZE_MAX;
}

static void async_worker(
    PhdfCtx* ctx,
    hid_t ds_id,
    hid_t native_type,
    std::vector<hsize_t> offset,
    std::vector<hsize_t> file_count,
    std::vector<hsize_t> mem_dims,
    std::vector<int64_t> offset_base,    // replicated
    std::vector<int64_t> valid_shape,    // replicated
    void* src_buf,
    bool wait_for_d2h,
    size_t bytes,
    bool collective,
    int finite_width,
    ffi::Promise promise)
{
    const bool do_time = write_debug_enabled();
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
    bool d2h_synced = !wait_for_d2h;
    struct WritePinnedSettler {
        PhdfCtx* ctx;
        bool active;
        bool* synced;
        ~WritePinnedSettler() {
            if (!active) return;
            if (!*synced) {
                const lrx::gpu::Error st = lrx::gpu::event_synchronize(ctx->d2h_event);
                if (st != lrx::gpu::kSuccess) {
                    std::fprintf(stderr,
                        "[phdf5 ERROR rank=%d] " LRX_GPU_API "EventSynchronize(WritePinnedSettler) failed: %s\n",
                        ctx->rank, lrx::gpu::error_string(st));
                    std::fflush(stderr);
                    return;
                }
            }
            settle_pinned_buf(ctx);
        }
    } pinned_settler{ctx, wait_for_d2h, &d2h_synced};
    if (wait_for_d2h) {
        const lrx::gpu::Error se = lrx::gpu::event_synchronize(ctx->d2h_event);
        if (se != lrx::gpu::kSuccess) {
            fail_task(ffi::ErrorCode::kInternal,
                std::string("phdf5 async write: " LRX_GPU_API "EventSynchronize(d2h_event) failed: ") +
                lrx::gpu::error_string(se));
            return;
        }
        d2h_synced = true;
    }
#else
    (void)wait_for_d2h;
#endif
    auto t_d2h = now();

    const int rank = (int)offset.size();
    hid_t filespace = H5Dget_space(ds_id);
    if (filespace < 0) {
        fail_task(ffi::ErrorCode::kInternal,
                  "phdf5 async write: H5Dget_space failed");
        return;
    }
    {
        std::string rank_err;
        if (!check_dataset_rank(filespace, rank, "phdf5 async write",
                                nullptr, &rank_err)) {
            rank_err += " ds=" + h5_object_name(ds_id);
            H5Sclose(filespace);
            fail_task(ffi::ErrorCode::kInternal, rank_err);
            return;
        }
    }
    std::vector<hsize_t> extent((size_t)rank, 0);
    std::vector<hsize_t> max_extent((size_t)rank, 0);
    if (H5Sget_simple_extent_dims(filespace, extent.data(), max_extent.data()) < 0) {
        H5Sclose(filespace);
        fail_task(ffi::ErrorCode::kInternal,
                  "phdf5 async write: H5Sget_simple_extent_dims failed");
        return;
    }

    // Emptiness is per-rank (padding/replica dedup); logical bounds check is
    // rank-invariant over replicated offset_base + valid_shape.
    bool empty_selection = false, globally_empty = false, out_of_bounds = false;
    for (int d = 0; d < rank; ++d) {
        if (file_count[(size_t)d] == 0) empty_selection = true;
        if (valid_shape[(size_t)d] == 0) globally_empty = true;
    }
    if (!globally_empty) {
        for (int d = 0; d < rank; ++d) {
            if ((hsize_t)(offset_base[(size_t)d] + valid_shape[(size_t)d]) >
                extent[(size_t)d]) {
                out_of_bounds = true;
            }
        }
    }
    const bool debug = do_time;
    if (debug || out_of_bounds) {
        std::fprintf(stderr,
            "[phdf5-write rank=%d ds=%s id=%lld] extent=%s offset=%s count=%s "
            "mem_dims=%s base=%s valid=%s collective=%d oob=%d empty=%d\n",
            ctx->rank, h5_object_name(ds_id).c_str(), (long long)ds_id,
            vec_to_string(extent).c_str(), vec_to_string(offset).c_str(),
            vec_to_string(file_count).c_str(), vec_to_string(mem_dims).c_str(),
            vec_to_string(offset_base).c_str(), vec_to_string(valid_shape).c_str(),
            collective ? 1 : 0, out_of_bounds ? 1 : 0, empty_selection ? 1 : 0);
        std::fflush(stderr);
    }
    if (out_of_bounds) {
        std::ostringstream os;
        os << "phdf5 async write: logical slab out of bounds"
           << " ds=" << h5_object_name(ds_id)
           << " extent=" << vec_to_string(extent)
           << " offset_base=" << vec_to_string(offset_base)
           << " valid_shape=" << vec_to_string(valid_shape)
           << " (this rank: offset=" << vec_to_string(offset)
           << " count=" << vec_to_string(file_count) << ")"
           << " rank=" << ctx->rank
           << " -- refused identically on every rank";
        H5Sclose(filespace);
        promise.SetError(ffi::Error(ffi::ErrorCode::kInternal, os.str()));
        return;
    }

    hid_t memspace = H5Screate_simple(rank, mem_dims.data(), nullptr);
    if (memspace < 0) {
        H5Sclose(filespace);
        fail_task(ffi::ErrorCode::kInternal,
                  "phdf5 async write: H5Screate_simple(memspace) failed");
        return;
    }
    auto fail_spaces = [&](const char* msg, bool print_h5) {
        if (print_h5 && debug) H5Eprint2(H5E_DEFAULT, stderr);
        H5Sclose(memspace);
        H5Sclose(filespace);
        fail_task(ffi::ErrorCode::kInternal, msg);
    };
    auto t_spaces = now();

    if (empty_selection) {
        if (H5Sselect_none(filespace) < 0 || H5Sselect_none(memspace) < 0) {
            fail_spaces("phdf5 async write: H5Sselect_none failed", false);
            return;
        }
    } else if (H5Sselect_hyperslab(filespace, H5S_SELECT_SET,
                                   offset.data(), nullptr,
                                   file_count.data(), nullptr) < 0) {
        fail_spaces("phdf5 async write: H5Sselect_hyperslab failed", true);
        return;
    } else {
        std::vector<hsize_t> mem_start((size_t)rank, 0);
        if (H5Sselect_hyperslab(memspace, H5S_SELECT_SET,
                                mem_start.data(), nullptr,
                                file_count.data(), nullptr) < 0) {
            fail_spaces("phdf5 async write: H5Sselect_hyperslab(mem) failed", true);
            return;
        }
    }

    auto t_select = now();

    // require_finite: a rank holding a NaN/Inf writes nothing (H5S_NONE) while
    // remaining inside the collective, then fails its Promise afterward.
    const size_t bad_at = finite_width ? first_nonfinite(src_buf, bytes, finite_width)
                                       : SIZE_MAX;
    if (bad_at != SIZE_MAX) {
        if (H5Sselect_none(filespace) < 0 || H5Sselect_none(memspace) < 0) {
            fail_spaces("phdf5 async write: H5Sselect_none(nonfinite) failed", false);
            return;
        }
    }
    hid_t dxpl = collective ? ctx->dxpl_coll : ctx->dxpl_indep;
    herr_t st = 0;
    uint64_t selected_total = 0;
    const size_t elt_size = H5Tget_size(native_type);
    if (bytes > kMaxMpioTransferBytes) {
        st = run_chunked_hyperslab_xfer(
            filespace, memspace, offset, file_count, mem_dims, elt_size,
            /*force_empty=*/(empty_selection || bad_at != SIZE_MAX),
            [&](hid_t ms, hid_t fs) {
                const herr_t cst = H5Dwrite(ds_id, native_type, ms, fs, dxpl, src_buf);
                if (cst >= 0 && ctx->timing_enabled) {
                    const hssize_t sel = H5Sget_select_npoints(fs);
                    if (sel > 0) selected_total += static_cast<uint64_t>(sel);
                }
                return cst;
            });
    } else {
        st = H5Dwrite(ds_id, native_type, memspace, filespace, dxpl, src_buf);
        if (st >= 0 && ctx->timing_enabled) {
            const hssize_t sel = H5Sget_select_npoints(filespace);
            if (sel > 0) selected_total = static_cast<uint64_t>(sel);
        }
    }
    if (st < 0 && debug) H5Eprint2(H5E_DEFAULT, stderr);
    auto t_write = now();
    if (ctx->timing_enabled && st >= 0) {
        ctx->write_calls.fetch_add(1, std::memory_order_relaxed);
        ctx->write_bytes.fetch_add(selected_total * elt_size,
                                   std::memory_order_relaxed);
        ctx->write_ns.fetch_add(static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_write - t_select).count()), std::memory_order_relaxed);
    }

    H5Sclose(memspace);
    H5Sclose(filespace);

    if (st < 0) {
        fail_task(ffi::ErrorCode::kInternal,
                  "phdf5 async write: H5Dwrite failed ds=" +
                  h5_object_name(ds_id));
        return;
    }
    if (bad_at != SIZE_MAX) {
        std::ostringstream os;
        os << "GATE slab_io_write_finite: got: a non-finite value at scalar "
           << bad_at << " of rank " << ctx->rank << "'s block of "
           << h5_object_name(ds_id) << "; want: every value finite "
           << "(write_slab require_finite=True); this rank wrote nothing and "
           << "every rank raises at the next read or close, so the write is "
           << "never published";
        fail_task(ffi::ErrorCode::kInvalidArgument, os.str());
        return;
    }

    if (do_time && ctx->rank == 0) {
        const double wr_ms = ms(t_select, t_write);
        std::fprintf(stderr,
            "[phdf5 write r0] ds=%s bytes/rank=%zu coll=%d empty=%d  "
            "d2h_wait=%.2f  spaces=%.2f  select=%.2f  write=%.2f  "
            "total=%.2f (ms)  %.0f MB/s\n",
            h5_object_name(ds_id).c_str(), bytes,
            collective ? 1 : 0, empty_selection ? 1 : 0,
            ms(t0, t_d2h), ms(t_d2h, t_spaces), ms(t_spaces, t_select),
            wr_ms, ms(t0, t_write),
            (wr_ms > 0.0 ? (double)bytes / 1e3 / wr_ms : 0.0));
        std::fflush(stderr);
    }
    promise.SetAvailable();
}

static ffi::Future WriteDispatchImpl(
    bool independent,
    LRX_STREAM_PARAM
    ffi::AnyBuffer A,
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> token_out,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat)
{
    static constexpr const char* kWho = "phdf5 write";
    const auto dims = A.dimensions();
    const size_t N = dims.size();
    if (N == 0) {
        return make_error_future(ffi::ErrorCode::kInvalidArgument,
            "phdf5 write: operand is 0-D; there is no hyperslab to write");
    }

    std::vector<int64_t> control;
    PhdfCtx* ctx = nullptr;
    std::string err;
    if (!take_validated_control(
            reinterpret_cast<uint64_t>(A.untyped_data()),
            independent ? kCtlWriteIndependent : kCtlWrite,
            kWho, 2 + 2 * N, 3 + 2 * N, N,
            mesh_shape, axis_count_per_dim, axis_flat,
            &control, &ctx, &err)) {
        return make_error_future(ffi::ErrorCode::kInvalidArgument, err);
    }
    auto fail = [ctx](ffi::ErrorCode code, const std::string& msg) {
        announce_error(ctx, msg);
        return make_error_future(code, msg);
    };

    const int64_t write_flags = control.size() == 3 + 2 * N ? control.back() : 0;
    if (write_flags & ~kWriteFlagRequireFinite) {
        std::ostringstream os;
        os << "phdf5 write: unknown flags 0x" << std::hex << write_flags
           << " in the posted control (want kWriteFlagRequireFinite only)";
        return fail(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    const bool require_finite = (write_flags & kWriteFlagRequireFinite) != 0;
    const hid_t dset = (hid_t)control[1];

    std::vector<int64_t> offset_host(control.begin() + 2, control.begin() + 2 + N);
    std::vector<int64_t> valid_shape_host(control.begin() + 2 + N,
                                          control.begin() + 2 + 2 * N);
    std::vector<hsize_t> offset, file_count, mem_dims;
    std::vector<int64_t> coord;
    if (!rank_hyperslab(ctx, kWho, mesh_shape, axis_count_per_dim, axis_flat,
                        dims.begin(), N, offset_host.data(),
                        valid_shape_host.data(), &offset, &file_count,
                        &mem_dims, &err, &coord)) {
        return fail(ffi::ErrorCode::kInvalidArgument, err);
    }

    // Replica dedup: canonical writer has coord 0 on every unconsumed mesh axis;
    // non-canonical replicas write H5S_NONE while staying in the collective.
    std::vector<char> axis_used(mesh_shape.size(), 0);
    for (size_t i = 0; i < axis_flat.size(); ++i) {
        if (axis_flat[i] >= 0 && (size_t)axis_flat[i] < axis_used.size())
            axis_used[(size_t)axis_flat[i]] = 1;
    }
    for (size_t ax = 0; ax < axis_used.size(); ++ax) {
        if (!axis_used[ax] && coord[ax] != 0) {
            std::fill(file_count.begin(), file_count.end(), hsize_t{0});
            break;
        }
    }

    size_t elt_bytes = 0;
    hid_t native_type = H5I_INVALID_HID;
    const auto dtype = A.element_type();
    if (!native_type_of(dtype, &native_type, &elt_bytes)) {
        std::ostringstream os;
        os << "phdf5 write: unsupported dtype " << static_cast<int>(dtype);
        return fail(ffi::ErrorCode::kInvalidArgument, os.str());
    }
    int finite_width = 0;
    if (require_finite) {
        if (dtype == ffi::DataType::F32 || dtype == ffi::DataType::C64) finite_width = 4;
        if (dtype == ffi::DataType::F64 || dtype == ffi::DataType::C128) finite_width = 8;
    }
    if (dset < 0 || H5Iis_valid(dset) <= 0) {
        return fail(ffi::ErrorCode::kInvalidArgument, "phdf5 write: ds_id is invalid");
    }
    size_t bytes = 0;
    if (!checked_buffer_bytes(mem_dims, elt_bytes, kWho, &bytes, &err)) {
        return fail(ffi::ErrorCode::kInvalidArgument, err);
    }
    bool empty_selection = false;
    for (hsize_t c : file_count) {
        if (c == 0) { empty_selection = true; break; }
    }

    static uint64_t kEmptySelectionDummy = 0;
#if !LRX_LEG_DEVICE
    void* src_buf = (bytes == 0) ? static_cast<void*>(&kEmptySelectionDummy) : A.untyped_data();
    const bool wait_for_d2h = false;
    (void)empty_selection;
#else
    void* src_buf = nullptr;
    bool wait_for_d2h = false;
    if (bytes == 0 || (empty_selection && finite_width == 0)) {
        src_buf = &kEmptySelectionDummy;
    } else {
        if (!ensure_pinned(ctx, bytes)) {
            std::ostringstream os;
            os << "phdf5 write: ensure_pinned(" << bytes << ") failed";
            return fail(ffi::ErrorCode::kResourceExhausted, os.str());
        }
        src_buf = ctx->pinned_buf;
        wait_for_d2h = true;

        lrx::gpu::Error oe = lrx::gpu::event_record(ctx->order_event, xla_stream);
        if (oe == lrx::gpu::kSuccess)
            oe = lrx::gpu::stream_wait_event(ctx->stream, ctx->order_event, 0);
        if (oe != lrx::gpu::kSuccess) {
            return fail(ffi::ErrorCode::kInternal,
                std::string("phdf5 write: " LRX_GPU_API "order fence failed: ") +
                lrx::gpu::error_string(oe));
        }
        lrx::gpu::Error ce = lrx::gpu::memcpy_async(
            src_buf, A.untyped_data(), bytes,
            lrx::gpu::kDeviceToHost, ctx->stream);
        if (ce != lrx::gpu::kSuccess) {
            return fail(ffi::ErrorCode::kInternal,
                std::string("phdf5 write: " LRX_GPU_API "MemcpyAsync D2H failed: ") +
                lrx::gpu::error_string(ce));
        }
        lrx::gpu::Error re = lrx::gpu::event_record(ctx->d2h_event, ctx->stream);
        if (re != lrx::gpu::kSuccess) {
            return fail(ffi::ErrorCode::kInternal,
                std::string("phdf5 write: " LRX_GPU_API "EventRecord(d2h_event) failed: ") +
                lrx::gpu::error_string(re));
        }
    }
#endif

    ffi::Promise promise;
    ffi::Future future(promise);
    const bool collective = !independent && ctx->use_collective_write;
    auto task = [ctx, dset, native_type,
                 offset = std::move(offset),
                 file_count = std::move(file_count),
                 mem_dims = std::move(mem_dims),
                 offset_base = std::move(offset_host),
                 valid_shape = std::move(valid_shape_host),
                 src_buf, wait_for_d2h, bytes, collective, finite_width,
                 promise = std::move(promise)]() mutable
    {
        async_worker(ctx, dset, native_type,
                     std::move(offset), std::move(file_count),
                     std::move(mem_dims), std::move(offset_base),
                     std::move(valid_shape), src_buf, wait_for_d2h,
                     bytes, collective, finite_width, std::move(promise));
    };
    {
        std::lock_guard<std::mutex> lk(ctx->queue_mu);
        ctx->task_queue.emplace_back(std::move(task));
    }
    ctx->queue_cv.notify_one();
    (void)token_out;
    return future;
}

static ffi::Future WriteDispatch(
    LRX_STREAM_PARAM
    ffi::AnyBuffer A,
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> token_out,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat)
{
    return WriteDispatchImpl(false, LRX_STREAM_ARG A, token_out, mesh_shape,
                             axis_count_per_dim, axis_flat);
}

static ffi::Future WriteIndependentDispatch(
    LRX_STREAM_PARAM
    ffi::AnyBuffer A,
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> token_out,
    ffi::Span<const int64_t> mesh_shape,
    ffi::Span<const int64_t> axis_count_per_dim,
    ffi::Span<const int64_t> axis_flat)
{
    return WriteDispatchImpl(true, LRX_STREAM_ARG A, token_out, mesh_shape,
                             axis_count_per_dim, axis_flat);
}

}  // namespace lorrax_ffi::phdf5

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LRX_PHDF_HANDLER(PhdfWrite), lorrax_ffi::phdf5::WriteDispatch,
    xla::ffi::Ffi::Bind()
        LRX_PHDF_STREAM_CTX
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::Buffer<xla::ffi::DataType::S32>>()
        .Attr<xla::ffi::Span<const int64_t>>("mesh_shape")
        .Attr<xla::ffi::Span<const int64_t>>("axis_count_per_dim")
        .Attr<xla::ffi::Span<const int64_t>>("axis_flat"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LRX_PHDF_HANDLER(PhdfWriteIndependent),
    lorrax_ffi::phdf5::WriteIndependentDispatch,
    xla::ffi::Ffi::Bind()
        LRX_PHDF_STREAM_CTX
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::Buffer<xla::ffi::DataType::S32>>()
        .Attr<xla::ffi::Span<const int64_t>>("mesh_shape")
        .Attr<xla::ffi::Span<const int64_t>>("axis_count_per_dim")
        .Attr<xla::ffi::Span<const int64_t>>("axis_flat"));
