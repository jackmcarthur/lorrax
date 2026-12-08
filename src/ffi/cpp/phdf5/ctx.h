// ctx.h — per-file context for the parallel-HDF5 FFI.
//
// Created at open_file time on a collective MPI + H5Fcreate path,
// reused across every write to that file, torn down on close_file.
// One PhdfCtx per open file.  openPMD-api pattern: all property lists
// are cached at open time and reused; no per-call churn.

#pragma once

#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

// LORRAX_FFI_NO_CUDA is defined by the host-platform build (see
// cpp/CMakeLists.txt).  The collective MPI-IO read core in
// read_ffi.cc / context.cc is hardware-agnostic; only the device-staging
// tail (H2D vs a plain host memcpy) and the staging-buffer allocator
// (cudaMallocHost vs aligned host malloc) switch on this flag.  The CUDA
// build leaves it undefined and compiles the stream/event/pinned members
// below; the host build drops them.
#include "../common/leg.h"
#if LRX_LEG_DEVICE
#include "gpu_runtime.h"
#endif
#include <mpi.h>
#include <hdf5.h>

namespace lorrax_ffi::phdf5 {

// The ONE boolean grammar for this translation unit family.  Mirrors
// Python's ``file_io/_slab_io_mpi_host._env_flag`` exactly (keep in sync):
//   unset or empty                                  -> default
//   strip + lowercase in {"1", "true", "yes", "on"} -> true
//   anything else ("0", "false", "no", "off", ...)  -> false
//
// It lives in the header, not in context.cc, because it was static there
// and read_ffi.cc could not see it -- so the former timing flag was written as
// a bare `getenv(...) != nullptr` presence test, in which `=0` turns
// timing ON.  That is the same defect this project already post-mortems
// for the Python driver debug switch and a retired early-exit switch
// docstring).  A grammar only one file can reach is a grammar the next
// file will re-invent wrongly.
inline bool env_flag(const char* name, bool default_value) {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_value;
    std::string s(v);
    // strip (all-whitespace strips to "" -> false, matching Python, where
    // only unset / exactly-empty return the default)
    const auto b = s.find_first_not_of(" \t\r\n");
    const auto e = s.find_last_not_of(" \t\r\n");
    s = (b == std::string::npos) ? std::string() : s.substr(b, e - b + 1);
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

// ONE STRUCT BODY, TWO ABI IDENTITIES — and the second is not optional.
//
// The members under `#ifndef LORRAX_FFI_NO_CUDA` below mean the CUDA build
// and the host build lay this struct out DIFFERENTLY.  Until 2026-08-08 both
// layouts were called `lorrax_ffi::phdf5::PhdfCtx`, so both libraries also
// exported one mangled `open_ctx(...) -> PhdfCtx*`, `close_ctx(PhdfCtx*)`,
// `ensure_dataset(PhdfCtx*, ...)`, ... — one name, two incompatible meanings,
// in one RTLD_GLOBAL namespace.  Whichever library was dlopened first answered
// for both, INCLUDING for the other one's own internal calls, so a handler
// could be handed a ctx minted under the other layout and read its fields at
// the wrong offsets.  That is what KNOWN_FAILURES L1's
//
//     offset_base=[0,0,0,4596944070643295330]
//
// is: an IEEE-754 float64 (~0.19) decoded as an int64, because the reader and
// the writer disagreed about where the field was.
//
// Naming the two layouts differently makes that CATEGORY of failure
// unconstructible rather than merely unlikely: `open_ctx` mangles to
// `...PhdfCtxCudaV2...` in one library and `...PhdfCtxHostV2...` in the other,
// so the two symbols cannot collide even if some future build drops the
// visibility control in `exports_{cuda,host}.map`.  Belt AND braces, in that
// order — the version scripts are the belt, this is the braces.
//
// `using PhdfCtx = ...` below keeps every call site, every forward
// declaration and every `reinterpret_cast` in the four phdf5 TUs written the
// way they already were.  The alias is the source-level name; the struct tag
// is the ABI name.  Bump the version when a layout changes in a way that a
// stale .so could be handed — the version is an ABI generation, not a
// release number.
// Per leg (common/leg.h): PhdfCtxHostV2 / PhdfCtxCudaV2 / PhdfCtxRocmV2.
#define LORRAX_PHDF_CTX_TYPE LRX_LEG_TAG(PhdfCtx, V2)

struct LORRAX_PHDF_CTX_TYPE {
    // Identity / process grid
    int rank = -1;
    int world_size = 0;
    int p = 0, q = 0;                            // 2-D mesh shape
    std::string path;

    // Optional per-file native H5D call totals.  Timed at the actual
    // collective call, including time waiting for peer ranks; the Python
    // SlabIO service emits the report after close has drained the worker.
    bool timing_enabled = false;
    std::atomic<uint64_t> read_calls{0}, read_bytes{0}, read_ns{0};
    std::atomic<uint64_t> write_calls{0}, write_bytes{0}, write_ns{0};

    // Owned MPI + HDF5 resources (created at open, destroyed at close).
    MPI_Comm comm            = MPI_COMM_NULL;
    bool     owns_comm       = false;            // dup'd from MPI_COMM_WORLD? then free on close
    hid_t    file_id         = H5I_INVALID_HID;
    hid_t    fapl_id         = H5I_INVALID_HID;  // mpio + coll_meta + align
    hid_t    fcpl_id         = H5I_INVALID_HID;
    hid_t    dxpl_coll       = H5I_INVALID_HID;  // H5FD_MPIO_COLLECTIVE
    hid_t    dxpl_indep      = H5I_INVALID_HID;  // H5FD_MPIO_INDEPENDENT
    // fill=NEVER, alloc=EARLY, CONTIGUOUS layout.  There is no
    // ``H5Pset_chunk`` call anywhere in this subpackage (``git grep
    // H5Pset_chunk`` is empty), so every dataset ``ensure_dataset``
    // creates with this DCPL takes HDF5's contiguous default.  The
    // comment used to say "chunked layout", which contradicted the
    // implementation, ``SlabIO.create_dataset``'s public docstring and
    // the runtime warning alike.  Chunking here would need per-dataset
    // chunk dimensions, not a context-wide property list.
    hid_t    dcpl_id         = H5I_INVALID_HID;

    // Cache of open datasets, keyed by HDF5 path ("ds_name" or
    // "/group/ds_name").  H5Dcreate on first write, H5Dopen on re-open.
    std::unordered_map<std::string, hid_t> open_datasets;
    std::mutex                             datasets_mu;

    // Staging — host buffers H5Dread/H5Dwrite land in before the
    // device-staging tail.  On the CUDA build they are cudaMallocHost-pinned
    // and copied H2D on ``stream`` with completion signalled via
    // ``h2d_event``; on the host build they are plain aligned mallocs and the
    // tail is a std::memcpy into the (host-resident) XLA output buffer.
    // The buffer + capacity fields are shared by both; the CUDA-only
    // stream/event/device fields below are compiled out on the host build.
    //
    // OWNERSHIP.  There are TWO staging buffers per ctx, split by which
    // THREAD may touch them.  The split is the fix for the race the
    // 2026-08-04 audit documented as item 4; before it there was one buffer
    // and the synchronous readers raced the writer thread on it.
    //
    //   ``pinned_buf``  — WRITER-THREAD staging.  Users:
    //        * ``async_read_kchunk_union_worker`` (both platforms), and
    //        * the CUDA async write, whose D2H is kicked from the XLA thread
    //          in ``WriteDispatch`` and consumed by the writer thread's
    //          H5Dwrite (ordered by ``d2h_event`` + the Python worker, which
    //          blocks one write's Future before dispatching the next).
    //      On the HOST build there is no write staging at all — H5Dwrite
    //      reads the XLA input buffer in place — so on the host build this
    //      buffer has exactly ONE producer, the writer thread, and FIFO task
    //      order is the whole of its synchronisation.  ``ensure_pinned``
    //      ENFORCES that on the host build: it refuses, by name, if called
    //      from any thread but ``writer_thread``.  A second synchronous
    //      entry point therefore cannot be added silently — it fails on its
    //      first call instead of corrupting a buffer months later.
    //
    //   ``read_buf``    — SYNCHRONOUS-READER staging, XLA thread.  Users:
    //      ``ReadImpl`` and ``ReadKchunkImpl``, both of which return
    //      ``ffi::Error`` (not a Future).  Their H5Dread calls complete on
    //      the calling XLA thread, but CUDA H2D copies can still be in
    //      flight when the handlers return.  They share one buffer,
    //      which is the relationship they already had; they no longer share
    //      one with the writer thread, which is the relationship that raced.
    //
    // Residual window, CUDA build only: an in-flight async write's D2H
    // (XLA thread) against a queued ``ReadKchunkUnion`` task (writer thread),
    // both on ``pinned_buf``.  Closing it means routing the write staging
    // through the writer queue — a C++ redesign, deliberately not attempted
    // here; it is an open limitation.  The host build, which is the
    // platform LORRAX certifies, does not have it.
    void*        pinned_buf          = nullptr;
    std::atomic<size_t> pinned_capacity{0};
    std::mutex   pinned_mu;
    void*        read_buf            = nullptr;
    std::atomic<size_t> read_capacity{0};
    // Bytes of ``read_buf`` held against the PROCESS-WIDE retained-staging
    // budget (context.cc settle_read_buf); 0 when the buffer is within the
    // per-file bound or is not retained.  XLA thread, like read_buf.
    size_t       read_reserved       = 0;
    // std::hash of ``writer_thread``'s id, published by the thread itself
    // before it runs any task.  A plain integer rather than a
    // std::atomic<std::thread::id> so the guard needs nothing exotic; a hash
    // collision only means one illegal call is not caught.
    std::atomic<unsigned long long> writer_tid_hash{0};
#if LRX_LEG_DEVICE
    // private CUDA stream for D2H/H2D copies.
    lrx::gpu::Stream stream              = nullptr;
    int          cuda_device         = -1;         // CUDA device id the main thread was on at open_ctx time; the writer_thread binds here before running any CUDA API (otherwise GPU pointers from main thread's context aren't recognised → cudaErrorMemoryAllocation on cudaMemcpyAsync).
    // Reused I/O-completion events.  Created in open_ctx, destroyed
    // in close_ctx.  Per-call cudaEventCreate/Destroy blocks for
    // ~800 ms on non-root ranks when xla_stream has a backlog
    // (measured 2026-04-18) — likely a cuda_async stream-ordered
    // allocator interaction.  Pooling: one event for write (D2H
    // completion signalled to writer thread), one for read (H2D
    // completion signalled to xla_stream so downstream ops wait).
    // Safe to reuse because reads and writes are serialised through
    // the Python worker / writer thread.
    lrx::gpu::Event  d2h_event           = nullptr;
    lrx::gpu::Event  h2d_event           = nullptr;
    // ABI 7 ordering fence: recorded on xla_stream and waited on by
    // ``stream`` before every read H2D / write D2H, so the copy follows the
    // work that produced its buffer (the donated destination's fill, the
    // write operand).  Until ABI 6 the control copy-in's xla_stream sync did
    // that as a side effect, on the host.  Device-side only: no host wait.
    lrx::gpu::Event  order_event         = nullptr;
#endif

    // ─── Async-write worker ─────────────────────────────────────────
    // Single dedicated thread drains ``task_queue`` in FIFO order.
    // Every XLA-FFI-dispatched ``write_slab`` enqueues one task; the
    // worker runs the H5Dwrite MPI-IO collective.  One thread per ctx
    // (not per call) guarantees writes rendezvous in the same order
    // on every rank, which is the MPI-IO collective correctness
    // requirement.  (With detached per-call threads, OS scheduling
    // could reorder task execution between ranks and deadlock the
    // collective.)
    std::thread                       writer_thread;
    std::mutex                        queue_mu;
    std::condition_variable           queue_cv;
    std::condition_variable           idle_cv;
    std::deque<std::function<void()>> task_queue;
    bool                              worker_busy   = false;
    bool                              shutdown_flag = false;

    // Transfer modes, set at open time: collective reads AND collective
    // writes (two-phase aggregation; the strided 2-D tile pattern of the
    // production writes is ~3 orders faster collective — scorecard AI —
    // as in the Python phdf5_host writer).  Metadata is
    // non-collective so file-level ops (H5Dcreate/extend) bypass the
    // collective driver; non-collective metadata was also measured
    // ~100 ms faster on OpenMPI small writes.  Writes always
    // drop all-but-one writer of a replica group's identical hyperslab
    // (write_ffi.cc): required for correctness under collective writes
    // (overlapping selections are undefined).
    bool   use_collective_read  = true;
    bool   use_collective_write = true;
    bool   coll_metadata        = false;
    size_t align_threshold   = 1 << 20;          // 1 MiB
    size_t align_length      = 1 << 20;
};

// The source-level name.  Everything below, and every phdf5 TU, says
// `PhdfCtx`; only the emitted symbols carry the leg.
using PhdfCtx = LORRAX_PHDF_CTX_TYPE;

// Grow ctx->pinned_buf (WRITER-THREAD staging) to at least `need_bytes`.
// Idempotent; returns false on allocation failure or on an overflowing
// request.  On the host build it ALSO returns false, with a flushed
// diagnostic, when called from any thread but ``writer_thread`` — see the
// OWNERSHIP block above.  On device legs, when called off ``writer_thread``
// (e.g. WriteDispatchImpl on the XLA thread), waits until any in-flight or
// queued writer_thread task completes so pinned_buf is never reallocated or
// overwritten while the worker reads or settles it.
bool ensure_pinned(PhdfCtx* ctx, size_t need_bytes);

// Wait until ctx->writer_thread has drained task_queue and is idle (no-op if
// already executing on ctx->writer_thread).
void wait_writer_idle(PhdfCtx* ctx);

// Release ctx->pinned_buf when its retained capacity exceeds the per-file cap
// (called on writer_thread after large async writes and union reads finish).
void settle_pinned_buf(PhdfCtx* ctx);

// Grow ctx->read_buf (SYNCHRONOUS-READER staging, XLA thread) to at least
// `need_bytes`.  Same allocator as ensure_pinned, no thread guard: its
// callers are the synchronous read handlers by construction.
bool ensure_read_buf(PhdfCtx* ctx, size_t need_bytes);

// Transfer a large synchronous read buffer to the existing per-file worker
// for release after its queued H2D completes. The caller never waits for the
// copy here. On the host build, release is immediate after memcpy.
void retire_read_buf(PhdfCtx* ctx);

// After a synchronous read: keep ``read_buf`` for the next read when it is
// within the per-file bound (32 MiB) or when it fits the process-wide
// retained budget (256 MiB);
// otherwise retire it.  A buffer above the per-file bound used to be
// retired after every read and re-pinned by the next: the Fe V2 tangential
// constructor paid 16 x ~50 MB re-pins per run, 0.25 s of handler time on
// the dispatch thread (lane slabmr diagnostic run d7a, before this change).
void settle_read_buf(PhdfCtx* ctx);

// ─── THE LIVE-CTX REGISTRY (SLAB_IO_ROOT_CAUSE_AUDIT.md B2) ──────────────
//
// A handler's ctx handle arrives as an int64 in a DEVICE buffer and is turned
// back into a pointer by ``reinterpret_cast<PhdfCtx*>``.  Before B1 that
// buffer was read without stream ordering, so the int64 could be stale
// allocator content: either a garbage address (immediate segfault on the
// first field access) or — worse, because it corrupts quietly — a pointer to
// a PREVIOUS iteration's already-closed ctx, i.e. a use-after-free whose
// damage surfaces somewhere else entirely, e.g. at the next close's
// writer-thread join.  That is the suspected route to S1.
//
// B1 removes the race.  This is the second line: every value that comes off
// that seam is CHECKED against the set of contexts this library currently has
// open before anything dereferences it, so a residual race — from a path we
// have not audited, from a double close, from a handle minted by the other
// platform leg — becomes a named refusal with got/want/fix instead of a
// dereference.  Insert at open (after the ctx is fully built), erase at the
// top of close (before teardown starts).
//
// ``n_live`` is an out-param rather than a second no-argument function on
// purpose: a ``size_t live_ctx_count()`` would mangle IDENTICALLY in the CUDA
// and host legs, and this header's whole ABI-identity argument above is that
// no phdf5 symbol may do that.  Taking a ``PhdfCtx*`` puts the leg tag in the
// mangled name.  (The version script hides both anyway — belt and braces, in
// that order.)
void register_live_ctx(PhdfCtx* ctx);
// Returns whether this pointer WAS live — the erase and the test are one
// locked operation so ``close_ctx`` can use it as the double-close guard
// without a check-then-erase window.
bool unregister_live_ctx(PhdfCtx* ctx);
bool ctx_is_live(const PhdfCtx* ctx, size_t* n_live);

// Per-process staging totals over every live ctx: how many contexts are
// open, and the bytes their ``cudaMallocHost`` buffers (writer staging +
// synchronous-reader staging) currently hold.
//
// WHY THIS EXISTS.  Pinned host memory never appears in
// /proc/self/status's VmLck — that field counts mlock(2) — so the per-map
// memory receipt in the SC loop cannot see a pinned leak from procfs.
// Measured 2026-09-20, map 6 of run 14c: ``cudaMallocHost`` failed for a
// 2 MiB read-staging buffer while RSS was 10.4 GiB of a 256 GiB node and
// VmLck read 0 kB.  These two numbers are the discriminator.  A rising ctx
// count is a ctx-lifecycle leak; a flat count with rising bytes is
// grow-only staging (the writer staging buffer reaches ~270 MB per
// write_ffi.cc).
//
// The PhdfCtx* argument selects this leg's mangled name — the ABI-identity
// rule the registry above exists for — and is otherwise unused, so a
// caller with no open file may pass nullptr.
//
// Capacity growth publishes with release semantics and this diagnostic
// samples with acquire semantics.  The registry lock separately keeps every
// context alive for the duration of the walk.
bool staging_totals(const PhdfCtx* ctx, size_t* n_live, size_t* pinned_bytes);

// ─── POSTED CONTROL (handler ABI 7) ──────────────────────────────────────
// The read, read_multi, read_kchunk_union, write and write_independent
// handlers take NO control operand.  SlabIO posts each call's control values (ctx, dataset ids,
// origin, valid extent) here through a ctypes entry point, keyed by the
// address of the call's OWN data buffer and the handler kind: the output the
// caller allocated and aliased into the call (reads), or the operand (writes).
// The handler takes its entry by that address.  So no device array carries a
// descriptor, there is no D2H copy-in and no xla_stream sync, and the match
// does not depend on the order XLA runs the calls in (a FIFO would: the CPU
// client runs ready programs concurrently, and two same-shape writes would
// swap offsets).  A missing entry is a refusal (GATE phdf5_posted_control),
// never a guess: it means the buffer the handler got is not the one SlabIO
// posted for (an XLA copy defeated the alias), or nothing was posted.
enum ControlKind : int64_t {
    kCtlRead = 1, kCtlReadMulti = 2, kCtlWrite = 3, kCtlWriteIndependent = 4,
    kCtlReadKchunkUnion = 5,
};
// A write's control is {ctx, ds_id, offset[N], valid_shape[N]} and may carry
// ONE trailing flags word.  kWriteFlagRequireFinite: the writer thread checks
// the bytes it already holds (the pinned D2H copy on a device leg, the
// operand on the host leg) before H5Dwrite.  A rank holding a NaN/Inf writes
// nothing (empty selection, still inside the collective) and fails the
// write's Promise, so every rank raises at the next read or at close and a
// store's masks never publish (SlabIO.write_slab require_finite).  This
// replaces a separate jnp.isfinite reduction + D2H read per array.
constexpr int64_t kWriteFlagRequireFinite = 1;
// 0 = posted; 1 = an entry for (addr, kind) is already pending (refused).
int  post_control(uint64_t addr, int64_t kind, const int64_t* v, int64_t n);
bool retract_control(uint64_t addr, int64_t kind);
bool take_control(uint64_t addr, int64_t kind, std::vector<int64_t>* out,
                  std::string* err);
size_t pending_controls();

}  // namespace lorrax_ffi::phdf5
