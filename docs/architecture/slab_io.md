# SlabIO, rank-local scratch & streamed I/O {#top}

`file_io.slab_io.SlabIO` owns sharded HDF5 transport across CUDA, ROCm, and CPU (collective PHDF5,
emulated-CPU serial, and pure-POSIX `async_contig` with `early_alloc`). Rank-local spills share
`file_io._rank_local_scratch.RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`/`DiskPoleSource`),
and write-once tangential banks use `file_io.slab_io.StreamedBank` (`host` mmap or `file` `O_DIRECT`).
Related: [decisions](decisions.md), [ffi_layout](ffi_layout.md), [env_vars](../reference/env_vars.md), [padding](padding.md).

### Choosing a Storage / Offload Primitive

| primitive | access pattern & residency | canonical use |
|---|---|---|
| `QStore` + `staged_q_sweep` | Random-access per-`q` face operators across Tier 1 GPU / Tier 2 Host / Tier 3 Disk (`QDiskSpill` or zero-preload `Hdf5ReadOnlyQStore`) | Canonical default for Class II per-`q` sweeps (`V_q`, `W_q`, Dyson, Coulomb roots) |
| `StreamedBank` | Write-once / read-once per-rank multi-sample bank (`host` lazy mmap or `file` `O_DIRECT`) | Tangential response bank when HBM overflows ([§5](#streamed-tier)) |
| `SlabIO` (`early_alloc=True`, `async_contig=True`) | Persistent shared HDF5 across all `P` ranks (collective PHDF5 + bounded POSIX async write + `open_prefetch`) | Shared on-disk artifacts (`interactions.h5`, `zeta.h5`, `onebody.h5`, `model.h5`) |
| `RankLocalScratchFile` | Low-level unlinked rank-local POSIX scratch with pressure-gated eviction & `CollectiveIOGuard` | Ephemeral backing behind `QDiskSpill`, `ZDiskSpill`, `DiskPoleSource`, and `StreamedBank(kind="file")` |

## 1. Five-law async I/O & compute overlap contract {#five-laws}

1. **Two distinct async models (pure-POSIX workers vs serialized PHDF5 lane).**
   - *Pure-POSIX/NumPy worker pools* (`RankLocalScratchFile`, `StreamedBank`,
     `AsyncContiguousH5RowPrefetcher`, `SlabPrefetcher`, `_ContigMultiDatasetWriter`): all JAX,
     NCCL, MPI, PHDF5, and H2D/D2H calls stay on the main thread; workers touch private fds via
     POSIX `pread`/`pwrite` and GIL-free NumPy (`_parallel_copy_2d`) only.
   - *`file_io._slab_io_ffi._CollectiveLane` (`_LANE`)*: compiles on the main thread and executes pre-compiled
     collective PHDF5/MPI-IO FFI writes in program order on one serialized background lane
     (`phdf5-collective-lane`, <= 2 queued + 1 in-flight write), requiring `MPI_THREAD_MULTIPLE` ([§6](#launcher)).
2. **Bounded strips & depth-1 backpressure.** Every staging strip stays within the canonical PJRT
   pinned-pool caps in [host–device sync §2](host_device_sync.md#placement-cache) (dirty cap
   `_UNEVICTED_DIRTY_CAP_BYTES = 256 MiB`; `StreamedBank` write concurrency
   `max_inflight = min(PIECES_IN_FLIGHT, _io_threads)` with `_io_threads` throttled by Law 4).
   `common.q_sweep.writer_d2h_done_on_submit` reports when GPU operands may be freed on submit.
3. **Explicit drain fence, drain-before-release & sticky cross-rank error consensus.** Drain pending lanes before
   read-after-write, `close()`, or direct h5py access (`quiesce_pending_io()`, `sync_writes()`).
   Collective closes and scratch lifecycles inherit `CollectiveIOGuard`, whose idempotent `close()`
   strictly executes `_drain_io_workers()` inside `try/finally` **before** `_release_io_resources()`
   closes fds or unmaps buffers, then runs unconditional symmetric `agree_io_error` over the host
   KV store so a 1-rank failure never hangs peers (`GATE io_global_commit`).
4. **Page-cache, worker-pool & Lustre OST/MDS governance.** Host dirty pressure stays within the Law-2 cap:
   `RankLocalScratchFile` uses pressure-gated 2-slot `sync_file_range` (`sync_file_range_flush`
   checks `rc == 0`, raises `OSError` on real writeback errors such as `ENOSPC`/`EDQUOT`/`EIO`,
   and falls back to `fdatasync`/`fsync` only when `sync_file_range` is unavailable or unsupported
   (`ENOSYS`/`EOPNOTSUPP`/`EINVAL`)) + `POSIX_FADV_DONTNEED`
   (`"auto"` keeps cache hot while `MemAvailable > max(16 GiB, 0.25·MemTotal)`) and
   `WILLNEED <= 512 MiB`; `RankLocalScratchFile` and `StreamedBank` share `_PROMISED_BY_DEV` and
   the 30 s TTL Lustre quota probe (`_cached_lfs_quota_room`) alongside `statvfs`. Rank-local OST
   striping (`rank_local_stripe_policy`), contiguous prefetch/I/O threads, and the shared worker
   pools (`_SHARED_IO_POOL`, `_SHARED_STRIPE_POOL`) all throttle via **`max(1, min(4, 256 // P))`**
   (`capped_stripe_workers`, `× 4 MiB` stripe unit for Lustre rank-local files); metadata reads
   use rank-0 `rank0_read_payload` + `open_h5_settled`.
5. **Atomic publication & versioned compatibility.** Binary `COMMIT_STATE` (`lorrax_io_committed`:
   `0 → 1`, written last by rank 0 and skipped on exception/abort; see [§4](#commit)) is strictly
   separate from versioned format tags / integer `schema_version` (breaking layout boundaries only).

## 2. One transport per geometry {#tiers-history}

There is no backend dial (`slab_io` and `use_ffi_io` refuse at deck parse) and no silent gathering
fallback. Transport follows strictly from the mesh:
- **Multi-process CUDA / ROCm / CPU (`px·py == jax.process_count()`):** `_slab_io_ffi._FfiBackend`
  (`liblorrax_ffi{,_rocm,_host}.so`; private non-blocking pinned staging stream on GPU, in-place
  XLA write on CPU) plus transparent pure-POSIX `async_contig` (`_slab_io_contig.py`) on `early_alloc` datasets.
- **Emulated single-process CPU (`mesh_is_emulated`):** `_slab_io_serial._SerialBackend` (h5py, 1 shard; refuses `P > 1` or GPU).

Each rank reads/writes only its own hyperslab (logical extents on disk: writes clip pad rows, reads
zero-fill to `mesh_divisible_shape`). `_write_route` exchanges `<= PIECE` row blocks via one
`all_to_all` per axis for independent MPI-IO (`lorrax_phdf5_write_independent`) when runs are
`>= 1 MiB`, else collective `H5Dwrite`; small replicated writes (`<= 16 MiB`, `<= 32 MiB`/handle)
defer to rank-0 h5py at `close()`.

<a id="contract"></a>
## 3. The API {#api}

Every collective call runs on all ranks in identical order with identical replicated args (incl. `path`).

| call | collective | contract |
|---|---|---|
| `SlabIO(path, *, mode, mesh, expected_bytes=None)` | yes | `'w'` unlinks inode on rank 0 + Lustre prestripes (`expected_bytes`); `'a'` appends; `'r'` reads. |
| `create_dataset(name, *, shape, dtype, attrs=None, early_alloc=False)` | yes | Contiguous (`H5D_ALLOC_TIME_EARLY` / `FILL_TIME_NEVER`); `early_alloc=True` enables `async_contig`; checks `GATE collective_write_on_dvs`. |
| `prepare_contig_write(names=None)` / `SlabIO.open_contig_writer(path, specs, ...)` | yes | Arms direct POSIX contiguous writer on `early_alloc` datasets (`d2h_done_on_submit=True`); `open_contig_writer` enforces `GATE collective_write_on_dvs` and `expected_bytes` Lustre prestriping without an intermediate PHDF5 open. |
| `SlabIO.open_row_stream(path, name, *, mesh, shape=None)` | yes; `submit` local | Moves blocks of whole rows between host memory and one contiguous dataset with ≤ 4 threads per process, direct I/O in 64 MiB calls (with `shape` it writes and commits at `close()`, without it reads); for blocks whose columns a mesh splits, where `H5Dwrite` has one aggregator per node. `None` where direct POSIX writes are not allowed. |
| `write_slab(name, A, *, offset=, global_shape=, valid_shape=, dtype=, require_finite=False, async_contig=False)` | yes, async | Enqueues hyperslab write; `require_finite=True` scans natively (`GATE slab_io_write_finite`); `async_contig=True` uses bounded POSIX lane ([§1](#five-laws)). |
| `open_prefetch(dataset, ...)` | yes | Bounded async POSIX read-ahead (`max_inflight <= 2` slots, `io_threads` capped by Law-4 OST throttle, `PIECE` stripes, `agree_io_error`) for contiguous datasets (`V_qmunu`, `W0_qmunu`). |
| `read_slab` / `read_slabs` / `read_multi` | yes, async | Single slab, ascending multi-window union read (`wfn_loader`), or batched `H5Dread_multi` (`GATE slab_io_read_multi`). |
| `read_small` / `write_attr` / `stamp_dataset_attrs` | yes / queued | Host NumPy scalar/small read (`lrx_phdf5_read_whole`); rank-0 attrs committed at `close()`. |
| `sync_writes()` / `quiesce_pending_io()` / `close()` | sync / local / yes | Drains queued writes; drains HDF5 lane before serial h5py; collective close + error agreement + commit. |

## 4. Close, commit receipt & one-owner rule {#commit}

`close()` runs identically on all ranks: (1) drain lane writes (sticky errors), (2) collective
`H5Fclose`, (3) release FFI owner claim, (4) `agree_io_error(stage="SlabIO.data_close")` over host
KV store (`GATE io_global_commit` on any rank error), (5) `"r"` returns here, (6)
`rank0_transaction(stage="SlabIO.metadata_commit")` reopens via `open_h5_settled(path, "a")`
(`SETTLE_TIMEOUT_S = 60 s`), writes deferred attrs/small slabs, flushes, and stamps `lorrax_io_committed = 1`.

A close that runs because of an exception never waits for the other ranks, which may sit in a
device collective this rank will never join: `agree_io_error` leaves the rank's word in the store
for those that do come, and an open PHDF5 handle is given up without `H5Fclose` (its file stays
uncommitted) unless all ranks come to that close within 3 s, as after an error they all raise. An
agreement inside an `except` block that handles its error waits as always. The exception then reaches the fail-fast hook, which ends the run; SIGTERM ends the
peers at once, because JAX's preemption service is off (`runtime.init_jax_distributed`).

`COMMIT_STATE = "lorrax_io_committed"` is an **`int32[1]` HDF5 dataset** (not an attribute):
`SlabIO` explicitly writes `0` before any tensor writes (because `H5D_FILL_TIME_NEVER` leaves the
dataset uninitialized on creation) and flips it to `1` last after `H5Fclose` + `agree_io_error`
(verified on read via `file_io.commit_state.assert_committed`). It authenticates write completion
only and is strictly separate from versioned format tags (`lorrax.tangential.v1`, `interactions.h5`
v3, `onebody.h5` v1).

### One HDF5 library per file {#one-owner}

Serial h5py and parallel FFI map separate `libhdf5` metadata caches. `file_io.hdf5_owner` refuses
live cross-stack overlap whenever either side can write (`LORRAX HDF5 one-owner-per-file refusal`;
read-only overlap is allowed). Close writable h5py handles before opening `SlabIO`, and call
`quiesce_pending_io()` before direct h5py metadata reads. Restart bundles (`interactions.h5`,
schema v3/v2) do one rank-0 `rank0_read_payload` + `open_h5_settled` broadcast, then one
`SlabIO("r")` (v3 drops duplicate `*_mun` faces).

## 5. Rank-local scratch & per-rank streamed tier {#streamed-tier}

- **`RankLocalScratchFile` (`file_io/_rank_local_scratch.py`):** owns `QDiskSpill` (4 KiB-aligned
  per-`q` slots, 64 MiB RMW, sparse diagonal byte clusters), `ZDiskSpill` (Layout-C
  `(n_batch, Q, n_Gt, c, g_tile)` with `k_gt` coalescing when `atom_bytes < 8 MiB`), and
  `DiskPoleStore`/`DiskPoleSource`. Invariants: Law-4 Lustre prestripe (`rank_local_stripe_policy`),
  tmpfs & DVS guards, `unlink_on_open=True` + `weakref.finalize` (zero orphans on `SIGKILL`),
  Law-4 eviction & promise ledger, 16 MiB POSIX / parallel stripes, per-file FIFO `SerialLane`, and
  sticky `CollectiveIOGuard` / `agree_io_error`.
- **`StreamedBank` (`file_io/_slab_io_rank.py`):** write-once, read-once per-rank tangential bank
  ([memory model](memory-model.md#streamed-chi-bank), [tangential model](tangential_model.md#1-one-map)).
  `kind="host"` uses lazy mmap + Law-2 direct D2H + progressive `MADV_DONTNEED`. `kind="file"`
  uses unlinked `RankLocalScratchFile` (`O_DIRECT` when `nbytes >= _UNEVICTED_DIRTY_CAP_BYTES` or
  `_should_evict_page_cache()`, clearing `O_DIRECT` in place on `EINVAL`; `fallocate`; Law-4
  Lustre striping and `capped_stripe_workers(IO_THREADS)` worker cap with
  `max_inflight = min(PIECES_IN_FLIGHT, _io_threads)`; device-computed 64-bit digests verified on
  read). D2H finishes synchronously on the main thread (`_drain = None`), overlapping only
  background `os.pwrite`. Shortfalls raise `GATE streamed_bank_capacity`.

## 6. Posted-control ABI, availability, launcher & tuning {#stream-race}

PHDF5 FFI handlers (`read`, `read_multi`, `read_kchunk_union`, `write`, `write_independent`) take
zero device control operands and register with **`has_side_effect=True`** (forbidding XLA
DCE/reordering). SlabIO posts `{ctx, ds_id, …}` via `lrx_phdf5_post_control` keyed by donated
buffer address (`GATE phdf5_posted_control` on miss); `phdf5/context.cc` calls `stream_synchronize`
before freeing staging buffers. Each leg isolates its struct tag (`PhdfCtx{Host,Cuda,Rocm}V2`) and symbol map.

### Availability {#availability}

`_FfiBackend` runs `assert_available()` once per process (`probe_availability` checks
`lorrax_phdf5_write`, `lorrax_phdf5_write_independent`, and zero-subprocess MPI bootstrap; failures
raise `SlabIO REFUSED`). `probe_read_availability` checks union reads.

### Launcher requirements {#launcher}

- **One process per device:** square 2-D `('x', 'y')` mesh (`px·py == jax.process_count()`).
- **One shared directory:** writable opens at `P > 1` run a once-per-directory rank-0 nonce readback (`GATE io_global_commit`).
- **MPI world & threading:** `MPI_Comm_size(MPI_COMM_WORLD) == jax.process_count()` and mandatory `MPI_THREAD_MULTIPLE` (`src/ffi/cpp/common/mpi_thread_guard.h`).

### Striping, DVS gate, journal & key refusals {#tuning}

- **DVS gate:** writable `_FfiBackend` and `SlabIO.open_contig_writer` refuse datasets `> 1 GiB` on Cray DVS (`GATE collective_write_on_dvs`; use striped scratch).
- **Lustre striping:** with `expected_bytes`, `commit_state.size_aware_stripe_policy` sizes stripes
  (`< 4 MiB` → `(1, 1 MiB)`; large files scale up to 64 stripes by size, capped to
  `ceil(expected_bytes / unit)`). Otherwise `commit_state._stripe_policy` / `phdf5/context.cc` use
  `striping_factor = clamp(P, 4, 128)` and `striping_unit = clamp(pow2_near(P/16 MiB), 1 MiB, 4 MiB)`
  (`LORRAX_PHDF5_STRIPE_COUNT` / `_SIZE_FS` override; `"w"` unlinks first).
- **Operation journal:** `LORRAX_H5_JOURNAL=1|sync` logs pre-call HDF5 ops and dumps a 256-line crash ring (`h5_journal_crash.rank<R>.txt`).

| refusal | cause / action |
|---|---|
| `GATE collective_write_on_dvs` | `> 1 GiB` dataset on Cray DVS; move to `$PSCRATCH` |
| `GATE slab_io_write_finite` / `GATE io_global_commit` | non-finite write element or per-rank I/O fail; inspect failing rank |
| `GATE phdf5_posted_control` / `GATE slab_io_read_multi` | `> 1` dev/proc or stale FFI `.so`; rebuild matching leg |
| `LORRAX HDF5 one-owner-per-file refusal` | live h5py + FFI overlap with a writer; close the other handle first |
| `GATE slab_io_foreign_mesh` | operand on foreign mesh; produce on `mesh_xy` |
