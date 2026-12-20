# Host–device synchronization and transfers {#top}

This page owns host-wait, device-read, placement, PJRT strip-streaming, and
sync-barrier contracts across CUDA, ROCm, and CPU. Related owners:
[Memory model](memory-model.md), [SlabIO](slab_io.md),
[Determinism](determinism.md), and [Compilation](compilation.md).

## 1. Core rules & `transfer_guard` {#rules}

1. **No host decision on a device value in a hot path** — decide on device or
   read one packed word per stage boundary ([§4](#device-decisions)).
2. **No raw `device_put` in a hot path** — use [§2](#placement-cache) for small
   controls and `SlabIO` / `common.host_spill` for bulk transfers.
3. **Static trip counts where static** — avoids per-trip host predicate syncs ([§4](#loops)).
4. **Timing-only waits stay behind `LORRAX_STAGE_SYNC=1`** ([§3](#stage-sync)).
5. **Compile uniformly on every rank** (`GATE cross_rank_compile_agreement`).
6. **Cached placements hold kilobytes only** — never a second operand buffer.

Lock zero-transfer stages with `jax.transfer_guard("disallow")` or
`"disallow_explicit"`, and audit XLA `While`/`cond` and FFI syncs with
`nsys` / `rocprofv3`.

## 2. Placement cache, hidden all-gather & PJRT strip law {#placement-cache}

**Why raw `jax.device_put(host, sharding)` is banned at `P > 1`:** JAX's
`_device_put_sharding_impl` runs `multihost_utils.assert_equal` (`process_allgather`
+ `np.concat`) on NumPy arrays, scalars, and uncommitted `jax.Array`s
(`jnp.zeros`, `jnp.asarray`), spending `2 · P · |x|` bytes/rank silently. (It
skips only at `P = 1`, `Device` targets, fully addressable shardings, or
committed `jax.Array` reshards.) `tools/lint/test_no_raw_device_put.py` bans raw
`jax.device_put` outside `lxkit.placement` and `common.collectives`.

| host data | sanctioned helper (zero hidden all-gather) |
|---|---|
| identical global array on every rank | `lxkit.placement.device_put_process_local` / `replicate_to_mesh` (debuggable with `LORRAX_CHECK_REPLICA=1`) |
| repeated small control table (`<= 64 KiB`) | `lxkit.placement.device_put_process_local_cached` (`<= 8 MiB/dev` LRU; **never donate**) |
| replicated `int32` index scalar | `common.device_index.device_index(mesh, i)` (0 compiles) |
| rank-local shard generator / small pytree | `device_put_process_tiles` / `common.host_read.host_tree` |

**PJRT pinned-pool strip law (canonical cap table):** PJRT's power-of-2 BFC pinned
host pool never returns pages to Linux until exit. Every bulk H2D/D2H staging path
must obey the constants below (distinct from the fixed `runtime.tiles.TILE_BYTES = 1 GiB`
compute/loop chunk unit):

| cap | constant / owner | path & concurrency rule |
|---|---|---|
| **`512 MiB`** | `common.host_spill.PINNED_BURST_FLUSH_BYTES` (`= _H2D_CHUNK_BYTES`) | Single-buffered host-spill H2D/D2H (`MADV_HUGEPAGE >= 64 MiB`, GIL-free `_parallel_copy_2d`, `malloc_trim`; flush prior D2H before H2D above cap) |
| **`256 MiB`** | `common.host_spill._double_buf_strip_cap` · `SlabIO` `async_contig` | Double-buffered overlapped strip pipelines and `SlabIO` `async_contig` (`_UNEVICTED_DIRTY_CAP_BYTES = 256 MiB`) |
| **`128 MiB`** | `StreamedBank._HOST_DIRECT_CAP_BYTES` (`file_io._slab_io_rank`) · `RouteGHostPipeline` (`isdf.route_g`) | `StreamedBank` direct D2H fixed at `128 MiB`; `RouteGHostPipeline` defaults to `128 MiB` and scales `<= 256 MiB` with `room_bytes` |
| **`64 MiB`** | `StreamedBank` `PIECE` (`file_io._slab_io_rank`) | POSIX piece size with `IN_FLIGHT = 2`, `PIECES_IN_FLIGHT = 4` (`max_inflight = min(PIECES_IN_FLIGHT, _io_threads)`) |

## 3. `LORRAX_STAGE_SYNC` & host coordination {#stage-sync}

`common.timing.stage_sync()` reads `LORRAX_STAGE_SYNC` once (default off: exact
total wall, host-attributed rows; `=1` drains per stage via `timed(watch=True)`
and `stage_wait`; `fence` stays unconditional). `common.collectives.barrier`
(`wait_at_barrier`, 1800 s deadline; falls back to `sync_global_devices` with one
`GATE barrier_coordination` notice if no distributed runtime client exists, and
probes `lorrax/abort/v1` for `GATE peer_rank_aborted`) and `<= 64 KiB` metadata
gathers (`all_gather_processes`, startup probes, `density_symmetry_check`) use
the host KV coordination store with zero GPU syncs or compiles; `_host_gather`
tags every rank with `file:line` and refuses rank-divergent call sites or shapes
immediately via `GATE host-gather-site-mismatch` / `GATE host-gather-mismatch`.

## 4. Decisions on device, loops & leg specifics {#device-decisions}

- **One word to host:** `distrib_la._result_check` reads one int32 status word
  (error table read only on notice); `response_bank` defers reciprocity receipts
  to `_finish_receipt`; `tangential_store._model_digest` reads per-panel
  verdicts once after loop; rule pencils prefetch next geometry
  ([tangential model §2](tangential_model.md#2-the-response-bank)).
- <a id="loops"></a>**Loops & conditionals:** XLA `WhileThunk` skips host predicate reads
  only for static trip counts; device-bounded loops and `cond` sync host
  (keep `cond` around heavy skipped branches, make inner loops static, compact
  live band-extrapolation brackets into `lax.fori_loop`). CUDA pairs 2 τ/trip
  (`WINDOW_PAIRING`); ROCm runs 1 τ/trip (async collectives off).
- <a id="legs"></a>**Leg specifics:** active-range GEMM (`device`) and active subspace
  (`devsize`) run NVRTC/hipRTC with 0 host syncs ([ROCm leg](rocm_leg.md#active-gemm));
  distributed `eigh`/LU uses cuSOLVERMp async `infos` + `pmax` / `ncclAllReduce`
  on CUDA and `one_device` / ELPA async `infos` / `native2d` LU on ROCm.
  `SlabIO` runs posted-control async I/O with 0 device control operands
  ([SlabIO](slab_io.md#api)).

## 5. Master sync, flush & barrier contract table {#sync-contracts}

Do not remove or reorder any barrier below across all square meshes `P = p²`
without proving correctness, liveness, and memory-ceiling invariance:

| site (live owner) | sync / barrier mechanism | collective? | invariant protected |
|---|---|---|---|
| `restore_q_host_spill_streaming`, `stream_q_host_*`, `write_q_host_subtile` (`common/host_spill.py`) | `block_until_ready` + `strip.delete()` per strip ([§2](#placement-cache)); `consume=True` only on final `(c, b)` tile | Local | Caps PJRT pinned BFC pool; prevents premature slot free |
| `AsyncQHostWriter`, `AsyncQStoreWriter` (`common/host_spill.py`, `common/q_store.py`) | `flush()` prior chunk before next D2H (and before H2D above `PINNED_BURST_FLUSH_BYTES`); `discard()` on error | Local | Caps inflight D2H to `1·M`; prevents D2H+H2D pinned bursts & unwind hangs |
| `amortized_slab_accumulation` (`gw/ppm_accumulators.py`) | Begin only if `2·acc <= _slab_local_acc_cap_bytes` (`512 MiB..4 GiB` via `room_cap_bytes`); `finish` once after last tile; `abort` on exception | Final only | Collapses reductions to `<= 2` `ordered_psum_scatter` without error hangs |
| `cuda_lhs_jit` scan barriers (`gw/subtile_stream.py`, `isdf/core.py`) | Barrier outer schedule table before `lax.scan`; never barrier int scan indices | Local | Prevents XLA GPU `HloEvaluator` crashes and counter rematerialization |
| `load_parent_psi_G` (`common/psi_G_store.py`) | `_drain_pending_host()` after read `b+1`, before next FFT/tail check | Local | Materializes async D2H and frees `prev_g_chunk` (`<= 2` live chunks) |
| `_contract_v_face_1q_host` (`isdf/zeta_mubatch.py`) | `block_until_ready((V_q, S_q))` before `B_q.delete()`, D2H, and `B_{q+1}` H2D | Local | Ensures G-tile GEMMs finish reading `B_q` before free |
| `vacate_psi_faces_for_class2` (`gw/_screening_plan.py`) | Exception-unwind releases/restores `psi_nmu` without collective `ppermute` | Local on error | Prevents rank deadlocks when 1 rank raises inside vacated Class II |
| `RankLocalScratchFile`, `QDiskSpill`, `ZDiskSpill` (`file_io/_rank_local_scratch.py`, `file_io/_disk_spill.py`) | `CollectiveIOGuard` / `agree_io_error` + `max`-agreed host-RAM check; pure POSIX/NumPy workers | Yes (KV) | Uniform tier choice; no single-rank `ENOSPC` hang or off-thread MPI deadlock |
| `SlabIO` PHDF5 FFI (`file_io/_slab_io_ffi.py`, `phdf5/context.cc`) | `has_side_effect=True` on all read/write `ffi_call`s; `stream_synchronize` before buffer free | Yes (MPI) | Forbids XLA DCE/reordering of collective MPI-IO and async buffer UAF |
| `SlabIO`, `DirectW0SlabWriter`, restart sessions (`file_io/slab_io.py`, `gw/gw_output.py`, `gw/gw_jax.py`) | `COMMIT_STATE = 1` skipped on exception; drain sessions before readers/release | Yes (MPI) | Prevents torn committed HDF5 files and concurrent reader/writer corruption |
| `_post_dyson_chunk_room` (`gw/w_dyson.py`), `_canonical_coulomb_stats` (`gw/gw_init_vcoul.py`, re-exported in `gw/gw_init.py`) | Lockstep agreed `getrs` cap / validation route across ranks | Yes (KV) | Prevents rank divergence in cuSOLVERMp/NCCL collectives |
| `_on_probe_q` / `probe_writer_box` (`gw/screening.py`) & `window_overlap_options` (`gw/ppm_accumulators.py`) | Single deferred `device_get` + `probe_writer_box[0]` drain after `q` loop; LHS `cuda_lhs_jit` CUDA-only (`None` on ROCm/CPU) | Local | Replaces `4·Q` drains with 1 boundary sync; avoids ROCm RCCL async-collective deadlocks |
