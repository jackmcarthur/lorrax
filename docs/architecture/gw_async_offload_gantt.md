# GWJAX Async Offload, Overlap & Sync-Barrier Reference {#top}

> [!NOTE]
> **Single source of truth for the current pipeline:** For the end-to-end
> **Three Residency Tiers** (GPU HBM / Host RAM / `O(1)`-in-$N_q$ Disk),
> **Stage 0–4 multi-lane Gantt timelines**, and live trace-backed optimality
> verdicts, see **[GW/BSE Pipeline Gantt & Optimality](gw_pipeline_gantt.md)**.
>
> This page owns the low-level offloading primitives across
> `src/common/collectives.py`, `src/file_io/_rank_local_scratch.py`, and
> `src/file_io/slab_io.py`, plus the master sync, flush, and pinned-pool barrier
> contracts ([§2](#sync-contracts)).

Related owners:
- **Three-Class execution taxonomy & `16×A100` ceilings:** [Execution & memory taxonomy](execution_taxonomy.md)
- **Host–device sync & `device_put` rules:** [Host–device sync](host_device_sync.md)
- **Closed-form HBM formulas & `lxkit.memory.admit`:** [Memory model](memory-model.md)
- **Collective HDF5 & async contiguous I/O:** [SlabIO](slab_io.md)
- **Route-G μ-batch math & 3-tier planner:** [μ-batch fit (route G)](zeta_fit_mubatch.md)

---

## 1. Six-Lane Model & Shared Offloading Primitives {#six-lanes}

GWJAX orchestrates offloading across **six hardware/memory lanes**, portable
across CUDA, ROCm, and CPU (zero CUDA-specific host-staging APIs; statically
enforced by `tools/lint/test_no_raw_device_put.py`,
`tools/lint/test_host_transfer_chunking_lint.py`, and
`tools/lint/test_spill_and_backend_hygiene_lint.py`):

| Lane | Hardware / Budget | Canonical Primitives |
|---|---|---|
| **1. GPU HBM** | Per-rank device DRAM (`B`) | Permanent `1× psi_parent` (`psi_nmu`, square non-bispinor), `donate_argnums`, `vacate_psi_faces_for_class2`, explicit `.delete()`, `lxkit.memory.admit()` |
| **2. GPU Compute** | CUDA / ROCm default stream | XLA GEMMs, `distrib_la` (`cuSOLVERMp` donated `eigh`/`LU`, `rocSOLVER`, `ELPA`, `ScaLAPACK`), `ffi.fft` (`kconv` 0–11), `SphereBoxPlan` |
| **3. PCIe H2D** | Async host→device DMA (`<= 512 MiB` strips) | `put_local_device_shards`, `slice_host_spill`, `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `stream_q_host_subtile_4d`, 1-thread `RouteGHostPipeline` |
| **4. PCIe D2H** | Async device→host DMA (`<= 512 MiB` strips) | `AsyncQHostWriter`, `spill_to_q_host`, `write_q_host_slice`, `write_q_host_subtile`, GPU `_conj_donate_program` + Tier-2/3 `psi_G_store` async D2H |
| **5. Host RAM & PJRT Pool** | Per-rank RSS (`H_rank`, `<= 512 MiB` pinned cap) | `QSpillBase`, `QHostSpill`, `HostSpill`, `_advise_hugepage` (`>= 64 MiB`, `LORRAX_HOST_HUGEPAGE=0`), `_parallel_copy_2d`, `release_q_slice` |
| **6. Parallel Disk & Scratch** | Lustre / NVMe (`SlabIO` & `RankLocalScratchFile`) | `RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`/`DiskPoleSource`), `SlabIO` (`expected_bytes=`, `early_alloc=True`, `write_slab(..., async_contig=True)`, `SlabIO.open_prefetch`), `DiskVStaticSource`, `DirectW0SlabWriter` |

### Primitive Contract Table (`collectives.py`, `_rank_local_scratch.py`, `slab_io.py`) {#primitives}

| Primitive | Owner Module | Contract (GPU CUDA/ROCm vs CPU) |
|---|---|---|
| `QSpillBase` / `QHostSpill` / `QDiskSpillRowView` | `src/common/collectives.py` | Unified duck-typed spill protocol (`is_q_spill`, `is_host_spill`, `view_q_spill_rows`; sealed by AST Rules 9A–9B). `QHostSpill` stores per-local-device NumPy `q`-slots with `release_q_slice` progressive free and `allocate_q_host_spill(..., preallocate=True)` writable slots; on CPU unified RAM, preserves non-aliased single copies. |
| `HostSpill` / `_advise_hugepage` / `_parallel_copy_2d` | `src/common/collectives.py` | Full-shard host spill with best-effort Linux `madvise(MADV_HUGEPAGE)` on `>= 64 MiB` buffers and an affinity-bounded `ThreadPoolExecutor` for pure-NumPy 2D copies (torn down via `clear_collectives_staging_cache()` / `atexit`). |
| `AsyncQHostWriter` & `write_q_host_slice` | `src/common/collectives.py` | Context-managed async D2H writer with central `<= 512 MiB` strip-chunking (`_double_buf_strip_cap`). Overlaps `copy_to_host_async()` when `1·M <= PINNED_BURST_FLUSH_BYTES` (`512 MiB`), else strip-chunks; `discard()` frees GPU buffers on exception without hanging. |
| `put_local_device_shards` / `slice_host_spill` / `restore_q_host_spill_streaming` | `src/common/collectives.py` | Collective-free global `jax.Array` assembly from local host shards. On GPU, slices exceeding `_H2D_CHUNK_BYTES = 512 MiB` automatically strip-stream via cached `shard_map` `dynamic_update_slice` + per-strip `block_until_ready` + `strip.delete()`. |
| `stream_q_host_row_slab_4d` / `stream_q_host_subtile_4d` / `write_q_host_subtile` | `src/common/collectives.py` | Streams 1D row slabs or 2D `(μ_b, ν_c)` sub-tiles across `q = 0..Q-1` in `<= 512 MiB` strips (`0 B` `np.concatenate` spike; `consume=True` strictly on the final `(c, b)` tile). |
| `RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore` / `DiskPoleSource`) | `src/file_io/_rank_local_scratch.py`, `_slab_io_contig.py`, `src/gw/mpa/poles.py` | Single-owner ephemeral rank-local POSIX scratch engine backing `QDiskSpill` (`C_q → B_q`, `χ₀`), batch-leading contiguous `ZDiskSpill` (`ZStore`), and `DiskPoleStore` / `DiskPoleSource` (`Omega, B, B_odd, valid_mask`, `LORRAX_DISK_POLES=auto`). Enforces `unlink_on_open=True` (`0` orphan files), `POSIX_FADV_DONTNEED`, `<= 256 MiB` stage cap, and deadlock-immune `agree_io_error`. |
| `SlabIO` (`expected_bytes=`, `early_alloc=True`, `async_contig=True`, `open_prefetch`) | `src/file_io/slab_io.py`, `_slab_io_contig.py` | Single owner of parallel HDF5 + contiguous async POSIX `pread`/`pwrite`. `expected_bytes=` prestripes Lustre (`64 × 4 MiB`); `early_alloc=True` allocates contiguous extents up front (`H5P_ALLOC_TIME_EARLY`); `write_slab(..., async_contig=True)` overlaps D2H/disk writes; `SlabIO.open_prefetch` prefetches `V_q`/`W0`/`ZStore` in bounded `4 × 64 MiB` POSIX strips. |
| `VSource` / `DiskVStaticSource` / `DirectW0SlabWriter` | `src/gw/v_source.py`, `src/gw/gw_output.py`, `src/file_io/restart_bundle.py` | `VSource` unifies GPU-resident, `QHostSpill`, `QDiskSpill`, and `DiskVStaticSource` (`isdf_tensors.h5` via `SlabIO.open_prefetch`) behind one dynamic-`q0` read protocol. `DirectW0SlabWriter` streams 1-$q$ `W0_q` GPU→`SlabIO` (`0 B` `W0_host`, `W0_ready=False` guard until `persist_w0_and_head`, `COMMIT_STATE=1` abort guard). |
| `RouteGHostPipeline` & `_run_1q_host_staged_dyson` | `src/isdf/zeta_mubatch.py`, `src/gw/w_isdf.py` | Persistent 1-thread double-buffered `128 MiB` H2D streamer for Tier 2/3 Route-G (single static-shape kernel, clean teardown on exit/exception), and unified 1-$q$ Dyson driver for both local and distributed (`mb=988` donated LU) routes. |

> [!CAUTION]
> **Hard PJRT Pinned-Pool Law:** Never pass a multi-GB NumPy array to raw
> `jax.device_put` or concatenate all `Q` host shards before H2D. PJRT's
> power-of-2 BFC `host_memory_allocator_` never returns pinned pages to Linux
> until exit (`10.2 GB` monolithic H2D permanently locks `~21.5 GB/rank`). Always
> stream `> 512 MiB` transfers via `restore_q_host_spill_streaming` /
> `stream_q_host_subtile_4d` and guard concurrent D2H+H2D bursts with
> `PINNED_BURST_FLUSH_BYTES = 512 MiB`.

> [!IMPORTANT]
> **Hard CPU Unified-RAM Invariant:** On `JAX_PLATFORMS=cpu`, host RAM *is*
> device RAM. `plan_zeta_route_g` and `screening_host_staging_plan` forbid
> redundant GPU-style host spills on CPU (`b_host_staged=False`, `mode="resident"`,
> Tier 3 uses `device_passes` directly on JAX arrays).

---

## 2. Master Sync, Flush, Barrier & Pinned-Pool Contract Table {#sync-contracts}

Every blocking sync, collective metadata agreement, or pinned-pool flush below
exists for one correctness, liveness, or memory-ceiling invariant. Do not remove
or reorder any row without proving it across the full supported `P = 1..256`
square mesh range (including `P = 1`, `P = 4`, odd-square `P = 9, 25`, and
`P = 16..256`):

| Site | Sync / Barrier Mechanism | Collective? | Mandatory Invariant (What Breaks If Violated) |
|---|---|---|---|
| `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `stream_q_host_subtile_4d`, `write_q_host_subtile` (`collectives.py`) | `jax.block_until_ready` + `strip.delete()` per `<= 512 MiB` strip; `preallocate=True` writable slots; `consume=True` only on final `(c, b)` tile | Local | Caps PJRT's permanent pinned BFC pool at `<= 512 MiB`, avoids mutating read-only PJRT views, and prevents releasing `q_shards` before remaining `(c, b)` tiles read them. |
| `amortized_slab_accumulation` (`gw/ppm_accumulators.py`, AST Rule 9E) | `begin_slab_accumulation()` only when `2 * local_acc_bytes <= 512 MiB`; `finish_slab_accumulation()` once after final tile; `abort_slab_accumulation()` on exception | Yes (at final finish only) | Collapses `N_μ·N_ν·n_windows` reductions to `<= 2` `ordered_psum_scatter` calls while bounding HBM `<= 512 MiB` and avoiding collective hangs on error unwind. |
| R82 + `HloEvaluator` `cuda_lhs_jit` barriers (`subtile_stream.py`, `isdf/core.py`, `w_isdf.py`) | Barrier the outer constant schedule table before `lax.scan`; never wrap integer scan indices in `optimization_barrier`; keep one R82 barrier on sliced operands / carry | Local | Prevents XLA GPU `HloEvaluator UNIMPLEMENTED` crashes under JAX 0.12 `cuda_lhs_jit` while preventing counter-indexed rematerialization. |
| `load_parent_psi_G` Tier 2/3 (`psi_G_store.py`) | `_drain_pending_host()` after read `b+1`, before `_finish_priced` & FFT `b+1` | Local | Materializes async D2H and frees `prev_g_chunk` before tail-chunk admission or next FFT (caps GPU live chunks `<= 2`). |
| `AsyncQHostWriter.submit` & `__exit__` (`collectives.py`) | `flush()` prior step before next D2H (`flush_prior=True`); `flush()` on normal exit, `discard()` on exception | Local | Caps inflight D2H HBM to `1·M`, guarantees host materialization before readers, and unwinds cleanly without hanging. |
| `PINNED_BURST_FLUSH_BYTES = 512 MiB` (`collectives.py`, `isdf/core.py`, `zeta_mubatch.py`, `w_isdf.py`) | Flush `q-1` D2H **before** `q` H2D when `1·M >= 512 MiB` (or disk-V active); else flush before next compute (`LU`/`G-tiles`) | Local | Prevents simultaneous multi-GB D2H+H2D PJRT pinned bursts and ensures `0 B` net GPU peak rise across 1-$q$ compute. |
| `_contract_v_face_1q_host` (`zeta_mubatch.py`) | `jax.block_until_ready((V_q, S_q))` after G-tile loop, before `B_q.delete()`, D2H submit, and `B_{q+1}` H2D | Local | Guarantees G-tile GEMMs finish reading `B_q` before deletion and before `V_q` D2H submission. |
| `vacate_psi_faces_for_class2` (`gw/screening.py`) | Exception-unwind restores/releases `psi_nmu` without issuing collective `ppermute` | Local on error | Prevents rank deadlocks when one rank raises inside a vacated Class II (`eigh`/`V_q`/`Dyson`) block. |
| `RankLocalScratchFile` / `QDiskSpill` / `ZDiskSpill` / `DiskPoleStore` (`_rank_local_scratch.py`) | `agree_io_error` collective error check + `max`-agreed host-RAM check before choosing disk vs RAM spill; worker threads run pure POSIX/NumPy only | Yes (KV / MPI) | Guarantees uniform tier selection across ranks, prevents rank divergence on `ENOSPC`/I/O failure, and avoids off-main-thread JAX/MPI/NCCL deadlocks. |
| `SlabIO` PHDF5 read FFI (`_slab_io_ffi.py`, AST Rule 9D) | `has_side_effect=True` on all PHDF5 read/write `ffi_call`s; `stream_synchronize()` before buffer teardown in `phdf5/context.cc` | Yes (MPI) | Prevents XLA DCE/reordering of collective MPI-IO calls across ranks and eliminates async buffer use-after-free. |
| `DirectW0SlabWriter`, `ZStore`, `FitWriter`, `downfold_run` (AST Rule 9E) | `W0_ready=False` until `persist_w0_and_head`; `COMMIT_STATE=1` abort guard (`_drain_pending_slab()` guarded by `exc_type is None`, `_context_error` propagated to `SlabIO`); `stamp_w0_route` checks `restart_tensor_writes_enabled` | Yes (MPI) | Prevents torn committed HDF5 artifacts on crash/exception and prevents concurrent reader/writer corruption on shared handles. |
| Deferred restart session close (`gw_init.py`, `gw_jax.py`) | `_managed_restart_sessions(isdf)` drains `_close_isdf_restart_sessions` before `_coulomb_on_wedge` (non-identity basis), before `_probe_disk_v`/V release (staged), or after `head_dft` (resident) | Yes (MPI) | Prevents concurrent open HDF5 writers/readers or deleted-source UAF while bounding Lustre write contention. |
| `_post_dyson_chunk_room` (`w_isdf.py`) & `_canonical_coulomb_stats` (`gw_init.py`) | Lockstep `agreed_chunk` / `agreed_chunks` on `getrs` cap and `"parents"` fallback (never taken under `LORRAX_SANITY=strict`) | Yes (KV) | Guarantees every rank chooses the identical `getrs` cap or validation route; divergence deadlocks cuSOLVERMp/NCCL. |
| `_on_probe_q` (`gw/screening.py`) & `hartree.py` cleanup | Single deferred `device_get` + `probe_writer.flush()` after `q` loop; unconditional `release_read_staging()` + `clear_retained_psi_G()` | Local | Replaces `4·Q` stream drains with one boundary sync and prevents stale host `psi_G` retention into Screening/Sigma. |
| `window_overlap_options` (`gw/ppm_accumulators.py`) | CUDA-only gate (`None` on ROCm and CPU) | Local | Prevents `xla_gpu_enable_latency_hiding_scheduler` from triggering RCCL cross-communicator hangs on AMD/ROCm. |
