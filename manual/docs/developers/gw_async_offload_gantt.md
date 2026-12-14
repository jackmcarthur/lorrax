# GWJAX Async Offload Primitives & Sync Barrier Reference {#top}

> [!IMPORTANT]
> **Primary Pipeline Gantt & Optimality Owner:** End-to-end Stage 0–4 timelines,
> the Three Residency Tiers (Tier 1 GPU-resident / Tier 2 Host-staged / Tier 3
> `O(1)`-in-$N_q$ Disk-spilled), and trace-backed optimality verdicts live in
> `docs/architecture/gw_pipeline_gantt.md`. This page is the **low-level
> reference** for `common/collectives.py`, `RankLocalScratchFile`, and `SlabIO`
> offloading primitives plus the Master Sync/Flush/Barrier contract table across
> `P = 1..256` square meshes.

Related owners:
- **Three-Class execution taxonomy & `16×A100` scaling ceilings:** [Execution & memory taxonomy](execution_taxonomy.md)
- **Stage 0–4 Gantt & Residency Tiers:** `docs/architecture/gw_pipeline_gantt.md`
- **Host–device sync rules:** `docs/architecture/host_device_sync.md`
- **Closed-form HBM formulas & admission:** `docs/architecture/memory-model.md`
- **Collective HDF5 & rank-local scratch transport:** `docs/architecture/slab_io.md`

---

## 1. Six-Lane Execution Model & Offloading Primitives {#six-lanes}

Every stage in GWJAX is tracked across **six concurrent hardware/memory lanes**
over a square mesh `P = p × p` (`P = 1..256`), with permanent **`1× psi_parent`**
(`psi_nmu` only on square non-bispinor meshes; transposed slices derived on
demand via `to_transpose_partner`):

| Lane | Owner / Hardware | Primitives in LORRAX |
|---|---|---|
| **1. GPU HBM Live Set** | Accelerator DRAM (per rank, budget `B`) | `lxkit.memory.room()`, `admit()`, `donate_argnums` (`eigh` `4M`, LU `3M + lu_ws`), explicit `if out is not inp: inp.delete()` |
| **2. GPU Compute** | CUDA / ROCm default stream (or CPU BLAS/FFTW) | XLA GEMMs, `distrib_la` (`cuSOLVERMp` `mb=988 < 1024` / `rocSOLVER` / `ELPA` / `ScaLAPACK`), `ffi.fft` (`kconv` modes 0–11), `SphereBoxPlan` |
| **3. PCIe H2D** | Async host → device DMA (`<= 512 MiB` strips) | `common.collectives.put_local_device_shards`, `slice_host_spill`, `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `stream_q_host_subtile_4d`, `RouteGHostPipeline` |
| **4. PCIe D2H** | Async device → host DMA | `AsyncQHostWriter` (PJRT `copy_to_host_async`), `spill_to_q_host`, `write_q_host_subtile` (`<= 512 MiB`), Tier-2 `load_parent_psi_G` `pending_host`, `ZStore` host/disk slabs |
| **5. Host RAM & PJRT Pinned Pool** | Per-rank RSS (budget `H_rank`) | `QSpillBase`, `QHostSpill`, `HostSpill`, `ZStore`, `PsiGStore`, `_H2D_CHUNK_BYTES = 512 MiB` PJRT cap, `MADV_HUGEPAGE`, `_parallel_copy_2d`, `release_q_slice` |
| **6. Parallel HDF5 & Rank-Local Scratch** | Lustre / NVMe (`SlabIO` & `RankLocalScratchFile`) | `SlabIO` (`expected_bytes=`, `early_alloc=True`, `open_prefetch` `4×64 MiB`, `async_contig=True`, `DiskVStaticSource`, `DirectW0SlabWriter`); `RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore` / `DiskPoleSource`) |

### Shared Offloading Primitives (`src/common/collectives.py`, `src/file_io/`) {#primitives}

All GW host/disk offloading shares one CUDA + ROCm + CPU portable backend (zero
raw `jax.device_put` outside `collectives.py`/`lxkit.placement`, zero raw
`.copy_to_host_async()` outside `collectives.py`, zero raw POSIX scratch outside
`src/file_io/_rank_local_scratch.py`, AST-sealed by `tools/lint/`):

| Primitive | Module | Contract & Platform Behaviour |
|---|---|---|
| `QSpillBase`, `QHostSpill`, `is_q_spill` | `common.collectives` | Unified duck-typed interface for `(nq, ...)` q-spills (`QHostSpill` in Host RAM with `MADV_HUGEPAGE`, `release_q_slice`, and `allocate_q_host_spill(..., preallocate=True)`; `QDiskSpill` on disk). CPU unified-RAM guard avoids redundant spills. |
| `AsyncQHostWriter` & `_dynamic_slice_1q` | `common.collectives` | Context-managed async D2H writer (`submit`, `flush`, `discard`) using PJRT `copy_to_host_async()` with cached 1-$q$ slicer and zero redundant `copy=True` on GPU; synchronous fallback on CPU / `w > 1`. |
| `put_local_device_shards` & `slice_host_spill` | `common.collectives` | Zero-collective per-local-device H2D. Above `_H2D_CHUNK_BYTES = 512 MiB` on GPU, `slice_host_spill` delegates to `_stream_q_host_slice_to_device` (`<= 512 MiB` strips + per-strip `block_until_ready`), bounding PJRT's permanent pinned BFC pool. |
| `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `stream_q_host_subtile_4d`, `write_q_host_subtile` | `common.collectives` | `<= 512 MiB` strip-streamed H2D/D2H between `QSpillBase` and GPU for 1-D row slabs and 2-D `(μ_b, ν_c)` sub-tiles (`0 B` `np.concatenate` spike; `consume=True` strictly on final `(c, b)` tile). |
| `RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore` / `DiskPoleSource`) | `file_io._rank_local_scratch`, `file_io.slab_io`, `gw.mpa.poles` | Single owner for ephemeral rank-local disk spills (`C_q → B_q`, `χ₀_static → χ₀_probe`, batch-leading `ZStore`, GN/HL-PPM & MPA poles): `unlink_on_open=True` (`0` orphans on `SIGKILL`), `POSIX_FADV_DONTNEED`, `<= 256 MiB` stage cap, pure-POSIX worker threads, deadlock-free `agree_io_error` (AST Rules 9A–9C). |
| `SlabIO` async contiguous engine (`open_prefetch`, `async_contig`, `early_alloc`, `expected_bytes`) | `file_io.slab_io` (`_slab_io_contig`), `gw.v_source`, `gw.gw_output` | Single owner for parallel HDF5 (`DiskVStaticSource`, `VSource`, `DirectW0SlabWriter`, `open_restart_bundle_v3_session`, `downfold_run`): `4×64 MiB` async POSIX prefetch, `early_alloc=True` direct contiguous writes, size-aware Lustre prestriping, `has_side_effect=True` PHDF5 FFI calls (Rule 9D), and `COMMIT_STATE=1` abort guards (Rule 9E). |
| `RouteGHostPipeline` & `_run_1q_host_staged_dyson` | `isdf.zeta_mubatch`, `gw.w_isdf` | Double-buffered `128 MiB` H2D for Tier-2/3 Route-G `ψ(G)` (`0` extra compiles); single 1-$q$ Dyson driver over `local` and `distributed` backends with pluggable `VSource` / `AsyncQHostWriter` / `DirectW0SlabWriter`. |
| Unified Memory Model | `common.memory_plan`, `gw.stage_inventory` | Single `_evaluate_gw_stage_model` shared by `MEMORY PLAN` and runtime admission. |

> [!CAUTION]
> **Hard PJRT Pinned-Pool & CPU Unified-RAM Rules:**
> 1. Never pass multi-GB NumPy arrays to `jax.device_put` or concatenate `Q` host
>    shards before H2D: PJRT's `host_memory_allocator_` power-of-2 BFC pool never
>    returns pinned pages until process exit. Stream all `> 512 MiB` transfers via
>    the helpers above and honour `PINNED_BURST_FLUSH_BYTES = 512 MiB`.
> 2. On `JAX_PLATFORMS=cpu`, host RAM *is* device RAM; planners forbid redundant
>    GPU-style host spills (`b_host_staged=False`, `mode="resident"`, CPU Tier-3
>    uses `device_passes` directly).

---

## 2. Master Sync, Flush, Barrier & Pinned-Pool Contract Table {#sync-contracts}

Do not remove or reorder any row without proving the invariant holds across all
supported `P = 1..256` square meshes (including `P = 4` and `P = 16`):

| Stage / Site | Sync / Barrier Mechanism | Collective? | Mandatory Contract (What Breaks If Removed/Moved) |
|---|---|---|---|
| `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `stream_q_host_subtile_4d`, `write_q_host_subtile` (`common.collectives`) | `jax.block_until_ready` + explicit `strip.delete()` per `<= 512 MiB` strip; `preallocate=True` writable slots; `consume=True` ONLY on final `(c, b)` tile | Local | Keeps PJRT's permanent pinned BFC pool `<= 512 MiB` (preventing `21–38 GB/rank` Linux OOM), avoids mutating read-only PJRT views, and prevents premature `q_shards` release. |
| `RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`) & `SlabIO.open_prefetch` / `async_contig` | Pure-POSIX worker threads only (`<= 256 MiB` stage cap); sticky `_worker_err` agreed via `agree_io_error` BEFORE any collective/scatter; `with` / `try-finally` unconditional future drain | Yes (KV before collectives) | Prevents off-main-thread JAX/NCCL/MPI deadlocks, silent worker drops, single-rank hangs, and orphan scratch files (Rules 9A–9E). |
| PHDF5 FFI (`ffi.io`, `phdf5/context.cc`) & `COMMIT_STATE=1` | `has_side_effect=True` on all PHDF5 FFI calls; `stream_synchronize(ctx->stream)` before teardown; skip `COMMIT_STATE=1` on abort | Yes (MPI at close) | Prevents XLA DCE/hoisting across posted-control barriers, teardown stream races, and torn-file false commits (Rules 9D–9E). |
| Cross-slab amortized `DeviceOmegaAccumulator.finish()` (`gw.ppm_accumulators`, `gw.mpa.sigma`) | `begin_slab_accumulation()` only if `2 * local_acc_bytes <= 512 MiB`; `finish_slab_accumulation()` once after final `(c, b)`; `abort_slab_accumulation()` on error | Yes (final finish only) | Amortizes reductions to `<= 2` `ordered_psum_scatter` collectives while capping extra HBM `<= 512 MiB` and cleaning up without collectives on exception. |
| R82 + `HloEvaluator` `cuda_lhs_jit` barriers (`gw.subtile_stream`, `isdf.core`, `gw.w_isdf`) | Barrier outer constant schedule table before `lax.scan`; NEVER wrap integer scan indices in `optimization_barrier`; keep one R82 barrier on sliced operands / loop carry | Local | Prevents XLA GPU `HloEvaluator UNIMPLEMENTED` crashes under `cuda_lhs_jit` (JAX 0.12) while preventing counter-indexed rematerialization. |
| `load_parent_psi_G` Tier-2 (`common.psi_G_store`) | `_drain_pending_host()` after read `b+1`, strictly **before** `_finish_priced` & FFT `b+1` | Local | Materializes `prev_g_chunk` async D2H and bounds GPU live set to `<= 2` chunks before ragged tail admission. |
| `AsyncQHostWriter` & `PINNED_BURST_FLUSH_BYTES = 512 MiB` (`common.collectives`, `isdf.core`, `isdf.zeta_mubatch`, `gw.w_isdf`) | `flush()` of `q-1` D2H **before** `q` H2D if `1*M >= 512 MiB` (or `v_slice_fn is not None`), else **before** `q+1` compute; `discard()` on exception | Local | Caps inflight D2H HBM to `1*M`, prevents multi-GB simultaneous D2H+H2D PJRT pinned locks, and prevents hangs on error. |
| `_contract_v_face_1q_host` (`isdf.zeta_mubatch`) | `jax.block_until_ready((V_q, S_q))` after G-tile loop, before `B_q.delete()`, D2H submit, and `B_{q+1}` H2D | Local | Guarantees G-tile GEMMs finish reading `B_q` before donation/delete and before `V_q` D2H begins. |
| `_canonical_coulomb_stats` (`gw.gw_init`) & `_post_dyson_chunk_room` (`gw.w_isdf`) | Lockstep `agreed_chunks` / `all_gather_processes` for `"parents"` fallback and `getrs` cap | Yes (KV) | Guarantees every rank takes the exact same branch and `getrs` batch cap (divergence deadlocks NCCL/cuSOLVERMp). |
| Deferred restart close (`gw.gw_init`, `gw.gw_jax`) | `_close_isdf_restart_sessions` wrapped in `_managed_restart_sessions`; drains strictly before `_probe_disk_v` or releasing `V_q` | Yes (MPI) | Prevents concurrent HDF5 writer/reader overlap, deleted-source UAF, and leaked handles; scoped strictly to identity `mu_basis` Stage 1D. |
| `DirectW0SlabWriter` (`gw.gw_output`, `gw.screening`) | Stamps `W0_ready=False` in `__enter__`; drains before deleting GPU slab; synchronous when `flush_before_h2d=True` or shared `disk_v` | Yes (MPI) | Prevents torn `W0_ready=True`, GPU buffer UAF, and MPI/Slingshot multi-thread deadlocks. |
| `screening.py` / `_persist_screening` / `hartree.py` teardowns | `try ... except BaseException: release_host_spill(chi0_host)`; pop `_gamma_rows`; unconditional `release_read_staging()` + `clear_retained_psi_G()` | Local | Releases `chi0`, `_gamma_rows`, and `psi_G` staging before downstream stages enter. |
| `_on_probe_q` (`gw.screening`) & `window_overlap_options` (`gw.ppm_accumulators`) | Single deferred `jax.device_get` after `q` loop + `probe_writer.flush()`; CUDA-only `WINDOW_OVERLAP` (`None` on ROCm/CPU) | Local | Avoids `4*Q` per-q drains and prevents XLA LHS from triggering RCCL cross-communicator hangs on AMD/ROCm. |
