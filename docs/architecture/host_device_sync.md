# Host–device synchronization and transfers

This page owns the rules for when host code may wait on a device, read a device
value, or place a host value on a device, plus the census tool and
`LORRAX_STAGE_SYNC`. For Stage 0–4 async overlap and residency tiers see
[GW/BSE pipeline Gantt & optimality](gw_pipeline_gantt.md) (and low-level
`collectives.py` sync barriers in
[GWJAX async offload reference](gw_async_offload_gantt.md)); SlabIO transport is
in [SlabIO](slab_io.md), reduction determinism in [Determinism](determinism.md),
and compile caching in [Compilation](compilation.md).

## 0 Why it matters {#why}

A host wait drains the device stream and stalls dispatch (~14 µs/trip on GPU).
One trip is negligible; one per window, per eigh, or per read across thousands
of iterations stalls the machine. Placing a host value on device in a hot loop
is the mirror cost (and injects extra compile/key churn).

## 1 The rules {#rules}

1. **No host decision on a device value in a hot path.** Decide on device (mask,
   `where`, device-carried counter) or read one small packed word per stage
   boundary ([§6](#device-decisions)).
2. **No `device_put` in a hot path.** Place small static control operands once
   via the [placement cache (§5)](#placement-cache); stream bulk host payloads
   through `SlabIO` or sanctioned `common.collectives` helpers, never raw jit args.
3. **Static trip counts where static.** XLA skips host predicate reads for known
   trip counts; device-bounded loops and `cond` read a predicate to host on
   every trip/call ([§7](#loops)).
4. **Timing-only waits are opt-in.** Any `block_until_ready` that exists solely
   for stage attribution runs under `LORRAX_STAGE_SYNC=1` only ([§3](#stage-sync)).
   Correctness/memory-reuse waits stay unconditional with a comment naming the contract.
5. **Every program a host decision needs compiles on every rank.** Cross-rank
   compile agreement (`GATE cross_rank_compile_agreement`) refuses rank-divergent
   compiles; even rank-0 status words compile and read uniformly on all ranks.
6. **No new resident copies.** Batched reads, deferred verdicts, and cached
   placements hold kilobytes only — never a second operand-sized buffer.

## 2 The census tool {#census}

`tools/transfer_census.py` counts per-rank host materializations (`d2h`),
H2D placements (`h2d_device_put`, `h2d_jnp_array`, `h2d_jit_arg`), explicit
waits (`sync:*`), compiles (`compile:*`), and warnings, keyed by
`common.timing.current_path()` and innermost LORRAX frames:

```bash
python tools/transfer_census.py run OUT_DIR -m gw.gw_jax -i deck.in
python tools/transfer_census.py summarize OUT_DIR --rank 0        # -> OUT_DIR/census_rank0.md
```

`XCENSUS_NO_FASTPATH=1` (default) routes dispatch through Python (~2–3% wall
overhead, bit-identical); `XCENSUS_GUARD=log` cross-checks via JAX's C++ guard.
For XLA `While`/`cond` predicate reads and FFI-internal syncs, use `nsys` (CUDA)
or `rocprofv3` (ROCm).

## 3 `LORRAX_STAGE_SYNC` & host coordination {#stage-sync}

`common.timing.stage_sync()` reads `LORRAX_STAGE_SYNC` once per process (default
off). With it off (production), timing-only waits do not run: total wall is
exact while per-stage rows are host-attributed. With `LORRAX_STAGE_SYNC=1`
(profiling), `timed(watch=True)` and `stage_wait` drain the stream so each stage
row measures its own device time. `fence` / `fenced_section` stay unconditional.

`common.collectives.barrier` uses the host coordination service
(`wait_at_barrier`, 1800 s deadline, zero device all-gather; device fallback
logs `GATE barrier_coordination`). Small metadata gathers ($\le 64$ KiB via
`all_gather_processes`, startup probes, and `density_symmetry_check`) likewise
use the host KV store with zero device syncs or XLA compiles.

## 4 `transfer_guard` gates {#transfer-guard}

Claims of "zero unexpected transfer" are verified under
`jax.transfer_guard("disallow")` (whole stage, e.g. `produce_sample_bank`,
`_integrate_sigma_batches`) or `"disallow_explicit"` (per-window Σ hot loop:
`window_pick`, `run_window`, `window_arguments`).

## 5 The placement cache {#placement-cache}

- `lxkit.placement.device_put_process_local_cached(host_array, sharding)` caches
  small ($\le 64$ KiB) control values in a thread-safe bounded LRU ($\le 8$ MiB/dev).
  **Never donate the returned array.** Inspect via `placement_cache_stats()`.
- `device_put_process_local` places replicated/process-local arrays without
  `jax.device_put`'s hidden cross-process all-gather (`LORRAX_CHECK_REPLICA=1`
  restores the check; raw `jax.device_put` is banned by
  `tools/lint/test_no_raw_device_put.py`).
- `common.device_index.device_index(mesh_xy, i)` caches replicated `int32`
  scalars with 0 XLA compiles; `common.host_read.host_tree(tree)` packs small
  replicated pytrees into one contiguous D2H read.

## 6 Decisions on the device, one word to the host {#device-decisions}

| site | what the host needs | mechanism |
|---|---|---|
| checked solves (`distrib_la._result_check`) | failed? notice? | `_read_status`: one int32 word `[failed, notice_0, …]` per status; error table read only when a notice prints |
| reciprocity census (`response_bank`) | receipt rows | scalars kept on device and read once at `_finish_receipt` |
| tangential model digest (`tangential_store._model_digest`) | validity & hash | per-panel verdicts read once after loop + one `psum_replicate` of row hashes |
| loop bounds & offsets | slice/slab starts | device-carried counters (`device_index`) |
| rule pencils (`response_bank`) | geometry `(s, shift)` | one read per consumed geometry, next prefetched ([tangential model §2](tangential_model.md#2-the-response-bank)) |

## 7 Loops and conditionals, both legs {#loops}

XLA GPU `WhileThunk` skips predicate reads when the trip count is static;
device-bounded loops and `ConditionalThunk` copy a predicate to host and wait
(`BlockHostUntilDone`). Because `WHILE`/`CONDITIONAL` are not in default
command buffers and LORRAX FFI custom calls end CUDA graph capture, both CUDA
and ROCm behave identically.

- Keep `cond` around heavy work (one 14 µs sync beats computing a heavy skipped
  branch); remove `cond` around cheap work and make inner loop trip counts static
  (`contour_block_accumulate_local`).
- Band extrapolation compacts live brackets per τ node into one
  `lax.fori_loop(0, n_live, ...)` (zero empty-bracket mode-7 convolutions).
- CUDA pairs two τ nodes per Σ window trip (`WINDOW_PAIRING`); ROCm runs one
  node per trip because async collectives are disabled there.

## 8 SlabIO {#slab-io}

`SlabIO` runs async reads/writes on its collective lane with **zero device
control operands** (posted-control ABI keyed by buffer address, device-side
event fence, `has_side_effect=True` on all PHDF5 read/write FFI calls) and
batches multi-dataset reads via `read_multi` (`H5Dread_multi`); full protocol
and async contiguous prefetch/write rules live in [SlabIO](slab_io.md#api).

## 9 Leg-specific host reads {#legs}

| site | CUDA | ROCm |
|---|---|---|
| Σ active-range GEMM | `device`: NVRTC FP64 DMMA kernel, 0 host syncs | `device`: hipRTC FP64 MFMA kernel, 0 host syncs ([ROCm leg](rocm_leg.md#active-gemm)) |
| distributed eigh / LU | cuSOLVERMp batched `syevd` (async `infos` + `lax.pmax`, 0 sync); LU `read_info` via `ncclAllReduce`; small `n` via `decide_route` | `one_device` within room (0 sync) / ELPA batched `eigh` (async `infos`) / `native2d` LU |
| active subspace | `devsize`: NVRTC device descriptors, 0 host syncs | `devsize`: hipRTC device descriptors, 0 host syncs |
