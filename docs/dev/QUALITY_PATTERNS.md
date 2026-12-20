# Quality patterns

Five LORRAX-specific runtime traps plus the **10 systemic bug classes**
([`#systemic-bug-classes`](#systemic-bug-classes)). Together with [`AGENTS.md`](../../AGENTS.md),
these form the mandatory pre-code checklist. Binding rulings live in
[decisions](../architecture/decisions.md) and module levels in
[layers](../architecture/layers.md).

> **Four-GPU rule.** Every GPU verification leg runs at `P = 4`; a `P = 1` GPU run never
> suffices for landing (unit and CPU cells are exempt; see
> [the test suite](../contributing.md#the-test-suite)).

## LORRAX Runtime Traps

### 1. Shardy silent $P$-fold replication
JAX 0.12 stopped logging involuntary replication warnings while still emitting $P$-fold copies
on bare `swapaxes`, `a - a.conj().T`, or face↔batch reshards. Keep layout constraints structural
inside `shard_map`, transpose 2D tiles via `common.collectives.transpose_xy` /
`to_transpose_partner`, and verify optimized HLO
([Shardy invariants](../architecture/dense_linear_algebra.md#shardy-invariants)).

### 2. Raw `jax.device_put` hidden all-gather
At `P > 1`, `jax.device_put(host, sharding)` silently runs `multihost_utils.assert_equal`
(`2·P·|x|` bytes/rank). Use `lxkit.device_put_process_local` /
`device_put_process_local_cached` ([host–device sync](../architecture/host_device_sync.md#placement-cache)).

### 3. PJRT pinned-pool cap
PJRT's power-of-2 pinned BFC pool never returns pages to Linux until exit. Cap transfers
`<= 256–512 MiB` (`common.host_spill` / `SlabIO`), flush `q-1` D2H before `q` H2D above
`PINNED_BURST_FLUSH_BYTES`, use `preallocate=True`, and pass `consume=True` only on the final
tile.

### 4. JAX 0.12 `cuda_lhs_jit` scan barrier & service caches
Barrier constant index/window schedules once outside `lax.scan` (never integer loop counters)
and couple `(carry, idx)` inside the scan body. Build `jit`/`shard_map` at module scope or in
lazy builders keyed by complete static signature — never cache device arrays or donated buffers.

### 5. Environment is capability, not policy (& artifact provenance)
Physics and routing choices change only via declared deck inputs; env vars grant hardware
capability only ([env_vars](../reference/env_vars.md), [ffi_layout](../architecture/ffi_layout.md)).
Stamp provenance via `file_io.tagged_arrays.{build,write,verify}_artifact_identity` using logical
`b4_logical` (never mesh-padded `b4`) and verify on every load.

## Systemic Bug Classes {#systemic-bug-classes}

All 10 classes below are statically enforced by `bash tools/release_check.sh`
(auto-discovered `tools/lint/test_*.py` suites).

| Class | Non-Obvious Invariant | Owning Module / API | Owner Doc |
|---|---|---|---|
| <a id="bug-class-1"></a>**1. Host spill scans** | Compute device stats, pad masks, and conjugates on GPU before D2H; allocate `np.empty` and route host copies/scans through threaded chunked helpers. | `common.collectives._parallel_copy_2d`, `gw.v_q_g_flat`, `gw.mpa.poles` | [host–device sync](../architecture/host_device_sync.md#placement-cache) |
| <a id="bug-class-2"></a>**2. Bespoke I/O & spills** | **HDF5:** route bulk/async I/O through `SlabIO` (`expected_bytes=`, `early_alloc=True`, `async_contig=True`, `open_prefetch`). **Scratch/spills:** back ephemeral spills with `RankLocalScratchFile`; duck-type via `QSpillBase`/`resolve_scratch_dir`. **FFI/commit:** mark PHDF5 FFI `has_side_effect=True`; enforce `COMMIT_STATE = 1`. | `file_io.slab_io`, `file_io._rank_local_scratch`, `common.q_store`, `common.q_sweep` | [SlabIO](../architecture/slab_io.md) |
| <a id="bug-class-3"></a>**3. Off-thread collectives** | Pure-POSIX/NumPy worker pools run on private fds only (never JAX/NCCL/MPI/PHDF5; only `file_io._slab_io_ffi._CollectiveLane` (`_LANE`) runs pre-compiled PHDF5 FFI on one serialized lane); drain futures in `try/finally`; inherit `CollectiveIOGuard` so `__exit__` runs unconditional `agree_io_error` with explicit `scratch_dir=`. | `file_io._collective_io_guard`, `common.collectives.agree_io_error` | [SlabIO §1](../architecture/slab_io.md#five-laws) |
| <a id="bug-class-4"></a>**4. Rank-divergent RAM/FS** | Single host-RAM reader (`common.gpu_utils`); agree FS branches via `agreed_path_exists`/`rank0_read_payload`; never double-subtract already-committed host buffers from `MemAvailable`; never call `memory.room()`/collectives inside `@lru_cache` or traced `jit`/`shard_map` bodies. | `common.gpu_utils`, `lxkit.memory`, `runtime.tiles.static_cap_bytes` | [memory model](../architecture/memory-model.md#rule) |
| <a id="bug-class-5"></a>**5. GPU ownership & silent drops** | **Deletes:** guard aliasing (`if out is not inp: inp.delete()`) and require explicit `consume=True`. **Collectives/FFTs:** chunk non-leading `all_gather` via `lax.scan` (`<= 256–512 MiB`); route WFN 3D FFTs through `SphereBoxPlan`. **Parity/errors:** keep headroom parity across `1×1` and `select_subtile_2d_grid`; never swallow `OSError`/corrupt HDF5 groups as `None`. | `gw.subtile_stream`, `common.sphere_fft`, `common.collectives.to_transpose_partner` | [host–device sync](../architecture/host_device_sync.md#sync-contracts) |
| <a id="bug-class-6"></a>**6. Scale-breaking sizing** | **Tiles/chunks:** use exact per-rank denominators (never floor at `max(ndev, ...)`) and tail-padded balanced subtiles (no upward exact-divisor loops). **LA/sweeps:** cap cuSOLVERMp LU at `mb <= 1020 < 1024`; sweep Class II via `staged_q_sweep` and detach shards via `iter_device_shard_strips`; preserve bit-exact tier/`P` invariance. | `distrib_la._cusolvermp`, `common.q_sweep`, `common.stage_plan`, `gw.subtile_stream` | [memory model](../architecture/memory-model.md#class-2-offload) |
| <a id="bug-class-7"></a>**7. Silent solver / NaN failures** | Reduce `info != 0` across ranks and NaN-poison both `W` and `Q` on CUDA/ROCm/ScaLAPACK; route dense LA through `distrib_la`; guard iterative loops with `isfinite(rel) and rel > tol` and zero-norm floors; detect legs via `device_vendor` (never `platform == "cuda"`); never `except Exception: pass` on physics/provenance. | `distrib_la`, `lxkit.legs`, `common.sanity` | [dense LA](../architecture/dense_linear_algebra.md#dense-la-meta) |
| <a id="bug-class-8"></a>**8. Cold-start & compile storms** | **JIT/shard_map:** zero module-level/inline uncached `jax.jit` and zero loop-local `shard_map`. **Cache keys:** never put unbucketed live `room` in `static_argnames`/keys (quantize via `room_cap_bytes`/`static_cap_bytes`) and never recycle `id()` keys. **NVRTC:** scope multi-node KV keys via `_cubin_cache_locality`; disable unused CUTLASS headers. | `lxkit.memory.room_cap_bytes`, `ffi.fft`, `common.jax_compile_cache` | [compilation](../architecture/compilation.md#4-where-the-time-goes) |
| <a id="bug-class-9"></a>**9. Fast-path taxes & hot loops** | Preserve zero-tax Tier-1/Tier-2 fast paths (gate spills/pools on `choose_q_tier` / `screening_host_staging_plan`); gate algorithmic rewrites on analytic crossovers (`ZetaG._use_2gemm_face`); hoist invariant projections in TDGW/QSGW loops and check refresh predicates before `gather_to_host`. | `common.stage_plan`, `gw._screening_plan`, `isdf.zeta_mubatch`, `tdagw` | [memory model](../architecture/memory-model.md#decision-seams) |
| <a id="bug-class-10"></a>**10. Rank-0 consensus & provenance** | **Consensus:** wrap rank-0 I/O before collectives in `rank0_transaction`; open `WfnLoader`/`SlabIO` in `with` blocks; use `ordered_psum` for Grams and `broadcast_from_process` for local `eigh` feeding `P()`. **Provenance/guards:** stamp logical `BandSlices.b4_logical`/`b_id_4_user`; enforce `None if is_face_stack(...) else real`; force-test scale-only branches; zero broken lazy imports or raw `make_array_from_callback` slice lookups. | `common.collectives`, `lxkit.placement`, `gw.tangential_execution` | [determinism](../architecture/determinism.md#tier-invariance) |

## Refusal-Gate Format

Every refusal names `GATE <id>`, observed value (`got:`), accepted condition (`want:`),
consequence (`why:`), and the fix, paired with a negative control that fires its real predicate.
