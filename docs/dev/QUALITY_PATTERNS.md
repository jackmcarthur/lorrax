# Quality patterns

Five LORRAX-specific runtime traps, GPU data-movement micro-patterns ([§11](#gpu-data-movement)),
and the **11 systemic bug classes** ([`#systemic-bug-classes`](#systemic-bug-classes)). Together
with [`AGENTS.md`](../../AGENTS.md), these form the mandatory pre-code checklist. Binding rulings
live in [decisions](../architecture/decisions.md) and module levels in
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
PJRT's power-of-2 pinned BFC pool never returns pages to Linux until exit: a single **10.2 GB**
monolithic H2D permanently locks **~21.5 GB/rank** of pinned host RAM. Cap transfers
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

## GPU Data-Movement Micro-Patterns (§11) {#gpu-data-movement}

GPU loops are bandwidth-bound; judge every hot kernel by optimized HLO (`--xla_dump_hlo_as_text`):
- **Select between gathered candidates:** concatenate and gather one row instead of
  `jnp.where(p, x[i], y[j])`, which loads both arrays.
- **Tiny spin contractions (`n_s in (2, 4)`):** write spin sandwiches explicitly as `n_s²`
  elementwise terms so they fuse with gathers instead of lowering to many tiny cuBLAS GEMMs and
  transposes.
- **No `moveaxis` between opaque calls:** XLA cannot fuse `moveaxis` into cuFFT/FFI; change the
  consumer's load layout instead.
- **Zero-padded gathers:** use `take(mode='fill', fill_value=0)` rather than
  `take(concatenate([x, 0]), idx)` or complex `.at[...].add` scatter.
- **Conjugation:** fold `conj` into the producer or `conj_b=True` register load so it never pays
  a separate HBM pass.

## Systemic Bug Classes {#systemic-bug-classes}

`bash tools/release_check.sh` runs **34 auto-discovered static/AST lint suites**
(`tools/lint/test_*.py`) covering the structural and API rules in Classes 1–8, 10, and 11. **Not all
11 classes are 100% AST-enforced:** runtime crossover predicates, fast-path preservation,
hot-loop hoisting (Class 9), `MemAvailable` double-subtraction math (Class 4), numerical
convergence / Haydock `0/0` guards (Class 7), bit-exact tier/`P` invariance (Class 6), and
forced scale-only branch coverage (Class 10) are enforced by **unit, gate, and stress tests**
(`tests/unit/`, `tests/gates/`, `tests/stress/`).

| Class | Non-Obvious Invariant | Enforcement | Owning Module / API | Owner Doc |
|---|---|---|---|---|
| <a id="bug-class-1"></a>**1. Host spill scans** | Compute device stats, pad masks, and conjugates on GPU before D2H; allocate `np.empty` and route host copies/scans through threaded chunked helpers. | AST (`test_host_transfer_chunking_lint`, `test_hdf5_slab_io_hygiene`) | `common.collectives._parallel_copy_2d`, `gw.v_q_g_flat`, `gw.mpa.poles` | [host–device sync](../architecture/host_device_sync.md#placement-cache) |
| <a id="bug-class-2"></a>**2. Bespoke I/O & spills** | **HDF5:** route bulk/async I/O through `SlabIO` (`expected_bytes=`, `early_alloc=True`, `async_contig=True`, `open_prefetch`). **Scratch/spills:** back ephemeral spills with `RankLocalScratchFile`; duck-type via `QSpillBase`/`resolve_scratch_dir`. **FFI/commit:** mark PHDF5 FFI `has_side_effect=True`; enforce `COMMIT_STATE = 1`. | AST (`test_hdf5_slab_io_hygiene`, `test_spill_and_backend_hygiene_lint`, `test_wave32_canonical_guards_lint`) | `file_io.slab_io`, `file_io._rank_local_scratch`, `common.q_store`, `common.q_sweep` | [SlabIO](../architecture/slab_io.md) |
| <a id="bug-class-3"></a>**3. Off-thread collectives** | Pure-POSIX/NumPy worker pools run on private fds only (never JAX/NCCL/MPI/PHDF5; only `file_io._slab_io_ffi._CollectiveLane` (`_LANE`) runs pre-compiled PHDF5 FFI on one serialized lane); drain futures in `try/finally`; inherit `CollectiveIOGuard` so `__exit__` runs unconditional `agree_io_error` with explicit `scratch_dir=`; zero `dl_iterate_phdr`/`ctypes.CFUNCTYPE` callbacks (`_dl_load_write_lock` ↔ GIL AB-BA deadlock) and hoist all `import`s before `threading.Thread(...).start()`. | AST (`test_thread_collective_safety_lint` 3A–3E, `test_wave32_canonical_guards_lint` 10L) | `file_io._collective_io_guard`, `common.collectives.agree_io_error`, `lxkit.native_provider._elf_phdr_soname` | [SlabIO §1](../architecture/slab_io.md#five-laws) |
| <a id="bug-class-4"></a>**4. Rank-divergent RAM/FS** | Single host-RAM reader (`common.gpu_utils`); agree FS branches via `agreed_path_exists`/`rank0_read_payload`; never double-subtract already-committed host buffers from `MemAvailable`; never call `memory.room()`/collectives inside `@lru_cache` or traced `jit`/`shard_map` bodies. | AST (readers/FS/traced room) + unit/stress (`MemAvailable` accounting) | `common.gpu_utils`, `lxkit.memory`, `runtime.tiles.static_cap_bytes` | [memory model](../architecture/memory-model.md#rule) |
| <a id="bug-class-5"></a>**5. GPU ownership & silent drops** | **Deletes:** guard aliasing (`if out is not inp: inp.delete()`) and require explicit `consume=True`. **Collectives/FFTs:** chunk non-leading `all_gather` via `lax.scan` (`<= 256–512 MiB`); route WFN 3D FFTs through `SphereBoxPlan`. **Parity/errors:** keep headroom parity across `1×1` and `select_subtile_2d_grid`; never swallow `OSError`/corrupt HDF5 groups as `None`. | AST (`test_delete_aliasing_lint`, `test_collective_temp_and_slice_lint`, `test_hardcoded_cap_and_headroom_lint`, `test_wfn_fft_centralization_lint`, `test_no_replicated_nb2`) | `gw.subtile_stream`, `common.sphere_fft`, `common.collectives.to_transpose_partner` | [host–device sync](../architecture/host_device_sync.md#sync-contracts) |
| <a id="bug-class-6"></a>**6. Scale-breaking sizing** | **Tiles/chunks:** use exact per-rank denominators (never floor at `max(ndev, ...)`) and tail-padded balanced subtiles (no upward exact-divisor loops). **LA/sweeps:** cap cuSOLVERMp LU at `mb <= 1020 < 1024`; sweep Class II via `staged_q_sweep` and detach shards via `iter_device_shard_strips`; preserve bit-exact tier/`P` invariance. | AST (`test_mesh_divisibility_lint`, `test_chunk_scaling_lint`, `test_wave32_canonical_guards_lint`) + stress (tier/`P` parity) | `distrib_la._cusolvermp`, `common.q_sweep`, `common.stage_plan`, `gw.subtile_stream` | [memory model](../architecture/memory-model.md#class-2-offload) |
| <a id="bug-class-7"></a>**7. Silent solver / NaN failures** | Reduce `info != 0` across ranks and NaN-poison both `W` and `Q` on CUDA/ROCm/ScaLAPACK; route dense LA through `distrib_la`; guard iterative loops with `isfinite(rel) and rel > tol` and zero-norm floors; detect legs via `device_vendor` (never `platform == "cuda"`); never `except Exception: pass` on physics/provenance. | AST/C++ (`test_eigh_owner`, `test_solver_and_error_hygiene_lint`, `test_spill_and_backend_hygiene_lint`) + unit/gate (convergence & Haydock `0/0`) | `distrib_la`, `lxkit.legs`, `common.sanity` | [dense LA](../architecture/dense_linear_algebra.md#dense-la-meta) |
| <a id="bug-class-8"></a>**8. Cold-start & compile storms** | **JIT/shard_map:** zero module-level/inline uncached `jax.jit` and zero loop-local `shard_map`. **Cache keys:** never put unbucketed live `room` in `static_argnames`/keys (quantize via `room_cap_bytes`/`static_cap_bytes`) and never recycle `id()` keys. **NVRTC:** scope multi-node KV keys via `_cubin_cache_locality`; disable unused CUTLASS headers. | AST (`test_startup_hygiene_lint`, `test_compile_hygiene_lint`, `test_no_device_array_global_caches`, `test_wave32_canonical_guards_lint`) + stress (compile counts) | `lxkit.memory.room_cap_bytes`, `ffi.fft`, `common.jax_compile_cache` | [compilation](../architecture/compilation.md#4-where-the-time-goes) |
| <a id="bug-class-9"></a>**9. Fast-path taxes & hot loops** | Preserve zero-tax Tier-1/Tier-2 fast paths (gate spills/pools on `choose_q_tier` / `screening_host_staging_plan`); gate algorithmic rewrites on analytic crossovers (`ZetaG._use_2gemm_face`); hoist invariant projections in TDGW/QSGW loops and check refresh predicates before `gather_to_host`. | **Unit/stress-enforced** (only transfer/compile hygiene is AST-linted) | `common.stage_plan`, `gw._screening_plan`, `isdf.zeta_mubatch`, `tdagw` | [memory model](../architecture/memory-model.md#decision-seams) |
| <a id="bug-class-10"></a>**10. Rank-0 consensus & provenance** | **Consensus:** wrap rank-0 I/O before collectives in `rank0_transaction`; open `WfnLoader`/`SlabIO` in `with` blocks; use `ordered_psum` for Grams and `broadcast_from_process` for local `eigh` feeding `P()`. **Provenance/guards:** stamp logical `BandSlices.b4_logical`/`b_id_4_user`; enforce `None if is_face_stack(...) else real`; force-test scale-only branches; zero broken lazy imports or raw `make_array_from_callback` slice lookups. | AST (`test_collective_determinism_lint`, `test_no_raw_device_put`, `test_wave32_canonical_guards_lint` 10D/10E.1, `test_internal_imports_and_callbacks_lint` 10M) + unit (forced scale branches) | `common.collectives`, `lxkit.placement`, `gw.tangential_execution` | [determinism](../architecture/determinism.md#tier-invariance) |
| <a id="bug-class-11"></a>**11. Cross-cluster portability & JAX versions** | **JAX 0.9.1/0.12:** zero `jnp.argsort(order)` permutation inversion (XLA 0.9.1 ROCm `permutation_sort_simplifier` crash -> $O(n)$ scatter); never set `JAX_PLATFORMS=rocm` alone (breaks `cpu` callbacks -> `rocm,cpu` + `jit_debug_callback`). **Cluster/leg neutrality:** route by `PlatformLeg` capabilities, `has_fused_w_parent`, and `RTC_IMAGE_EXTS` (`.cubin`/`.hsaco`), never raw `build_ffi_cuda.sh` or `.endswith(".cubin")`; prefer `node_local_nvme_dir()` + generic `SCRATCH`/`MEMBERWORK` (never bare `PSCRATCH`); fall back from `SLURM_NTASKS_PER_NODE` to `SLURM_TASKS_PER_NODE`; keep `rocm_env.sh` `rocr-hmem` on shared `$HOME/.cache` and `rocprofv3` at `P=1` only. | AST (`test_cluster_portability_lint` P-1–P-6) + unit (`test_unit_w40_*`) | `lxkit.legs`, `runtime.jax_support`, `common.gpu_utils`, `ffi.fft` | [ROCm leg](../architecture/rocm_leg.md#portability) |

### Concrete Failure Signatures (BAD vs GOOD) {#failure-signatures}

The highest-ROI traps from live `80 Ry` / `60k` / Frontier / Fe 20³ root causes:

- **NaN-swallowing exits, Haydock `0/0`, unchecked ROCm `_info`, & broken `platform` checks (Class 7):**
  - *BAD:* `while rel > tol:` (`rel == NaN` evaluates `False` and reports "converged"); dividing by
    Haydock norm `b` without a zero-norm floor (`0/0` NaN); discarding `_lu, xt, _info, _ws = rocsolver_lu_ffi(...)`
    or leaving `Q` finite when `info != 0`; `if dev.platform == "cuda":` (always `False` on JAX, which reports `"gpu"`).
  - *GOOD:* `while jnp.isfinite(rel) and (rel > tol):`; floor Haydock norms before division; reduce
    `bad = lax.pmax((infos != 0).astype(jnp.int32), ("x", "y")) != 0` and NaN-poison **both** `W` and `Q` (and LU `xt`);
    branch legs via `device_vendor(dev) == "cuda"`.
- **Fe 20³ `real_rows` face-stack crash & padded provenance (Class 10, Rules 10D / 10E.1):**
  - *BAD:* `sr = real if (not is_face_stack(W) or real < W.shape[0]) else None` leaks non-`None` `real_rows`
    onto a 2D face stack (`distrib_la` `real_rows` is batch-layout-only and raises `ValueError`); stamping
    mesh-padded `band_slices.b4` makes provenance drift across `P`.
  - *GOOD:* strict polarity `real_rows=(None if is_face_stack(W) else real)` and logical `band_slices.b4_logical`.
- **`MemAvailable` `HOST_BASE` double-subtraction & rank-local FS/traced room (Class 4, Rule 10A):**
  - *BAD:* subtracting already-committed `HOST_BASE`, `MAP_POPULATE` buffers, or live banks from live
    `/proc/meminfo` `MemAvailable` (those pages are already absent from `MemAvailable`, spuriously
    starving Tier-2 host staging and PCG `L_host` caches); gating a collective `SlabIO` on raw
    `os.path.exists(p)` (stale Lustre negative dentry -> deadlock) or calling `memory.room()` inside `@jax.jit`/`@lru_cache`.
  - *GOOD:* read live host headroom once via `common.gpu_utils.host_bytes_per_process()` and subtract
    only **newly proposed** allocations; gate collective opens via `agreed_path_exists(p, mesh=mesh_xy)` and
    resolve/bucket `room_cap_bytes(...)` outside caches and JIT bodies (or use zero-collective `static_cap_bytes`).
- **Monolithic H2D PJRT pinned-pool lock & single-core host scans (Trap 3 / Class 1 & 2):**
  - *BAD:* a `10.2 GB` monolithic H2D permanently locks `~21.5 GB/rank` in PJRT's power-of-2 pinned
    BFC pool until process exit; post-D2H single-core NumPy scans (`np.max(np.abs(buf))`, `buf.imag = 0.0`)
    stall GPUs (`93 s` Block A); raw `for q: spill.read_q(q)` stalls serially on `QDiskSpill`.
  - *GOOD:* compute stats/conjugates on GPU (`< 5 ms`), stream `<= 256–512 MiB` strips via
    `common.host_spill` / `_parallel_copy_2d`, flush `q-1` D2H before `q` H2D above `PINNED_BURST_FLUSH_BYTES`,
    and overlap spills with `staged_q_sweep` / `SlabIO.open_prefetch` / `async_contig=True`.
- **Aliased `.delete()`, headroom bypass, & silent corrupt-HDF5 drops (Class 5):**
  - *BAD:* unconditional `v_1q.delete()` when `unfold_isdf_operator(v_1q, ...)` aliases `v_1q` (use-after-delete);
    `if axis_bytes <= room:` bypassing the unified stage headroom cap (`0.84 * budget - base`);
    `except (OSError, KeyError): return None` hiding Lustre EIO.
  - *GOOD:* `if out is not v_1q and not v_1q.is_deleted(): v_1q.delete()`; uniform
    `min(0.90 * room, max(0.0, 0.84 * budget - base))` across `chi0_kernels.py`, `ppm_tau_kernel.py`
    (both `choose_sigma_subtile_plan` and `choose_sigma_3axis_plan`), `stage_inventory.py`, and
    `memory_plan.py`; return `None` only when `name not in f`.
- **Scale-breaking `row_step=1`, rough-divisor loops, & `mb=224` / `mb=1024` cliffs (Class 6):**
  - *BAD:* `row_step = 1` triggers `79.9 TB` NCCL; upward exact-divisor loops
    (`for d in range(min_sub, local_dim + 1): if local_dim % d == 0`) explode to `52.5M` subtiles on
    rough/prime extents; coupling LU `mb` to `syevd`'s `256` cap (`mb = 224`) runs **2.44× slower**
    than `mb = 988`, while `mb = 1024` hits cuSOLVERMp 0.9.1's `getrs` cliff (`12.94 GB` vs `2.15 GB`).
  - *GOOD:* exact per-rank denominators (`max(1, ...)`), tail-padded balanced subtiles
    (`sub = ceil(local_dim / n_sub)`), and decoupled relabeled LU `mb <= 1020 < 1024`.
- **Unbucketed `room` compile keys & no process-local deadlines inside collectives (Class 3, 8 & 10):**
  - *BAD:* `static_argnames=("room_bytes",)` or `int(0.25 * memory.room(bucketed=False))` recompiles on every
    HBM fluctuation; per-rank timeout raises or bare `if jax.process_index() == 0: write_outputs(); barrier()`
    leave peers hung indefinitely inside NCCL / MPI / KV collectives.
  - *GOOD:* bucket caps with `lxkit.memory.room_cap_bytes(...)`; let heartbeats log active rank/phase while
    the step supervisor owns whole-step walltime; wrap rank-0 side effects in `rank0_transaction` and
    worker/file exits in `CollectiveIOGuard` / `agree_io_error`.
- **glibc `_dl_load_write_lock` ↔ Python GIL AB-BA deadlock (Class 3, Rules 3D–3E):**
  - *BAD:* calling `libc.dl_iterate_phdr(ctypes.CFUNCTYPE(...))` (which drops the GIL in `ctypes.CDLL`,
    acquires glibc's `_dl_load_write_lock`, and re-acquires/drops the GIL inside Python callback bytecode
    on `os.lstat` or 5 ms `eval_breaker`) while a background `threading.Thread` executes `import` / `dlopen`
    holding the GIL and blocking on `_dl_load_write_lock` (caught live by `gdb` on Frontier rank 0).
  - *GOOD:* inspect ELF64 `PT_LOAD`/`PT_DYNAMIC` `DT_SONAME` lock-free via unbuffered front-page reads on kernel-cached
    front pages (`lxkit.native_provider._elf_phdr_soname` — zero EOF disk faults, zero loader locks), never
    pass `ctypes.CFUNCTYPE` callbacks into C loader APIs, and hoist all `import`s onto the main thread before
    `threading.Thread(...).start()`.
- **Cross-cluster portability & multi-version JAX assumptions (Class 11, Rules P-1–P-6):**
  - *BAD:* `inv = jnp.argsort(order)` (crashes JAX 0.9.1 XLA ROCm `permutation_sort_simplifier`);
    `JAX_PLATFORMS=rocm` (hides `cpu` needed by `jax.debug.callback`); `e.name.endswith(".cubin")` (drops
    hipRTC `.hsaco`); hardcoded `build_ffi_cuda.sh`, bare `os.environ.get("PSCRATCH")`, or bare
    `SLURM_NTASKS_PER_NODE` (unset on Frontier `-N 2`); node-local `/tmp/` `rocr-hmem` shim or `rocprofv3` at `P > 1`.
  - *GOOD:* $O(n)$ scatter `jnp.zeros_like(order).at[b_idx, order].set(arange)`; `JAX_PLATFORMS=rocm,cpu` +
    `jit_debug_callback`; `e.name.endswith(RTC_IMAGE_EXTS)`, `LEGS[platform].build_script`, `has_fused_w_parent(...)`;
    `node_local_nvme_dir()` + `SCRATCH`/`MEMBERWORK`; `local_ranks_per_node()` (`SLURM_TASKS_PER_NODE` fallback);
    shared `$HOME/.cache/lorrax/rocr-hmem` shim and `P=1`-only `rocprofv3` ([ROCm leg](../architecture/rocm_leg.md#portability)).

```python
# BAD: NaN-swallowing exit + discarded _info + leaky face-stack real_rows + rank-local FS
while rel > tol: ...                           # rel == NaN -> False -> silently "converged"!
_lu, xt, _info, _ws = rocsolver_lu_ffi(a, b)   # silent NaN propagates when _info != 0!
sr = real if (not is_face_stack(W) or real < W.shape[0]) else None   # Fe 20^3 face-stack crash!
if os.path.exists(path): ...                   # stale Lustre dentry -> multi-rank deadlock!

# GOOD: finiteness guard + symmetric NaN poison + strict face->None polarity + agreed FS
while jnp.isfinite(rel) and (rel > tol): ...
bad = lax.pmax((infos != 0).astype(jnp.int32), ("x", "y")) != 0
W, Q = jnp.where(bad, jnp.nan, W), jnp.where(bad, jnp.nan, Q)
leading_response_directions(W, w, real_rows=(None if is_face_stack(W) else real), ...)
if agreed_path_exists(path, mesh=mesh_xy): ...
```

## Refusal-Gate Format

Every refusal names `GATE <id>`, observed value (`got:`), accepted condition (`want:`),
consequence (`why:`), and the fix, paired with a negative control that fires its real predicate.
