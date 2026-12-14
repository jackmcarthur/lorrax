# Compilation: what is built, when, and at what cost

A LORRAX run executes three kinds of compiled code, each built when its key is
new to the cache holding it. Environment knobs are owned by
[the registry](../reference/env_vars.md#2e-compile-cache).

## Terms

| term | meaning |
|---|---|
| $P$ | ranks, one GPU each, on the square mesh |
| program | one XLA executable: one jitted function at one key (§3) |
| lowering | tracing a function to a jaxpr and lowering to StableHLO |
| request / real compile | one `compile_or_get_cached` call (cache read or compile) / one XLA `backend_compile_and_load` |
| cubin cache / store | writable per-user `kconv_mathdx/images` under `lxkit.user_cache_root` (`$SCRATCH/.cache/lorrax`, else `~/.cache/lorrax`) / optional read-only `cubin_store/` at the source root |
| fully / release cold, warm | both caches empty; store present + JAX cache empty; both warm |
| hsuite | `tests/hsuite`: **22** default driver stages at `P = 4` on one A100-80GB node (node-local run dir and caches; `162.1 s` warm live) |

## 1 The three kinds

| kind | built by | key: what forces a new build | kept in | cost |
|---|---|---|---|---|
| native kernels | `nvcc`/`hipcc` + host compiler at install | the sealed FFI bundle | sealed FFI bundle | none on target arch; else driver PTX JIT |
| NVRTC / hipRTC images | `rtc::build` inside the FFI on first use | source, headers, deciding options, toolchain, device (§2); never $N_\mu$ or $P$ | cubin/hsaco cache, seeded from store | `~7 s` each (cold) |
| XLA programs | JAX and XLA, per process | function, abstract values, shardings, static args, trace context (§3) | process memory + persistent cache (`np{P}`) | §4 |

## 2 Native kernels and NVRTC images

**Native kernels.** The CUDA leg builds for the architectures listed in
[Building the FFI libraries](../installation/ffi-build.md#with-cmake-directly);
other architectures driver-JIT PTX into `CUDA_CACHE_PATH`.

**NVRTC / hipRTC images.** One service (`src/ffi/cpp/common/rtc_build.{h,cc}`)
compiles every runtime kernel: k-convolution modes, BSE outer kernels, and the
Fourier plan's fused pair (on ROCm, `hipRTC` compiles `kdft_m<mode>_..._gfx90a_<key>.hsaco`
keyed by `hiprtc<maj>.<min>@<libhiprtc name, size>`). Every `cuFFTDx` NVRTC
invocation passes **`-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY`** so NVRTC never
parses CUTLASS headers, and `rtc::build` records **`lock_wait_ms`** separately
from **`disk_load_ms`** so rank-0 compile waits are never misattributed as slow
disk-cache hits (enforced by `test_solver_and_error_hygiene_lint.py` Rule 8B).

| part of the key | what it is |
|---|---|
| program | FNV-1a over embedded source, embedded headers, and deciding NVRTC options |
| toolchain | cuFFTDx/cuBLASDx, commonDx, CUTLASS, CCCL version headers, wheel dist-info, NVRTC version + `libnvrtc` name/size (never install directory, so stores are portable). Empty version header disables disk cache |
| kernel constants | k-conv / BSE outer parameters ([k-convolution §14](kconv.md#build-and-cache)); Fourier pair GEMM extents/supports |
| not keyed | file names, include paths, host code, $N_\mu$, $P$ |

| step | rule |
|---|---|
| file / write / read | `kconv_m<mode>..._sm<XY>_<key>.cubin`, `kconv_outer...`, or `plan_pair_...` framed by `LRXKCONV1` header + payload hash; written to unique temp and renamed atomically; torn/foreign/refused images are unlinked and rebuilt |
| store | first `cubin_cache_dir()` call atomically links missing images from `cubin_store/` (`ffi.fft.seed_cubin_cache`); built from hsuite acceptance snapshots or `scripts/build_cubin_store.py` |
| prewarm pool & header staging | `rtc::PrewarmPool` (4 workers/rank + `urgent` queue) overlaps cold NVRTC builds with WFN/setup: `gw.gw_jax` prewarms ζ-fit modes 6/10, `LocalFourierPlan` pair, and screening/Σ kconv modes (`prewarm_gw_kgrid`), and BSE startup prewarms BSE outer kernels. Startup step 7a launches non-blocking **`ffi.fft.stage_nvrtc_headers()`** using pure-Python `fcntl.flock(LOCK_EX)` atomic staging to `/tmp/lorrax-<user>/nvrtc-include/<key>` (skipped if already node-local). Content-keyed ready stamps (`_kconv_ready_stamp_payload` on CUDA, `_kdft_ready_stamp_payload` on ROCm) bypass warm startup probes |
| unsupported arch | fails startup probe (`GATE mathdx-probe`, [k-convolution §13](kconv.md#refusals)) and falls back to XLA with rank-0 announcement |

**How the two caches meet.** Mathdx custom calls carry `cubin_dir` and
`mathdx_root` in HLO, so both enter the JAX persistent key and agreement
fingerprint (§3). Changing `SCRATCH` or moving the venv misses mathdx XLA keys;
seeding `cubin_store/` changes neither string.

## 3 XLA programs

A jitted function's in-process key is `(jit_obj, avals, shardings, static_args, trace_context)`.
Because `with mesh:` mutates trace context and forces re-tracing, the runtime
enables `jax_disallow_mesh_context_manager`.

```text
call ─► in-process hit? ─yes─► execute
            │ no
            ▼
          trace ─► lower ─► request: fingerprint, agreement slot, persistent key
                                │
                     hit ◄──────┴──────► miss: agreement check ─► XLA compile ─► writer stores
                      │                                                │
                      └──────────────► load ─► execute ◄───────────────┘
```

Because `ensure_jax_compile_cache()` arms at step 6 — **before** `prepare_mesh()` /
`nccl_warmup()` (step 7, 6 ops in one fused `jit(shard_map)`) and
`_enforce_required_ffi()` (step 7a) — warmup and FFI probe JITs hit disk on
every warm run.

| aspect | rule |
|---|---|
| key & location | JAX key (module, options, `XLA_FLAGS`, jaxlib, backend) under `$SCRATCH/.cache/lorrax/jax_compile/<namespace>/np{P}` (or `ISDF_JAX_CACHE_DIR`). Namespace names jax, jaxlib, FFI bundle (memoized `_ffi_identity`), and `_KEY_SCHEMA` — never git commit |
| writers | shared/single-node cache: rank 0 writes (0 s threshold); multi-node node-local cache (`/tmp`): **local rank 0 per node** writes via `_cache_write` patch (`compile_receipt` warns on hit skew) |
| warm hits & host trim | warm hits publish `ck:<cache_key>` asynchronously without MLIR dumps; after real cold compiles on both CPU and GPU, `malloc_trim(0)` reclaims free glibc arenas under RSS/free-heap hysteresis (`128 MiB` default, `LORRAX_MALLOC_TUNE`) |
| ranks & host callbacks | misses compile on every rank (rank-invariant GPU keys; `_install_rank_invariant_cpu_key` strips CPU device assignment/local records at `P > 1`). JAX 0.12 caches host callbacks, while checked dense solves remain callback-free via `distrib_la.checked_program` |
| pruning | default location only: rank 0 touches read entries and prunes entries unused > 7 d (or LRU past 2 GiB / 200k files, never < 5 d) at most every 6 h |

**What goes cold:** new jax/jaxlib, FFI rebuild, or `_KEY_SCHEMA` → new
namespace; `XLA_FLAGS` (except `--xla_dump_*`) → every key; new `P` → `np{P}`;
shape changes → affected keys; LORRAX edits → only changed HLOs.

**Cross-rank compile agreement.** At `P > 1`, each request publishes its
canonicalized MLIR SHA-256 under sequential `_requested` index. On real compiles
only (`_check_compile_record`), ranks compare against rank 0 and refuse before
compiling on mismatch (`GATE cross_rank_compile_agreement`) instead of hanging
in the next collective.

<a id="rank-local-geometry"></a>
**Rank-local geometry.** `common.ws_images.pair_ws_local_codes` agrees the union
of displacement-block widths before compiling `_class_ties` in uniform order and
passes NumPy operands via local `device_put` so eager `jnp.asarray` cannot inject
rank-local conversion compiles ([memory model](memory-model.md#ws-geometry-memory)).

**Runtime XLA flags** (`PlatformLeg.xla_flag_defaults`, GPU-only; caller wins
flag-by-flag):

| flag | leg | effect |
|---|---|---|
| `--xla_gpu_autotune_level=0` | CUDA, ROCm | cuts cold compile `~13–16%` with steady-state GEMMs unchanged |
| `--xla_gpu_enable_triton_gemm=false` | CUDA | prevents JAX 0.12 at autotune 0 from lowering real `f64` dots to untuned Triton (`3.74 → 19.3 TF/s` cuBLASLt on A100-80GB) |
| `--xla_gpu_disable_async_collectives=ALLCOLLECTIVES` | ROCm | keeps collectives in compute-stream order, preventing RCCL cross-communicator deadlocks |
| `--xla_gpu_enable_nccl_comm_splitting=false` | ROCm | retains cached direct subgroup communicators (prevents 144-GCD ELPA stalls) |
| `--xla_disable_hlo_passes=rematerialization` | all | disables runaway HLO remat; oversized GPU modules refuse at first execution ([memory model](memory-model.md#module-does-not-fit)) |

**Vendor run-time kernels (ROCm).** `runtime.vendor_kernels` manages rocFFT's
persistent store (`lxkit.user_cache_dir("rocfft")`: read-only `ROCFFT_RTC_SYS_CACHE_PATH`
+ per-process SQLite `ROCFFT_RTC_CACHE_PATH` folded at exit) and calls
`rocblas_initialize()` synchronously at startup step 5e to preload Tensile code
objects before step 7b freezes `os.environ` (`GATE env-frozen`).

## 4 Where the time goes

- **Warm runs still trace & lower:** even with 100% persistent-cache hits, each
  driver process traces, lowers, and hashes keys before loading executables —
  keeping compile counts flat matters more than cache tuning. On `4×A100-80GB`,
  the **22-stage** warm `tests/hsuite` finishes in **`162.1 s`** (`2m 42s`,
  including startup, compute, and verification).
- **Cold runs:** XLA backend compilation runs ~66–88 ms/program on GPU; cold
  NVRTC builds cost ~7 s/image when `cubin_store/` is absent (hidden by
  `rtc::PrewarmPool` during WFN/setup).

## 5 Compile threads & compile-count discipline

- **`compile_ahead` / `compile_ahead_once`** (`common.jax_compile_cache`): lowers
  in program order on the calling thread to reserve the agreement slot, then runs
  XLA's GIL-releasing backend compile on `min(8, physical_cores)` worker threads
  (used by tangential W-model setup and streamed response banks).
- **Compile-count discipline** (enforced by `test_compile_hygiene_lint.py` and
  `tests/test_glue{,2,3}_program_counts.py`):
  1. Lazy content-keyed JIT builders — never module-level `jax.jit`, inline
     `jax.jit(lambda ...)(...)`, or loop-local `shard_map`.
  2. Traced dynamic bounds/indices (`device_index`, `device_put_process_local_cached`,
     `v_source.py` dynamic `q0`) instead of static-arg recompiles.
  3. Compacted `lax.fori_loop` over live brackets (`ppm_tau_kernel`, `mpa.sigma`,
     `mpa.sector_sigma`) and extent bucketing (`refine_objective`).
  4. Traced table operands (bounded LRU) instead of multi-MB inline HLO constants
     (`unfold_isdf_operator`, `subtile_stream._window_table`).
  5. Pure-NumPy host paths for tiny scalar reductions (`vcoul.bulk_3d`,
     `response_pencil` up to 256 CUDA / 1024 ROCm).

## 6 Reading a run & refusal gates

| log line / gate | meaning / action |
|---|---|
| `<stage> compile: real R (S s), cache hits H` | rank 0 per driver / SC map (`compile_receipt`); from SC map 2 on, `R > 0` signals an unintended recompile |
| `disk-cache hit`, `NVRTC built` (`lock_wait_ms`, `disk_load_ms`) | rank 0 under `[kconv_mathdx]`, `[kconv_outer]`, `[fourier_plan]` |
| `GATE cross_rank_compile_agreement` | ranks lowered different modules at one request index; fix rank-conditional shape/jit (`LORRAX_JAX_COMPILE_AGREEMENT=0` bisect only) |
| `UnsafeCachePolicy` / `GATE heterogeneous_gpu_targets` | unset `JAX_COMPILATION_CACHE_MAX_SIZE` at `P > 1` / use homogeneous GPUs |
| `GATE xla_rematerialization` | module exceeds card total on GPU ([memory model](memory-model.md#module-does-not-fit)) |
| `GATE compile-agreement` / `jax-compat` | unsupported JAX private surface at `P > 1` ([JAX contract](../installation/index.md#jax)) |
| `distrib_la: HOST CALLBACK` | checked solve traced outside `distrib_la.checked_program` |
