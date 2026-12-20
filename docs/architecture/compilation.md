# Compilation: code kinds, caches & cardinality discipline {#top}

A LORRAX run executes three kinds of compiled code, each built on cache miss.
Environment knobs are owned by [the registry](../reference/env_vars.md#2e-compile-cache).

## 1. The three kinds {#three-kinds}

| kind | built by | key (what forces a rebuild) | cache / store | cold cost |
|---|---|---|---|---|
| native kernels | `nvcc`/`hipcc` + host compiler at install | sealed FFI bundle | FFI `.so` bundle | none on target arch; else driver PTX JIT |
| NVRTC / hipRTC images | `rtc::build` inside FFI on first use | source, headers, options, toolchain, arch (§2); never $N_\mu$ or $P$ | `kconv_mathdx/images`, seeded from `cubin_store/` | `~7 s` each (hidden by `PrewarmPool`) |
| XLA programs | JAX / XLA per process | function, avals, shardings, static args, trace context (§3) | process memory + persistent cache (`np{P}`) | `~66–88 ms`/program |

## 2. Native kernels and NVRTC images {#2-native-kernels-and-nvrtc-images}

Native kernels target the architectures in [Building the FFI libraries](../installation/ffi-build.md#with-cmake-directly)
(other archs driver-JIT PTX into `CUDA_CACHE_PATH`). One service
(`src/ffi/cpp/common/rtc_build.{h,cc}`) builds all runtime kernels (k-conv, BSE
outer, Fourier pair; `hipRTC` `.hsaco` on ROCm), passing
`-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` and logging `lock_wait_ms` separately
from `disk_load_ms`.

- **Keys & framing:** FNV-1a over embedded source, headers, and options;
  toolchain version headers + wheel dist-info + `libnvrtc`/`libhiprtc` name/size
  (never install directory, never $N_\mu$ or $P$); kernel constants
  ([k-convolution (build & cache)](kconv.md#build-and-cache)). Images carry `LRXKCONV1`
  framing + payload hash, write via atomic rename, and seed from read-only
  `cubin_store/` (`ffi.fft.seed_cubin_cache`).
- **Prewarm & staging:** `rtc::PrewarmPool` (4 workers/rank + `urgent` queue)
  overlaps cold builds with WFN/setup; startup step 7a runs non-blocking
  `ffi.fft.stage_nvrtc_headers()` into `/tmp/lorrax-<user>/nvrtc-include/<key>`;
  content-keyed ready stamps skip warm probes; unsupported archs fall back via
  `GATE mathdx-probe` ([k-convolution (refusals)](kconv.md#refusals)). `cubin_dir` and
  `mathdx_root` enter HLO and therefore JAX persistent keys.

## 3. XLA programs, persistent cache & flags {#3-xla-programs}

In-process key: `(jit_obj, avals, shardings, static_args, trace_context)`. The
runtime enables `jax_disallow_mesh_context_manager` so `with mesh:` cannot
mutate trace context. `ensure_jax_compile_cache()` arms at startup step 6 —
before `nccl_warmup()` and FFI probes — so startup JITs hit disk on warm runs.

- **Cache & writers:** `$SCRATCH/.cache/lorrax/jax_compile/<namespace>/np{P}`
  (override: `ISDF_JAX_CACHE_DIR`), keyed by jax, jaxlib, FFI closure identity
  (memoized `_ffi_identity`), and `_KEY_SCHEMA` (never git commit). Rank 0
  writes on shared caches; local rank 0 writes on node-local `/tmp`. Default
  cache prunes entries unused > 7 d (or LRU past 2 GiB / 200k files). Real cold
  compiles trim glibc arenas via `malloc_trim(0)` (`128 MiB` hysteresis,
  `LORRAX_MALLOC_TUNE`). Checked dense solves remain callback-free via
  `distrib_la.checked_program`.
- **Cross-rank compile agreement:** At `P > 1`, every request publishes its
  canonicalized MLIR SHA-256 under sequential `_requested` index; on real
  compiles ranks compare against rank 0 and refuse (`GATE cross_rank_compile_agreement`)
  before compiling instead of hanging in the next collective.
- <a id="rank-local-geometry"></a>**Rank-local geometry:** `common.ws_images.pair_ws_local_codes`
  agrees the union of displacement widths before compiling `_class_ties` in
  uniform order ([memory model](memory-model.md#ws-geometry-memory)).
- **ROCm vendor kernels:** `runtime.vendor_kernels` manages rocFFT's persistent
  store (`lxkit.user_cache_dir("rocfft")`) and calls `rocblas_initialize()` at
  step 5e before step 7b freezes `os.environ`.

| runtime XLA flag (`PlatformLeg.xla_flag_defaults`, caller wins) | leg | effect |
|---|---|---|
| `--xla_gpu_autotune_level=0` | CUDA, ROCm | cuts cold compile ~13–16% with unchanged GEMMs |
| `--xla_gpu_enable_triton_gemm=false` | CUDA | prevents untuned Triton lowering on real `f64` dots |
| `--xla_gpu_disable_async_collectives=ALLCOLLECTIVES` | ROCm | avoids RCCL cross-communicator deadlocks |
| `--xla_gpu_enable_nccl_comm_splitting=false` | ROCm | retains direct subgroup communicators |
| `--xla_disable_hlo_passes=rematerialization` | all | disables runaway remat ([memory model](memory-model.md#module-does-not-fit)) |

## 4. Compile cardinality discipline {#4-where-the-time-goes}

Keep total compiled executables small (guarded by `tools/lint/test_compile_hygiene_lint.py`)
via five LORRAX APIs:

1. **`runtime.padding.PaddedAxis` / `ladder_extent`:** align extents onto bounded shape ladders.
2. **`common.device_index.device_index` / `device_put_process_local_cached`:** pass dynamic bounds, offsets, and active counts as traced operands (e.g. `v_source.py` `q0`, `mpa.sigma` active prefix, `lax.fori_loop` brackets).
3. **`DeviceLoadTables`:** pass unfold/CCT/kconv tables as placed array operands rather than inline HLO literals.
4. **`lxkit.memory.room_cap_bytes` / `runtime.tiles.static_cap_bytes`:** feed quantized or static caps into planners — never raw `memory.room()`.
5. **`common.jax_compile_cache.compile_ahead_once`:** use lazy content-keyed builders (zero inline uncached `jit`/`shard_map`) and batch cold setup compiles across `min(8, physical_cores)` workers.

**Receipts & gates:** rank 0 logs `<stage> compile: real R (S s), cache hits H`
(`R > 0` from SC map 2 onward flags an unintended recompile). Key refusals:
`GATE cross_rank_compile_agreement`, `UnsafeCachePolicy` (unset
`JAX_COMPILATION_CACHE_MAX_SIZE` at `P > 1`), `GATE heterogeneous_gpu_targets`,
`GATE xla_rematerialization`, `GATE compile-agreement`
([JAX contract](../installation/index.md#jax)), and `distrib_la: HOST CALLBACK`.
