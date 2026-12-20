# Start-up, environment and caches {#top}

This page owns start-up order, the step-7b environment freeze, ROCm preload and
communicator policy, concurrent on-disk caches, the FFI source key, and CPU
malloc arenas. XLA compilation lives in [Compilation](compilation.md#3-xla-programs)
and env variables in [the registry](../reference/env_vars.md).

## 1. Startup order (`runtime.initialize_communicator_stack`) {#startup-order}

Every driver calls `runtime.initialize_communicator_stack()` once before
importing `jax` (`src/runtime/__init__.py`). The order is load-bearing:

| step | owner | what it guarantees |
|---|---|---|
| `0`, `0a` | `install_failfast_excepthook`, `ensure_source_closure` | uncaught error exits rc=1 immediately; stdlib source/package closure seal |
| `1–5` | `runtime.bootstrap` | OpenBLAS spin guard, `set_default_env`, `jax.distributed.initialize`, first `jax.devices()`, failfast + ordered exit, `matmul` precision=`highest`, `jax_disallow_mesh_context_manager=True` |
| `5b–5d` | `jax_support.enforce`, placement/MPI checks, `install_compile_agreement` | refuses unsupported JAX, sub-`MPI_THREAD_MULTIPLE` CPU MPI, multi-GPU/rank or mixed GPUs (via host KV store), and installs compile agreement |
| `5e` | `_open_device_leg_before_collectives` | opens device FFI leg & verifies closure before NCCL/RCCL opens network plugins; on ROCm runs synchronous `rocblas_initialize()` |
| `6` | `ensure_jax_compile_cache` | arms persistent compile cache before mesh warmup and FFI probes (single-node short-circuits writer election to rank 0) |
| `7` | `common.collectives.prepare_mesh` | builds square `('x','y')` mesh, warms CPU cliques and GPU channels (`nccl_warmup`: 6 ops in 1 fused `jit(shard_map)`) |
| `7a` | `_enforce_required_ffi` | verifies FFI targets/probes (riding step-6 cache); launches non-blocking `stage_nvrtc_headers()` for `gw.*`/`bse.*`; ready stamps skip warm probes |
| `7b` | `vendor_kernels` + `env_guard` | arms rocFFT persistent store, sets `OPENBLAS_NUM_THREADS`, then **freezes `os.environ` additions** (§2) |
| `8–8a` | `collect_startup_facts`, `enforce_x64` | builds lazy startup facts and re-verifies `x64 = True` |

`common`, `file_io`, `vcoul`, `minimax`, and `zeta_loader` use PEP 562
`__getattr__` lazy exports. Startup metadata gathers route over the host KV
store ([host–device sync §3](host_device_sync.md#stage-sync)).

## 2. Step-7b environment freeze & ROCm runtime rules {#env-freeze}

All LORRAX writes to `os.environ` happen before `freeze_process_environment()`
at step 7b. After step 7b, adding a key from `src/` or `services/*/src` refuses
with `GATE env-frozen` (third-party additions warn once; overwrites, unsets, and
reads pass). Reason: glibc `getenv` is lock-free and `setenv` of a new key
reallocates `environ`, racing native HSA, MPI-IO, HDF5, and XLA threads.
Pass runtime state in-process, never via env vars.

### ROCm code-object preload {#rocm-preload}

ROCm calls synchronous `rocblas_initialize(void)` on the main thread at step 5e
inside the attested provider scope (restoring the caller's HIP device),
replacing legacy async GEMM warm-ups. CPU and CUDA have no preload. Preload
residency sits outside XLA buffers ([memory model](memory-model.md#budget)); the
step-7b env freeze still applies because native threads continue calling `getenv`.

### Stable ROCm communicator ownership {#rocm-communicators}

The ROCm leg defaults `--xla_gpu_enable_nccl_comm_splitting=false` before the
first communicator is acquired so XLA retains warmed direct subgroup
communicators instead of splitting parents (preventing multi-node post-ELPA
exchange stalls; see [Compilation](compilation.md#3-xla-programs)).

## 3. Shared caches & atomic writes {#caches}

Shared caches publish atomically via `lxkit.cache.atomic_write_bytes(path, data)`
(`O_EXCL` + `fsync` + `os.replace`) with full content keys and validated reads:

| cache | content key | read validation & publication |
|---|---|---|
| NVRTC / hipRTC images (`common/rtc_build.cc`) | FNV over source, headers, options, toolchain, RTC version (`ffi-<12 hex>`) | magic + key + hash (refused = unlink + rebuild); unique tmp + rename |
| kconv / kdft ready stamps (`ffi.fft`) | arch, wheel/header SHA, RTC version, FFI `.so` SHA | JSON schema + full key match; `atomic_write_bytes` |
| node-local native SHA-256 (`/tmp/lorrax-<uid>/native_sha256_v1.json`) | `(realpath, st_dev, st_ino, st_size, mtime_ns, ctime_ns)` + 50 ms racy-stat guard | `0o700` dir, uid check, 64-hex schema; `flock` + tmp + `os.replace` |
| `wfn_trs` stamps (`symmetry_maps`) | WFN identity, source digest, algo version, `nocc`, tol | SHA-256 + type/range check; `atomic_write_bytes` |
| rocFFT store (`rocfft/ffi-<12 hex>`) | native closure identity + rocFFT key | copy + merge + `fsync` + `os.replace` |
| JAX compile cache | jax/jaxlib + location-free native closure + `_KEY_SCHEMA` | rank 0 (shared) / local rank 0 (`/tmp`); atomic `.trash` prune |

## 4. FFI source key & CPU malloc arenas {#ffi-source-key}

The FFI loader checks each leg's ABI integer (`lorrax_ffi_{host,cuda,rocm}_abi_version`),
which cannot catch same-ABI source edits. Site build recipes therefore pair each
checkout with its FFI libraries using a **source key**:
1. **Key:** 16-hex SHA-1 over tracked, staged/unstaged, and untracked files in
   `src/ffi/cpp` and `config/<site>` plus the venv's jax/jaxlib dist-info names.
2. **Stamp & closure:** write `.lx_srckey` and `<leg>.closure.json` beside the
   `.so` ([dependency closure](../installation/ffi-build.md#closure)), verifying
   sources did not change mid-build.
3. **Resolve:** export `LORRAX_FFI_SO` / `LORRAX_FFI_ROCM_SO` / `LORRAX_FFI_HOST_SO`
   only when `.lx_srckey` matches **and** `python -m lxkit.closure verify <leg.so>`
   passes; keep build locks/logs outside the worktree; exit 126 on no match.
   Manual overrides win and still enforce closure at startup.

**CPU malloc arenas:** Before creating JAX/MPI workers on glibc CPU legs,
`runtime.blas_env.tune_cpu_malloc_arenas()` calls `mallopt(M_ARENA_MAX, 2)` to
bound allocator fragmentation across XLA/OpenMP/callback threads without capping
compute threads or writing env vars. Explicit `MALLOC_ARENA_MAX` or
`GLIBC_TUNABLES` overrides it; `LORRAX_MALLOC_TUNE=0` disables it.
