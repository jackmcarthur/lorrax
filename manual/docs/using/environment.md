# Environment variables

`LORRAX_*` User-facing runtime variables, machine profiles, and developer switches.
{: .page-summary }

Environment variables control machine capability — library paths, site profiles, caches, collective chunking, and strictness. Physics and algorithmic choices belong in `lorrax.toml`, where they are validated and recorded with the run. Resolved environment values are echoed in the rank-0 startup report.
{: .lead }

Boolean variables follow `env_bool`: unset/blank uses the default; `1`/`true`/`yes`/`on` (any case) turns the option on; `0`/`false`/`no`/`off` turns it off; unrecognized tokens default to off with a `*** LORRAX SANITY` warning. For the complete CI-checked variable registry (including build/script internals), see [`docs/reference/env_vars.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/reference/env_vars.md).

## Site, libraries, and caches {: #ffi }

Sealed deployments (published modules or runtime images) configure library paths automatically. See [Installation](installation.md#ffi) for how the native FFI legs work.

### `LORRAX_SITE_PROFILE` {: .kw data-type="env · string" data-default="unset" }
Selects `config/<name>/site.toml` ahead of `NERSC_HOST` and `LMOD_SYSTEM_NAME`.

Configures multi-node transport for both CUDA (NCCL, Perlmutter) and ROCm (RCCL, Frontier), plus site paths such as Frontier's `$SCRATCH` fallback. An unknown profile name stops at startup.
{: .kw-details }

### `LORRAX_FFI_SO`, `LORRAX_FFI_ROCM_SO`, `LORRAX_FFI_HOST_SO` {: .kw data-type="env · path" data-default="in-tree build" }
Override paths to `liblorrax_ffi.so` (CUDA), `liblorrax_ffi_rocm.so` (ROCm), and `liblorrax_ffi_host.so` (host).

Default to `src/ffi/cpp/{build,build_rocm,build_host}/liblorrax_ffi*.so`. On a sealed bundle, pinning either leg requires pinning the exact matching pair from its manifest; partial, mixed, or wrong-ABI overrides stop with an error.
{: .kw-details }

### `LORRAX_FFTW3_SO` {: .kw data-type="env · path" data-default="unset" }
Path to a CPU FFTW3-ABI shared library, tried before the built-in candidate list.

Invalid paths are skipped; if no candidate loads, the first host FFT stops with an error listing all candidates tried.
{: .kw-details }

### `LORRAX_CACHE_ROOT` {: #lorrax_cache_root .kw data-type="env · path" data-default="SCRATCH/.cache/lorrax" }
Root directory for all per-user LORRAX caches (JAX compile cache, NVRTC cubin store, self-check marker, `CUDA_CACHE_PATH`, and ROCm `comgr`/`rocfft` caches).

Overrides the default `$SCRATCH/.cache/lorrax` (or `${XDG_CACHE_HOME:-~/.cache}/lorrax` when `$SCRATCH` is unset or read-only). Point this to the fastest shared filesystem on compute nodes and rerun `lorrax-postinstall`.
{: .kw-details }

### `ISDF_JAX_CACHE_DIR` {: #isdf_jax_cache_dir .kw data-type="env · path" data-default="LORRAX_CACHE_ROOT/jax_compile/..." }
Overrides the persistent JAX compilation cache directory.

When unset, LORRAX namespaces under `$LORRAX_CACHE_ROOT/jax_compile/<jax>_<ffi bundle>_<key schema>/np<P>` with rank-0 pruning. A non-empty path is used as the base (`np<P>` appended, not pruned); a blank string disables the persistent cache.
{: .kw-details }

## Memory {: #memory }

Machine-dependent memory caps (never change physics beyond floating-point round-off).

### `LORRAX_COLLECTIVE_CHUNK_MB` {: .kw data-type="env · float MiB" data-default="128" }
Maximum payload of one collective operation (in MiB).

Caps $\zeta$-fit collectives, distributed $W$ Dyson builds, rank-0 gathers of $\bk$-partitioned sweeps, and $V_\bq$ $\bG$-panels. Malformed values fall back to `128`; `<= 0` disables chunking.
{: .kw-details }

### `LORRAX_PPM_FIT_ARENA_GIB` {: .kw data-type="env · float GiB" data-default="unset" }
Caps the byte budget used to size $\bq$-blocks in the GN-PPM fit (bit-exact at any block size; warns and runs one $\bq$ if smaller than one $\bq$).

## Wavefunction reads {: #io }

### `LORRAX_WFN_BACKEND` {: .kw data-type="env · enum" data-default="auto" }
Forces how `WFN.h5` is read: `eager` (per-rank `h5py`) or `phdf5` (collective FFI parallel HDF5).

`phdf5_host` stops with an error; any other value uses automatic selection (which requires an FFI leg at $P > 1$, unless `eager` is set).
{: .kw-details }

`eager` `phdf5`
{: .kw-values }

## Checks {: #checks }

### `LORRAX_SANITY` {: .kw data-type="env · enum" data-default="warn" }
Controls stage-boundary invariant checks: unset warns, `strict` stops with an error (CI/regression), `0`/`off` skips them. Does not disable non-finite output checks.

`strict` `off`
{: .kw-values }

### `LORRAX_TRS_CHECK` {: #lorrax_trs_check .kw data-type="env · enum" data-default="1" }
Two-component time-reversal measurement on occupied states before TRS-dependent stages run.

`strict` stops on broken or inconclusive references. Setting `0`/`false`/`off`/`no` is disallowed because skipping the check would assume time reversal ([Required DFT inputs](inputs-from-dft.md#spinors)).
{: .kw-details }

`1` `strict`
{: .kw-values }

## Frontera job template {: #launch }

Read by `config/frontera/templates/gw_dev.sbatch` (not Python):

- **`LORRAX_ROOT`** *(required on Frontera; also set by the Perlmutter module)*: checkout path.
- **`LORRAX_RUN_DIR`** *(required)*: working directory containing the input deck.
- **`LORRAX_INPUT`** *(default `gw.in`)*: input filename passed to `-i` (accepts `lorrax.toml`).

## Developer variables {: #developer }

For profiling, diagnostics, and porting only — leave unset in production.

??? note "Developer and profiling variables"

    | Variable | Default | Effect |
    |---|---|---|
    | `LORRAX_CHECKOUT` | unset | Forces a specific checkout as the source root; stops if the imported runtime comes from elsewhere. |
    | <span id="lorrax_debug_print"></span>`LORRAX_DEBUG_PRINT` | `0` | Unified Python/C++ verbosity flag: timing-section entry/exit, persistent cache-miss logs (does **not** enable `JAX_EXPLAIN_CACHE_MISSES`), memory probes, HDF5/slab-I/O logs, cuSOLVERMp/ELPA profiles, and `select_gpu.sh` binding. |
    | `LORRAX_STAGE_SYNC` | `0` | Inserts device barriers around timed stages so every `TIMING` row reflects device wall time. |
    | `ISDF_JAX_PROFILE_DIR` / `ISDF_JAX_PROFILE_SECTIONS` | unset / all | Directory and substring filter for `jax.profiler` traces (always filter above $P = 4$ to avoid tracing across collective PHDF5 writes). |
    | `LORRAX_MEMORY_RECEIPTS` / `STRICT` / `TRACE` | unset | Memory calibration (`calibrate`), unpriced-allocation checks (`1`), and per-section JSONL live-array traces (`<path>`). |
    | `LORRAX_NMU2_BACKUP` | unset | `report` downgrades missing mesh-backup checks on $O(N_\mu^2)$ matrices to findings for memory audits. |
    | `LORRAX_H5_JOURNAL` | `0` | Per-rank HDF5 call journal (`1`/`on`, or `sync` to fsync each line; other tokens stop with an error). |
    | `LORRAX_REDUCTION_GUARD` | unset | `log` or `raise` on unannotated floating-point `psum`/`psum_scatter`/`pmean` over $> 2$ ranks. |
    | `LORRAX_CHECK_REPLICA` | `0` | Re-enables cross-rank equality all-gather assertions when placing host tables on devices. |
    | `LORRAX_ALLOW_NONFINITE_RESULT` | off | Warns instead of stopping when writing non-finite `kin_ion`, $\Sigma$, $E^{\mathrm{QP}}$, or `eqp` outputs. |
    | <span id="lorrax_rank_policy"></span>`LORRAX_RANK_POLICY` | `refuse` | `warn` or `off` lets an out-of-regime $\zeta$ rank truncation continue for inspection. |
    | `LORRAX_MKLBLAS_THREADS` / `LORRAX_FFT_FFI_THREADS` | `auto` | Thread counts for MKL GEMM and host FFT loops (`auto`, `off` = 1, or positive integer). |
    | `LORRAX_PHDF5_STRIPE_COUNT` / `STRIPE_SIZE_FS` | `clamp(P,4,128)` / `1–4M` | Lustre stripe count (MPI-IO aggregators) and size (`lfs setstripe -S` syntax, e.g. `4M`). |
    | `LORRAX_BANDS_GEMM_FFI` | `1` | On CPU meshes, `0` falls back from vendor-BLAS batched GEMM to XLA dots (1.6–1.9× slower; ignored on GPU). |
    | `LORRAX_BSE_FACTORIZED_EXCHANGE` | auto (`> 2` GiB/rank) | `1`/`0` forces factorized vs hoisted TDA BSE exchange pair amplitudes. |
    | `LORRAX_KDFT_OUTER` / `LORRAX_KDFT_KBOX_ARM` | `measured` / auto | ROCm BSE outer-kernel (`measured`/`all`) and k-box arm (`single`/`split`/`split2`/`split3`) benchmark overrides. |
    | `LORRAX_GPU_DEVICE` | unset | Explicit comma-separated device ordinals per local rank for `select_gpu.sh`. |

## Variables of other software {: #external }

| Variable | LORRAX's handling |
|---|---|
| `JAX_PLATFORMS` | Defaults to `<gpu>,cpu` (`cuda` or `rocm`) unless exported; also selects the FFI leg. |
| `JAX_ENABLE_X64` | Forced to `1`; resolving to off stops with an error (FP64 is mandatory). |
| `CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` | First set variable defines local devices; `select_gpu.sh` sets `CUDA_VISIBLE_DEVICES` per rank. |
| `XLA_PYTHON_CLIENT_ALLOCATOR`, `XLA_PYTHON_CLIENT_PREALLOCATE`, `XLA_CLIENT_MEM_FRACTION` | If neither of the first two is exported, LORRAX sets the leg's allocator (**CUDA:** `cuda_async`; **ROCm:** `bfc`), preallocation on, and the leg's `pool_fraction` (~0.876 on MI250X). Exporting either transfers pool control to the caller; invalid combinations stop with an error. |
| `XLA_FLAGS` | Always merges `rematerialization` into `--xla_disable_hlo_passes`. Appends `--xla_gpu_autotune_level=0` and `--xla_gpu_enable_triton_gemm=false` on CUDA; appends `--xla_gpu_autotune_level=0`, `--xla_gpu_disable_async_collectives=ALLCOLLECTIVES`, and `--xla_gpu_enable_nccl_comm_splitting=false` on ROCm (which also defaults `HSA_NO_SCRATCH_RECLAIM=1`). Caller flags win flag by flag. |
| `JAX_COORDINATOR_ADDRESS` | Overrides the coordinator (defaults to the first host in `SLURM_STEP_NODELIST` on a job/step-derived port). |
| `JAX_PROCESS_COUNT`, `SLURM_NTASKS`, MPI size vars | First set determines process count; disagreeing multi-rank launch counts stop with an error. |
| `JAX_CPU_COLLECTIVES_IMPLEMENTATION` | Must be `mpi` for multi-process CPU runs. |
| `JAX_COMPILATION_CACHE_MAX_SIZE` | `0` disables the persistent cache; positive LRU caps are disallowed at $P > 1$. |
| `NCCL_NET`, `NCCL_NET_PLUGIN` | Exporting either keeps the caller's transport (`NCCL_NET=Socket` is blocked on profiled multi-node runs). Otherwise `site.toml` configures OFI (`AWS Libfabric`, `FI_CXI_*`, `FI_MR_CACHE_MONITOR=kdreg2`) for both CUDA/NCCL and ROCm/RCCL. |
| `SLURM_NETWORK` | Multi-node Perlmutter CUDA steps require `no_vni` before `srun`. |
| `NERSC_HOST`, `LMOD_SYSTEM_NAME` | Auto-select `config/<name>/site.toml` after `LORRAX_SITE_PROFILE`. |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | Reported with oversubscription warnings, never set by Python (`select_gpu.sh` sets defaults unless exported; Python sets `OPENBLAS_THREAD_TIMEOUT=1` at import). |
| `HDF5_USE_FILE_LOCKING` | Defaults to `BEST_EFFORT` unless exported (Perlmutter task prolog sets `FALSE`). |
| `MPICH_GPU_SUPPORT_ENABLED` | Must be `0` on Perlmutter (set by `gpu_env.sh` and the module, not Python). |
| `SCRATCH` | Default base for caches when `LORRAX_CACHE_ROOT` is unset (auto-populated from `$MEMBERWORK/$SLURM_JOB_ACCOUNT` on Frontier; falls back to `${XDG_CACHE_HOME:-~/.cache}/lorrax`). |
