# Environment variables

`LORRAX_*` User-facing runtime variables, machine profiles, and developer switches.
{: .page-summary }

Environment variables describe the machine and runtime setup: where the native libraries are stored, which site profile applies, how much memory a collective may take, where the compile cache is placed, and how strict runtime checks are. Physics and algorithmic choices belong in `lorrax.in` (parsed as TOML; `lorrax.toml` also accepted), where they are validated, echoed, and recorded with the run; set an input key before reaching for an environment variable. What a run resolved is printed in the rank-0 startup report, since several variables are read once before the JAX backend starts.
{: .lead }

Boolean variables follow one consistent syntax: leaving a variable unset or blank keeps the default, `1`, `true`, `yes`, or `on` in any case turns the option on, and `0`, `false`, `no`, or `off` turns it off. Unrecognized tokens default to off with a `*** LORRAX SANITY` warning. For the complete CI-checked variable registry including internal build and launcher switches, see [`docs/reference/env_vars.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/reference/env_vars.md).

## Site, libraries, and caches {: #ffi }

Sealed deployments such as published modules or runtime images configure library paths automatically. See [Installation](installation.md#ffi) for how the native FFI legs work.

### `LORRAX_SITE_PROFILE` {: .kw data-type="env · string" data-default="unset" }
Selects `config/<name>/site.toml` ahead of `NERSC_HOST` and `LMOD_SYSTEM_NAME`.

Configures multi-node transport for both CUDA with NCCL on Perlmutter and ROCm with RCCL on Frontier, along with site paths such as Frontier's `$SCRATCH` fallback. An unknown profile name stops at startup.
{: .kw-details }

### `LORRAX_FFI_SO`, `LORRAX_FFI_ROCM_SO`, `LORRAX_FFI_HOST_SO` {: .kw data-type="env · path" data-default="in-tree build" }
Override paths to the CUDA library `liblorrax_ffi.so`, the ROCm library `liblorrax_ffi_rocm.so`, and the host library `liblorrax_ffi_host.so`.

By default, LORRAX loads `src/ffi/cpp/{build,build_rocm,build_host}/liblorrax_ffi*.so`. On a sealed bundle, pinning either leg requires pinning the exact matching pair from its manifest; partial, mixed, or wrong-ABI overrides stop with an error.
{: .kw-details }

### `LORRAX_FFTW3_SO` {: .kw data-type="env · path" data-default="unset" }
Path to a CPU FFTW3-ABI shared library, tried before the built-in candidate list.

Invalid paths are skipped; if no candidate loads, the first host FFT stops with an error listing every candidate tried.
{: .kw-details }

### `LORRAX_CACHE_ROOT` {: #lorrax_cache_root .kw data-type="env · path" data-default="SCRATCH/.cache/lorrax" }
Root directory for all per-user LORRAX caches, including the JAX compile cache, NVRTC cubin store, verification marker, `CUDA_CACHE_PATH`, and ROCm `comgr`/`rocfft` caches.

Overrides the default `$SCRATCH/.cache/lorrax`, or `${XDG_CACHE_HOME:-~/.cache}/lorrax` when `$SCRATCH` is unset or read-only. Point this to the fastest shared filesystem on compute nodes and rerun `lorrax-postinstall`.
{: .kw-details }

### `ISDF_JAX_CACHE_DIR` {: #isdf_jax_cache_dir .kw data-type="env · path" data-default="LORRAX_CACHE_ROOT/jax_compile/..." }
Overrides the persistent JAX compilation cache directory.

When unset, LORRAX namespaces caches under `$LORRAX_CACHE_ROOT/jax_compile/<jax>_<ffi bundle>_<key schema>/np<P>` with rank-0 pruning. A non-empty path is used as the base with `np<P>` appended and no pruning; a blank string disables the persistent cache.
{: .kw-details }

## Memory and I/O {: #memory }

These variables set machine-dependent memory caps and I/O transports without changing physics beyond floating-point round-off.

### `LORRAX_COLLECTIVE_CHUNK_MB` {: .kw data-type="env · float MiB" data-default="128" }
Maximum payload of one collective operation, in MiB.

Caps $\zeta$-fit collectives, distributed $W$ Dyson builds, rank-0 gathers of $\bk$-partitioned sweeps, and $V_\bq$ $\bG$-panels. Malformed values fall back to `128`, and `<= 0` disables chunking.
{: .kw-details }

### `LORRAX_PPM_FIT_ARENA_GIB` {: .kw data-type="env · float GiB" data-default="unset" }
Caps the byte budget used to size $\bq$-blocks in the GN-PPM fit.

Results remain bit-exact at any block size. If the cap is smaller than a single $\bq$-point, LORRAX warns and runs one $\bq$ at a time.
{: .kw-details }

### `LORRAX_TIER_PIN` {: #lorrax_tier_pin .kw data-type="env · enum" data-default="auto" }
Pins the automatic three-tier residency policy (GPU HBM → host RAM → rank-local scratch disk) without changing physics.

`auto` picks GPU, host RAM, or disk spill from live per-rank headroom ([Running on clusters](clusters.md#workspace-heuristics)). `gpu` keeps arrays Tier-1 GPU-resident whenever they fit HBM (disabling optional host and disk spills unless forced by OOM), while `host` pins Tier-2 host-resident (disabling `QDiskSpill`, `DiskPoleSource`, and disk `ZStore` when host RAM suffices). Unrecognized tokens warn once and fall back to `auto`.
{: .kw-details }

`auto` `gpu` `host`
{: .kw-values }

### `LORRAX_DISK_Q_SPILL` {: #lorrax_disk_q_spill .kw data-type="env · enum" data-default="auto" }
Controls rank-local async POSIX disk spill (`QDiskSpill`) for large $Q \times M$ intermediates ($C_\bq \to B_\bq$ in ISDF and $\chi^0_{\mathrm{static}} \to \chi^0_{\mathrm{probe}}$ in screening).

`auto` activates disk spill only when keeping $Q \times M$ in host RAM would exceed the per-rank host budget (80% of physical node RAM per rank minus live buffers), so GPU- and host-resident jobs pay zero disk I/O. `1` (`true`/`yes`/`on`) forces disk spill on eligible runs, and `0` (`false`/`no`/`off`) keeps those buffers in RAM. Bit-exact versus host RAM.
{: .kw-details }

`auto` `1` `0`
{: .kw-values }

### `LORRAX_DISK_POLES` {: #lorrax_disk_poles .kw data-type="env · enum" data-default="auto" }
Controls whether host-staged GN/HL-PPM screening poles spill to an unlinked rank-local scratch file (`DiskPoleSource`) instead of host RAM (`MemoryPoleSource`).

`auto` activates `DiskPoleSource` whenever keeping fitted poles in host RAM would exceed the per-rank host budget; `1` (`true`/`yes`/`on`) forces disk-backed poles (handy for small-grid parity checks); `0` (`false`/`no`/`off`) forces in-RAM poles. Bit-exact (`0.0 eV`) versus in-RAM poles.
{: .kw-details }

`auto` `1` `0`
{: .kw-values }

### `LORRAX_HOST_HUGEPAGE` {: #lorrax_host_hugepage .kw data-type="env · bool" data-default="1" }
Enables best-effort Linux `madvise(MADV_HUGEPAGE)` transparent-hugepage advice on `>= 64 MiB` host staging buffers (`HostSpill` and `QHostSpill`).

Set to `0`, `false`, `no`, or `off` to disable; unset or any other value keeps it on (no-op on non-Linux hosts). Never changes numerical results.
{: .kw-details }

### Expert chunk, tile, and storage overrides

Automatic memory planners size chunks, band tiles, and wedge-vs-full storage from live per-rank headroom. These former deck keys are environment-only expert knobs—leave them unset in normal production runs:

| Variable | Default | Purpose |
|---|---|---|
| `LORRAX_VQ_G_CHUNK_SIZE` | auto | $\bG$-vector panel width during $V_\bq$ assembly. |
| `LORRAX_LADDER_PROBE_CHUNK` | auto | Probe columns processed per block in BSE ladder screening solves. |
| `LORRAX_CD_KNOT_CHUNK` | auto | Streamed real-axis knot chunk size in contour-deformation $\Sigma$. |
| `LORRAX_CD_BAND_TILE` | auto | Internal $l$-sum band tile in contour-deformation $\Sigma$. |
| `LORRAX_WFN_FI_Q_CHUNK` | auto (coarse $N_k$) | Fine $\bk$-points batched per pass during BSE `kgrid_fine` band interpolation. |
| `LORRAX_RESTART_Q_STORAGE` | auto (`ibz` when valid) | Override $\bq$-storage layout (`ibz` vs `full`) in `tmp/interactions.h5`. |
| `LORRAX_QP_ROTATIONS_K_STORAGE` | auto (`ibz` when valid) | Override $\bk$-storage layout (`ibz` vs `full`) for `/qp_rotations` inside `sigma_mnk.h5`. |

### Wavefunction reads {: #io }

### `LORRAX_WFN_BACKEND` {: .kw data-type="env · enum" data-default="auto" }
Forces how `WFN.h5` is read: `eager` for per-rank `h5py`, or `phdf5` for collective FFI parallel HDF5.

Passing the retired `phdf5_host` value stops with an error, whereas any other unrecognized value falls back to automatic selection, which requires an FFI leg at $P > 1$ unless `eager` is set.
{: .kw-details }

`eager` `phdf5`
{: .kw-values }

## Runtime checks {: #checks }

### `LORRAX_SANITY` {: .kw data-type="env · enum" data-default="warn" }
Controls stage-boundary invariant checks: leaving it unset warns, `strict` stops with an error for CI or regression testing, and `0` or `off` skips the checks without disabling non-finite output guards.

`strict` `off`
{: .kw-values }

### `LORRAX_TRS_CHECK` {: #lorrax_trs_check .kw data-type="env · enum" data-default="1" }
Two-component time-reversal measurement on occupied states before TRS-dependent stages run.

Setting `strict` stops on broken or inconclusive references. Disabling the check with `0`, `false`, `off`, or `no` is not allowed because skipping it would assume time-reversal symmetry ([Required DFT inputs](inputs-from-dft.md#spinors)).
{: .kw-details }

`1` `strict`
{: .kw-values }

### `LORRAX_ALLOW_LEGACY_UNSTAMPED` {: #lorrax_allow_legacy_unstamped .kw data-type="env · bool" data-default="0" }
Opts into reading legacy unstamped `kin_ion.h5` or v1 `isdf_tensors_*.h5` bundles that lack provenance stamps.

Environment twin of the config key `allow_legacy_unstamped_restart`; leave off unless migrating files written before provenance stamping.
{: .kw-details }

## Frontera job template {: #launch }

These variables are read by `config/frontera/templates/gw_dev.sbatch` rather than by Python:

| Variable | Default | Purpose |
|---|---|---|
| `LORRAX_ROOT` | required | Path to the LORRAX checkout (also set by the Perlmutter module). |
| `LORRAX_RUN_DIR` | required | Working directory containing the input deck and DFT files. |
| `LORRAX_INPUT` | `lorrax.in` | Input filename passed to `-i` (accepts TOML `.in`/`.toml` and legacy INI). |

## Developer variables {: #developer }

These switches are intended for profiling, diagnostics, and porting—leave them unset in production runs.

??? note "Developer and profiling variables"

    | Variable | Default | Effect |
    |---|---|---|
    | `LORRAX_CHECKOUT` | unset | Forces a specific checkout as the source root and stops if the imported runtime comes from elsewhere. |
    | <span id="lorrax_debug_print"></span>`LORRAX_DEBUG_PRINT` | `0` | Unified Python and C++ verbosity flag for stage entry and exit, compile cache misses (without enabling `JAX_EXPLAIN_CACHE_MISSES`), memory probes, HDF5 I/O logs, cuSOLVERMp/ELPA profiles, and per-rank GPU/CPU binding. |
    | `LORRAX_STAGE_SYNC` | `0` | Inserts device barriers around timed stages so every `TIMING` row reflects device wall time. |
    | `ISDF_JAX_PROFILE_DIR` / `ISDF_JAX_PROFILE_SECTIONS` | unset / all | Directory and substring filter for `jax.profiler` traces; always filter above $P = 4$ to avoid tracing across collective PHDF5 writes. |
    | `LORRAX_MEMORY_RECEIPTS` / `STRICT` / `TRACE` | unset | Memory calibration (`calibrate`), unpriced-allocation checks (`1`), and per-section JSONL memory traces (`<path>`). |
    | `LORRAX_NMU2_BACKUP` | unset | Setting `report` downgrades missing mesh-backup checks on $O(N_\mu^2)$ matrices to findings during memory audits. |
    | `LORRAX_H5_JOURNAL` | `0` | Per-rank HDF5 call journal (`1` or `on`, or `sync` to fsync each line; other tokens stop with an error). |
    | `LORRAX_REDUCTION_GUARD` | unset | Set to `log` or `raise` to flag unannotated floating-point reductions over more than two ranks. |
    | `LORRAX_CHECK_REPLICA` | `0` | Re-enables cross-rank equality assertions when placing host tables on devices. |
    | `LORRAX_ALLOW_NONFINITE_RESULT` | off | Warns instead of stopping when writing non-finite `kin_ion`, $\Sigma$, $E^{\mathrm{QP}}$, or `eqp` outputs. |
    | <span id="lorrax_rank_policy"></span>`LORRAX_RANK_POLICY` | `refuse` | Setting `warn` or `off` lets an out-of-regime $\zeta$ rank truncation continue for inspection. |
    | `LORRAX_MKLBLAS_THREADS` / `LORRAX_FFT_FFI_THREADS` | `auto` | Thread counts for MKL GEMM and host FFT loops (`auto`, `off` for 1, or a positive integer). |
    | `LORRAX_PHDF5_STRIPE_COUNT` / `STRIPE_SIZE_FS` | `clamp(P,4,128)` / `1–4M` | Lustre stripe count (MPI-IO aggregators) and stripe size in `lfs setstripe -S` syntax, such as `4M`. |
    | `LORRAX_FORCE_DISTRIBUTED_LA` | `0` | Forces 2D distributed linear algebra (`cuSOLVERMp`/ELPA/ScaLAPACK) even on small matrices that would normally take the automatic local route (used by small-fixture multi-rank tests). |
    | `LORRAX_BANDS_GEMM_FFI` | `1` | On CPU meshes, setting `0` falls back from vendor-BLAS batched GEMM to XLA dots (1.6–1.9× slower); ignored on GPU. |
    | `LORRAX_KDFT_OUTER` / `LORRAX_KDFT_KBOX_ARM` | `measured` / auto | ROCm BSE outer-kernel (`measured`/`all`) and k-box arm (`single`/`split`/`split2`/`split3`) benchmark overrides. |
    | `LORRAX_GPU_DEVICE` | unset | Explicit comma-separated device ordinals per local rank for `lorrax` GPU binding. |

## Variables of other software {: #external }

| Variable | LORRAX's handling |
|---|---|
| `JAX_PLATFORMS` | Defaults to `<gpu>,cpu` (`cuda` or `rocm`) unless exported, and selects the matching FFI leg. |
| `JAX_ENABLE_X64` | Forced to `1`; resolving to off stops with an error because FP64 is mandatory. |
| `CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` | The first set variable defines local devices; `lorrax` binds one GPU per rank automatically inside multi-rank steps. |
| `XLA_PYTHON_CLIENT_ALLOCATOR`, `XLA_PYTHON_CLIENT_PREALLOCATE`, `XLA_CLIENT_MEM_FRACTION` | When neither of the first two is exported, LORRAX sets the platform allocator (`cuda_async` on CUDA, `bfc` on ROCm), enables preallocation, and applies the platform `pool_fraction` (~0.876 on MI250X). Exporting either transfers pool control to the caller; invalid combinations stop with an error. |
| `XLA_FLAGS` | Always adds `rematerialization` to `--xla_disable_hlo_passes`. On CUDA it appends `--xla_gpu_autotune_level=0` and `--xla_gpu_enable_triton_gemm=false`, and on ROCm it appends `--xla_gpu_autotune_level=0`, `--xla_gpu_disable_async_collectives=ALLCOLLECTIVES`, and `--xla_gpu_enable_nccl_comm_splitting=false` while defaulting `HSA_NO_SCRATCH_RECLAIM=1`. Any flags you pass take precedence flag by flag. |
| `JAX_COORDINATOR_ADDRESS` | Overrides the coordinator; otherwise defaults to the first host in `SLURM_STEP_NODELIST` on a job- and step-derived port. |
| `JAX_PROCESS_COUNT`, `SLURM_NTASKS`, MPI size vars | The first set variable determines the process count; disagreeing multi-rank launch counts stop with an error. |
| `JAX_CPU_COLLECTIVES_IMPLEMENTATION` | Must be `mpi` for multi-process CPU runs. |
| `JAX_COMPILATION_CACHE_MAX_SIZE` | `0` disables the persistent cache; positive LRU caps are disallowed at $P > 1$. |
| `NCCL_NET`, `NCCL_NET_PLUGIN` | Exporting either keeps the caller's transport, though `NCCL_NET=Socket` is blocked on profiled multi-node runs. Otherwise `site.toml` configures OFI (`AWS Libfabric`, `FI_CXI_*`, `FI_MR_CACHE_MONITOR=kdreg2`) for both CUDA/NCCL and ROCm/RCCL. |
| `SLURM_NETWORK` | Multi-node Perlmutter CUDA steps require `no_vni` before `srun`. |
| `NERSC_HOST`, `LMOD_SYSTEM_NAME` | Auto-select `config/<name>/site.toml` after `LORRAX_SITE_PROFILE`. |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | `lorrax` cuts SMT siblings to one thread per physical core and defaults `OMP_NUM_THREADS` (`cores - 2`) plus `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` unless `OMP_NUM_THREADS` is exported; `OPENBLAS_THREAD_TIMEOUT=1` is set at import. |
| `HDF5_USE_FILE_LOCKING` | Defaults to `BEST_EFFORT` unless exported; Perlmutter's task prolog sets `FALSE`. |
| `MPICH_GPU_SUPPORT_ENABLED` | Set to `0` automatically on Perlmutter/CUDA and CPU runs by `lorrax` (and by the module / `lorrax-env.sh`). |
| `SCRATCH` | Default base for caches when `LORRAX_CACHE_ROOT` is unset. On Frontier it is populated automatically from `$MEMBERWORK/$SLURM_JOB_ACCOUNT`; otherwise it falls back to `${XDG_CACHE_HOME:-~/.cache}/lorrax`. |
