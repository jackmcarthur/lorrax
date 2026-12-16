# Environment variables

Optional `LORRAX_*` runtime overrides for caches, diagnostics, residency debugging, and custom FFI builds.
{: .page-summary }

**No manual environment variables are required for standard runs.** Running `lorrax <subcommand>` automatically configures per-rank GPU binding, physical-core CPU affinity (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), `MPICH_GPU_SUPPORT_ENABLED=0`, `CUDA_CACHE_PATH`, and site NCCL/XLA defaults. On Perlmutter, `module use /global/cfs/cdirs/m4598/jackm/software/modulefiles && module load lorrax/1.0` (or `lorrax-env.sh`) also exports `SLURM_NETWORK=no_vni` before multi-node `srun`.

Physics choices, tolerances, and GPU memory caps (`[expert] memory_per_device_gb`) belong in `lorrax.in`, where they are validated and recorded in provenance. Leave XLA pool variables (`XLA_PYTHON_CLIENT_*`, `XLA_CLIENT_MEM_FRACTION`) unset so LORRAX manages GPU memory. Booleans accept `1`/`true`/`yes`/`on` and `0`/`false`/`no`/`off` (case-insensitive); unset keeps the default.

## Optional overrides {: #memory }

| Variable | Default | Purpose |
|---|---|---|
| <span id="lorrax_cache_root"></span>`LORRAX_CACHE_ROOT` | `$SCRATCH/.cache/lorrax` | Root directory for JAX compile caches, NVRTC cubin stores, and `CUDA_CACHE_PATH`; point to your fastest compute filesystem. |
| <span id="isdf_jax_cache_dir"></span>`ISDF_JAX_CACHE_DIR` | `$LORRAX_CACHE_ROOT/jax_compile/...` | Override the persistent JAX compile-cache base (`np<P>` appended); set empty (`""`) to disable persistent caching. |
| <span id="lorrax_debug_print"></span>`LORRAX_DEBUG_PRINT` | `0` | Unified Python and C++ verbosity flag: prints stage entry/exit traces, compile cache misses, memory probes, PHDF5/solver timings, and full tracebacks. |
| `LORRAX_SANITY` | `warn` | Stage-boundary invariant checks: `warn` (default), `strict` (abort on violation for CI/regression tests), or `off` (skip checks while keeping non-finite guards). |
| <span id="lorrax_trs_check"></span>`LORRAX_TRS_CHECK` | `1` | Time-reversal symmetry check on two-component occupied states; set `strict` to stop on broken or inconclusive TRS (cannot be disabled). |
| <span id="lorrax_tier_pin"></span>`LORRAX_TIER_PIN` | `auto` | Pin automatic three-tier residency (`auto`, `gpu`, or `host`) for debugging without changing physics ([Running on clusters](clusters.md#workspace-heuristics)). |
| <span id="lorrax_disk_q_spill"></span>`LORRAX_DISK_Q_SPILL`, <span id="lorrax_disk_poles"></span>`LORRAX_DISK_POLES` | `auto` | Force (`1`) or disable (`0`) rank-local scratch disk spill for $Q \times M$ intermediates or PPM screening poles (bit-exact vs. host RAM). |
| `LORRAX_COLLECTIVE_CHUNK_MB` | `128` | Maximum payload per collective call in MiB (`<= 0` disables chunking). |
| `LORRAX_WFN_BACKEND` | `auto` | Force `WFN.h5` reader backend: `phdf5` (collective FFI parallel HDF5) or `eager` (per-rank `h5py`). |
| <span id="ffi"></span>`LORRAX_FFI_SO`, `LORRAX_FFI_ROCM_SO`, `LORRAX_FFI_HOST_SO` | in-tree build | Override native CUDA, ROCm, or host FFI library paths ([Installation](installation.md#ffi)); sealed bundles require matching legs from one manifest. |
| `LORRAX_SITE_PROFILE` | auto (`NERSC_HOST` / `LMOD_SYSTEM_NAME`) | Select `config/<name>/site.toml` explicitly for cluster NCCL/RCCL transport defaults. |

Low-level chunk, tile, and storage overrides (`LORRAX_VQ_G_CHUNK_SIZE`, `LORRAX_LADDER_PROBE_CHUNK`, `LORRAX_CD_KNOT_CHUNK`, `LORRAX_CD_BAND_TILE`, `LORRAX_WFN_FI_Q_CHUNK`, `LORRAX_RESTART_Q_STORAGE`, `LORRAX_QP_ROTATIONS_K_STORAGE`) stay automatic unless tuned. For the full CI-checked registry of internal switches, see [`docs/reference/env_vars.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/reference/env_vars.md).
