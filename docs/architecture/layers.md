# The three levels

*Companion to the [codebase map](../codebase.md) (where modules live). This page specifies **what each module is
allowed to know**, enforced by `tools/lint/test_layering.py`.*

| | Level | May know about | May not know about |
|---|---|---|---|
| **L1** | **Physics** | bands, $q$-points, $\zeta$, $\Sigma$, symmetry, decks, file formats | — |
| **L2** | **Numerical routines** | matrices, quadrature, residuals, convergence | anything physical |
| **L3** | **Substrate** | devices, meshes, processes, native libraries, files | anything mathematical |

**Imports run downhill only: L1 → L2 → L3** ([§6](#6-the-gate)). Unlisted `src/` modules default to L1 so new
code must argue its way down. The gate scans `src/` and every `services/*/src/`. `lxkit` and `distrib_la` are L3
packages (`lxkit.deck_doctor` is L1); `wfn_loader`, `zeta_loader`, `symmetry_maps`, `vcoul`, and `minimax`
default to L1. Rule 6 governs cross-unit edges: `src/` imports a service strictly through its top-level package.

## 1. L1 — physics

- **Drivers:** `gw/{gw_jax,kin_ion_io,downfold_cli,eqp_bgw}.py`, `bse/{bse_jax,exciton_bands,bse_gmres,bse_w_exact}.py`,
  `bandstructure/htransform.py`, `centroid/kmeans_cli.py`,
  `psp/{run_nscf,run_dense_h,run_sternheimer,get_dipole_mtxels,get_onebody_mtxels,orbital_magnetization}.py`,
  `tdagw/tdgw_jax.py`, `postprocess/rotate_wfn_to_qp.py`.
- **Physics kernels:** `gw/`, `bse/`, `psp/`, `isdf/`, `bandstructure/`, `tdagw/`, most of `centroid/`, format
  readers/writers in `file_io/`, and physics modules in `common/`.
- **Driver plumbing ratchet (rule 1):** drivers import no `jax.sharding`, `shard_map`, `multihost_utils`,
  `mesh_utils`, or `jax._src` (module-level or lazy); see `_DRIVER_PLUMBING_BUDGET` in
  `tools/lint/test_layering.py` for exact per-driver ratchets.
  Exceeding or coming under budget without lowering the table fails the gate.
- **L1 library env reads (rule 2b):** `_L1_LIBRARY_ENV_READS` is empty — no L1 library reads `os.environ`.

## 2. L2 — numerical routines

`solvers/`, `mixing/`, `common/{rank_criterion,spectral_closure,pivoted_cholesky}.py`, and
`centroid/{kmeans_isdf,face_grid,face_gram,face_split,face_projection}.py`.

**L2 test:** could this module be lifted into another physics code unchanged? Two enforced rules follow: **no
`os.environ` reads** (rule 2; dials pass as parameters or typed `Gate` objects) and **no L1 imports** (rule 3;
one exception `R2` in [§5](#5-the-sanctioned-exceptions)).

## 3. L3 — substrate

- **Bootstrap & runtime:** `runtime` and `runtime.*` (`run_session.RunSession`, `initialize_communicator_stack`,
  `aot_memory`, `padding`, `tiles`, `xla_memory`, `jax_support`, `source_closure`, `renames`, `network_env`,
  `env_flags`, `env_guard`, `blas_env`, `launch_env`, `ordered_exit`, `vendor_kernels`), `common/grouped_layout.py`.
- **Distribution & movement:** `common/{collectives,host_spill,q_store,stage_plan}.py`, `centroid/distribution.py`,
  `common/{contract_bands,staged_reshard,sharding_fit}.py`.
- **FFTs & NUFFT:** `common/{fft_helpers,fourier_plan,sphere_fft}.py`, `centroid/es_nufft.py`, `ffi.fft`
  ([kconv](kconv.md#router)).
- **JAX glue, native libs & transport:** `common/{jax_compile_cache,jax_profile,timing,progress,log,gpu_utils,async_io,sanity}.py`;
  packages `ffi`, `lxkit`, `distrib_la`; transport modules
  `file_io/{slab_io,_slab_io_*,_rank_local_scratch,_disk_spill,_collective_io_guard,commit_state,paths,hdf5_owner,h5_journal,io_timing}.py`.
- **JAX window & vendor boundary:** JAX 0.12 series on every leg (`0.9.1` also accepted on ROCm; enforced by
  `runtime.jax_support.SUPPORTED_WINDOWS`). All `jax._src.*` hooks and CUDA/ROCm quirks stay sealed behind
  `lxkit`, `distrib_la`, `ffi`, and `common.jax_compile_cache`; `shard_map` is `jax.shard_map` and loop-carry
  marking is `lxkit.mark_varying`.

## 4. Contested assignments

- `common/{contract_bands,staged_reshard}.py` are **L3** (pure machine/layout/GEMM movement).
- `common/pivoted_cholesky.py` is the single **L2** owner for pivoted Cholesky (`centroid/{sketch_select,candidates}.py` are L1).
- `solvers/sternheimer_solve.py` stays **L2** with its upward edge (`R2`) named rather than hiding its CG core in L1.
- `file_io/` splits by vocabulary: transport (`SlabIO`, scratch, locking, commit state) is **L3**; BGW/QE format
  readers are **L1**.
- `runtime/{xla_memory,env_flags,padding}.py` are **L3** (`gw_config` is L1 and re-exports where needed;
  [padding](padding.md)); `htransform.py` is the CLI, `fh_interp.py` the library, `isdf/galerkin.py` the Galerkin
  fit; `minimax` is a service with L1 GW wrappers.

## 5. The sanctioned exceptions {#5-the-sanctioned-exceptions}

Every exception in `tools/lint/test_layering.py` is asserted to still be needed (stale entries fail). Service
top-level imports are unranked and governed by rule 6.

| # | Exception | Rule | Why it remains |
|---|---|---|---|
| **R2** | `solvers.sternheimer_solve` → `psp.dft_operators` | 3 | Split `SternheimerOp` operator out or move file to `psp/`. |
| **R4** | `mixing.acceleration` sets `JAX_ENABLE_X64` at import | 2, 5 | Prevents silent f32 on bare import outside driver bootstrap. |
| — | `gw/__init__.py` sets `JAX_ENABLE_X64` at import | 5 | Inert under driver bootstrap; guards bare `import gw.*`. |
| — | `centroid/kmeans_plot.py` sets `MPLBACKEND=Agg` | 5 | Plotting helper selecting headless renderer (not compute knob). |

**Mesh owners (rule 4):** only `common.collectives`, `runtime`, `bse.bse_ring_comm` (warms BSE `impl=mpi`
cliques; BSE CLIs forbid `--px`/`--py` defaults), `ffi.cpp.gate_one_odr`, and `lxkit.deck_doctor` may call `Mesh(`.

### What NOT to unify

1. **`runtime.nccl_warmup` vs `collectives.warm_mesh_cliques`:** `warm_mesh_cliques` satisfies `MPI_Is_thread_main`
   via inline tiny jits; unify only the call site (`prepare_mesh()`).
2. **No generic `shard_map` wrapper:** `in_specs`/`out_specs` *are* the distributed algorithm; abstract only named
   patterns (`contract_bands`, `staged_reshard`).
3. **Keep `runtime.env_flags` separate from `ffi.gate`:** boolean defaults vs tri-state (`off`/`on`/`auto`) gates.
4. **No shared C++ FFI handler base:** NVRTC cuFFTDx, FFTW3 OpenMP plans, and BLAS share only the FFI signature.
5. **Service bench scripts (`services/<svc>/bench/`)** parse their own meshes and are excluded from pytest;
   bench-shaped names under `src/` (`test_*`, `*_bench`, `profile_*`, `.archive.`) fail the gate.

## 6. The gate {#6-the-gate}

`tools/lint/test_layering.py` is pure AST (zero `jax`/`src` imports; runs standalone on login nodes and CI):

| Rule | Fails when |
|---|---|
| 1 | A budgeted L1 driver imports JAX plumbing beyond its ratchet (or under budget without lowering it) |
| 2 / 2b | An L2 module or unbudgeted L1 library reads `os.environ` (raw or via `env_bool`/`env_float`) |
| 3 | A module imports a lower-numbered level within a unit (top-level service imports unranked) |
| 4 | `Mesh(` is called outside `_MESH_OWNERS`, or `src/bse/` defines a second mesh builder / `--px`/`--py` default |
| 5 | Any non-`runtime`, non-entry-point module writes `os.environ` at import time |
| 6 | Any `src/` module imports a service past its top-level package |

Map hygiene verifies every listed module/package exists, has a unique level, and every exception is live. Every
scanner carries a red twin (`test_*_can_fail`) exercising the same scanner.
