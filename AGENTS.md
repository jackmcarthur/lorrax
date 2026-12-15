# LORRAX Agent Guide

**LORRAX** (**Lo**w-scaling **R**eal-space **R**eal-**A**xis e**X**cited state package) is
a JAX GW and BSE code with ISDF compression. The GW driver is **GWJAX** (`gw.gw_jax`).

> [!IMPORTANT]
> **STOP — Read Before Writing Code.** Every agent and contributor MUST read
> these three documents on startup before editing line 1 of Python or C++:
> 1. **This file (`AGENTS.md`)** — the 10 Mandatory Pre-Code Invariants below and core conventions.
> 2. **[`docs/dev/QUALITY_PATTERNS.md`](docs/dev/QUALITY_PATTERNS.md)** — failure rubrics (`#1`–`#11`) and the 10 Wave 26–30 systemic bug classes ([`§12`](docs/dev/QUALITY_PATTERNS.md#systemic-bug-classes)) with bad-vs-good code.
> 3. **[`docs/architecture/gw_pipeline_gantt.md`](docs/architecture/gw_pipeline_gantt.md)** — single source of truth for the 3 Residency Tiers (GPU HBM / Host RAM / Disk), Stage 0–4 multi-lane pipeline Gantt, and trace-backed optimality verdicts.

## Mandatory Pre-Code Invariants (The 10 Systemic Bug Classes)

Before editing code in **GWJAX, ISDF, Screening, Sigma, Downfold, BSE, Centroid
Refinement, TDGW, or `SlabIO`**, verify your change against all **10 systemic
bug classes** (full bad-vs-good recipes and measured `80 Ry`/`60k`/`200k`/TDGW/BSE
receipts in [`docs/dev/QUALITY_PATTERNS.md#systemic-bug-classes`](docs/dev/QUALITY_PATTERNS.md#systemic-bug-classes)).
All 30 static AST gates in `tools/lint/test_*.py` are auto-discovered and
enforced on login nodes by `bash tools/release_check.sh`.

> **Tier-1 GPU-Resident & Tier-2 Host-Resident Preservation Mandate:**
> Large-scale disk/async staging (`QDiskSpill`, `DiskPoleSource`, `DiskVStaticSource`,
> async `ZStore` pools, 2D sub-tiling) MUST NEVER degrade or override **Tier-1
> GPU-resident** (small/moderate systems & TDGW) or **Tier-2 Host-resident**
> fast paths when operands already fit in GPU HBM or Host RAM. Gate every staging
> tier, spill, or algorithmic rewrite on explicit headroom (`> 0.85·B`) and
> analytic crossovers (`N_G > 4.0·N_μ` + `3.5·M <= 0.85·room` for 2-GEMM `V_q`).

> **The 5 $N_q^0$ Workspace Rules:**
> 1. **One $q$ on GPU; tile floor is $N_q^0$:** stream dense ISDF/screening/downfold 1-$q$ at a time (`3–4 M`, `M = 16 N_μ² / P`) — tile size sets the hard floor, extra RAM only buys speed.
> 2. **Three-tier spill, zero silent OOM:** spill GPU HBM → Host RAM → unlinked rank-local scratch (`QDiskSpill` / `DiskPoleSource`) with bit-exact answers and zero disk tax on small/medium jobs.
> 3. **One $\psi$ face, never two:** keep `1× psi_nmu` on square non-bispinor meshes and derive transposed slices on demand via `to_transpose_partner`.
> 4. **Bounded strips (`<= 256–512 MiB`):** chunk all H2D/D2H transfers, WFN slabs, and collectives — never stage monolithic $N_q \cdot M$ or $N_G \cdot N_\mu$ slabs on GPU.
> 5. **Square meshes (`P = p²`) & optional `zeta_q.h5`:** enforce perfect-square GPU grids and support `[gw] write_zeta_file = false` via embedded `W0_lr_bare` in `isdf_tensors_<N>.h5` (saving ~0.4–5 TB).

1. **No single-threaded NumPy scans on large host spills**
   ([`#12.1`](docs/dev/QUALITY_PATTERNS.md#bug-class-1)) — compute stats, masks,
   conjugates, and `hist16` **on GPU before D2H** (`_valid_vq_gpu_stats`,
   `_conj_donate_program`, `_omega_top16_hist_1q`), or route host copies/scans
   through threaded chunked helpers (`common.collectives._parallel_copy_2d`,
   `_map_host_chunks`). *Guards:* `tools/lint/test_host_transfer_chunking_lint.py`,
   `tools/lint/test_hdf5_slab_io_hygiene.py` (Rule B).
2. **All bulk HDF5 & async contiguous I/O goes strictly through `SlabIO`**
   ([`#12.2`](docs/dev/QUALITY_PATTERNS.md#bug-class-2)) — use
   `SlabIO(..., expected_bytes=...)`, `create_dataset(..., early_alloc=True)`,
   `open_prefetch(...)`, and `write_slab(..., async_contig=True)`; zero raw
   `os.pread`/`os.pwrite`/`H5Dget_offset`/`ALLOC_TIME_EARLY` or private
   `file_io._slab_io_*` imports outside `src/file_io/`. *Guard:*
   `tools/lint/test_hdf5_slab_io_hygiene.py` (Rules 1–3 & Rule A).
3. **Zero off-main-thread JAX / NCCL / MPI / collective-HDF5 dispatch**
   ([`#12.3`](docs/dev/QUALITY_PATTERNS.md#bug-class-3)) — worker threads run
   pure NumPy or pure POSIX I/O on private fds only; keep sticky worker errors
   and agree via `common.collectives.agree_io_error` before any collective;
   drain every submitted future unconditionally in `try/finally` (or
   `with ThreadPoolExecutor`). *Guard:*
   `tools/lint/test_thread_collective_safety_lint.py`.
4. **Collective agreement on ALL RAM, GPU room, and filesystem branches**
   ([`#12.4`](docs/dev/QUALITY_PATTERNS.md#bug-class-4)) — single owner
   `src/common/gpu_utils.py` for `/proc/meminfo`, `/sys/fs/cgroup`, and SLURM
   caps; gate collective FS paths via `agreed_path_exists()` /
   `rank0_read_payload`; short-circuit cheap local budget checks **before**
   calling collective `host_bytes_per_process()`; never call
   `lxkit.memory.room()` / `shared_device_room()` directly inside `@lru_cache`;
   never double-subtract already-committed (`MAP_POPULATE` / `HOST_BASE`) host
   buffers from live `MemAvailable`. *Guards:*
   `tools/lint/test_collective_determinism_lint.py`,
   `tools/lint/test_ram_fs_agreement_lint.py`.
5. **Safe GPU memory ownership, headroom parity & zero silent HDF5 drops**
   ([`#12.5`](docs/dev/QUALITY_PATTERNS.md#bug-class-5)) — guard potentially
   aliasing deletes with `if out is not inp: inp.delete()`, pass `consume=True`
   on `pack_operator`/donated kernels, chunk non-leading `all_gather`s via
   `lax.scan` (no trailing slices on collectives), enforce `0.84·budget`
   headroom on **both** `1×1 axis` early gates and `select_subtile_2d_grid`,
   never silently disable fast paths on hardcoded byte caps, and never silently
   `return None` on corrupt/present HDF5 groups or `OSError`. *Guards:*
   `tools/lint/test_no_replicated_nb2.py`,
   `tools/lint/test_no_device_array_global_caches.py`,
   `tools/lint/test_hdf5_slab_io_hygiene.py`, `test_delete_aliasing_lint.py`,
   `test_collective_temp_and_slice_lint.py`,
   `test_hardcoded_cap_and_headroom_lint.py`.
6. **Scale-proof chunk & block sizing (`80 Ry` & `200k` safe)**
   ([`#12.6`](docs/dev/QUALITY_PATTERNS.md#bug-class-6)) — never write
   `max(1, tiny_cap // big_dim)` inside collective loops, never floor chunk
   counts at `max(ndev, ...)` on overflow, never use upward exact-divisor loops
   on rough `local_dim`, and decouple `cuSOLVERMp` `LU`/`potrf` blocks
   (`mb = 988 <= _LU_BLOCK_MAX = 1020 < 1024` cliff) from `syevd`'s `256` cap.
   *Guards:* `tools/lint/test_mesh_divisibility_lint.py`,
   `tools/lint/test_chunk_scaling_lint.py`, and
   `tests/unit/test_unit_w28e_gw_bse_hardening.py`.
7. **Zero silent solver failures, `NaN`-swallowing loops, or unchecked physics substitutions**
   ([`#12.7`](docs/dev/QUALITY_PATTERNS.md#bug-class-7)) — check and NaN-poison
   `info != 0` on **both** eigenvalues and eigenvectors across CUDA and ROCm
   (`MPI_Allreduce` `info` in ScaLAPACK); route dense LA through `distrib_la`;
   never write `NaN`-swallowing exit predicates (`rel > tol`) or unguarded `0/0`
   Haydock/overlap recurrences; validate preconditions on physics shortcuts
   (`w_r_static_real`, `sys_dim=0,1`, `truncation_2d`); never write
   `except Exception: pass` on physics/budget/provenance; always check
   `scipy.optimize` `.success`. *Guards:* `tools/lint/test_eigh_owner.py`,
   `tools/lint/test_linalg_flag_forwarding.py`,
   `tools/lint/test_solver_and_error_hygiene_lint.py`.
8. **Cold-start `< 20 s` & compile-count hygiene**
   ([`#12.8`](docs/dev/QUALITY_PATTERNS.md#bug-class-8)) — zero module-level
   `jax.jit`, zero inline uncached `jax.jit(...)(...)` (including backtrack loops
   like `tdagw.propagate.step_growth`), zero unjitted eager loops in
   `with jax.default_device(...)` (`es_nufft.prepare_sparse`), zero loop-local
   `shard_map`, zero raw-`room` or recycled-`id()` cache keys,
   `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` on every `cuFFTDx` kernel, and
   separate `lock_wait_ms` from `disk_load_ms` in `rtc::build`. *Guards:*
   `tools/lint/test_startup_hygiene_lint.py`,
   `tools/lint/test_compile_hygiene_lint.py`,
   `tools/lint/test_no_device_array_global_caches.py`,
   `tools/lint/test_solver_and_error_hygiene_lint.py` (Rules 8A–8B).
9. **Tier-1/Tier-2 fast-path preservation, crossover guards & TDGW hot-loop hygiene**
   ([`#12.9`](docs/dev/QUALITY_PATTERNS.md#bug-class-9)) — gate async staging,
   worker pools, and host/disk spills on real HBM/Host pressure (`> 0.85·budget`
   or `placement == "disk"`); gate every asymptotic rewrite on an explicit
   crossover (`N_G > 4.0·N_μ` + `3.5·M <= 0.85·room` for 2-GEMM `V_q`); inside iterative/TDGW hot
   loops, hoist invariant projections (`T_base[iq]`, `psi_mun`, host `enk`/`occ`)
   once at setup, keep host NumPy ops pure NumPy (no GPU bounce), cap sample
   gathers at `<= 256 MiB`, and check refresh predicates (`due_every`) before
   `gather_to_host`. *Guards:* `tools/lint/test_host_transfer_chunking_lint.py`,
   `tools/lint/test_compile_hygiene_lint.py`, and Tier-1/TDGW regression tests.
10. **Rank-0 transactions, `P()` replica consensus & scale-only branch testing**
    ([`#12.10`](docs/dev/QUALITY_PATTERNS.md#bug-class-10)) — wrap every rank-0
    I/O block preceding a collective in `rank0_transaction` and open
    `WfnLoader`/`SlabIO` in `with` blocks (preventing GC `__del__` deadlocks);
    accumulate distributed Grams with `lxkit.ordered_psum` AND
    `broadcast_from_rank0` any local `eigh`/`eig` feeding `NamedSharding(mesh, P())`;
    unit-test scale-triggered or optional-flag branches (`nm > 1` VMA
    `mark_varying`, default `gaussian` broadening twin, `--eqp` mesh sharding)
    by forcing them on small fixtures. *Guards:*
    `tools/lint/test_collective_determinism_lint.py`,
    `tools/lint/test_no_raw_device_put.py`,
    `tools/lint/test_ram_fs_agreement_lint.py`.

## Read first (where things are)

1. **[`docs/architecture/gw_pipeline_gantt.md`](docs/architecture/gw_pipeline_gantt.md)**
   — **single source of truth** for the 3 Residency Tiers (GPU HBM / Host RAM /
   Disk), Stage 0–4 multi-lane Gantt timelines, and trace-backed optimality
   verdicts.
2. **[`docs/dev/QUALITY_PATTERNS.md`](docs/dev/QUALITY_PATTERNS.md)** — failure
   rubrics (`#1`–`#11`) and the 10 systemic bug classes (`§12`).
3. **[`docs/master_index.md`](docs/master_index.md)** — the single-page Master
   "Index of Indexes" (six top-level maps, 20-row "I need to…" jump table,
   services × capabilities matrix, and known-gaps / invariants pointers).
4. **[`docs/architecture/support_modules_index.md`](docs/architecture/support_modules_index.md)**
   — canonical 2-D square-mesh routines & copy-ready recipes ("Copy, Don't
   Re-Implement") plus the implemented-vs-not-yet-implemented boundary.
5. **[`docs/index.md`](docs/index.md#register)** — the documentation register
   mapping every fact to its single authoritative page.
6. **[`docs/codebase.md`](docs/codebase.md)** & **[`docs/drivers.md`](docs/drivers.md)**
   — full source tree (`src/` + 7 services in [`docs/architecture/services.md`](docs/architecture/services.md))
   and all drivers in chain order, their flags, outputs, and refusals.

## Key documentation

The register at the top of [`docs/index.md`](docs/index.md#register) lists
every documentation page with the facts it owns, grouped for users, theory,
architecture, services and developers; [`docs/master_index.md`](docs/master_index.md)
is the fast cross-index jump table into all of them.

## How to run

Each driver's invocation, flags and outputs are in
[`docs/drivers.md`](docs/drivers.md); a complete first run from the bundled
fixture is the [Quickstart](docs/quickstart.md). Every driver is a module run
with `python -m` (`centroid.kmeans_cli`, `psp.get_dipole_mtxels`,
`gw.kin_ion_io`, `gw.gw_jax`, `bse.bse_jax`, …) under `srun` on a compute node,
one rank per GPU. The launch contract and the per-machine settings are on the
machine pages: [Perlmutter](docs/environment/machines/perlmutter.md),
[Frontier](docs/installation/frontier.md),
[Frontera](docs/environment/machines/frontera.md). Installation:
[`docs/installation/index.md`](docs/installation/index.md).

## How to test

[`docs/contributing.md`](docs/contributing.md#the-test-suite) owns the test
suite and the pre-push checklist. In short, the checks are the hsuite, lint
and a small unit layer:

- `tests/hsuite`: the production drivers run end to end on two small fixtures
  (a magnetic H2⁻ cell and bcc Na 3³) at P4 on one node, each stage compared
  with stored references and every rank's log scanned for failure signatures.
  It is the verdict for a driver or physics change, and only a compute-node run
  counts.
- Lint, `tools/lint/`: **30 auto-discovered static AST lint suites**
  (`tools/lint/test_*.py`: `test_layering.py`,
  `test_startup_hygiene_lint.py`, `test_compile_hygiene_lint.py`,
  `test_collective_determinism_lint.py`, `test_host_transfer_chunking_lint.py`,
  `test_hdf5_slab_io_hygiene.py`, `test_spill_and_backend_hygiene_lint.py`,
  `test_no_raw_device_put.py`,
  `test_no_replicated_nb2.py`, `test_no_device_array_global_caches.py`,
  `test_numpy_mixed_indexing_lint.py`, `test_mesh_divisibility_lint.py`,
  `test_eigh_owner.py`, `test_linalg_flag_forwarding.py`,
  `test_fft_shardmap_context.py`, `test_wfn_fft_centralization_lint.py`,
  `test_runtime_first.py`,
  `test_runtime_cli_imports.py`, `test_env_grammar.py`,
  `test_env_registry.py`, `test_nested_call_arity.py`,
  `test_crossfile_requests.py`, `test_docs_register.py`,
  `test_ram_fs_agreement_lint.py`, `test_thread_collective_safety_lint.py`,
  `test_collective_temp_and_slice_lint.py`, `test_chunk_scaling_lint.py`,
  `test_delete_aliasing_lint.py`, `test_hardcoded_cap_and_headroom_lint.py`,
  and `test_solver_and_error_hygiene_lint.py`), run on any login node
  or CPU host via `bash tools/release_check.sh` (which also runs `pyflakes`
  F821/F823, `input_reference.md` drift, `> 1 MB` blob, secrets, and
  `git status` checks). They are not part of the default pytest set.
- A small unit layer, `tests/test_*.py`: only important checks the hsuite
  cannot reach (an exact identity against an independent reference, a refusal
  that must fire, two routes that must agree, an output format). Several
  related checks share one test; do not add one that re-checks an hsuite stage
  or pins incidental implementation behaviour.

`tools/release_check.sh` runs the login-node pre-push set. Service benchmarks
live in `services/<svc>/bench/` and are not collected by pytest.

## Coding standards

- Use NumPy-style docstrings. Document shapes, units, and shardings for array parameters.
- Match existing formatting. Do not reformat unrelated lines.
- A function implementing a physics equation names the equation it computes, so a
  reader can check it against the theory page.
- Renaming a public identifier, a deck key or value, a CLI flag, or an HDF5
  group, dataset or attribute goes through the table
  `src/runtime/renames.py` and the sweep in
  [`docs/dev/renaming.md`](docs/dev/renaming.md), never through an ad-hoc `sed`.
  An old deck key, deck value or flag is not aliased: it refuses with one line,
  "`old` is now `new`". Old HDF5 names inside existing files stay readable.

## Conventions (read before editing GW code)

These norms keep the code legible to physicists and changeable by models. Review
and the static gates enforce them. When a convention forces a bigger change than
the task, flag it; do not silently violate it.

### Structure and style
- **Procedural on plain arrays, not new API layers.** Do not introduce
  classes, dataclasses or wrappers for what a function on NumPy/JAX arrays
  does; augment the existing bundle or table with an accessor instead. Each
  new abstraction costs every later reader time, so justify it or skip it.
- **`main()` reads as a physics outline.** A driver is a sequence of named stage calls
  (ζ fit → V_q → χ₀/W → Σ → eqp), not inlined machinery. Machinery lives in the stage helper.
- **Minimal signatures: pass bundles, not 15 arrays.** Thread `(wfns, meta, config/opts)`
  bundles through stages. A function taking more than about six positional arrays wants a bundle.
- **Single source of truth; no parallel old/new paths.** Never add `fetch_X_dyn` beside
  `fetch_X`, and never leave a deprecated facade on the import path. A changed
  routine replaces the old one in the same change, because two copies of one
  computation drift apart. Duplicated logic is a defect to collapse.

### Arrays, FFTs and sharding
- **FFTs go through their owners.** Never call `jnp.fft.*` directly in a stage kernel.
  The k-axis transforms and convolutions go through the `ffi.fft` router, and sphere↔box
  and plane transforms through `LocalFourierPlan`
  ([k-convolution](docs/architecture/kconv.md#router)).
- **k and q are flat axes, never folded into the FFT grid.** Store and shard k
  (and q) as an explicit leading axis and transform over the grid axes only, so
  the k axis stays independent of the spatial transform.
- **Large host-staged caches stream in bounded `<= 256–512 MiB` strips, never monolithic `jit` arguments.**
  Host-staged `ψ(G)` (`common/psi_G_store.py`), `QHostSpill`, and `SlabIO.open_prefetch`
  stream into device kernels via `RouteGHostPipeline` and `common.collectives`
  (never raw `jax.device_put` or retired `io_callback`); a monolithic `jit`
  argument replicates on every device and permanently locks PJRT's pinned BFC pool.
- **Loops inside jit are `lax.scan` inside `shard_map`.** A Python-unrolled loop
  keeps one unsharded slot per trip alive.
- **Sharding.** Mesh axes are named (`'x'`, `'y'`), layouts are
  `NamedSharding`/`PartitionSpec`, and no large array is ever held on fewer
  than all ranks. The rules and their reasons are in
  [contributing](docs/contributing.md#the-two-rules-that-bite); the import
  direction is in [layers](docs/architecture/layers.md).

### Memory
- **A stage is priced by the program that runs it**, compiled at its operands, and by the
  provider's size query; a closed form only proposes, and the run then admits its own
  executable before it executes (route (c): twice the rounds when over). Admission is `lxkit.memory.admit`
  (no refusal on a price; a banner with the minimum P when over the limit), and no whole
  N_μ-scale matrix is held on a rank without a mesh route
  ([memory model](docs/architecture/memory-model.md#measured)).

### Distributed-Memory I/O (8-point contract)
Every multi-rank I/O path (drivers, preprocessors, exporters) must satisfy these 8 invariants (rationale and examples in [`docs/dev/QUALITY_PATTERNS.md`](docs/dev/QUALITY_PATTERNS.md) §12):

1. **1-q / bounded device HBM:** never materialize full `(N_k, N_μ, N_μ)` or full-G tensors on device; stream 1 q / bounded chunks and `lxkit.memory.admit` the peak.
2. **Bounded host RAM & PJRT `<= 256–512 MiB` strips:** spill large host intermediates via `file_io._rank_local_scratch.RankLocalScratchFile` (never unbounded host arrays) and keep every `device_get` / `device_put_process_tiles` transfer `<= 256 MiB/rank`.
3. **Deadlock-immune collective errors:** never write bare `if rank == 0: ...; barrier()`; use `rank0_transaction`, `rank0_read_payload`, `agreed_path_exists`, and `agree_io_error` (or `comm.allgather`/`bcast` in MPI-only tools) so any 1-rank failure propagates cleanly to all peers.
4. **Zero Lustre MDS open storms:** read headers, configs, WFNs, UPFs, and globs once on rank 0 via `rank0_read_payload` (and pass `mesh=` to `WfnLoader`/`ZetaLoader`), never concurrently on all `P` ranks.
5. **Lustre bandwidth & coalescing:** prestripe new files with `prestripe_new_file(..., expected_bytes=...)`, avoid `fillvalue=0.0` double-writes (`H5D_FILL_TIME_NEVER`), use `SlabIO` (`open_contig_writer` / `async_contig` / `open_prefetch`) or `RankLocalScratchFile.submit_write_segments` — never per-item synchronous `sync_file_range` / tiny `pwrite` storms.
6. **Atomic commit & provenance:** stage outputs to `_reserve_staging_path(dest)` and publish via `os.replace`, toggle `COMMIT_STATE` (`set_commit_state(f, False -> True)`) on in-place HDF5 updates, and check `assert_committed(f)` on reads.
7. **Leak-proof handle lifecycle:** always open `WfnLoader`, `ZetaLoader`, `SlabIO`, and `RankLocalScratchFile` inside `with` or `try...finally: close()` — never leave collective MPI/HDF5 handles to GC `__del__`.
8. **Numerical & physics gates before commit:** check finiteness (and Hermiticity / norm / degeneracy / round-trip identities) across all ranks BEFORE `os.replace` or `COMMIT_STATE=1`.

### Symmetry
- **One IBZ table and one symmetry-action helper.** ψ, ζ, V_q and W transform as
  the same kind of object under the space group and time reversal. Route every
  unfold through the `symmetry_maps` service (`SymMaps`); do not add a
  per-object "rotate X at q" variant. Handle time-reversal indices explicitly
  and never clip or nearest-map an unmapped k: a silently wrong partner passes
  norm checks while giving wrong physics.

### Physics reporting
- **Do not blame residuals on ISDF rank without evidence.** A LORRAX-vs-BerkeleyGW
  difference that plateaus as the centroid count grows is not basis error;
  look for an algorithm or convention difference instead.

## Before committing

- Run the checks [contributing](docs/contributing.md#before-committing) lists:
  the P4 `tests/hsuite` run for a driver or physics change, and
  `tools/release_check.sh` for the static set.
- Name your evidence directory, as a path, in the commit or report.
- Do not commit `__pycache__/`, `.venv/` or cache directories.
