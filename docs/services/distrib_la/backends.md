# distrib_la: backends and the `linalg` dial

This page maps every `distrib_la` operation to its concrete library across
CUDA, ROCm, and CPU, documents the `linalg = local | distributed | auto` deck
dial, the 7-step guard ladder, analytic byte/speed routing, and how to add a
backend. Caller contracts live in [the API](api.md); native C++ targets and
build details are in [the FFI layer](../../architecture/ffi_layout.md#dense-linear-algebra-targets).

## What lives here & when to reuse it

| Task | Owner (`distrib_la.*` / `gw.*`) | Applies to | Notes |
|---|---|---|---|
| Interpret `linalg = local \| distributed \| auto` once | `gw.gw_config.resolve_linalg` → `LinalgResolution` | All GW/htransform/BSE drivers | Single deck dial; legacy per-op keys refuse by name |
| Resolve backend & enforce all guards | `distrib_la.resolve_backend`, `list_backends`, `resolve_eigh_capacity` | `eigh`, `cholesky`, `solve_lu` | Zero `os.environ` reads; explicit requests refuse, only `auto` demotes |
| Open/attest native FFI leg & probe targets | `distrib_la.loader` (`probe_target`, `has_target`, `get_lib`) | CUDA, ROCm, CPU (`LORRAX_FFI_ABI_VERSION = 15`) | Quarantine seam; absent vs broken vs ABI mismatch separated |
| Unified HBM + 2-D comm/utilization routing | `distrib_la.decide_route`, `analytic_op_bytes` | CUDA, ROCm, CPU | Zero hardcoded matrix-size tables; zero throwaway compiles |
| Per-leg local solvers (avoid vendor defects) | `distrib_la.eigh_local`, `solve_local`, `lu_solve_local`, `tri_solve_local`, `svd_local`, `lstsq_local`, `lstsq_hessenberg_local` | Rank-local dense ops | ROCm reflector + `rocSOLVER` batched eigh, `>2^31`-byte LU span block, QR-SVD |
| Reclaim cuSOLVERMp cached device scratch | `distrib_la._cusolvermp.release_cusolvermp_workspace` | CUDA stage boundaries | Frees cached `d_workspace` outside XLA's pool between stages |

## Where the libraries come from

`distrib_la` links no vendor library at install time. Its single native edge is
`distrib_la.loader`, which opens the LORRAX native leg at run time using
`lxkit.legs.LEGS`:

| platform key | library file | env pin |
|---|---|---|
| `CUDA` | `liblorrax_ffi.so` | `LORRAX_FFI_SO` |
| `ROCM` | `liblorrax_ffi_rocm.so` | `LORRAX_FFI_ROCM_SO` |
| `cpu` | `liblorrax_ffi_host.so` | `LORRAX_FFI_HOST_SO` |

Each leg is located in order at its env pin, the checkout build directory, or
`sys.path`, and attested against `loader.LORRAX_FFI_ABI_VERSION` (currently
`15`, mirroring `src/ffi/cpp/common/lorrax_ffi_abi.h`). A missing library
leaves `distrib_la` importable and pure-JAX routes usable while FFI backends
refuse by name; a broken/missing explicit pin or ABI mismatch always refuses.
Build and seal procedures live in
[Building the FFI libraries](../../installation/ffi-build.md).

**Environment grants capability; it never selects.** `distrib_la.resolve`
performs zero `os.environ` reads. In device-capable processes, the loader opens
the accelerator leg before the host leg (`_open_accelerator_before_host`).

## The deck dial: `linalg = local | distributed | auto` {#the-deck-dial}

`linalg` (default `local`; `gw_config.LINALG_CHOICES = ("local", "distributed", "auto")`)
is the single deck key controlling dense-solve placement. `gw_config.resolve_linalg`
maps it once into a frozen `LinalgResolution`:

| `LinalgResolution` field | consumer | `local` | `auto` | `distributed` |
|---|---|---|---|---|
| `w_dyson_solver` | W Dyson solve (`gw.w_isdf`) | `local` | `local` | `distributed` |
| `batched_route` | `distrib_la` stacks | `batch_reshard` | `auto` | `auto` |
| `eigh_backend` | `htransform`, `exciton_bands`, `bse.vq_interp`, tangential capacity | `auto` | `auto` | `distributed` |
| `sc_eigh` | QSGW $H_k$ eigensolve (`SCConfig.eigh`) | `auto` | `auto` | `distributed` |
| `charge_zeta_solve` | charge ζ factor (`isdf.core._factor_c_q_face`) | `rank_truncate` | `rank_truncate` | `rank_truncate` |

- **`local`:** keeps whole per-$q$ matrices scheduled $q$-parallel over devices
  (mesh-invariant numerical control; stacks with a room fall back to the
  capacity eigh only when they overflow).
- **`auto`:** lets `distrib_la.decide_route` choose `local-batch` vs
  `distributed-face` per stage and opens a distributed vendor context only when
  a stage actually routes to distributed LA.
- **`distributed`:** factors one matrix over the whole mesh in 2-D block-cyclic
  layout (the only layout whose factorization memory divides by $P$; agrees
  with `local` to $\kappa\varepsilon$, not bitwise).

The charge ζ factor always runs checked rank-truncating face eigh
(`isdf.core._factor_c_q_face`, checked on kept columns). Per-stage memory and
plans are in [dense linear algebra](../../architecture/dense_linear_algebra.md#stage-plans).
Retired per-stage keys (`distributed_zeta_solve`, `distributed_cholesky`,
`distributed_lu`, `w_dyson_solver`, `distrib_la_batched_route`,
`charge_zeta_solve`, `transverse_zeta_solve`, `eigh_backend`, `sc_eigh`,
`use_low_mem_eigh`) refuse with `"Input key '<key>' is retired; use 'linalg = local | distributed'."`

## From a request to a library

### The vocabulary

| op | requested names (`BACKEND_CHOICES[op]`) | `auto` resolves to | `distributed` resolves to |
|---|---|---|---|
| `eigh` | `auto off distributed cusolvermp elpa scalapack one_device` | `native` everywhere (with `budget_bytes`, `resolve_eigh_capacity` pairs it with the leg's `distributed` solver for overflow stacks) | without room: CPU → `scalapack`, CUDA → `cusolvermp`, ROCm → `one_device` for $n \le 16384$ else `elpa`; with `budget_bytes`: `one_device` when `decide_route` fits the room (on room legs CUDA / ROCm `ONE_DEVICE_MAX_N`), else leg's distributed solver |
| `cholesky` | `auto off native2d cusolvermp` | `cusolvermp` on square 2-D CUDA mesh ($P_x = P_y \ge 2$) when compiled, else `native` (announced on demote) | not in vocabulary (CPU/ROCm callers choose `native` or `native2d`) |
| `solve_lu` | `auto off distributed native2d cusolvermp scalapack one_device` | `cusolvermp` on true 2-D CUDA mesh ($P_x, P_y \ge 2$) when compiled, else `native` | without room: CPU → `scalapack`, CUDA → `cusolvermp`, ROCm → `native2d`; with `budget_bytes`: `one_device` when `decide_route` fits on room legs (CUDA, ROCm), else leg's distributed solver (`cusolvermp` / `native2d` / `scalapack`) |

- `slate` was removed on 2026-10-23 and refuses by name with its replacement.
- `off` (alias `native`) resolves to `native` unconditionally.
- `auto` never selects an FFI backend on CPU or ROCm (`_AUTO_FFI` is CUDA-only
  for `cholesky`/`solve_lu`) and never selects `native2d`.
- `native2d` (`distrib_la._native2d`) is pure-JAX 2-D block-distributed
  Cholesky (streaming panels bounded to block $[64, 256]$) and general
  partial-pivot LU on every platform.
- Platform keys come from `lxkit.device_vendor` (`cpu`, `CUDA`, `ROCM`), never
  `device.platform` alone.

### The guard ladder {#guard-ladder}

`resolve_backend(op, requested, mesh_xy, *, n=None, compute_evecs=True, size_route=True, room=None)`
runs every guard in one fixed order at resolve time:

1. **Vocabulary:** validates name against `BACKEND_CHOICES[op]` (removed names
   refuse specifically).
   - **1b. Size route:** when `requested == 'distributed'`, `size_route=True`,
     and `n` is known, checks `ONE_DEVICE_MAX_N` (`("eigh", "ROCM"): 16384`)
     and `ONE_DEVICE_BY_ROOM` (`("eigh", "CUDA")`, `("solve_lu", "CUDA")`,
     `("solve_lu", "ROCM")` when `room` is passed) through `decide_route`; if
     admitted, routes to `one_device` and records the decision in the ledger.
     Otherwise `distributed` maps via `_DISTRIBUTED_DEFAULT` to the leg's
     distributed solver.
2. **Platform:** `cusolvermp` is CUDA-only, `elpa` is ROCm-only, `scalapack` is
   CPU-only.
3. **Known-broken combinations:** cuSOLVERMp `eigh` with `compute_evecs=False`
   is permanently refused (`cusolverMpSyevd` returns status 7 for `jobz='N'`).
4. **Capability:** `loader.probe_target` verifies every required FFI handler is
   loadable and exported, distinguishing missing library / `LD_LIBRARY_PATH`
   from missing symbol / partial build.
5. **Process coverage:** requires `Px * Py == jax.process_count()` (one process
   per device for MPI/NCCL grids).
6. **Mesh geometry:**
   - cuSOLVERMp `eigh`, cuSOLVERMp `cholesky`, and ELPA `eigh` require a
     **square** mesh (`Px == Py`; `cusolverMpSyevd` deadlocks on rectangular
     blocks, `cusolverMpPotrf` requires `mb == nb`).
   - cuSOLVERMp `cholesky` and `solve_lu` require a true 2-D mesh
     (`Px >= 2` and `Py >= 2`).
   - ScaLAPACK requires a square or 1-D mesh (`Px == Py` or `Px == 1` or `Py == 1`).
7. **Divisibility:** when `n` is passed, `n % Px == n % Py == 0` (and for
   `native2d` Cholesky, a legal `block_size_for` tiling).

After all guards pass, an explicit cuSOLVERMp `eigh` below `n = 16384` prints a
once-per-geometry rank-0 capacity-route notice (the request is still honoured).

### What runs where {#what-runs-where}

| operation | CUDA | ROCm | CPU |
|---|---|---|---|
| `eigh`, local (`eigh_local`) | `jnp.linalg.eigh` (cuSOLVERDn) | Householder reflector $HAH$ (complex) + `lorrax_rocsolver_batched_eigh` (`c128`: `min_batch=1`, $n \in [128, 3120]$; `f64`: `min_batch=2`, $n \in [40, 3120]$), else `jnp.linalg.eigh`; Jacobi retry on single `c128` failure | `jnp.linalg.eigh` (LAPACK) |
| `eigh`, distributed | cuSOLVERMp batched `syevd` (`lorrax_cusolvermp_batched_eigh`, async `infos[nq]`; fallback `lorrax_cusolvermp_eigh`), block-cyclic relabeled | ELPA 1-stage batched (`lorrax_elpa_batched_eigh` / `lorrax_elpa_eigh`), power-of-2 tile 64, XLA-owned workspace pool + rocBLAS tail | ScaLAPACK batched `pzheevd`/`pdsyevd` (`lorrax_scalapack_eigh`), block-cyclic relabeled (`[64, 128]`) |
| `solve_lu`, local (`solve_local`) | `jnp.linalg.solve` (cuSOLVERDn) | `lorrax_rocsolver_lu_solve` / `tri_solve` when operand span $> 2^{31}$ B (avoids rocBLAS 5 `trsm` bug), else `jnp.linalg.solve` | `jnp.linalg.solve` |
| `solve_lu`, distributed | cuSOLVERMp batched `getrf`/`getrs` (`_solve_lu_rm` row-major per-$q$ transpose for `nq > 1`; `_solve_lu_factors` for `nq == 1`) | `one_device` within room, else `native2d` partial-pivot LU | ScaLAPACK batched `pXgetrf`/`pXgetrs` (`lorrax_scalapack_batched_solve_lu_factors`) |
| `cholesky`, distributed | cuSOLVERMp batched `potrf`/`potrs` or `native2d` | `native2d` | `native2d` (no ScaLAPACK Cholesky handler) |
| GEMM, distributed | `panel_matmul` (XLA SUMMA + CUDA LHS; local active GEMMs on NVRTC DMMA kernel) | `panel_matmul` (XLA SUMMA, LHS off; local active GEMMs on hipRTC MFMA kernel) | `panel_matmul` (XLA SUMMA; local active GEMMs on JAX interval panels) |
| local SVD / GMRES lstsq | `jnp.linalg.svd` / `lstsq` | QR-SVD (`SvdAlgorithm.QR` / `hipsolver_gesvd`) + power-of-2 active Hessenberg prefix (`lstsq_hessenberg_local`) | `jnp.linalg.svd` / `lstsq` |

**Unified cuSOLVERMp context (CUDA).** Eigh, LU, Cholesky, and `cuda_nccl`
subspace orthogonalization all share **one** row-major (`col_major=False`)
process-lifetime cuSOLVERMp/NCCL context (saving ~1.65 GiB/rank vs separate
col-major/row-major contexts). `pricing_only()` suppresses live context
bootstrap during abstract compiles; `release_cusolvermp_workspace()` frees the
cached device workspace between stages.

**ELPA details (ROCm).** Only ELPA 2026.02.001's 1-stage GPU solver is
reachable (`ELPA_SOLVER_1STAGE` pinned; `ELPA_FORCE_*` refused; 2-stage is
slower and returns wrong vectors on 4×4 at $n \ge 47104$). A patched device
allocator routes ELPA's pool and per-handle rocBLAS workspaces into an explicit
XLA `uint8` output buffer; `_last_row_coupled` swaps a decoupled tail row with
the last coupled row to avoid ELPA's tail-block defect. OpenMP threads cap at
`min(cpu_affinity, omp_max)` for float64 and `1` for complex128.

**Result-check collectives.** Probe contractions (`_result_check`) keep thin
probes on `'x'`/`'y'` with rank-ordered `lxkit.ordered_psum` and never move
matrix banks; zero-row column reordering streams local column tiles over `'y'`
via `lxkit.permute_rows_local`.

## Distributed is a capacity route {#capacity-route}

### The unified byte-driven size route {#size-route}

Distributed vendor libraries pay fixed per-call communication latency that
dominates small solves (e.g., MI250X P4 complex128 eigh: `one_device` 0.006–6.45 s
vs former distributed 0.24–17.3 s at $n = 32\text{--}8192$). On size-routed legs
(`ONE_DEVICE_MAX_N` and `ONE_DEVICE_BY_ROOM`), `distributed` resolves to
`one_device` (`distrib_la._one_device`) whenever one whole matrix fits the leg
bound / caller room and speed does not prefer whole-mesh execution:

- `one_device` preserves the face-layout contract (`P('x','y')` / `P(None,'x','y')`)
  by delegating to route (c)'s `reshard_rounds_call` (with per-round cap
  `ONE_DEVICE_ROUND_N`: ROCm eigh `16384`, ROCm LU `8192`) and keeps the full
  result-check chain.
- When `one_device` exceeds the room on ROCm `solve_lu`, `distributed` falls
  back to **`native2d` partial-pivot LU** (`_native2d.batched_distributed_solve_lu`):
  blocked GEPP with packed single-`psum` pivot search + row exchange over `'x'`,
  batched panel permutations (at most $2 \times 128$ rows moved once per panel),
  and active-slab trailing updates/triangular solves. Measured on 144 MI250X
  GCDs (18 Frontier nodes, $n = 49153$ padded to $49164$, `nrhs = n`,
  complex128): 31.68 s warmed, 1.113 GB/rank compiled executable quote.

### Analytic byte-driven routing (CUDA, ROCm, CPU) {#measured-route}

`distrib_la.analytic_op_bytes` and `distrib_la.decide_route` unify size
routing (`resolve._size_route`), stack placement (`plan.place`), compound-stage
admission (`Plan.admits_local_batch`), and one-device round selection
(`plan._measured_rounds`) across all three legs:

- **Zero throwaway compiles on clear decisions:** working set is
  `8 * n^2 * item` (`eigh`), `(3 * n^2 + 2 * n * width) * item` (`solve_lu`),
  `4 * n^2 * item` (`cholesky`/`matmul`). Only `_measured_rounds` inside its
  boundary band compiles candidate round executables to check exact
  `memory_analysis` + native workspace.
- **HBM wall + 2-D speed crossover (`_speed_prefers_distributed`):**
  - If `nb >= P` or local utilization $u = \mathrm{nb}/(\lceil\mathrm{nb}/P\rceil P) \ge \eta_{\mathrm{mp}} = 0.55\,t/(t+2500)$
    ($t = n\,(s/16)^{2/3}/\sqrt{P}$): runs `local-batch` in the fewest rounds
    fitting `room`, falling back to `distributed-face` only when even 1 matrix/rank
    exceeds `room`.
  - If `nb < P` and $u < \eta_{\mathrm{mp}}$: prefers `distributed-face` when a
    whole-mesh provider is available and fits `room`.
- Every decision is recorded in `Plan.routing_decisions()` (formatted in
  `gwjax.out` as `ROUTING SUMMARY`).

**Block-cyclic relabeling (cuSOLVERMp, ELPA, ScaLAPACK).** Handing a
block-cyclic solver each rank's `(n/p, n/p)` tile with a smaller square block
$mb \mid n/p$ makes it solve $\Pi A \Pi^{\mathsf T}$ with zero input movement,
then `distrib_la._cyclic.cyclic_to_block` restores the cyclic eigenvalue index
over `'y'` via a zero-padding hybrid `all_to_all` + `ppermute` exchange:

- **cuSOLVERMp eigh:** `mb` is the largest divisor of `n/p` in `[128, 256]`
  (tiles with no such divisor pad at most 127 rows/rank with negative diagonal
  sentinels via `solve_layout`); with `_columns=True` (used by `Plan`), true
  column eigenvectors come back via local transpose only (no cross-diagonal
  `ppermute`). Every cuSOLVERMp routine checks device `info` (`cusolvermp/info.h`);
  batched eigh checks `infos[nq]` asynchronously via `lax.pmax`.
- **cuSOLVERMp LU:** keeps one tile per rank only on 1-D meshes, tiles
  $\le 256$, or 2×2 / 3×3 / non-square meshes where `lu_one_tile_bytes` fits
  the solve room (default 2 GiB); never past tile 256 on $\ge 4\times 4$ square
  meshes. Otherwise runs relabeled block-cyclic (`lu_layout`, `rhs_layout`)
  with RHS chunking bounded by `Plan.chunk_room` (default 2 GiB). A non-square
  mesh whose one-tile LU exceeds room refuses by name. `lu_workspace_query`
  prices every layout accurately to ~0.01 GB.
- **ScaLAPACK eigh:** relabels square grids into `[64, 128]` blocks with
  sentinel padding when needed (`_scalapack.eigh_layout`), preventing MKL
  `lwork` blowup and trailing-panel imbalance.

## Inside the ScaLAPACK handlers {#inside-the-scalapack-handlers}

Low-level invariants in `src/ffi/cpp/scalapack/`:

- **Eigenvector workspace floor:** `pXheevd` can return `INFO = 0` with bad `Z`
  if `LWORK` undersizes `pXunmtr`/`pXormtr`. `eigh_ffi.cc` floors `LWORK` at
  `max(NB*(NB-1)/2, (NP0+MQ0)*NB) + NB^2 + 8*N` and takes `max(query, formula)`.
- **Mandatory workspace query:** MKL `pzheevd` rejects netlib minimums
  (`INFO = -16`), so a failed query is fatal. Host workspace is outside XLA's
  memory planner (`LORRAX_DEBUG_PRINT=1` logs it).
- **MKL thread cap:** `blacs_grid.h::scalapack_mkl_threads()` permanently pins
  the calling thread via `mkl_set_num_threads_local` to `min(mkl_get_max_threads(), 4)`
  (no env override; no-op on non-MKL ScaLAPACK), avoiding MPI progress
  starvation on wide grids (measured 24× faster at 12×12).

## GEMM providers and active-range kernels

Every `matmul` / `gemm_plan(layout='face')` request except `'off'` runs
`distrib_la.panel_matmul` (batched 2-D SUMMA in XLA) on every platform; the
retired names `cublasmp`, `cusolvermp`, and `scalapack` are accepted aliases
for `panel_matmul`.

[Active ranges](api.md#active-ranges) dispatch via
`_active_local.ACTIVE_LOCAL_ROUTE = {"cpu": "interval", "CUDA": "device", "ROCM": "device"}`:

| route | leg | kernel | mechanism |
|---|---|---|---|
| `device` | CUDA, ROCm | `lorrax_active_gemm_device` / `_out` (`src/ffi/cpp/active_gemm/`, `_active_local_device.py`) | Leg-neutral NVRTC/hipRTC kernel reading bounds on device: **zero host copy, zero stream sync, zero workspace**; DMMA f64 on CUDA CC $\ge 8.0$, MFMA f64 on ROCm gfx90a/gfx94x, FMA elsewhere; fuses per-column weights and `conj_b` on load; invalid bounds yield all-NaN |
| `prepared` (internal) | CUDA, ROCm (`panel_matmul`, `active=False`, $\ge 3$ panels) | `lorrax_cublas_local_prepared_active_range_gemm` (`cublas/local_active_gemm_ffi.cc`) | Compile-time bounds attribute (`[0, K]`), 4 MiB XLA-owned scratch, in-place `beta=1` cuBLAS/rocBLAS accumulation (zero host read, zero sync) |
| `interval` | CPU (and reference) | `_active_local.active_local_matmul` | `lax.while_loop` + `lax.switch` over disjoint power-of-two column slices up to 256; equal intervals stay batched, mixed intervals scan rows |

`tests/gates/test_active_local_native_gate.py` gates the device kernel against the
XLA `interval` reference on the same device.

## Local SVD and least squares

`svd_local`, `lstsq_local`, and `lstsq_hessenberg_local` (`distrib_la.local_svd`)
own device-local SVD driver selection. On ROCm, `svd_local` selects JAX's
explicit QR-SVD (`SvdAlgorithm.QR` / `hipsolver_gesvd`) because Frontier's
default Jacobi SVD stalled on padded complex GMRES Hessenberg systems
(`bse_w_exact`). `lstsq_hessenberg_local(H, g, active)` additionally solves
only the active Arnoldi prefix on ROCm via static power-of-two SVD widths
starting at 8 up to capacity (keeping full-carrier cutoff `eps * max(H.shape)`
and verifying finite/zero-tail invariants). CPU and CUDA retain their default
JAX `svd` / `lstsq` calls bit-for-bit.

## Adding a backend {#adding-a-backend}

1. Add `distrib_la/_<name>.py` (modelled on `_cusolvermp.py`), declaring
   donation, handle vs array return, and output normalization.
2. Register handler symbols in `distrib_la/loader.py` (`_CUDA_TARGET_SYMBOLS`,
   `_ROCM_TARGET_SYMBOLS`, or `_HOST_TARGET_SYMBOLS`) and, if LORRAX's own
   loader reaches them, `src/ffi/common/ffi_loader.py`.
3. Update `distrib_la/resolve.py`: `BACKEND_CHOICES`, `_SPEC`,
   `_check_geometry`, `_DISTRIBUTED_DEFAULT` (if applicable), and
   `backend_module`.
4. Add a row to `distrib_la/plan.py`'s `_IMPL` (`one`, `many`, `post`).
   Normalize eigenvector layout here, never at call sites.
5. Add a real-mesh residual check in `services/distrib_la/bench/` and update
   the tables above.
