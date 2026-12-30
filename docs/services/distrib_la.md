# distrib_la — distributed dense linear algebra service

`services/distrib_la/` is LORRAX's single entry point for 2-D `('x', 'y')` dense
linear algebra (Hermitian `eigh`, Cholesky, LU, SUMMA/active-range/flat-mesh
GEMMs, polar/spectral cuts, CholQR2, quadratics, rank-local solvers, and active
subspace). Import **top-level names only** (`import distrib_la as dla`;
`tools/lint/test_layering.py`). Related: [layers](../architecture/layers.md),
[dense LA](../architecture/dense_linear_algebra.md),
[FFI targets](../architecture/ffi_layout.md#dense-linear-algebra-targets),
[FFI build](../installation/ffi-build.md).

## Reuse this for…

| Task | Entry points (`distrib_la.*`) | Sharding contract | Key invariants |
|---|---|---|---|
| Planned `eigh`, `cholesky`, `solve_lu` | `plan`, `Plan`, `ensure_sharding`, `checked_program` | `P('x','y')` / `P(None,'x','y')`; `w` on `P()` | Eager resolve, trace-safe call; probe-checked; `DONATES` per op |
| Split face Cholesky | `cholesky_factor`, `cholesky_solve`, `cholesky_workspace_bytes`, `resolve_cholesky_face_backend` | `P('x','y')` / `P(None,'x','y')` | Reusable factor across RHS solves; `potrf_relabel_block` |
| Unified routing & ledger | `decide_route`, `mesh_is_faster` (its speed half alone), `analytic_op_bytes`, `routing_decisions`, `room_class`, `room_test` | Shape/room math | Zero throwaway compiles; single `eta_mp` across CUDA/ROCm/CPU |
| Block recursion | `block_inverse`, `block_cholesky`, `block_inverse_local` | `P(None,'x','y')`, square mesh | $A^{-1}$ or $(L,L^{-1})$ of positive definite f64/c128 stacks from [`panel_matmul`](#gemm-providers-and-active-range-kernels) products alone, no pivoting: 23296 on 16 A100 in four nodes 0.53 s (c128) and 0.25 s (f64), against 5.0 s for `solve_lu`. Not definite: NaN. Error $\epsilon\,{\rm cond}$, and it fails above ${\rm cond}\approx10^{8}$ (`block_cholesky`: $10^{10}$) |
| Solve without pivots | `complement_solve(pivoted, mesh=)` | `P(None,'x','y')`, square mesh | $A^{-1}(1-A)=A^{-1}-1$ from `block_inverse(hermitian=False)`, checked on probes like `solve_lu`, which runs only where the check fails. For matrices with 0 outside their numerical range (the Dyson matrix of a charge response under time reversal). 20,000 on 16 A100 in four nodes 0.59 s, on one node with 4 A100 1.15 s; `solve_lu` 4.3 s and 3.2 s |
| Resident batch layout | `batch_layout`, `local_batch`, `is_batch_layout` | `P(('x','y'),None,...)`, $B_p = \lceil B/P\rceil P$ | One `all_to_all` over `('x','y')` each way; resident factors stay put |
| GEMM / SUMMA / active-range | `matmul`, `gemm_plan`, `local_gemm_plan`, `panel_matmul`, `batch_gram`, `cuda_lhs_jit` | Face or axis `P(None,'x'|'y',...)` | Distributed GEMM = XLA 2-D SUMMA; zero-sync GPU active-range |
| Flattened-mesh ops | `project_out`, `column_norms`, `replicated_gram` | `P(None,None,flat)` / `P(flat,None)` | In-place column-panel MGS (donates `Y`); `lxkit.ordered_psum` |
| Polar & spectral cuts | `polar_factor`, `plan_polar_factor`, `right_singular_vectors`, `leading_eigenvectors[_above]`, `retain_leading_eigenvectors` | Face or batch (`real_rows` batch-only) | $A^\dagger A$ fast path + $2n$ dilation; closes boundary multiplets |
| Tall-skinny QR & subspace eigh | `[batched_|distributed_|face_]chol_qr2`, `batched_gram_right_svd`, `batched_hermitian_subspace_eigh` | Local, row-sharded, or 2-D face | `face_chol_qr2`: $O(1)$ panel scan + sCholQR3 shift; TSQR fallback |
| Non-negative SPD quadratic | `solve_nonnegative_quadratic` | `A` f64 `P('x','y')`, `b`/`x` `P('x')` | Block principal pivoting; donates `A`, `b`; `GATE nonnegative_quadratic` |
| Per-leg rank-local solvers | `eigh_local`, `checked_local_eigh`, `native_eigh_jacobi`, `[lu_|tri_]solve_local`, `svd_local`, `lstsq[_hessenberg]_local` | Rank-local arrays | Encapsulates ROCm reflector/batched `rocSOLVER`, $>2^{31}$ B LU, QR-SVD |
| Active subspace & CGS2 | `plan_[local_]subspace`, `plan_orthogonalization`, `subspace_route` | Axis 0 unsharded, vec axes cover mesh | Zero-sync `devsize` GPU kernels (CUDA & ROCm) on `[start, count)` |
| Face glue & queries | `hermitian_{part,block}`, `join_columns`, `diagonal_like`, `on_face`, `workspace_bytes_per_rank`, `lu_workspace_{model,query}`, `eigh_stack_bytes`, `roundoff_tol` | Face or shape-only queries | Prevents accidental replication; analytic LU model avoids deadlock |

**Not implemented:** no split `factor()`/`solve()` LU handle (only fused
`plan('solve_lu').batched`); no `distributed` Cholesky FFI on CPU or ROCm (use
`native2d` or `batch_reshard`); no `contract_faces`, `slate`, or runtime
`cublasmp` (`slate` refuses by name; `cublasmp` aliases `panel_matmul`); no
sub-mesh FFI contexts (`Px * Py == jax.process_count()` required).

## Mesh, layouts, and two-phase contract

Every distributed call takes a 2-D `jax.sharding.Mesh` (`('x', 'y')`, $P = P_x P_y$;
production square $p \times p$, process $x P_y + y$ on $(x, y)$). Face extents
must tile the mesh (`n % P_x == n % P_y == 0`; never padded silently). Operands
are `f64`/`c128` (plus `f32`/`c64` in `local_lu` and `native2d` LU); layouts
live in [dense LA](../architecture/dense_linear_algebra.md#2-layouts-and-the-moves-between-them).
Planned entries (`plan`, `gemm_plan`, `plan_polar_factor`, `plan_subspace`,
`plan_orthogonalization`) resolve eagerly (opening `liblorrax_ffi{,_rocm,_host}.so`
accelerator-first via `distrib_la.loader`, probing ABI-15 targets, verifying
process/mesh coverage; `distrib_la.resolve` reads zero env vars) and return a
trace-safe callable (`auto` demotes once on rank 0; explicit requests refuse).

## Dense factorizations: `plan` {#dense-factorizations}

`plan(op, mesh_xy, *, backend='auto', n=None, batched_route=None, budget_bytes=None, price_only=False) -> Plan`
resolves `op ∈ {'eigh', 'cholesky', 'solve_lu'}`. Eigenvalues return ascending
and replicated `P()`; eigenvectors return as columns (`A Z = Z diag(w)`) in the
input's face layout. `DONATES` is per op: `eigh: ()`, `cholesky: (0,)`,
`solve_lu: (0, 1)`. Where `Plan.solves_in_place(shape, dtype)` holds (cuSOLVERMp on the
whole mesh), an eager `batched(A, donate=True)` eigh works in `A`'s own tiles:
`last=k` returns the vectors of the `k` largest eigenvalues only, and `reload`, a
callable, gives the operand back for the retries of a failed check. `ensure_sharding(x, sharding)` constrains traced operands and
passes matching concrete arrays untouched. `budget_bytes=0` refuses with `GATE distrib_la_room` unless wrapped in
`RoomExhausted` (`room_or_exhausted`) or `price_only=True`
(`GATE distrib_la_price_only`); an `auto` `eigh` plan whose whole-mesh capacity
route did not resolve refuses stacks requiring whole-mesh capacity with
`GATE eigh_capacity_route` (`Plan.require_capacity`).

- **Batched routes (`Plan.batched_route`):**
  - **(a) `scan` (`ROUTE_SCAN`):** `lax.scan` (`BATCHED_SCAN_UNROLL = 1`) over single-matrix op.
  - **(b) `backend_batched` (`ROUTE_BACKEND_BATCHED`):** stacked native/FFI entry (cuSOLVERMp batched async `eigh`/`potrf`/`solve_lu`, ELPA batched 1-stage `eigh`, ScaLAPACK batched `eigh`/`solve_lu`, `one_device`, `native2d`, native `eigh`).
  - **(c) `batch_reshard` (`ROUTE_BATCH_RESHARD`):** inside one `shard_map`, moves face→batch via one volume-preserving `all_to_all` over `('x','y')`, runs rank-local solvers on $\lceil B/P\rceil$ whole matrices (`lax.scan` when `rounds >= 2`), and returns to face. Stacks already in batch layout solve via one canonical `(P, n, n)` executable with zero movement (`batch_layout` / `local_batch(..., resident=(...))`).
- **Mandatory result checking (`_result_check`) & `checked_program`:**
  - *Zero-row deflation:* replaces exact zero rows with distinct negative sentinels in `[-4b, -2b]` ($b$ Gershgorin bound) and restores exact zero eigenpairs via `lxkit.permute_rows_local`.
  - *8-probe backward error:* every distributed and route-(c) `eigh` tests 8 Gaussian probes against `roundoff_tol(n, dtype)` (optionally `w > cut * max(w)`). Failures step through smaller `retry_block`, shifted $A + sI$ + Newton–Schulz polar polish, shifted `retry_block`, and admitted gathered local solve (`GATHERED_EIGH_BYTES = 64 MiB` or `budget_bytes`). Distributed `solve_lu` sketches $A^\dagger W$ and $W^\dagger B$ before donation (no retry).
  - *Two-executable split (`checked_program`):* executable 1 compiles only the first attempt (never donates, returns mesh-reduced failure flag); executable 2 (retry chain, receives `donate_argnums`) compiles/runs only on failure. Unrepaired failure NaN-poisons outputs and raises `GATE distrib_la_result_check`.

### Unified routing, `eta_mp`, and the eigh-stack API {#eigh-stack}

`distrib_la.plan.decide_route` is the single closed-form arbiter for `eigh`,
`solve_lu`, `cholesky`, `Plan.{stack_route,admits_local_batch}`, and
`matmul`/`staged_fits` across CUDA/ROCm/CPU (zero compiles/collectives; logged
via `routing_decisions()` → `gwjax.out` `ROUTING SUMMARY`).
`analytic_op_bytes` prices local-batch tiles (`BATCH_EIGH_TILES = 8`,
`ONE_DEVICE_LU_TILES = 5`, `CHOLESKY_LOCAL_TILES = 4`; `ANALYTIC_TILE_BYTES = 1 GiB`,
`SINGLE_MATRIX_DISTRIBUTE_BYTES = 1.5 GiB`): capacity forces `distributed-face`
when `single_ws > room`; otherwise `_choose_when_fits` checks
`mp + _unopened_ctx_bytes() <= room` when `_speed_prefers_distributed` prefers
distributed. With $u_{\text{local}} = n_b / (\lceil n_b / P\rceil P)$ and
$L = n\,f_{\text{dt}} / \sqrt{P}$ ($f_{\text{dt}} = 1.0$ `c128`, $0.5^{2/3}$ `f64` `eigh`, $0.5$ other `f64`):

$$\eta_{\text{mp}} = \frac{1}{\frac{1}{\eta_0} + \frac{L_{\text{bw}}}{\max(L, 1)} + \left(\frac{L_{\text{lat}}}{\max(L, 1)}\right)^2}, \qquad \text{speed prefers distributed} \iff u_{\text{local}} < \eta_{\text{mp}}.$$

Local-batch stays preferred when $P \le 1$, $n_b \ge P$, non-64-bit dtype, or
single-node $P \le 4, n \le 4096$; per-op multi-/intra-node
$(\eta_0, L_{\text{bw}}, L_{\text{lat}})$ profiles live in
`distrib_la.plan._speed_prefers_distributed`.

### Automatic routing and retirement of `linalg` {#the-deck-dial}

The `linalg` deck key and all legacy per-op LA keys are **retired and refused**
in `gw.gw_config` (full list in `UPGRADE_NOTES.md`, "Automatic LA routing") —
routing is automatic via `decide_route` (debug override
`LORRAX_FORCE_DISTRIBUTED_LA=1`). Stage plans:
[dense LA](../architecture/dense_linear_algebra.md#stage-plans).

## Matrix products, active ranges, and flattened mesh

`panel_matmul` (2-D SUMMA, [the panel loop](../architecture/dense_linear_algebra.md#the-panel-loop)),
`batch_gram` (resident batch-factor active-range GEMM + 1 `all_to_all`), eager
`matmul`, and `gemm_plan` / `local_gemm_plan` (fixed `(m, k, n, nq, dtype)`
`'face'` or `'axis'` contracts) own all distributed products (retired aliases
`cublasmp`/`cusolvermp`/`scalapack` map to `panel_matmul`).

### Active ranges {#active-ranges}

With `enable_active_range=True` (`K < 2^31`), `plan.active_range(A, B, lo, hi, ..., weights=None, conj_b=False)`
and `plan.prepare_active_range(lo, hi)` contract $D_q = \alpha (A_q\mathrm{diag}(w_q))_{:,lo:hi}\mathrm{op}(B)_{q,lo:hi,:} + \beta C_q$
with fixed shapes, zero interval allocation, and register-fused `conj_b`
(`active_weights_on_load(platform)` reports weight fusion). Invalid traced
bounds NaN-poison outputs (never silently clamp).

### GEMM providers and active-range kernels {#gemm-providers-and-active-range-kernels}

`ACTIVE_LOCAL_ROUTE = {"cpu": "interval", "CUDA": "device", "ROCM": "device"}`:

| Route | Leg | Handler / Owner | Mechanism |
|---|---|---|---|
| `device` | CUDA, ROCm | `lorrax_active_gemm_device[_out]` (`active_gemm/`) | NVRTC/hipRTC DMMA/MFMA f64 kernel reading bounds on device: zero sync/workspace; fuses `weights` & `conj_b` |
| `prepared` | CUDA, ROCm (`panel_matmul`, $\ge 3$ panels) | `lorrax_cublas_local_prepared_active_range_gemm` | Compile-time bounds attr, 4 MiB XLA scratch, in-place `beta=1` cuBLAS/rocBLAS |
| `interval` | CPU (and reference) | `_active_local.active_local_matmul` | Power-of-two `lax.switch` column slices up to 256 (`test_active_local_native_gate.py`) |

### The flattened mesh: `project_out`, `column_norms`, `replicated_gram` {#flat-mesh}

Provider-free XLA (`Precision.HIGHEST`) on flattened-mesh axes `flat`:
`project_out(Y, Q, n_valid=None, *, mesh, panel_bytes, spec, chunk=128, norms=True)`
donates `Y (q, R, n)` at `P(None,None,flat)` and applies $(I - Q_m Q_m^\dagger)\cdots(I - Q_1 Q_1^\dagger)Y$
streaming `n/P` columns within `panel_bytes`. `column_norms` streams squared
norms without donating `Y`; `replicated_gram` returns `lxkit.ordered_psum`
$a^\dagger b$ on row slabs.

## Polar factor, spectral cuts, CholQR2, and quadratics

- **Polar & spectral cuts (`distrib_la.polar`):** `polar_factor` /
  `plan_polar_factor` tries the $A^\dagger A$ Gram fast path (`_polar_gram_attempt`,
  verified by an $O(n^2)$ `(n, 2)` probe + Rayleigh refit) before $2n \times 2n$
  Hermitian dilation; `_shifted_normal` solves $I + G/\lVert G\rVert_F$ to
  prevent cuSOLVERMp STEDC `info=4`. `right_singular_vectors`,
  `leading_eigenvectors[_above]` (`GATE partner_cut_check_cover`), and
  `retain_leading_eigenvectors` agree on device-0 bits, close boundary
  multiplets (`multiplet_tol`), and return lazy `RetainedSpectrum` handles.
  **`real_rows` is batch-layout-only** (face stack raises `ValueError`; Rule 10E.1).
- **CholQR2 & subspace eigh (`distrib_la.chol_qr`):** `[batched_|distributed_]chol_qr2`
  reaches $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$ with QR/TSQR fallback;
  **`face_chol_qr2`** runs $O(1)$-HBM row-panel scans with rank-`(0,0)`
  Cholesky/eigh broadcast, row prescaling, and Fukaya–Nakatsukasa sCholQR3
  shift ($10^6 < \kappa \le 10^{11}$ before 2-pass Gram-eigh). Also exposes
  `batched_gram_right_svd` and `batched_hermitian_subspace_eigh`.
- **Quadratics & face glue:** `solve_nonnegative_quadratic` runs block principal
  pivoting over `checked_program` + distributed LU (`GATE nonnegative_quadratic`).
  `hermitian_{part,block}`, `join_columns`, `diagonal_like`, `on_face`, and
  `face_sharding` keep eager block assembly pinned to `P(None,'x','y')`.

## Active subspace and CGS2 {#cgs2}

`plan_subspace(capacity, n_eig, vector_sharding=None, max_block_size=None, native_collectives=False)`
and `plan_local_subspace` allocate fixed-capacity `complex128` buffers once
(`V`, `HV`, `H`, `P`, `C`) and execute `store`, `project`, `gram`, `eigh`,
`reconstruct`, `orthogonalize`, `qr` (CholQR2 + TSQR), and `normalize` on traced
`[start, start+count)` windows with zero recompile (consumers:
[Iterative eigensolvers](../architecture/iterative_eigensolvers.md)).

- **Routes (`SUBSPACE_ROUTE`):** `{"cpu": "host", "CUDA": "native", "ROCM": "native"}`
  (fallback `"xla"`; `plan_local_subspace` / `native_leg` refuses non-GPU
  processes with `GATE subspace_native`). On CUDA/ROCm, `LocalSubspacePlan` runs 7 zero-sync
  NVRTC/hipRTC `devsize` handlers (`lorrax_active_subspace_{project,reconstruct,ortho,store,gram,subtract,subtract_gram}`
  in `active_devsize.cc`, cached under `user_cache_dir('active_subspace')`) plus
  `_capacity_eigh` (distinct shifted inactive diagonal sentinels in $[2b, 4b)$;
  missing eigs `+inf`). `DistributedSubspacePlan` wraps local ops in `shard_map`
  and sums `(M, b')`/`(M, M)` via `lxkit.ordered_psum`.
- **Standalone CGS2 (`plan_orthogonalization`):** runs zero-sync `devsize`
  `gram` → `ordered_psum` → fused `subtract_gram` → `ordered_psum` → `subtract`
  (`cuda_jax_collectives` / `rocm_jax_collectives`). Opt-in
  `native_collectives=True` (`cuda_nccl`, CUDA-only; ROCm refuses with
  `GATE subspace_native_collectives`) reuses cuSOLVERMp's NCCL context.

## Backends, guard ladder, and capacity routing {#capacity-route}

### Backend matrix and per-leg quirks {#size-route}

`resolve_backend` (`distrib_la/resolve.py`) enforces a **7-step guard ladder**:
(1) vocabulary + **1b size route** (`distributed` routes via `decide_route` to
`one_device` on `ONE_DEVICE_MAX_N` / `ONE_DEVICE_BY_ROOM`, `ONE_DEVICE_ROUND_N`
caps `16384`/`8192`); (2) platform (`cusolvermp` CUDA, `elpa` ROCm, `scalapack`
CPU); (3) known-broken (`cusolverMpSyevd` refuses `compute_evecs=False`);
(4) ABI-15 `loader.probe_target`; (5) `Px * Py == jax.process_count()`;
(6) geometry (square for cuSOLVERMp `eigh`/`cholesky` & ELPA; $P_x, P_y \ge 2$
for cuSOLVERMp `cholesky`/`solve_lu`; square/1-D ScaLAPACK); (7) `n % Px == n % Py == 0`.

| Operation | CUDA | ROCm | CPU |
|---|---|---|---|
| `eigh` local (`eigh_local`) | `jnp.linalg.eigh` (cuSOLVERDn) | Reflector $HAH$ (c128) + `rocsolver_batched_eigh`, else `jnp.linalg.eigh` + Jacobi retry | `jnp.linalg.eigh` |
| `eigh` distributed | cuSOLVERMp batched `syevd` (async `infos[nq]`), `mb ∈ [128, 256]` | ELPA 1-stage batched (`ELPA_SOLVER_1STAGE`, tile 64, XLA `u8` pool) | ScaLAPACK batched `pXheevd` (`[64, 128]`) |
| `solve_lu` local (`solve_local`) | `jnp.linalg.solve` | `rocsolver_{lu,tri}_solve` when span $> 2^{31}$ B (rocBLAS 5 bug), else `jnp.linalg.solve` | `jnp.linalg.solve` |
| `solve_lu` distributed | cuSOLVERMp batched `getrf`/`getrs` (`mb <= 1020`, donated RM) | `one_device` within room, else `native2d` blocked partial-pivot LU | ScaLAPACK batched `pXgetrf`/`pXgetrs` |
| `cholesky` distributed | cuSOLVERMp batched `potrf`/`potrs` or `native2d` | `native2d` (pure-JAX blocked Cholesky) | `native2d` |
| Local SVD / GMRES lstsq | `jnp.linalg.svd` / `lstsq` | QR-SVD (`SvdAlgorithm.QR`) + `lstsq_hessenberg_local` | `jnp.linalg.svd` / `lstsq` |

- **1 unified row-major cuSOLVERMp context (CUDA):** `get_or_init_context(mesh, col_major=False)`
  shares one row-major context across `eigh`, `LU`, `Cholesky`, and `cuda_nccl`
  (`lxkit.legs`: `distributed_context = 3.6e9`, `second_context = 0.0`).
  `pricing_only()` suppresses live init; `release_cusolvermp_workspace()` frees
  the up-to-2 GiB cached `d_workspace`. Never destroy `cusolverDn` handles
  (`cusolverDnDestroy` stalls XLA streams).
- **cuSOLVERMp LU `mb <= 1020` cliff & analytic workspace:** `lu_one_tile` is
  never used on square meshes $P_x = P_y \ge 4$. Relabeling $\Pi A \Pi^{\mathsf T}$
  caps `mb <= _LU_BLOCK_MAX = 1020 < 1024`, avoiding cuSOLVERMp 0.9.1's 7×
  `getrs` workspace cliff (1.88 GB vs 12.94 GB at `mb=1024`).
  `lu_workspace_bytes` uses analytic `lu_workspace_model` (`GETRS_DEFAULT_ROOM = 2 GiB`)
  — **never** vendor `bufferSize` (deadlocks libfabric). `lu_workspace_query`
  agrees cache hits and `post_getrs_room` epochs via `_agree_min_int`.
- **ELPA & rocSOLVER quirks (ROCm):** ELPA 2-stage is disabled (wrong vectors at
  $n \ge 47104$); `_last_row_coupled` avoids tail-block defects; OMP threads cap
  at `1` (c128) / `min(affinity, omp_max)` (f64). Padded/inert diagonal sentinels
  to rocSOLVER `zheevd` MUST be **distinct** (a repeated sentinel causes NaN
  eigenvectors with `info = 0`; [ROCm leg](../architecture/rocm_leg.md#batched-eigh)).

### Workspace queries and round-off tolerance {#roundoff}

`workspace_bytes_per_rank` reports external vendor scratch (cuSOLVERMp `eigh`
includes `+1.0 M` `d_A_col` in XLA `ScratchAllocator`, analytic upper bound
`3.5 M + 64 MiB` before context init; `panel_matmul` and ELPA return 0).
`roundoff_tol(n, dtype) = 64 * n * eps` (`ROUNDOFF_MARGIN = 64`) gates every
Hermiticity and backward-error check.

### Inside the ScaLAPACK handlers {#inside-the-scalapack-handlers}

In `src/ffi/cpp/scalapack/`: (1) `eigh_ffi.cc` floors `LWORK` at
`max(NB*(NB-1)/2, (NP0+MQ0)*NB) + NB^2 + 8*N` taking `max(query, formula)`
(undersized `LWORK` silently corrupts `Z` with `INFO=0`); (2) MKL `pzheevd`
rejects netlib minimums (`INFO=-16`), so a failed workspace query is fatal;
(3) `blacs_grid.h::scalapack_mkl_threads()` pins local MKL threads to
`min(mkl_get_max_threads(), 4)` to avoid MPI progress starvation.

## Adding a backend {#adding-a-backend}

1. Add `distrib_la/_<name>.py` (modelled on `_cusolvermp.py`), declaring donation, handle vs array return, and eigenvector normalization.
2. Register handler symbols in `distrib_la/loader.py` (`_{CUDA,ROCM,HOST}_TARGET_SYMBOLS`) and, if reached by LORRAX's loader, `src/ffi/common/ffi_loader.py`.
3. Update `distrib_la/resolve.py` (`BACKEND_CHOICES`, `_SPEC`, `_check_geometry`, `_DISTRIBUTED_DEFAULT`, `backend_module`) and `distrib_la/plan.py`'s `_IMPL`.
4. Add a real-mesh residual check in `services/distrib_la/bench/` and update the matrix above.
