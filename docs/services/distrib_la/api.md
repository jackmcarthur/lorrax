# distrib_la: the caller's API

`distrib_la` is LORRAX's single entry point for dense linear algebra on a 2-D
`('x', 'y')` device mesh: Hermitian eigensolves, Cholesky and LU solves, GEMMs
(SUMMA, active-range, and flattened-mesh), polar factors and spectral direction
cuts, tall-skinny CholQR2, distributed non-negative quadratics, per-leg local
solvers, and fixed-capacity active-subspace algebra. Which vendor library runs
underneath is [Backends](backends.md); fixed-capacity subspace algebra is
[Active subspace](subspace.md); service layering rules are
[the three levels](../../architecture/layers.md).

## What lives here & when to reuse it

Import **top-level names only** (`import distrib_la as dla`); importing
`distrib_la.<submodule>` from outside fails `tools/lint/test_layering.py`.

| Task | Function / class | Source module | Mesh sharding contract | Complexity / caveats |
|---|---|---|---|---|
| Planned `eigh`, `cholesky`, `solve_lu` | `plan`, `Plan`, `ensure_sharding` | `distrib_la.plan` | `P('x','y')` single or `P(None,'x','y')` stack; `w` replicated `P()` | Eager resolve, trace-safe call; `eigh`/`solve_lu` probe-checked; `DONATES` per op |
| Callback-free checked JIT | `checked_program`, `checked_shapes` | `distrib_la._result_check` | Caller-supplied `in_shardings` / `out_shardings` | Phase 1 runs first attempt only; phase 2 whole-chain retry compiles/runs only on failure; `.lower`/`.compiled`/`.runner`/`.finish` |
| Unified byte + speed routing & ledger | `decide_route`, `analytic_op_bytes`, `RouteDecision`, `routing_decisions`, `room_class`, `room_test` | `distrib_la.plan` | Shape/room arithmetic on `(op, nb, n, dtype, mesh, room)` | Zero throwaway compiles; models HBM wall + 2-D utilization/comm crossover; feeds `gwjax.out` `ROUTING SUMMARY` |
| Resident batch-layout ops | `batch_layout`, `local_batch`, `is_batch_layout` | `distrib_la._batch_reshard` | `P(('x','y'),None,...)`, $B_p = \lceil B/P\rceil P$ | One `all_to_all` over `('x','y')` each way; resident factors stay local across RHS calls |
| Eager face/staged GEMM | `matmul`, `resolve_matmul_backend`, `route_bytes`, `staged_fits` | `distrib_la.matmul` | `P('x','y')` or `P(None,'x','y')` | `batch_reshard` (default) moves whole matrices; `auto` runs `panel_matmul` (SUMMA) on every platform |
| Planned hot-loop / active-range GEMM | `gemm_plan`, `local_gemm_plan`, `GemmPlan`, `active_weights_on_load` | `distrib_la.matmul_plan`, `distrib_la._active_local` | Face `P(None,'x','y')`, axis `P(None,'x',None)`/`P(None,None,'y')`, or flat-col `P(None,None,flat)` | N,N only; `enable_active_range=True` uses zero-sync NVRTC/hipRTC device-bounds kernel on CUDA/ROCm, power-of-2 JAX panels on CPU |
| Bounded 2-D SUMMA & resident Gram | `panel_matmul`, `batch_gram`, `cuda_lhs_compiler_options`, `cuda_lhs_jit` | `distrib_la._panel_matmul` | `panel_matmul`: `P(None,'x','y')` square mesh; `batch_gram`: resident batch -> face | Streams $K$ in equal panels $\le K/p$; supports `bounds`, `weights`, `partner`, `transa`/`transb`; auto-enables CUDA LHS on multi-GPU top-level calls |
| Flattened-mesh projection & Gram | `project_out`, `column_norms`, `replicated_gram` | `distrib_la._column_panels` | Column face `P(None,None,flat)`; row slab `P(flat,None)` | `project_out` donates `Y` and streams column panels in place; `replicated_gram` sums in rank order via `lxkit.ordered_psum` |
| Polar factor & spectral direction cuts | `polar_factor`, `plan_polar_factor`, `PolarPlan`, `right_singular_vectors`, `leading_eigenvectors`, `leading_eigenvectors_above`, `retain_leading_eigenvectors` | `distrib_la.polar` | Face `P('x','y')`/`P(None,'x','y')` or batch `P(('x','y'),None,None)` | Polar uses $2n$ Hermitian dilation; direction cuts close boundary multiplets on device (`RetainedSpectrum` lazy host read) |
| Tall-skinny QR & low-rank subspace eigh | `chol_qr2`, `batched_chol_qr2`, `distributed_chol_qr2`, `batched_gram_right_svd`, `batched_hermitian_subspace_eigh` | `distrib_la.chol_qr` | Local `(..., m, n)` or `shard_map` row blocks | Two-pass CholQR2 with automatic Householder/TSQR fallback; self-certified subspace iteration with exact `eigh_local` fallback |
| Distributed non-negative SPD quadratic | `solve_nonnegative_quadratic` | `distrib_la.nonnegative` | `A` float64 `P('x','y')`; `b`, `x` on `P('x')` | Eager block principal pivoting over distributed LU; donates `A` and `b`; `GATE nonnegative_quadratic` |
| Per-leg rank-local dense solvers | `eigh_local`, `checked_local_eigh`, `native_eigh_jacobi`, `solve_local`, `lu_solve_local`, `tri_solve_local`, `svd_local`, `lstsq_local`, `lstsq_hessenberg_local` | `distrib_la.local_{eigh,lu,svd}`, `_result_check` | Rank-local arrays (no collectives) | Handles ROCm reflector + `rocSOLVER` batched eigh, `>2^31`-byte LU span block, and QR-SVD; bit-identical JAX defaults on CPU/CUDA |
| Face-pinned block glue | `face_sharding`, `on_face`, `hermitian_part`, `hermitian_block`, `join_columns`, `diagonal_like` | `distrib_la.blocks` | Concrete face `P(None,'x','y')` | Keeps eager block assembly on the face (avoids accidental replication) |
| Query-only workspace & tolerance | `workspace_bytes_per_rank`, `matmul_workspace_bytes_per_rank`, `local_eigh_workspace`, `local_lu_workspace`, `lu_workspace_{bytes,model,query}`, `eigh_stack_{bytes,proposal}`, `resharded_eigh_scratch`, `provider_contexts`, `roundoff_tol` | `distrib_la.workspace`, `distrib_la.tolerance` | Shape/dtype queries (no matrix allocation) | Collective when bootstrapping a vendor context; `roundoff_tol(n, dtype) = 64 * n * eps` |

**Not implemented (do not look for or re-invent silently):**
- No split `factor()` / `solve()` LU token surface (only fused `plan('solve_lu').batched` is exposed; split cuSOLVERMp `potrf`/`potrs` are backend-private).
- No `distributed` Cholesky backend on CPU or ROCm (use `native2d`, `batch_reshard`, or caller policy).
- No `contract_faces` (removed; use `panel_matmul`, `batch_gram`, or `local_gemm_plan`).
- No `slate` or `cublasmp` runtime providers (`slate` refuses by name; `cublasmp` in `matmul` routes to `panel_matmul`).
- No sub-mesh / partial-world FFI contexts (`Px * Py == jax.process_count()` required for all FFI routes).

## The mesh and the layouts

Every distributed call takes a `jax.sharding.Mesh` with axes `('x', 'y')` of
extents `P_x × P_y` (`P = P_x·P_y` devices). FFI routes require one JAX process
per device with process `x·P_y + y` on cell `(x, y)` (y-minor order). LORRAX
production meshes are square (`P_x = P_y = p`).

| layout | shape | `PartitionSpec` | per-rank piece |
|---|---|---|---|
| face, one matrix | `(n, n)` | `P('x','y')` | `(n/P_x, n/P_y)` |
| face, a stack | `(B, n, n)` | `P(None,'x','y')` | `(B, n/P_x, n/P_y)` |
| batch | `(B_p, n, n)` | `P(('x','y'),None,None)` | `B_p/P` whole matrices |
| axis (GEMM operands) | `A (q, m, k)`, `B (q, k, n)` | `P(None,'x',None)`, `P(None,None,'y')` | rows of A, columns of B, complete `k` |
| column face, flattened mesh | `(q, R, n)` | `P(None,None,flat)` | `n/P` complete columns |
| row slab, flattened mesh | `(n, m)` | `P(flat,None)` | `n/P` complete rows |

`flat` is every mesh axis, `('x','y')` or `('y','x')`; the first axis is major
in rank order ([the flattened mesh](#flat-mesh)). `B_p = ⌈B/P⌉·P` is the batch
padded to device count (pad rows are zero). Face extents must tile the mesh
(`n % P_x == n % P_y == 0`); the service never pads a matrix face because
padding changes the linear-algebra factor—pad before calling and slice
afterwards. Operands are `float64` or `complex128` (plus `float32`/`complex64`
in `local_lu` and `native2d` LU).

## Two phases and the promise {#contract}

Every planned entry point (`plan`, `gemm_plan`, `plan_polar_factor`,
`plan_subspace`, `plan_orthogonalization`) splits into two phases:

1. **Eager resolve** opens the native leg if needed, probes FFI handlers, reads
   `jax.process_count()`, warms CPU/MPI cliques when required, and checks mesh
   geometry. Hoist plans out of loops so context creation and compilation are
   amortized.
2. **Trace-safe call** runs inside an outer `jax.jit` or `lax.scan`, checking
   only operand dtype, rank, extent, and layout.

**Promise semantics.** A returned backend name means every guard passed
(vocabulary, platform, known-broken combination, compiled handler probe, process
coverage, mesh geometry, and divisibility of `n`), so calls cannot later fail
for availability or geometry reasons. Explicit requests refuse at resolve time
naming the failed guard and fix; only `auto` may demote, announced once on
rank 0. Refusals use standard `ValueError`, `RuntimeError`, `TypeError`, or
`NotImplementedError` (single-string constructible so callers can re-raise with
context).

## Dense factorizations: `plan` {#dense-factorizations}

```python
import distrib_la as dla

eigh = dla.plan("eigh", mesh, backend="auto", n=n, budget_bytes=room)  # eager
w, z = eigh.batched(a_stack, cut=1e-12)                                # trace-safe
```

`plan(op, mesh_xy, *, backend='auto', n=None, batched_route=None, budget_bytes=None, price_only=False) -> Plan`
resolves `op ∈ {'eigh', 'cholesky', 'solve_lu'}`.

- Without `budget_bytes`, `batched_route` defaults to `'batch_reshard'` (except
  when `solve_lu` resolves to `native2d` or a `distributed` request exceeds the
  one-device bound, where defaulted `batched_route` switches to `'auto'` so it
  does not pull an oversized matrix onto one device). With `budget_bytes` and
  `batched_route=None`, `batched_route` defaults to `'auto'` and the service
  decides each eigh stack ([the eigh-stack API](#eigh-stack)).
- Passing `budget_bytes=0` on an executing room-decided eigh plan refuses with
  `GATE distrib_la_room` unless wrapped in `RoomExhausted(stage, priced_bytes, available_bytes)`
  (from `room_or_exhausted`) or constructed with `price_only=True` (a pricing
  plan refuses execution with `GATE distrib_la_price_only`).

| member | operands / purpose |
|---|---|
| `Plan(A, *args)` | One matrix at `P('x','y')` (`eigh` → `(w, Z)`). Native `cholesky`/`solve_lu` raise `NotImplementedError` (caller owns native policy; use `batch_reshard`, `native2d`, or an FFI backend). |
| `Plan.batched(A_stack, *args, cut=None)` | Stack `(B, n, n)` at `P(None,'x','y')` (or `eigh` already in batch layout `P(('x','y'),None,None)`, solved locally with zero movement). |
| `Plan.native_fn` | Pure trace-safe closure (`native` eigh and `native2d` only) for callers inlining inside their own `jit`. |
| `Plan.decision(A, *args)` | Host-side `(backend, route, rounds)` tuple for caching programs without keying on room (refused on room-decided `eigh` plans; use `stack_route`). |
| `Plan.stack_route(shape, dtype, op='eigh', traced=True)` | Returns `StackRoute(route, per_rank, rounds, program_bytes, room)`. |
| `Plan.admits_local_batch(workspace_bytes, *, nb, n, dtype=complex128, room=None)` | Returns `(local_batch: bool, reason: str)` via `decide_route` for compound stages (`response_bank`, `tangential_reduction`). |
| `Plan.chunk_room(n, nrhs, nbytes)` / `Plan.lu_one_tile(n)` | Posts per-rank cuSOLVERMp `getrs` chunk room (default 2 GiB when unset) / queries whether cuSOLVERMp `solve_lu` uses one tile per rank vs relabeled block-cyclic. |
| `Plan.backend`, `.is_native`, `.batched_route`, `.route_for(...)`, `.known_route(...)`, `.mesh_bytes(...)`, `.describe()`, `.donates`, `.routing_decisions()` | Introspection and reporting; callers never branch on backend internals. |

**Conventions (identical on every backend).** Eigenvalues return ascending and
replicated (`P()`); eigenvectors return as columns (`A Z = Z diag(w)`) in the
input's face layout. `ensure_sharding(x, sharding)` is the sole reshard helper:
traced operands receive `with_sharding_constraint`; concrete arrays already
matching `(mesh, spec)` pass untouched without copying buffers (avoiding eager
`with_sharding_constraint` copies); mismatched concrete arrays move via
`lxkit.device_put_process_local`.

**Donation (`DONATES`) is declared per op, not per backend:** `eigh: ()`,
`cholesky: (0,)`, `solve_lu: (0, 1)`. Donated operands must be fresh values at
the call site.

**Mandatory result checking (`_result_check`).** Distributed solvers fail
silently (e.g., cuSOLVERMp 0.9.1 returning bad vectors with `status=0, info=0`
on zero-row blocks or near-zero clusters). Therefore:

- **Zero-row deflation (`deflate_zero_rows`):** Every eigh route replaces exact
  zero rows with distinct diagonal sentinels in `[-4b, -2b]` ($b$ the
  Gershgorin bound of live rows) and restores them as exact zero eigenvalues
  with unit vectors in ascending order (reordering columns over `'y'` via
  `lxkit.permute_rows_local` only when a live eigenvalue is negative).
- **8-probe backward-error check:** Every distributed eigh and every route-(c)
  eigh tests 8 fixed-seed Gaussian probe columns $X$ (rank-ordered reductions):
  $\lVert(AZ - Z\mathrm{diag}(w))X\rVert/(\lVert A\rVert\lVert X\rVert)$ and
  $\lVert(Z^\dagger Z - I)X\rVert/\lVert X\rVert \le \mathrm{roundoff\_tol}(n,\mathrm{dtype}) = 64\,n\,\varepsilon$.
  Pass `cut=c` (`Plan.batched(A, cut=c)`) to check only kept columns
  $w > c\max(w)$ ("check what you use"). On failure, the retry chain steps
  through: (on cuSOLVERMp) unshifted at smaller `retry_block`, shifted
  $A + sI$ ($s = \lVert A_{\mathrm{live}}\rVert_F$) with Newton–Schulz polar
  re-orthonormalization (up to 12 GEMM steps), shifted at `retry_block`, and
  finally a gathered local solve when `_gathered_admitted` fits
  `GATHERED_EIGH_BYTES` (64 MiB) or the plan's `budget_bytes`.
- **Pre-solve LU sketch:** Distributed `solve_lu` sketches $A^\dagger W$ and
  $W^\dagger B$ before donation and checks
  $\lVert W^\dagger(AX - B)\rVert/(\sqrt{k}(\lVert A\rVert\lVert X\rVert + \lVert B\rVert)) \le 64\,n\,\varepsilon$
  (no retry since operands are consumed).
- **Failure contract & `checked_program`:** Unrepaired failures return
  NaN-poisoned outputs on every rank; eager calls and `checked_program` print
  notices on rank 0 stderr and raise `GATE distrib_la_result_check`.
  `checked_program(fn, mesh, out_shardings, in_shardings=None, compiler_options=None, donate_argnums=())`
  splits compilation into two callback-free executables: the first holds only
  each solve's first attempt (returning a mesh-reduced failure flag and error
  tables; never donates); only if the flag fires does the whole-chain backup
  run (all retries on the whole mesh, receiving `donate_argnums`). Use
  `call.lower(*args)` (lowers whole-chain retry), `call.compiled(*args)`
  (caches first executable + runner), `call.runner(first_exe, retry=retry_exe)`,
  `call.finish(args, result)`, and `checked_shapes(fn, *args, with_eighs=False)`.

### How a stack runs: the batched routes {#batched-routes}

`Plan.batched_route` is the single selector for executing a `(B, n, n)` stack:

- **(a) `scan` (`ROUTE_SCAN`):** `lax.scan` (`BATCHED_SCAN_UNROLL = 1`) over
  the single-matrix entry, compiled and cached per `(op, backend, mesh, signature)`.
- **(b) `backend_batched` (`ROUTE_BACKEND_BATCHED`):** The backend's stacked
  entry — cuSOLVERMp batched `eigh` (async device `infos[nq]`, zero
  `cudaStreamSynchronize`), `potrf`, and `solve_lu` (row-major per-q transpose
  for `nq > 1`); ELPA batched 1-stage `eigh` (O(1) single-matrix workspace);
  ScaLAPACK batched `eigh` and `solve_lu`; `one_device`; `native2d`; and native
  `jnp.linalg.eigh`. All three distributed eigh backends now take route (b).
- **(c) `batch_reshard` (`ROUTE_BATCH_RESHARD`):** Moves the stack from face to
  batch layout, runs the rank-local native kernel on $\lceil B/P\rceil$ whole
  matrices per device, and moves outputs back to the face. No distributed
  vendor library is called.

Public selection is `BATCHED_ROUTE_CHOICES = ('auto', 'batch_reshard')`
(`BATCHED_ROUTE_DEFAULT = 'batch_reshard'`). `'auto'` picks (b) when the
backend has a stacked entry and (a) otherwise.

**Route (c)'s exchanges (`_batch_reshard.py`).** Forward and inverse moves live
inside one `shard_map` so GSPMD never lowers them as replicate-then-partition:

- `_face_to_batch` runs **one** volume-preserving `all_to_all` over `('x', 'y')`
  (`split_axis=0, concat_axis=0, tiled=True`) plus a local reshape/transpose,
  moving each byte across the network once (replacing the older two-pass `x`
  then `y` move). `_batch_to_face` is its literal inverse.
- For `solve_lu`, `_face_to_batch_pair` concatenates `A` and `B` along column
  axis 2 so both operands cross in **one** `all_to_all`.
- Multi-round stacks (`reshard_rounds_call`, `rounds >= 2`, `shifted=False`)
  inline fetch, local compute, and writeback into one outer `shard_map` with a
  1-stage software-pipelined `lax.scan` (halving micro-slice width when
  `local_share >= 2` so peak HBM stays at or below the non-pipelined route).
- Ragged batches are zero-padded to $B_p$; synthetic rows never enter Cholesky
  or LU (full ranks run one vectorized batched call; at most one partial rank
  loops over its real prefix) and enter local eigh as exact zero matrices.
- Eigenvalues replicate via device `all_gather`; nothing crosses the host.
- **Batch-layout input:** An eigh stack already at `P(('x','y'),None,None)`
  solves rank-locally with zero movement in `B/P` slabs through **one**
  canonical `(P, N, N)` executable (`batch_layout_eigh_call`), avoiding
  recompiles across varying `B = P, 2P, ...`.
- **Keywords:** `block_size` (and `compute_evecs` on eigh) are dropped at the
  route-(c) boundary; unknown keywords raise `TypeError`.

### The eigh-stack API {#eigh-stack}

Pass the caller's per-rank room beside its live set:
`plan('eigh', mesh, n=n, backend=request, budget_bytes=room)`. Under
`linalg = local` or `auto`, `request='auto'` resolves the platform's capacity
eigh (`resolve_eigh_capacity`); if none exists on the mesh, the plan stays
native, runs route (c) wherever it fits, and refuses with
`GATE eigh_capacity_route` (`Plan.require_capacity`) only at a stack that needs
the whole mesh.

**Unified byte + speed routing (`decide_route` & `analytic_op_bytes`).** All
three legs (CUDA, ROCm, CPU) share one closed-form model with zero hardcoded
matrix-dimension thresholds, zero throwaway XLA compiles, and zero cross-rank
exchanges:

- **Analytic working set (`analytic_op_bytes`):** per local whole matrix,
  `8 * n^2 * item` for `eigh`/`normal_eigh`/`checked_eigh` (`BATCH_EIGH_TILES`),
  `(3 * n^2 + 2 * n * width) * item` for `solve_lu` (`ONE_DEVICE_LU_TILES = 5`
  when `width == n`), and `4 * n^2 * item` for `cholesky`/`matmul`
  (`CHOLESKY_LOCAL_TILES`). Stack queries (`include_face=True`) add the face
  output `ceil(nb * n_pad * width * item / P)` and admitted gathered-retry scratch.
- **Hard HBM wall + op-/interconnect-aware 2-D crossover (`_speed_prefers_distributed`):**
  For a stack of `nb` matrices on `P` ranks, local-batch GPU utilization is
  $u = \mathrm{nb} / (\lceil \mathrm{nb}/P\rceil P)$ and 2-D distributed
  efficiency is $\eta_{\mathrm{mp}} = 1 / (1/\eta_0 + L_{\mathrm{bw}}/L + (L_{\mathrm{lat}}/L)^2)$
  with local effective tile $L = n\,f_{\mathrm{dt}}/\sqrt{P}$ ($f_{\mathrm{dt}} = 1$
  for `complex128`, $0.5^{2/3}$ for real `eigh`, $0.5$ otherwise) and op-,
  backend-, and single-vs-multi-node-aware $(\eta_0, L_{\mathrm{bw}}, L_{\mathrm{lat}})$
  (single-node `P <= 4`, `n < 4096` stays on `local-batch` when it fits `room`).
  When $\mathrm{nb} \ge P$ or $u \ge \eta_{\mathrm{mp}}$, `local-batch` (route (c))
  wins in the fewest rounds fitting `room` (falling back to the whole-mesh
  provider only when even 1 whole matrix/rank exceeds `room`). When
  $\mathrm{nb} < P$ and $u < \eta_{\mathrm{mp}}$, `distributed-face` wins on
  speed if a whole-mesh provider is available and fits `room`. Without `room`,
  `local-batch` is admitted while single-round working set fits
  `ANALYTIC_TILE_BYTES` (2 GiB) and speed does not prefer distributed.
- **Runtime admission & pricing:** `eigh_stack_bytes(plan, shape, dtype, phase='all')`
  and `Plan.mesh_bytes` use closed-form analytic bytes plus the provider's
  native workspace query (`local_eigh_workspace` / `workspace_bytes_per_rank`).
  Eager route-(c) calls still verify the actual compiled executable plus
  `local_eigh_workspace` against `lxkit.memory.room`, doubling rounds via
  `eigh_rounds(nb, ranks, start)` if over budget.
- **Unified ledger:** Every routing decision is captured in
  `routing_decisions()` / `Plan.routing_decisions()` (resettable via
  `reset_routing_decisions()`; manual entries via `record_routing_decision`),
  which `gw.production_report` formats as the `ROUTING SUMMARY` table.
  `new_stack_routes()` feeds per-stage log lines.

### Resident operands: `batch_layout` and `local_batch`

Place a reused factor in batch layout once so only right-hand sides move:

```python
F_b = dla.batch_layout(F_face, mesh)                       # once: (B_p, n, n)
run = dla.local_batch(lambda F, Z: F @ Z, mesh, resident=(0,))
X = run(F_b, Z_face)                                       # per call: Z moves, F stays
```

`batch_layout(a, mesh)` converts a `P(None,'x','y')` face stack (one
`all_to_all` over `('x','y')`) or a replicated array (local slice) to
`P(('x','y'),None,...)` with $B_p = \lceil B/P\rceil P$ rows. `local_batch`
accepts `resident=(...)`, `out_layout='face'|'batch'` (`'batch'` skips the
inverse exchange), and `nbatch` (when all operands are resident). Concrete
operands declared resident must satisfy `is_batch_layout(a, mesh)` or refuse
before tracing.

## Matrix products

| entry | use when | phases |
|---|---|---|
| `matmul` | eager product of any `(transa, transb, alpha, beta)` shape | resolves per call |
| `gemm_plan` / `local_gemm_plan` | fixed N,N shape called repeatedly inside `jit`/`scan` (Green builds, Σ projections) | eager plan, trace-safe call |
| `panel_matmul`, `batch_gram` | face products whose contraction axis must never be gathered whole on one rank | trace-safe, no vendor context |
| `project_out`, `column_norms`, `replicated_gram` | flattened-mesh column faces & row slabs (centroid sketch select) | trace-safe, no vendor context |

### `matmul`

`matmul(A, B, C=None, *, mesh, alpha=1.0, beta=0.0, transa='N', transb='N', backend='auto', batched_route='batch_reshard', budget_bytes=None)`
computes $D = \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C$ with
$\mathrm{op} \in \{N, T, C\}$. Operands are both rank 2 (`P('x','y')`) or both
rank 3 (`P(None,'x','y')`); every face must tile the mesh. `C` may be omitted
only when `beta == 0`; real operands refuse complex `alpha`/`beta`.

- `batched_route='batch_reshard'` (default): one `all_to_all` over `('x','y')`
  each way around local `jnp.matmul` (`backend='off'` is provider-free and works
  on non-square meshes).
- `batched_route='auto'`: runs `panel_matmul` (2-D SUMMA) on every platform for
  every backend except `'off'` (square mesh required). With `budget_bytes`,
  `staged_fits` delegates to `decide_route` (comparing `route_bytes` against
  room and 2-D utilization crossover) to choose staged vs `panel_matmul`.

### `gemm_plan`

`gemm_plan(mesh, *, m, k, n, nq, dtype, backend='auto', alpha=1.0, beta=0.0, layout='face', reduction_axis=None, out_spec=None, enable_active_range=False, warmup=True) -> GemmPlan`
fixes one N,N shape $D_q = \alpha A_q B_q + \beta C_q$ (`A (nq,m,k)`,
`B (nq,k,n)`, `D (nq,m,n)`). `GemmPlan(A, B, C=None, *, out=None)` is
trace-safe and refuses implicit reshards of concrete operands. `out=` is legal
only when `beta == 0` (mutually exclusive with `C`). `backend='off'` refuses.

| `layout` | operands | contraction |
|---|---|---|
| `'face'` | all `P(None,'x','y')`; `m % P_x`, `k % P_x`, `k % P_y`, `n % P_y` | `panel_matmul` wrapped in `cuda_lhs_jit(mesh)` (compiles on first call) |
| `'axis'` (`local_gemm_plan`) | `A (q,m_X,k)`, `B (q,k,n_Y)`, `D (q,m_X,n_Y)` (default `P(None,'x','y')`); also `out_spec=P(None,'x',None)`, `P(None,None,'y')`, or flat-col `P(None,None,('x','y'))`/`P(None,None,('y','x'))` | rank-local dot (or local dot + `ordered_psum_scatter` when `reduction_axis ∈ {'x','y'}` with two-axis output); `warmup=True` compiles eagerly |

### Active ranges {#active-ranges}

With `enable_active_range=True` (supported on `'face'` plans and `'axis'` plans
with replicated `K` and two-axis output `P(None,'x','y')`, $K < 2^{31}$):

```python
D = plan.active_range(A, B, lo, hi, C=None, *, out=None, weights=None, conj_b=False)
prepared = plan.prepare_active_range(lo, hi)  # validates eager bounds once
D = prepared(A, B, C=None, *, out=None, weights=None)
```

Computes $D_q = \alpha\,(A_q\,\mathrm{diag}(w_q))_{:,lo:hi}\,\mathrm{op}(B)_{q,lo:hi,:} + \beta C_q$
with fixed array shapes and zero interval-sized allocation.

- `lo`, `hi` are replicated integer scalars or `(nq,)` arrays with
  $0 \le lo \le hi \le K$. Invalid Python ints raise eagerly; invalid traced
  bounds return all-NaN (never silently clamp).
- `weights` `(nq, K)` requires a complex plan when complex. `conj_b=True`
  conjugates `B` on load in the device kernel (no `conj(B)` copy;
  `active_weights_on_load(platform)` reports whether weights fuse on load).
- **Zero host sync on GPU:** Both CUDA and ROCm run `ACTIVE_LOCAL_ROUTE = 'device'`
  (`lorrax_active_gemm_device` / `lorrax_active_gemm_device_out`, NVRTC/hipRTC
  DMMA/MFMA f64 kernels reading bounds on the device); CPU runs power-of-two
  `lax.switch` JAX dot panels ([Backends § GEMM](backends.md#gemm-providers-and-active-range-kernels)).
- `prepare_active_range(lo, hi)` eagerly validates bounds into constant `int32 (nq, 2)`
  and returns a trace-safe callable over the same compiled active kernel.

### Bounded face products: `panel_matmul` {#bounded-face-products}

`panel_matmul(a, b, *, mesh, panel_bytes, bounds=None, weights=None, partner=False, transa='N', transb='N', compiler_options=None)`
computes $A B$ on a square `p × p` mesh for `P(None,'x','y')` faces (`m, k, n`
multiples of `p`) as a batched 2-D SUMMA inside one `shard_map`:

- **Bounded interleaved panels:** Each panel gathers `w` local columns from
  every owner block (`p * w <= k/p`, two live panels within `panel_bytes`),
  with all batch rows `q` sharing one `all_gather` per panel. No rank ever
  holds a contraction-complete panel. The last panel clamps its slice inside
  the tile and zeroes overlap columns in `A`, giving one uniform `lax.scan`
  whose HLO is mesh-invariant for `n_panel >= 4`
  ([dense linear algebra §3](../../architecture/dense_linear_algebra.md#the-panel-loop)).
- **Accumulation:** With `bounds`, local products use the active-range kernel
  (zero dead-band flops). Without `bounds` and with `n_panel >= 3` on GPU,
  panels after the first accumulate in place (`beta=1`) via
  `lorrax_cublas_local_prepared_active_range_gemm` (compile-time bounds attr,
  zero host sync, avoiding XLA's extra output-tile add).
- **Options:** `weights (q, k)` scale `A` slices before gathering; `partner=True`
  also returns $\bar A\,\mathrm{diag}(w)\,\bar B$ from the same panel exchange;
  `transa`/`transb ∈ {'N','T','C'}` (without `weights`/`partner`) move each tile
  across the grid diagonal via one `ppermute` + local transpose.
- **CUDA latency hiding:** On multi-GPU CUDA meshes (`p > 1`, `n_panel > 1`),
  top-level calls with `compiler_options=None` automatically enable
  `xla_gpu_enable_latency_hiding_scheduler=True` (`cuda_lhs_compiler_options`,
  `cuda_lhs_jit`) to overlap prefetched gathers with GEMMs; ROCm, CPU, and
  nested traces keep LHS off (avoiding RCCL async-collective deadlocks and
  JAX's top-level-only option rule).

**`batch_gram(b, weights, bounds, *, mesh, nbatch, right=None, partner=False)`**
contracts resident batch-layout factors `b (B_p, m, K)` (and `right` `c` or `b`)
with `weights (B_p, K)` and `bounds (B_p, 2)` rank-locally via the active-range
kernel (fusing weights and `conj_b` on load) and exchanges only `W` (and its
partner if `partner=True`) back to `P(None,'x','y')`.

### The flattened mesh: `project_out`, `column_norms`, `replicated_gram` {#flat-mesh}

No vendor context is created; local products are XLA dots (`Precision.HIGHEST`).

- **`project_out(Y, Q, n_valid=None, *, mesh, panel_bytes, spec, chunk=128, norms=True)`:**
  Updates column face `Y (q, R, n)` at `spec = P(None, None, flat)` **in place
  (donated)** by $Y \leftarrow (1 - Q_m Q_m^\dagger)\cdots(1 - Q_1 Q_1^\dagger)Y$
  for replicated `Q (q, R, t)` (`t % chunk == 0`, `n_valid` optional traced
  live width), streaming each rank's `n/P` columns in panels of at most
  `panel_bytes` inside one `shard_map` so no second copy of `Y` is allocated.
  With `norms=True`, also returns `d (q, n)` real at `P(None, flat)`.
- **`column_norms(Y, *, mesh, panel_bytes, spec)`:** Same streamed squared
  norms `d (q, n)` without donating `Y`.
- **`replicated_gram(a, b=None, *, axes, mesh=None)`:** Returns $a^\dagger b$
  replicated on every rank for row slabs split over `axes`, summing rank
  partials in deterministic rank order via `lxkit.ordered_psum`. Pass
  `mesh=None` inside a `shard_map` on `(n/P, m)` slabs, or `mesh` in global
  view at `P(axes, None)`.

## The polar factor and spectral directions

- **`polar_factor(A, mesh, *, backend='distributed', rcond=None) -> (L, s)`**
  and **`plan_polar_factor(mesh, *, n, backend='distributed', rcond=None, batched_route='auto') -> PolarPlan`:**
  Diagonalize the $2n \times 2n$ Hermitian dilation
  $H = \begin{pmatrix}0 & A \\ A^\dagger & 0\end{pmatrix}$ via one planned eigh
  (never forming $A^\dagger A$), returning the partial isometry
  $L = \sum_{\sigma_i > \mathrm{rcond}\,\sigma_{\max}} u_i v_i^\dagger$ at
  `P('x','y')` and descending replicated singular values `s (n,)` (`rcond=None`
  uses $n\varepsilon$). Refuses non-divisible `n` and implicit reshards. Hoist
  `plan_polar_factor` out of loops; `PolarPlan.batched(A)` solves `(B, n, n)`
  stacks via route (c) or `checked_program` on the distributed eigh stack.
- **`right_singular_vectors(W, tau, *, eigh_plan, column_extent, multiplet_tol=1e-6, real_rows=None, max_rank=None)`:**
  Right singular directions with $\sigma/\sigma_{\max} > \tau$ from the normal
  matrix $W^\dagger W$ (refuses $\tau^2 < 10^4 m\varepsilon$; on cuSOLVERMp
  solves $I + G/\lVert G\rVert_F$ and checks only kept columns). Accepts face,
  rank-$\ge 3$ face stacks, or batch layout `P(('x','y'),None,None)`.
- **`leading_eigenvectors(W, r, *, eigh_plan, column_extent, multiplet_tol=1e-6, real_rows=None, rcond=None)`:**
  Leading `r` (scalar or per-row) eigenvectors of Hermitian `W` (verified
  finite and Hermitian to `roundoff_tol` in one fused device check before
  solving).
- **`leading_eigenvectors_above(perp, top, cutoff, *, real, eigh_plan, column_extent, multiplet_tol=1e-6, real_rows=None)`:**
  Tangential partner cut in one call: retains eigenvectors of `perp` with
  $\lambda > \mathrm{cutoff}^2 \max\lambda(\mathrm{top})$ on rows `i < real`
  (checking only columns above $0.5\,\mathrm{cutoff}^2\max\lambda$ and verifying
  $\max\lambda(\mathrm{perp}) \le \max\lambda(\mathrm{top})$ with
  `GATE partner_cut_check_cover`), returning `(Q_or_None, counts)`.
- **`retain_leading_eigenvectors(Q, values, r, *, mesh, column_extent, multiplet_tol=1e-6, real_rows=None)`:**
  Narrows a `leading_eigenvectors` output with no new eigensolve.

All spectral cuts agree on device-0 bits on device (`_agree_kernel`), close any
boundary multiplet (relative gap $\le \mathrm{multiplet\_tol}$), and transfer
only one small int64 count/status word to the host; returned spectra are lazy
`RetainedSpectrum` handles whose values cross to host only if accessed.

**`real_rows` is batch-layout-only.** Passing a non-`None` `real_rows` to
`right_singular_vectors`, `leading_eigenvectors`, `leading_eigenvectors_above`,
or `retain_leading_eigenvectors` on a `'face'` stack (`P(None,...,'x','y')`)
raises `ValueError("real_rows applies to a batch-layout stack only")`. Callers
that accept both layouts must enforce strict `face -> None` polarity (e.g.,
`real_rows=(None if is_face_stack(W) else real)`; enforced statically by
`tools/lint/test_wave32_canonical_guards_lint.py` Rule 10E.1).

## Tall-skinny QR, subspace eigh, and non-negative quadratics

### `chol_qr` (backend-neutral pure JAX)

- **`chol_qr2` / `batched_chol_qr2(A, *, rcond=None, return_r=True)`:** Two-pass
  Cholesky-QR on `(..., m, n)` ($G = A^\dagger A = L L^\dagger$, $Q = A L^{-\dagger}$)
  using batched GEMMs, small Cholesky, and `triangular_solve`, with automatic
  per-matrix `lax.cond` fallback to `jnp.linalg.qr` when ill-conditioned or
  rank-deficient (achieving $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$).
- **`distributed_chol_qr2(rows, axes, *, fallback_qr=None, rcond=None)`:**
  Inside `shard_map`, reduces only the `(width, width)` Gram via
  `lxkit.ordered_psum` so every rank enters the exact TSQR fallback
  synchronously when ill-conditioned.
- **`batched_gram_right_svd(Y)`:** Descending `(s, V_r)` of tall-skinny
  `(..., m, k)` via `eigh_local(Y^H Y)`.
- **`batched_hermitian_subspace_eigh(A, width, *, oversample=None, n_power=2, tol=1e-12, max_iter=48, rcond=None, multiplet_tol=1e-6, seed=20261204, active_mask=None, fallback_to_eigh=True, return_subspace=False, return_converged=False)`:**
  Deterministic block subspace iteration for the top `width << n` eigenpairs of
  Hermitian stacks, self-certifying boundary multiplets + guard eigenvalue and
  falling back cleanly to exact `eigh_local` on any uncertified row.

### Non-negative quadratics (`solve_nonnegative_quadratic`)

`solve_nonnegative_quadratic(a, b, *, mesh, n_logical, maxiter=None)` minimizes
$\tfrac12 x^{\mathsf T} A x - b^{\mathsf T} x$ subject to $x \ge 0$ for real
float64 SPD `a (n_pad, n_pad)` at `P('x','y')` and `b (n_pad,)` on `P('x')`
(variables past `n_logical` fixed to zero). Eager iterative block principal
pivoting (default `maxiter = 20 * n_logical`) over `checked_program` +
distributed LU; **donates both `a` and `b`**. Inactive rows/columns become an
identity block on the face (no submatrix gather); only scalar KKT stats cross
to Python. Refuses non-convergence or residual failure with
`GATE nonnegative_quadratic`.

## Face-pinned block glue

Eager slicing/concatenation/`a + a^H` of concrete face arrays replicates them.
These helpers compile one elementwise program with `out_shardings` pinned to
the operand's face (traced or unsharded operands call the plain function):
`hermitian_part(a)`, `hermitian_block(block, off, corner)`,
`join_columns(a, b)`, `diagonal_like(values, like)`,
`on_face(fn, out, *operands, **static)`, and `face_sharding(array)`.

## Workspace queries {#workspace}

Query-only accounting for native scratch allocated **outside** XLA's compiled
buffers (accepts `float64` / `complex128` only; allocates no matrices):

- `workspace_bytes_per_rank(plan, op, shapes, dtype, *, checked=False)`:
  External vendor scratch per rank for a `Plan` or `GemmPlan`. On CUDA, returns
  the aligned cuSOLVERMp `syevd` workspace query (max over default and
  `retry_block`; on `linalg=local|auto` without an open cuSOLVERMp context,
  returns the `cusolverDn` upper bound without bootstrapping NCCL) or `copies *`
  cuSOLVERDn query for local/route-(c) eigh; `panel_matmul` returns 0. On ROCm,
  returns `local_eigh_workspace` for local eigh (0 for qualified native batched
  calls whose arena is an explicit XLA output) and 0 for ELPA (its pool +
  rocBLAS regions are explicit XLA outputs). `checked=True` also covers an
  admitted gathered retry's local scratch.
- `matmul_workspace_bytes_per_rank(mesh, shapes, dtype, *, backend='auto', batched_route='batch_reshard')`:
  Same query for eager `matmul`.
- `local_eigh_workspace(mesh, share, n, dtype, *, batched=False)` and
  `local_lu_workspace(mesh, n, dtype)`: External native scratch for rank-local
  eigh / CUDA `cusolverDngetrf`.
- `lu_workspace_model(n, px, py, itemsize=16, room=None)`,
  `lu_workspace_bytes(mesh, n, dtype, room=None)`, and
  `lu_workspace_query(mesh, n, nrhs, dtype, cap, room=None)`: Shape-only
  cuSOLVERMp LU workspace model (no vendor call) and collective native size
  query at posted `getrs` cap.
- `eigh_stack_bytes(plan, shape, dtype, phase='all')`,
  `eigh_stack_proposal(mesh, shape, dtype)`, and
  `resharded_eigh_scratch(plan, batch, eigensystems)`: Analytic stack pricing
  and extra scratch for checked route-(c) eighs.
- `provider_contexts(plan, *, route_decision=None)`: Returns `lxkit.memory.Term`
  for extra vendor-grid context allowance (0 for pure-JAX, `one_device`,
  `local_batch`, and panel routes).

## Round-off tolerance {#roundoff}

`roundoff_tol(n, dtype=complex128)` is `ROUNDOFF_MARGIN * n * eps(dtype)` with
`ROUNDOFF_MARGIN = 64`. Every Hermiticity and backward-error gate compares
against it so round-off growth at large $n$ ($n \gtrsim 4500$) never triggers a
false refusal.

## Vocabulary and introspection

| name | purpose |
|---|---|
| `BACKEND_CHOICES`, `EIGH_BACKENDS`, `CHOLESKY_BACKENDS`, `LU_BACKENDS`, `OPS`, `NATIVE`, `NATIVE2D`, `ONE_DEVICE`, `MATMUL_BACKEND_CHOICES`, `BATCHED_ROUTES`, `BATCHED_ROUTE_CHOICES`, `BATCHED_ROUTE_DEFAULT`, `BATCHED_SCAN_UNROLL`, `DONATES` | Vocabularies importable without any native `.so` |
| `analytic_op_bytes`, `analytic_single_matrix_bytes`, `decide_route`, `RouteDecision`, `ANALYTIC_TILE_BYTES`, `SINGLE_MATRIX_DISTRIBUTE_BYTES`, `BATCH_EIGH_TILES`, `ONE_DEVICE_LU_TILES`, `CHOLESKY_LOCAL_TILES`, `one_device_max_n`, `one_device_round_n`, `size_route_note`, `eigh_rounds`, `RoomExhausted`, `room_or_exhausted` | Unified analytic byte/speed routing and room-exhaustion primitives |
| `RoutingDecision`, `record_routing_decision`, `routing_decisions`, `reset_routing_decisions`, `new_stack_routes` | Unified routing ledger for `gw.production_report` (`ROUTING SUMMARY`) |
| `resolve_backend`, `list_backends`, `resolve_matmul_backend`, `backend_module` | Raising resolver, never-raising startup report, and backend module seam |
| `COMPLEX_EIGH_ROUTE`, `eigh_route`, `LOCAL_LU_ROUTE`, `local_lu_routes` | Per-leg local-eigh / local-LU route tables and introspection (e.g., ROCm reflector eigh, rocSOLVER LU/TRSM) |
| `mesh_key`, `mesh_platform`, `mesh_is_cpu`, `dial_key`, `probe_target`, `has_target` | Stable cache keys (never use `id(mesh)` unless value retains mesh) and absent-vs-broken FFI probes |
| `room_class(cache, key, room, build)`, `room_test(test, room)` | Memoize program/route choices across rooms that pass identical price-vs-room predicates |

## Rules for callers

- **No `jnp.linalg.svd` or `eigh(A.H @ A)` at consumers:** use `polar_factor` /
  `plan_polar_factor` or `right_singular_vectors` / `batched_gram_right_svd`.
- **No Python loops over the batch axis:** use `Plan.batched`.
- **No backend selection from `os.environ`:** the `linalg` deck dial selects;
  environment variables only grant library capability.
- **No eigenvector comparison across meshes:** compare eigenvalues or
  gauge-invariant contractions ($Z\,\mathrm{diag}(w)\,Z^\dagger$, projectors).
- **No branching on `plan.backend` or swallowing refusals:** an explicit
  unavailable backend must fail loudly.
