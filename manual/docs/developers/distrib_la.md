# distrib_la

`import distrib_la as dla` Dense linear algebra on the `('x','y')` device mesh: Hermitian eigensolves, LU and Cholesky solves, planned GEMMs, polar factors, local solvers, and fixed-capacity iterative-eigensolver subspaces.
{: .page-summary }

Every dense matrix factorization, large GEMM, and iterative-subspace kernel in LORRAX runs through `distrib_la` rather than calling `jnp.linalg` on sharded operands. Callers specify an operation, mesh, and optional per-rank memory budget; the service selects a provider (`cuSOLVERMp`, `ELPA`, `ScaLAPACK`, `rocSOLVER`, `native2d`, `one_device`, or pure JAX), verifies mesh and library preconditions eagerly, and returns outputs in uniform layout and conventions across platforms.
{: .lead }

<div class="glance" markdown>

Import
:   `import distrib_la as dla` (top-level names only)

Depends on
:   JAX, NumPy, [`lxkit`](lxkit.md); LORRAX native FFI libraries (optional)

Devices
:   CPU, CUDA, and ROCm tested. Operands `float64` or `complex128`

Used by
:   GW, BSE, ISDF, NSCF, H-transform, Berry-curvature links ([below](#consumers))

</div>

## Mesh and layouts {: #layouts }

Every distributed call takes a `jax.sharding.Mesh` with axes `('x','y')` of extents $P_x \times P_y$ ($P = P_x P_y$ devices; LORRAX uses square meshes $P_x = P_y = p$). FFI backends require one JAX process per device with process $x P_y + y$ on cell $(x, y)$ because each vendor library builds its own MPI or NCCL grid from process ranks; pure-JAX (`native`, `native2d`, `one_device`) routes do not.

| layout | shape | `PartitionSpec` | per-rank shard |
|---|---|---|---|
| face, single matrix | `(n, n)` | `P('x','y')` | `(n/P_x, n/P_y)` |
| face, stack | `(B, n, n)` | `P(None,'x','y')` | `(B, n/P_x, n/P_y)` |
| batch | `(B_p, n, n)` | `P(('x','y'),None,None)` | `B_p/P` whole matrices |
| axis (GEMM operands) | `A (q, m, k)`, `B (q, k, n)` | `P(None,'x',None)`, `P(None,None,'y')` | rows of `A`, columns of `B`, complete `k` |

Here $B_p = \lceil B/P \rceil P$ with zero pad rows. Face extents must divide both mesh axes (`n % P_x == n % P_y == 0`). `distrib_la` never auto-pads faces because padding alters factorizations: pad yourself (zero rows, or distinct negative sentinel diagonals for `eigh`) and slice the output by count.

## Two-phase contract {: #contract }

Planned entry points (`plan`, `gemm_plan`, `plan_polar_factor`, `plan_subspace`) split work into:

1. **Eager resolution (outside `jit`, hoisted out of loops).** Opens the native library, probes the handler, reads `jax.process_count()`, and validates vocabulary, platform, mesh geometry, and divisibility (when `n` is supplied). Once resolution returns a backend, availability and geometry cannot fail at call time. Explicit backend requests that fail any guard raise immediately; only `auto` may fall back (announced once on rank 0).
2. **Trace-safe call (inside `jit` or `lax.scan`).** Checks only operand dtype, rank, and shape.

Invalid arguments or unsatisfied guards raise `ValueError`; missing handlers or unloadable libraries raise `RuntimeError`; unsupported call forms raise `TypeError` or `NotImplementedError`. Every exception takes one string argument, so callers can re-raise `type(exc)(context + str(exc))`.

## Dense factorizations: `plan` {: #plan }

```python
plan(op, mesh_xy, *, backend="auto", n=None, batched_route=None,
     budget_bytes=None, price_only=False) -> Plan
```

| argument | meaning |
|---|---|
| `op` | `"eigh"`, `"cholesky"`, or `"solve_lu"` (`OPS`) |
| `mesh_xy` | `('x','y')` mesh |
| `backend` | name from `BACKEND_CHOICES[op]` ([backends](#backends)); default `"auto"` |
| `n` | optional matrix extent; checks mesh divisibility at resolve time before arrays exist |
| `batched_route` | `"batch_reshard"` (default without `budget_bytes`) or `"auto"` ([batched routes](#batched-routes)); omit when passing `budget_bytes` |
| `budget_bytes` | free per-rank device memory (`int` or `RoomExhausted`, identical across ranks) for analytic capacity and speed routing ([below](#eigh-room)) |
| `price_only` | resolve only for workspace and byte queries without preparing execution contexts |

The returned `Plan` exposes:

| `Plan` member | signature / role |
|---|---|
| `Plan(A)` / `Plan(A, B)` | single face matrix at `P('x','y')`: `eigh` → `(w, Z)`, `cholesky` → factor, `solve_lu` → `X` |
| `Plan.batched(A, *args, cut=None)` | stack `(B, n, n)` at `P(None,'x','y')` (or batch layout for `eigh`) |
| `Plan.native_fn` | trace-safe math closure (native backends only) for embedding in a caller's `jit` |
| `Plan.decision(A, *args)` | host-side `(backend, route, rounds)` key for caching compiled programs |
| `Plan.stack_route(shape, dtype)` | resolved `StackRoute` for an `eigh` stack under `budget_bytes` |
| `.backend`, `.is_native`, `.batched_route`, `.route_for(shape, dtype)`, `.describe()`, `.donates` | resolved metadata |

**Conventions.** Eigenvalues are ascending, replicated `float64`; eigenvectors are columns ($AZ = Z\,\mathrm{diag}(w)$) in input sharding. `solve_lu` solves $AX = B$ for `B (B, n, nrhs)` and returns `X` in `B`'s sharding. Buffer donation is declared in `DONATES`: `eigh` donates `()`, `cholesky` `(0,)`, `solve_lu` `(0, 1)`. Copy any operand needed after a donating solve. Under `backend="native"`, single-matrix `Plan(A)` implements `eigh` only (`cholesky` and `solve_lu` raise `NotImplementedError`; use `batched_route="batch_reshard"`, `backend="native2d"`, or an FFI backend).

```python
lu = dla.plan("solve_lu", mesh_xy, backend="auto", n=n,
              batched_route="auto", budget_bytes=budget_bytes)
X = (dla.local_batch(lambda a, b: jax.vmap(dla.solve_local)(a, b), mesh_xy)(A_copy, B)
     if lu.is_native else lu.batched(A_copy, B))
```

### Result checks {: #result-checks }

Distributed vendor eigensolvers and factorizations can return inaccurate results with a success code, so `distrib_la` verifies every distributed solve:

- Exact-zero rows in `eigh` are replaced by distinct negative diagonal sentinels and returned as zero eigenvalues with unit vectors on all routes.
- Distributed `eigh` checks 8 fixed probe columns $X$: $\lVert(AZ - Z\,\mathrm{diag}(w))X\rVert/(\lVert A\rVert\lVert X\rVert)$ and $\lVert(Z^\dagger Z - I)X\rVert/\lVert X\rVert$ against `roundoff_tol(n)`. Pass `cut=c` to `batched` when keeping only $w > c\,\max(w)$ so discarded near-null vectors are skipped. Failed checks retry (smaller block, shifted $A + sI$, then gathered local solve if within `budget_bytes`) and log retries on rank 0.
- Distributed LU and Cholesky verify solutions against pre-factorization sketches (no retry).
- Any solve that still fails is NaN-poisoned on all ranks; eager calls raise `GATE distrib_la_result_check`.

`checked_program(fn, mesh, out_shardings, in_shardings=None, compiler_options=None, donate_argnums=())` compiles checked solves in two phases: a fast first-attempt program returning a mesh-reduced failure flag, triggering the retry program only if set. `checked_shapes(fn, *args)` runs `jax.eval_shape` on phase 1; `native_eigh_jacobi` is the Jacobi retry solver.

### Batched routes {: #batched-routes }

`Plan.batched_route` picks how a stack of $B$ matrices executes (`BATCHED_ROUTES`; caller vocabulary `BATCHED_ROUTE_CHOICES = ("auto", "batch_reshard")`, default `BATCHED_ROUTE_DEFAULT = "batch_reshard"`):

| route | constant | mechanism |
|---|---|---|
| `scan` | `ROUTE_SCAN` | `lax.scan` over single-matrix calls (`BATCHED_SCAN_UNROLL = 1`) |
| `backend_batched` | `ROUTE_BACKEND_BATCHED` | vendor library's native batched entry point |
| `batch_reshard` | `ROUTE_BATCH_RESHARD` | two single-axis `all_to_all`s inside `shard_map` to place $\lceil B/P\rceil$ whole matrices per rank, local solve, exchange back |

`"auto"` chooses `backend_batched` when available, else `scan`. Drivers always route dense linear algebra automatically from live device headroom ([automatic routing](../using/clusters.md#linalg)); the retired `linalg` input key is no longer accepted.

### Analytic byte-driven routing {: #eigh-room }

When `budget_bytes` is supplied, `decide_route(...) -> RouteDecision` governs `local-batch` vs `distributed-face` uniformly across CUDA, ROCm, and CPU without throwaway compiles, cross-rank exchanges, or timing tables:

- **Capacity model.** `analytic_op_bytes(op, n, dtype=complex128, *, nb=1, ranks=1, rounds=1, width=None, mesh=None, include_face=False, phase="all", gathered=False, itemsize=None)` and `analytic_single_matrix_bytes(op, n, dtype, *, width=None)` compute closed-form per-rank working sets using tile multipliers `BATCH_EIGH_TILES = 8`, `ONE_DEVICE_LU_TILES = 5`, `CHOLESKY_LOCAL_TILES = 4`, `ANALYTIC_TILE_BYTES = 2 GiB`, and `SINGLE_MATRIX_DISTRIBUTE_BYTES = 3 GiB`. If one whole matrix fits `budget_bytes`, `decide_route` finds the fewest `local-batch` rounds (`eigh_rounds(nb, ranks, start=1)`) whose total footprint (including local solver scratch) fits. If no local slice fits, it falls back to the whole-mesh distributed provider (or raises `GATE eigh_capacity_route` if none is available).
- **Speed crossover.** For `float64`/`complex128` batches with $P > 1$ and $Q < P$ matrices, `local-batch` GPU utilization $u = Q / (\lceil Q/P \rceil P)$ is compared against 2-D distributed efficiency $\eta_{\mathrm{mp}} = 0.55\,(n_{\mathrm{eff}}/\sqrt{P}) / (n_{\mathrm{eff}}/\sqrt{P} + 2500)$ where $n_{\mathrm{eff}} = n\,(\mathrm{itemsize}/16)^{2/3}$. When $Q \ge P$ or $u \ge \eta_{\mathrm{mp}}$, `local-batch` wins; when $Q < P$ and $u < \eta_{\mathrm{mp}}$, `distributed-face` wins if its provider also fits `budget_bytes`.

| helper | purpose |
|---|---|
| `decide_route(op, *, nb, n, dtype=complex128, mesh=None, ranks=None, room=None, width=None, workspace_bytes=None, whole_mesh_available=True, provider_bytes=None, local_price_fn=None, phase="all", gathered=False, requested=None, backend=None, platform=None, stage=None, record=False)` | returns `RouteDecision(route, local_batch, rounds, per_rank, workspace_bytes, room_bytes, reason, platform)` |
| `RoutingDecision`, `record_routing_decision`, `routing_decisions`, `reset_routing_decisions` | structured end-of-run routing log consumed by `gwjax.out` |
| `StackRoute`, `new_stack_routes()` | per-stack eigh decision record (`route`, matrices/rank, rounds, bytes) and log drain |
| `RoomExhausted(stage, priced_bytes, available_bytes)`, `room_or_exhausted(room, *, stage, priced_bytes, available_bytes)` | explicit zero-budget sentinel forcing the minimum-footprint whole-mesh route |
| `room_class(cache, key, room, build)`, `room_test(test, room)` | equivalence-class caching so budget changes that pick the same route do not recompile |

### Resident operands: `batch_layout`, `local_batch` {: #batch-layout }

When one factor acts on many right-hand sides, place it in batch layout once so only the non-resident operands exchange per call:

```python
F_b = dla.batch_layout(F_face, mesh)                       # (B_p, n, n) at P(('x','y'), None, None)
run = dla.local_batch(lambda F, Z: F @ Z, mesh, resident=(0,))
X = run(F_b, Z_face)
```

`is_batch_layout(a, mesh)` tests layout membership. `ensure_sharding(x, sharding)` constrains tracers, passes already-placed arrays unchanged, and places host/unsharded arrays process-locally.

## Backends {: #backends }

`distrib_la` loads LORRAX's native libraries dynamically (`liblorrax_ffi.so` on CUDA, `liblorrax_ffi_rocm.so` on ROCm, `liblorrax_ffi_host.so` on CPU). If no library is present, pure-JAX routes still work and FFI backends raise at resolve time. Environment variables locate libraries only; backend choice comes strictly from the caller's `backend=` argument and automatic headroom routing (`budget_bytes`, [above](#eigh-room); the retired `linalg` deck key is no longer accepted).

| op | `BACKEND_CHOICES[op]` | `auto` resolves to | `distributed` resolves to |
|---|---|---|---|
| `eigh` | `auto off distributed cusolvermp elpa scalapack one_device` | `native` without `budget_bytes`; analytic chooser ([above](#eigh-room)) with `budget_bytes` | CPU `scalapack`; CUDA `cusolvermp` (or `one_device` if it fits `budget_bytes`); ROCm `one_device` within bound, else `elpa` |
| `cholesky` | `auto off native2d cusolvermp` | `cusolvermp` on square CUDA mesh ($P_x = P_y \ge 2$) when compiled, else `native` | — |
| `solve_lu` | `auto off distributed native2d cusolvermp scalapack one_device` | `cusolvermp` on 2-D CUDA mesh ($P_x \ge 2, P_y \ge 2$) when compiled, else `native` | CPU `scalapack`; CUDA `cusolvermp` (or `one_device` if it fits `budget_bytes`); ROCm `one_device` within `budget_bytes`, else `native2d` |

- `off` / `native` (`NATIVE`): pure JAX (`jnp.linalg.eigh`).
- `native2d` (`NATIVE2D`): pure-JAX 2-D block-distributed Cholesky and partial-pivot LU on all platforms with bounded panel memory (also ROCm's distributed LU capacity fallback).
- `one_device` (`ONE_DEVICE`): reshards each matrix whole to one device, runs the local kernel, and returns face layout under the FFI contract. Helpers `one_device_max_n(op, platform, room=None)`, `one_device_round_n(op, platform, bound)`, and `size_route_note(op, requested, mesh_xy, n, backend, room=None)` expose size-routing bounds and diagnostics.

**Geometry guards.** `cusolvermp` `eigh`, `cusolvermp` `cholesky`, and `elpa` require a **square** mesh ($P_x = P_y$; `cusolverMpPotrf` requires square descriptor blocks and `cusolverMpSyevd` deadlocks on rectangular blocks). `cusolvermp` `solve_lu` requires $P_x \ge 2, P_y \ge 2$ (and a square mesh when one-tile-per-rank exceeds room and must relabel). `scalapack` requires a square or 1-D mesh. `cusolvermp` `eigh` with `compute_evecs=False` is not supported: always request eigenvectors.

| introspection helper | purpose |
|---|---|
| `resolve_backend(op, requested, mesh_xy, *, n=None, compute_evecs=True, size_route=True, room=None)` | raising resolver returning concrete backend string |
| `list_backends(op, mesh_xy) -> dict[str, str]` | non-raising availability map for startup banners |
| `backend_module(backend)` | implementation module (`None` for `native`) |
| `BACKEND_CHOICES`, `EIGH_BACKENDS`, `CHOLESKY_BACKENDS`, `LU_BACKENDS`, `OPS` | FFI-free vocabulary constants |
| `mesh_key(mesh)`, `mesh_platform(mesh)`, `mesh_is_cpu(mesh)` | hashable mesh cache key, platform key (`"cpu"`, `"CUDA"`, `"ROCM"`), CPU predicate |
| `probe_target(target, platform)`, `has_target(target, platform)` | [`lxkit`](lxkit.md#probe) probe result and boolean wrapper |
| `dial_key() -> tuple` | cache-key tuple for factory-time settings |

## Matrix products {: #gemm }

| entry | use case |
|---|---|
| `matmul` | eager face product $D = \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C$ (`MATMUL_BACKEND_CHOICES`, `resolve_matmul_backend`) |
| `gemm_plan`, `local_gemm_plan` | fixed-shape N,N GEMM hoisted outside `jit`/`lax.scan` (Green builds, $\Sigma$ projections) |
| `panel_matmul`, `batch_gram` | trace-safe bounded-panel 2-D SUMMA and batch-layout Gram products |
| `project_out`, `column_norms`, `replicated_gram` | bounded column-panel orthogonalization and Gram helpers |

### `matmul` {: #matmul }

```python
matmul(A, B, C=None, *, mesh, alpha=1, beta=0, transa="N", transb="N",
       backend="auto", batched_route="batch_reshard", budget_bytes=None)
```

Operates on rank-2 `P('x','y')` or rank-3 `P(None,'x','y')` operands with $\mathrm{op} \in \{N, T, C\}$. `C` may be omitted only when `beta == 0`; real operands reject complex scalars. `batch_reshard` stages $\lceil B/P\rceil$ whole matrices per device; `batched_route="auto"` runs `panel_matmul`. Passing `budget_bytes` uses `decide_route` (`staged_fits`) to pick staged vs `panel_matmul`.

### `gemm_plan` and active ranges {: #gemm-plan }

```python
gemm_plan(mesh, *, m, k, n, nq, dtype, backend="auto", alpha=1.0, beta=0.0,
          layout="face", reduction_axis=None, out_spec=None,
          enable_active_range=False, warmup=True) -> GemmPlan
```

Fixes $D_q = \alpha A_q B_q + \beta C_q$ (`A (nq, m, k)`, `B (nq, k, n)`, N,N only, compile-time `alpha`/`beta`). `layout="face"` runs `panel_matmul` at `P(None,'x','y')` (requiring `m, k` divisible by $P_x$ and `k, n` by $P_y$); `layout="axis"` (`local_gemm_plan`) contracts a local `k` with `A` at `P(None,'x',None)` and `B` at `P(None,None,'y')`, optionally tiling `out_spec` or reducing over `reduction_axis="x"|"y"` via `psum_scatter`. `out=` donates an output buffer and requires `beta == 0` and `C is None`. Set `warmup=False` when embedding inside an outer `jit`. `backend="off"` raises `ValueError`.

With `enable_active_range=True`, a plan contracts only a band window $[lo, hi) \subseteq [0, K)$ without changing compiled shapes:

```python
D = g_plan.active_range(A, B, lo, hi, C=None, *, out=None, weights=None, conj_b=False)
```

Computes $D_q = \alpha (A_q\,\mathrm{diag}(w_q))_{:,lo:hi}\,B_{q,lo:hi,:} + \beta C_q$ (or $\bar B$ when `conj_b=True`). Invalid static bounds raise eagerly; invalid traced bounds produce NaN rather than clamping. `prepare_active_range(lo, hi)` captures compile-time bounds for recurring intervals. `active_weights_on_load(platform)` reports whether per-column weights and `conj_b` fuse into the kernel load (True on CUDA/ROCm device-bounds kernels, False on CPU).

### Bounded face and column-panel products {: #panel-matmul }

```python
panel_matmul(a, b, *, mesh, panel_bytes, bounds=None, weights=None, partner=False,
             transa="N", transb="N", compiler_options=None,
             c=None, alpha=1.0, beta=1.0, conj_b=False)
```

Batched 2-D SUMMA inside `shard_map` on a square $p\times p$ mesh: gathers panels of width $pw \le k/p$ keeping the two live panels under `panel_bytes`, optionally applying `bounds (q, 2)`, column `weights (q, k)`, `conj_b`, accumulation into `c` ($\alpha\, \mathrm{op}(a)\mathrm{op}(b) + \beta c$), or returning the antiunitary partner $\bar A\,\mathrm{diag}(w)\,\bar B$ (`partner=True`) from the same exchange. Wrap outer jits with `cuda_lhs_jit(mesh, fn, ...)` (or pass `cuda_lhs_compiler_options(mesh)`) to enable CUDA latency-hiding scheduling on multi-GPU SUMMA kernels.

- `batch_gram(b, weights, bounds, *, mesh, nbatch, right=None, partner=False)`: computes $b_q\,\mathrm{diag}(w_q)\,c_q^\dagger$ from batch layout back to face layout.
- `project_out(Y, Q, n_valid=None, *, mesh, panel_bytes, spec, chunk=128, norms=True)`: in-place orthogonal projection $Y \leftarrow \prod_j (I - Q_j Q_j^\dagger) Y$ over bounded column panels.
- `column_norms(Y, *, mesh, panel_bytes, spec)`: streams $\lVert Y[b, :, a] \rVert^2$ over the same column panels.
- `replicated_gram(a, b=None, *, axes, mesh=None)`: forms $a^\dagger b$ of row-distributed tall panels, replicated across ranks.

## Polar factor, spectral subspaces, and Cholesky-QR {: #polar }

Berry-curvature overlap links between neighboring $\bk$ points (used for the QSGW velocity commutator $[\mathbf{A}_{\mathbf{k}}, \Sigma_{\mathbf{k}}]$) need the polar factor $L = UV^\dagger$ of $A = U\Sigma V^\dagger$. `distrib_la` avoids forming $A^\dagger A$ (which squares the condition number) by diagonalizing the $2n \times 2n$ Hermitian dilation $\begin{pmatrix} 0 & A \\ A^\dagger & 0 \end{pmatrix}$ and summing $\sum_{\sigma_i > \mathrm{rcond}\,\sigma_{\max}} u_i v_i^\dagger$:

```python
plan_polar_factor(mesh, *, n, backend="distributed", rcond=None, batched_route="auto") -> PolarPlan
polar_factor(A, mesh, *, backend="distributed", rcond=None) -> (L, s)
```

Inputs are `P('x','y')` (or `(B, n, n)` at `P(None,'x','y')` for `PolarPlan.batched`); `s` returns descending replicated singular values; `rcond` defaults to $n\varepsilon$. `polar_factor` caches eager plans and rejects tracers; use `PolarPlan` inside `jit`.

| spectral / subspace helper | returns |
|---|---|
| `right_singular_vectors(W, tau, *, eigh_plan, column_extent, multiplet_tol=1e-6, real_rows=None, max_rank=None)` | right singular directions with $\sigma/\sigma_{\max} > \tau$ (closing multiplets); rejects $\tau^2 < 10^4 m\varepsilon$ |
| `leading_eigenvectors(W, r, *, eigh_plan, column_extent, multiplet_tol=1e-6, real_rows=None, rcond=None)` | leading `r` eigenvectors of Hermitian `W` (closing multiplets) |
| `leading_eigenvectors_above(perp, top, cutoff, *, real, eigh_plan, column_extent, multiplet_tol=1e-6, real_rows=None)` | leading eigenvectors of `perp` above $\text{cutoff}^2 \lambda_{\max}(\text{top})$ |
| `retain_leading_eigenvectors(Q, values, r, *, mesh, column_extent, multiplet_tol=1e-6, real_rows=None)` | narrower multiplet-safe cut of a prior result without re-solving |
| `chol_qr2(A, *, rcond=None, return_r=True)`, `batched_chol_qr2(A, *, rcond=None, return_r=True)`, `distributed_chol_qr2(rows, axes, *, fallback_qr=None, rcond=None)` | 2-pass Cholesky-QR with automatic exact QR fallback for ill-conditioned panels |
| `batched_gram_right_svd(Y)` | descending singular values and right singular vectors of `(..., m, k)` |
| `batched_hermitian_subspace_eigh(A, width, *, oversample=None, n_power=2, tol=1e-12, max_iter=48, rcond=None, multiplet_tol=1e-6, active_mask=None, fallback_to_eigh=True, return_subspace=False, return_converged=False)` | deterministic block subspace iteration for leading Hermitian eigenpairs |

Only $O(m)$ spectra cross the host, broadcast from rank 0 as raw bits so every rank makes identical multiplet cuts.

## Local (one-device) solvers {: #local }

Drop-in replacements for `jnp.linalg` on replicated or rank-local matrices that route to the platform's fastest local kernel (`rocSOLVER` / `cuSOLVER` / JAX fallback):

| function | role |
|---|---|
| `eigh_local(a, UPLO=None, symmetrize_input=True)`, `checked_local_eigh(a)` | local batched Hermitian eigensolve; `eigh_route(dtype, leg_key=None)` / `COMPLEX_EIGH_ROUTE` report the route |
| `solve_local(a, b, native=None)`, `lu_solve_local(lu, piv, b, native=None)`, `tri_solve_local(l, b, *, transpose=False, conjugate=False, native=None)` | local linear, LU, and lower-triangular solves; `local_lu_routes(a_shape, b_shape, dtype, leg_key=None)` / `LOCAL_LU_ROUTE` report routing |
| `svd_local(a, full_matrices=True, compute_uv=True)` | rank-local SVD (selects QR driver on ROCm) |
| `lstsq_local(a, b, rcond=None)`, `lstsq_hessenberg_local(h, g, active)` | thin-SVD least squares and zero-padded active Arnoldi Hessenberg solver |
| `solve_nonnegative_quadratic(a, b, *, mesh, n_logical, maxiter=None)` | minimizes $\tfrac12 x^{\mathsf T} a x - b^{\mathsf T} x$ subject to $x \ge 0$ |

## Active subspace for iterative eigensolvers {: #subspace }

Davidson and Lanczos grow a basis dynamically inside fixed-shape `jit` programs by reserving capacity-$M$ `complex128` buffers and computing only over traced `[start, start+active)` windows:

```python
plan_subspace(*, capacity, n_eig, vector_sharding=None, max_block_size=None, native_collectives=False)
plan_orthogonalization(*, capacity, max_block_size, vector_sharding=None, native_collectives=False)
plan_local_subspace(*, capacity, n_eig, max_block_size=None) -> LocalSubspacePlan
```

`plan_subspace` validates $1 \le \text{n\_eig} \le \text{capacity} < 2^{31}$, `jax_enable_x64`, and `vector_sharding` (unsharded row axis, vector axes spanning all mesh axes of extent $> 1$), then selects a provider from `SUBSPACE_ROUTE` (`subspace_route(leg_key=None)`): native CUDA/ROCm kernels, NumPy LAPACK on CPU, wrapped in `shard_map` across multi-device meshes. `plan_local_subspace` is the single-device GPU plan (raises `GATE subspace_native` on CPU).

| method | computes |
|---|---|
| `store(V, HV, P, HP, start, count)` | writes `count` rows at `start` in place |
| `project(V, HV, active, H, start, count)` | updates new rows/columns of $H_{ij} = \langle v_i \vert H \vert v_j \rangle$ |
| `gram(V, P, active, *, start=0)` | $C = \bar V_{[start, start+active)} P^{\mathsf T}$ |
| `eigh(H, active)` | lowest `n_eig` eigenpairs of leading `active × active` block (padding $+\infty$) |
| `reconstruct(V, HV, C, active, template, *, columns=None, compute_image=True, start=0)` | $X = C^{\mathsf T} V$, $HX = C^{\mathsf T} HV$ |
| `orthogonalize(V, P, active, *, start=0)` | two-pass classical Gram–Schmidt (CGS2) |
| `qr(P)` | reduced QR (TSQR when distributed) |
| `normalize(P, rank)` | whitening of a correction block — **`LocalSubspacePlan` (`plan_local_subspace`) only** |

`plan.workspace_specs` exposes XLA scratch for memory admission.

## Face-pinned block glue {: #block-glue }

Eager slicing, concatenation, or $(a + a^\dagger)/2$ on face-sharded arrays replicates the result ($16 R^2$ bytes/rank instead of $16 R^2 / P$). These helpers preserve `P(None,'x','y')` sharding (falling back to plain ops on traced/unsharded inputs): `hermitian_part(a)`, `hermitian_block(block, off, corner)`, `join_columns(a, b)`, `diagonal_like(values, like)`, `on_face(fn, out, *operands, **static)`, and `face_sharding(array)`.

## Workspace and memory queries {: #workspace }

Vendor libraries allocate scratch outside XLA's memory planner. These non-allocating queries accept `float64`/`complex128` and feed `lxkit.memory.Price` ([lxkit memory model](lxkit.md#memory)):

| function | returns (device bytes per rank) |
|---|---|
| `workspace_bytes_per_rank(plan, op, shapes, dtype, *, checked=False)` | native scratch outside compiled buffers for a resolved `Plan` or `GemmPlan` on CUDA and ROCm (non-zero on ROCm for local eigh via `local_eigh_workspace`, and for admitted gathered retries when `checked=True`). Query collectively on the mesh |
| `matmul_workspace_bytes_per_rank(mesh, shapes, dtype, *, backend="auto", batched_route="batch_reshard")` | external scratch for a `matmul` route |
| `local_eigh_workspace(mesh, share, n, dtype, *, batched=False)` | per-rank native scratch for local `eigh` on CUDA or ROCm |
| `local_lu_workspace(mesh, n, dtype)` | dynamic scratch of one CUDA JAX GETRF beyond compiled buffers |
| `eigh_stack_bytes(plan, shape, dtype, phase="all")`, `eigh_stack_proposal(mesh, shape, dtype)` | extra bytes of a batched `eigh` stack (`phase="first"` for attempt 1 only), and closed-form pre-compile route-(c) estimate |
| `resharded_eigh_scratch(plan, batch, eigensystems)` | extra vendor scratch when a checked attempt stages whole matrices locally |
| `lu_workspace_bytes(mesh, n, dtype, room=None)`, `lu_workspace_model(n, px, py, itemsize=16, room=None)` | modeled cuSOLVERMp LU workspace (`int` or `lxkit.memory.Term`) for an $n \times n$ system with $n$ RHS |
| `lu_workspace_query(mesh, n, nrhs, dtype, cap, room=None)` | cuSOLVERMp's native query for the next $n \times \text{nrhs}$ LU solve |
| `provider_contexts(plan, *, route_decision=None)` | extra vendor-grid allowance (`memory.Term`) not already reserved by the run budget |
| `route_bytes(mesh, a_shape, b_shape, dtype, transa="N", transb="N", route="batch_reshard", backend="off", has_c=False)` | per-rank bytes `matmul` allocates beyond face operands |
| `staged_fits(mesh, a_shape, b_shape, dtype, transa, transb, budget_bytes, *, has_c=False) -> bool` | whether staged `matmul` wins under `decide_route` |

## Round-off tolerance and environment {: #roundoff }

`roundoff_tol(n, dtype=complex128)` returns `ROUNDOFF_MARGIN * n * eps(dtype)` (`ROUNDOFF_MARGIN = 64`), the relative bar for Hermiticity and residual checks across `distrib_la` and LORRAX instead of a fixed `1e-12` (which drops below GEMM round-off around $n = 4500$ in `complex128`).

### Environment variables {: #env }

| variable | effect |
|---|---|
| `LORRAX_FFI_SO`, `LORRAX_FFI_HOST_SO`, `LORRAX_FFI_ROCM_SO` | explicit path to CUDA, CPU, or ROCm native library; missing or ABI-mismatched pinned paths raise rather than falling back |
| `LORRAX_DEBUG_PRINT=1` | prints ScaLAPACK workspace and ELPA arena diagnostics per call |

ScaLAPACK caps MKL threads to 4 inside each call and restores the previous count afterward. `distrib_la.loader` opens every library with `strict_unstamped=True`, so any library lacking the `LORRAX_FFI_ABI_VERSION` (`15`) ABI symbol raises `AbiMismatch`.

## Invariants and gotchas {: #gotchas }

- **Do not catch explicit backend errors or branch on `plan.backend`.** Failed explicit requests must stop the run.
- **Eigenvector gauge is backend-dependent.** Compare eigenvalues or invariant contractions ($Z\,\mathrm{diag}(w)Z^\dagger$, $|Z^\dagger Z'|$) to $\kappa\varepsilon$, never raw vectors.
- **Keep a downstream finiteness check.** A solve that exhausts retries returns NaN on all ranks inside `jit`.
- **Collective lockstep.** FFI plans, `plan_subspace(native_collectives=True)`, and all subspace calls must execute in identical order with identical `start`/`count` on every rank.
- **Cache on `mesh_key(mesh)`, not `id(mesh)`.** Avoids stale cache collisions when meshes are garbage-collected.

## Where LORRAX uses it {: #consumers }

| file | purpose |
|---|---|
| `src/gw/w_isdf.py`, `src/gw/response_bank.py` | `plan("solve_lu")` for $W$ Dyson solve; `Plan.decision` caching; `roundoff_tol` |
| `src/gw/qsgw_density.py`, `src/gw/downfold.py` | `plan("eigh")` for QSGW $H_\bk$ and downfolded stacks |
| `src/gw/cohsex_sigma.py`, `src/gw/greens_function_kernel.py`, `src/gw/mpa/{sigma,sector_sigma}.py`, `src/gw/plane_wave_pipeline.py` | `gemm_plan` and `active_range` for windowed $G$ and $\Sigma$ |
| `src/gw/tangential_{execution,sectors,capacity,directions,reduction,head}.py` | budget-routed `eigh`, `checked_program`, `leading_eigenvectors`, `right_singular_vectors`, `matmul`, face glue |
| `src/isdf/core.py`, `src/isdf/galerkin.py`, `src/isdf/zeta_mubatch.py` | `gemm_plan`, `plan("solve_lu")`, `panel_matmul`, `cuda_lhs_jit`, `solve_nonnegative_quadratic`, `matmul` |
| `src/gw/epsmat_export.py`, `src/bandstructure/htransform.py` | `panel_matmul`, `hermitian_part`, `plan("eigh")` |
| `src/bse/vq_interp.py`, `src/bse/bsemat_export.py` | BSE Coulomb `eigh`; `plan_polar_factor` gauge fixing |
| `src/solvers/{davidson_fixed,bse_sp_davidson,lanczos}.py` | `plan_subspace`, `eigh_local` |
| `src/file_io/parallel_transport.py`, `src/psp/run_dense_h.py`, `src/common/zeta_projection.py` | `plan_polar_factor` (Berry-curvature overlap links), dense DFT `eigh`/`roundoff_tol`, `eigh_local` |
