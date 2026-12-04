# distrib_la: the caller's API

`distrib_la` is LORRAX's one entry point for dense linear algebra on a 2-D
device mesh: Hermitian eigensolves, Cholesky and LU, GEMM, the polar factor,
and the fixed-capacity subspace algebra of iterative eigensolvers. This page
is for anyone writing a stage that calls it: the layouts it accepts, what each
call computes, and what it promises. Which vendor library runs underneath, and
how the deck chooses, is [Backends](backends.md); the subspace algebra is
[Active subspace](subspace.md). Read [the three levels](../../architecture/layers.md)
first if you have not met the service rule.

## The mesh and the layouts

Every call takes a `jax.sharding.Mesh` with axes `('x', 'y')` of extents
`P_x × P_y`, `P = P_x·P_y` devices. The FFI routes also need one JAX process
per device, with process `x·P_y + y` on cell `(x, y)` (y-minor order), because
each library builds its own MPI or NCCL grid from the process ranks. LORRAX
builds only square meshes, `P_x = P_y = p`.

A matrix never lives whole on one rank unless the caller asks for it. The
service names seven layouts:

| layout | shape | `PartitionSpec` | per-rank piece |
|---|---|---|---|
| face, one matrix | `(n, n)` | `P('x','y')` | `(n/P_x, n/P_y)` |
| face, a stack | `(B, n, n)` | `P(None,'x','y')` | `(B, n/P_x, n/P_y)` |
| batch | `(B_p, n, n)` | `P(('x','y'),None,None)` | `B_p/P` whole matrices |
| axis (GEMM operands) | `A (q, m, k)`, `B (q, k, n)` | `P(None,'x',None)`, `P(None,None,'y')` | rows of A, columns of B, complete `k` |
| row face (`contract_faces`) | `(b, m, K)` | `P(None,'x',None)` / `P(None,'y',None)` | rows on one axis, complete `K` |
| column face, flattened mesh | `(q, R, n)` | `P(None,None,flat)` | `n/P` complete columns |
| row slab, flattened mesh | `(n, m)` | `P(flat,None)` | `n/P` complete rows |

`flat` is every mesh axis, `('x','y')` or `('y','x')`; the first axis is major
in the rank order ([the flattened mesh](#flat-mesh)).

`B_p = ⌈B/P⌉·P` is the batch padded to the device count; pad rows are zero.
Face extents must tile the mesh (`n % P_x == n % P_y == 0`); the service never
pads a matrix face, because a padded face changes the factor the caller gets.
Pad the matrix yourself and slice afterwards. Operands are `float64` or
`complex128`.

## Installing and importing

`services/distrib_la/` is an installable package (src layout, Python ≥ 3.12)
whose runtime dependencies are `lxkit`, JAX and NumPy; it imports nothing from
LORRAX's `src/`.

```bash
cd services/distrib_la
python -m pip install -e ../lxkit -e .
```

Import top-level names only. `from distrib_la.<submodule> import …` from
outside the package fails `tools/lint/test_layering.py`, because the package is its
own facade: ScaLAPACK, ELPA and cuSOLVERMp are reached through one
module, `distrib_la.loader`, and nowhere else. Native JAX routes, the
vocabularies and the capability report work with no native library present;
the FFI routes need the LORRAX native pair ([Backends § where the libraries
come from](backends.md#where-the-libraries-come-from)).

## Two phases and the promise {#contract}

Every planned entry point (`plan`, `gemm_plan`, `plan_polar_factor`,
`plan_subspace`) runs in two phases. The **eager** phase resolves the backend:
it opens the native library, probes the handler, reads `jax.process_count()`
and checks the mesh. What it returns is **trace-safe**: it can be called inside
a caller's `jit` or `lax.scan`, and checks only operand dtype, rank and extent.
The split exists because availability is a host fact and operand shape a trace
fact; one phase could not check both at the right time. Hoist plans out of
loops: the first FFI call also builds a BLACS or cuSOLVERMp context and
compiles a module, a cost paid once per plan that a plan built inside a loop
would pay on every iteration.

**A returned backend is a promise.** When `resolve_backend` returns a name,
every guard has passed (vocabulary, platform, known-broken combination,
compiled handler, one process per device, mesh geometry, divisibility of `n`),
so the call cannot later fail for an availability or geometry reason. An
explicit request that cannot be honoured refuses at resolve time, naming the
failed guard and the fix. Only `auto` may demote, and it announces the demotion
once on rank 0. A silent route change is treated as the worst failure the
service can have, because it runs to completion with plausible numbers.

Refusals are `ValueError` or `RuntimeError` (`TypeError` /
`NotImplementedError` for misuse), each constructible from one string: callers
such as `src/bandstructure/bse_setup.py` re-raise `type(exc)(why)` with added
context, which a service-specific exception class would break.

## Non-negative quadratics

`solve_nonnegative_quadratic(A, b, *, mesh, n_logical, maxiter=None)` minimizes
`0.5*x.T@A@x - b.T@x` subject to `x >= 0`. `A` is real float64 SPD on
`P('x','y')`; `b` and the returned weights are vectors on `P('x')`,
replicated along y. The matrix extent is mesh padded; variables after
`n_logical` are fixed exactly to zero. The caller supplies any ridge and
resolves the shared `lxkit.memory` run budget before entering collectively.

The function consumes **both inputs by donation** while diagonally scaling
the quadratic. It uses block principal pivots and the existing distributed
LU plan for masked principal systems. Inactive rows and columns become an
identity block on the original face, so there is no dynamic active-submatrix
gather. The normal matrix and its factors stay distributed; only scalar
KKT convergence information reaches Python. A non-finite solve, failed
residual check or iteration limit refuses with `GATE nonnegative_quadratic`.
Every kernel executes the compiled program admitted at its actual operands;
the LU result checks remain in the service's cacheable `checked_program`.

This is an eager iterative solve, rather than a trace-safe factory. Its
default limit is `20*n_logical` principal solves. It serves the orbit-tied
nodal quadrature metric without requiring a replicated NumPy normal matrix,
Cholesky factor or SciPy NNLS workspace on every process.

## Dense factorizations: `plan` {#dense-factorizations}

```python
import distrib_la as dla

eigh = dla.plan('eigh', mesh, backend='auto', n=n)   # eager: resolve once
w, z = eigh.batched(a_stack)                          # trace-safe
```

`plan(op, mesh, *, backend='auto', n=None, batched_route=None,
budget_bytes=None) -> Plan` resolves `op ∈ {eigh, cholesky, solve_lu}`.
Without `budget_bytes` the route defaults to `'batch_reshard'`; with it and no
route, the service decides each eigh stack ([the eigh-stack API](#eigh-stack)).
Passing `n` (independent of any operand, so a caller that will pad can ask
first) runs the divisibility guard at resolve time.

| call | operands | result |
|---|---|---|
| `Plan(A)` | one matrix at `P('x','y')` | `eigh`: `(w, Z)` |
| `Plan.batched(A_stack, …)` | a stack at `P(None,'x','y')` | the same per matrix |
| `Plan.native_fn` | — | a pure trace-safe closure, native backends only, for a caller that needs the math inside its own `jit` |
| `Plan.backend`, `.is_native`, `.batched_route`, `.route_for(shape, dtype)`, `.stack_route(shape, dtype)`, `.describe()`, `.donates` | — | the resolved facts, for reports; a caller never branches on them |

**Conventions, identical on every backend.** Eigenvalues return ascending and
replicated; eigenvectors return as columns, `A Z = Z diag(w)`, in the input's
face layout. `ensure_sharding` is the only reshard on entry: a tracer gets a
sharding constraint, an array already in layout passes untouched, anything
else is placed process-locally.

Use this public helper at eager stage boundaries too. An eager
`with_sharding_constraint` can copy an entire resident operator even when
its current `NamedSharding` and physical format already match: the measured
Fe V producer duplicated its 59 × 3164 × 3164 complex128 parent stack,
2.363 GB per rank at P4, between capture and return. `ensure_sharding`
preserves the physical buffer in that matching case and explicitly moves a
mismatched operand. Inside a traced program it retains the sharding
constraint; constraints inside `jit`/`shard_map` still express that program's
layout contract.

**No distributed result is returned unchecked** (`_result_check`). The
distributed libraries fail silently. cuSOLVERMp 0.9.1's syevd returned wrong
eigenvectors with status 0 and info 0 (reproduced outside LORRAX) on a
Hermitian matrix with 680 exact-zero rows (n 2688, block 224, 2×2), on
rank-deficient PSD responses with no zero row (n 432 to 18304) and on a
sentinel-padded H'_vv (n 9152, 4×4). So:

- Every eigh route (native, route (c), normal and polar kernels, every
  distributed attempt) replaces exact-zero rows by distinct diagonal
  sentinels in [−4b, −2b], b the Gershgorin bound of the rest, and returns
  them as exact zero eigenvalues with unit vectors, in ascending order
  (`deflate_zero_rows`; a matrix with no zero row passes through unchanged;
  the columns are reordered only when a live eigenvalue is negative).
- Every distributed eigh (cuSOLVERMp, ELPA, ScaLAPACK; single, scanned or
  stacked) is checked against 8 fixed-seed probe columns X, the same on every
  rank: ‖(AZ − Z diag(w))X‖/(‖A‖‖X‖) and ‖(ZᴴZ − I)X‖/‖X‖ within
  `roundoff_tol(n, dtype)` = 64·n·eps, at O(n²k) beside the O(n³) solve. A
  failed check is noted on rank 0's stderr and solved again: shifted
  (A + sI, s the Frobenius norm of the rows that are not sentinels, which
  moves a large near-zero cluster off the origin; its vectors are then
  re-orthonormalized by a Newton–Schulz polar iteration, GEMMs only, which
  converges while the singular values of Z lie in (0, √3) and otherwise falls
  through to the next attempt), then gathered on every rank when its two n²
  copies fit 64 MiB
  (`GATHERED_EIGH_BYTES`, n ≤ 1448 complex; a face plan's room does not
  raise it, because XLA reserves the retry in every program). XLA reserves every
  retry inside the program whether or not it runs. On cuSOLVERMp, which
  returns vectors that are not orthonormal inside a near-zero cluster with
  status 0 and info 0 at some (matrix, block, shift) and not others, the
  chain changes one thing at a time: unshifted, unshifted at a smaller block
  (`retry_block`, whose workspace is not larger), shifted and
  re-orthonormalized, shifted at the smaller block, then gathered when
  admitted. The one-tile-per-rank layout is never a retry: at n 7908 on P4
  its workspace is 2.0 GB against 0.25–0.32 GB at blocks 6–172. The chain's temporaries
  (7 n²/P per rank, measured) and an admitted gathered retry are priced by
  `workspace_bytes_per_rank`.
  **Check what you use:** a caller that keeps only w > c·max(w) passes `cut=c`
  (`plan.batched(A, cut=c)`, every route; every attempt of the chain is
  probed on those columns only). The tangential Gram, H′_vv, Schur and
  sector-metric eighs pass their keep cut, the passivity eigh 1e-8 (its
  verdict reads eigenvalues only), the charge ζ factor `zeta_rcond` and the
  Coulomb root its support tolerance; the Ritz eighs and the response
  directions keep the full check.
- Every route-(c) eigh is checked the same way on its face-layout result,
  against the Hermitian part of the input (the local solver symmetrizes),
  with the same retries after the first attempt: shifted slice by slice,
  then gathered when admitted. Measured cost at P4: 0.3–4.1 ms per eigh at
  n = 3328–18304 (at most 0.2 % of the solve). polar's direction SVD
  (`normal_eigh`, the eigh of WᴴW) is not probe-checked on route (c); its
  spectrum is refused when non-finite. A non-Hermitian operand of
  `leading_eigenvectors` is refused before either route ("requires finite
  Hermitian W"), never retried as a solver failure.
- Every distributed LU solve (`plan('solve_lu').batched`) and every
  distributed Cholesky is checked on its actual solution through
  sketches taken before the library consumes A and B:
  ‖Wᴴ(AX − B)‖/(√k (‖A‖‖X‖ + ‖B‖)) within `roundoff_tol(n)`. Its operands are
  gone, so there is no retry.
- A result that still fails comes back NaN-poisoned on every rank, so a
  caller's finite-result gate refuses; an eager call and a `checked_program`
  print `GATE distrib_la_result_check` (op, n, the call site, the errors) on
  rank 0's stderr and raise it if any matrix of the call failed. The verdict
  is one mesh-reduced scalar, so every rank takes the same branch. The
  program returns every attempt's errors beside its flag and the host prints
  the notices after the call: a checked program carries no host callback,
  so JAX's persistent compile cache can store it (it never stores one with a
  callback). A status traced outside a `checked_program` (a caller's own jit,
  scan or cond) still names its refusal, through a host callback in that
  caller's program, which JAX then does not cache. An eager checked call runs
  as one cached program per signature, call site and budget.

Scope: the probes catch gross errors and missing, duplicated or
non-orthogonal eigenpairs. They are a projection, so one eigenvalue wrong by
δ passes while δ ≲ `roundoff_tol(n)`·√n·‖A‖_F. The bounds are backward
errors, which a stable solver keeps near n·eps whatever the condition number.
`services/distrib_la/bench/eigh_zero_block_check.py` and
`eigh_conformance_check.py` (n/p ∈ {216, 257, 389, 1144, 4576}, P4 and P16)
are the regression checks. The cuSOLVERMp eigh handler zeroes and reads
`info` around every solve (bundle B11), so a STEDC failure reaches the check.

**Donation is declared per operation** (`DONATES`), because a caller must know
whether its buffers survive before it knows which library runs: `eigh` donates
nothing, `cholesky` operand 0, `solve_lu` operands 0 and 1. A donated operand
must be a fresh value at the call site.

`plan('solve_lu').batched(A, B)` is one complete factor and solve per call.

**Native Cholesky and LU belong to the caller.** Under `backend='native'`,
`Plan(A)` implements `eigh` only; `cholesky` and `solve_lu` raise
`NotImplementedError`, because their native form (a replicated factor, a
ridged per-q solve) is a physics channel policy the service does not own.
Reach them through `batched_route='batch_reshard'`, `backend='native2d'`
(Cholesky), or an FFI backend.

### How a stack runs: the batched routes {#batched-routes}

`Plan.batched_route` is the one place that decides how a stack of `B`
matrices runs:

- **(a) `scan`:** `lax.scan` over the backend's single-matrix call, compiled
  once per (op, backend, mesh, signature).
- **(b) `backend_batched`:** the library's own stacked entry (ScaLAPACK eigh,
  cuSOLVERMp Cholesky and LU, ScaLAPACK LU, `native2d`, `jnp.linalg.eigh`),
  one descriptor and one workspace for the whole stack.
- **(c) `batch_reshard`:** move the batch axis onto the mesh, run the native
  JAX kernel on whole local matrices, move the outputs back. No
  distributed-library call.

The caller selects `batched_route ∈ {'batch_reshard', 'auto'}`;
`'batch_reshard'` is the default for `plan` and `matmul`. `'auto'` takes (b) when the backend has a stacked entry and (a)
otherwise. Route (c) is the default because for every matrix that fits one
device a distributed library's cost is its fixed per-call charge, which the
local kernel does not pay ([Backends § performance](backends.md#capacity-route)).
Route and backend are orthogonal: an explicit backend is still resolved and
probed before (c) runs; `backend='off'` is the provider-free spelling.

**Route (c)'s exchanges.** The forward moves and their literal inverse run in
one `shard_map`, two single-axis `all_to_all`s each way, because the one-step
face-to-batch move is not a tile permutation and GSPMD would lower it as
replicate-then-partition:

| step | collective (`tiled=True`) | local shape |
|---|---|---|
| input face | — | `(B_p, n/P_x, n/P_y)` |
| forward x | `all_to_all('x', split_axis=0, concat_axis=1)` | `(B_p/P_x, n, n/P_y)` |
| forward y | `all_to_all('y', split_axis=0, concat_axis=2)` | `(B_p/P, n, n)` |
| inverse y | `all_to_all('y', split_axis=2, concat_axis=0)` | `(B_p/P_x, n, n/P_y)` |
| inverse x | `all_to_all('x', split_axis=1, concat_axis=0)` | `(B_p, n/P_x, n/P_y)` |

The inverse runs y then x; x then y is shape-correct on a square mesh and
scrambles the data. Eigenvalues come back replicated through one device
`all_gather`; eigenvectors, factors and solutions return at `P(None,'x','y')`.
Nothing crosses the host.

- **Ragged batches** are zero-padded before the first exchange. Pad slots
  never enter a Cholesky or LU (a scalar `lax.cond` on the global index) and
  are dropped after the inverse. Eigh solves each rank's local stack in one
  batched call; a pad slot is an exact zero matrix and returns zeros.
- **Capacity is the boundary.** Each device holds `⌈B/P⌉` whole `n × n`
  matrices, their outputs and the local solver workspace. When one matrix
  does not fit one device, use `batched_route='auto'` with a distributed
  backend.
- **Batch-layout input.** An eigh stack already at `P(('x','y'),None,None)`
  is solved rank-locally with no movement.
- **CPU collectives.** Route (c) calls `warm_mesh_cliques(mesh)` first, so on
  a multi-process CPU run with MPI collectives every communicator is created
  from the main thread ([collective transports](../../environment/transports.md)).
- **Keywords.** `block_size` and `compute_evecs` are dropped at the route
  boundary; any other keyword raises `TypeError`.

### The eigh-stack API {#eigh-stack}

A caller that holds a face stack `(B, n, n)` passes its room per rank beside
its own live set, `plan('eigh', mesh, n=n, backend=request,
budget_bytes=room)`, and the service decides each stack (`Plan.stack_route`,
a `StackRoute`). `request` is the deck's eigh request
(`LinalgResolution.eigh_backend`): `distributed` under `linalg = distributed`,
which refuses at plan time where the leg has no distributed eigh; `auto` under
`linalg = local`, whose whole-mesh provider is the platform's `distributed`
backend when it resolves on the mesh (`resolve.resolve_eigh_capacity`; the plan
then equals the explicit one) and otherwise none: the plan is native, runs
route (c), and refuses by name at the first stack that needs the whole mesh
(`GATE eigh_capacity_route`, `Plan.require_capacity`), announced once on rank 0.

- **Route (c)** when the unified analytic byte model
  (`analytic_op_bytes` / `decide_route`, identical across CUDA, ROCm and CPU:
  `8·n²·item` per local matrix for `eigh`, `5·n²·item` for `solve_lu`,
  `4·n²·item` for `cholesky`, with `SINGLE_MATRIX_DISTRIBUTE_BYTES = 3.0 GiB`
  for `B == 1`) admits the local batch in the room. An eager call's
  program, and a traced one inside `checked_program`'s first program, holds
  its first attempt, and the retries run as a second program only when that
  check fails (`checked_program`'s retry runs on the whole mesh); any other
  traced caller, and a solve inside a scan, cond or shard_map of that program,
  holds the whole chain. The most whole matrices per rank that fit win, and
  the stack runs in that many slices, one `lax.scan` over slice starts writing
  the face outputs in place.
- **The whole-mesh provider** otherwise, including room 0 (an `auto` plan
  with no provider refuses here; its checked retry stays on route (c)).
- **Every rank decides alike.** The candidates and their prices follow purely
  from `(op, B, n, dtype, P, room)` in closed form (`analytic_op_bytes` and
  `decide_route`): nothing is compiled to be measured and no size is exchanged
  between ranks.
- **One plan per room.** A plan carries one room; a caller that keys
  programs on the plan (the scalar face constructor floors its rooms to whole
  GiB) compiles again when its room changes. A caller that keys them on the
  plan's decision does not (next paragraph).
- **Decision-keyed programs.** `Plan.decision(A, *args)` returns, host-side
  on arrays or `jax.ShapeDtypeStruct`s, the `(backend, route, rounds)` that
  `batched` traces for that call signature: the route (`route_for`) and, on
  `one_device`'s stacked entry, its round count (`decide_route`). `batched`
  runs from the same private `Plan._decide`, so the two cannot disagree. The
  room enters a program only through this tuple: a caller that caches programs
  per (signature, decision) compiles once per decision, not per room
  (`gw.response_bank`'s Dyson programs do). An eigh plan with a room decides
  per stack (`stack_route`) and refuses `decision`.
- **Unified reporting ledger.** Every routing decision (size-routed backend
  resolution, stack placement, compound local-batch admission, and one-device
  round counts) is captured in `Plan.routing_decisions()` (resettable via
  `Plan.reset_routing_decisions()`; also exported at top level as
  `routing_decisions`, `record_routing_decision`, `reset_routing_decisions`,
  and `RoutingDecision`). `new_stack_routes()` remains available for per-stage
  log lines, and `gw.production_report` formats the unified ledger as the QC
  `ROUTING SUMMARY` table. `known_route` is the pure query for pricing: the
  decided route, or the provider when none was made.
- There are no sub-meshes or rank groups: whole mesh or whole matrices per
  rank. `_route=` on `batched` is the test-only override.
- **A caller may decide the route itself, from the shapes.**
  `eigh_stack_bytes(plan, shape, dtype, phase="all")` is what a batched eigh of a face
  stack adds per rank beside its operand (`phase="first"` for an eager call): the program of the route `place()`
  decides, compiled at the abstract stack, plus the provider's size query off
  route (c) (about 8 n² per whole matrix a rank holds on route (c); on the whole
  mesh the vectors stack, the values and one solve's workspace). The bispinor sector
  constructor prices each stack so and passes an explicit route-(c) or
  whole-mesh plan (`gw.tangential_execution.staged_eigh`): no room, no
  sizing compile and no exchange.  `eigh_stack_proposal(mesh, shape, dtype)` is the
  route-(c) first attempt in closed form (five matrices per rank's share of the batch, plus
  the solver workspace outside the program, `local_eigh_workspace`), for a caller whose run program is not known yet (the line
  selection: its cut and room are the call's); the run's program remains the price: an
  eager route-(c) call admits its first attempt's executable against `lxkit.memory.room`
  before it runs, and over it runs in twice the rounds (compiled only then).
- **`checked_program(fn, mesh, out_shardings)`** jits a caller's program
  over checked solves in two phases: the first holds every solve's first
  attempt and returns their mesh-reduced failure flag; a failed first attempt
  returns zeros (finite) so the rest of that program runs. Only when the flag
  is set does the whole-chain program run: every solve's whole chain, every
  stack on the whole mesh, refused by name if a solve fails every attempt.
  `call.lower` lowers that program, so a caller that admits it by its compiled
  size has sized the retry and runs the first program in the room it leaves.
  `call.runner(first, retry=whole)` reuses exact already-compiled first and
  backup executables after the caller admits both complete programs.
  `eigh_rounds(nb, ranks, start=1)` supplies the existing route-(c)
  doubling candidates and each one's actual local share, for callers
  admitting a larger fused program around that same solver. An explicit
  private `_rounds` on `Plan.batched` changes only that first route; the
  checked backup keeps its natural route and round count.
  `checked_shapes(fn, *args)` is `jax.eval_shape` of the first phase.

### Resident operands: `batch_layout` and `local_batch`

A factor used against many right-hand sides is placed in the batch layout
once, and only the right-hand sides move per call:

```python
F_b = dla.batch_layout(F_face, mesh)                       # once: (B_p, n, n), q-local
run = dla.local_batch(lambda F, Z: F @ Z, mesh, resident=(0,))
X = run(F_b, Z_face)                                       # per call: Z moves, F does not
```

`batch_layout` takes a face stack (moved by the route (c) exchanges) or a
replicated array (sliced locally) and returns `(B_p, …)` at
`P(('x','y'),None,…)`. Rank `x·P_y + y` owns rows `[r·B_p/P, (r+1)·B_p/P)`,
the order the exchanges produce, so a resident row meets the right-hand side
of the same global index. Resident operands may have any trailing shape (a
`(B_p, n)` pivot table, for example); a `resident` position whose operand is
not in batch layout refuses before tracing. Per call a right-hand side costs
`2·⌈B/P⌉` whole blocks of exchange; `out_layout='batch'` leaves the outputs in
the batch layout and halves that, for a consumer that reads whole matrices per
rank. `is_batch_layout` tests the layout.

## Matrix products

Four entry points cover GEMM, chosen by how often the shape repeats and where
the call sits:

| entry | for | phases |
|---|---|---|
| `matmul` | an eager product of any shape | resolves on every call |
| `gemm_plan` / `local_gemm_plan` | one fixed shape called many times inside a `jit` or `lax.scan` (Green build, Σ projection) | eager plan, trace-safe call |
| `panel_matmul`, `batch_gram`, `contract_faces` | face products whose contraction axis must never be gathered whole on a rank | trace-safe, no provider |
| `project_out`, `column_norms`, `replicated_gram` | the flattened mesh: a column face updated in place by a replicated basis, and the Gram of row slabs on every rank (the centroid sketch select) | trace-safe, no provider |

### `matmul`

`matmul(A, B, C=None, *, mesh, alpha=1, beta=0, transa='N', transb='N',
backend='auto', batched_route='batch_reshard', budget_bytes=None)` computes
$D = \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C$ with
$\mathrm{op} \in \{N, T, C\}$ (none, transpose, adjoint). Rank-2 operands are
at `P('x','y')`, rank-3 stacks at `P(None,'x','y')` with one shared leading
batch; the output keeps the input rank. `C` may be omitted only when
`beta = 0`; real operands refuse complex `alpha` or `beta`. Every input face
and the output face must tile the mesh.

- **Staged route** (`batched_route='batch_reshard'`, the default): the route
  (c) exchanges for A, B (and C when `beta ≠ 0`), a local `jnp.matmul`, and
  the inverse exchanges for D. A rank-2 call is lifted to batch 1 and padded
  to `P`. Each device holds `⌈B/P⌉` whole A, B and D matrices plus exchange
  buffers, so use it only when those fit.
- **Face route** (`batched_route='auto'`): `panel_matmul` on every platform,
  for every backend name but `off` ([Backends § GEMM](backends.md#gemm-providers-and-active-range-kernels)).
  With a shared `budget_bytes`, the staged route runs when one rank's whole
  matrices fit and the face route otherwise.

### `gemm_plan`

`gemm_plan(mesh, *, m, k, n, nq, dtype, backend='auto', alpha=1, beta=0,
layout='face', reduction_axis=None, out_spec=None, enable_active_range=False,
warmup=True) -> GemmPlan` fixes one N,N shape, $D_q = \alpha A_q B_q + \beta
C_q$ for `q < nq`, with `A (nq, m, k)`, `B (nq, k, n)`, `C`, `D (nq, m, n)`.
`nq` holds k-points; a spinor axis is flattened into `m`, `k` or `n`, or the
plan is called once per spin. `GemmPlan(A, B, C=None, *, out=None)` is
trace-safe: no new `jit` inside the caller's trace.

- **N,N only.** There is no transpose argument; a caller with a transposed
  operand stores it once in the complementary face layout.
- **`alpha`, `beta` are compile-time** constants. With `beta = 0` the plan
  also compiles a variant that creates the zero addend inside the same
  program; `out=` donates an existing buffer instead (legal only with
  `beta = 0`, since a `beta ≠ 0` plan would scale stale content). Pass `C` or
  `out`, not both.
- **`warmup=True`** compiles and runs an axis plan once on dummy operands, so
  the first real call inside a timed loop pays nothing; `warmup=False` defers
  that to the first call, for a one-shot outer `jit` that compiles the GEMM
  with its neighbours. A face plan always compiles at its first call.
- **`backend='off'` refuses**, because the staged route would materialize
  whole operands on every device, which a planned GEMM exists to avoid.

| `layout` | operands | contraction |
|---|---|---|
| `face` | all at `P(None,'x','y')`; `m % P_x`, `k % P_x`, `k % P_y`, `n % P_y` | `panel_matmul` ([Backends](backends.md#gemm-providers-and-active-range-kernels)) |
| `axis` | `A (q, m_X, k)`, `B (q, k, n_Y)`, `D (q, m_X, n_Y)`; complete local `k` | a local product, no collective (`local_gemm_plan`) |

For `layout='axis'`, `out_spec=P(None,'x',None)` or `P(None,None,'y')` keeps
one centroid axis sharded; `local_gemm_plan`'s `out_spec=P(None,None,('x','y'))`
or `P(None,None,('y','x'))` tiles `n` over the whole flattened mesh with `A`
replicated (one local GEMM per rank, no collective: the candidate-sketch
build in `centroid.sketch_select`); and `reduction_axis='x'` or `'y'` contracts a tiled
axis with a local GEMM and a `psum_scatter` (two-axis output only).

### Active ranges {#active-ranges}

A Green's function $G_k = \sum_n \psi_{nk} w_n \psi_{nk}^\dagger$ restricted to
an energy window contracts only a band interval $[lo, hi)$, but its operands
keep their full band extent `K` so the compiled shapes never change. With
`enable_active_range=True`,

```python
D = plan.active_range(A, B, lo, hi, C=None, *, out=None, weights=None, conj_b=False)
```

computes $D_q = \alpha\,(A_q \,\mathrm{diag}(w_q))_{:,lo:hi}\, B_{q,lo:hi,:} +
\beta C_q$ without allocating anything of the interval's size. `lo`, `hi` are
integer scalars or `(nq,)` arrays, replicated; `weights` is `(nq, K)` and needs
a complex plan when complex. `0 ≤ lo ≤ hi ≤ K` is required: invalid Python
integers raise eagerly, and for invalid traced bounds the local kernels
return an all-NaN output rather than clamp. An
empty interval applies the `beta` semantics without reading A or B; a full
interval calls the dense GEMM, so its evaluation order is unchanged. Interior
holes in an interval still cost arithmetic.

`conj_b=True` contracts `conj(B)` without forming it: the device kernel
conjugates on load, every other route inside its own jit.

When the interval is known before tracing, `prepared =
plan.prepare_active_range(lo, hi)` validates and captures the bounds as
compile-time metadata, so no bounds operand exists and no device-to-host copy
or stream synchronization happens per call. The caller owns each prepared
callable; each distinct interval compiles its own executable on first use, so
keep one per recurring interval and use `active_range` for intervals that
change. On CUDA, preparing an axis plan probes the cuBLAS handler eagerly even
for a full interval, so a missing handler cannot hide behind the dense path. Local active plans need
replicated `K` and a two-axis output; reduction-axis and single-axis-output
plans refuse the option. How each route implements the interval is in
[Backends](backends.md#gemm-providers-and-active-range-kernels).

### Bounded face products: `panel_matmul` {#bounded-face-products}

The Green build multiplies face matrices whose contraction axis is the band
index, and the layout rule forbids any rank to hold a band-complete row or
column panel. `panel_matmul(A, B, *, mesh, panel_bytes, bounds=None,
weights=None, partner=False, transa='N', transb='N', compiler_options=None)` forms $A B$ as a batched 2-D SUMMA inside one
`shard_map`:

- `A` is `(q, m, k)` and `B` is `(q, k, n)`, both at `P(None,'x','y')` on a
  square `p × p` mesh, with `m`, `k` and `n` multiples of `p`.
- **Panels.** Each panel takes `w` local columns of every owner block: one
  `all_gather` per operand carries `p·w ≤ k/p` columns, with every batch row
  in the same exchange and the same local GEMM. The next panel is gathered
  before the current one is multiplied, so two panels of at most one owner
  block are live. `w` is the even split of `k/p` into the fewest panels with
  `itemsize·q·2·p·w·(m/p + n/p) ≤ panel_bytes`, at most `k/p²` local columns
  each. Every panel has width `w`: the `k/p` local columns are read as
  `⌈(k/p)/w⌉·w`, fewer than `w` of them zeros. The last panel's window is held
  inside the tile and its columns already taken by the panel before are zeroed
  in `A`, so no padded copy of a tile is made. The panels run as one
  `lax.scan`, and the compiled program is the same for every panel count of
  four or more, so for every mesh from 4×4 up
  ([dense linear algebra §3](../../architecture/dense_linear_algebra.md#the-panel-loop)).
- **`bounds`** `(q, 2)`, replicated, names each row's live contraction
  interval (the caller has zeroed the rest); each panel's local product runs
  over that interval's columns only, so dead bands cost no flops.
- **Accumulation.** With `bounds`, or with three or more panels, every panel
  after the first adds into the output tile in place (on CUDA the local
  `beta = 1` GEMM, without bounds through its prepared target over every
  column). XLA folds one `c + a @ b` into its GEMM but leaves one of two
  adjacent ones as a separate add that holds two extra output tiles; a
  two-panel product without bounds stays on XLA.
- **`transa`, `transb`** (`'N'`, `'T'`, `'C'`; no `weights` or `partner`):
  the operand is given as `op`'s transpose on the face; its tile crosses the grid diagonal in one `ppermute` and is
  transposed locally, which is the `'N'` tile, so the panel loop is unchanged
  and no distributed transpose runs. **`compiler_options`** go to the
  kernel's `jax.jit` (a caller's jit takes its own: options are top-level
  only).
- **`weights`** `(q, k)` scale each panel slice of `A` on its way into the
  gather, so no weighted copy of `A` exists. **`partner=True`** also returns
  $\bar A\,\mathrm{diag}(w)\,\bar B$ from the same exchange (the Green's
  function and its antiunitary partner), each gathered panel conjugated before
  its own GEMM.
- `panel_bytes` bounds the two live operand panels only; the caller admits
  the input and output faces, compiled temporaries and provider workspace.

Measured cost (A100-40GB, warm, ms per Green-sized complex product; CrI3 8×8
`q=10, m=n=2904, k=144`; Fe 8³ `q=59, m=n=2560, k=120`; valence windows):

| route | P4 CrI3 | P4 Fe 8³ | P16 CrI3 | P16 Fe 8³ |
|---|---|---|---|---|
| full-k gather (band-complete on every rank; forbidden by the layout rule) | 2.68 | 6.59 | 1.86 | 5.14 |
| batched SUMMA, panels ≤ k/p (this route) | 3.22 | 6.79 | 2.57 | 7.37 |
| two k/2 panels (every band live on a rank; forbidden) | 3.22 | 6.79 | 1.85 | 5.95 |

This route exchanges every q in one collective per panel. Under XLA's default scheduler the prefetched gather
still runs on the compute stream, so it does not overlap the GEMM; at P16 the
exchange is most of a build (1.2 of 1.85 ms on CrI3).

**`batch_gram(b, weights, bounds, *, mesh, nbatch, right=None,
partner=False)`** forms $W_q = b_q\,\mathrm{diag}(w_q)\,c_q^\dagger$ over each
row's interval when the factors `b (B_p, m, K)` and `c` already sit in the
batch layout with whole rows per rank: each rank contracts its own rows with
the same local active-range GEMM, and only `W` moves, batch to face.

**`contract_faces(b_X, b_Y, weights, start, stop, *, mesh,
return_transpose=False)`** forms $(b_X\,\mathrm{diag}(w))\,b_Y^\dagger$ for
row faces `(b, m, K)` at `P(None,'x',None)` and `P(None,'y',None)` (or
`(b, μ, s, K)`, spin merged into μ) with replicated weights `(b, K)` and
interval `[start, stop)`. The output is `(b, m, m)` at `P(None,'x','y')`;
every product is local, with no collective and no provider.

### The flattened mesh: `project_out`, `column_norms`, `replicated_gram` {#flat-mesh}

Two layouts spread one axis over every rank. On the **column face** `(q, R, n)`
at `P(None,None,flat)` each rank holds `n/P` complete columns. On the **row
slab** `(n, m)` at `P(flat,None)` it holds `n/P` complete rows. The centroid
sketch keeps its sketch `Y` as a column face and gathers each block's columns
as row slabs (`centroid.sketch_select`). None of the three ops below creates a
native context: the local products are XLA's dot.

**`project_out(Y, Q, n_valid=None, *, mesh, panel_bytes, spec, chunk=128,
norms=True)`** computes

$$
Y \leftarrow (1 - Q_m Q_m^\dagger)\cdots(1 - Q_1 Q_1^\dagger)\,Y
$$

on a column face. $Q_c$ is the $c$-th block of `chunk` columns of a replicated
`Q (q, R, t)`. For orthonormal columns this is the projector
$1 - QQ^\dagger$; in general it is block modified Gram–Schmidt. With `norms`,
it also returns $d_{b,a} = \lVert Y'_{b,:,a}\rVert^2$, `(q, n)` real at
`P(None,flat)`.

- **In place.** Each rank streams its `n/P` columns in panels `(q, R, w)` of
  at most `panel_bytes`, `w` the even split into the fewest such panels. One
  `shard_map` holds the panel loop, which writes each updated panel back into
  its carry, so the program holds one panel, its update and `W` beside `Y`.
  - Per chunk and panel there are two local GEMMs, $W = Q_c^\dagger Y_p$ and
    $Y_p + Q_c W'$ with $W' = -W$. The addition folds into the GEMM (β = 1),
    and the negation touches only the small `W`.
  - A whole-face `local_gemm_plan` update cannot alias its output with `Y`
    inside an outer `jit`. The sketch measured 2.2× the sketch on device that
    way at N_μ = 45k.
- **Donation.** `Y` is donated. An eager call consumes it through a cached
  `jit`. Inside a caller's `jit`, the `shard_map` runs in the caller's
  program, in place when that `jit` donates `Y`.
- **`n_valid`** (an integer, or a replicated traced scalar) is the live width
  of `Q`. ⌈`n_valid`/`chunk`⌉ chunks run, and the columns at or past `n_valid`
  never enter, whatever they hold. `t` must be a multiple of `chunk`.
- **Every column is updated once.** The last panel is clamped to end at
  `n/P`. The columns it shares with the panel before are masked out of its `W`
  and keep their norms.
- **`column_norms(Y, *, mesh, panel_bytes, spec)`** returns the same `d` from
  the same panels. It leaves `Y` untouched and does not donate it.

Measured on one A100-80GB at the per-rank shape of a P4 N_μ = 45k select
(BFC@0.90): R = 49536 rows, 16875 local columns, a 1 GiB panel (13 panels of
1299 columns), and 330 directions in three 128-column chunks.

| deflation | per call | compiled temporaries | `Y` aliased |
|---|---|---|---|
| the sketch's own panel loop (before `project_out`) | 379.2 ms | 1.17 GiB (0.09 of the block) | yes |
| `project_out` | 378.3 ms | 1.17 GiB | yes |

- Every column off the panel overlap matches the old loop bitwise. The old
  loop projected the 12 overlap columns twice; they differ by 4·10⁻¹⁶ of
  max|Y|.
- Pass a fixed tile as `panel_bytes`, not less: at a quarter tile the same
  deflation took 463 ms, because the `(128 × w)` product keeps too few SMs
  busy.
- At P4 on MoS₂/hBN N_μ = 30k, the select's deflation takes 12.4 s and the
  device peak is 8.67 GiB, as before, and the centroids are bitwise identical.

**`replicated_gram(a, b=None, *, axes, mesh=None)`** returns $a^\dagger b$
(`b = a` when omitted) on every rank, for row slabs split over `axes`.

- **Rank order.** Each rank forms its local $a_r^\dagger b_r$, and the
  partials are added $r = 0, 1, \dots$ with `lxkit.ordered_psum`. The bits
  depend on the rank count, not on which devices hold which ranks.
- **Two entries.** With `mesh=None` it runs inside the caller's `shard_map`
  on the rank's slabs `(n/P, m)`. With `mesh` it takes the global `(n, m)` at
  `P(axes, None)`, refuses any other layout, and returns `(m, k)` at `P()`.
- **Users.** The sketch's block Gram $C^\dagger C$ and its CholQR2 Gram use it
  (m ≤ 1024 columns).

## The polar factor and spectral directions

The parallel-transport links of the dipole step need the unitary closest to an
overlap matrix $A$, $L = U V^\dagger$ for $A = U \Sigma V^\dagger$.
`polar_factor(A, mesh, *, backend='distributed', rcond=None) -> (L, s)` and
`plan_polar_factor(mesh, *, n, backend='distributed', rcond=None,
batched_route='auto') -> PolarPlan` diagonalize the Hermitian dilation

$$
H = \begin{pmatrix} 0 & A \\ A^\dagger & 0 \end{pmatrix}, \qquad
H \begin{pmatrix} u_i \\ \pm v_i \end{pmatrix}
  = \pm\sigma_i \begin{pmatrix} u_i \\ \pm v_i \end{pmatrix},
$$

with one planned eigensolve of extent $2n$, read $(u_i, v_i)$ as $\sqrt2$ times
the halves of the $n$ positive-eigenvalue eigenvectors, and form
$L = \sum_{\sigma_i > \mathrm{rcond}\,\sigma_{\max}} u_i v_i^\dagger$. It never
forms $A^\dagger A$, which would square the condition number and lose the small
singular values the link quality check reads.

- **Input:** one square `float64`/`complex128` matrix at `P('x','y')` with `n`
  divisible by both mesh axes; anything else refuses, with no implicit
  reshard. For a non-divisible extent, zero-pad to the next common multiple
  and slice the leading block of `L`; the pad's null directions fall below the
  cutoff, and `plan_polar_factor` reports the minimum pad.
- **Output:** `L` with A's shape and sharding; `s`, length `n`, real,
  descending, replicated. `rcond` is relative to $\sigma_{\max}$ (`None`:
  $n\varepsilon$), so a rank-deficient A returns its polar partial isometry.
- **Cost:** one $2n$ eigensolve and one $n^3$ GEMM, $O(n^2/P)$ memory per
  process (the dilation holds $4n^2$ elements). Hoist `plan_polar_factor` out
  of k-point loops; `polar_factor` caches plans for eager calls and refuses a
  tracer.
- **Stacks:** `PolarPlan.batched(A)` takes `(B, n, n)` at `P(None,'x','y')`.
  With `batched_route='batch_reshard'` each rank solves its `⌈B/P⌉` whole
  matrices locally; with `'auto'` each matrix takes the distributed solve. The
  dipole step picks the route from the deck's `linalg` dial (`local` →
  batch route, `distributed` → mesh solve), never from free memory.
- Compare `L` and `s` across meshes, never dilation eigenvectors, which are
  gauge-dependent.

`right_singular_vectors(W, tau, *, eigh_plan, column_extent, multiplet_tol=1e-6,
real_rows=None, max_rank=None)` returns the right singular directions with
$\sigma/\sigma_{\max} > \tau$; `leading_eigenvectors(W, r, *, eigh_plan,
column_extent, …)` returns the leading `r` eigenvectors (optionally bounded by
`rcond·max|λ|`); `retain_leading_eigenvectors(Q, values, r, *, mesh, column_extent, …)`
narrows a `leading_eigenvectors` result to a smaller width with no new
eigensolve. All three close a whole multiplet at the
cut (relative gap ≤ `multiplet_tol`), so a degenerate subspace is never split.
`W` is a square face, a face stack or a batch-layout stack; `eigh_plan` is the
caller's resolved plan of extent `m`, and its route decides local or
distributed. Singular directions are eigenvectors of the normal matrix
$W^\dagger W$ with $\sigma = \sqrt{\max(\lambda, 0)}$, one eighth of the
dilation's eigensolver flops; the cut is $\tau^2$ on $\lambda$, so
`right_singular_vectors` refuses $\tau^2 < 10^4 m\varepsilon$. On a cuSOLVERMp
plan the normal matrix $G$ is solved as $I + G/\lVert G\rVert_F$ and the
eigenvalues mapped back, because cuSOLVERMp's divide-and-conquer can fail on
the exact-zero eigenvalue cluster of $G$; this moves $\sigma$ at the cut by about
$\varepsilon\sqrt r/\tau^2$ ($3\cdot10^{-8}$ at $r = 2\cdot10^4$,
$\tau = 10^{-3}$), below the multiplet tolerance. Only the $O(m)$ spectra cross
the host, broadcast from one process as bit patterns so every rank makes the
same cut.

## Face-pinned block glue

Eager slicing, concatenation and $a + a^\dagger$ of face-sharded arrays come
out replicated, so a `(b, R, R)` block would cost $16R^2$ bytes per rank
instead of $16R^2/P$. These helpers run the same elementwise program with the
operand's face as the output sharding (one executable per function, layout and
statics), bitwise equal to the eager form:

| call | result |
|---|---|
| `hermitian_part(a)` | $(a + a^\dagger)/2$ for `(b, R, R)` |
| `hermitian_block(block, off, corner)` | $\begin{pmatrix} \text{block} & \text{off}^\dagger \\ \text{off} & \text{corner} \end{pmatrix}$, `(b, R+r, R+r)` |
| `join_columns(a, b)` | column panels `(b, n, R)` and `(b, n, r)` concatenated |
| `diagonal_like(values, like)` | $\mathrm{diag}(\text{values})$ in `like`'s dtype and face |
| `on_face(fn, out, *operands, **static)` | a module-level `fn` with outputs placed on `out` |

`face_sharding(array)` returns the `NamedSharding` of a concrete array sharded on every axis, else `None`. Traced operands and
unsharded host arrays take the plain function; no helper gathers, pads or
reshards.

## Workspace queries {#workspace}

The native libraries allocate workspace outside XLA's memory planner, so a
caller sizing a stage asks the service first. All three queries allocate
nothing and accept `float64` or `complex128` only.

- `workspace_bytes_per_rank(plan, op, shapes, dtype, checked=False)`: the device workspace
  per rank of a resolved CUDA `Plan` or `GemmPlan`. For a distributed `eigh`
  it is the cuSOLVERMp workspace rounded to 256 bytes plus one private operand
  tile `(n/P_x)(n/P_y)·itemsize`, which keeps eigh non-donating despite the
  destructive tridiagonalization; do not add that tile again. A local eigh
  returns the cuSolverDn workspace plus a 4-byte info word. A distributed
  `gemm` has none: `panel_matmul`'s panels are XLA's. Query collectively on
  the real mesh; off CUDA it returns 0, except a local eigh on ROCm (its native scratch,
  `local_eigh_workspace`).
  `checked=True` also covers the native scratch of a gathered EIGH retry
  admitted by that plan, for pricing its complete checked executable.
- `matmul_workspace_bytes_per_rank(mesh, shapes, dtype, *, backend,
  batched_route)`: the same query for a `matmul` route.
- `local_eigh_workspace(mesh, share, n, dtype)`: native scratch outside the
  compiled buffers for the rank's actual local share of EIGH matrices in a
  round. CUDA charges `share` times the cuSOLVERDn size query; CPU returns zero.
Operand carriers, transpose staging, communication buffers and persistent
context resources are the caller's to admit.
`provider_contexts(plan)` returns the current extra vendor-grid allowance as
an `lxkit.memory.Term`: cuSOLVERMp, ScaLAPACK and ELPA use the run's existing
context owner; pure-JAX, one-device and panel providers add none. A run that
already withheld distributed contexts returns zero. Read it at admission,
not when caching a program's intrinsic workspace price.

## Round-off tolerance {#roundoff}

`roundoff_tol(n, dtype=complex128)` is `ROUNDOFF_MARGIN · n · eps(dtype)` with
`ROUNDOFF_MARGIN = 64`. It is the relative bar of every Hermiticity check: the
checked local eigh, `leading_eigenvectors` on a distributed solver and its
spectrum diagnostic, the bare response-moment gate
(`gw.response_bank._check_bare_hermitian`) and the dense DFT Hamiltonian
(`psp.run_dense_h`). Each check compares `max|A − A^H| / max|A|` against it, with
`n` the matrix side when the inner length of the products is not known. A
fixed `1e-12` is below the round-off of a GEMM-built Hermitian once `n·eps`
passes it (n ≈ 4500 in complex128). A refusal therefore names a wrong input,
such as a missing conjugate or an unsymmetrized product, and never round-off.

## Vocabulary and introspection

| name | purpose |
|---|---|
| `BACKEND_CHOICES`, `EIGH_BACKENDS`, `CHOLESKY_BACKENDS`, `LU_BACKENDS`, `OPS`, `NATIVE`, `NATIVE2D`, `ONE_DEVICE`, `MATMUL_BACKEND_CHOICES`, `BATCHED_ROUTES`, `BATCHED_ROUTE_CHOICES`, `BATCHED_ROUTE_DEFAULT` | the vocabularies, importable with no native library so a deck parser needs no FFI |
| `analytic_op_bytes`, `analytic_single_matrix_bytes`, `decide_route`, `RouteDecision`, `ANALYTIC_TILE_BYTES`, `SINGLE_MATRIX_DISTRIBUTE_BYTES`, `BATCH_EIGH_TILES`, `ONE_DEVICE_LU_TILES`, `CHOLESKY_LOCAL_TILES`, `one_device_max_n`, `one_device_round_n`, `size_route_note` | the unified analytic byte model and local-vs-distributed routing decision rule (shared across CUDA, ROCm and CPU; zero hardcoded matrix-size thresholds) |
| `RoutingDecision`, `record_routing_decision`, `routing_decisions`, `reset_routing_decisions` (also `Plan.routing_decisions()` / `Plan.reset_routing_decisions()`) | the unified routing ledger consumed by `gw.production_report`'s QC `ROUTING SUMMARY` table |
| `chol_qr2`, `batched_chol_qr2`, `batched_gram_right_svd`, `batched_hermitian_subspace_eigh`, `distributed_chol_qr2` | shared two-pass Cholesky-QR2 orthonormalization (with automatic rank-deficient fallback to Householder QR, $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$) and low-rank Gram SVD / Hermitian subspace eigensolvers used across `active_subspace`, `gw.response_pencil`, `gw.tangential_directions`, `bandstructure.fh_interp` and `solvers.pseudobands{,_v2}` |
| `resolve_backend(op, requested, mesh, *, n=None, compute_evecs=True)` | the raising probe |
| `list_backends(op, mesh)` | the never-raising report, for startup banners |
| `resolve_matmul_backend(requested, mesh, *, batched_route)` | the GEMM route a request names (`panel_matmul` or `off`) |
| `mesh_key(mesh)`, `mesh_platform(mesh)`, `mesh_is_cpu(mesh)` | a hashable mesh identity (axes, extents, platform, device ids) and its predicates; key any cache whose value does not retain the mesh on `mesh_key`, because two same-shaped meshes over different devices lower to different handlers |
| `dial_key()`, `probe_target`, `has_target`, `backend_module` | the factory cache key and the capability probes (absent vs broken) |
| `room_class(cache, key, room, build)` | cache a program choice while its recorded room tests give the same outcomes; cached values must retain geometry/programs only |
| `room_test(test, room)` | evaluate a price-versus-room predicate and record it for enclosing `room_class` builds; use this when a caller supplies its own compiled chooser |

## Rules for callers

- **No `jnp.linalg.svd` or `eigh(A.H @ A)` at a consumer.** Use
  `polar_factor`, or hoist `plan_polar_factor` for a streamed loop.
- **No Python loop over the batch axis.** Use `Plan.batched`: a loop hands
  the compiler `B` separate calls.
- **No backend from the environment.** The `linalg` deck dial chooses; the
  environment only says which library exists.
- **No eigenvector comparison across meshes.** Degenerate subspaces have no
  canonical basis; compare eigenvalues or gauge-invariant contractions
  ($Z\,\mathrm{diag}(w)\,Z^\dagger$, projectors, $|Z^\dagger Z'|$).
- **No branching on `plan.backend` or token internals**, and no `try/except`
  around a refusal: an explicit backend that cannot be honoured must stop the
  driver.
- **No hand-built mesh identities** (`id(mesh)` is safe only when the cached
  value retains the mesh) and no `sys.path` edits: an installed consumer
  imports `distrib_la` directly.
