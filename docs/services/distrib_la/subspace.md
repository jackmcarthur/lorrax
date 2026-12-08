# distrib_la: the active subspace

Iterative eigensolvers grow a basis of vectors under `jax.jit`, where array
shapes are static while the active basis size changes at every iteration. This
page documents `distrib_la`'s fixed-capacity active-subspace and CGS2
orthogonalization plans, which allocate buffers once at capacity $M$ and
compute only on runtime `[start, start+count)` rows. The solvers built on them
are [Iterative eigensolvers](../../architecture/iterative_eigensolvers.md); mesh
layouts and promise semantics are in [the API](api.md).

## What lives here & when to reuse it

| Task | Entry point | Source module | Sharding contract | Complexity / caveats |
|---|---|---|---|---|
| Full active-subspace plan (local or distributed) | `distrib_la.plan_subspace` | `distrib_la.subspace` | Row axis 0 unsharded; vector axes cover every nontrivial mesh axis | `complex128` + JAX x64 required; CUDA & ROCm both use zero-sync `devsize` kernels |
| One-device native GPU subspace plan | `distrib_la.plan_local_subspace`, `LocalSubspacePlan` | `distrib_la.active_subspace` | Single-device operands (refuses distributed/CPU via `GATE subspace_native`) | 7 `devsize` handlers (`active_devsize.cc`) + `_capacity_eigh`; zero per-call host sync |
| Standalone CGS2 orthogonalization | `distrib_la.plan_orthogonalization` | `distrib_la.subspace` | Same as `plan_subspace` | Omits eigensolver/QR state; `native_collectives=True` is CUDA-only (`cuda_nccl`) |
| Route query | `distrib_la.subspace_route`, `SUBSPACE_ROUTE` | `distrib_la.subspace` | Process leg key (`cpu`/`CUDA`/`ROCM`) | `{"cpu": "host", "CUDA": "native", "ROCM": "native"}`, fallback `"xla"` |

## The objects

A plan fixes three Python integers before tracing: **capacity** $M$, Ritz
count `n_eig`, and maximum **block width** $b$ (`max_block_size`, default
`n_eig`). Every array is `complex128` and allocated once at full capacity:

| object | shape | meaning |
|---|---|---|
| basis $V$ | `(M, *vector_shape)` | basis vectors as rows; inactive rows are never read (may hold NaN) |
| images $HV$ | `(M, *vector_shape)` | operator applied to each basis row |
| projected matrix $H$ | `(M, M)` | $H_{ij} = \langle v_i \vert H \vert v_j\rangle$ on the active block |
| block $P$ | `(b', *vector_shape)`, $b' \le b$ | new directions / corrections |
| coefficients $C$ | `(M, b')` | overlaps $\bar V P^{\mathsf T}$, or Ritz coefficients `(M, n_eig)` |

Runtime window indices (`start`, `count`, `active`) are traced integer scalars,
so growing the basis never triggers recompilation. When distributed,
`vector_sharding` must be a `NamedSharding` with axis 0 unsharded (`None`) and
trailing axes partitioning across every mesh axis of extent $> 1$ (no vector
is ever gathered onto fewer than all ranks).

## Planning and routes

```python
from distrib_la import plan_subspace

plan = plan_subspace(capacity=M, n_eig=k, vector_sharding=sharding,
                     max_block_size=b, native_collectives=False)
print(plan.workspace_specs)   # declared scratch before lowering
```

`plan_subspace(*, capacity, n_eig, vector_sharding=None, max_block_size=None, native_collectives=False)`
validates `1 <= n_eig <= capacity < 2**31`, `jax_enable_x64`, and
`vector_sharding`, then selects a provider from `SUBSPACE_ROUTE`
(`{"cpu": "host", "CUDA": "native", "ROCM": "native"}`, unknown vendor → `"xla"`):

| route | leg | plan class | mechanism |
|---|---|---|---|
| `native` | CUDA, ROCm | `LocalSubspacePlan` | 7 run-time-compiled device-descriptor handlers (`active_devsize.cc`, `NATIVE_HANDLERS = {"CUDA": "devsize", "ROCM": "devsize"}`) reading `[start, count]` on device + `_capacity_eigh` — **zero per-call host sync** |
| `xla` | reference / unmapped leg | `XlaSubspacePlan` | Power-of-two row-slice device products (`_active_local.interval_rows`, width $\le 256$) + `eigh_local` on static extents $64, 128, \dots, M$; no host callback |
| `host` | CPU | `CpuSubspacePlan` | Active-slice NumPy BLAS/LAPACK via `jax.pure_callback` (uses `np.asarray` views to avoid CPU dispatch deadlocks) |
| distributed wrapper | any (`mesh.size > 1`) | `DistributedSubspacePlan` | Wraps local plan in `shard_map`; each rank operates on its vector tile and sums only `(M, b')` / `(M, M)` coefficients via `lxkit.ordered_psum` |

**Zero-sync GPU native route (`LocalSubspacePlan`).** Both CUDA and ROCm run
the same leg-neutral `devsize` handlers (`src/ffi/cpp/active_subspace/active_devsize.cc`,
compiled via NVRTC/hipRTC and cached under `user_cache_dir('active_subspace')`):

- `NATIVE_LOCAL_OPS` probes **7** targets: `lorrax_active_subspace_{project, reconstruct, ortho, store, gram, subtract, subtract_gram}` (the eigensolve runs through `_capacity_eigh` rather than a custom FFI handler).
- Every op reads its `[start, count]` / `[active, columns, compute_image, start]`
  descriptor on the device with zero D2H copy and zero stream sync; invalid
  runtime windows poison outputs with NaN (matching `XlaSubspacePlan`).
- **`_capacity_eigh`:** mirrors the active block's lower triangle, fills the
  inactive diagonal with distinct shifted sentinels in $[2b, 4b)$ ($b$ the
  block's Gershgorin bound) so active eigenvalues sort first, and solves via
  `local_eigh._solve` (ROCm conjugates by the fixed Householder reflector
  $H A H$; CUDA solves directly without reflector). Missing eigenvalues return
  `+inf` and unused columns zero. Cost is $O(M^3)$ per call with zero host sync.
- `plan_local_subspace(*, capacity, n_eig, max_block_size=None)` resolves the
  one-device native plan directly, refusing CPU (`GATE subspace_native`) or any
  missing handler with no silent fallback.

`tests/gates/test_subspace_native_gate.py` gates the native CUDA/ROCm plans against
`XlaSubspacePlan` to `1e-12` relative on the same device.

## The operations

| method | computes | cross-rank communication |
|---|---|---|
| `store(V, HV, P, HP, start, count)` | writes `count` rows at `start` in place (aliased) | none |
| `project(V, HV, active, H, start, count)` | new rows/cols of $H$ against `[0, active)` | new panel only, `ordered_psum` |
| `gram(V, P, active, *, start=0)` | $C = \bar V_{[start, start+active)} P^{\mathsf T}$ | `(M, b')` coefficients, `ordered_psum` |
| `eigh(H, active)` | lowest `n_eig` pairs of leading `active × active` block (missing `+inf`, unused cols `0`) | none (replicated `H`) |
| `reconstruct(V, HV, C, active, template, *, columns=None, compute_image=True, start=0)` | $X = C^{\mathsf T} V$, $HX = C^{\mathsf T} HV$ on active rows | none |
| `orthogonalize(V, P, active, *, start=0)` | CGS2 of `P` against `[start, start+active)` | coefficients only |
| `qr(P)` | reduced QR via `batched_chol_qr2` (local) or `distributed_chol_qr2` (distributed) | small `(b', b')` Gram (or stacked $R$ on TSQR fallback) |
| `normalize(P, rank)` | second-Gram whitening of the first `rank` rows (square block-sized plan) | via `project` |

**CholQR2 with TSQR fallback.** Every plan's `qr` delegates to
`distrib_la.chol_qr`: local blocks run `batched_chol_qr2` (two-pass
GEMM + Cholesky + `triangular_solve`, falling back to `jnp.linalg.qr` when
ill-conditioned), and distributed blocks run `distributed_chol_qr2` (reducing
only `(b', b')` Gram via `lxkit.ordered_psum`, entering exact TSQR
synchronously on every rank if Cholesky fails or loses orthogonality). Both
maintain $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$.

## CGS2 orthogonalization {#cgs2}

$$C = \bar Q\,P^{\mathsf T}, \qquad P \leftarrow P - C^{\mathsf T} Q,$$

applied twice against basis rows $Q = V_{[start, start+count)}$. Does not
normalize `P` or orthogonalize within `P` (`qr`/`normalize` do that); an empty
interval leaves `P` unchanged; inactive basis rows may contain NaN.

For standalone CGS2 without eigensolver/QR state, call
`plan_orthogonalization(*, capacity, max_block_size, vector_sharding=None, native_collectives=False)`:

```python
from distrib_la import plan_orthogonalization

ortho = plan_orthogonalization(capacity=512, max_block_size=32,
                               vector_sharding=sharding)
block = ortho(basis, block, count, start=start)   # complex128; start/count traced
```

`start` and `count` must agree across ranks. `ortho.backend` reports the
resolved implementation:

| `ortho.backend` | when | mechanism |
|---|---|---|
| `cuda` / `rocm` | one GPU | `lorrax_active_subspace_ortho` (`devsize`, zero host sync, `P` aliased) |
| `cuda_jax_collectives` / `rocm_jax_collectives` | distributed GPU (default) | local `gram` → `ordered_psum` → fused `subtract_gram` (`P` aliased) → `ordered_psum` → `subtract` (`devsize`, zero host sync) |
| `cuda_nccl` | distributed CUDA with `native_collectives=True` (1 GPU/process on full `('x','y')` mesh; ROCm refuses with `GATE subspace_native_collectives`) | `lorrax_active_subspace_distributed_ortho` (`active_ops.cc`): reuses cuSOLVERMp's NCCL context, checks range agreement via a fixed-size exchange, all-reduces only the `count × b'` active coefficients per pass |
| `xla` / `xla_jax_collectives` | XLA route (1 device / distributed) | `XlaSubspacePlan` device products (+ two `ordered_psum`s when distributed) |
| `cpu_callback` / `jax_collectives` | CPU (1 device / distributed) | NumPy `pure_callback` on local tiles (+ two `ordered_psum`s when distributed) |

`native_collectives=True` is opt-in because it initializes cuSOLVERMp's NCCL
context (collective at plan time, not safe from concurrent host threads, and
adds host range checks/stream synchronization on that context).

## Memory and synchronization

`workspace_specs` declares XLA-owned scratch added by the plan:

| entry | shape & dtype | present on | purpose |
|---|---|---|---|
| `gram` | `(M, b)` `complex128` | `LocalSubspacePlan` (+ `DistributedSubspacePlan`) | local overlap coefficients |
| `blas` | `(4 MiB,)` `uint8` | `LocalSubspacePlan` (+ `DistributedSubspacePlan`) | k-split partials scratch (`devsize`) / cuBLAS scratch (`cuda_nccl`) |
| `qr_r` | `(b, b)` `complex128` | `LocalSubspacePlan` (+ `DistributedSubspacePlan`) | local QR factor |
| `qr_stacked_r` | `(P·b, b)` `complex128` | `DistributedSubspacePlan` | TSQR fallback gathered $R$ factors |
| `orthogonalization_ranges` | `(2P,)` `int32` | `DistributedSubspacePlan` with `cuda_nccl` only | cross-rank interval agreement check |

`XlaSubspacePlan` and `CpuSubspacePlan` declare `{}` (their scratch is XLA
temporaries or host LAPACK memory). On GPU, every local `devsize` op and
`_capacity_eigh` runs **without** per-call host synchronization; only the
opt-in `cuda_nccl` handler synchronizes for its NCCL range check, and CPU
`pure_callback` transfers to host. Inspect full buffer schedules via
`executable.memory_analysis()`.

## Consumers

- **Planned block Davidson** (`solvers.davidson_fixed`, used by `psp.run_nscf`,
  `bse.bse_solve`, and `bse.exciton_bands`) allocates two plans (capacity $M$
  and block $b$) from `plan_subspace`.
- **Structure-preserving Davidson** (`solvers.bse_sp_davidson`, used by
  `bse.bse_nontda` and `bse.exciton_bands`) uses `store`, `gram`, and
  `reconstruct` from two `plan_subspace` plans in a host loop with fixed-shape
  buffers (it never calls `orthogonalize` or `eigh`).

*(Note: jitted block Lanczos was retired on 2026-11-27; `solvers.lanczos.simple_lanczos_eig`
is a standalone Python loop for DOS bounds and does not use `plan_subspace`.)*
