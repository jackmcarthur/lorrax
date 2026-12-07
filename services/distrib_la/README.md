# distrib_la

`distrib_la` is LORRAX's standalone dense linear algebra service over a 2-D JAX
`Mesh` with axes `('x', 'y')`: Hermitian eigensolves, Cholesky and LU solves,
distributed and active-range GEMMs, polar factors and spectral direction cuts,
tall-skinny CholQR2 / subspace eigh, distributed non-negative quadratics,
per-leg local solver wrappers, and fixed-capacity active-subspace algebra.

Runtime dependencies are `lxkit`, JAX, and NumPy; it imports nothing from
LORRAX's `src/`. Native vendor libraries (ScaLAPACK, ELPA, cuSOLVERMp,
rocSOLVER, plus NVRTC/hipRTC active-range GEMM and active-subspace kernels) are
**not** Python dependencies: `distrib_la.loader` opens the LORRAX native FFI
leg (`liblorrax_ffi.so`, `liblorrax_ffi_rocm.so`, or `liblorrax_ffi_host.so`)
at run time. Without those libraries, `distrib_la` still imports, reports its
capabilities, and runs all pure-JAX routes.

## What lives here & when to reuse it

Import **top-level names only** (`import distrib_la as dla`); importing
`distrib_la.<submodule>` from outside fails `tools/lint/test_layering.py`.

| Task | Entry point (`distrib_la.*`) | Mesh sharding contract | Complexity / caveats |
|---|---|---|---|
| Planned dense `eigh`, `cholesky`, `solve_lu` | `plan`, `Plan`, `ensure_sharding`, `checked_program` | `P('x','y')` or `P(None,'x','y')` in/out; `w` replicated | Two-phase (eager resolve, trace-safe call); `eigh` & `solve_lu` probe-checked |
| Local-batch vs whole-mesh routing & ledger | `decide_route`, `analytic_op_bytes`, `routing_decisions`, `room_class` | Pure shape/byte math on `(op, nb, n, dtype, mesh, room)` | Zero throwaway compiles; models HBM wall + 2-D comm/utilization crossover |
| Resident batch-layout execution | `batch_layout`, `local_batch`, `is_batch_layout` | `P(('x','y'),None,...)` (`B_p = ceil(B/P)*P`) | One `all_to_all` over `('x','y')` each way; resident factors never move |
| Eager & planned GEMM / active-range GEMM | `matmul`, `gemm_plan`, `local_gemm_plan`, `panel_matmul`, `batch_gram` | Face `P(None,'x','y')` or axis `P(None,'x',None)` / `P(None,None,'y')` | Distributed GEMM is always XLA 2-D SUMMA (`panel_matmul`); active-range uses NVRTC/hipRTC device-bounds kernel on CUDA/ROCm |
| Flattened-mesh column projection & Gram | `project_out`, `column_norms`, `replicated_gram` | `P(None,None,flat)` column face; `P(flat,None)` row slab | In-place column-panel MGS (donates `Y`); rank-ordered `ordered_psum` Gram |
| Polar factor & spectral direction cuts | `polar_factor`, `plan_polar_factor`, `right_singular_vectors`, `leading_eigenvectors`, `leading_eigenvectors_above`, `retain_leading_eigenvectors` | `P('x','y')`, `P(None,'x','y')`, or `P(('x','y'),None,None)` | Polar uses $2n$ Hermitian dilation; direction cuts close boundary multiplets on device (`RetainedSpectrum` lazy host read) |
| Tall-skinny QR & low-rank subspace eigh | `chol_qr2`, `batched_chol_qr2`, `distributed_chol_qr2`, `batched_gram_right_svd`, `batched_hermitian_subspace_eigh` | Local `(..., m, n)` or `shard_map` row blocks | Two-pass CholQR2 with automatic Householder/TSQR fallback; $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$ |
| Distributed non-negative SPD quadratic | `solve_nonnegative_quadratic` | `A` float64 `P('x','y')`, `b` / `x` on `P('x')` | Eager block principal pivoting over distributed LU; donates `A` and `b` |
| Per-leg local solvers (1-device / inside `shard_map`) | `eigh_local`, `checked_local_eigh`, `native_eigh_jacobi`, `solve_local`, `lu_solve_local`, `tri_solve_local`, `svd_local`, `lstsq_local`, `lstsq_hessenberg_local` | Rank-local arrays | Encapsulates ROCm reflector/batched `rocSOLVER`, `>2^31`-byte LU span block, and QR-SVD; bit-identical JAX defaults on CPU/CUDA |
| Active-subspace algebra & CGS2 | `plan_subspace`, `plan_local_subspace`, `plan_orthogonalization` | Row axis unsharded, vector axes cover every nontrivial mesh axis | Fixed capacity $M$, runtime `[start, count)` without recompile; zero-sync device-descriptor kernels on CUDA & ROCm |
| Face-pinned block glue & workspace queries | `hermitian_part`, `hermitian_block`, `join_columns`, `diagonal_like`, `on_face`, `workspace_bytes_per_rank`, `lu_workspace_query`, `local_eigh_workspace`, `eigh_stack_bytes` | Face `P(None,'x','y')` | Prevents eager replication of face blocks; query-only native scratch pricing |

## Install & smoke check

```bash
cd services/distrib_la
python -m pip install -e ../lxkit -e .
python -c "import distrib_la; print(distrib_la.BATCHED_ROUTE_CHOICES)"
```

## Documentation

- [The API](../../docs/services/distrib_la/api.md): layouts, plans, routing,
  factor/solve, GEMM, active ranges, polar/spectral cuts, CholQR2, workspace
  queries, and refusals.
- [Backends](../../docs/services/distrib_la/backends.md): per-leg library map
  (CUDA, ROCm, CPU), the `linalg` deck dial (`local | distributed | auto`),
  guard ladder, size/analytic routing, and how to add a backend.
- [Active subspace](../../docs/services/distrib_la/subspace.md): fixed-capacity
  buffers, zero-sync device-descriptor operations, CholQR2/TSQR, and CGS2 for
  iterative eigensolvers.

`bench/` holds backend checks and benchmarks that run on a real mesh; they are
not a pytest suite.
