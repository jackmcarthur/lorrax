# distrib_la

`distrib_la` is LORRAX's standalone dense linear algebra service over a 2-D JAX
`Mesh` with axes `('x', 'y')`: Hermitian eigensolves, Cholesky and LU solves,
distributed and active-range GEMMs, polar factors and spectral direction cuts,
tall-skinny CholQR2 / subspace eigh, distributed non-negative quadratics,
per-leg local solvers, and fixed-capacity active-subspace algebra.

Runtime dependencies are `lxkit`, JAX, and NumPy (zero imports from LORRAX
`src/`). Native vendor libraries (cuSOLVERMp, ScaLAPACK, ELPA, rocSOLVER, plus
NVRTC/hipRTC active-range GEMM and active-subspace kernels) are loaded at run
time by `distrib_la.loader` from `liblorrax_ffi.so`, `liblorrax_ffi_rocm.so`, or
`liblorrax_ffi_host.so`. Without those libraries, `distrib_la` still imports and
runs all pure-JAX routes.

## Usage & public surface

Import **top-level names only** (`import distrib_la as dla`); submodule imports
from LORRAX fail `tools/lint/test_layering.py`.

| Surface | Entry points (`distrib_la.*`) |
|---|---|
| Planned dense factorizations & split Cholesky | `plan`, `Plan`, `ensure_sharding`, `checked_program`, `cholesky_factor`, `cholesky_solve` |
| Automatic HBM + speed routing & ledger | `decide_route`, `analytic_op_bytes`, `routing_decisions`, `room_class`, `batch_layout`, `local_batch` |
| GEMMs, SUMMA, active ranges & flat mesh | `matmul`, `gemm_plan`, `local_gemm_plan`, `panel_matmul`, `batch_gram`, `project_out`, `column_norms`, `replicated_gram` |
| Polar, spectral cuts, CholQR2 & quadratics | `polar_factor`, `plan_polar_factor`, `right_singular_vectors`, `leading_eigenvectors`, `chol_qr2`, `face_chol_qr2`, `solve_nonnegative_quadratic` |
| Per-leg local solvers & active subspace | `eigh_local`, `solve_local`, `svd_local`, `lstsq_hessenberg_local`, `plan_subspace`, `plan_local_subspace`, `plan_orthogonalization` |
| Face block glue & workspace/tol queries | `hermitian_part`, `hermitian_block`, `join_columns`, `on_face`, `workspace_bytes_per_rank`, `lu_workspace_model`, `roundoff_tol` |

## Install & smoke check

```bash
cd services/distrib_la
python -m pip install -e ../lxkit -e .
python -c "import distrib_la; print(distrib_la.BATCHED_ROUTE_CHOICES)"
```

## Documentation

See [docs/services/distrib_la.md](../../docs/services/distrib_la.md) for full
API contracts, automatic `eta_mp` routing, backend matrix, guard ladder, active
subspace / CGS2, and adding a backend. `bench/` holds real-mesh backend checks
and benchmarks (not a pytest suite).
