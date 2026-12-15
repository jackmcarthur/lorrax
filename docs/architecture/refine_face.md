# The face step of the Coulomb refinement

The face step (`--refine-step face`, default of `kmeans_cli`) evaluates the
Coulomb-weighted ISDF objective $J = (J_v + J_x)/2$ and its analytic Wirtinger
gradient on a band sketch, with every $N_\mu \times N_\mu$ operator sharded
across the 2-D device mesh (`--refine-step kernel` selects the smaller-cell
step; see [Coulomb refinement](coulomb_refinement.md)). Equations and accuracy
calibration live in `manual/docs/theory/centroid-selection.md`; CLI flags live
in [Drivers](../drivers.md).

**Gen-2 1-$q$ architecture (Waves 28A / 29H / 30):** Zero `N × pairs`
intermediates and zero persistent `dX/du` arrays are ever materialized. On
`16×A100-80GB`, the Gen-2 face step admits up to `N_μ = 179.9k–191k`
(`<= 30 GB/GPU` at `86.9k`), and runs live on `4×A100` in `40.1 s` (`45.42 s`
end-to-end `kmeans_cli --refine coulomb` on `MoS₂ 4×4`).

Notation: `N` points, `N'` mesh-padded points, `n_k` full-zone k-points, `n_q`
q-points (TRS-reduced on `mesh` when TRS holds, e.g. `9 → 5`), `n_s` spinors,
`n_G` plane waves, `P = p_x p_y` devices, `K_L, K_O, K_V` sketch sizes
(`K_R = K_O + K_V`, `n_b = K_L + K_R`), `n_e = n_j + n_occ` exact validation
bands, `n_p` descent probes (`4` default; `8` validation probes).

## Modules and call path

| module | level | owns |
|---|---|---|
| `centroid/refine_stage.py` | host | policy (`refine_policy`, `face_sketch_sizes`, `face_bytes_estimate`), band intake (`keep_face_bands`, `face_bands`), orbital route (`orbital_route`), stage (`prepare_refine_context`, `refine_selection`) |
| `centroid/refine_sketch.py` | host + mesh | sketch sizing (`default_sketch`, `fitted_sketch`, `block_mix`) and G-sharded mixing (`ChunkMixer`, `ShardedCarriedBands`, `mix_band_chunks`, `spread_mixed`) |
| `centroid/refine_face.py` | mesh | `value_and_grad_face`, streamed `exchange_sums_face`, `route_verdict`, agreed `card_bytes`, 1-$q$ subtiled Gram + donated Cholesky / FP32-`L_host` FP64-IR/PCG programs |
| `centroid/refine_descent.py` | host | NumPy L-BFGS with default orbit scaling in `face_metric`, optional curvature in `refine_tangent` and `refine_curvature` |
| `centroid/face_grid.py`, `face_gram.py`, `face_projection.py`, `face_split.py` | mesh | Bounded owner optimizations for `balanced` descent |

Collaborators: `refine_probes.project_probes` / `project_probes_sharded`
(`all_to_all` probe projections), `refine_descent.refine_points_face` (L-BFGS on $J$ in reduced orbit coordinates with `_ops_in_descent_group`
closure), `es_nufft` / `common.sphere_fft.SphereBoxPlan` (`eval_bloch_nufft` &
`pull_bloch_nufft`), `sampling_metric.build_feature_metric_diagonal` (vacuum-slab
support mask + `band_sink`), and `distrib_la` (`cholesky_factor` /
`cholesky_solve` with `donate=use_trans`, `batch_layout`, `plan("solve_lu")`).

Call order in `kmeans_cli.select_points`:
1. `refine_policy`: checks `route_verdict` and `face_sketch_sizes` against
   `0.85 * card_bytes` (floor `1.5` pairs/point, `K >= 32`); declines cleanly
   under `--refine auto` if infeasible.
2. `keep_face_bands`: attaches a bounded `ChunkMixer` (`<= 256 MiB/dev`,
   `sharded=True` → `ShardedCarriedBands` above `16 GiB`) as `band_sink` to the
   weight sweep when the WFN holds the full k-grid as raw rows (`full_grid_rows`,
   accepting QE's `[-1/2, 1/2)` k-lists). Otherwise falls back to
   `mix_band_chunks` (band-sharded re-read) or `spread_mixed` (unfolded WFN).
   Because `block_mix` draws columns deterministically from `[seed + 4242, block]`,
   a smaller sketch takes the prefix of `SKETCH_KEPT = 64` (`narrow_kept`).
3. `prepare_refine_context`: re-checks `route_verdict` at the real count and
   agreed `card_bytes`, resolves `face_sketch_sizes`, acquires sketched/exact
   bands, and selects `orbital_route` (1-slot or multi-slot streamed `u_grid`
   ES-NUFFT vs direct PW below `FACE_GRID_MIN_PW`).
4. `refine_selection`: projects probes once per $q$ set, runs the selected optimizer (`2`-phase continuation `FACE_TWO_PHASE` for `n_q >= 4`,
   stopping when $J$ drops `< 3%` over 5 accepted iterates or `--refine-stop-at`
   passes), evaluates streamed `exchange_sums_face` (reusing `L_host` at `disp=0`),
   and checks cross-rank SHA-256 agreement (`GATE refine_rank_agreement`).

## Gen-2 memory layout & zero-`N×pairs` execution

| object | layout / bound | design contract |
|---|---|---|
| `u_grid` / direct PW | `(k, channel_block)`-sharded across all `P` devices; budget-gated 1-slot streaming (`_U_GRID_RESIDENT_FRACTION = 0.25`) | No GPU idles when `n_k < P`; under TRS only TRS-irreducible k-points are stored (`-k` derived pointwise via $\Theta$ to `1e-16`). |
| `X_loc` (mesh route) | `(n_k, n_b, n_s, N')` at `P(None, None, None, ('x','y'))` (`O(1/P)` per GPU) | Evaluated via `es_nufft.eval_bloch_nufft` / `SphereBoxPlan` (`<= 512 MiB` direct PW chunk below threshold); pullback via `pull_bloch_nufft` with **zero persistent `dX/du`**. |
| `_forms`, `_rhs`, Wirtinger `dS/dX` | `k`-streamed tiled GEMMs (`<= 256 MiB` `_CONTRACTION_TILE_BYTES`) | **Zero `(n_k, K_L, K_R, N)` materialization** and zero reverse-mode AD tape; variational residual norms `||c - conj(T^a)||^2 + lam||a||^2` avoid catastrophic cancellation. |
| 1-$q$ Pair Gram `G_q + lam` | `P(None, 'y', 'x')` col-major, built in `<= 128 MiB` tail-padded subtiles (`FACE_GRAM_ALL_Q=True`) | Single-pass subtile-outer all-$q$ TRS Gram (`9 → 5` $q$-reduction), GPU-resident when headroom permits else `QHostSpill`; `~1.15×` tile peak regardless of `n_s`. |
| Recycled `L_host` + PCG | Host `c64`/`f32` (`FACE_L_HOST_FP32=True`, `2–4×` less RAM), `<= 256 MiB` D2H/H2D via `_parallel_copy_2d` | Upcast on GPU to `c128`/`f64` to precondition FP64 iterative-refinement / matrix-free block-PCG (`rtol <= 1e-11`, `xtol <= 1e-10`, unified host cap `_UNIFIED_HOST_FRACTION = 0.55`). |
| Exact validation | Streamed band & point chunks (`_EXACT_GRID_TILE_BYTES <= 3 GiB`, `FACE_NUFFT = (6, 1.5)` via `SphereBoxPlan`) | An evaluation never touches exact bands; validation reuses cached `L_host` (`disp == 0`) and drops all exact-band device buffers on return. |

## Solve routes (`owners` vs `mesh`)

Every evaluation solves `a = (G_q + lam)^-1 b` and `z = (G_q + lam)^-1 (b_D - G_D a)`.
`route_verdict(n_points, n_q, mesh, route, card)` decides identically on every
rank from shapes, agreed `card_bytes`, and available `distrib_la` backends:

- **`owners`:** moves whole `G_q` via `distrib_la.batch_layout` to $q$-owners
  and uses local Cholesky with `distrib_la.tri_solve_local`. The half-card
  check counts the exchange and the per-owner batches, including padding.
- **`mesh` (1-$q$ distributed Cholesky + recycled-L PCG, default on square meshes):**
  keeps `G_q + lam` distributed on the 2-D face, pads rough local extents so
  `mb_eff >= 128`, uses exact `float64` `dpotrf`/`dpotrs` on real-symmetric TRIM
  $q$-points (`2q ∈ Z^3`, `FACE_REAL_TRIM_Q=True`, `~4×` faster at $\Gamma$),
  and factors **once** in-place via `distrib_la.cholesky_factor(..., donate=use_trans)`
  (`cuSOLVERMp potrf`/`potrs` on CUDA, `native2d` on ROCm/CPU) reused for both
  `a` and `z`. Includes a matrix-free residual guard (`<= 1e-4`), grid-agreed
  pivoted-LU fallback for non-PD trial steps, and host-cached FP32 `L_host`
  preconditioning FP64 IR/PCG across small L-BFGS moves (auto-refreshing `potrf`
  on large moves or PCG stall).
- **`mesh` LU fallback:** non-square meshes or `FACE_MESH_SOLVER = "lu"` solve
  $q$-groups through `distrib_la.plan("solve_lu", ...)` (`MESH_FACE_COPIES = 3`).
- **`auto`** picks `owners` when whole matrices fit half a card, else `mesh`.

### Balanced owner optimizations

The default optimizer estimates one scale per movable orbit from accepted
L-BFGS steps. With insufficient history it uses a scalar inverse scale.
The kernel step retains its log-objective solver.
When memory permits, the forward pass retains local orbital derivatives and
the Gram tiles reuse projectors across $q$. On supported four-device scalar
layouts the probe projection distributes bands. The five-$q$ solve assigns
one nonzero $q$ and one of four $\Gamma$ columns to each GPU. Its real
factor solves the real and imaginary parts together. If the ratio of the
largest imaginary and real entries of the physical $\Gamma$ Gram is not
below $10^{-13}$, all ranks revert to the ordinary complex solve.
For the scalar nine-k, five-q, 192-band sketch on a 3 × 3 device mesh,
each GPU can build both triangles of its Gram tile from local orbitals.
This avoids exchanging transpose tiles across nodes. Other layouts keep
the general solver.

### Cross-rank lockstep & refusal gates

Every rank must compile identical programs in identical order: chunk plans derive
from shapes alone, padded k/q/points run identical zero/identity kernels,
`card_bytes` is the host-KV-agreed minimum across processes, and `ChunkMixer`
declines identically on all ranks.

- `GATE refine_face_route`: neither `owners` nor `mesh` can run on the mesh/card.
- `GATE refine_face_grids`: device NUFFT grids exceed card capacity.
- `GATE refine_face_value`: non-finite $J_v$/$J_x$, $J_v \notin [0, 1]$, or
  $J_x \notin [0, J_v\,\text{norm}_v/\text{norm}_x]$ (slack `1e-6`).
- `GATE refine_rank_agreement`: post-L-BFGS row SHA-256 differs across ranks.
- `GATE refine_not_converged`: `--refine-iterations` reached before `< 3%` drop.

## Constants & verification

| constant | value | module |
|---|---|---|
| `SKETCH_MIN`, `SKETCH_STEP`, `SKETCH_PAIRS_PER_POINT`, `SKETCH_FLOOR_PAIRS` | `32`, `16`, `4`, `1.5` | `refine_sketch` |
| `SKETCH_KEPT`, `SKETCH_STREAM`, `KEEP_HOST_BYTES`, `KEEP_DEVICE_BYTES` | `64`, `4242`, `16 GiB`, `12 GiB` | `refine_sketch` |
| `FACE_NUFFT`, `FACE_GRID_FRACTION`, `FACE_GRID_MIN_PW`, `DEVICE_FRACTION` | `(6, 1.5)`, `0.45`, `20000`, `0.85` | `refine_stage` |
| `FACE_PROBES`, `VALIDATION_PROBES`, `STOP_CHECK_EVERY`, `RIDGE_REL` | `4`, `8`, `5`, `1e-9` | `refine_stage` |
| `_CONTRACTION_TILE_BYTES`, `_SUBTILE_BYTES`, `_HOST_STAGE_BYTES` | `256 MiB`, `128 MiB`, `256 MiB` | `refine_face` |
| `_EXACT_GRID_TILE_BYTES`, `_CAPS_TILE_BYTES`, `_EXACT_PHASE_BYTES` | `3 GiB`, `256 MiB`, `512 MiB` | `refine_face` |
| `MESH_FACE_FRACTION`, `MESH_FACE_COPIES`, `MESH_CHOL_COPIES`, `_UNIFIED_HOST_FRACTION` | `0.5`, `3`, `2`, `0.55` | `refine_face` |
| `_PCG_RTOL`, `_PCG_XTOL`, `_PCG_RTOL_FLOOR`, `_PCG_MAX_ITERS` | `1e-11`, `1e-10`, `1e-13`, `40` | `refine_face` |
| `FACE_L_HOST_FP32`, `FACE_REAL_TRIM_Q`, `FACE_GRAM_ALL_Q`, `FACE_TWO_PHASE` | `True`, `True`, `True`, `True` | `refine_face` |

Unit coverage (`tests/unit/`): `test_unit_centroid_face_step.py`,
`test_unit_centroid_face_sketch.py`, `test_unit_centroid_face_stage.py`,
`test_unit_centroid_face_sweep.py`, plus live `4×A100` `hsuite`
(`kmeans_auto_refine`) and Perlmutter `4×A100` / `16×A100` (`4×4`, `60k`,
`86.9k`) hardware gates.
