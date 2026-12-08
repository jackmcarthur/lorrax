# The face step of the Coulomb refinement

`kmeans_cli --refine-step face` evaluates the objective of the Coulomb
refinement and its gradient on a sketch of the bands, with every
point-by-point matrix sharded over the device mesh. This page owns the
implementation side:

- where each object lives, on which device, and why;
- the device programs, and the rule that every process runs the same
  sequence of them;
- the memory estimate and the measured peaks behind it;
- the two factorization routes, and why one is disabled;
- the tests, and the open items.

The equations, the derivations and the measured accuracy are in the manual:
*Centroid selection* §6.8 to §6.14 (`manual/docs/theory/centroid-selection.md`).
The user's view (flags, log lines, what to do when memory is short) is the
*centroids* utility page (`manual/docs/utilities/centroids.md`). Numbers on
this page are from the run reports named beside them (branch
`claude/isdf-refine-face-main-20261207`, head 436602c79, one node with four
A100 unless said otherwise).

Notation: `N` points, `N'` the point count padded to the mesh, `n_k` k-points
of the full grid, `n_q` q-points (all of them on this step), `n_s` spinor
components, `n_G` plane waves of a k, `P = p_x p_y` devices, `K_L, K_O, K_V`
the sketch sizes, `K_R = K_O + K_V`, `n_b = K_L + K_R` the sketched bands,
`n_j` the judged left bands (within 10 eV of the gap), `n_occ` the occupied
right bands, `n_e = n_j + n_occ` the exact bands, `n_p` the probes of the
descent, 8 validation probes.

## Modules and the call path

| module | level | what it holds |
|---|---|---|
| `centroid/refine_stage.py` | host (no `jax.sharding`) | the policy (`refine_policy`, `face_sketch_sizes`, `face_bytes_estimate`), the band intake (`keep_face_bands`, `face_bands`), the orbital route (`orbital_route`), the stage (`prepare_refine_context`, `refine_selection`) |
| `centroid/refine_sketch.py` | host and mesh | the plan (`default_sketch`, `fitted_sketch`, `sketch_plan`, `block_mix`, `narrow_reason`, `narrow_kept`) and the device mixing (`ChunkMixer`, `mix_band_chunks`, `spread_mixed`) |
| `centroid/refine_face.py` | mesh | the evaluation (`value_and_grad_face`), the estimate (`exchange_sums_face`) and their programs |

Unchanged collaborators: `refine_probes.project_probes` (called three times),
`refine_descent.refine_points` (the host L-BFGS, with its `met` hook),
`es_nufft` (the interpolation), `sampling_metric.build_feature_metric_diagonal`
(the weight sweep, which takes a `band_sink`) and `distrib_la.batch_layout`.

`kmeans_cli.select_points` calls, in this order:

1. `refine_policy`, before anything is selected. On this step it calls
   `face_sketch_sizes`, which lowers the rule's K until `face_bytes_estimate`
   fits 85 % of a card. It works from a point-count hint and takes the whole
   left window as judged.
2. `keep_face_bands`, before the weight sweep. It returns the `ChunkMixer`
   that the sweep feeds as `band_sink`, or `None`.
3. `prepare_refine_context`, after the k-means. It calls `face_sketch_sizes`
   again with the real count and the near-gap bands, then `face_bands`
   (which takes the kept bands or reads the file) and `orbital_route`.
4. `refine_selection`, once per seed. The three probe projections run once
   and are cached per q set. Then `refine_points` descends on
   `value_and_grad_face`, one `exchange_sums_face` is made at the result, the
   processes compare a digest of their rows, and the closure verdict and the
   receipt follow as on the kernel step.

## Where each object lives

| object | shape | placement | lives | why there |
|---|---|---|---|---|
| carried bands: the sketch, then the exact bands | `(n_k, rows, n_s, n_G)` | host of every process | from the weight sweep (or the context) to `RefineContext.release` | every process builds the orbital source of its own k and projects probes from them; no device and no host ever holds a band window |
| orbital source, grids `u_grid` | `(nk_pad, N1, N2, N3, n_b n_s)` | k-sharded over both mesh axes | once per reader (`_STATE["sources"]`, at most 2) | each process builds the grids of its own k on the device that keeps them: no host copy of a grid, no transfer |
| orbital source, direct: `psi`, `miller`, `live` | `(nk_pad, n_b, n_s, n_G)` | k-sharded | the same | every device sums the plane waves of its own k |
| points `u` | `(N, 3)` | replicated | one evaluation | every program reads them |
| orbitals at the points `X`, `dX/du` | `(n_k, n_b, n_s, N)`, `(n_k, 3, n_b, n_s, N)` | replicated (one all-gather from k-sharded) | one evaluation | `n_b` is the sketch, so they are small; every device needs every k for its Gram tile and every q owner for its contractions |
| `idx_x`, `idx_y` | `(N',)` | `P('x')`, `P('y')` | with the q tables | pick a device's rows and columns; a padded row gets the identity on the diagonal |
| pair Gram stack `G + lam` | `(n_q, N', N')` | face, `P(None, 'x', 'y')` | built, moved and deleted inside one evaluation | each device builds its own tile from the replicated `X`: nothing is communicated |
| whole matrices `g_b` | `ceil(n_q / P)` of `(N', N')` per owner | batch layout (q owners) | until the q program returns | one local Cholesky and two solves per q run on the owner (route (c) of [distrib_la](dense_linear_algebra.md)) |
| couplings and q tables `c_b`, `kq_b`, `wv_b`, `wx_b`, `real_b` | `(n_q, n_p, n_k, K_L, K_R)` and `(n_q, ...)` | batch layout (q owners) | `_STATE["q_tables"]`, at most 2: the descent's and the validation probes' | an owner reads the couplings of its own q only |
| fit coefficients `a`, adjoint `z` | `(N, n_p)` per q | on the owner, inside the q program | one evaluation | they never leave the owner; the estimate's `a_b` is returned in batch layout |
| cotangent `dS/dX` | shape of `X` | replicated, after a rank-ordered sum | one evaluation | each owner adds the part of its q; `ordered_psum` gives the same bits on every process ([Determinism](determinism.md)) |
| gradient `dJ/du` | `(N, 3)` | host of every process | one evaluation | L-BFGS runs on the host of every process on the same numbers |
| exact bands: coefficients | `(nk_pad, n_e, n_s, n_G)` | k-sharded | inside `_exact_values` only | put on the devices for one estimate and released before it returns |
| exact bands at the points `x_e` | `(n_k, n_e, n_s, N)` | replicated | one estimate | the same reason as `X` |
| couplings of the exact pairs | `(n_q, 8, n_k, n_j, n_occ)` | host; batch layout during an estimate | with the context | nothing of the exact bands stays on a device between two estimates |

An evaluation of the descent never reads the exact bands
(`test_a_plain_evaluation_never_reads_the_exact_bands`).

## Device programs

All are built once per key and kept in `_PROGRAMS` of their module.

| key | builder | from | to | called |
|---|---|---|---|---|
| `x_grid` | `refine_face._x_grid_program` | k-sharded grids and k-points, replicated points | k-sharded `X`, `dX` | every evaluation, grid route |
| `x_direct` | `_x_direct_program` | k-sharded coefficients, Miller indices, masks, k-points; replicated points | k-sharded `X`, `dX` | every evaluation, direct route |
| `x_values` | `_x_values_program` | the same, values only, the points in chunks (phase matrix at most 4 GiB) | k-sharded values | each estimate, for the exact bands |
| `everywhere` | `_everywhere` | any sharding | replicated | after the three programs above |
| `gram` | `_gram_program` | replicated `X` and `kq`; `idx_x` on `x`, `idx_y` on `y` | face stack | every evaluation and estimate; one variant keeps the right tiles of every k, the other (`stream`) rebuilds them per q |
| `as_face` | `_as_face` | a stack whose spec lost a mesh axis of extent 1 | the same array declared `P(None, 'x', 'y')` | only on a `P x 1` mesh, where a jitted program returns `P(None, 'x')` and `batch_layout` does not recognise the face |
| `q` | `_q_program` | replicated `X`; `g_b` and the q tables in batch layout | replicated sums and `dS/dX` (descent), or the sums and `a_b` in batch layout (estimate) | every evaluation; once more per estimate, without the second solve and the gradient |
| `pull` | in `_evaluate` | replicated `dS/dX` and `dX/du` | replicated `dJ/du` | every evaluation |
| `caps` | `_caps_program` | replicated `x_e`; `a_b` and the exact couplings in batch layout | per-band sums `(n_k, n_j, 3)`, replicated | each estimate; left bands in tiles of at most 1 GiB |
| `mix` | `refine_sketch._mix_programs` | band-sharded chunk, its columns of the mixing matrix | per-device partial sums, then one rank-ordered sum per k chunk | the weight sweep (`ChunkMixer`) or the intake (`mix_band_chunks`) |

Two pieces of device work are not jitted programs of these modules: the grid
build (`es_nufft.prepare_sparse`, under `jax.default_device(dev)` in
`_grids_k_sharded`) and the own-k mixing of `spread_mixed`
(`apply_sketch(on_device=True)`).

### The same sequence on every process

The runtime requires that every process compiles the same programs in the
same order ([Compilation](compilation.md): cross-rank compile agreement). A
process that takes another branch stops the run at the next collective. The
face step keeps to the rule in four ways.

1. **Shapes come from host tables.** Chunk plans (`chunk_plan`), the sketch
   sizes, the orbital route, the point chunk of the exact sum and the tiles of
   the per-band sums depend on shapes alone, never on what a process owns.
2. **Padding does the same work on zeros.** A process that owns only padding
   k builds its grids from zero coefficients (`_grids_k_sharded`) and runs
   the mixing products on zero bands (`spread_mixed`). A padded q gets the
   identity matrix (`real_b`), and padded points get identity rows.
3. **One card limit for all processes.** `refine_stage._device_limit` is
   `memory_per_device_gb` of the input file, or the smallest limit that any
   process reads from its own devices, agreed through the host control store
   (`all_gather_processes`, no device program). It used to read
   `jax.devices()[0]`, the first device of the run, so only process 0 had a
   limit: under `--refine auto` process 0 chose `none` while the others
   refined, and the weight stage stopped on
   `GATE cross_rank_compile_agreement` (`jit__alloc_device_zeros`). Fixed in
   d801fa627; `test_device_limit_is_one_number_on_every_process`.
4. **A sink that declines everywhere.** `ChunkMixer` decides from shapes and
   declines at `begin`, before any device program, so a declined sweep is
   declined on every process.

After the descent every process has run L-BFGS on its own host. The SHA-256
of the rows is gathered and compared, and a difference refuses
(`GATE refine_rank_agreement`).

One exception is on the open list: inside `refine_face._evaluate` the choice
between the two `gram` variants and the route gate read
`_rank_hbm_budget_bytes(mesh)`, the smallest card of this process, not the
agreed limit.

## The band intake

The `band sketch` line of the log says which of three ways ran.

1. **Kept from the weight sweep.** `keep_face_bands` hands a `ChunkMixer` to
   `build_feature_metric_diagonal(band_sink=...)`, which calls `begin`, `add`
   and `end` around the band chunks it loads anyway. Conditions: the file
   holds the full k grid as raw rows with identity maps
   (`file_holds_full_grid`); the kept bands stay within `KEEP_HOST_BYTES`
   (16 GiB per process); and a k chunk's three live arrays stay within
   `min(KEEP_DEVICE_BYTES, FACE_KEEP_FRACTION of a card)` (12 GiB, a quarter
   of a card). The count is not known during the sweep, so `SKETCH_KEPT = 64`
   is kept (64, 64 and 128 combinations, or the sizes of `--refine-sketch`).
   `KeptBands.take` then checks on the mixing rows that the sketch wanted is
   the first columns of the kept one (`narrow_reason`) and moves the rows
   forward in place (`narrow_kept`).
2. **Band-sharded chunks, read again** (`mix_band_chunks`), when the file
   holds the full grid and nothing usable was kept.
3. **Each process its own k** (`spread_mixed`), when the file needs
   unfolding. The mixed bands then cross between processes on the devices.

What makes way 1 possible is the draw of `block_mix`. Each block has its own
generator, `[seed + 4242, block]`, and its Gaussian matrix is drawn column by
column, so

```text
block_mix(seed, b, n, K) = sqrt(K' / K) block_mix(seed, b, n, K')[:K]     for K' > K
```

and a subset of the columns of a random orthonormal basis is again one.

Measured (CRI3_ASM3, GATE_ASM3): the mixing takes 7.7 to 8.9 s on CrI3
(64, 64, 128 kept) inside a weight stage of 18.9 to 25.9 s, against 14.0 s for
the weight stage of the kernel step; the refinement stage is 24.5 s against
38.5 s with a second read of the file, and the whole selector run 70.2 s
against 80.6 s. On NiO the mixing takes 0.4 to 0.7 s and on Si 0.1 s. The
sweep opens a timing section `metric.band_sink`, but the TIMING table of
`kmeans.out` lists the stage rows only and does not print it; the
`band sketch` line carries the seconds.

## Memory estimate

`refine_stage.face_bytes_estimate` returns bytes per card, complex128. It is
an estimate, not a bound. `refine_policy` compares it with
`DEVICE_FRACTION = 0.85` of the card limit.

```text
estimate  = max(descent, projection of the sketched pairs, projection of the exact pairs)

descent   = orbit + at_points + max(gram, owner, exact)

orbit     = the grids of the card's k for the n_b sketched bands                 (grid route)
          = 16 [ceil(n_k / P) n_b n_s n_G + 3 n_G N]                             (direct route)
at_points = 5 x 16 n_b n_k n_s N               X, three derivatives, the cotangent
tile      = 16 (N' / p_x)(N' / p_y)            N' = N padded to lcm(p_x, p_y)
gram      = [(n_k + 2) n_s^2 + 2 n_q] tile     right tiles of every k, one left tile, a product; the stack and its sum
          = [3 n_s^2 + 2 n_q] tile             when the line above passes 0.6 of a card: tiles rebuilt per q
owner     = (ceil(n_q / P) + 2) 16 N'^2  +  3 x 16 n_k K_L K_R N
exact     = 16 ceil(n_k / P) n_e n_s n_G + 16 n_k n_e n_s N + min(48 n_G N, 4 GiB) + 1 GiB

projection(bands, n_l, n_r, probes)
          = psi(G) of the bands (of the card's k only, when the replicated copy passes 15 % of a card)
            + 16 ceil(n_q / P) probes n_k n_l n_r
            + 1.25 (block budget + batch budget of refine_probes)
```

The three transients inside `max(...)` never coexist. In `owner`, the pair
values at the points are derived: the contractions of the right-hand sides
and of the forms both go through the product of the two orbital arrays over
the spin index (`knsu,kmsu->knum`, the path `jnp.einsum(optimize=True)` takes
at any probe count), `n_k K_L K_R N` numbers, so the term grows as `K^2 N` and
does not depend on the probes. Two counts are fitted, each to one measured
peak: that three such arrays are alive at once (71.2 GB at 8748 points with
64, 64, 128) and that two whole matrices stand beside the owner's stack
(48.2 GB at 15309 points).

The four peaks it was written against (CrI3 144 / 1018, 9 k, four cards of
77.7 GB as a 2 x 2 mesh, 4 probes, grids of 6.9 GiB per card for 128 bands;
`test_face_memory_estimate_against_the_measured_cases`):

| points | sizes | measured peak (GB) | estimate (GB) | largest transient | report |
|---|---|---|---|---|---|
| 8748 | 32, 32, 64 | 29.2 | 28.0 | Gram tiles, kept | CRI3_FACE3 |
| 13122 | 32, 32, 64 | 53.0 | 52.5 | Gram tiles, kept | CRI3_FACE3 |
| 15309 | 32, 32, 64 | 48.2 | 49.3 | owner; tiles rebuilt per q | CRI3_FACE5 |
| 8748 | 64, 64, 128 | 71.2 | 70.6 | owner | CRI3_ASM2 (test docstring) |

Its first use as a gate, on head 436602c79 (CRI3_ASM3). The allowance is
66.0 GB:

| points | sizes the run took | measured peak (GB) | estimate (GB) |
|---|---|---|---|
| 2187 | 32, 32, 64 | 19.4 | 24.9 (the projection's block budgets; computed here with the test's inputs) |
| 8748 | 48, 48, 96 | 45.5 | 45.8 |
| 13122 | 32, 32, 64, lowered from 48 | 49.5 | 52.5 |
| 15309 | 32, 32, 64, lowered from 48 | 44.3 | 49.3 |
| 17496 | 32, 32, 64, lowered from 64 | 51.4 | 58.3 |

On this head the estimate sits 0.3 to 7 GB above the measured peak. By the
estimate, 21870 points do not fit these cards at K = 32 (78.7 GB); that count
has not been run.

Three more gates fire inside an evaluation, not in the policy:

- `GATE refine_face_route`: the whole matrices of an owner do not fit. The
  test is `copies x 16 N'^2 <= half a card`, with 4 copies on the owners
  route (matrix, factor, working copies) and 2 on the mesh route: about 24600
  points on a card of 77.7 GB.
- `GATE refine_face_grids`: the grids of one device pass a whole card. The
  stage does not reach it, because `orbital_route` takes the plane-wave sum
  above 0.45 of a card.
- `GATE refine_face_value`: `J_v` is not finite or lies outside
  `[-1e-6, 1 + 1e-6]`, or `J_x` is not finite.

## The two factorization routes

`refine_face.factor_route` returns `owners` for `auto`.

**owners.** `distrib_la.batch_layout` moves whole `G_q` to their q owners.
The q program adds the identity for a padded q, factors with
`jnp.linalg.cholesky` and solves twice, under `lax.map` over the owner's q.
One matrix must fit one card with its factor and copies.

**mesh.** `backend_module("cusolvermp").batched_distributed_cholesky` factors
each `G_q` over the whole mesh, `cholesky_handle_to_natural_L` returns the
factor as a face, `batch_layout` moves it to the owners, and the q program
takes it as given (`factored=True`). It runs only under
`--refine-face-route mesh`.

The mesh route is disabled because of what it returned on its first GPU runs
(CrI3, four A100 as a 2 x 2 mesh, cuSOLVERMp 0.9.1; CRI3_FACE3):

| points | matrix extent | q | mesh route |
|---|---|---|---|
| 2187 | 2188 | 9 | right |
| 2187 | 2188 | 1 | right: J at the end 2.659184e-05, owners 2.659188e-05; 0.068 s per evaluation, owners 0.066 s |
| 4374 | 4374 | 3 | refused, `GATE refine_face_value`: J_v = -5.30e+29, J_x = 6.03e+61 |
| 8748 | 8748 | 9 | refused, `GATE refine_face_value`: J_v = -3.36e+31, J_x = 4.19e+65 |
| 8748 | 8748 | 1 | wrong J, exit code 0 (job c3_x13) |
| 13122 | 13122 | 1 | wrong J, exit code 0 (job c3_x13) |

It is right only at 2187 points and wrong from 4374 points up, whatever the
number of q. The cause is not known. In the same job the owners route
reproduced the J of earlier heads at 8748 and 13122 points to the printed
digits.

## Tests

All run on CPU in one process, on one device and on emulated 2 x 2 and 3 x 1
meshes. The synthetic crystal is that of
`tests/test_centroid_coulomb_refine.py` (8 k, 7 bands, C4v).

| file | what it proves |
|---|---|
| `tests/test_centroid_refine_face.py` | The step is the kernel's objective: J, J_v, J_x to 1e-11 and the gradient to 1e-10, with the plane-wave sum and with grids of 16 values per axis; the 3 x 1 mesh pads k, q and points. The Gram rebuilt per q is the Gram built once. The refusals fire by name. The per-band sums equal the kernel's (1e-10), with unit weights and with star multiplicities. The estimate on validation couplings and a subset of bands equals a dense reference of the fit's exchange error (1e-9) and is not the in-sample figure. An evaluation never reads the exact bands, and nothing of them stays on a device. Tiles, point chunks and channel chunks change nothing. Two spinor components. |
| `tests/test_centroid_refine_sketch.py` | Host: the layout of the sketched band axis, exact blocks, orthogonality, the exact trace and the mean of the projector over 400 seeds, the prefix property of `block_mix`, the parser and the rule. Mesh: the mixing from band-sharded chunks under any chunking, the own-k mixing with the spread between processes, `ChunkMixer` under a foreign loop and every way it declines, kept bands equal to the intake's for first-column sketches, lowered sizes and named sizes, and where the orbitals come from. |
| `tests/test_centroid_refine_face_stage.py` | The stage end to end behind a stand-in loader. With every block exact its numbers are the kernel's, and the estimate is the kernel's for the validation probes. On a real sketch the descent lowers J, and `--refine-stop-at` reads the estimate at every 5th accepted iterate. Kept bands serve the stage and nothing is read after the sweep. The options refuse without the step; the refusal for memory names the smallest sketch. |
| `tests/test_centroid_refine_policy.py` | The estimate against the four peaks (within 2 GB) and the K each CrI3 count gets; `face_sketch_sizes` with every outcome; `_device_limit` with two stand-in processes. |
| `tests/test_centroid_refine_weight_sweep.py` | The real weight sweep on the real loader (hsuite fixture): with and without the sink the loads are the same calls, and the weight and both densities are equal bit for bit; the mixer's bands are those of the intake's own read; a sweep that misses bands leaves the mixer declined. |

On GPUs the step has gates, not tests: the default path writes main's files
(Si and NiO, GATE_ASM3; fifteen cells of fifteen, ADAPT_ASM3), the hsuite
passes with the branch, and the runs of CRI3_ASM3, GATE_ASM3 and ADAPT_ASM3
ended without a refusal or a traceback.

## Constants

| name | value | module |
|---|---|---|
| `SKETCH_MIN`, `SKETCH_STEP`, `SKETCH_PAIRS_PER_POINT` | 32, 16, 4 | `refine_sketch` |
| `SKETCH_KEPT`, `SKETCH_STREAM` | 64, 4242 | `refine_sketch` |
| `MIX_CHUNK_BYTES`, `SPREAD_CHUNK_BYTES` | 1 GiB, 4 GiB | `refine_sketch` |
| `KEEP_HOST_BYTES`, `KEEP_DEVICE_BYTES` | 16 GiB, 12 GiB | `refine_sketch` |
| `FACE_NUFFT`, `FACE_GRID_FRACTION`, `FACE_GRID_MIN_PW` | (4, 1.5), 0.45, 20000 | `refine_stage` |
| `FACE_PROBES`, `VALIDATION_PROBES`, `VALIDATION_SEED` | 4, 8, 104729 | `refine_stage` |
| `STOP_CHECK_EVERY`, `FACE_KEEP_FRACTION`, `DEVICE_FRACTION` | 5, 0.25, 0.85 | `refine_stage` |
| `NEAR_GAP_EV`, `RIDGE_REL` | 10 eV, 1e-9 | `refine_stage` |
| `_GRID_BUILD_BYTES`, `_CAPS_TILE_BYTES`, `_EXACT_PHASE_BYTES` | 4 GiB, 1 GiB, 4 GiB | `refine_face` |
| `_MAX_SOURCES`, `_MAX_Q_TABLES` | 2, 2 | `refine_face` |

## Open items

1. **The mesh route.** Wrong from 4374 points up with cuSOLVERMp 0.9.1 on a
   2 x 2 mesh, cause unknown. Until it is understood each `G_q` must fit one
   card.
2. **Scaling.** One evaluation grows as N^1.45 from 2187 to 13122 points and
   as N^1.65 to 17496 on CrI3, against N^1.15 for the fit: one dense
   factorization per q per evaluation, and the Gram tiles. No count above
   17496 has run, and no series of growing cells.
3. **No symmetry reduction.** Every q, the full zone: the sketched pairs have
   no stars.
4. **The estimate reads low on CrI3**: 0.64 to 0.76 of the difference against
   a 2400-point reference set (CRI3_ASM3). On fifteen small cells it is 0.86
   to 1.46 of the exact error (ADAPT_ASM3).
5. **The lowered sketch.** At 13122, 15309 and 17496 points the runs took
   2.1, 1.8 and 1.6 sketched pairs per point, below the 4 of the rule. The
   descents ran; no reference checked their sets.
6. **Hardware.** Not run on more than four GPUs, nor on AMD cards. In the
   reports of the third gate every run took its bands from the weight sweep
   or from band-sharded chunks; the own-k intake (`spread_mixed`) appears in
   none.
7. **Decisions on this process's card.** `refine_face._evaluate` picks the
   `gram` variant and tests the route against `_rank_hbm_budget_bytes(mesh)`,
   not against the limit of `_device_limit`. On cards with different limits
   the processes would build different programs, and `memory_per_device_gb`
   moves the estimate's tile rule but not the step's.
8. **The value gate** bounds `J_v` only. `J_x` is a residual too and is only
   tested for finiteness.
9. **The estimate's fitted counts** (three pair-value arrays, two matrices
   beside the stack) rest on one peak each.
10. **Wording.** The `exchange error` row and the `start` rows of the main
    log say `estimated from the probes` and `probe estimate` on both steps;
    only the `[refine] exchange error by 8 validation probes` line names the
    validation probes. The `metric.band_sink` timing is not printed.
11. **The stop rule** on this step has no fifteen-cell measurement at the
    final head; ADAPT_STOP measured it on the kernel step.
