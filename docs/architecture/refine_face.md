# The face step of the Coulomb refinement

The face step, the default `--refine-step` of `kmeans_cli`, evaluates the
objective of the Coulomb refinement and its gradient on a sketch of the bands,
with every point-by-point matrix sharded over the device mesh
(`--refine-step kernel` selects the earlier step,
[Coulomb refinement](coulomb_refinement.md)). This page owns the
implementation side:

- where each object lives, on which device, and why;
- the device programs, and the rule that every process runs the same
  sequence of them;
- the memory estimate and the measured peaks behind it;
- the two routes of the solves: the q owners, and the whole mesh;
- the tests, and the open items.

The equations, the derivations and the measured accuracy are in the manual:
*Centroid selection* §6.8 to §6.14 (`manual/docs/theory/centroid-selection.md`).
The user's view (flags, log lines, what to do when memory is short) is the
*centroids* utility page (`manual/docs/utilities/centroids.md`). Numbers on
this page are from the run reports named beside them (branch
`claude/isdf-refine-face-main-20261207`, head 436602c79, one node with four
A100 unless said otherwise). The text follows the code as merged with the
Wave 20 kernel; of that code the reports hold one run, ADAPT_INT (fifteen
cells, one A100 each).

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
| `centroid/refine_face.py` | mesh | the evaluation (`value_and_grad_face`), the estimate (`exchange_sums_face`), the route of the solves (`route_verdict`), the agreed card (`card_bytes`) and the programs |

Unchanged collaborators: `refine_probes.project_probes` (with lockstep
`project_probes_sharded` for row-sharded carriers),
`refine_descent.refine_points_scipy` (SciPy's L-BFGS-B on the host, with its
`met` hook; see "The descent"),
`es_nufft` (the interpolation and `pull_bloch_nufft` pullback),
`sampling_metric.build_feature_metric_diagonal` (the weight sweep, which takes
a `band_sink`), `distrib_la.batch_layout`, `distrib_la.cholesky_factor` /
`cholesky_solve` (1-q distributed Cholesky on square meshes), and
`distrib_la.plan("solve_lu", ...)` (LU fallback on non-square meshes or non-PD
trial steps).

`kmeans_cli.select_points` calls, in this order:

1. `refine_policy`, before anything is selected. On this step it asks
   `refine_face.route_verdict` which route the solves would take, declines
   when none can run, and calls `face_sketch_sizes`, which lowers the rule's
   K, no further than 1.5 pairs per point, until `face_bytes_estimate` of
   that route fits 85 % of a card. It works from a point-count hint and
   takes the whole left window as judged.
2. `keep_face_bands`, before the weight sweep. It returns the `ChunkMixer`
   that the sweep feeds as `band_sink`, or `None`.
3. `prepare_refine_context`, after the k-means. It asks the route again
   with the real count and the agreed card, before any band is read (a
   route that cannot run refuses there), calls `face_sketch_sizes` with the
   real count and the near-gap bands, then `face_bands` (which takes the
   kept bands or reads the file) and `orbital_route`.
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
| whole matrices `g_b` (owners route) | `ceil(n_q / P)` of `(N', N')` per owner | batch layout (q owners) | until the q program returns | one local Cholesky and two solves per q run on the owner (route (c) of [distrib_la](dense_linear_algebra.md)) |
| Gram faces of a q group and their copy (mesh route) | `w` of `(N', N')` each | face, `P(None, 'x', 'y')` | one group of one evaluation | the distributed LU solve runs on the face and consumes its operands: the first solve takes a copy, the second the stack |
| right-hand sides and solutions (mesh route) | `(w, N', P')` on the face, `(w, N, n_p)` elsewhere | q owners, every device, face | one solve | `N x n_p` arrays: built on the owners, laid on the face with zero rows and columns on the padding, and back |
| couplings and q tables `c_b`, `kq_b`, `wv_b`, `wx_b`, `real_b` | `(n_q, n_p, n_k, K_L, K_R)` and `(n_q, ...)` | batch layout (q owners) | `_STATE["q_tables"]`, at most 2: the descent's and the validation probes' | an owner reads the couplings of its own q only |
| fit coefficients `a`, adjoint `z` | `(N, n_p)` per q | on the owner (owners route: inside the q program) | one evaluation | the owners contract them with `X`; the estimate's `a_b` is returned in batch layout |
| cotangent `dS/dX` | shape of `X` | replicated, after a rank-ordered sum | one evaluation | each owner adds the part of its q; `ordered_psum` gives the same bits on every process ([Determinism](determinism.md)) |
| gradient `dJ/du` | `(N, 3)` | host of every process | one evaluation | L-BFGS runs on the host of every process on the same numbers |
| exact bands: coefficients | `(nk_pad, n_e, n_s, n_G)` | k-sharded | inside `_exact_values` only | put on the devices for one estimate and released before it returns |
| exact bands at the points `x_e` | `(n_k, n_e, n_s, N)` | replicated | one estimate | the same reason as `X` |
| couplings of the exact pairs | `(n_q, 8, n_k, n_j, n_occ)` | host; batch layout during an estimate | with the context | nothing of the exact bands stays on a device between two estimates |

An evaluation of the descent never reads the exact bands
(`test_a_plain_evaluation_never_reads_the_exact_bands`).

## Device programs

All are built once per key and kept in `_PROGRAMS` of their module. The sums
and the surrogate behind `q` and `mesh_q` are the same functions
(`_after_first`, `_surrogate`).

| key | builder | from | to | called |
|---|---|---|---|---|
| `x_grid` | `refine_face._x_grid_program` | k-sharded grids and k-points, replicated points | k-sharded `X`, `dX` | every evaluation, grid route |
| `x_direct` | `_x_direct_program` | k-sharded coefficients, Miller indices, masks, k-points; replicated points | k-sharded `X`, `dX` | every evaluation, direct route |
| `x_values` | `_x_values_program` | the same, values only, the points in chunks (phase matrix at most 4 GiB) | k-sharded values | each estimate, for the exact bands |
| `everywhere` | `_everywhere` | any sharding | replicated | after the three programs above |
| `gram` | `_gram_program` | replicated `X` and `kq`; `idx_x` on `x`, `idx_y` on `y` | face stack | every evaluation and estimate; one variant keeps the right tiles of every k, the other (`stream`) rebuilds them per q |
| `as_face` | `_as_face` | a stack whose spec lost a mesh axis of extent 1 | the same array declared `P(None, 'x', 'y')` | only on a `P x 1` mesh, where a jitted program returns `P(None, 'x')` and `batch_layout` does not recognise the face |
| `q` | `_q_program` | replicated `X`; `g_b` and the q tables in batch layout | replicated sums and `dS/dX` (descent), or the sums and `a_b` in batch layout (estimate) | owners route: every evaluation; once more per estimate, without the second solve and the gradient |
| `mesh_q` | `_mesh_programs` | replicated `X`; the q tables, `a_b`, `z_b` in batch layout | four programs on the q owners: `rhs` (the right-hand sides `b`), `mid` (the sums of `a` and `b_D - G_D a`), `caps` (the sums alone), `grad` (`dS/dX`) | mesh route, per q group |
| `face_exchange` | `_face_exchange_programs` | a replicated `(w, N, n_p)` array; a face stack | the face stack `(w, N', P')` the solver takes; the replicated solution | mesh route, around each solve |
| `copy_face`, `join_q` | `_copy_face`, `_join_q` | a face stack; replicated per-group arrays | a second buffer of it; their concatenation along q | mesh route |
| `pull` | `_pull_program` | replicated `dS/dX` and `dX/du` | replicated `dJ/du` | every evaluation (per q group on the mesh route) |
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

Inside the step the same number decides: the choice between the two `gram`
variants, the route of the solves and its q groups, and the gate of the
grids read `refine_face.card_bytes(mesh, budget)`. `budget` is the stage's
limit of item 3 (`RefineContext.card_bytes`); without it, the smallest of the
processes' own budgets, agreed once per mesh through the host control store.
So `memory_per_device_gb` moves the step as it moves the estimate
(`test_memory_decisions_read_the_card_every_process_agreed_on`,
`test_the_input_files_memory_key_moves_the_step`).

## The band intake

The `band sketch` line of the log says which of three ways ran.

1. **Kept from the weight sweep.** `keep_face_bands` hands a `ChunkMixer` to
   `build_feature_metric_diagonal(band_sink=...)`, which calls `begin`, `add`
   and `end` around the band chunks it loads anyway. Conditions: the file
   holds the full k grid as raw rows (`full_grid_rows`, below); the kept
   bands stay within `KEEP_HOST_BYTES`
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

Every fallback says why at the end of the line: which condition of the full
grid the file misses (way 3), or why the kept bands were not used (way 2).

**Which files hold the full grid** (`refine_stage.full_grid_rows`). As many
rows as the grid has k; every k of the grid reached from one row by the
identity operation (`sym.sym_idx_k` all 0, `sym.irr_idx_k` a permutation);
that row equal to the k up to a reciprocal vector; and its plane-wave list
equal to the k's, or shifted by that vector with the same slots. The last
two conditions matter because the symmetry service lists the grid in
[0, 1) with the last index fastest, whatever the file wrote. Quantum
ESPRESSO's automatic grids write k between -1/2 and 1/2: the loader then
relabels the cells of such a row and keeps its slots, so the coefficients
of the row serve unchanged with the grid's tables (checked: equal bit for
bit to the loader's unfolded read). The first version of the test compared
the file's k list with the grid's and so sent every such file to way 3 on
the merged tree: CrI3 and NiO read "each process the window of its own k"
there and the stage read the file again (CRI3_INT: 35.5 to 38.3 s against
23.5 to 24.5 s). Reproduced on CPU through the driver with a synthetic
3 x 3 x 1 file written that way, on the landed tree and on this one. A
file whose rows are in another order than the grid's is recognised too
(the mixer files each row under its k, `row_slots`), but the weight sweep
of this tree refuses such a file before any of this runs
(`sampling_metric._quadrature_tables`, for either step).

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
sweep times it in the section `metric.band_sink` and its reads in
`metric.load`. In those runs the TIMING table of `kmeans.out` listed the
stage rows only; now, when the sweep fed the sink, the table shows
`feature weight` with its two parts, `band chunks read` and `band sink: the
refinement's bands mixed` (`kmeans_cli.BAND_SINK_STAGES`), in place of the
`WFN & feature weight` block. The `band sketch` line carries the seconds too.

## The descent

The face step descends with `refine_descent.refine_points_scipy`: SciPy's
L-BFGS-B on J itself, in the reduced orbit variables of `_orbit_setup`, with
the stop rule (a decrease below 3 % over 5 accepted iterates), the cap and
the refusals of the kernel step's host descent. The kernel step keeps
`refine_points_device`, and under `--refine-stop-at` the host
`refine_points`, a two-loop L-BFGS on log J with its own line search.
`refine_stage.FACE_DESCENT` selects between the two for a comparison.

Why not one descent for both. On the merged tree the face step ran
`refine_points` and came out behind its state before the merge (same step
time per evaluation):

| case | SciPy L-BFGS-B on J (436602c79) | log-J L-BFGS (e49712782) | reports |
|---|---|---|---|
| CrI3, 8748 points, evaluations | 60 | 80 | CRI3_ASM3, CRI3_INT |
| CrI3, 13122 points, evaluations | 81 | 89 | CRI3_ASM3, CRI3_INT |
| Si, 240 points | 47 evaluations, J 1.009314e-03 -> 2.478070e-06 | 94 evaluations (58 iterates), J 1.009321e-03 -> 2.300291e-06 | GATE_ASM3, GATE_INT |
| NiO, 1618 points, seeds 0 to 2: evaluations | 52, 60, 59 | 84, 58, 62 | GATE_ASM3, GATE_INT |
| NiO, the same: near-gap error measured by GW (meV) | 1.96, 1.93, 1.88 | 2.79, 2.62, 2.31 | GATE_ASM3, GATE_INT |
| fifteen cells: above 5 meV, median (meV) | 2 cells, 2.63 | 3 cells, 3.59 | ADAPT_ASM3, ADAPT_INT |

The two trees also differ in the Coulomb table and the probe projections
under the face step, so the causes were separated on CPU, on the merged
tree, from the same start sets with the same couplings (one process, an
emulated 2 x 2 mesh; J at the start, then J at the end / evaluations):

| case | start | SciPy on J | log J |
|---|---|---|---|
| H2- fixture, 70 points | 3.028694e-03 | 8.134e-06 / 46 | 7.566e-06 / 34 |
| H2- fixture, 78 points | 2.178526e-04 | 5.886e-06 / 43 | 6.340e-06 / 31 |
| H2- fixture, 74 points | 7.387440e-05 | 7.005e-06 / 29 | 7.240e-06 / 23 |
| H2- fixture, 200 points, seeds 0 to 2 | 4.977e-06, 4.241e-06, 3.820e-06 | 2.571e-07 / 46, 2.421e-07 / 49, 2.203e-07 / 64 | 2.728e-07 / 47, 2.377e-07 / 47, 2.447e-07 / 53 |
| synthetic crystal, 25 points, six sketches and seeds | 0.36 to 0.49 | 17 to 22 evaluations | 22 to 41 evaluations, J at the end higher in 5 of 6 (by 0.5 to 17 %) |

The same three start sets of the first rows on the branch before the merge
(its own couplings, SciPy): J at the start 3.028873e-03, 2.178568e-04 and
7.388091e-05, at the end 8.154e-06, 5.899e-06 and 7.004e-06 in 44, 43 and 29
evaluations. So the couplings of the two trees differ by 2 to 9 parts in
100000 of J and are not the cause, and with SciPy's descent the merged face
step repeats the descents of the branch before the merge to 0.3 % of the
final J and two evaluations. On this small fixture, with every band exact,
the log-J descent is not clearly worse: over the six fixture cases above it
ends from 7 % below to 11 % above SciPy's J (above in four) and spends fewer
evaluations in five. The loss shows on the sketched test crystal and on the
GPU cases above. The face step therefore takes the descent it was measured
with; whether the log-J descent can be made as good on sketched problems is
open.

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

route = mesh, w q solved together (refine_face.mesh_group_width):
gram      = [(n_k + 2) n_s^2 + 2 w] tile, or [3 n_s^2 + 2 w] tile when rebuilt per q
owner     = max(3 w tile + the solver's workspace,  w tile + 3 x 16 n_k K_L K_R N)
```

The lines of the mesh route are derived from the arrays of
`refine_face._evaluate_on_mesh` (the stack, the copy the first solve
consumes and the solver's working copy; then the stack beside the owners'
contractions). No run has measured them. The solver's workspace is
cuSOLVERMp's, from the service's model (`distrib_la.lu_workspace_model`).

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

On this head the estimate sits 0.3 to 7 GB above the measured peak. The
lowering now stops at 1.5 pairs per point (`refine_sketch.floor_sketch`:
K x 3K x n_k >= 1.5 N, and K >= 32), which the runs above keep (2.1, 1.8 and
1.6 pairs per point at 13122, 15309 and 17496 points). By the estimate, 21870
points do not fit these cards: K = 32 (78.7 GB on the owners route) is below
the floor, and at the floor's K = 48 the pair values at the points alone are
65 GB, on either route. That count has not been run.

Three more gates fire inside an evaluation, not in the policy:

- `GATE refine_face_route`: no route can run the solves
  (`route_verdict`). The matrices do not fit an owner (4 x 16 N'^2 in half a
  card: about 24600 points on a card of 77.7 GB) and the mesh has no
  distributed LU solve; or `--refine-face-route mesh` was given on such a
  mesh; or not one q has its three Gram faces in half a card; or cuSOLVERMp
  refuses a non-square mesh in its room. The policy asks the same verdict
  before the selection, so with a card limit known `--refine auto` declines
  there (`refine_memory`) instead of stopping here.
- `GATE refine_face_grids`: the grids of one device pass a whole card. The
  stage does not reach it, because `orbital_route` takes the plane-wave sum
  above 0.45 of a card.
- `GATE refine_face_value` (`check_values`): `J_v` or `J_x` is not finite,
  `J_v` lies outside `[0, 1]`, or `J_x` lies outside `[0, J_v norm_v /
  norm_x]` (the occupied pairs' residual is part of the whole; `J_x` has no
  bound of 1), each bound with a slack of 1e-6.

## The two routes of the solves

Every evaluation needs `a = (G + lam)^-1 b` and `z = (G + lam)^-1 (b_D - G_D
a)` for every q. `refine_face.route_verdict(n_points, n_q, mesh, route,
card)` returns `(how, width, refusal)` from shapes, the agreed card and the
presence of the library, so every process, the policy before the selection
and the step get the same answer.

**owners.** `distrib_la.batch_layout` moves whole `G_q` to their q owners.
The q program adds the identity for a padded q, factors with
`jnp.linalg.cholesky` and solves twice, under `lax.map` over the owner's q.
One matrix must fit one card with its factor and copies: four in half a card.

**mesh.** `G_q + lam` never leaves the face and zero `N x pairs` tensors or
persistent `dX/du` arrays are materialized. Two mesh backends exist:

- **1-q distributed Cholesky + recycled-L PCG (default on square meshes).**
  Orbitals `X_loc` stay point-sharded `P(None, None, None, ('x', 'y'))` (`O(1/P)`
  per GPU), with exact TRS k/q reduction (e.g. `9 -> 5` k and q on a `3x3x1`
  grid via real orthonormal sketch + TRIM pairing) and `(k, channel_block)`-sharded
  NUFFT grids (`FACE_NUFFT = (6, 1.5)`). Each `q` is streamed 1 at a time:
  `G_q + lam` is assembled directly in `P(None, 'y', 'x')` col-major subtiles
  (`<= 128 MiB` scratch), padded so `mb_eff >= 128` (`distrib_la.potrf_padded_extent`),
  factored **once** in-place by `distrib_la.cholesky_factor` (`cuSOLVERMp potrf`
  on CUDA or `native2d` Cholesky), and reused for both `a` and `z` via
  `cholesky_solve` (`2 x potrs`), with a matrix-free residual guard (`<= 1e-4`)
  and automatic grid-agreed pivoted-LU fallback if a trial step is non-PD.
  Rank-local `L_q` shards are optionally streamed to host RAM (`<= 256 MiB`
  slices) to precondition matrix-free batched independent-column PCG on
  subsequent small L-BFGS moves (dual adaptive stopping + residual-replacement
  restarts, exact `disp == 0` direct `potrs` reuse on validation), refreshing
  with a fresh subtiled Gram + `potrf` when displacement is large or PCG does
  not converge. For `> 16 GiB` carried wavefunctions, `ChunkMixer(sharded=True)`
  keeps `ShardedCarriedBands` row-sharded across ranks (`O(WFN / P)` RAM) with
  lockstep collectives (`<= 256 MiB` chunks).
- **Distributed LU fallback (non-square meshes or `FACE_MESH_SOLVER = "lu"`).**
  Groups of `width` q are solved via `distrib_la.plan("solve_lu", ...)`
  (`_evaluate_on_mesh_lu`), using `MESH_FACE_COPIES = 3` tiles per q.

- **The library** is the leg's own, whatever the size
  (`resolve_backend("solve_lu", "distributed", mesh, n=N', size_route=False)`:
  cuSOLVERMp on CUDA, ScaLAPACK on a CPU mesh whose library holds it, the 2-D
  pivoted LU `native2d` on ROCm). The size route of `distributed` would put
  small matrices whole on one device, which is the owners route, and a route
  named `mesh` must run the solver it names.
- **The room** is the card less the orbitals and their source, the
  providers' contexts (both cuSOLVERMp grids on CUDA) and the Gram faces of a
  group except the two tiles of one q that the provider prices itself;
  capped by the allocator's room (`lxkit.memory.room`); in 256 MiB steps. It
  decides cuSOLVERMp's layout, one tile per rank or relabeled blocks, and
  nothing else.
- **The group width** is the number of q whose three Gram faces each (the
  stack, the copy, the solver's working copy) fit half a card
  (`mesh_group_width`), at most `n_q`.

**auto** is the owners whenever a matrix with its factor and working copies
fits one, and the mesh only when it does not: two LU solves cost about four
Cholesky factorizations. The library is not even looked for while the owners
serve. `--refine-face-route owners | mesh` force a route. Where the
distributed solve does not resolve, the owners are the only route: a named
`mesh` refuses (`GATE refine_face_route`, in the policy, under `--refine
auto` as well), and `auto` declines with both reasons when a matrix does not
fit an owner either. The log line `[refine] factorization: ...` names the
route, its library and its q groups.

What the mesh route does not remove: the pair values at the points of the
owners' contractions stay on every card (see the estimate).

**Tested** on CPU only, where this build holds no distributed LU solve (no
ScaLAPACK): the refusals by name as they are, and the plumbing with
`native2d` standing in through the same `plan` call (value, `J_v`, `J_x` to
1e-11 and the gradient to 1e-10 against the kernel on 1 x 1, 2 x 2 and 3 x 1
meshes, with every q together, three at a time and one at a time; the
estimate's sums equal to the owners'). cuSOLVERMp's solve has not run in
this step.

### The first whole-mesh route (removed)

`backend_module("cusolvermp").batched_distributed_cholesky` factored each
`G_q` over the whole mesh, the factor went to the owners as a face
(`cholesky_handle_to_natural_L`, `batch_layout`), and the q program took it
as given. On its first GPU runs (CrI3, four A100 as a 2 x 2 mesh, cuSOLVERMp
0.9.1; CRI3_FACE3):

| points | matrix extent | q | that route |
|---|---|---|---|
| 2187 | 2188 | 9 | right |
| 2187 | 2188 | 1 | right: J at the end 2.659184e-05, owners 2.659188e-05; 0.068 s per evaluation, owners 0.066 s |
| 4374 | 4374 | 3 | refused, `GATE refine_face_value`: J_v = -5.30e+29, J_x = 6.03e+61 |
| 8748 | 8748 | 9 | refused, `GATE refine_face_value`: J_v = -3.36e+31, J_x = 4.19e+65 |
| 8748 | 8748 | 1 | wrong J, exit code 0 (job c3_x13) |
| 13122 | 13122 | 1 | wrong J, exit code 0 (job c3_x13) |

It was right only at 2187 points and wrong from 4374 points up, whatever the
number of q; the cause was not found. In the same job the owners route
reproduced the J of earlier heads at 8748 and 13122 points to the printed
digits. The two runs with exit code 0 passed the guard of that time (`J_v`
in [0, 1], both parts finite); the guard now bounds `J_x` as well.

## Tests

All run on CPU in one process, on one device and on emulated 2 x 2 and 3 x 1
meshes. The synthetic crystal is that of
`tests/unit/test_unit_centroid_refine.py` (8 k, 7 bands, C4v), whose own
tests are the kernel step's and name `refine_step="kernel"`.

| file | what it proves |
|---|---|
| `tests/unit/test_unit_centroid_face_step.py` | The step is the kernel's objective: J, J_v, J_x to 1e-11 and the gradient to 1e-10, with the plane-wave sum and with grids of 16 values per axis; the 3 x 1 mesh pads k, q and points. The Gram rebuilt per q is the Gram built once. The refusals fire by name. The value guard bounds both parts. The memory decisions read the agreed card. The whole-mesh route equals the owners' with a stand-in solver, in groups too, with one plan per descent built with W's keywords; the route verdict and its refusals, cuSOLVERMp's workspace from the service's model. The per-band sums equal the kernel's (1e-10), with unit weights and with star multiplicities. The estimate on validation couplings and a subset of bands equals a dense reference of the fit's exchange error (1e-9) and is not the in-sample figure. An evaluation never reads the exact bands, and nothing of them stays on a device. Tiles, point chunks and channel chunks change nothing. Two spinor components. |
| `tests/unit/test_unit_centroid_face_sketch.py` | Host: the layout of the sketched band axis, exact blocks, orthogonality, the exact trace and the mean of the projector over 400 seeds, the prefix property of `block_mix`, the parser, the rule and the floor under its lowering. Mesh: the mixing from band-sharded chunks under any chunking, the own-k mixing with the spread between processes, `ChunkMixer` under a foreign loop and every way it declines, kept bands equal to the intake's for first-column sketches, lowered sizes and named sizes, and where the orbitals come from. |
| `tests/unit/test_unit_centroid_face_stage.py` | The stage end to end behind a stand-in loader. With every block exact its numbers are the kernel's, and the estimate is the kernel's for the validation probes. On a real sketch the descent lowers J, and `--refine-stop-at` reads the estimate at every 5th accepted iterate. Kept bands serve the stage and nothing is read after the sweep. `memory_per_device_gb` moves the step. The stage on the whole-mesh route (named, and by `auto` on a small card) descends to the owners' rows. The options, the policy with the route's verdict and estimate, and the refusal for memory naming the smallest sketch. The defaults of the parser and the rows of the driver. The estimate against the four peaks (within 2 GB), the K each CrI3 count gets, and the mesh route's figures; `face_sketch_sizes` with every outcome; `_device_limit` with two stand-in processes. The stage behind the real loader (hsuite fixture), and the kernel step with `--refine-stop-at`. |
| `tests/unit/test_unit_centroid_face_sweep.py` | The real weight sweep on the real loader (hsuite fixture): with and without the sink the loads are the same calls, and the weight and both densities are equal bit for bit; the mixer's bands are those of the intake's own read; a sweep that misses bands leaves the mixer declined. The driver's weight call with the hsuite stage's own arguments (the default step) hands the sink through, and the TIMING rows of such a run. |

On GPUs the step has gates, not tests. Before the merge and with the kernel
as the default: that default path wrote main's files (Si and NiO, GATE_ASM3;
fifteen cells of fifteen, ADAPT_ASM3), the hsuite passed with the branch, and
the runs of CRI3_ASM3, GATE_ASM3 and ADAPT_ASM3 ended without a refusal or a
traceback. On the merged tree: ADAPT_INT, fifteen cells on both steps, no
refusal. The hsuite stage `kmeans_auto_refine` now runs the face step (its
`REQUIRED_LINES` ask for the `band sketch` line). The whole-mesh route has
not run on GPUs.

## Constants

| name | value | module |
|---|---|---|
| `SKETCH_MIN`, `SKETCH_STEP`, `SKETCH_PAIRS_PER_POINT`, `SKETCH_FLOOR_PAIRS` | 32, 16, 4, 1.5 | `refine_sketch` |
| `SKETCH_KEPT`, `SKETCH_STREAM` | 64, 4242 | `refine_sketch` |
| `MIX_CHUNK_BYTES`, `SPREAD_CHUNK_BYTES` | 512 MiB, 512 MiB | `refine_sketch` |
| `KEEP_HOST_BYTES`, `KEEP_DEVICE_BYTES` | 16 GiB, 12 GiB | `refine_sketch` |
| `FACE_NUFFT`, `FACE_GRID_FRACTION`, `FACE_GRID_MIN_PW` | (6, 1.5), 0.45, 20000 | `refine_stage` |
| `FACE_PROBES`, `VALIDATION_PROBES`, `VALIDATION_SEED` | 4, 8, 104729 | `refine_stage` |
| `STOP_CHECK_EVERY`, `FACE_KEEP_FRACTION`, `DEVICE_FRACTION` | 5, 0.25, 0.85 | `refine_stage` |
| `NEAR_GAP_EV`, `RIDGE_REL` | 10 eV, 1e-9 | `refine_stage` |
| `_GRID_BUILD_BYTES`, `_CAPS_TILE_BYTES`, `_EXACT_PHASE_BYTES` | 2 GiB, 256 MiB, 512 MiB | `refine_face` |
| `_CONTRACTION_TILE_BYTES`, `_SUBTILE_BYTES`, `_HOST_STAGE_BYTES` | 128 MiB, 128 MiB, 256 MiB | `refine_face` |
| `_MAX_SOURCES`, `_MAX_Q_TABLES` | 2, 2 | `refine_face` |
| `MESH_SOLVER`, `MESH_FACE_FRACTION`, `MESH_FACE_COPIES`, `MESH_CHOL_COPIES` | `"distributed"`, 0.5, 3, 2 | `refine_face` |
| `_PCG_RTOL`, `_PCG_XTOL`, `_PCG_RTOL_FLOOR`, `_PCG_MAX_ITERS` | 1e-11, 1e-10, 1e-13, 40 | `refine_face` |
| `_VALUE_SLACK` | 1e-6 | `refine_face` |
| `REFINE_STEP_DEFAULT` | `"face"` | `refine_stage` |

## Open items

0. **Nothing of this page's last changes has run on GPUs**: the rows of a
   file written between -1/2 and 1/2 (the band sink on CrI3 and NiO), and
   SciPy's descent back under the face step.
1. **The whole-mesh route has not run on GPUs.** It equals the owners on
   CPU with a stand-in solver. It needs cuSOLVERMp's solve against the
   owners at 2187, 4374 and 8748 points, the counts where the first
   whole-mesh route was right, refused and wrong.
2. **Scaling.** One evaluation grows as N^1.45 from 2187 to 13122 points and
   as N^1.65 to 17496 on CrI3, against N^1.15 for the fit: one dense
   factorization per q per evaluation, and the Gram tiles. No count above
   17496 has run, and no series of growing cells.
3. **No symmetry reduction, no coarser k grid.** Every q, the full zone: the
   sketched pairs have no stars. The pair values at the points grow with
   n_k, so on dense k grids `--refine auto` can decline where the kernel
   step refines on its coarse grid. Not measured.
4. **The estimate reads low on CrI3**: 0.64 to 0.76 of the difference against
   a 2400-point reference set (CRI3_ASM3). On fifteen small cells it is 0.86
   to 1.46 of the exact error (ADAPT_ASM3), and 0.81 to 1.69 on the merged
   tree (ADAPT_INT).
5. **The lowered sketch.** At 13122, 15309 and 17496 points the runs took
   2.1, 1.8 and 1.6 sketched pairs per point, below the 4 of the rule. The
   descents ran; no reference checked their sets. The floor of 1.5 pairs per
   point was set just under them.
6. **Hardware.** Not run on more than four GPUs, nor on AMD cards. In the
   reports of the third gate every run took its bands from the weight sweep
   or from band-sharded chunks; the own-k intake (`spread_mixed`) appears in
   none.
7. **The pair values at the points** stay on every card on either route:
   three arrays of n_k K_L K_R N numbers, 72 N^2 bytes at 1.5 pairs per
   point, more than the four matrices the owners route asks for. By the
   estimate they stop the step between about 20000 and 30000 points on
   78 GB cards. A contraction in chunks of k would remove them; not done.
8. **The stage time on the merged tree.** Over the fifteen cells the
   refinement stages sum to 488.7 s (ADAPT_INT) against 219.9 s before the
   merge (ADAPT_ASM3), with 2143 against 1968 evaluations. Two causes were
   found and repaired since (the second read of the file, the descent);
   whether they account for all of it is not measured.
9. **The estimate's fitted counts** (three pair-value arrays, two matrices
   beside the stack) rest on one peak each; the mesh route's lines on none.
10. **The Si recipe of the manual** (*centroids*, the first recipe) shows
    rows assembled from earlier runs; a TODO comment there asks for a real
    log of the present code.
11. **The stop rule** on this step has no fifteen-cell measurement at the
    final head; ADAPT_STOP measured it on the kernel step.
