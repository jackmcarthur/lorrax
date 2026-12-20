# Coulomb refinement & ISDF point placement

`centroid.kmeans_cli` places ISDF interpolation points and, under `--refine auto` (default) or `--refine coulomb`, minimizes the Coulomb residual $J = \tfrac{1}{2}(J_v + J_x)$ on a fine invariant lattice (cutting $N$ by 32–56% at 5 meV bare-exchange accuracy). CLI: [Drivers](../drivers.md#centroids-centroidkmeans_cli); theory: [Centroid selection](../theory/centroid-selection.md); symmetry: [Symmetry register](symmetry_register.md).

## Module map (`src/centroid/`)

| Module(s) | Responsibility |
|---|---|
| `kmeans_cli`, `count_rule`, `sampling_metric`, `production_output` | CLI entry, Thomas–Fermi / band-count rule $N(\varepsilon)$, $q=0$ feature-Gram diagonal, `kmeans.out` / `centroids_frac_<N>.txt` |
| `kmeans_isdf`, `distribution`, `charge_density` | Periodic-metric Lloyd k-means (grid-sharded), k-means++, Seitz grid symmetrization |
| `candidates`, `sketch_select` | Star-wedge & full-BZ $q=0$ Khatri–Rao pair-Gram sketch + orbit-blocked QRCP |
| `refine_stage`, `refine_probes`, `refine_descent` | Refinement orchestration, policy gating (`refine_stage.refine_policy`), `RefineContext`, Coulomb probes, reduced-orbit L-BFGS-B |
| `refine_face`, `refine_sketch`, `face_{grid,gram,split,projection}` | Sole `--refine-step face` Gen-2 2-D sharded 1-$q$ refinement + bounded `ChunkMixer` / `ShardedCarriedBands` |
| `es_nufft` | Native JAX Barnett ES Type-2 3-D NUFFT (`eval_nufft`, `pull_nufft`) over `SphereBoxPlan`, consumed by `refine_face` |

## Physics & objective {#physics}

ISDF approximates $\rho_P(\mathbf{r}) \approx \sum_{\mu=1}^N \zeta^{\mathbf{q}}_\mu(\mathbf{r})\,\rho_P(\mathbf{r}_\mu)$
via projector $\Pi_{\mathbf{q}} = C_{\mathbf{q}}^\dagger(C_{\mathbf{q}} C_{\mathbf{q}}^\dagger + \lambda_{\mathbf{q}} I)^{-1} C_{\mathbf{q}}$
($\lambda_{\mathbf{q}} = \texttt{RIDGE\_REL}\cdot\mathrm{tr}(G_{\mathbf{q}})/N$,
`RIDGE_REL = 1e-9`). Using the exact GW Coulomb kernel $v_{\mathbf{q}}(\mathbf{G})$
(`refine_stage.coulomb_table`), the relative Coulomb residual is
$J_v = \sum_{\mathbf{q}} \mathrm{tr}[(1 - \Pi_{\mathbf{q}}) V_{\mathbf{q}}] / \sum_{\mathbf{q}} \mathrm{tr} V_{\mathbf{q}}$,
and restricting right bands to occupied states (projector $D$) gives $J_x$ with
$J = \tfrac{1}{2}(J_v + J_x)$. `refine_probes.draw_probes` eliminates the
real-space grid from descent via 1 deterministic head probe + random unit-modulus
probes ($\sum_p |\xi_{\mathbf{q},p}(\mathbf{G})|^2 = v_{\mathbf{q}}(\mathbf{G})$;
`FACE_PROBES = 4` descent / `VALIDATION_PROBES = 8` independent validation),
projected once into $c_p[P] = \langle \rho_P | w_p\rangle$.

- **Exact orbit coordinates:** `refine_descent` optimizes one representative
  $\mathbf{r}_a = \mathbf{r}_a^0 + P_a \mathbf{t}_a$ per symmetry orbit in its
  stabilizer-invariant subspace, snapping onto the fine integer lattice and
  regenerating all images in exact integer arithmetic.
- **Count rule & validation seed ranking:** `count_rule.phase_space_floor` (local
  Thomas–Fermi overlap integral when densities exist, else band-count floor
  $N_{\mathrm{fl}}(J) = \tfrac{1}{2}[s' + b\ln(J_*/J)]^3$ with `GAMMA=1.45`,
  `BUFFER=1.10`, `UNREFINED=1.65`) sets the point count for bare exchange
  $\Sigma_x$. `kmeans_cli` writes the predicted count and ranks multi-start
  seeds by near-gap validation exchange error (`refine_stage.exchange_score`).

## Evaluation pipeline (`--refine-step face`) {#pipeline}

Only `--refine-step face` is supported (`refine_stage.refine_step`). Zero 3-D
FFTs run inside L-BFGS-B (`STOP_RULE = (5, 0.03)`): (1) `refine_stage.keep_face_bands`
/ `face_bands` sketch the left/occupied/virtual band hull into `ChunkMixer` or
`ShardedCarriedBands` (sized by `refine_stage.face_sketch_sizes`); (2)
`refine_stage.orbital_route` picks direct PW chunks or resident/streamed ES-NUFFT
(`es_nufft` + `SphereBoxPlan`, `FACE_NUFFT = (6, 1.5)`); (3)
`refine_stage._project_face_couplings` (`face_projection.project_pair` /
`refine_probes.project_probes`) projects descent and independent validation
probes once per $q$-set; (4) `refine_face.refine_face_two_phase` runs
reduced-orbit L-BFGS-B over the 2-D sharded face objective and Wirtinger
gradient; (5) `refine_face.exchange_sums_face` + `refine_stage.exchange_score`
certify near-gap bare-exchange error on exact bands.

## The face step (`--refine-step face`) {#refine-face}

`refine_face` (`refine_face.py`, `refine_sketch.py`, `face_{grid,gram,split,projection}.py`)
evaluates $J$ and its analytic Wirtinger gradient on the band sketch with **zero
`N × pairs` intermediates and zero persistent `dX/du`**.

- **Routes (`refine_face.route_verdict`, agreed `card_bytes`):**
  - **`owners`:** moves whole `G_q` via `distrib_la.batch_layout` to $q$-owners
    for local Cholesky when admitted by `refine_face.device_matrix_fits`
    (`face_split.try_split` handles remainder-1 real-TRIM and `P > n_q`
    probe-parallel splits).
  - **`mesh` (1-$q$ point-sharded Cholesky + FP32 `L_host` PCG/IR):** planned
    statically upfront by `refine_face.plan_face`. Shards `X_loc` on
    `P(None,None,None,('x','y'))` (evaluated via `direct` PW chunks,
    `nufft_resident`, or 1-slot `nufft_streamed` `es_nufft` / `SphereBoxPlan`),
    builds `G_q + lam` on `P(None,'y','x')` in bounded all-$q$ TRS subtiles
    (spilled to `QHostSpill` when needed), and factors once in-place via
    `distrib_la.cholesky_factor(..., donate=use_trans)` (`cuSOLVERMp` on CUDA,
    `native2d` on ROCm/CPU). Real `float64` `dpotrf`/`dpotrs` on TRIM $q$-points
    (`FACE_REAL_TRIM_Q=True`) is gated strictly on measured TRS closure —
    `refine_face._x_trs_projector_closed` on `mesh` and a dynamic physical
    $\max|\mathrm{Im}\,G|$ check (`face_split` / `_q_program`) on `owners` —
    never assumed on TRS-breaking magnets. Recycled host FP32 `L_host`
    (`FACE_L_HOST_FP32=True`, host-budgeted by `refine_face.plan_face`)
    preconditions FP64 IR/block-PCG (`_PCG_RTOL`, `_PCG_XTOL`) across small
    L-BFGS moves with residual guard (`<= 1e-4`).
  - **`solve_lu` fallback:** non-square meshes, non-PD trial steps, or
    `FACE_MESH_SOLVER="lu"` fall back to `distrib_la.plan("solve_lu")`.
- **Weak-scaling audit ($N_\mu \propto \sqrt{P}$, $N_\mu^2/P = O(1)$):**
  `G_q`, `L_q`, `X_loc`, and subtiled Gram assembly are $O(1)$/rank. Genuine
  non-$O(1)$ terms to keep in view: (i) `u (N, 3)` and `dJ/du` are replicated
  ($24 N$ B $= O(\sqrt{P})$); (ii) `_point_face_bridge` gathers
  $O(N_\mu n_{\text{rhs}}/\sqrt{P})$ and `_sharded_1q_programs` reduces
  replicated `couplings[q]` ($O(N_k N_l N_r)$, constant for fixed sketch window);
  (iii) distributed `potrf` communicates $O(N_\mu^2/\sqrt{P}) = O(\sqrt{P})$/rank,
  and `_evaluate_on_mesh_lu` fallback (only when Cholesky backend is absent)
  replicates `x`/`b_r`; (iv) all-$q$ Gram panel hoisting caps against
  `_gram_panel_cap_bytes` and falls back to 1-$q$ subtiles; (v) outside `refine_face`,
  `kmeans_isdf` replicates `(n_c, 3)` centroids ($O(\sqrt{P})$) and
  `sketch_select` gathers `Q_full` ($O(N_\mu t_{\text{pad}})$, mitigated by
  `sketch_block_columns` shrinking $t_{\text{pad}}$ to fit `room_bytes`).

### `refine_face` constants {#refine-face-constants}

| Constant | Value | Module |
|---|---|---|
| `SKETCH_MIN`, `SKETCH_STEP`, `SKETCH_PAIRS_PER_POINT`, `SKETCH_FLOOR_PAIRS` | `32`, `16`, `4`, `1.5` | `refine_sketch` |
| `SKETCH_KEPT`, `SKETCH_STREAM`, `KEEP_HOST_BYTES`, `KEEP_DEVICE_BYTES` | `64`, `4242`, `16 GiB`, `12 GiB` | `refine_sketch` |
| `FACE_NUFFT`, `FACE_GRID_FRACTION`, `FACE_GRID_MIN_PW`, `DEVICE_FRACTION` | `(6, 1.5)`, `0.45`, `20000`, `0.85` | `refine_stage` |
| `FACE_PROBES`, `VALIDATION_PROBES`, `STOP_CHECK_EVERY`, `RIDGE_REL` | `4`, `8`, `5`, `1e-9` | `refine_stage` / `refine_probes` |
| `_CONTRACTION_TILE_BYTES`, `_SUBTILE_BYTES`, `_HOST_STAGE_BYTES` | `256 MiB`, `128 MiB`, `256 MiB` | `face_split` / `refine_face` |
| `_EXACT_GRID_TILE_BYTES`, `_CAPS_TILE_BYTES`, `_EXACT_PHASE_BYTES` | `3 GiB`, `256 MiB`, `512 MiB` | `refine_face` |
| `MESH_FACE_FRACTION`, `MESH_FACE_COPIES`, `MESH_CHOL_COPIES`, `_UNIFIED_HOST_FRACTION` | `0.5`, `3`, `2`, `0.55` | `refine_face` |
| `_PCG_RTOL`, `_PCG_XTOL`, `_PCG_RTOL_FLOOR`, `_PCG_MAX_ITERS` | `1e-11`, `1e-10`, `1e-13`, `40` | `refine_face` |
| `FACE_L_HOST_FP32`, `FACE_REAL_TRIM_Q`, `FACE_GRAM_ALL_Q`, `FACE_TWO_PHASE` | `True`, `True`, `True`, `True` | `refine_face` |

## Bounded device caches & refusal gates {#caches}

Every device-array cache in `src/centroid/` is explicitly bounded and released:
`RefineContext` (`.release()` in `finally:`), `refine_face.FaceRuntime`
(`_STATE`/`_PROVIDERS`, freed by `refine_face.release()`), `_VHEAD_CACHE`
(max 4, `refine_stage.py`), 1-slot `_PSI_SHAPE_CACHE`, `_RESIDENT`/`_RESIDENT_K`,
and `_PROBE_{C,TBL}_CACHE` plus bounded `_SLICE_Q_CACHE`/`_SHARDED_PROBE_CACHE`
(`refine_probes.py`), `PreparedKMeansGrid` (`kmeans_isdf.py`), and `_EXECUTABLES`
(`sketch_select.py`, admitted via `compiled_price` + `lxkit.memory.admit`).
`refine_stage.refine_policy` checks `refine_stage.face_bytes_estimate` against
the agreed `card_bytes` fraction (`refine_stage.DEVICE_FRACTION`): `--refine auto`
falls back cleanly, while `--refine coulomb` refuses by exact `GATE` ID:
`GATE refine_options`, `GATE refine_density_mode`, `GATE refine_occupations`,
`GATE refine_coulomb_settings`, `GATE refine_wfn_kgrid`, `GATE refine_kq_table`,
`GATE refine_memory`, `GATE refine_point_count`, `GATE refine_not_converged`,
`GATE refine_rank_agreement`, `GATE refine_probe_rms`, `GATE refine_projection`,
`GATE refine_coupling_strip`, `GATE refine_face_route`, `GATE refine_face_grids`,
`GATE refine_face_value`, `GATE centroid_orbit_closure`, `GATE centroid_consensus`,
and `GATE centroid_lattice_unported`.

## Symmetry & invariance contracts {#symmetry}

1. **Fine invariant lattice:** fractional translations snap within `1e-6` to
   rationals (denom $\le 48$); `symmetry_maps.fine_lattice` builds an exact
   integer lattice verified for `int32` residue safety, orbit closure
   (`verify_centroid_orbit_closure`), and cross-rank SHA-256 agreement before
   writing `# centroid lattice: M1 M2 M3` (unchanged when equal to FFT box).
2. **TRS $k$/$q$ pairing & $q$-stars:** `refine_stage.q_stars` shares GW's
   `resolve_qgrid_symmetry_tables`, while `refine_stage` reduces pure-TRS
   carried bands and $q$-sets (`_trs_ibz_raw_rows`, `_trs_q_selection`,
   `trs_pair_trim_blocks`) and verifies TRS projector closure
   (`refine_face._x_trs_projector_closed`) before activating real TRIM solves.
3. **Star-wedge $q=0$ sketching (`candidates`, `sketch_select`):** at
   $\mathbf{q}=\mathbf{0}$, Bloch/spinor/Cartesian rotations cancel in the
   spin-traced charge and stacked 3-current Grams, so `sketch_from_parent_faces`
   runs IFFTs and Khatri–Rao GEMMs strictly on `star_wedge_rows` and expands
   stars via volume-preserving `all_to_all` on `CAND=('y','x')` with circularly
   symmetric 4-phase Rademacher `_qpsk_rows` (automatic full-BZ fallback if
   non-closed).
