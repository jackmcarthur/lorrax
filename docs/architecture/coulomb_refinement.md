# Coulomb refinement & ISDF point placement

`centroid.kmeans_cli` places the $N$ interpolation points of ISDF (**I**nterpolative **S**eparable **D**ensity **F**itting) on a crystal's real-space unit cell and, under `--refine auto` (default) or `--refine coulomb`, moves them continuously downhill in the Coulomb-weighted interpolation residual $J = \tfrac{1}{2}(J_v + J_x)$ while preserving exact crystal symmetry on a fine invariant lattice (working paper: *Coulomb-weighted placement of ISDF interpolation points*, 4 Dec 2026). Against unrefined density-weighted k-means + sketched QRCP, Coulomb refinement cuts $N$ by 32–56% at 5 meV bare-exchange accuracy (shrinking every downstream $O(N^3)$ GW step by $\sim 3\times$) at a cost of 1/6–1/3 of a one-shot GW run.

This page owns the physics, six-step evaluation pipeline, 1-slot device caches, memory/policy gates, and symmetry contracts of `src/centroid/`. CLI invocation lives in [Drivers](../drivers.md#centroids-centroidkmeans_cli); periodic quantization theory lives in [Centroid selection](../theory/centroid-selection.md); symmetry tables live in [Symmetry register](symmetry_register.md).

## Reuse this for…

Every module in `src/centroid/` (18 files) and its single responsibility:

| Module | Layer | Owns | Key entry points / types |
|---|---|---|---|
| `centroid/__init__.py` | L1 | OpenBLAS thread-timeout bootstrap (`import runtime`) before NumPy maps | `runtime` |
| `centroid/kmeans_cli.py` | L1 | CLI entry point (`lorrax-centroids`), `--refine auto\|coulomb\|none`, `--start auto\|density\|pool`, multi-start selection, `grow_to_tolerance` driver, table write | `build_parser`, `select_points`, `orbit_kmeans_points`, `main`, `FEW_ORBITS`, `FEW_ORBIT_STARTS` |
| `centroid/count_rule.py` | L1 | Pure-NumPy ISDF point-count rule $N(\varepsilon)$ from window densities (Thomas–Fermi phase-space floor) or band counts + semicore shells | `count_rule`, `phase_space_floor`, `count_rule_for_windows`, `semicore_bands`, `CountRule`, `PhaseSpace` |
| `centroid/sampling_metric.py` | L1 | $q=0$ feature-Gram diagonal $s(\mathbf{r}) = \sum_{\mathbf{k}} w_{\mathbf{k}} \mathrm{Tr}(D_{L\mathbf{k}}\Gamma D_{R\mathbf{k}}\Gamma)$ and window densities $\rho_L, \rho_R$ on the FFT box (one parent sweep) | `build_feature_metric_diagonal`, `full_k_quadrature_weights` |
| `centroid/kmeans_isdf.py` | L2 | Periodic-metric density-weighted Lloyd k-means (orbit-aware and literal), Gumbel-max k-means++ seeding, exact min-image offset enumeration, grid snap | `weighted_kmeans_jax`, `prepare_kmeans_grid`, `PreparedKMeansGrid`, `kmeans_pp_init`, `build_min_image_offsets`, `snap_centroids_to_grid`, `ensure_unique_centroids` |
| `centroid/candidates.py` | L2 | Candidate WFN face loader (`faces='cand'`), full-BZ & star-wedge $q=0$ k-schedules, whole-orbit emission, selection certification refusals | `candidate_star_wedge_plan`, `StarWedgeSketchPlan`, `candidate_k_schedule`, `load_candidate_faces`, `emit_complete_groups`, `refuse_unless_select_certified`, `check_pair_space_window` |
| `centroid/sketch_select.py` | L2 | Khatri–Rao Gaussian/exhaustive $q=0$ pair-Gram sketch (star-wedge + full-BZ fallback, charge & 4-spinor transverse) and orbit-blocked near-greedy QRCP | `prune_candidates_by_sketch`, `build_sketch_q0_via_loadwfns`, `sketch_from_parent_faces`, `sketch_from_faces`, `sketch_block_select`, `sketch_vertices` |
| `centroid/refine_stage.py` | L1 | Coulomb refinement orchestration, GW Coulomb kernel & $q$-star binding, `RefineContext` reuse across starts/growth, `grow_to_tolerance`, memory & policy gates | `refine_selection`, `prepare_refine_context`, `RefineContext`, `refine_policy`, `preflight`, `device_bytes_estimate`, `coulomb_table`, `q_stars`, `grow_to_tolerance`, `receipt_line` |
| `centroid/refine_probes.py` | L2 | Coulomb-coloured stochastic probes $\xi_{\mathbf{q},p}(\mathbf{G})$ and one-time alias-free 3-D FFT projection onto pair couplings $c[\mathbf{q},p,\mathbf{k},m,n]$ | `draw_probes`, `project_probes` |
| `centroid/refine_objective.py` | L2 | Value $J = \tfrac{1}{2}(J_v + J_x)$, hand-written adjoint gradient $\partial J/\partial \mathbf{u}_\mu$, IBZ $k$-reduction, $G_{\mathbf{q}}$ little-group folding, bucketed $M_{\mathrm{pad}}$, variable-projection Gauss–Newton Hessian | `value_and_grad`, `gn_hessian`, `RefineProblem`, `RefineValue`, `IBZKTable`, `build_ibz_k_table`, `build_ibz_k_table_from_sym`, `k_minus_q` |
| `centroid/refine_descent.py` | L1 | Host-side L-BFGS-B in site-symmetry reduced orbit variables with exact integer image regeneration on the fine lattice | `refine_points`, `reduced_basis`, `RefineResult`, `L_BFGS_MEMORY` |
| `centroid/refine_face.py` | L2 | Gen-2 2-D sharded 1-$q$ face refinement step (TRS `9→5`, real TRIM `dpotrf`/`dpotrs`, all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG, vacuum-slab mask, streamed `SphereBoxPlan` `FACE_NUFFT`; see [`refine_face.md`](refine_face.md)) | `face_value_and_grad`, `FaceRefineContext`, `ShardedCarriedBands` |
| `centroid/refine_sketch.py` | L2 | Band-sketch projections and bounded `<= 512 MiB` wavefunction intake (`ChunkMixer`, `mix_band_chunks`, `spread_mixed`) for `--refine-step face` | `ChunkMixer`, `mix_band_chunks`, `spread_mixed`, `default_sketch`, `sketch_plan` |
| `centroid/es_nufft.py` | L2 | Pure-JAX Barnett Exponential-of-Semicircle (ES) Type-2 3-D NUFFT with exact analytic gradients and `custom_vjp` (CUDA/ROCm/CPU portable) | `prepare_sparse`, `prepare_box`, `prepare_eval_weights`, `eval_nufft`, `eval_and_grad_nufft`, `pull_nufft`, `eval_bloch_nufft`, `pull_bloch_nufft` |
| `centroid/charge_density.py` | L1 | Spatial Seitz symmetrization of real scalar fields on the FFT grid via `symmetry_maps` | `symmetrize_on_grid` |
| `centroid/distribution.py` | L2 | Centroid-specific mesh policy (`_P_PER_SHARD_MIN`), grid-sharded Lloyd loop driver, `place_grid` / `place_points`, `grid_argmax` | `build_mesh`, `grid_parallel_loop`, `sum_over_grid`, `place`, `place_grid`, `place_points`, `grid_argmax`, `grid_points` |
| `centroid/production_output.py` | L1 | Pure formatting & policy validation for `centroids_frac_<N>.txt` headers and `kmeans.out` SETTINGS/RESULTS/count-rule tables | `validate_mode_policy`, `prune_band_ranges`, `count_rule_lines`, `format_centroid_header`, `kmeans_settings_rows`, `kmeans_results_lines` |
| `centroid/kmeans_plot.py` | L1 | Optional headless Matplotlib 3-D density/centroid scatter (`--plot`, lazy-imported only when requested) | `plot_density_and_centroids`, `interpolate_density` |

## Physics & objective {#physics}

### Pair-density interpolation & Coulomb residual (Eqs. 1–3)

ISDF approximates every pair density $\rho_P(\mathbf{r}) = \psi^*_{m\mathbf{k}}(\mathbf{r})\,\psi_{n\mathbf{k}+\mathbf{q}}(\mathbf{r})$ ($P = (\mathbf{k}, m, n)$, $m \in L$, $n \in B$) from its values at $N$ interpolation points $\{\mathbf{r}_\mu\}_{\mu=1}^N$:

$$\rho_P(\mathbf{r}) \;\approx\; \sum_{\mu=1}^{N} \zeta^{\mathbf{q}}_\mu(\mathbf{r})\,\rho_P(\mathbf{r}_\mu). \tag{1}$$

Let $Z_{\mathbf{q}}$ hold the pair densities as columns and $C_{\mathbf{q}}$ hold its $N$ rows at $\{\mathbf{r}_\mu\}$. Least-squares fitting projects onto the row space of $C_{\mathbf{q}}$ via the rank-$N$ projector $\Pi_{\mathbf{q}} = C_{\mathbf{q}}^\dagger (C_{\mathbf{q}} C_{\mathbf{q}}^\dagger + \lambda_{\mathbf{q}} I)^{-1} C_{\mathbf{q}}$ (with scale-invariant ridge $\lambda_{\mathbf{q}} = \texttt{RIDGE\_REL}\cdot\mathrm{tr}(G_{\mathbf{q}})/N$, $\texttt{RIDGE\_REL} = 10^{-9}$). With Coulomb kernel $v_{\mathbf{q}}(\mathbf{G})$ identical to the GW run (3-D bulk or 2-D Ismail–Beigi slab truncation, `bare_coulomb_cutoff`, mini-BZ body/head via `refine_stage.coulomb_table`) and pair Coulomb matrix $V_{\mathbf{q}} = Z_{\mathbf{q}}^\dagger v_{\mathbf{q}} Z_{\mathbf{q}}$, the relative Coulomb self-energy of the fit error $\delta\rho_P = (1 - \Pi_{\mathbf{q}})\rho_P$ is

$$J_v \;=\; \frac{\sum_{\mathbf{q}} \mathrm{tr}\big[(1 - \Pi_{\mathbf{q}})\,V_{\mathbf{q}}\big]}{\sum_{\mathbf{q}} \mathrm{tr}\,V_{\mathbf{q}}} \;=\; \frac{\sum_{\mathbf{q},P} \langle\delta\rho_P|\,v_{\mathbf{q}}\,|\delta\rho_P\rangle}{\sum_{\mathbf{q},P} \langle\rho_P|\,v_{\mathbf{q}}\,|\rho_P\rangle}. \tag{2}$$

Because $(1 - \Pi_{\mathbf{q}})V_{\mathbf{q}}(1 - \Pi_{\mathbf{q}}) \succeq 0$, its trace bounds every off-diagonal element and is basis-invariant. Restricting the right band index to occupied states (projector $D$, `n_occ` filled bands at every $\mathbf{k}$) gives the bare-exchange residual $J_x$, evaluated with the *same* full-window least-squares weights $a = (G_{\mathbf{q}} + \lambda_{\mathbf{q}}I)^{-1} b$:

$$J_x \;=\; 1 - \frac{\sum_{\mathbf{q},p} w_{\mathbf{q}} \big[2\,\mathrm{Re}(a^\dagger b_D) - a^\dagger G_D a\big]}{\sum_{\mathbf{q},p} w_{\mathbf{q}} \|D c_p\|^2}, \qquad J \;=\; \tfrac{1}{2}(J_v + J_x).$$

To eliminate the real-space grid from every optimization step, `refine_probes.draw_probes` draws Coulomb-coloured probes per $\mathbf{q}$-star representative (`--refine-probes auto`: 4 descent + 8 validation probes on default `--refine-step face`, or `max(8, min(16, ceil(64 / n_q)))` up to 16 on `--refine-step kernel`): `N_DETERMINISTIC_PROBES = 1` deterministic unit vector on the largest $v_{\mathbf{q}}(\mathbf{G})$ slot (the $\mathbf{q}+\mathbf{G}=\mathbf{0}$ head at $\Gamma$) plus random unit-modulus probes scaled by $1/\sqrt{n_{\mathrm{rand}}}$, satisfying $\sum_p |\xi_{\mathbf{q},p}(\mathbf{G})|^2 = v_{\mathbf{q}}(\mathbf{G})$ identically. Projecting once onto the pair densities yields couplings $c_p[P] = \langle\rho_P | w_p\rangle$, giving the point-only stochastic trace estimator

$$\mathrm{tr}\big[(1 - \Pi_{\mathbf{q}}) V_{\mathbf{q}}\big] \;\approx\; \sum_{p=1}^{n_p} \Big(\|c_p\|^2 - b_p^\dagger\, (G_{\mathbf{q}} + \lambda_{\mathbf{q}}I)^{-1}\, b_p\Big), \qquad b_p = C_{\mathbf{q}} c_p, \quad G_{\mathbf{q}} = C_{\mathbf{q}} C_{\mathbf{q}}^\dagger. \tag{3}$$

### Exact orbit coordinates (Eq. 4)

Because plane-wave Bloch functions are smooth trigonometric polynomials, $J$ is analytic in $\mathbf{r}_\mu$. `refine_descent.refine_points` optimizes only one representative $\mathbf{r}_a$ per symmetry orbit along the free Cartesian subspace $P_a$ left invariant by its site-symmetry stabilizer (`refine_descent.reduced_basis`, optionally preconditioned by $1/\sqrt{m_a}$ so every reduced coordinate moves equal total Euclidean orbit weight):

$$\{\mathbf{r}_\mu\} \;=\; \big\{\, S\,\mathbf{r}_a + \boldsymbol{\tau} \;:\; (S|\boldsymbol{\tau}) \in \mathcal{G}\,\big\}, \qquad \mathbf{r}_a \;=\; \mathbf{r}_a^{0} + P_a\,\mathbf{t}_a. \tag{4}$$

Every trial representative is snapped onto the fine invariant lattice and every image is regenerated in exact integer arithmetic (`symmetry_maps.snap_representatives_to_lattice`), keeping orbit closure exact throughout descent.

### Phase-space count rule & `grow_to_tolerance` (Eqs. 5–6)

Pair products of free-electron states below Fermi radii $k_L, k_B$ fill a momentum ball of radius $k_L + k_B$, giving a sharp phase-space edge

$$S \;=\; \tfrac{1}{2}\,s^3, \qquad s \;=\; L^{1/3} + B^{1/3} \tag{5}$$

in spinor band counts ($L, B, N_{\mathrm{occ}}$; scalar files count each band twice). Beyond the edge, analyticity of Bloch orbitals produces an exponential tail whose required thickness grows logarithmically with $1/J$, yielding the band-count floor (`count_rule.count_rule`)

$$N_{\mathrm{fl}}(J) \;=\; \tfrac{1}{2}\Big[\,s' + b\,\ln\frac{J_*}{J}\,\Big]^3, \tag{6}$$

with semicore-adjusted volume $s'^3 = [(L - N_{\mathrm{sc}})^{1/3} + (B - N_{\mathrm{sc}})^{1/3}]^3 + 6 N_{\mathrm{sc}}$, skin $b = \texttt{A\_ATOM}\,N_{\mathrm{at}}^{1/3} + \texttt{A\_BAND}\,(L^{1/3} + B^{1/3})$ ($\texttt{A\_ATOM}=0.1425$, $\texttt{A\_BAND}=0.0157$, $J_* = 1.855\times 10^{-4}$), and target residual $J_v(\varepsilon) = \min(\texttt{J\_V\_MAX},\, J_5 (\varepsilon / 5\,\mathrm{meV})^{Q_\varepsilon} (B / N_{\mathrm{occ}})^{P_{\mathrm{band}}})$ ($J_5 = 1.16\times 10^{-6}$, $Q_\varepsilon = 1.73$, $P_{\mathrm{band}} = 1.34$, $\varepsilon \in [1, 10]\,\mathrm{meV}$). Whenever window densities $(\rho_L, \rho_R)$ are available (every charge-channel run), `count_rule.phase_space_floor` replaces Eq. (6) with the local Thomas–Fermi Wigner-ball overlap level-set integral (automatically excluding vacuum in 2-D slabs). Final counts apply `GAMMA = 1.45` (point overhead over optimal subspace), `BUFFER = 1.10`, and `UNREFINED = 1.65` when refinement is off.

Under `n_centroids auto` with `--refine auto|coulomb`, `kmeans_cli` uses `--start density` (k-means on the occupied density alone, no oversampled pool/prune; `FEW_ORBIT_STARTS = 3` seeds when orbit count $< \texttt{FEW\_ORBITS} = 12$). After descent, `refine_stage.grow_to_tolerance` checks the achieved $J_v$: if $J_v > \texttt{GROW\_SLACK}\cdot J_v^{\mathrm{target}}$ (`GROW_SLACK = 1.15`), it scales $N$ by the ratio of phase-space floors clamped to `GROW_STEP = (1.15, 1.60)` and re-refines for up to `GROW_ROUNDS = 5` rounds, catching hard semicore shells (`HARD_SHELL_Z = 37`: Rb and heavier with deep kept shells) without per-species fitting.

*Known limits:* the count rule targets bare exchange $\Sigma_x$; full-frequency GW quasiparticle energies with large band sums have required up to $1.4$–$1.8\times$ more points when the tangential pole count scales with $N$. Hard $2p$/semicore orbitals add a second tail below $J_v \sim 10^{-6}$.

## Six-step evaluation pipeline & bottlenecks {#pipeline}

Every 3-D FFT in Coulomb refinement executes **once** in Step 0 (or once in `es_nufft` / `SphereBoxPlan` Half A setup). **Zero 3-D FFTs run inside the L-BFGS-B descent loop.** Default `--refine-step face` executes this pipeline on 2-D sharded 1-$q$ faces without materializing `N × pairs` or `dX/du` (with TRS `9→5`, real TRIM `dpotrf`/`dpotrs`, all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG, vacuum-slab support masking, and streamed `SphereBoxPlan` `FACE_NUFFT` — see [`refine_face.md`](refine_face.md)); `--refine-step kernel` runs the compact single-program path summarized below:

| Step | Frequency | Code owner (`src/centroid/`) | Operation & scaling |
|---|---|---|---|
| **0. Probe projection** | Once per $q$-star set | `refine_stage.coulomb_table` → `refine_probes.draw_probes` → `refine_probes.project_probes` | Evaluates $c[\mathbf{q},p,\mathbf{k},m,n] = \langle\rho_{\mathbf{k}mn} | w_{\mathbf{q},p}\rangle$ on the minimal `_alias_free_box` using `common.fft_helpers.local_{i,}fftn3` inside `shard_map`. Hoists probe IFFTs (`w_all`) and left-window IFFTs (`u_l_all` / blocked `hoist_ul_blk`) outside the $(\mathbf{k}', \mathbf{q})$ loops, then `lax.all_to_all`s directly into `by_q` sharding. Cached in `RefineContext.by_q_key`. |
| **1. Wavefunctions at points (`eval_psi`)** | Every L-BFGS eval | `refine_objective._eval_psi` (`_eval_psi_all` or `_eval_psi_nufft_all`) | Evaluates $X[\mathbf{k}, n, s, \mu]$ ($O(N_k B n_s N_G N)$ direct; $O(N_k B n_s (2w)^3 N)$ via ES-NUFFT) using exact 1-D modular-residue phase tables (`_phase_tables_1d`) or native `es_nufft.eval_bloch_nufft`. Under IBZ reduction, runs strictly on the `nk_ibz` parents (sharded or replicated) and unfolds children via `_unfold_x_one`. |
| **2. Window Gram stacks (`gram_build`)** | Every L-BFGS eval | `refine_objective._gram_windows_stack` / `_gram_windows_stack_sharded` | Builds deduplicated window Gram matrices $A^L, A^R, A^O$ in canonical `(n_u, ns, ns, M, M)` layout ($O(N_k (L+B) n_s^2 N^2)$). `_window_plan` merges identical windows (e.g. $L = O \implies n_u = 2$, saving 1/3 of Gram GEMMs and HBM). Skipped upfront when `stream_k=True`. |
| **3–4. Pair Grams $G_{\mathbf{q}}, G_D$ & probes $b_{\mathbf{q}}, b_D$** | Every L-BFGS eval | `refine_objective._fast_q_loop` → `_q_forward` | Streams one local $\mathbf{q}$ at a time over `k_blk` tiles: forms $G_{\mathbf{q}} = \sum_{\mathbf{k}} A^{L*}[\mathbf{k}] \circ A^R[\mathbf{k}+\mathbf{q}]$ (and $G_D$) without ever enumerating $N_k L B$ pairs ($O(N_\star N_k n_s^2 N^2)$), and contracts $b_{\mathbf{q}}, b_D$ via wide batched `lax.dot_general` ($O(N_\star n_p N_k L B N)$). Optionally folds $G_{\mathbf{q}}, G_D$ over $G_{\mathbf{q}}$ little-group orbits (`_reynolds_forward`). |
| **5. Cholesky solve & $\mathbf{q}$-adjoint** | Every L-BFGS eval | `refine_objective._solve_adjoint` | Computes $L L^\dagger = G_{\mathbf{q}} + \lambda_{\mathbf{q}} I$ (padded tail $[\,M, M_{\mathrm{pad}})$ masked with exact unit diagonal `1.0` and zero off-diagonals for zero numerical drift), triangular solves for $a, z$, evaluates `cap_v`, `cap_x`, and emits cotangents $(Q, Q_D, \bar{b}, \bar{b}_D)$ ($O(N_\star N^3 / 3)$). |
| **6. Adjoints, pullback & L-BFGS-B step** | Every L-BFGS eval | `refine_objective._b_adjoint` → `_gram_adjoint_pull` → `_pack_ordered_psum` → `refine_descent.refine_points` | Zero-scatter `kinv_row` gather for $\bar{X}_b$ (reusing cached `t_occ`/`t_all` when within 12% HBM); vectorized `jax.vmap` + `jax.ops.segment_sum` folds Gram and $b$ cotangents onto `nk_ibz` parents when `orbit_grad=True` (cutting Step 6 pullbacks by $N_k / N_{k,\mathrm{ibz}}$); single rank-ordered `ordered_psum` over `(cap_v, cap_x, grad)`; SciPy `L-BFGS-B` (`L_BFGS_MEMORY = 20`, stops when 5-iterate relative decrease $< 3\%$, `STOP_RULE = (5, 0.03)`) regenerates orbit images on the fine lattice. |

`refine_objective.gn_hessian` also exposes the exact variable-projection Gauss–Newton Hessian of $J$ in reduced orbit coordinates (10-block Hermitian Gram stacks `_gn_10blocks_stack`, batched 18-GEMM contractions, and block-sparse `segment_sum` Jacobian pullbacks, sharing the same IBZ and ES-NUFFT caches).

### Bottlenecks & HBM/FLOP scaling controls

The dominant HBM consumer at large $N$ is the per-$\mathbf{k}$ Gram stack $N_{k,\mathrm{eff}} n_u (n_s N)^2 \cdot 16\,\mathrm{B}$ (Steps 2–3), while the dominant FLOPs at large $N_G$ are Step 1/6 `eval_psi`/`pull_psi` GEMMs ($O(N_k B n_s N_G N)$). Four automatic byte-driven mechanisms bound both without CLI tuning:

- **`stream_k="auto"` (`_should_stream_k`):** activates when `nk_eff * n_u * (ns * M_pad)^2 * 16 > 0.25 * budget` (`_GRAM_HBM_FRACTION = 0.25`), recomputing per-$\mathbf{k}$ Grams on the fly inside `_q_forward` and `_gram_adjoint_pull` so peak Gram residency drops from $O(N_k N^2)$ to per-rank $O(N_{q,\mathrm{loc}} N^2)$.
- **Multi-GPU sharding (`_choose_shard_mode`, `shard_k`, IBZ parent sharding):** `q` is always distributed across all mesh axes (`by_q`, `PartitionSpec(axes)`). On full-BZ fallback, `shard_mode` switches from `"q"` (replicated `psi`) to `"k"` (`k+q` sharded with `lax.all_gather` / `ordered_psum_scatter`) whenever replicated `psi` exceeds `_PSI_G_HBM_FRACTION = 0.15` of HBM or single-node NVLink crossover `_K_SHARD_NVLINK_MIN_BYTES = 64 MiB`. On IBZ paths, parent `psi` residency is reduced by $r_k = N_k / N_{k,\mathrm{ibz}}$, and `_gram_windows_stack_sharded` / `ng`-sharded IBZ `eval_psi`/`pull_psi` keep per-rank parent work and HBM bounded across multi-GPU meshes.
- **Bucketed `M_pad` padding (`_bucket_m`):** pads logical $M$ to static buckets (exact for $M \le 64$, step 64 for $64 < M \le 2560$, step 128 above 2560) with masked zero wavefunctions and unit pad diagonal in Cholesky, eliminating XLA recompilations across multi-start seeds (`--starts`) and `grow_to_tolerance` rounds.
- **Native ES-NUFFT crossover (`_should_use_nufft_psi`, `centroid.es_nufft`):** switches Step 1/6 from exact 1-D phase tables to Barnett ES Type-2 3-D NUFFT ($w=8$, $\sigma=2.0$, $\beta = \pi (2w)(1 - 1/(2\sigma))$, accuracy $\sim 3\times 10^{-14}$) whenever the oversampled grids fit `_STEP1_NUFFT_HBM_FRACTION = 0.20` of HBM *and* $N_G \ge \max(60\,000,\, 12(K^3 + K^2 + K))$ ($K = 2w = 16$, crossover $\sim 60\,000$ plane waves). Half A (`prepare_sparse`) runs one 3-D `local_ifftn3` per $\mathbf{k}$ outside descent; Half B (`_contract_block_grad` / `pull_bloch_nufft`) uses variadic `lax.reduce` over $z$ and $y$ inside byte-bounded point chunks (`_DEFAULT_CHUNK_BYTES = 16 MiB`) with zero 4-D HBM materialization.

## 1-slot device caches & memory budgets {#caches}

All device-resident state in `src/centroid/` uses strict **1-slot** (or small bounded) caches that clear prior allocations before inserting a new problem, preventing HBM leaks across multi-start loops, `grow_to_tolerance` rounds, and repeated tests:

| Cache / container | File | Capacity / eviction | What it holds & reuse boundary |
|---|---|---|---|
| `RefineContext` (`by_q_key`, `psi`, `read_psi_G`) | `refine_stage.py` | Per `select_points` call; `.release()` in `finally:` | Host window-hull `psi(G)`, stable `read_psi_G` closure identity (keys every downstream 1-slot cache), and projected couplings per `(use_ibz, qs)` across starts & growth rounds. |
| `_VHEAD_CACHE` | `refine_stage.py` | Bounded (max 2 entries) | Bare $q\to 0$ Coulomb head `q0_average` scalar across starts/growth. |
| `_PSI_SHAPE_CACHE` | `refine_objective.py` | 1-slot (`id(read_psi_G)`) | `(n_band, n_s, n_G)` without re-calling `read_psi_G(0)` on warm calls. |
| `_RESIDENT`, `_RESIDENT_K` | `refine_objective.py` | 1-slot each (`id(read_psi_G), mesh`) | Replicated (`_RESIDENT`) or $k$-sharded (`_RESIDENT_K`) `(psi, miller, live, kpts)` pulled once via `io_callback`; `_RESIDENT` is shared with `refine_probes._get_probe_c_dev`. |
| `_NUFFT_FULL` | `refine_objective.py` | 1-slot | Oversampled Half-A ES-NUFFT grids for full-BZ Step 1. |
| `_Q_SIDE` | `refine_objective.py` | 1-slot (`couplings, kq, q_weight, mesh`) | `by_q`-sharded `(kq, kinv, kq_t, kinv_t, c_kf, w, n_q)` with `c_kf` transposed once to `(nq_pad, nk, B, L, P)`. |
| `_IBZ_TBL_CACHE`, `_IBZ_PSI_CACHE`, `_IBZ_Q_CACHE`, `_IBZ_PERM_CACHE` | `refine_objective.py` | 1-slot each | Verified `IBZKTable`, parent `psi`/NUFFT grids + IBZ metadata, gauge-rotated sharded `c_rot`, and `(perm_k, inv_perm_k)` point permutations (reused on identical orbit permutations). |
| `_PROGRAMS`, `_GN_KERNELS` | `refine_objective.py` | Geometry-keyed JIT cache | Compiled `shard_map` executables (zero payload arrays captured; `M_pad` bucketing bounds entry count). |
| `_KERNEL`, `_PROBE_C_CACHE`, `_PROBE_TBL_CACHE`, `_SLICE_Q_CACHE` | `refine_probes.py` | 1-slot each (except small `_SLICE_Q_CACHE`) | Probe projection executable, device `(cr_arg, cl_arg)` (reusing `_RESIDENT` when hot), alias-free box index tables, and `c_pad[:nq]` slice JIT. |
| `_EVAL_VJP_CACHE` | `es_nufft.py` | Keyed by `(w, beta, chunk_bytes)` | `custom_vjp` wrapper for `eval_nufft` (geometry-only). |
| `_EXECUTABLES` | `sketch_select.py` | Compiled-program cache | Admitted via `runtime.aot_memory.compiled_price` + `lxkit.memory.admit` / `book` against `memory.room(bucketed=False)`. |
| `PreparedKMeansGrid`, `_MIN_IMAGE_OFFSETS_CACHE` | `kmeans_isdf.py` | Explicit `.release()`; max 64 metric entries | Reused sharded grid coordinates/weights across `--starts` and growth rounds; exact min-image integer offset tables. |

### Memory budget & refusal gates (`refine_policy` / `preflight`)

Before spending Lloyd k-means or probe projection, `refine_stage.refine_policy` checks eligibility (`--refine auto` records the skip reason and falls back to `--refine none`; `--refine coulomb` raises the named `GATE`):

- **`refine_stage.device_bytes_estimate`**: estimates per-card peak of descent ($\texttt{DESCENT\_OVERHEAD} = 1.3$ times active Gram stacks + device `psi` + $2 N_k B n_s N$ + sharded couplings) vs probe projection. When `limit_bytes` is known (explicit `memory_per_device_gb` or cross-rank agreed `card_bytes` via `common.gpu_utils`, never un-agreed per-rank `memory_stats()`), it models the kernels' actual `shard_mode='k'` ($> 15\%$ HBM), `stream_k='auto'` ($> 25\%$ HBM), and adaptive probe block budgets (`_BLOCK_BYTES`, `_BATCH_BYTES` capped at 15%/14% HBM), admitting runs within `DEVICE_FRACTION = 0.85` of a card.

| Gate | Raised by | Condition / fix |
|---|---|---|
| `GATE refine_options` | `refine_stage.preflight` | `--refine-probes < 2` or `--refine-iterations < 1`. |
| `GATE refine_density_mode` | `refine_stage.require_charge_channel` | `--density-mode current` (Coulomb $J$ is defined for scalar charge pair densities; use `--refine none`). |
| `GATE refine_bispinor` | `refine_stage.refine_policy` | `bispinor = true` in deck (bispinor GW reads FFT-box centroids only; use `--refine none`). |
| `GATE refine_occupations` | `refine_stage.occupied_count`, `preflight` | Non-integer/smeared or $k$-dependent occupations (`OCC_TOL = 1e-6`), or `n_occ` outside window hull. |
| `GATE refine_coulomb_settings` | `refine_stage.coulomb_table` | Missing `-i <deck>`, `sys_dim` $\notin \{2, 3\}$, `use_bgw_vcoul`, `mc_average_placement != off`, or `bgw_metal_q0_treatment != exact`. |
| `GATE refine_wfn_kgrid` | `refine_stage.grid_kpoints` | Stored k-points do not biject onto the full uniform `kgrid`/`shift` grid. |
| `GATE refine_kq_table` | `refine_objective.k_minus_q`, `refine_probes._umklapp` | `kq` row is not a permutation of $N_k$, or $\mathbf{k}+\mathbf{q}-\mathbf{k}[\texttt{kq}]$ is not an exact reciprocal lattice vector. |
| `GATE refine_memory` | `refine_stage.refine_policy` | `device_bytes_estimate` exceeds `DEVICE_FRACTION` (85%) of device memory. |
| `GATE refine_point_count` | `refine_descent.refine_points` | Accepted iterate merged points or changed an orbit's site-symmetry multiplicity. |
| `GATE refine_not_converged` | `refine_descent.refine_points` | Reached `--refine-iterations` before `STOP_RULE` (`--refine coulomb` refuses; `--refine auto` keeps last iterate via `accept_cap=True`). |
| `GATE refine_rank_agreement` | `refine_stage.refine_selection` | Per-rank SHA-256 digests of final `res.rows` disagree across MPI processes. |
| `GATE centroid_orbit_closure` | `refine_stage.refine_selection`, `symmetry_maps` | Input or refined rows fail orbit closure under the WFN's spatial symmetry operations. |
| `GATE centroid_lattice_unported` | `file_io.centroids.refuse_lattice_rows` | Downstream consumer (bispinor GW, TD-aGW, or FFT-box-only loader) receives an off-box `# centroid lattice: M1 M2 M3` table. |

## Symmetry & invariance contracts {#symmetry}

### 1. Exact fine invariant lattice & orbit closure

Refined centroids leave the coarse FFT grid without losing exact group closure. `refine_stage.exact_translations` snaps fractional translations within `TAU_SNAP_TOL = 1e-6` to exact rationals of denominator $\le \texttt{TAU\_DENOMINATOR} = 48$, and `symmetry_maps.fine_lattice` constructs a fine integer lattice $(M_1, M_2, M_3)$ (multiple of the FFT box on every axis, checked for `int32` phase-residue safety by `common.gvec_fft_box.refuse_residue_overflow`) on which every space-group Seitz operation acts in exact integer arithmetic (`require_invariant_lattice`). `refine_stage.refine_selection` runs `symmetry_maps.verify_centroid_orbit_closure` on the refined rows under the WFN's stored operations (`GATE centroid_orbit_closure`) and gathers 32-byte SHA-256 row digests across all processes (`GATE refine_rank_agreement`) before rank 0 writes `centroids_frac_<N>.txt` with `# centroid lattice: M1 M2 M3` (`file_io.centroids.write_centroid_file`; when the lattice equals the FFT box, the header and coordinates are bit-for-bit unchanged).

### 2. IBZ $k$-reduction, TRS & $G_{\mathbf{q}}$ little-group folding in refinement

- **$q$-star reduction (`refine_stage.q_stars`):** delegates to `gw.qgrid_symmetry.resolve_qgrid_symmetry_tables` (the exact same service verdict GW uses). When certified, only one $\mathbf{q}$ per star is evaluated with its star multiplicity; otherwise all $N_q$ are evaluated.
- **IBZ $k$-reduction + TRS (`refine_objective.build_ibz_k_table`, `build_ibz_k_table_from_sym`):** maps full-BZ $\mathbf{k}$ to `nk_ibz` parents via verified spatial + optional antiunitary time-reversal operations (`trs_allowed`), SU(2) spinor rotations `D_spin`, and block-diagonal multiplet band gauges `u_blocks` (pre-screened on 2–8 degenerate multiplet bands and packed `int64` G-vector `searchsorted`, or constructed directly from `SymMaps` when `is_sym_exact=True`). Band gauges are absorbed once into sharded probe couplings (`_rotate_c_to_ibz_gauge`), parent wavefunctions/Grams unfold via separable 1-D `jnp.take` gathers + wrap phases `_ibz_phases`, and `orbit_grad=True` folds all child cotangents onto the `nk_ibz` parents before Step 6 pullback. Non-closed point sets fall back automatically to full BZ.
- **$G_{\mathbf{q}}$ little-group orbit folding (`_build_gq_tables`, `_reynolds_forward`, `_reynolds_adjoint`):** when the verified electronic symmetry group (`R_grp`, `tau_grp`, `trs_grp`, `k_perm_grp`) is closed and band-window edges are multiplet-clean, pair Grams $G_{\mathbf{q}}, G_D$ and their cotangents can be symmetrized/folded over the little group $G_{\mathbf{q}}$ via exact Reynolds projection (`_l_wrap_uniq` lattice wraps + antiunitary conjugation).

### 3. Star-wedge $q=0$ candidate sketching (`candidates.py` & `sketch_select.py`)

At $\mathbf{q}=\mathbf{0}$, for every star member $\mathbf{k} = g\bar{\mathbf{k}}$ ($g \in \mathcal{G}$), Bloch/umklapp phases and unitary spinor/bispinor rotations cancel identically in the spin-traced pair density, and orthogonal Cartesian rotations $R_{\mathrm{cart}}(\bar{g}) \in O(3)$ (with time-odd sign $(-1)^2 = +1$ under TRS) cancel identically in the stacked 3-current Gram $\sum_{i=1}^3 j^{i\dagger} j^i$:

$$G_{\mathbf{q}=0}[a, a'] \;=\; \sum_{\bar{\mathbf{k}} \in \text{star\_wedge}} \sum_{g \in \text{star}(\bar{\mathbf{k}})} w_{g\bar{\mathbf{k}}}\, \mathcal{C}_g\!\Big[ G_{\bar{\mathbf{k}}}\big[\alpha_g(a),\, \alpha_g(a')\big] \Big],$$

where $\alpha_g$ is the candidate source permutation from `symmetry_maps.centroid_source_map_and_wrap` and $\mathcal{C}_g$ is complex conjugation iff $g$ is antiunitary (`sym_idx_k >= n_sym_spatial`).

- **`candidates.candidate_star_wedge_plan` (`StarWedgeSketchPlan`):** queries `symmetry_maps.star_wedge_rows(sym)` and `star_tables_of(sym)`, locates each active parent's exact identity full-BZ row (`sym.kirr_fullids[p]`), and certifies exact candidate orbit closure under every active spatial operation.
- **`sketch_select.sketch_from_parent_faces` (`_sketch_star_kernel`):** loads, 3-D-IFFTs, and runs the two Khatri–Rao band-factor GEMMs **strictly on the `n_parents` star-wedge parents** ($r_k = N_k / N_{k,\mathrm{ir}}$ reduction in WFN I/O, 3-D FFTs, and GEMMs for both `gamma_mode='charge'` and `gamma_mode='transverse'`). Each parent's row tile is expanded over its star members via a volume-preserving `lax.all_to_all` along `CAND = ('y', 'x')` (zero $O(P)$ replication, zero collectives inside the star `lax.fori_loop`, skipped entirely when `is_identity_perm=True` such as TRS-only stars) with independent circularly symmetric 4-phase Rademacher mixing `_qpsk_rows` ($\xi \in \{\pm 1, \pm i\}$: $|\xi|^2 \equiv 1$, $\mathbb{E}[\xi] = \mathbb{E}[\xi^2] = 0$, mesh- and tile-independent), preserving $\mathbb{E}[Y^H Y] = G_{\mathbf{q}=0}$ identically (and exact to machine precision under `factors='exhaustive'`).
- **Automatic fallback:** whenever `sym is None`, `sym.parent_k_domain == "full_bz"`, `n_parents >= nk`, or `cand_idx` is not exactly orbit-closed, `candidate_star_wedge_plan` returns `None` and `build_sketch_q0_via_loadwfns` falls back automatically to `candidate_k_schedule` + `sketch_from_faces` on full-BZ rows.
