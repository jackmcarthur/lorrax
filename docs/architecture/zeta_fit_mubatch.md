# ζ fit by μ batches (route G) and raw-parent $C_q$

`gw.gw_init.fit_zeta` runs `gw.isdf_fitting.fit_zeta_to_h5` → `_fit_mubatch` for charge ($n_s = 1, 2, 4$) and bispinor currents ($\mu_L = 1, 2, 3$) on packed raw-parent faces (`CentroidKUnfoldPlan`; no full-k fallback). Theory: [ISDF](../theory/isdf-zeta-vq.md). Owners: `isdf.{zeta_mubatch,route_g,pair_kernels,cplus,core}`, `gw.gflat_memory_model.plan_zeta_route_g`.

## Identity, `1× psi_parent`, and normal equations {#normal-equations}

```text
D^X_{k,ab}(μ, r) = Σ_n w^X_n ψ_{nka}(r_μ) ψ*_{nkb}(r)            X = L, R (0/1 band weights)
Z^γ_q(μ, r)      = Σ_k Σ_ab conj P^L_{k,ab}(μ, r) · γ̃ · P^R_{k+q}(μ, r)   (P^X = conj D^X)
C^γ_q(μ, ν)      = Z^γ_q(μ, r_ν),   ζ_q(μ, G) = (C^γ_q)⁻¹ Z_q(μ, G),   V_q = conj(ζ_q) diag(v_q) ζ_qᵀ
```

Because $C_q^{-1}$ acts only on $\mu$, it commutes with $r \to G$ (never forming
$\zeta(r)$ or a full FFT box of $\zeta$). GW's face carrier (`1× psi_parent` on
square non-bispinor meshes; `(psi_mun, psi_nmu)` on bispinor/non-square) is
owned by [memory model](memory-model.md#the-green-side-stages).
`isdf.core.c_q_from_psi_sm` builds $C_q$ via 4-D `panel_matmul` + Mode-1
`make_fused_conv_kparent` (`dirac_halves` loops 4-spinor halves sequentially)
over bounded orbit-closed column tiles streaming to `QHostSpill`/`QDiskSpill`
when `b_host_staged=True`.

- **LR+RL completion & q selection:** asymmetric L/R windows add $\overline{C_{-q}}$
  / $\overline{Z_{-q}}$ (`symmetry_maps.q_negation_index`; per Cartesian pair
  for currents). Orbit-closed sets store IBZ $q$ rows; non-closed charge sets
  store full $q$ (currents refuse).
- **Pad exclusion:** runtime centroid axes use orbit-packed `PackedCentroidBasis`
  ([padding](padding.md#orbit-packed-runtime-centroids); files unpack to
  canonical logical order at I/O). Charge passes `pad_mask`/`n_logical` into
  `isdf.cplus._pad_eigenmode_exclude`, excluding padded modes by eigenvector
  pad-subspace weight $\sum_{i \in \mathrm{pad}} |V_{i,j}|^2$ — **never** by
  eigenvalue cutoff (preventing confusion between tiny negative physical
  roundoff modes and zero pad modes). Currents solve at logical extent
  (`runtime.padding.solve_at_logical`).

## One μ batch, 3-tier `ψ(G)` streaming, and `ZStore`

`conj ψ(G)` (`P(None,None,None,('x','y'))`, loaded via `load_parent_psi_G`)
streams under 3-tier `plan_zeta_route_g`: **Tier 1** (`resident` GPU), **Tier 2**
(`host` via double-buffered `RouteGHostPipeline` — `128 MiB` default, scaling `<= 256 MiB` with `room_bytes`, with `MADV_HUGEPAGE`),
or **Tier 3** (`host_passes`/`device_passes` via `_Tier3ChannelRunner` streaming
WFN directly from disk in band passes). When parent $\psi(G)$ plus CCT/factor
and faces would crowd the run budget, `gw.gw_init.should_spill_parent_psi_during_cct`
spills `parent_psi.psi_G` to host across `CCT + factor`.

Each whole-orbit batch ($b = P c$, `best_owner_orbit_batches`, `route_g_plane_chunk`)
executes: (1) `X_B` sliced from `psi_nmu_parent` via `_gather_xb_chunk_from_face`
(zero G-slot DFT); (2) pair GEMM $\tilde D^X$ on local G slice; (3) `all_to_all`
G-split → μ-owner (`_x_local_orbit_layout` guarantees 100% `x`-local face reads);
(4) local typed unfold `typed_child_G_tables` + axis DFT; (5) plane-block 2-D
FFTs + Mode-6 k-convolution ([kconv](kconv.md#modes)) + LR+RL + forward 2-D FFT
onto ζ-sphere slots; (6) store into **`ZStore`** (never on GPU):
- **Host:** `(n_Gt, Q, n_batch, c, G_tile)` per rank.
- **Disk (`ZDiskSpill`):** Layout-C `(n_batch, Q, n_Gt, c, g_tile)` on
  `RankLocalScratchFile` (`unlink_on_open=True`, `DONTNEED`, `agree_io_error`),
  coalescing small sub-8 MiB atoms via `_resolve_zspill_coalesce_bytes` and
  keeping `Q < P` reads strictly $O(1/P)$ via `_read_layout == 'face'`.

## The solve seam {#the-solve-seam}

### Factor and back-solve {#factor-and-back-solve}

- **Charge (`isdf.core._factor_c_q_face`):** checked `distrib_la` `eigh` retains
  $\lambda > \texttt{zeta\_rcond}\cdot\lambda_{\max}$ (`1e-8`), forming
  $B = V_{\rm keep}\Lambda_{\rm keep}^{-1/2}$ ($B B^\dagger = C^+$).
  `isdf.cplus._close_the_cut` never splits a degenerate $C_q$ multiplet across
  `rcond`, and `_certify_the_cut` hard-gates amplification at
  **`KAPPA_CERTIFIED_GRAM = 1e8`** and discarded weight $\le 10^{-3}$
  ([rank-truncation policy](rank_truncation_policy.md)). Under
  `b_host_staged=True` (`should_stage_charge_cct_host`, shared with AOT), 1-$q$
  streaming runs donated cuSOLVERMp `eigh` (`4M + ctx` CUDA / `6M + ctx` ROCm,
  with `vacate_psi_faces_for_class2` if tight) reusing `QHostSpill`/`QDiskSpill`
  slots; resident fits stay on `P(None,'x','y')`.
- **Currents:** uniform vertex phase (`GATE current_vertex_phase` on mixed
  phases) permits sign-aware ridged whole-tile local LU of $C + \delta I$
  ($\delta = 10^{-12}\operatorname{sign}(\operatorname{Re}\operatorname{tr}C)|\operatorname{tr}C|/\mu$,
  refusing $\kappa_{\rm lb} > 10^{12}$) on $q$-owners at logical extent.

## Finalize: ζ, $V_q$, and the head columns {#finalize-v_q-and-the-head-columns}

`ZetaG` streams G tiles once in `ZetaG.contract_v` (or `ZetaG.write_file` for
`zeta_q*.h5`, stamping `zeta_is_done` last):
- **3-GEMM ζ-first path (`_face_step_kernel`):** computes $\zeta_t = C^{-1} Z_t$
  per G tile on face (charge) or $q$-owner (currents), accumulates
  $V_q \mathrel{+}= \overline{\zeta_t}\operatorname{diag}(v_q)\zeta_t^{\mathsf T}$
  (or streams `v_q_g_flat._make_q_tile_kernel` SUMMA G-panels), captures
  `_head_shell` for `ZetaG.head_columns(sel)`, and streams `zeta_q.h5`.
- **2-GEMM algebraic path (`ZetaG._contract_v_face` / `_contract_v_face_1q_host`):**
  gated strictly by **`ZetaG._use_2gemm_face`** ($P$-aware $N_G/\mu_{\rm pad}$
  crossover requiring `with_v=True`, `need_zt=False`, `rank_truncate`, square
  mesh) and **`_allow_2gemm_for_branch`** / `_allow_2gemm_1q_headroom` (shared
  identically by `precompile_contract_v_ahead` and execution; 1-$q$ spill gated
  by `_should_use_1q_host_v`). Forms $Y_t = Z_t^\dagger B_q$,
  $M_q = \sum_t Y_t^\dagger\operatorname{diag}(v_q)Y_t = B_q^\dagger\!\left(\sum_t Z_t\operatorname{diag}(v_q)Z_t^\dagger\right)B_q$,
  and $V_q = \overline{B_q M_q B_q^\dagger}$, streaming 1-$q$ slabs to
  `QHostSpill` or `SlabIO`. Scalar init sets `consume_fit_factor=True` to drop
  $B$ before unfold while keeping `_head_shell`.
- **ζ kept in host memory (`ZetaG.holds_zeta`):** a pass that has to leave ζ
  behind (a ζ file is wanted, or HL-PPM or the band tail of W read ζ after V)
  puts each solved tile over the Z tile it came from (`isdf.zstore.TileSink`),
  so no second copy of that size exists, and drops $B$. `zeta_q.h5` is written
  from there behind the later stages (`SlabIO.open_row_stream`) and
  authenticated by `ZetaG.finish_file`; later reads copy rows
  (`ZetaG.read_1q`, whole or in parts). The copy stays only beside a quarter of
  the node's memory (`gw_init_vcoul._zeta_copy_may_stay`), else the file is
  finished at once and read instead. A reused file is read into such a store
  first (`ZetaG.from_file`), on any mesh. A store on scratch disk writes its
  file inside the pass, which then waits for it.
- **Real arithmetic (one q of real functions):** where $C$ is real to rounding
  (`isdf.core._real_c_q`) its eigenproblem and $B$ are real, and $B(B^{\mathsf T}Z)$
  takes the parts of $Z$ as real columns. If also
  $Z(-\mathbf G)=\overline{Z(\mathbf G)}$ on a closed G list with $v$ even
  (`ZetaG._sums_real`, tested on the stored rows before the pass), then
  $V=\sum_{\mathbf G}h_\mu v h_\nu$ with $h=\operatorname{Re}\zeta+\operatorname{Im}\zeta$,
  since the cross terms are odd in $\mathbf G$: 10 instead of 24 $\mu^2N_G$ flops.
  Host stores only.

## Memory per rank and the planner {#memory-per-rank-and-the-planner}

`plan_zeta_route_g` sizes tier (`resident` → `host` → `host_passes`/`device_passes`),
whole-orbit batch width (`best_owner_orbit_batches`), plane blocks (`n_pg`,
`c_out`, `n_blk`), and `G_tile` against the run budget ([memory model](memory-model.md#budget)):
per rank, `conj ψ(G)` is $16 n_p n_b n_s N'_G$ (Tier 1 GPU; Tier 2/3 host with
$2 \times (128\text{–}256)$ MiB GPU ring), $C/B$ is `0` on GPU when `b_host_staged=True` else
$16 Q\mu^2/P$, and owner pair/plane scratch scales linearly in $c_{\rm out} n_{pg}$
and $n_{\rm blk}^{-1}$. The compiled batch executable is admitted against agreed
room (`agreed_chunk`, stepping `n_blk` up via `runtime.aot_memory.step_up`;
[the compiled check](memory-model.md#the-compiled-check)).

## Unreduced admission for nonclosed centroid sets {#unreduced-admission-for-nonclosed-centroid-sets}

If a centroid set is not orbit-closed, GW warns and switches to `SymMaps.trivial_view()` (`parent_k_domain="full_bz"`, identity k-actions, all $q$ rows) without modifying the WFN's physical symmetry ([decisions](decisions.md)).

## Refusals and pads {#refusals-and-pads}

`runtime.padding` owns all pads (`PaddedAxis` receipts for stored $q$, G tiles, ψ G slots, plane groups, fit bands; [padding](padding.md)). Pad $q$/G slots carry $v = 0, \texttt{ngk} = 0$; pad batch slots use `-1` with zero Z rows. Refusals: `GATE zeta-mubatch-shell` (missing `_head_shell` slot), `GATE current_vertex_phase` (mixed current phases), non-C-order k-grid / child G outside parent sphere in `typed_child_G_tables`, and over-budget warnings when Tier-3 minimal splits exceed room.
