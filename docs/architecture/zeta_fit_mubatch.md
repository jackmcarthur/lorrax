# ζ fit by μ batches (route G)

`gw.isdf_fitting._fit_mubatch` runs every fresh ζ fit: the charge channel at
$n_s = 1, 2, 4$ and the three bispinor current channels $\mu_L = 1, 2, 3$ in one
shared loop. It forms $Z^{\mu_L}_q(\mu, G)$ on the ζ sphere in centroid batches,
then applies each channel's $C_q^{-1}$ one G tile at a time (contracting $V_q$
in the same pass for charge). Theory: [ISDF](../theory/isdf-zeta-vq.md). Code:
`isdf.zeta_mubatch` (`RouteGHostPipeline`, `_gather_xb_chunk_from_face`,
`ZStore`, `ZetaG`), `isdf.pair_kernels`, `isdf.cplus`, `isdf.core`, and
`gw.gflat_memory_model.plan_zeta_route_g`.

## The identity

```text
D^X_{k,ab}(μ, r) = Σ_n w^X_n ψ_{nka}(r_μ) ψ*_{nkb}(r)          X = L, R band windows (0/1 weights)
Z^γ_q(μ, r)      = Σ_k Σ_ab conj P^L_{k,ab}(μ, r) · γ_a γ_b · P^R_{k+q,π(a)π(b)}(μ, r)
                   (P^X = conj D^X after typed unfold; γ̃^{μ_L} = (π, γ) monomial; γ̃^0 = I charge)
C^γ_q(μ, ν)      = Z^γ_q(μ, r_ν),    ζ_q = (C^γ_q)⁻¹ Z^γ_q

Z_q(μ, G) = FFT_r[e^{-iq·r} Z_q(μ, r)]    on the ζ sphere |q+G|² ≤ zeta_cutoff
ζ_q(μ, G) = C_q⁻¹ Z_q(μ, G),              V_q = conj(ζ_q) diag(v_q) ζ_qᵀ
```

Because $C_q^{-1}$ acts only on the centroid index, it commutes with $r \to G$:
the fit never forms $\zeta(r)$ or a full FFT box of $\zeta$. Asymmetric L/R
windows apply the completion $Z_q \leftarrow Z_q + \overline{Z_{-q}}$ in $r$
space before q selection (for currents, per Cartesian pair $(\alpha^i,\alpha^j)$
before channel weights combine them).

## One μ batch & 3-tier `ψ(G)` streaming

`conj ψ(G)` of the $n_p$ raw parents $\bar k$ is sharded on G slots
`P(None, None, None, ('x','y'))` ($N'_G = N_{G\psi}/P$ slots/rank) from the
single `common.psi_G_store.load_parent_psi_G` read (`SphereBoxPlan` + GPU
`_conj_donate_program`), governed by **3-tier `plan_zeta_route_g`**:

- **Tier 1 (`source='resident'`):** `conj ψ(G)` stays on GPU HBM.
- **Tier 2 (`source='host'`, GPU only):** `conj ψ(G)` stays in host RAM and
  streams in double-buffered `128 MiB` band chunks through persistent 1-thread
  **`RouteGHostPipeline`** (`MADV_HUGEPAGE`, single static-shape step kernel,
  clean teardown on exit/exception), unlocking `0.70·avail` batch widening with
  `b_host_staged=True`.
- **Tier 3 (`source='host_passes'` GPU / `'device_passes'` CPU):** `Z-before-B`
  (`n_r_passes = 1` when full `ψ(G)` fits before `B` is built, else disjoint
  right-window passes).

A batch has $b = P \cdot c$ slots; rank $p$ owns $c$ slots holding whole orbits:

```text
   per chunk of n_pc raw parents, into the owner's D̃ (steps 1-3):
1  X_B = ψ_{n k̄ s}(r_μ)      gathered directly from resident psi_nmu_parent via
                              _gather_xb_chunk_from_face (zero G-slot direct-DFT / ordered_psum!)
2  D̃^X_k̄(a, μ, b, G)         Σ_n w^X_n X_{n k̄ a}(r_μ) conj c_{n k̄ b}(G): batched GEMM
                              per side on the rank's G slice (isdf.pair_kernels)
3  all-to-all                 G split → μ owner, [L | R] rows owner-major
   on the owner (c centroids, every G; steps 4–5 stream c_out ≤ c rows and plane blocks):
4  typed unfold k̄ → k        D̃_k = (U_k⊗Ū_k) T_k[D̃_k̄(perm μ, pslot G) e^{2πi L·k̄} conj(phase)];
                              hoisted cyl_k unfold + axis DFT onto block planes
5  per group of n_pg planes   2D FFT → D(k, μ, r_plane); per channel k-convolution (mode 6)
                              with γ̃^{μ_L} & fused LRX_CONJ_CLOSE → Z_q(μ, r_plane); LR+RL,
                              q selection, e^{-iq·r}, forward 2D FFT, ζ-sphere cylinder matmul
6  ζ-sphere slots             rows Z^{μ_L}_q(μ_B, G) → channel ZStore (host or ZDiskSpill)
```

Steps 1–4 are shared across the three current channels. Step 1 reuses the
already-sampled `psi_nmu_parent` face directly (`_gather_xb_chunk_from_face`
using `SphereBoxPlan` centroid layout, eliminating the former G-slot direct-DFT
phase GEMMs and `ordered_psum` collectives). Every FFT, typed unfold
(`typed_child_G_tables`, exact Fourier image of $C_q$'s $r$-space transport),
and mode-6 k-convolution ([kconv](kconv.md#modes)) runs locally on the μ owner.
Because owners hold whole orbits ($c_{\rm orb} \le 48$), $b \ge P\cdot c_{\rm orb}$,
and `route_g_plane_chunk` streams $c_{\rm out} \le c$ rows and $n_{\rm blk}$
plane blocks within the budget.

**Cost per batch and rank** ($n_b$ fit bands, $n_\perp = N_r/n_a$ points/plane,
$n_{\rm col}\times n_s$ ψ cylinder):

| step | arithmetic | traffic |
|---|---|---|
| `X_B` face gather | zero DFT MACs | face slice/gather of $n_{pc} n_b n_s b \cdot 16$ B |
| pair GEMM | $2\,n_p\,n_s^2\,b\,n_b\,N'_G$ MACs | none |
| all-to-all | none | $2\,n_p\,n_s^2\,b\,N'_G\cdot 16$ B |
| axis DFT + plane FFTs (owner) | $N_k n_s^2\cdot 2c\cdot n_{\rm col} n_s n_a$ MACs + $(2N_k n_s^2 + Q)c n_a$ 2D FFTs | none |
| k-convolution (owner) | $O(c\,N_r\,n_s^2\,N_k\log N_k)$ | none |

## Z store (`ZStore` & `ZDiskSpill`)

`ZStore` holds $Z_q(\mu, G)$ as μ-owned rows in $n_{Gt}$ G-tiles and never
lives on the device:
- **Host:** pageable NumPy block `(n_Gt, Q, n_batch, c, G_tile)` per local
  device (`Q·n_batch·c·n_Gt·G_tile·16` B/rank) when fitting `0.8·MemAvailable`
  per process (cgroup-aware, refreshed after WFN load & compile, guarded by
  `COMMIT_STATE=1` / clean teardown).
- **Disk (`ZDiskSpill` on `RankLocalScratchFile`):** batch-leading contiguous
  rank-local POSIX scratch (`src/file_io/_rank_local_scratch.py`,
  `unlink_on_open=True`, `POSIX_FADV_DONTNEED`, `<= 256 MiB` bounded staging,
  deadlock-immune `agree_io_error`, `0` orphan files). During finalize,
  `SlabIO.open_prefetch` / double-buffered reads overlap tile `t+1` with tile `t`
  contraction.

## The solve seam

$C_q^{-1}$ is applied per channel on every G tile (`zeta_mubatch._logical_solve`):
- **Charge:** $C_q$ is PSD; $B = V_{\rm keep}\Lambda_{\rm keep}^{-1/2}$
  ($B B^\dagger = C^+$, $\lambda > \texttt{zeta\_rcond}\cdot\lambda_{\max}$,
  pad modes excluded via `pad_mask`/`n_logical` in `isdf.cplus.factor_from_eigh`,
  [factor and back-solve](zeta_fit_face_psi_cct.md#factor-and-back-solve)).
- **Currents:** each selected vertex has uniform phase ($s = +1$ for
  $\alpha^1, \alpha^3, \alpha^\pm$; $s = -1$ for $\alpha^2$; mixed phases refuse
  via `GATE current_vertex_phase`), so $C_q^\mu$ is semidefinite and Route G
  applies sign-aware ridged whole-tile local LU of $C + \delta I$
  ($\delta = 10^{-12}\operatorname{sign}(\operatorname{Re}\operatorname{tr}C)|\operatorname{tr}C|/\mu$,
  certified by $\kappa_{\rm lb}$) at the logical extent.

## Finalize: ζ, V_q and the head columns

`ZetaG` pairs `(ZStore, factor)` and streams G tiles once in `ZetaG.contract_v`
(or `ZetaG.write_file` for ζ-only):

- **3-GEMM ζ-first path (default when `write_zeta_file=True` or below 2-GEMM crossover):**
  per G tile, $\zeta_t = C^{-1} Z_t$ on the face (charge) or q-owner (currents),
  accumulating $V \mathrel{+}= \overline{\zeta_t}\operatorname{diag}(v_q)\zeta_t^{\mathsf T}$
  via distributed face GEMMs (`conj(ζ_L) diag(v) ζ_R^T`, keeping both axes
  distributed), capturing head-shell slots (`v_q_g_flat._head_shell`), and
  streaming `zeta_q.h5` (with `COMMIT_STATE=1` abort guard and `zeta_is_done`
  stamped last).
- **1-$q$ 2-GEMM algebraic path (`ZetaG._contract_v_face_1q_host`):** when
  `write_zeta_file=False` AND `N_G > 4.0·N_μ` AND `3.5·M <= 0.85·eff_room_1q`
  (plus compile-amortization floor), forms $M_q = \sum_t Z_t \operatorname{diag}(v_q) Z_t^\dagger$
  across G tiles and evaluates the exact algebraic 2-GEMM product
  $V_q = \overline{B_q M_q B_q^\dagger}$ in `<= 3.5·M` GPU HBM (`T = B @ M`,
  `V = conj(T @ B^H)`), running GPU pre-D2H stats & fixed-$q$ real projection
  (`_valid_vq_gpu_stats`) before streaming 1-$q$ slabs to `QHostSpill` or
  `SlabIO` (`early_alloc=True`, `async_contig=True`, `expected_bytes=`).
- Scalar init passes `consume_fit_factor=True` (`ZetaG.release_fit_factor`) to
  drop factor references before full-q unfold while retaining the head shell.

| consumer | reads | source |
|---|---|---|
| scalar charge `V_q` (`v_q_g_flat`) | all of ζ, once | `ZetaG.contract_v` (or 1-$q$ 2-GEMM host/disk) |
| `g0`, IBZ one-leg unfold, head channel | selected G slots | `ZetaG.head_columns(sel)` shell |
| restart/reuse, BSE, four-current `V_q` | `zeta_q.h5`, `zeta_q_mu{1,2,3}.h5` | `ZetaG.write_file` (`write_restart_tensors` or `bispinor`) |

## Memory per rank and the planner

`plan_zeta_route_g` sizes the tier, batch, and G tile from the run budget
([memory model](memory-model.md#budget)) and parent/plane widths from
`TILE_BYTES` (`n_vertex = 3` scales per-channel terms for currents):

| object | bytes per rank | live |
|---|---|---|
| `conj ψ(G)` slice | $n_p n_b n_s N'_G \cdot 16$ | Tier 1 GPU; Tier 2/3 host (`2×128 MiB` GPU ring) |
| centroid faces (`1× psi_parent` charge), $C$/$B$ factor | $M_{\rm face}$; `0` on GPU when `b_host_staged=True`, else $Q\mu^2\cdot 16/P$ or $\lceil Q/P\rceil\mu^2\cdot 16$ | whole fit |
| sphere tables & current + lookahead Z rows | $(12 N_k N'_G + 4 N_k n_{\rm col} n_s + 8 Q N_G) + 2 Q c N_G \cdot 16$ | whole fit / every stage |
| owner pair projectors $\tilde D$ + parent chunk | $2 n_p n_s^2 b N'_G \cdot 16$ + chunk `X_B`/all-to-all | stage 1–2 |
| D cylinder (1 plane block) + plane group + kconv + ζ acc | $N_k(n'_a/n_{\rm blk})n_s^2 2c_{\rm out} n_{\rm col}\cdot 16 + (13 N_k + 3 Q)c_{\rm out} n_{pg} n_\perp\cdot 16 + Q c_{\rm out} n_{zc} n_{za}\cdot 16$ | stages 2–3 |

Planner sequence:
1. **3-tier `ψ(G)` & `b_host_staged` cascade:** tries Tier 1 (`resident`),
   then Tier 2 (`host` via `RouteGHostPipeline`, promoting to Tier 3 if keeping
   `B` on GPU would increase H2D/batches), then Tier 3 (`host_passes` GPU /
   `device_passes` CPU `Z-before-B`, `n_r_passes = 1` when full `ψ(G)` fits
   before `B`).
2. **Whole-orbit batching (`best_owner_orbit_batches`):** picks $b \ge P\cdot c_{\rm orb}$
   and balanced plane groups `n_pg` / chunks `c_out` / plane blocks `n_blk`
   (`route_g_plane_chunk`), scoring LPT partitions without materializing tables
   for losing widths.
3. **G tile & compiled check:** sizes `G_tile` (1-$q$ formula when `will_1q_v=True`,
   capped `<= 256 MiB/rank` on disk), then compiles and checks the batch
   executable against agreed unbucketed room (`agreed_chunk`, stepping `n_blk`
   if needed; [memory model](memory-model.md#the-compiled-check)).

The receipt prints every term in `G_tile` units against the `4·G_tile` target.

## Refusals and pads

| message | condition | fix |
|---|---|---|
| warning: `memory over budget at zeta mu-batch (...)` | even Tier-3 smallest split (`P·c_orb`, 1 row, 1 plane group/block) exceeds budget | more ranks or device memory |
| warning: `memory over budget at zeta route-G mu batch (chunk ..., compiled)` | compiled widest-orbit batch exceeds agreed room | as above |
| `GATE zeta-mubatch-shell` | head consumer reads a ζ slot omitted from `_head_shell` | add slot to `_head_shell` |
| `GATE current_vertex_phase` | current basis row mixes vertex phases | use pure-phase Cartesian/circular basis |
| `_fit_mubatch` / `typed_child_G_tables` | non-C-order k grid or child G outside parent sphere | regenerate C-order WFN |

`runtime.padding` owns all pads (`PaddedAxis` receipts for stored $q$, G tiles,
ψ G slots, plane groups, and fit bands; [padding](padding.md)). Pad $q$/G slots
carry $v = 0, \texttt{ngk} = 0$, and pad batch slots use `-1` in
`OwnerOrbitBatches.mu` with zero Z rows.
