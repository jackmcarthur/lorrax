# Downfold utility

`gw.downfold_cli` Compresses a finished GW restart bundle onto a compact BSE-window centroid basis while preserving `W0_lr` for fine-grid `srlr` BSE.
{: .page-summary }

<div class="workflow-map" data-driver="downfold" data-page="files"></div>

A GW calculation needs a large ISDF basis ($N_{\mu_L}$ points) to resolve deep valence bands and hundreds or thousands of empty states, whereas the BSE acts only on a narrow band window around the gap. For small and medium unit cells you do not need to downfold at all, and the BSE runs directly on the GW bundle. On large supercells, however, `gw.downfold_cli` (`lorrax-downfold`) projects $V_\bq(\mu,\nu)$, static $W_\bq(\mu,\nu;0)$, the long-range `W0_lr` channels, and the $\bq \to 0$ head wings onto a compact BSE-window basis ($N_{\mu_S}$ points), shrinking interaction memory by $(N_{\mu_L}/N_{\mu_S})^2$ and staging a ready-to-run `<output>/lorrax.toml` (or `<output>/bse.in` for legacy INI parents) with absolute paths and clamped coarse BSE band counts. Both [`bse.bse_jax`](../drivers/bse/index.md) (including fine-grid `kgrid_fine` `srlr`) and [`bse.exciton_bands`](../drivers/exciton-bands/index.md) read the compressed bundle with no extra flags, even when the parent GW ran with `[gw] write_zeta_file = false`.
{: .lead }

<div class="glance" markdown>

Invoke
:   `python -m gw.downfold_cli -i lorrax.toml [--report-file downfold.out]` (or `lorrax-downfold`)

Reads
:   `[downfold]` in `lorrax.toml` (or standalone `[downfold]` INI), `<source>/tmp/isdf_tensors_<N_μ>.h5`, parent deck, `WFN.h5`, optional `centroids_file_small`, `w0_lr_file`, `<source>/tmp/zeta_q.h5`

Writes
:   `<output>/tmp/isdf_tensors_<N_σ>.h5`, `tmp/centroids_frac_<N_σ>_downfold.txt`, `<output>/lorrax.toml` (or `bse.in` for INI parents), `<output>/downfold.out`, optional `tmp/zeta_q.h5`

Modes
:   `auto` (default: chooses `overlap` on DFT parents and `cur` on QP-rotated QSGW parents) · `overlap` (fresh orbit-closed BSE-window centroids for DFT parents) · `cur` (orbit-closed parent subset; required for QP-rotated QSGW parents)

Sizing
:   `n_centroids = "auto"` (count rule at `tolerance_mev = 1.0` in `overlap`; rank ceiling in `cur`) · `<int>` · `"<N>x"` · or omitted with `centroids_file_small`

</div>

## How it works {: #what }

<figure class="flowchart" markdown>
[![Downfolding V and W to fewer centroids](../assets/figures/d1.png)](../assets/figures/d1.png)
<figcaption markdown="span"><strong>Fig. D1.</strong> Streaming one irreducible $\bq \in Q_{\mathrm{ibz}}$ at a time, downfolding forms the retained-window pair-density Grams $S_{SS}(\bq)$ and $S_{SL}(\bq)$ from the parent wavefunctions, builds the rank-truncated overlap transfer $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ at `downfold_rcond = 1e-8`, and projects $V$, $W(0)$, `W0_lr`, $g_0$, covariant head wings, and optional $\zeta$ onto the compact orbit-closed basis.</figcaption>
</figure>

<div class="stages" markdown>

1. **Inspect parent and load BSE window**
   Reads the parent bundle header on rank 0, prints a preflight memory plan, verifies crystal symmetry against `WFN.h5`, and performs an exact retained-window band read (`single_face=True`, keeping a single `1x` `psi_parent` copy on non-bispinor square meshes) without unfolding to the full Brillouin zone.
2. **Build the compact orbit-closed basis**
   Under the default `mode = "auto"`, LORRAX inspects the parent bundle's `qp_state_source` header and picks `overlap` for DFT parents or `cur` for QP-rotated QSGW parents. In `overlap` mode, LORRAX either reads `centroids_file_small` or generates fresh orbit-closed centroids tailored to the BSE window and evaluates the wavefunctions directly on them from `WFN.h5`, avoiding the large $N_{\mu_L} \times N_{\mu_L}$ Gram matrix $S_{LL}$. Under `cur` mode, it selects an orbit-closed subset of the parent centroids by pivoted Cholesky on $S_{LL}(\bq = 0)$.
3. **Stream 1-$\bq$ ($N_q^0$) $Q_{\mathrm{ibz}}$ transfer and projection**
   Streams one stored irreducible momentum $\bq \in Q_{\mathrm{ibz}}$ at a time with bounded $\le 256\text{ MiB/rank}$ strips (and gated disk `QDiskSpill` when hoisted Grams exceed host RAM headroom), forms the rectangular pair-density Grams $S_{SS}(\bq)$ and $S_{SL}(\bq)$ on the retained window, and solves $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ with relative eigenvalue cutoff `downfold_rcond` (`1e-8`). It then projects every static interaction onto the small basis: $V_S = T_\bq V_L T_\bq^\dagger$, $W_S = T_\bq W_L T_\bq^\dagger$ (plus `_nohead` twins), dressed long-range channels $\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$ for fine-grid `srlr`, the head vector $g_{0,S} = \bar{T}_0 g_{0,L}$, optional `zeta_q.h5`, and covariant head wings $L_S = L_L T_0^+$ and $R_S = (T_0^+)^\dagger R_L$, where the right pseudo-inverse $T_0^+ = T_0^\dagger(T_0 T_0^\dagger)^+$ preserves the Schur fold $L_S W_S R_S = L_L W_L R_L$.
4. **Verify, commit, and stage child deck**
   Runs pre-commit finiteness, Hermiticity, $\bq = 0$ head-wing Schur-fold, and $\zeta(\bq = 0, \bG = 0)$–$g_0$ parity gates, then publishes the self-contained child bundle `tmp/isdf_tensors_<N_σ>.h5` (with native child $Q_{\mathrm{ibz}}$ unfold tables) and `tmp/centroids_frac_<N_σ>_downfold.txt` via atomic `rank0_transaction` staging with `COMMIT_STATE` verification. Finally, it stages a ready-to-run `<output_restart>/lorrax.toml` for TOML parents (or `bse.in` for legacy INI parents) with absolute paths and coarse BSE band counts clamped to the retained window.

</div>

The overlap transfer minimizes $\lVert \mathcal{W}_S - \mathcal{W}_L \rVert_F$ over pair densities $\rho_{mn} = \psi^*_{m\bk}\psi_{n,\bk+\bq}$ inside the retained window—where $\mathcal{W}_S = (X^S)^\dagger W_S X^S$ and $\mathcal{W}_L = (X^L)^\dagger W_L X^L$—while keeping $\psi_{n\bk}(\br_\sigma)$ separable in real space. Turning on `report_residual = true` also evaluates the exact Pythagorean window residual at each $\bq$:

$$
\epsilon_W(\bq) = \left(1 - \frac{\lVert \mathcal{W}_S(\bq)\rVert_F^2}{\lVert \mathcal{W}_L(\bq)\rVert_F^2}\right)^{1/2}.
$$

Whenever you downfold a new material, validate the compressed bundle against the parent on a quick coarse-grid (or small fine-grid) BSE with identical band counts and confirm that the lowest exciton energies $\Omega_S$ agree within **1–2 meV**. The end of `downfold.out` prints the exact parent and child commands for that check.

## Running {: #run }

Add a `[downfold]` table to the same `lorrax.toml` used for GW and BSE. It automatically inherits `nval` and `ncond` from `[bse]`, `parent_input_file` from the same `lorrax.toml`, and `source_restart = "."`:

```toml
[downfold]
output_restart = "bse_small"    # required
mode           = "auto"         # default: "overlap" on DFT parents, "cur" on QSGW parents
n_centroids    = "auto"         # count rule at tolerance_mev (default 1.0 meV)
tolerance_mev  = 1.0
```

=== "Local"
    ```bash
    lorrax-downfold -i lorrax.toml
    cd bse_small && lorrax-bse -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    srun --kill-on-bad-exit=1 -N 1 -n 4 -c 16 --cpu-bind=threads --threads-per-core=1 \
      --gpus-per-node=4 lorrax-run \
      python -u -m gw.downfold_cli -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    # Launch -m gw.downfold_cli -i lorrax.toml in your Frontera batch script (see Installation)
    sbatch downfold.sbatch
    ```

Standalone legacy `[downfold]` INI files remain supported (in that format both `source_restart` and `output_restart` are required). Run `python -m gw.downfold_cli --print-schema` to list every accepted key and its default without starting JAX.

## Choosing the compressed basis size {: #mu-small }

- **Automatic sizing (`mode = "overlap"`, `n_centroids = "auto"`, `tolerance_mev = 1.0`).** This is the recommended starting point for DFT parents. LORRAX estimates the BSE-window centroid count from the same local phase-space count rule described on [Centroid selection](../theory/centroid-selection.md#cs-count), omitting deep semicore states. Because downfolding streams one $\bq$ face at a time, large supercells compress comfortably: for example, an 8 × 8 MoS₂ supercell shrinks from $\mu_L = 45{,}120$ to $\mu_S = 6{,}144$ within 4–8 GB per GPU on 16 GPUs.
- **QP-rotated QSGW parents (`mode = "cur"`).** Pass `mode = "cur"` together with an explicit integer `n_centroids`. Overlap mode cannot be used on QP-rotated bundles because `WFN.h5` contains DFT orbitals rather than the rotated quasiparticle orbitals.
- **Manual sizing.** You can fix the basis size directly with an integer such as `n_centroids = 2048`, a window-size multiplier like `"16x"` in `overlap` mode, or a precomputed orbit-closed `centroids_file_small`.
- **Works with `[gw] write_zeta_file = false`.** Current GW runs embed `W0_lr_bare` inside `isdf_tensors_<N>.h5` even when `[gw] write_zeta_file = false`, so `W0_lr` is built and downfolded automatically without needing `tmp/zeta_q.h5`, and fine-grid `srlr` works right out of the box. Older parent bundles that predate `W0_lr` require an explicit `w0_lr_file` sidecar or a fresh GW bundle before running fine-grid `srlr`.

Compressed child bundles are intended strictly for retained-window BSE and exciton-band calculations, since frequency-dependent pole models for $\Sigma$ do not downfold linearly.

## Options {: #keywords }

Unknown keys in `[downfold]` stop with an error (for example, use `output_restart` rather than `output_dir`).

| Key (TOML / INI) | Default | Meaning |
|---|---|---|
| `output_restart` | **required** | Target directory for the child bundle, child centroids, staged `lorrax.toml` (or `bse.in`), and `downfold.out`. Must differ from `source_restart`. |
| `source_restart` | `"."` (TOML) / required (INI) | Parent GW run directory (with a unique `tmp/isdf_tensors_*.h5`) or a direct `.h5` path. |
| `parent_input_file` | auto | Parent GW deck used for `WFN.h5`, symmetry checks, band inheritance, and staging `<output_restart>/lorrax.toml` (or `bse.in`). |
| `parent_centroids_file`, `centroids_file_small` | auto / empty | Optional parent centroid override, or a precomputed orbit-closed child centroid table (`overlap` mode). |
| `w0_lr_file` | empty | Optional `W0_lr` HDF5 sidecar for legacy parent bundles that predate `W0_lr`. |
| `nval`, `ncond` (`bse_val_bands`, `bse_cond_bands`) | inherited from `[bse]` | Preferred VBM-centered BSE window $[n_{\mathrm{occ}} - N_v, n_{\mathrm{occ}} + N_c)$. |
| `band_range` / `band_range_left`, `band_range_right` | empty | Alternative 0-based half-open absolute band slice `lo:hi` (do not combine with `nval`/`ncond`). |
| `n_centroids` (`mu_small`) | `"auto"` (`overlap`) / required (`cur`) | Target $N_{\mu_S}$: `"auto"`, positive integer, `"<N>x"` (`overlap` only), or omitted with `centroids_file_small`. |
| `tolerance_mev` (`downfold_tolerance_mev`), `tolerance_ev` | `1.0` meV | Target accuracy in $[1.0, 10.0]$ meV for `overlap` auto-sizing (`tolerance_ev` multiplies by 1000). |
| `mode`, `plan` | `"auto"`, `"auto"` | `mode`: `"auto"` (picks `"overlap"` on DFT parents and `"cur"` on QP-rotated QSGW parents), `"overlap"`, or `"cur"`; `plan`: `"auto"` or `"distributed"` (`"local"` and `linalg` are retired; dense linear algebra routes automatically). |
| `downfold_rcond`, `downfold_select_tol` | `1e-8`, $\sqrt{\varepsilon}$ | Relative eigenvalue cutoff on $S_{SS}(\bq)$ and pivoted-Cholesky stopping tolerance (`cur`), both in $(0, 1)$. |
| `report_residual`, `residual_refuse_above` | `false`, empty | Evaluate $\epsilon_W(\bq)$ for $W(0)$ and $V$; abort before publishing if the worst $\epsilon_W$ exceeds the threshold. |
| `memory_per_device_gb`, `write_bse_deck`, `verbose` | `0.0` (auto), `true`, inherited (`false`) | Optional per-device memory limit (GB), whether to stage `<output_restart>/lorrax.toml` (or `bse.in`), and verbose diagnostics (inherits `[system] verbose`). |

Command-line flags are `-i` or `--input` (required unless `--print-schema` is passed), `--report-file` for the run report, defaulting to `downfold.out` inside `output_restart`, `--px` and `--py` to verify the square 2D mesh, and `--print-schema`.

## Outputs {: #output }

Running `gw.downfold_cli` writes the compressed restart bundle (atomically committed via `rank0_transaction` with `COMMIT_STATE` verification), child centroid table `tmp/centroids_frac_<N_σ>_downfold.txt`, staged deck `<output_restart>/lorrax.toml` (or `bse.in` for legacy INI parents, with absolute paths and clamped coarse BSE band counts), and run report `<output_restart>/downfold.out` (summarizing the memory plan, stage timings, rank statistics, optional window residuals, and parent-vs-child validation commands).

### Child restart bundle {: #bundle }

Written to `<output_restart>/tmp/isdf_tensors_<N_σ>.h5`:

| Group / Dataset | Shape / Value | Contents |
|---|---|---|
| `lorrax_io_committed`, `n_rmu_logical`, `@centroids_charge_md5` | `1`, $N_\sigma$, md5 | Commit marker, compressed centroid count, and child centroid hash. |
| `V_qmunu`, `W0_qmunu` (and optional `_nohead` twins) | `(N_q, N_σ, N_σ)` complex | Projected bare and static screened interactions (stored on $Q_{\mathrm{ibz}}$ when the parent is wedge-stored). |
| `V_qmunu__qirr/`, `W0_qmunu__qirr/` | wedge tables | Native $Q_{\mathrm{ibz}}$ unfold tables on the child orbit-closed centroids. |
| `W0_lr/` (`Ft`, `P`, `gvec`, `v`, `q_frac`) | `Ft`: `(N_q, N_L, N_σ)` | Transported dressed long-range channels ($\tilde{F}_L T_\bq^\dagger$; $P$, $\bG_L$, and $v$ preserved) enabling fine-grid `srlr` BSE. |
| `psi_parent_y`, `psi_parent_k_rows`, `enk_full`, `zeta_fit_windows` | `(N_k_p, N_b, n_s, N_σ)` | Parent-wedge wavefunctions on the child centroids, energies, and retained window `[l0, l1, r0, r1]`. |
| `G0_mu_nu`, `vhead`, `whead`, `S_cart_head*`, `head_wing_L/R` | vectors / `(3, 3)` / `(3, N_σ)` | Projected head vector $\bar{T}_0 g_0$, scalars, head tensors, and covariant wings $L_L T_0^+$ and $(T_0^+)^\dagger R_L$. |
| `downfold_provenance/` | metadata + arrays | Mode, parent/child counts, cutoff, child centroid path, `keep_idx` (`cur`), per-$\bq$ retained ranks and condition numbers, and optional $\epsilon_W(\bq)$. |

Frequency-dependent tangential pole models and four-component transverse interaction blocks are not copied to the child bundle.

### Transported ζ {: #zeta }

If `<parent>/tmp/zeta_q.h5` is a completed `G_flat` file matching the parent's centroid count and $\bq$ wedge, downfolding also streams a compressed `<output_restart>/tmp/zeta_q.h5` in bounded $\le 256\text{ MiB/rank}$ strips. When the parent GW ran with `[gw] write_zeta_file = false`, `zeta_q.h5` is skipped cleanly while `W0_lr` is still transported from the parent restart bundle:

| Dataset / Group | Contents |
|---|---|
| `mf_header/` | Copied directly from the parent `zeta_q.h5`. |
| `isdf_header/` | Child centroids (`centroids/r_mu_fft_idx`, `centroids/r_mu_crystal`), `zeta_layout = G_flat`, parent $\bG$-sphere (`gvec_components`, `ngk`, `zeta_cutoff_ry`), and `zeta_is_done = true`. |
| `zeta_q_G` | `(N_q_parent, N_σ, ngkmax)` projected interpolation vectors; $\zeta_{\bq=0,\sigma}(\bG = 0)$ is gated against `G0_mu_nu` before commit. |

## Common errors {: #refusals }

Downfolding stops before publishing the child bundle if `mode = "overlap"` is requested on a QP-rotated QSGW parent (switch to `mode = "cur"`), if the retained band window extends outside the parent's stored bands or uses retired `n_val`/`n_cond` spellings, or if a supplied `w0_lr_file` sidecar disagrees with the parent's $\bq$ wedge. It also stops on unknown keys, missing `output_restart`, `output_restart == source_restart`, retired `plan = "local"`, tolerances outside their valid ranges, small centroid tables that are not closed under the crystal space group on an IBZ parent, any pre-commit finiteness, Hermiticity, $\bq = 0$ head-wing Schur-fold, or $\zeta(\bq = 0, \bG = 0)$–$g_0$ parity failure, or a worst $\epsilon_W(\bq)$ exceeding `residual_refuse_above`.
