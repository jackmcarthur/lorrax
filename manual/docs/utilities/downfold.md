# Downfold utility

`lorrax downfold` (`gw.downfold_cli`) Compresses a finished GW restart bundle onto a compact BSE-window interpolation-point basis while preserving `W0_lr` for fine-grid `srlr` BSE.
{: .page-summary }

<div class="workflow-map" data-driver="downfold" data-page="files"></div>

A GW calculation needs a large ISDF basis ($N_{\mu_L}$ interpolation points, historically called centroids) to resolve deep valence states and hundreds or thousands of empty bands, whereas the BSE acts only on a narrow window around the gap. For small and medium unit cells you do not need to downfold at all, and BSE runs directly on the GW bundle. On large supercells, `lorrax downfold` projects $V_\bq(\mu,\nu)$, static $W_\bq(\mu,\nu;0)$, the long-range `W0_lr` channels, and the $\bq \to 0$ head wings onto a compact BSE-window basis ($N_{\mu_S}$ points), shrinking interaction memory by $(N_{\mu_L}/N_{\mu_S})^2$ and staging a ready-to-run `<output>/lorrax.toml` (or `bse.in` for legacy INI parents) with absolute paths and clamped coarse BSE band counts. Both [`lorrax bse`](../drivers/bse/index.md) (including fine-grid `kgrid_fine` `srlr`) and [`lorrax exciton-bands`](../drivers/exciton-bands/index.md) read the compressed bundle with no extra flags, and downfolding works completely without `tmp/zeta.h5`.
{: .lead }

<div class="glance" markdown>

Invoke
:   `lorrax downfold -i lorrax.toml` (defaults to `./lorrax.toml`; aliases `lorrax-downfold`, `python -m gw.downfold_cli`)

Reads
:   `[downfold]` in `lorrax.toml` (or standalone `[downfold]` INI), `<source>/tmp/interactions.h5` (legacy `tmp/isdf_tensors_<N>.h5`), parent deck, `WFN.h5`, optional `centroids_file_small`, `w0_lr_file`, optional `<source>/tmp/zeta.h5`

Writes
:   `<output>/tmp/interactions.h5`, compressed interpolation-point table in `<output>/tmp/`, `<output>/lorrax.toml` (or `bse.in`), `<output>/downfold.out`, optional `<output>/tmp/zeta.h5`

Modes
:   `auto` (default: `overlap` on DFT parents, `cur` on QP-rotated QSGW parents) · `overlap` (fresh orbit-closed BSE-window points) · `cur` (orbit-closed parent subset; required for QP-rotated QSGW parents)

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
   Under the default `mode = "auto"`, LORRAX inspects the parent bundle's `qp_state_source` header and picks `overlap` for DFT parents or `cur` for QP-rotated QSGW parents. In `overlap` mode, LORRAX either reads `centroids_file_small` or generates fresh orbit-closed interpolation points tailored to the BSE window and evaluates the wavefunctions directly on them from `WFN.h5`, avoiding the large $N_{\mu_L} \times N_{\mu_L}$ Gram matrix $S_{LL}$. Under `cur` mode, it selects an orbit-closed subset of the parent points by pivoted Cholesky on $S_{LL}(\bq = 0)$.
3. **Stream 1-$\bq$ ($N_q^0$) $Q_{\mathrm{ibz}}$ transfer and projection**
   Streams one stored irreducible momentum $\bq \in Q_{\mathrm{ibz}}$ at a time with bounded $\le 256\text{ MiB/rank}$ strips (and gated disk `QDiskSpill` when hoisted Grams exceed host RAM headroom), forms the rectangular pair-density Grams $S_{SS}(\bq)$ and $S_{SL}(\bq)$ on the retained window, and solves $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ with relative eigenvalue cutoff `downfold_rcond` (`1e-8`). It then projects every static interaction onto the small basis: $V_S = T_\bq V_L T_\bq^\dagger$, $W_S = T_\bq W_L T_\bq^\dagger$ (plus `_nohead` twins), dressed long-range channels $\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$ for fine-grid `srlr`, the head vector $g_{0,S} = \bar{T}_0 g_{0,L}$, optional `tmp/zeta.h5`, and covariant head wings $L_S = L_L T_0^+$ and $R_S = (T_0^+)^\dagger R_L$, where the right pseudo-inverse $T_0^+ = T_0^\dagger(T_0 T_0^\dagger)^+$ preserves the Schur fold $L_S W_S R_S = L_L W_L R_L$.
4. **Verify, commit, and stage child deck**
   Runs pre-commit finiteness, Hermiticity, $\bq = 0$ head-wing Schur-fold, and $\zeta(\bq = 0, \bG = 0)$–$g_0$ parity gates, publishes the self-contained child bundle `<output>/tmp/interactions.h5` (with native child $Q_{\mathrm{ibz}}$ unfold tables) and child point table via atomic `rank0_transaction` staging with `COMMIT_STATE` verification, and stages a ready-to-run `<output_restart>/lorrax.toml` (or `bse.in` for legacy INI parents) with absolute paths and coarse BSE band counts clamped to the retained window.

</div>

The overlap transfer minimizes $\lVert \mathcal{W}_S - \mathcal{W}_L \rVert_F$ over pair densities $\rho_{mn} = \psi^*_{m\bk}\psi_{n,\bk+\bq}$ inside the retained window—where $\mathcal{W}_S = (X^S)^\dagger W_S X^S$ and $\mathcal{W}_L = (X^L)^\dagger W_L X^L$—while keeping $\psi_{n\bk}(\br_\sigma)$ separable in real space. Setting `report_residual = true` also evaluates the exact Pythagorean window residual at each $\bq$:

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
    lorrax downfold -i lorrax.toml
    cd bse_small && lorrax bse -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    srun --kill-on-bad-exit=1 -N 1 -n 4 -c 16 --cpu-bind=threads --threads-per-core=1 \
      --gpus-per-node=4 lorrax-run lorrax downfold -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    # Launch -m gw.downfold_cli -i lorrax.toml in your Frontera batch script (see Installation)
    sbatch downfold.sbatch
    ```

When `lorrax.toml` sits in the working directory, `-i lorrax.toml` can be omitted (`lorrax downfold`). Standalone legacy `[downfold]` INI files remain supported (in that format both `source_restart` and `output_restart` are required). Run `lorrax downfold --print-schema` to list every accepted key and its default without starting JAX.

## Choosing the compressed basis size {: #mu-small }

For DFT-orbital parents, the recommended starting point is automatic sizing (`mode = "overlap"`, `n_centroids = "auto"`, `tolerance_mev = 1.0`), which estimates the BSE-window point count from the local phase-space count rule in [Choosing the number of points](../theory/centroid-selection.md#cs-count) while omitting deep semicore states. Because downfolding streams one $\bq$ face at a time, large supercells compress comfortably—for example, an 8 × 8 MoS₂ supercell shrinks from $\mu_L = 45{,}120$ to $\mu_S = 6{,}144$ within 4–8 GB per GPU on 16 GPUs. You can also fix the basis size explicitly with an integer (`n_centroids = 2048`), a window-size multiplier (`"16x"` in `overlap` mode), or a precomputed orbit-closed `centroids_file_small`.

On QP-rotated QSGW parents, use `mode = "cur"` with an explicit integer `n_centroids` (`mode = "auto"` selects `cur` automatically). Overlap mode cannot be used on QP-rotated bundles because `WFN.h5` holds DFT orbitals rather than rotated quasiparticle orbitals.

Downfolding works without `tmp/zeta.h5`, which GW skips by default (`[gw] write_zeta = false`): `tmp/interactions.h5` embeds both `W0_lr` and the compact low-$\bG$ slab shells (`zeta_vq_lr`) and fit metadata needed for fine-grid `srlr` BSE and `lorrax exciton-bands`. Legacy parent bundles written before `W0_lr` existed need an explicit `w0_lr_file` sidecar or a fresh GW bundle before running fine-grid `srlr`. Compressed child bundles are intended strictly for retained-window BSE and exciton-band calculations, because frequency-dependent pole models for $\Sigma$ do not downfold linearly.

## Options {: #keywords }

Unknown keys in `[downfold]` stop with an error (for example, use `output_restart` rather than `output_dir`).

| Key (TOML / INI) | Default | Meaning |
|---|---|---|
| `output_restart` | **required** | Target directory for the child bundle, child point table, staged `lorrax.toml` (or `bse.in`), and `downfold.out`. Must differ from `source_restart`. |
| `source_restart` | `"."` (TOML) / required (INI) | Parent GW run directory (with `tmp/interactions.h5` or legacy `tmp/isdf_tensors_*.h5`) or a direct `.h5` path. |
| `parent_input_file` | auto | Parent GW deck used for `WFN.h5`, symmetry checks, band inheritance, and staging `<output_restart>/lorrax.toml` (or `bse.in`). |
| `parent_centroids_file`, `centroids_file_small` | auto / empty | Optional parent point-table override, or a precomputed orbit-closed child table (`overlap` mode). |
| `w0_lr_file` | empty | Optional `W0_lr` HDF5 sidecar for legacy parent bundles that predate `W0_lr`. |
| `nval`, `ncond` (`bse_val_bands`, `bse_cond_bands`) | inherited from `[bse]` | Preferred VBM-centered BSE window $[n_{\mathrm{occ}} - N_v, n_{\mathrm{occ}} + N_c)$. |
| `band_range` / `band_range_left`, `band_range_right` | empty | Alternative 0-based half-open absolute band slice `lo:hi` (do not combine with `nval`/`ncond`). |
| `n_centroids` (`mu_small`) | `"auto"` (`overlap`) / required (`cur`) | Target $N_{\mu_S}$: `"auto"`, positive integer, `"<N>x"` (`overlap` only), or omitted with `centroids_file_small`. |
| `tolerance_mev` (`downfold_tolerance_mev`), `tolerance_ev` | `1.0` meV | Target accuracy in $[1.0, 10.0]$ meV for `overlap` auto-sizing (`tolerance_ev` multiplies by 1000). |
| `mode` | `"auto"` | `"auto"` (picks `"overlap"` on DFT parents and `"cur"` on QP-rotated QSGW parents), `"overlap"`, or `"cur"`. Dense linear algebra routing is automatic. |
| `downfold_rcond`, `downfold_select_tol` | `1e-8`, $\sqrt{\varepsilon}$ | Relative eigenvalue cutoff on $S_{SS}(\bq)$ and pivoted-Cholesky stopping tolerance (`cur`), both in $(0, 1)$. |
| `report_residual`, `residual_refuse_above` | `false`, empty | Evaluate $\epsilon_W(\bq)$ for $W(0)$ and $V$; abort before publishing if the worst $\epsilon_W$ exceeds the threshold. |
| `memory_per_device_gb`, `write_bse_deck`, `verbose` | `0.0` (auto), `true`, inherited (`false`) | Optional per-device memory limit (GB), whether to stage `<output_restart>/lorrax.toml` (or `bse.in`), and verbose diagnostics (inherits `[system] verbose`). |

Command-line flags are `-i` / `--input`, `--report-file` (default `downfold.out` inside `output_restart`), `--px` / `--py` to verify the square 2D mesh, and `--print-schema`.

## Outputs {: #output }

Running `lorrax downfold` writes the compressed restart bundle (atomically committed via `rank0_transaction` with `COMMIT_STATE` verification), the compressed interpolation-point table inside `<output_restart>/tmp/`, a staged `<output_restart>/lorrax.toml` (or `bse.in` for legacy INI parents, with absolute paths and clamped coarse BSE band counts), and `<output_restart>/downfold.out` summarizing the memory plan, stage timings, rank statistics, optional window residuals, and parent-vs-child validation commands.

### Child restart bundle {: #bundle }

Written to `<output_restart>/tmp/interactions.h5` (legacy `<output_restart>/tmp/isdf_tensors_<N_σ>.h5` also readable):

| Group / Dataset | Shape / Value | Contents |
|---|---|---|
| `lorrax_io_committed`, `n_rmu_logical`, `@centroids_charge_md5` | `1`, $N_\sigma$, md5 | Commit marker, compressed point count, and child table hash. |
| `V_qmunu`, `W0_qmunu` (and optional `_nohead` twins) | `(N_q, N_σ, N_σ)` complex | Projected bare and static screened interactions (stored on $Q_{\mathrm{ibz}}$ when the parent is wedge-stored). |
| `V_qmunu__qirr/`, `W0_qmunu__qirr/` | wedge tables | Native $Q_{\mathrm{ibz}}$ unfold tables on the child orbit-closed interpolation points. |
| `W0_lr/` (`Ft`, `P`, `gvec`, `v`, `q_frac`) | `Ft`: `(N_q, N_L, N_σ)` | Transported dressed long-range channels ($\tilde{F}_L T_\bq^\dagger$; $P$, $\bG_L$, and $v$ preserved) enabling fine-grid `srlr` BSE. |
| `psi_parent_y`, `psi_parent_k_rows`, `enk_full`, `zeta_fit_windows` | `(N_k_p, N_b, n_s, N_σ)` | Parent-wedge wavefunctions on the child points, energies, and retained window `[l0, l1, r0, r1]`. |
| `G0_mu_nu`, `vhead`, `whead`, `S_cart_head*`, `head_wing_L/R` | vectors / `(3, 3)` / `(3, N_σ)` | Projected head vector $\bar{T}_0 g_0$, scalars, head tensors, and covariant wings $L_L T_0^+$ and $(T_0^+)^\dagger R_L$. |
| `downfold_provenance/` | metadata + arrays | Mode, parent/child counts, cutoff, child point-table path, `keep_idx` (`cur`), per-$\bq$ retained ranks and condition numbers, and optional $\epsilon_W(\bq)$. |

Frequency-dependent tangential pole models and four-component transverse interaction blocks are not copied to the child bundle.

### Optional transported ζ {: #zeta }

Because GW skips `tmp/zeta.h5` by default (`[gw] write_zeta = false`), this step normally does not run—`W0_lr` and the low-$\bG$ long-range shells are already carried inside `tmp/interactions.h5`. If `<parent>/tmp/zeta.h5` (or legacy `tmp/zeta_q.h5`) is present and matches the parent's point count and $\bq$ wedge, downfolding also streams a compressed `<output_restart>/tmp/zeta.h5` in bounded $\le 256\text{ MiB/rank}$ strips:

| Dataset / Group | Contents |
|---|---|
| `mf_header/` | Copied directly from the parent `zeta.h5`. |
| `isdf_header/` | Child interpolation points (`centroids/r_mu_fft_idx`, `centroids/r_mu_crystal`), `zeta_layout = G_flat`, parent $\bG$-sphere (`gvec_components`, `ngk`, `zeta_cutoff_ry`), and `zeta_is_done = true`. |
| `zeta_q_G` | `(N_q_parent, N_σ, ngkmax)` projected interpolation vectors; $\zeta_{\bq=0,\sigma}(\bG = 0)$ is gated against `G0_mu_nu` before commit. |

## Common errors {: #refusals }

Downfolding stops before publishing the child bundle if `mode = "overlap"` is requested on a QP-rotated QSGW parent (switch to `mode = "cur"`), if the retained band window extends outside the parent's stored bands, or if a supplied `w0_lr_file` sidecar disagrees with the parent's $\bq$ wedge. It also stops on unknown keys, missing `output_restart`, `output_restart == source_restart`, tolerances outside their valid ranges, small point tables that are not closed under the crystal space group on an IBZ parent, any pre-commit finiteness, Hermiticity, $\bq = 0$ head-wing Schur-fold, or $\zeta(\bq = 0, \bG = 0)$–$g_0$ parity failure, or a worst $\epsilon_W(\bq)$ exceeding `residual_refuse_above`.
