# Downfold utility

`gw.downfold_cli` Compresses a finished GW ISDF restart bundle onto a compact BSE-window centroid basis, natively on $Q_{\mathrm{ibz}}$ with `W0_lr` transport for fine-grid `srlr` BSE.
{: .page-summary }

<div class="workflow-map" data-driver="downfold" data-page="files"></div>

GW needs a large ISDF basis ($N_{\mu_L}$) to resolve thousands of empty bands and deep valence states, whereas BSE only acts on a narrow window around the gap. `gw.downfold_cli` projects $V_\bq(\mu,\nu)$, $W_\bq(\mu,\nu;0)$, dressed long-range channels `W0_lr`, and covariant head wings onto a compact BSE-window basis ($N_{\mu_S}$), cutting interaction memory by $(N_{\mu_L}/N_{\mu_S})^2$ and staging a ready-to-run `bse.in`. Both [`bse.bse_jax`](../drivers/bse/index.md) (including `kgrid_fine` `srlr`) and [`bse.exciton_bands`](../drivers/exciton-bands/index.md) read the child bundle transparently.
{: .lead }

<div class="glance" markdown>

Invoke
:   `python -m gw.downfold_cli -i lorrax.toml [--report-file downfold.out]` (or `lorrax-downfold`)

Reads
:   `[downfold]` in `lorrax.toml` (or standalone `[downfold]` INI), `<source>/tmp/isdf_tensors_<N_μ>.h5`, parent deck, `WFN.h5`, optional `centroids_file_small`, `w0_lr_file`, `<source>/tmp/zeta_q.h5`

Writes
:   `<output>/tmp/isdf_tensors_<N_σ>.h5` (format v3), `tmp/centroids_frac_<N_σ>_downfold.txt`, `<output>/bse.in`, `<output>/downfold.out`, optional `tmp/zeta_q.h5`

Modes
:   `overlap` (default: fresh orbit-closed BSE centroids, zero $S_{LL}$; DFT parents) · `cur` (orbit-closed parent subset; required for QP-rotated QSGW parents)

Sizing
:   `n_centroids = "auto"` (count rule at `tolerance_mev = 1.0` in `overlap`; rank ceiling in `cur`) · `<int>` · `"<N>x"` · or omitted with `centroids_file_small`

</div>

## How it works {: #what }

<figure class="flowchart" markdown>
[![Downfolding V and W to fewer centroids](../assets/figures/d1.png)](../assets/figures/d1.png)
<figcaption><strong>Fig. D1.</strong> Streaming one irreducible $\bq \in Q_{\mathrm{ibz}}$ at a time, downfolding forms retained-window pair-density Grams $S_{SS}(\bq)$ and $S_{SL}(\bq)$ from raw-parent wavefunctions (1), builds the rank-truncated overlap transfer $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ at `downfold_rcond = 1e-8` (2), and projects $V$, $W(0)$, `W0_lr`, $g_0$, covariant head wings, and optional $\zeta$ onto the compact orbit-closed basis (3).</figcaption>
</figure>

`downfold.out` tracks five numbered stages (`[1/5]`–`[5/5]`):

<div class="stages" markdown>

1. **Parent metadata & symmetry**
   Inspects the parent bundle header on rank 0 (printing a pre-flight `MEMORY PLAN` before GPU allocations) and authenticates crystal symmetry against `WFN.h5`.
2. **Fit-window wavefunctions**
   Loads only the retained BSE band slice of raw-parent `psi_parent_y` (`nk_parent` rows; never unfolded to the full BZ).
3. **Small ISDF basis selection**
   Under `mode = "overlap"` (default), loads `centroids_file_small` or generates fresh orbit-closed BSE-window centroids (weighted k-means + sketched QRCP) and samples $\psi^S$ directly from `WFN.h5` without forming $S_{LL}$. Under `mode = "cur"`, builds 1-$\bq$ $S_{LL}(\bq = 0)$ and selects an orbit-closed parent subset via pivoted Cholesky. Builds native child $Q_{\mathrm{ibz}}$ tables.
4. **1-$\bq$ $Q_{\mathrm{ibz}}$ overlap transfer & projection**
   Streams one stored $\bq$ at a time via parallel HDF5, computes rectangular Grams $S_{SS}(\bq)$ and $S_{SL}(\bq)$, solves $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ with eigenvalue cutoff `downfold_rcond` (`1e-8`), and projects $V_S = T_\bq V_L T_\bq^\dagger$, $W_S = T_\bq W_L T_\bq^\dagger$, `_nohead` twins, dressed long-range channels $\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$ (preserving `W0_lr` for fine-grid `srlr`), $g_{0,S} = \bar{T}_0 g_{0,L}$, covariant head wings $L_S = L_L T_0^+$, $R_S = (T_0^+)^\dagger R_L$ (with right pseudo-inverse $T_0^+ = T_0^\dagger(T_0 T_0^\dagger)^+$ preserving the Schur fold $L_S W_S R_S = L_L W_L R_L$), and optional `zeta_q.h5`.
5. **Child bundle, provenance & BSE deck**
   Writes `tmp/isdf_tensors_<N_σ>.h5` (format v3, native `<tensor>__qirr/` wedge tables, child `zeta_fit_windows`), writes `tmp/centroids_frac_<N_σ>_downfold.txt`, and stages `<output_restart>/bse.in` with absolute paths to parent inputs and matched BSE band counts.

</div>

The overlap transfer minimizes $\lVert \mathcal{W}_S - \mathcal{W}_L \rVert_F$ over pair densities $\rho_{mn} = \psi^*_{m\bk}\psi_{n,\bk+\bq}$ in the retained window, where $\mathcal{W}_S = (X^S)^\dagger W_S X^S$ and $\mathcal{W}_L = (X^L)^\dagger W_L X^L$, while keeping $\psi_{n\bk}(\br_\sigma)$ separable in real space. Enabling `report_residual = true` also forms 1-$\bq$ $S_{LL}(\bq)$ and reports the exact Pythagorean window residual:

$$
\epsilon_W(\bq)=\Big(1-\lVert \mathcal{W}_S(\bq)\rVert_F^2/\lVert \mathcal{W}_L(\bq)\rVert_F^2\Big)^{1/2}
$$

!!! note
    Always validate a new downfold against the parent on a cheap coarse-grid (or small fine-grid) BSE with identical band counts and confirm the lowest $\Omega_S$ agree within **1–2 meV**. `downfold.out` prints the exact parent/child validation commands in its `RESULTS` block.

## Running {: #run }

Add `[downfold]` to the same `lorrax.toml` used for GW and BSE. It automatically inherits `nval`/`ncond` from `[bse]`, `parent_input_file` from the same `lorrax.toml`, and `source_restart = "."`:

```toml
[downfold]
output_restart = "bse_small"    # required
mode           = "overlap"      # use "cur" for QP-rotated QSGW parents
n_centroids    = "auto"         # count rule at tolerance_mev (default 1.0 meV)
tolerance_mev  = 1.0
```

=== "Local"
    ```bash
    python -m gw.downfold_cli -i lorrax.toml
    cd bse_small && python -m bse.bse_jax -i bse.in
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

Standalone legacy `[downfold]` INI files remain supported (there both `source_restart` and `output_restart` are required). Run `python -m gw.downfold_cli --print-schema` (JAX-free) to print every accepted key and default.

## Sizing and legacy parents {: #mu-small }

1. **Default (`mode = "overlap"`, `n_centroids = "auto"`, `tolerance_mev = 1.0`):** generates fresh orbit-closed BSE-window centroids without deep semicore states. Because 1-$\bq$ streaming holds one $\bq$ face at a time, large 2D supercells (e.g. MoS₂ 8×8, $\mu_L = 45{,}120 \to \mu_S = 6{,}144$ on 16 GPUs) fit in ~4–8 GB/rank.
2. **QP-rotated QSGW parents:** use `mode = "cur"` with an integer `n_centroids` (`mu_small`). `mode = "overlap"` stops with an error on QP-rotated bundles because `WFN.h5` contains DFT orbitals rather than rotated QP orbitals.
3. **Explicit sizing:** pass an integer (`n_centroids = 2048`), a window multiplier (`"16x"` in `overlap` mode), or a precomputed orbit-closed `centroids_file_small`.
4. **Legacy parents without `W0_lr`:** if an older GW bundle predates `W0_lr` and you want `kgrid_fine` (`srlr`), call `gw.downfold_run.reconstruct_w0_lr_sidecar` once to rebuild a `W0_lr` HDF5 sidecar from `WFN.h5` + `psi_parent_y`, and pass it via `w0_lr_file`.

Child bundles are strictly for retained-window BSE and exciton bands (pole models for $\Sigma$ do not downfold linearly).

## Keywords and CLI {: #keywords }

Unknown keys stop with an error (e.g., use `output_restart`, not `output_dir`).

| Key (TOML / INI) | Default | Meaning |
|---|---|---|
| `output_restart` | **required** | Target directory for `tmp/isdf_tensors_<N_σ>.h5`, child centroids, `bse.in`, and `downfold.out`. Must differ from `source_restart`. |
| `source_restart` | `"."` (TOML) / required (INI) | Parent GW directory (unique `tmp/isdf_tensors_*.h5`) or direct `.h5` path. |
| `parent_input_file` | auto (same TOML or unique deck) | Parent GW deck used for `WFN.h5`, symmetry checks, band inheritance, and staging `bse.in`. |
| `parent_centroids_file`, `centroids_file_small` | auto / empty | Optional override for parent centroids, or precomputed orbit-closed child centroid table (`overlap` mode). |
| `w0_lr_file` | empty | Optional `W0_lr` HDF5 sidecar (from `reconstruct_w0_lr_sidecar`) for legacy parents lacking `W0_lr`. |
| `nval`, `ncond` (`bse_val_bands`, `bse_cond_bands`) | inherited from `[bse]` | Preferred VBM-centered BSE window $[n_{\mathrm{occ}} - N_v, n_{\mathrm{occ}} + N_c)$. |
| `band_range` / `band_range_left`, `band_range_right` | empty | Alternative 0-based half-open absolute band slice `lo:hi` (do not mix with `nval`/`ncond`). |
| `n_centroids` (`mu_small`) | `"auto"` (`overlap`) / required (`cur`) | Target $N_{\mu_S}$: `"auto"`, positive int, `"<N>x"` (`overlap` only), or omitted with `centroids_file_small`. |
| `tolerance_mev` (`downfold_tolerance_mev`), `tolerance_ev` | `1.0` meV | Target error in $[1.0, 10.0]$ meV for `overlap` auto-sizing (`tolerance_ev` multiplies by 1000). |
| `mode`, `plan` | `"overlap"`, `"auto"` | `overlap` \| `cur`; `plan` accepts `auto` or `distributed` (both use 1-$\bq$ 2D-sharded streaming; `local` is retired). |
| `downfold_rcond`, `downfold_select_tol` | `1e-8`, $\sqrt{\varepsilon}$ | Relative eigenvalue cutoff on $S_{SS}(\bq)$ and pivoted-Cholesky stopping tolerance (`cur`), both in $(0, 1)$. |
| `report_residual`, `residual_refuse_above` | `false`, empty | Compute $\epsilon_W(\bq)$ for $W(0)$ and $V$; delete child bundle and error if worst $\epsilon_W$ exceeds threshold. |
| `memory_per_device_gb`, `write_bse_deck`, `verbose` | `0.0` (auto), `true`, `false` | Optional device budget override (GB), stage `<output_restart>/bse.in`, enable debug diagnostics. |

**CLI flags:** `-i`/`--input` (required unless `--print-schema`), `--report-file` (default `downfold.out`, resolved inside `output_restart`), `--px`/`--py` (square mesh assertion), `--print-schema` (JAX-free).

## Output files {: #output }

### Child restart bundle {: #bundle }

Written to `<output_restart>/tmp/isdf_tensors_<N_σ>.h5` as **format version 3** (`restart_format_version = 3`, `downfold_provenance_version = 4`, single-orientation `psi_parent_y` without `psi_parent_y_mun`) alongside `tmp/centroids_frac_<N_σ>_downfold.txt`, `<output_restart>/bse.in`, and `<output_restart>/downfold.out`:

| Group / Dataset | Shape / Value | Contents |
|---|---|---|
| `lorrax_io_committed`, `restart_format_version`, `n_rmu_logical` | `1`, `3`, $N_\sigma$ | Commit flag, v3 schema version, child centroid count, `@centroids_charge_md5`. |
| `V_qmunu`, `W0_qmunu` (+ optional `_nohead` twins) | `(N_q, N_σ, N_σ)` complex | Projected bare and static screened interactions (`@q_storage = "ibz"` when parent is IBZ-stored). |
| `V_qmunu__qirr/`, `W0_qmunu__qirr/` | wedge tables | Per-tensor native $Q_{\mathrm{ibz}}$ unfold tables on the child orbit-closed centroids. |
| `W0_lr/` (`Ft`, `P`, `gvec`, `v`, `q_frac`) | `Ft`: `(N_q, N_L, N_σ)` | Transported dressed LR channels ($\tilde F_L T_\bq^\dagger$; $P, \bG_L, v$ preserved), enabling fine-grid `srlr` BSE. |
| `psi_parent_y`, `psi_parent_k_rows`, `enk_full`, `zeta_fit_windows` | `(N_k_p, N_b, n_s, N_σ)` | Single-orientation raw-parent wavefunctions, energies, and child retained window `[l0, l1, r0, r1]`. |
| `G0_mu_nu`, `vhead`, `whead`, `S_cart_head*`, `head_wing_L/R` | vectors / `(3, 3)` / `(3, N_σ)` | Projected $\bq \to 0$ head vector ($\bar{T}_0 g_0$), scalars, head tensors, and covariant wings ($L_L T_0^+$, $(T_0^+)^\dagger R_L$). |
| `downfold_provenance/` | attrs + arrays | Version 4 metadata (`mode`, parent/child counts, `downfold_rcond`, `centroids_file`, `keep_idx`, `retained_rank_per_q`, `kappa_eff_per_q`, optional `eps_w_*`). |

Not copied from the parent: tangential pole models and 4-component transverse interaction blocks.

### Transported ζ {: #zeta }

If `<parent>/tmp/zeta_q.h5` is a completed `G_flat` file matching parent $\mu_L$ and the $\bq$ wedge, downfolding streams `<output_restart>/tmp/zeta_q.h5`:

| Dataset / Group | Contents |
|---|---|
| `mf_header/` | Copied from parent `zeta_q.h5`. |
| `isdf_header/` | Child centroids (`centroids/r_mu_fft_idx`, `centroids/r_mu_crystal`), `zeta_layout = G_flat`, parent G-sphere (`gvec_components`, `ngk`, `zeta_cutoff_ry`), `zeta_is_done = true`. |
| `zeta_q_G` | `(N_q_parent, N_σ, ngkmax)` complex128 projected interpolation vectors; $\zeta_{\bq=0,\sigma}(\bG=0)$ is cross-checked against `G0_mu_nu`. |

## Common errors {: #refusals }

!!! warning
    - **`mode = "overlap"` on a QP-rotated QSGW parent:** stops with an error because `WFN.h5` holds DFT orbitals while parent `psi_L` is QP-rotated; switch to `mode = "cur"`.
    - **Window out of parent bounds:** stops if the retained window extends below the parent's stored band start (`b0_parent`) or above its stored band top, or if legacy `n_val`/`n_cond` are set.
    - **`W0_lr` $\bq$-wedge mismatch:** stops if a `w0_lr_file` sidecar does not match the parent bundle's $\bq$ slots.
    - **Invalid config or paths:** unknown keys, missing `output_restart`, `output_restart == source_restart`, missing/ambiguous parent deck or parent centroids, `plan = "local"`, invalid `mu_small` or tolerances outside $(0,1)$ / $[1.0, 10.0]$ meV.
    - **Symmetry or accuracy checks:** small centroids not closed under the crystal space group on an IBZ parent, raw-parent $\bk$-row mismatch against `WFN.h5`, or worst $\epsilon_W(\bq) > \texttt{residual\_refuse\_above}$ (deletes the child bundle before exiting).
