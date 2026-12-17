# Downfold utility

`lorrax downfold` Projects a finished GW restart bundle onto a compact BSE-window interpolation-point basis for large-supercell excitons.
{: .page-summary }

<div class="workflow-map" data-driver="downfold" data-page="files"></div>

GW represents $W$ on thousands to tens of thousands of interpolation points $N_\mu$ to cover deep valence states and hundreds of empty bands, whereas optical BSE only acts on a narrow window (`nval`, `ncond`) around the gap. `lorrax downfold` projects static $V_\bq$, $W_\bq(0)$, long-range screening, and $\bq \to 0$ head wings onto a much smaller BSE basis of $N_{\mu_S} \ll N_\mu$ points, reducing interaction memory and matrix–vector cost by $(N_\mu / N_{\mu_S})^2$ so large fine-grid BSEs run with low memory (an 8 × 8 MoS₂ supercell drops from $45{,}120$ to $6{,}144$ points, over 50× smaller).
{: .lead }

## How it works {: #what }

<figure class="flowchart" markdown>
[![Downfolding V and W to fewer interpolation points](../assets/figures/d1.png)](../assets/figures/d1.png)
<figcaption markdown="span"><strong>Fig. D1.</strong> Streaming one $\bq \in Q_{\mathrm{ibz}}$ at a time, downfolding solves $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ on the BSE window (shown here for the CUR subset route) and projects $V$, $W(0)$, long-range screening, and covariant head wings into <code>downfold/tmp/interactions.h5</code>.</figcaption>
</figure>

Downfolding reads `tmp/interactions.h5` directly—**no `tmp/zeta.h5` is needed**, because long-range screening and low-$\bG$ slab shells live inside it. Under `mode = "auto"`, LORRAX chooses `"overlap"` for DFT parents (generating fresh orbit-closed BSE points from `WFN.h5`) or `"cur"` for QP-rotated QSGW parents (selecting an orbit-closed subset of the parent points). Streaming one $\bq$ at a time within bounded device memory, it builds $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ with singular-value cutoff `downfold_rcond = 1e-8`, then projects $V_S = T_\bq V_L T_\bq^\dagger$, $W_S = T_\bq W_L T_\bq^\dagger$, $\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$, and the head wings while preserving the $\bq \to 0$ Schur fold. On any new material, check a quick coarse-grid BSE against the parent: the lowest exciton energies $\Omega_S$ should agree within **1–2 meV**.

## Running {: #run }

Add `[downfold]` to your GW/BSE `lorrax.in`; `nval` and `ncond` inherit from `[bse]`, with defaults `source_restart = "."` and `output_restart = "downfold"`:

```toml
[downfold]
output_restart = "downfold"
mode           = "auto"
n_points       = "auto"
tolerance_mev  = 1.0
```

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax downfold
cd downfold && srun -N 1 -n 4 --gpus-per-node=4 lorrax bse
```

Run `lorrax downfold --print-schema` to inspect every accepted key and default without starting JAX.

## Basis sizing and options {: #keywords }

<span id="mu-small"></span>For DFT parents, `n_points = "auto"` at `tolerance_mev = 1.0` sizes $N_{\mu_S}$ from the BSE-window density ([count rule](../theory/centroid-selection.md#cs-count)), omitting semicore states. Explicit integers, `"<N>x"` multipliers (in `"overlap"` mode), or a precomputed `centroids_file_small` also work. On QSGW parents (`mode = "cur"`), `n_points = "auto"` currently sizes by eigenvalue rank rather than BSE accuracy—pass an explicit `n_points` and check coarse-grid BSE agreement against the parent bundle.

### `output_restart`, `source_restart` {: .kw data-type="path, path" data-default='"downfold", "."' #df_dirs }
Output child bundle directory and parent GW directory (must differ).

### `nval`, `ncond` {: .kw data-type="int, int" data-default="[bse]" #df_bands }
VBM-centered valence and conduction band counts (or explicit `band_range = "lo:hi"`).

### `n_points`, `tolerance_mev` {: .kw data-type='"auto" | int | "<N>x", float (meV)' data-default='"auto", 1.0' #df_npts }
Target downfolded point count $N_{\mu_S}$ and tolerance in `[1.0, 10.0]` meV.

### `mode`, `downfold_rcond` {: .kw data-type='"auto" | "overlap" | "cur", float' data-default='"auto", 1e-8' #df_mode }
Projection mode (`"overlap"` for DFT parents, `"cur"` for QSGW) and $S_{SS}(\bq)$ pseudoinverse cutoff.

### `report_residual`, `residual_refuse_above` {: .kw data-type="bool, float" data-default="false, unset" #df_res }
Optional Frobenius residual $\epsilon_W(\bq)$ diagnostic and abort threshold.

### `write_bse_deck` {: .kw data-type="bool" data-default="true" #df_deck }
Stages a ready-to-run `<output_restart>/lorrax.in` pointing to the compressed bundle.

## Outputs {: #output }

### User outputs (what you inspect or launch from)

<div class="file-list" markdown>

`downfold/downfold.out`
:   Rank-0 run report recording basis reduction ($N_\mu \to N_{\mu_S}$), singular-value diagnostics, optional Frobenius residual $\epsilon_W(\bq)$, timings, and validation commands.

`downfold/lorrax.in`
:   Ready-to-run TOML deck (`write_bse_deck = true`) with resolved absolute paths and clamped valence/conduction band windows for [`lorrax bse`](../drivers/bse/index.md) and [`lorrax exciton-bands`](../drivers/exciton-bands/index.md).

</div>

### Child restart bundle {: #bundle }

These files are managed automatically as an internal cache—do not open or edit them manually:

- `downfold/tmp/interactions.h5`: compressed static-kernel interaction bundle read directly by [`lorrax bse`](../drivers/bse/index.md) (coarse and `kgrid_fine`) and [`lorrax exciton-bands`](../drivers/exciton-bands/index.md). Frequency poles are omitted because downfolded bundles target static-kernel BSE.
- `downfold/tmp/centroids_frac_<N>_downfold.txt`: child $N_{\mu_S}$ orbit-closed interpolation-point table auto-discovered via `downfold/lorrax.in` (same rational/float coordinate format as [`interp_points.dat`](centroids.md#output)).
- `downfold/tmp/zeta.h5` *(optional)*: compressed fitting vectors written automatically only if the parent directory contained `tmp/zeta.h5` (for [`lorrax bsemat`](../drivers/berkeleygw-export.md#bsemat) export).

??? note "Internal HDF5 layout (`downfold/tmp/interactions.h5`)"
    Stores projected `V_qmunu` and `W0_qmunu`, native $Q_{\mathrm{ibz}}$ unfold tables, `W0_lr/` channels, low-$\bG$ slab shells for fine-grid `srlr`, `psi_parent_y`, `enk_full`, covariant head wings, and `downfold_provenance/`.

<span id="refusals"></span>Startup refuses `"overlap"` on QSGW parents, out-of-range band windows, `output_restart == source_restart`, non-orbit-closed tables, or Hermiticity, Schur-fold, and residual-gate failures.
