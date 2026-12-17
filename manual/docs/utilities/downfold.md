# Downfold utility

`lorrax downfold` Projects a finished GW restart bundle onto a compact BSE-window interpolation-point basis for large-supercell excitons.
{: .page-summary }

<div class="workflow-map" data-driver="downfold" data-page="files"></div>

GW represents $W$ on thousands to tens of thousands of interpolation points $N_{\mu_L}$ so it can resolve pair densities spanning deep valence states and hundreds or thousands of empty bands (`number_bands`). Optical BSE, by contrast, acts only on a narrow band window (`nval`, `ncond`) around the gap. **Critically, $W$ on the large GW subspace ($W_L$) and $W$ on the small BSE subspace ($W_S$) are different operators living on different interpolation bases:** you cannot simply slice rows out of $W_L$, and keeping $W_L$ directly in BSE blows up BSE's GPU-resident fine-grid $W_\bR$ array ($8 N_k^{\mathrm{fi}} N_\mu^2 / P$ bytes/GPU). `lorrax downfold` constructs the genuinely smaller projected operator $W_S = T_\bq W_L T_\bq^\dagger$ on $N_{\mu_S} \ll N_{\mu_L}$ points trained solely on the BSE window—preserving exact BSE matrix elements to $< 1\;\text{meV}$ while slashing BSE GPU memory and matvec cost by $(N_{\mu_L} / N_{\mu_S})^2$ (on an 8 × 8 MoS₂ supercell, $45{,}120 \to 6{,}144$ points cuts $W$ memory by over 50×).
{: .lead }

## How it works {: #what }

<figure class="flowchart" markdown>
[![Downfolding V and W to fewer interpolation points](../assets/figures/d1.png)](../assets/figures/d1.png)
<figcaption markdown="span"><strong>Fig. D1.</strong> Streaming one $\bq \in Q_{\mathrm{ibz}}$ at a time, downfolding solves $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ on the BSE window (shown here for the CUR subset route) and projects $V$, $W(0)$, long-range screening, and covariant head wings into <code>downfold/tmp/interactions.h5</code>.</figcaption>
</figure>

Downfolding reads `tmp/interactions.h5` directly—**no `tmp/zeta.h5` is needed**, because long-range screening and low-$\bG$ slab shells live inside it. Why the two $W$ matrices differ is immediate from the projection: $W_L(\mu,\nu)$ resolves pair products $\psi_{m\bk}^*(\br_\mu)\psi_{n\bk+\bq}(\br_\mu)$ across all GW bands (hundreds to thousands), whereas $W_S(\alpha,\beta)$ only needs to resolve the much lower-rank space of pair products inside the BSE window (`nval` + `ncond`). Under `mode = "auto"`, LORRAX picks `"overlap"` for both DFT ($G_0W_0$) parents and QSGW parents whenever `sigma_mnk.h5` (`/qp_rotations`) or matching `WFN_qp.h5` is present (generating fresh orbit-closed BSE points in the DFT or rotated QSGW eigenbasis), falling back to accuracy-sized `"cur"` only if no rotation artifact is available. Streaming one $\bq$ at a time within bounded device memory, it solves $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ with singular-value cutoff `downfold_rcond = 1e-8`, then forms $V_S = T_\bq V_L T_\bq^\dagger$, $W_S = T_\bq W_L T_\bq^\dagger$, $\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$, and the head wings while preserving the $\bq \to 0$ Schur fold. On any new material, check a quick coarse-grid BSE against the parent: the lowest exciton energies $\Omega_S$ should agree within **1–2 meV** (typically $< 0.1\;\text{meV}$).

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

<span id="mu-small"></span>In `"overlap"` mode (both $G_0W_0$ and QSGW with `sigma_mnk.h5`), `n_points = "auto"` at `tolerance_mev = 1.0` sizes $N_{\mu_S}$ from the BSE-window density ([count rule](../theory/centroid-selection.md#cs-count)), omitting semicore states; explicit integers, `"<N>x"` multipliers, or a precomputed `centroids_file_small` also work. In `"cur"` mode, `n_points = "auto"` sizes by the cancellation-free BSE observable residual and fails closed (`downfold_cur_auto_accuracy_unmet`) if no parent subset meets `tolerance_mev`—switch to `mode = "overlap"` or pass an explicit `n_points`.

### `output_restart`, `source_restart` {: .kw data-type="path, path" data-default='"downfold", "."' #df_dirs }
Output child bundle directory and parent GW directory (must differ).

### `nval`, `ncond` {: .kw data-type="int, int" data-default="[bse]" #df_bands }
VBM-centered valence and conduction band counts (or explicit `band_range = "lo:hi"`).

### `n_points`, `tolerance_mev` {: .kw data-type='"auto" | int | "<N>x", float (meV)' data-default='"auto", 1.0' #df_npts }
Target downfolded point count $N_{\mu_S}$ and tolerance in `[1.0, 10.0]` meV.

### `mode`, `downfold_rcond` {: .kw data-type='"auto" | "overlap" | "cur", float' data-default='"auto", 1e-8' #df_mode }
Projection mode (`"overlap"` for DFT and rotated-orbital QSGW parents; `"cur"` for parent-subset projection) and $S_{SS}(\bq)$ pseudoinverse cutoff.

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

<span id="refusals"></span>Startup refuses `"overlap"` on a QP-rotated parent lacking both `WFN_qp.h5` and `sigma_mnk.h5`, out-of-range band windows, `output_restart == source_restart`, non-orbit-closed tables, or Hermiticity, Schur-fold, CUR accuracy-target, and residual-gate failures.
