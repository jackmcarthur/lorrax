# Downfold utility

`lorrax downfold` (`gw.downfold_cli`) Projects a finished GW restart bundle onto a compact BSE-window interpolation-point basis for large-supercell excitons.
{: .page-summary }

<div class="workflow-map" data-driver="downfold" data-page="files"></div>

Full GW demands thousands to tens of thousands of interpolation points $N_\mu$ to resolve deep valence states and hundreds or thousands of empty bands. Optical BSE, by contrast, acts only within a narrow window (`nval`, `ncond`) around the gap. Small unit cells run BSE directly on the GW bundle. **On large supercells, however, full-basis BSE exhausts GPU memory.** `lorrax downfold` projects static $V_\bq$, $W_\bq(0)$, long-range `W0_lr`, and $\bq \to 0$ head wings onto a compact BSE-window basis of $N_{\mu_S} \ll N_\mu$ points, slashing interaction memory and matrix–vector cost by $(N_\mu / N_{\mu_S})^2$. An 8 × 8 MoS₂ supercell drops from $45{,}120$ to $6{,}144$ points—more than 50× smaller.
{: .lead }

## How it works {: #what }

<figure class="flowchart" markdown>
[![Downfolding V and W to fewer interpolation points](../assets/figures/d1.png)](../assets/figures/d1.png)
<figcaption markdown="span"><strong>Fig. D1.</strong> Streaming one $\bq \in Q_{\mathrm{ibz}}$ at a time, downfolding solves $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ on the BSE window (shown here for the CUR subset route) and projects $V$, $W(0)$, <code>W0_lr</code>, and covariant head wings into <code>downfold/tmp/interactions.h5</code>.</figcaption>
</figure>

Downfolding reads `tmp/interactions.h5` directly—**no `tmp/zeta.h5` is needed**, because `W0_lr` and low-$\bG$ slab shells live inside it. Under `mode = "auto"`, LORRAX chooses `"overlap"` for DFT parents (generating fresh orbit-closed BSE points from `WFN.h5`) or `"cur"` for QP-rotated QSGW parents (selecting an orbit-closed subset of the parent points). Streaming one $\bq$ at a time within bounded device memory, it builds $T_\bq = S_{SS}(\bq)^+ S_{SL}(\bq)$ with singular-value cutoff `downfold_rcond = 1e-8`, then projects $V_S = T_\bq V_L T_\bq^\dagger$, $W_S = T_\bq W_L T_\bq^\dagger$, $\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$, and the head wings while preserving the $\bq \to 0$ Schur fold. On any new material, check a quick coarse-grid BSE against the parent: the lowest exciton energies $\Omega_S$ should agree within **1–2 meV**.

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

<span id="mu-small"></span>For DFT parents, `n_points = "auto"` at `tolerance_mev = 1.0` sizes $N_{\mu_S}$ from the BSE-window density ([count rule](../theory/centroid-selection.md#cs-count)), omitting semicore states. Explicit integers, `"<N>x"` multipliers (in `"overlap"` mode), or a precomputed `centroids_file_small` also work; QSGW (`"cur"`) accepts an integer or `"auto"`.

| `[downfold]` key | Default | Purpose |
|---|---|---|
| `output_restart`, `source_restart` | `"downfold"`, `"."` | Child and parent directories (must differ). |
| `nval`, `ncond` | `[bse]` | VBM-centered window (or `band_range = "lo:hi"`). |
| `n_points`, `tolerance_mev` | `"auto"`, `1.0` | Target $N_{\mu_S}$ and calibrated `[1.0, 10.0]` meV tolerance. |
| `mode`, `downfold_rcond` | `"auto"`, `1e-8` | `"overlap"` or `"cur"`; $S_{SS}(\bq)$ pseudoinverse cutoff. |
| `report_residual`, `residual_refuse_above` | `false`, unset | Frobenius residual $\epsilon_W(\bq)$ diagnostic and commit gate. |
| `write_bse_deck` | `true` | Stage ready-to-run `<output_restart>/lorrax.in`. |

## Outputs {: #output }

`lorrax downfold` writes `downfold/tmp/interactions.h5`, the child interpolation-point table in `downfold/tmp/`, `downfold/downfold.out` (rank diagnostics, timings, and validation commands), and a ready-to-run `downfold/lorrax.in` with resolved absolute paths and clamped bands for [`lorrax bse`](../drivers/bse/index.md) and [`lorrax exciton-bands`](../drivers/exciton-bands/index.md).

### Child restart bundle {: #bundle }

`downfold/tmp/interactions.h5` holds projected `V_qmunu` and `W0_qmunu`, native $Q_{\mathrm{ibz}}$ unfold tables, `W0_lr/` channels, low-$\bG$ slab shells for fine-grid `srlr`, `psi_parent_y`, `enk_full`, covariant head wings, and `downfold_provenance/`. Frequency poles are omitted because downfolded bundles target static-kernel BSE; if a parent `tmp/zeta.h5` is present, it is compressed alongside automatically. <span id="refusals"></span>Startup refuses `"overlap"` on QSGW parents, out-of-range band windows, `output_restart == source_restart`, unknown keys, non-orbit-closed tables, or Hermiticity, Schur-fold, and residual-gate failures.
