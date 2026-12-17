---
driver: exciton-bands
page: keywords
---

# Input keywords

`lorrax exciton-bands` `[bse]` keys in `lorrax.in` and CLI flags.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="keywords"></div>

Shared `[system]`, `[gw]`, and `[bse]` keys live in `lorrax.in` ([`lorrax bse`](../bse/keywords.md)); path sampling, exchange mode, and outputs are CLI flags. Every `--vq-mode` reads `tmp/interactions.h5` without needing `tmp/zeta.h5`.

<span id="path"></span><span id="bands"></span><span id="fine-grid"></span><span id="full"></span>

Momentum path and bands
{: .kw-group }

### `qpath`, `qpath_points` {: .kw data-type="list | table, int" data-default="required, 30" #qpath }
Finite-$\bQ$ path in `[bse]`: high-symmetry labels (`["G", "M", "K", "G"]`), coordinate lists (`[[0, 0, 0, "G", 8], [0.004, 0.004, 0, 20], [0.333333, 0.333333, 0, "K"]]`), or `[bse.qpath]` tables. TOML `[bse] qpath` per-segment counts are honored verbatim (`--q-per-segment`, default `16`, is a floor for legacy INI decks only).

### `nval`, `ncond` {: .kw data-type="int, int" data-default="required" #exb_bands }
Active valence and conduction bands; H-transform requires all valence bands above any semicore gap plus at least 4 protecting conduction bands (`number_cond_bands_coarse`, default `[gw] ncond`).

### `number_eigenvalues` {: .kw data-type="int" data-default="6" #exb_neig }
Lowest exciton eigenvalues converged at each $\bQ$ point.

### `kgrid_fine` {: .kw data-type="int[3]" data-default="GW grid" #exb_kgrid }
Fine `[Nx, Ny, Nz]` $\bk$-mesh for H-transform $\psi_{c,\bk+\bQ}$ and range-split $W(0)$ (excludes `--w-coarse-grid` / `qgrid`).

### `eqp_corrections` {: .kw data-type='"auto" | "dft" | path' data-default='"auto"' #exb_eqp }
Applies `eqp1.dat` (`"dft"` opts out) at both $\bk$ and $\bk+\bQ$; rotated `/qp_rotations` are refused (use `eqp1.dat` or `WFN_qp.h5`).

### `full_bse` {: .kw data-type="bool" data-default="false" #exb_full }
Couples $+\bQ$ to $-\bQ$ beyond TDA ([Theory](theory.md#full)); requires `[gw] nval >= [bse] nval`.

<span id="exchange"></span><span id="output"></span>

Exchange and CLI flags
{: .kw-group }

### `--vq-mode` {: .kw data-type='"interp" | "refit" | "ongrid"' data-default='"interp"' #vq_mode }
Finite-$\bQ$ exchange route: `"interp"` (2D embedded `zeta_vq_lr`), `"refit"` (3D/2D on-the-fly refit), or `"ongrid"` (coarse tiles).

### `--refit-window`, `--cert-grade` {: .kw data-type='"zeta" | "bse", "reference" | "visualization"' data-default='"zeta", "reference"' #refit_window }
Refit band window and on-grid eigenvalue certificate (`0.01` vs. `1.0` meV).

### `--w-coarse-grid` {: .kw data-type="NX,NY,NZ" data-default="qgrid / none" #w_coarse_grid }
Optional sub-grid for range-split $W$ (reads `W0_lr`).

### `-i`, `--out-prefix`, `--report-file`, `--no-plot` {: .kw data-type="path, str, path, flag" data-default="./lorrax.in, exciton_bands, <prefix>.out, false" #cli_io }
Input deck path, output stem, log file path, and option to skip `<prefix>.png` (`--px`/`--py` verify square GPU mesh).

## Expert options {: #numerics }

<span id="not-accepted"></span><span id="retired"></span>
??? note "Expert controls and refusals"
    - **CLI tuning:** `--alpha` (`0.30` bohr⁻¹), `--eps-tik` (`1e-4`), `--refit-guard-bands` (`4`), `--refit-r-chunk` (`2048`), `--a-band` (top band); $\bk+\bQ$ batching uses `LORRAX_WFN_FI_Q_CHUNK` ([`docs/reference/env_vars.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/reference/env_vars.md)).
    - **`[expert]`:** `head_minibz_average` (`false`, `interp` only, reads `onebody.h5`), `band_degeneracy` (`"strict"`), `htransform_qr_eps` (`1e-3`), and shared `davidson_*` / `solver_max_iter` / `full_bse_*` ([BSE keywords](../bse/keywords.md#numerics)).
    - **Refused:** `"box"` truncation, `/qp_rotations`, `highest_occupied_band`, nonzero `kshift_fine`, `spin_channel = "rpa"`, and `kgrid_fine` combined with `--w-coarse-grid` or `head_minibz_average`.
