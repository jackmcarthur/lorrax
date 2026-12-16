---
driver: exciton-bands
page: keywords
---

# Input keywords

`lorrax exciton-bands` (`bse.exciton_bands`) `[bse]` keys in `lorrax.in` and CLI flags.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="keywords"></div>

Shared `[system]`, `[gw]`, and `[bse]` keys live in `lorrax.in` ([`lorrax bse`](../bse/keywords.md)); path sampling, exchange, and outputs are CLI flags.

## Momentum path {: #path }

### `qpath`, `qpath_points` {: .kw data-type="list | table, int" data-default="required, 30" }
Finite-$\bQ$ path in `[bse]`:

- **Labels** (`G`/`GAMMA`/`Γ`, `M`, `K`, `A`, `H`, `L`): `qpath = ["G", "M", "K", "G"]`, `qpath_points = 30`.
- **Coordinates:** `qpath = [[0, 0, 0, "G"], [0.003, 0.003, 0], [0.333333, 0.333333, 0, "K"]]` (`[kx, ky, kz, "Label"?, n_pts?]`).
- **Table (`[bse.qpath]`):** `segments = [{ k = [0, 0, 0], n = 8, label = "G" }, ...]` (default `16`/seg) or `coords`/`labels`/`counts`.

`--q-per-segment` (default `16`) floors per-segment counts; pass `1` for exact deck counts (`ongrid` or near-$\Gamma$ steps).

## Bands, grid, and screening {: #bands }

<span id="fine-grid"></span><span id="full"></span>

| `[bse]` key | Default | Role |
|---|---|---|
| `nval`, `ncond` | required | Active bands; H-transform needs **all valence** plus $\ge 4$ protecting conduction bands. |
| `number_cond_bands_coarse` | `[gw] ncond` | Coarse conduction window for H-transform ($\ge$ `ncond + 4`). |
| `number_eigenvalues` | `6` | Lowest exciton roots per $\bQ$. |
| `eqp_corrections` | `"auto"` | Applies `eqp1.dat` (`"dft"` opts out) to $\bk$ and $\bk+\bQ$; rotated `/qp_rotations` refused (use `eqp1.dat` or `WFN_qp.h5`). |
| `kgrid_fine` | GW grid | Fine `[Nx, Ny, Nz]` mesh for H-transform and range-split $W(0)$. |
| `qgrid` | unset | Sub-grid default for `--w-coarse-grid` (excludes `kgrid_fine`). |
| `full_bse` | `false` | Couples $+\bQ$ to $-\bQ$ ([Theory](theory.md#full)); needs `[gw] nval >= [bse] nval`. |

## Exchange and CLI flags {: #exchange }

<span id="output"></span>Every `--vq-mode` reads `tmp/interactions.h5` without `tmp/zeta.h5` ([Overview](index.md#route)).

| Flag | Default | Meaning |
|---|---|---|
| `-i`, `--input` | `./lorrax.in` | Deck path. |
| `--vq-mode` | `interp` | `interp` (2D `zeta_vq_lr`), `refit` (3D/2D refit), or `ongrid` (coarse tiles). |
| `--refit-window`, `--cert-grade` | `zeta`, `reference` | Window (`zeta` \| `bse`) and on-grid gate (`0.01` vs `1.0` meV). |
| `--w-coarse-grid` | `qgrid`/none | `NX,NY,NZ` sub-grid for range-split $W$ (needs `W0_lr`). |
| `--out-prefix`, `--report-file`, `--no-plot` | `exciton_bands`, `<prefix>.out`, `false` | Output stem, report path, and skip `<prefix>.png`. |
| `--px`, `--py` | startup mesh | Assert square 2D GPU mesh (`px == py`). |

## Expert controls and refusals {: #numerics }

<span id="not-accepted"></span><span id="retired"></span>Requires `[system] coulomb_truncation` `"none"` or `"slab"` (`"box"` refused); $\bk+\bQ$ batching uses [`LORRAX_WFN_FI_Q_CHUNK`](../../using/environment.md#memory).

- **CLI tuning:** `--alpha` (`0.30` bohr⁻¹), `--eps-tik` (`1e-4`), `--refit-guard-bands` (`4`), `--refit-r-chunk` (`2048`), `--a-band` (top band).
- **`[expert]`:** `head_minibz_average` (`false`, `interp` only, reads `onebody.h5`), `band_degeneracy` (`"strict"`), `htransform_qr_eps` (`1e-3`), and shared `davidson_*` / `solver_max_iter` / `full_bse_*` ([BSE keywords](../bse/keywords.md#numerics)).
- **Refused & retired:** `/qp_rotations`, `highest_occupied_band`, nonzero `kshift_fine`, `spin_channel = "rpa"`, `kgrid_fine` with `--w-coarse-grid` or `head_minibz_average`, and retired aliases (`number_val_bands`, `number_cond_bands`, `--vq-mode both`, `feast*`, `lanczos_*`).
