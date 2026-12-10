---
driver: exciton-bands
page: keywords
---

# Input keywords

`bse.exciton_bands` Input keys in `lorrax.toml` and CLI flags for finite-$\bQ$ exciton bands.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="keywords"></div>

Physics settings come from `[system]`, `[gw]`, and `[bse]` in `lorrax.toml` (shared with [`bse.bse_jax`](../bse/keywords.md); legacy INI decks with `K_POINTS crystal_b` remain supported). Path sampling, exchange route, and output controls are CLI flags.

## Momentum path {: #path }

Required
{: .kw-group }

### `qpath` {: .kw data-type="table" data-default="required" }
Exciton momentum path in `[bse]` of `lorrax.toml` (replaces legacy `K_POINTS crystal_b`). Three forms are accepted:

- **High-symmetry labels** (hexagonal / $\Gamma$): `qpath = { points = ["G", "M", "K", "G"], n_per_segment = 16 }` (labels `G`/`GAMMA`/`Γ`, `M`, `K`, `A`, `H`, `L`).
- **Explicit crystal coordinates:** `qpath = { coords = [[0,0,0], [0.5,0,0]], labels = ["G", "X"], n_per_segment = 16 }` (or `counts = [n1, ..., 1]`, one entry per corner matching `coords`).
- **Per-segment list:** `qpath = { segments = [{ k = [0,0,0], n = 8, label = "G" }, { k = [0.5,0,0], n = 1, label = "X" }] }`.
{: .kw-details }

Optional
{: .kw-group }

### `--q-per-segment` {: .kw data-type="int" data-default="16" }
Minimum number of $\bQ$ points per segment ($\ge 1$). Acts as a floor without shrinking denser segments; pass `1` to keep exact counts from `qpath`.

## Bands, grid, and screening {: #bands }

<span id="fine-grid"></span><span id="full"></span>

### `nval`, `ncond`, `number_eigenvalues` {: .kw data-type="int" data-default="required / required / 6" }
Active BSE valence/conduction bands (counted from the WFN's `ifmax`) and levels solved at each $\bQ$ (default `6`, vs `5` in `bse.bse_jax`).

`[gw] nval` and `ncond` (or `number_bands_protected`) set the H-transform interpolation window, which must contain the BSE window with $\ge 4$ conduction guard bands recommended above `ncond`.
{: .kw-details }

### `eqp_corrections` {: .kw data-type="str | bool" data-default="none (DFT)" }
Diagonal QP energies (`"auto"` or `"eqp1.dat"`) applied to both holes at $\bk$ and H-transform conduction states at $\bk + \bQ$. `qp_wfn_rotations.h5` is not supported here; full QSGW exciton bands require a GW bundle built from `WFN_qp.h5`.

### `kgrid_fine`, `qgrid` {: .kw data-type="int[3]" data-default="GW grid / unset" }
`kgrid_fine = [Nx, Ny, Nz]` densifies bands and $W$ onto a finer electron–hole grid (nonzero `kshift_fine` is not accepted; $V_\bq$ stays on the coarse GW grid). `qgrid = [Nx, Ny, Nz]` sets the default sub-grid for `--w-coarse-grid` (each axis must divide the BSE grid).

### `full_bse` {: .kw data-type="bool" data-default="false" }
Couple excitations at $\bQ$ to de-excitations at $-\bQ$ ([Theory §1.2](theory.md#full)). Requires `[gw] nval` $\ge$ `[bse] nval` so the H-transform also provides valence states at $\bk + \bQ$.

## Exchange at Q {: #exchange }

See [Overview](index.md#route) for choosing a route.

### `--vq-mode` {: .kw data-type="enum" data-default="interp" }
How $V_\bQ$ is obtained off the coarse grid: `interp` (2D slabs only, using `[system] coulomb_truncation` / bundle metadata), `refit` (any dimension), or `ongrid` (stored tiles only; stops if any $\bQ$ is off-grid).

`interp` `refit` `ongrid`
{: .kw-values }

### `--refit-window`, `--cert-grade` {: .kw data-type="enum" data-default="zeta / reference" }
With `refit`: fit $\zeta_\bQ$ on the GW $\zeta$-fit window (`zeta`) or the input window (`bse`), and hold on-grid eigenvalue certification to `reference` (0.01 meV) or `visualization` (1.0 meV).

## Output and CLI flags {: #output }

| Flag | Default | Meaning |
|---|---|---|
| `-i`, `--input` | required | Path to `lorrax.toml` (or legacy INI deck). |
| `--w-coarse-grid` | `[bse] qgrid` or none | `NX,NY,NZ` sub-grid to decimate and `srlr`-densify $W$ for testing coarse-$W$ accuracy. Works on downfolded bundles containing `W0_lr`. |
| `--out-prefix` | `exciton_bands` | Prefix for `<prefix>.dat`, `<prefix>_continuum.dat`, `<prefix>.png`, and default report `<prefix>.out`. |
| `--no-plot` | `false` | Skip generating `<prefix>.png` (still writes `.dat` and `_continuum.dat`). |
| `--report-file` | `<prefix>.out` | Run report path. |
| `--px`, `--py` | startup mesh | Square 2D device-mesh assertion. |

## Expert and numerical controls {: #numerics }

??? treatment "All CLI tuning and `[expert]` controls"
    | Setting | Default | Meaning |
    |---|---|---|
    | `--alpha`, `--eps-tik` | `0.30` bohr⁻¹, `1e-4` | Gaussian Coulomb split width and relative Tikhonov filter for `--vq-mode interp`. |
    | `--refit-guard-bands`, `--refit-r-chunk` | `4`, `2048` | Guard bands above the refit window (WFN must contain them) and real-space chunk size for pair-density builds (lower to cut memory). |
    | `--a-band` | top window band | Window-relative band setting the H-transform shoulder width $a = 4W_a$. |
    | `head_minibz_average` | `false` | Under `interp`, replace the $\bQ$-exchange head with its mini-BZ average using `dipole.h5` (must match GW; not supported with `refit`). |
    | `band_degeneracy`, `degeneracy_tol_ry` | `"strict"`, `7.3499e-5` Ry | Multiplet boundary check on BSE and H-transform windows (`snap` widens BSE window, warns on H-transform). |
    | `linalg`, `wfn_fi_q_chunk`, `htransform_qr_eps` | `"local"`, `0`, `1e-3` | H-transform eigensolver layout (`local` \| `distributed`), $\bk+\bQ$ batch size, and refit node Gram cutoff (`refit_rcond`). |
    | `davidson_*`, `solver_max_iter`, `full_bse_solver`, `full_bse_instability` | same as BSE | Eigensolver controls ([BSE keywords](../bse/keywords.md#numerics)). Stops before writing if any $\bQ$ fails to converge. |

Requires `[system] coulomb_truncation` (`"none"`, `"slab"`, `"box"`; legacy INI `sys_dim`).

## Unsupported and retired options {: #not-accepted }

<span id="retired"></span>`qp_rotations_file`, `highest_occupied_band`, nonzero `kshift_fine`, and `spin_channel = "rpa"` (`local_fields`) stop with an error. Obsolete CLI/deck options (`--vq-mode both`, `--refit-points`, `--extra-q`, `--rerun-check`, `feast*`, `trlan_*`, `lanczos_*`, `htransform_rank_multiplier`, `w_head_densify = c1/legacy`) stop and report their replacements.
