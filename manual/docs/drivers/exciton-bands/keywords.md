---
driver: exciton-bands
page: keywords
---

# Input keywords

`lorrax exciton-bands` (`bse.exciton_bands`) Input keys in `lorrax.in` and command-line flags for finite-$\bQ$ exciton bands.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="keywords"></div>

Physics settings come from `[system]`, `[gw]`, and `[bse]` in `lorrax.in` (TOML syntax; `lorrax.toml` also accepted), shared with [`lorrax bse`](../bse/keywords.md) (legacy INI decks with `K_POINTS crystal_b` remain supported). Path sampling, finite-$\bQ$ exchange route, and output controls are set on the command line.

## Momentum path {: #path }

Required
{: .kw-group }

### `qpath` {: .kw data-type="table" data-default="required" }
Exciton momentum path inside `[bse]` of `lorrax.in` (replacing legacy `K_POINTS crystal_b`). Three equivalent forms are supported:

- **High-symmetry labels** (hexagonal and $\Gamma$ points): `qpath = { points = ["G", "M", "K", "G"], n_per_segment = 16 }`, recognizing `G`, `GAMMA`, `Γ`, `M`, `K`, `A`, `H`, and `L`.
- **Explicit crystal coordinates:** `qpath = { coords = [[0, 0, 0], [0.5, 0, 0]], labels = ["G", "X"], n_per_segment = 16 }`, or `counts = [n1, ..., 1]` with one entry per corner matching `coords`.
- **Per-segment list:** `qpath = { segments = [{ k = [0, 0, 0], n = 8, label = "G" }, { k = [0.5, 0, 0], n = 1, label = "X" }] }`.
{: .kw-details }

Optional
{: .kw-group }

### `--q-per-segment` {: .kw data-type="int" data-default="16" }
Minimum number of $\bQ$ points per segment ($\ge 1$). This acts as a floor without shrinking denser segments; pass `--q-per-segment 1` to keep the exact segment counts written in `qpath` (required for `--vq-mode ongrid` when corners lie on the grid).

## Bands, grid, and screening {: #bands }

<span id="fine-grid"></span><span id="full"></span>

### `nval` {: .kw data-type="int" data-default="required" }
Active valence bands below the WFN's `ifmax` (legacy `[bse] number_val_bands` is retired in TOML).

### `ncond` {: .kw data-type="int" data-default="required" }
Active conduction bands above `ifmax` (legacy `[bse] number_cond_bands` is retired in TOML). The GW H-transform window (`[gw] nval` and `ncond`, or `number_bands_protected`) must enclose the BSE window, with at least four conduction guard bands recommended above `[bse] ncond`.

### `number_eigenvalues` {: .kw data-type="int" data-default="6" }
Number of lowest exciton branches solved at each $\bQ$ (defaults to `6`, compared to `5` in `lorrax bse`).

### `eqp_corrections` {: .kw data-type="str | bool" data-default="none (DFT)" }
Diagonal quasiparticle energies (`"auto"` or `"eqp1.dat"`) applied both to holes at $\bk$ and to the H-transform Hamiltonian for shifted conduction states at $\bk + \bQ$. Rotated QSGW wavefunctions from `sigma_mnk.h5` (`/qp_rotations`, or legacy `qp_wfn_rotations.h5`) are not supported here; full QSGW exciton bands require a GW bundle built directly from `WFN_qp.h5`.

### `kgrid_fine` {: .kw data-type="int[3]" data-default="GW grid" }
Fine electron–hole grid `[Nx, Ny, Nz]` onto which bands and static $W(0)$ are interpolated in memory. Nonzero `kshift_fine` is refused, `kgrid_fine` cannot be combined with `--w-coarse-grid` / `[bse] qgrid` (`GATE exb_kgrid_fine_w_coarse_grid`) or `head_minibz_average = true` (`GATE exb_kgrid_fine_head_minibz`), and bare exchange tiles $V_\bq$ remain on the coarse GW grid.

### `qgrid` {: .kw data-type="int[3]" data-default="unset" }
Default coarse sub-grid `[Nx, Ny, Nz]` used when `--w-coarse-grid` is not passed explicitly (each axis must divide the BSE grid; cannot be combined with `kgrid_fine`).

### `full_bse` {: .kw data-type="bool" data-default="false" }
Couple excitations at $+\bQ$ to de-excitations at $-\bQ$ ([Theory](theory.md#full)). Because the antiresonant block requires valence states at $\bk + \bQ$, `[gw] nval` must be at least `[bse] nval`. Both TDA and full BSE apply exchange in fused factorized form directly from $V_\bQ$.

## Exchange at Q {: #exchange }

See the [Overview](index.md#route) for guidance on choosing a route. All three routes run directly from `tmp/interactions.h5` without needing `tmp/zeta.h5`.

### `--vq-mode` {: .kw data-type="enum" data-default="interp" }
How $V_\bQ$ is obtained at momenta off the coarse exchange grid. Choose `interp` for 2D slabs (reads embedded `zeta_vq_lr` in `tmp/interactions.h5`), `refit` for any dimensionality (reads embedded fit metadata in `tmp/interactions.h5`), or `ongrid` to read stored coarse tiles directly and stop if any $\bQ$ lies off the grid.

`interp` `refit` `ongrid`
{: .kw-values }

### `--refit-window` {: .kw data-type="enum" data-default="zeta" }
Under `--vq-mode refit`, selects whether $\zeta_\bQ$ is fitted on the full GW $\zeta$-fit window with `zeta` or on the active input window with `bse`.

`zeta` `bse`
{: .kw-values }

### `--cert-grade` {: .kw data-type="enum" data-default="reference" }
Under `--vq-mode refit`, sets the maximum allowed on-grid exciton eigenvalue difference against stored $V_\bQ$: `0.01` meV for `reference` or `1.0` meV for `visualization`.

`reference` `visualization`
{: .kw-values }

## Output and CLI flags {: #output }

| Flag | Default | Meaning |
|---|---|---|
| `-i`, `--input` | `./lorrax.in` via `lorrax exciton-bands` | Path to `lorrax.in` (or legacy INI deck; required when invoking `python -m bse.exciton_bands` directly). |
| `--w-coarse-grid` | `[bse] qgrid` or none | `NX,NY,NZ` sub-grid to decimate and `srlr`-densify $W$ for testing coarse-$W$ accuracy. Works natively on downfolded bundles that include `W0_lr`, and stops with an error if `W0_lr` is absent. |
| `--out-prefix` | `exciton_bands` | Prefix for `<prefix>.dat`, `<prefix>_continuum.dat`, `<prefix>.png`, and the default report `<prefix>.out`. |
| `--no-plot` | `false` | Skip generating `<prefix>.png` while still writing the data tables. |
| `--report-file` | `<prefix>.out` | Path for the run report. |
| `--px`, `--py` | startup mesh | Assert square 2D processor-grid dimensions (`px == py`, `px * py == ranks`). |

## Expert and numerical controls {: #numerics }

Place low-level deck overrides in `[expert]` of `lorrax.in`. `[system] coulomb_truncation` (`"none"` for 3D bulk or `"slab"` for 2D slabs; legacy INI `sys_dim = 3` or `2`) is required; `"box"` is refused (`GATE sys_dim_unsupported`). Dense linear algebra routing for H-transform eigensolves is automatic, and fine $\bk+\bQ$ batching overrides use [`LORRAX_WFN_FI_Q_CHUNK`](../../using/environment.md#memory).

??? treatment "All CLI tuning and `[expert]` controls"
    | Setting | Default | Meaning |
    |---|---|---|
    | `--alpha`, `--eps-tik` | `0.30` bohr⁻¹, `1e-4` | Gaussian range-split width and relative Tikhonov filter for `--vq-mode interp`. |
    | `--refit-guard-bands` | `4` | Extra guard bands read from `WFN.h5` above the refit window under `--vq-mode refit`. |
    | `--refit-r-chunk` | `2048` | Real-space chunk size for pair-density construction during refitting (lower to reduce memory). |
    | `--a-band` | top window band | Window-relative band whose bandwidth $W_a$ sets the H-transform shoulder width $a = 4W_a$. |
    | `head_minibz_average` | `false` | Under `interp`, replace the finite-$\bQ$ exchange head by its mini-BZ average using `onebody.h5` (`/dipole`, or legacy `dipole.h5`; must match GW, unsupported with `refit`, and refused with `kgrid_fine` via `GATE exb_kgrid_fine_head_minibz`). |
    | `band_degeneracy`, `degeneracy_tol_ry` | `"strict"`, `7.3499e-5` Ry | Multiplet boundary check on BSE and H-transform windows (`snap` widens the BSE window and warns on the H-transform window). |
    | `htransform_qr_eps` | `1e-3` | Nodal Gram cutoff for H-transform band interpolation ([htransform](../../utilities/htransform.md#htransform_qr_eps)). |
    | `davidson_*`, `solver_max_iter`, `full_bse_solver`, `full_bse_instability` | same as BSE | Eigensolver controls ([BSE keywords](../bse/keywords.md#numerics)); reaching `solver_max_iter` at any $\bQ$ stops before writing outputs. |

## Unsupported and retired options {: #not-accepted }

The driver stops at startup (`deck_settings`) on combinations that alter the shifted-$\bk$ Hamiltonian or conflict with `kgrid_fine` densification:

- **Rotated QSGW wavefunctions (`qp_rotations_file` / `sigma_mnk.h5` `/qp_rotations`) and `highest_occupied_band` (`GATE exb_unserved_key`):** shifted conduction states at $\bk + \bQ$ are interpolated from the stored wavefunctions rather than rotated into the QSGW basis, and the valence/conduction split is taken directly from the electron count of `WFN.h5`.
- **Nonzero `kshift_fine`:** the shifted momentum list $\bk + \bQ$ assumes a $\Gamma$-centered BSE grid.
- **`spin_channel = "rpa"` (`local_fields`):** the exciton-bands driver always solves the screened BSE.
- **`kgrid_fine` with `--w-coarse-grid` / `[bse] qgrid` (`GATE exb_kgrid_fine_w_coarse_grid`):** `kgrid_fine` densifies coarse $W$ directly into $\bR$-space in Stage 1 and drops $W_\bq$, leaving no fine $W_\bq$ to sub-sample.
- **`kgrid_fine` with `head_minibz_average = true` (`GATE exb_kgrid_fine_head_minibz`):** the tensor head reads coarse-grid velocity dipoles and cannot supply fine-grid dipoles.
- **Mismatched full-BSE keys (`GATE exb_full_bse_key`):** `full_bse_solver` and `full_bse_instability` require `full_bse = true`, and `full_bse_solver = "dense"` refuses `full_bse_instability`, `davidson_tol_mev`, and `solver_max_iter`.

<span id="retired"></span>Retired flags and deck keys (`--vq-mode both`, `--refit-points`, `--extra-q`, `--rerun-check`, `linalg`, `wfn_fi_q_chunk`, `w_head_densify`, `[bse] number_val_bands`/`number_cond_bands`, `feast*`, `trlan_*`, `lanczos_*`, and `htransform_rank_multiplier`) stop with a message naming their supported replacements.
