---
driver: exciton-bands
page: keywords
---

# Input keywords

`bse.exciton_bands` Every command-line flag and input key exciton_bands reads, grouped by what it controls.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="keywords"></div>

Most settings are input keys in the GW input file, the file passed with `-i`. A key is written `key = value`. The path is the `K_POINTS` block of the same file. A few flags stay on the command line. The driver also reads `centroids_file` and `wfn_file` from the GW part of the file, as the [BSE driver](../bse/keywords.md#gw-keys) does.

## Path {: #path }

### `K_POINTS` {: .kw data-type="block" data-default="required" }
The path corners: a line `K_POINTS crystal_b`, the corner count, then one line per corner with three crystal coordinates, a point count and an optional `#label`.

The count on a corner's line is the number of steps from that corner to the next one, as in Quantum ESPRESSO. The count on the last corner is not used. A file without the block stops the run.
{: .kw-details }

### `--q-per-segment` {: .kw data-type="int" data-default="16" }
The least number of $\bQ$ on each segment of the path.

It is a floor, not an override. A segment that the input file gives more points keeps them, and `1` keeps the counts of the input file. A value below 1 is not accepted.
{: .kw-details }

## Bands and energies {: #bands }

These keys mean what they mean in the [BSE driver](../bse/keywords.md#bands). Only the differences are written here.

### `number_val_bands_fine`, `number_cond_bands_fine` {: .kw data-type="int" data-default="required" }
The bands of the BSE, as in the [BSE driver](../bse/keywords.md#bands).

The valence bands are counted down from the occupied count of the WFN. The conduction bands must lie inside the band window of the interpolation, below its guard bands.
{: .kw-details }

### `nval`, `ncond` {: .kw data-type="int" data-default="required" }
The band window of the interpolation: `nval` valence and `ncond` conduction bands around the occupied boundary. It must contain the bands of the BSE.

`number_bands_protected` can replace both keys. The window then holds every occupied band and the conduction bands up to that total, as in [GW](../gw/keywords.md#number_bands_protected). Four or more conduction bands above the BSE bands are advised, and fewer than four, or more than 16, only warn. With `--refit-window zeta` the window must be the GW run's ζ-fit window.
{: .kw-details }

### `eqp_corrections`, `eqp_co_corrections` {: .kw data-type="path" data-default="none: DFT energies" }
Quasiparticle energies from a BerkeleyGW `eqp1.dat`, as in the [BSE driver](../bse/keywords.md#eqp_corrections). Here they change the energies of the hole at $\bk$ and of the electron at $\bk+\bQ$ alike.

With `kgrid_fine` the key is `eqp_co_corrections`, and `eqp_corrections` is not accepted. On a quasiparticle wavefunction `eqp_corrections` is not accepted.
{: .kw-details }

### `band_degeneracy` {: .kw data-type="enum" data-default="strict" }
A band window edge that cuts a degenerate multiplet, as in the [BSE driver](../bse/keywords.md#band_degeneracy). It is checked on the BSE window and on the conduction window of the H-transform, where `snap` only warns.

`degeneracy_tol_ry` is the same-multiplet tolerance, 7.3499e-5 Ry (1 meV). `degeneracy_check_override` means `band_degeneracy = off`, and naming a different `band_degeneracy` as well stops the run.
{: .kw-details }

`strict` `snap` `off`
{: .kw-values }

## Exchange at Q {: #exchange }

How to choose is on the [Overview](index.md#route).

### `--vq-mode` {: .kw data-type="enum" data-default="interp" }
Where the bare interaction $V_\bQ$ of the exchange term comes from when $\bQ$ is not on the k grid.

`interp` is for slabs only. Whether the system is a slab is read from the Coulomb truncation recorded in the ISDF tensor file and from the cell, not from the input file. `refit` works for any system. `ongrid` uses the stored $V_\bQ$ and stops at a $\bQ$ that is not on the grid.
{: .kw-details }

`interp` `refit` `ongrid`
{: .kw-values }

### `--refit-window` {: .kw data-type="enum" data-default="zeta" }
With `refit`, the band window the new ζ is fitted on.

`zeta` is the band window the GW run fitted its ISDF on; the result is checked against the stored $V_\bq$. `bse` is the band window of the input file; the result is checked on the exciton energies at the path points that lie on the grid. `bse` is not accepted with another `--vq-mode`.
{: .kw-details }

`zeta` `bse`
{: .kw-values }

### `--cert-grade` {: .kw data-type="enum" data-default="reference" }
Tolerance of the check of a refit on the exciton energies: `reference` is 0.01 meV and `visualization` is 1.0 meV.

The grade and the worst difference are written to the report, the `.dat` header and the plot. There is no third tolerance.
{: .kw-details }

`reference` `visualization`
{: .kw-values }

## Fine grid {: #fine-grid }

### `kgrid_fine` {: .kw data-type="int[3]" data-default="none: the GW grid" }
A finer $\bk$ grid for the electron–hole sum, `NX NY NZ`, as in the [BSE driver](../bse/keywords.md#fine-grid).

The stored $V_\bq$ of the exchange stays on the GW grid. A nonzero `kgrid_fine_shift` is not accepted.
{: .kw-details }

### `--w-coarse-grid` {: .kw data-type="str" data-default="none" }
`NX,NY,NZ`: sample $W$ on this sub-grid of the BSE grid and interpolate it back for the direct term.

Each axis must divide the BSE grid. On the BSE grid itself it changes nothing. An ISDF tensor file made by [downfold](../../utilities/downfold.md) works when it carries transported `W0_lr` matching $N_{\mu_S}$; a downfolded file lacking `W0_lr` refuses (`GATE srlr_downfold`).
{: .kw-details }

## Full BSE {: #full }

### `full_bse` {: .kw data-type="bool" data-default="false" }
Solve the full BSE at every $\bQ$, with the coupling between excitations at $\bQ$ and de-excitations at $-\bQ$ ([Theory](theory.md#full)). The key is the one of the [BSE driver](../bse/keywords.md#full_bse).

The H-transform then also returns the valence states at $\bk+\bQ$, so `nval` must be at least `number_val_bands_fine`. The solver is set by `full_bse_solver`, in the numerical controls below.
{: .kw-details }

## Output {: #output }

### `--out-prefix` {: .kw data-type="str" data-default="exciton_bands" }
Prefix of `<prefix>.dat`, `<prefix>_continuum.dat`, `<prefix>.png` and of the default report name.

### `--report-file` {: .kw data-type="path" data-default="<prefix>.out" }
Name of the run report.

## Numerical controls {: #numerics }

The defaults serve every run. The controls are listed so that a run can be reproduced.

??? treatment "All numerical controls"
    | Setting | Default | Meaning |
    |---|---|---|
    | `--alpha` | 0.30 | With `interp`: width of the Gaussian split of $v$, in bohr⁻¹. |
    | `--eps-tik` | 1e-4 | With `interp`: relative Tikhonov width applied to the coarse tiles. |
    | `--refit-guard-bands` | 4 | With `refit`: guard bands of the refit's H-transform above the window ζ is fitted on. The WFN must carry them. `0` is a control and fails the tile check. |
    | `--refit-r-chunk` | 2048 | With `refit`: real-space chunk of the pair-density build. Lower it on dense $\bk$ grids to fit device memory. |
    | `--a-band` | top band | Window-relative band whose bandwidth $W_a$ sets the H-transform shoulder width $a = 4W_a$. Set it to a flat conduction band only when the conduction states fall in the compressed shoulder of $f$. |
    | `head_minibz_average` | false | With `interp`: replace the exchange head at finite $\bQ$ by its mini-BZ cell average. It reads `dipole.h5`, named by `dipole_file` and beside the input file by default. It must match the GW run. With `--vq-mode refit` it stops the run, and `ongrid` ignores it. |
    | `linalg` | `local` | Layout of the H-transform eigensolves. `distributed` selects the low-memory eigensolver. |
    | `wfn_fi_q_chunk` | 0 | How many $\bk+\bQ$ points the H-transform diagonalizes at once. `0` means the coarse $\bk$ count. |
    | `htransform_qr_eps` | 1e-3 | Relative pseudo-inverse cutoff of the refit's node Gram. The H-transform basis has no rank tolerance. See [htransform](../../utilities/htransform.md#htransform_qr_eps). |
    | `number_eigenvalues` | 6 | Exciton levels at each $\bQ$. The BSE driver's default is 5. |
    | `davidson_tol_mev`, `solver_max_iter`, `davidson_precond`, `davidson_olsen`, `davidson_eps_shift`, `davidson_margin`, `davidson_margin_tol_mev`, `davidson_m_max` | as in the BSE driver | The eigensolver, as described on the [BSE page](../bse/keywords.md#numerics). A $\bQ$ that reaches `solver_max_iter` stops the run before anything is written. |
    | `full_bse_solver` | `davidson` | With `full_bse`. `davidson` is the structure-preserving block Davidson. `dense` assembles the blocks and solves them on the host, for at most 4096 transitions at each $\bQ$, and is the reference. With `dense`, `davidson_tol_mev`, `solver_max_iter`, `full_bse_instability` and a Davidson key set to a non-default value stop the run. |
    | `full_bse_instability` | `refuse` | With the Davidson, at a $\bQ$ whose stability matrix is not positive definite. `refuse` stops with the lowest eigenvalue. `continue` reports the unstable or non-positive roots and writes the positive roots above them. The dense solve always stops. The report and the `.dat` header give the smallest stability margin on the path. |
    | `sys_dim` | required | Dimension of the Coulomb truncation, 3 for bulk and 2 for a slab. The input file parser requires it, and the H-transform and `--w-coarse-grid` read it. Whether `interp` runs is decided by the Coulomb stamp of the ISDF tensor file and the cell. See [Dependencies](dependencies.md). |
    | `--px`, `--py` | startup mesh | Device mesh over the transition axes. It must be square and use every device. |

## Keys that are not accepted here {: #not-accepted }

These keys of the BSE driver stop the run with a message, because they would change the Hamiltonian this driver solves.

- `qp_rotations_file`: the states at $\bk+\bQ$ are not rotated into the quasiparticle basis.
- `highest_occupied_band`: the band split is the electron count of the WFN.
- `kgrid_fine_shift` other than zero: the list of $\bk+\bQ$ is Γ-centred.
- `local_fields`: the driver solves the screened BSE.

## Renamed and retired {: #retired }

An old name stops the run with a message that gives the new one.

??? treatment "All renamed and retired names"
    | Old | Now |
    |---|---|
    | `--vq-mode both`, `--refit-points` | retired 2026-12-01: run `--vq-mode refit` |
    | `--rerun-check`, `--skip-rerun-check` | retired 2026-12-01: the scan is solved once |
    | `--extra-q` | retired 2026-12-01: add the $\bQ$ to the `K_POINTS` path |
    | `--head-minibz-average`, `--w-head-densify` | retired 2026-12-01: the input key `head_minibz_average`. The key `w_head_densify` has the single value `srlr` and need not be written. |
    | `sigma_freq_debug_output` | not read by this driver since 2026-12-01 |
    | `htransform_rank_multiplier`, `htransform_qrcp_seed` | retired 2026-10-20: the H-transform basis has no rank search (`GATE htransform_qrcp_retired`) |
    | `solver = block_lanczos`, `solver = trlan`, `block_size`, the `lanczos_*` and `trlan_*` keys | retired 2026-11-27: the Davidson is the eigensolver. `solver = davidson` is accepted and changes nothing. |
    | `feast`, the `feast_*` and `gmres_*` keys | retired 2026-11-27: `full_bse = true` |
    | `w_head_densify = c1` or `legacy`, `--w-head-gamma-cell` | retired: `srlr` is the only model |
    | `bse_k_grid` | `kgrid_fine` |
    | `--n-val`, `--n-cond`, `--band-degeneracy`, `--degeneracy-tol-ry`, `--dipole`, `--n-eig`, `--max-iter`, `--davidson-tol-mev` | `number_val_bands_fine`, `number_cond_bands_fine`, `band_degeneracy`, `degeneracy_tol_ry`, `dipole_file`, `number_eigenvalues`, `solver_max_iter`, `davidson_tol_mev` |
    | `--eqp` | `eqp_co_corrections` with `kgrid_fine`, otherwise `eqp_corrections` |
    | `--n-occ` | `highest_occupied_band`, which this driver does not accept |
    | `--solver`, `--block-size` | retired: the Davidson is the only eigensolver |

