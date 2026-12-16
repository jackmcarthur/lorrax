# Interpolation points

`lorrax interp-points` (`centroid.kmeans_cli`) Selects the $N_\mu$ real-space ISDF interpolation points using weighted k-means and off-grid Coulomb refinement.
{: .page-summary }

<div class="workflow-map" data-driver="centroids" data-page="files"></div>

This utility chooses the $N_\mu$ real-space interpolation points $\br_\mu$ (historically called centroids, as in the `[centroids]` deck table) that the ISDF fit uses to compress pair densities,
{: .lead }

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

In normal GW workflows you rarely need to run `lorrax interp-points` separately: setting `restart = "do_preprocessing"` in `[gw]` generates missing interpolation points and `onebody.h5` automatically before Stage 1. Run `lorrax interp-points` standalone when you want to tune `--tolerance`, inspect `interp_points.out`, or reuse one point table across multiple GW decks. Because the points are generated in closed orbits of the crystal space group, degenerate quasiparticle levels stay degenerate and downstream GW and BSE runs stay on the irreducible $\bk$ and $\bq$ wedges.

<div class="glance" markdown>

Invoke
:   `lorrax interp-points -i lorrax.toml` (aliases `lorrax-interp-points`, `lorrax-centroids`, `python -m centroid.kmeans_cli`)

Reads
:   `lorrax.toml` (`-i`), `WFN.h5`

Writes
:   `interp_points.dat` (or `interp_points_current.dat`), `interp_points.out`

Channel
:   `scalar` (charge, default) · `current` (4-component Dirac current for `relativity = "4c"`)

</div>

## How it works {: #what }

By default (`n_centroids = "auto"` and `--refine auto`), you do not have to guess a point count or tune clustering parameters. LORRAX reads `WFN.h5` and `lorrax.toml`, resolves the left and right pair-density band windows, estimates $N_\mu$ from the wavefunction densities, seeds $N_\mu$ orbit-closed points with periodic orbit-summed weighted k-means (on the occupied charge density for 3D bulk, or on a vacuum-masked full-window pair-density weight for low-dimensional slabs), and refines whole symmetry orbits off the FFT grid to minimize the Coulomb energy of the pair-density error ([Interpolation-point selection](../theory/centroid-selection.md)).

Off-grid Coulomb refinement runs the Gen-2 face-sharded (`FACE`) solver with `SphereBoxPlan`-backed exponential-of-semicircle interpolation (`FACE_NUFFT`), balanced Strong-Wolfe L-BFGS, row-sharded band sketches (`ShardedCarriedBands`), and exact real TRIM `dpotrf`/`dpotrs` under time-reversal symmetry. It descends on 4 Coulomb probes per $\bq$ and scores each finished charge-channel seed out-of-sample with **8 validation probes** on the exact bands within 10 eV of the gap.

Always pass `-i lorrax.toml` so LORRAX knows your GW conduction window (`ncond`) and Coulomb truncation (`coulomb_truncation`). The left window $L$ covers all occupied bands plus `ncond`, while the right window $R$ covers all bands in `WFN.h5`. Omitting `-i` widens $L$ to every band and disables Coulomb refinement.

Off-grid refined tables work across **both** the charge channel and the four-component Dirac transverse-current channel (`--density-mode current` on spinor `WFN.h5`), and downstream across scalar, 2c spinor, and 4c relativistic GW, BSE (including fine-grid interpolation, exciton bands, and BerkeleyGW exports), downfolding, and the H-transform. Only metals, 0D boxes, non-uniform $\bk$-grids, or explicit `--refine none` fall back to oversampled FFT-grid selection pruned by sketched QR in whole orbits.

## Running {: #run }

=== "Local"
    ```bash
    lorrax interp-points -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax-run lorrax interp-points -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m centroid.kmeans_cli -i lorrax.toml
    ```

In most workflows you add an optional `[centroids]` block (or rely on the defaults) in the same `lorrax.toml` used for GW:

```toml
[system]
coulomb_truncation = "none"     # "none" (3D bulk) or "slab" (2D)
kgrid              = [4, 4, 4]

[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
number_bands         = 200
nval                 = 8
ncond                = 16
sigma_omega_range    = [-8.0, 8.0]
broadening           = 0.25

[centroids]
n_centroids = "auto"
refine      = "auto"
```

When `[gw] centroids_file` (or `centroids_file_current`) is omitted, downstream drivers automatically pick up `interp_points.dat` (and `interp_points_current.dat` for `relativity = "4c"`) in the run directory; legacy `centroids_frac_<N>[_current].txt` tables are still auto-discovered and read seamlessly. Legacy `[cohsex]` INI decks also work, and `lorrax migrate gw.in -o lorrax.toml` converts them to TOML.

## Choosing the point count {: #count }

With `n_centroids = "auto"`, LORRAX computes the point count from the local Thomas–Fermi / Weyl phase-space integral of the left and right band-window densities at the requested `--tolerance` (default 5 meV RMS near-gap bare-exchange error; [Choosing the number of points](../theory/centroid-selection.md#cs-count)). Vacuum in a 2D slab does not inflate the count, and the estimate does not depend on the $\bk$-grid. For four-component Dirac current interpolation points (`--density-mode current`), `auto` uses $1/2$ of the charge count rule, which is a good starting heuristic.

To tighten accuracy, generate four-component current points, or fix the count explicitly, override on the command line or in `[centroids]`:

```bash
lorrax interp-points -i lorrax.toml --tolerance 2         # tighter 2 meV auto count
lorrax interp-points 600 -i lorrax.toml                   # explicit target of 600 points
lorrax interp-points -i lorrax.toml --density-mode current  # 4c Dirac current points (auto ~ 1/2 charge)
lorrax interp-points -i lorrax.toml --refine none         # unrefined FFT-grid fallback
```

For large-band-sum GW runs or deep semicore states, you may occasionally want $1.4$–$1.8\times$ the default 5 meV exchange count; lowering `--tolerance` or passing an explicit integer handles that cleanly. Add `--verbose` (or `[system] verbose = true`) to print the full density and count-rule breakdown in `interp_points.out`.

## Options {: #keywords }

Under `[centroids]` in `lorrax.toml`, five keys are recognized: `n_centroids` (default `"auto"`), `refine` (`"auto"` / `"coulomb"` / `"none"`), `density_mode` (`"scalar"` / `"current"`), `seed` (`0`), and `fit_window` (`"L0:L1,R0:R1"`). CLI flags override the deck:

| Flag | Default | Purpose |
|---|---|---|
| `n_centroids` | `auto` | Positional target count, or `auto` from the density count rule (scaled by `1/2` in `current` mode; written count may round slightly to keep symmetry orbits whole). |
| `-i`, `--input` | unset | Path to `lorrax.toml` (or legacy INI). Required for Coulomb refinement. |
| `-o`, `--output` | `interp_points[_current].dat` | Output path for the interpolation-point table. |
| <span id="-refine"></span>`--refine` | `auto` | `auto` runs off-grid Coulomb refinement whenever eligible (charge or 4c current channel, insulator, uniform $\bk$-grid, 2D/3D, fits in GPU memory) and falls back to FFT-grid selection otherwise; `coulomb` requires refinement; `none` skips it. |
| <span id="-tolerance"></span>`--tolerance` | `5.0` | Target near-gap $\Sigma^x$ RMS error in meV (allowed range `1`–`10`). Sets both the automatic count and the charge-channel multi-start stopping threshold. |
| <span id="-starts"></span>`--starts` | `0` (`auto`) | Number of independent k-means seeds to refine. With `0`, charge-channel starts run lazily until the 8-probe validation estimate meets `--tolerance` (up to 3 starts, or 10 for cells with fewer than 12 orbits) and the best start is written. |
| <span id="-no-symmetries"></span>`--no-symmetries` | off | Turn off atomic space-group orbit closure (not recommended for production runs, and disallowed in `current` mode). |
| <span id="-density-mode"></span>`--density-mode` | `scalar` | `scalar` (charge, default) writes `interp_points.dat`; `current` (on spinor `WFN.h5`) builds and refines `interp_points_current.dat` for four-component relativistic GW. |
| <span id="-start"></span>`--start` | `auto` | Initial placement: under refinement, `auto` uses `density` on 3D bulk (`sys_dim = 3`) and an unpruned vacuum-masked `pool` (`oversample = 1`) on `sys_dim < 3` slabs; without refinement, `auto` uses oversampled `pool` + sketched QR pruning. |
| `--seed`, `--fit-window`, `--plot`, `--verbose` | `0`, unset, off, off | Random seed, explicit 0-based band windows `L0:L1,R0:R1`, headless 3D plot, and verbose report blocks. |

Expert flags for large supercells—including `--refine-probes` (default `4`), `--refine-iterations`, `--refine-sketch`, `--refine-face-route` (`auto`/`owners`/`mesh`), `--refine-stop-at`, `--oversample`, `--weight-power`, `--sketch-rows`, `--sketch-block`, and `--sketch-gamma`—are listed in `lorrax interp-points --help`.

## Outputs {: #output }

<div class="file-list" markdown>

`interp_points.dat` (`interp_points_current.dat`)
:   Fractional coordinates in the unit cell—exact rationals `n1/M1 n2/M2 n3/M3` with a `# centroid lattice:` header when off-grid refined, or decimal FFT-grid triples when unrefined—along with provenance headers for the wavefunction, band windows, channel, and symmetry closure.

`interp_points.out` (`interp_points_current.out`)
:   Run report with resource summary, parameters, input files, wavefunction metadata, memory plan, stage timings, count-rule and exchange-error summary, and written files.

</div>

Downstream drivers hash the interpolation-point coordinates and lattice dimensions, so replacing `interp_points.dat` automatically invalidates any cached `tmp/interactions.h5` (or optional `tmp/zeta.h5`) files.

## Common errors {: #refusals }

The utility stops before clustering if `n_centroids` exceeds the FFT grid size or is smaller than every symmetry orbit, if `--tolerance` lies outside 1–10 meV, if `[system] kgrid` mismatches `WFN.h5`, or if `--fit-window` omits occupied bands or exceeds the bands in `WFN.h5`. Under `--refine auto`, ineligible inputs (metals, 0D boxes, non-uniform $\bk$-grids, or refinement exceeding 85% of GPU memory after lowering the face-step band sketch to 1.5 pairs per point) log the reason and fall back to FFT-grid selection; passing `--refine coulomb` turns those checks into hard errors. Requesting `--refine-face-route mesh` without a distributed solver stops immediately even under `--refine auto`. Four-component `--density-mode current` requires a two-component spinor `WFN.h5` and symmetries enabled.
