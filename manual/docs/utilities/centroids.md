# Centroids utility

`centroid.kmeans_cli` Selects the $N_\mu$ real-space ISDF interpolation points using weighted k-means and off-grid Coulomb refinement.
{: .page-summary }

<div class="workflow-map" data-driver="centroids" data-page="files"></div>

This utility chooses the $N_\mu$ real-space points $\br_\mu$ in the unit cell that the ISDF fit uses to compress pair densities,
{: .lead }

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

The points are chosen to respect the symmetries of the crystal's space group, so every symmetry operation maps the set onto itself. As a result, the self-energy preserves the crystal symmetry, degenerate quasiparticle levels stay degenerate, and downstream GW and BSE runs work on the irreducible wedges of $\bk$ and $\bq$.

<div class="glance" markdown>

Invoke
:   `python -m centroid.kmeans_cli -i lorrax.toml` (or `lorrax-centroids -i lorrax.toml`)

Reads
:   `lorrax.toml` (`-i`), `WFN.h5`

Writes
:   `centroids_frac_<N>.txt`, `kmeans.out`

Channel
:   `scalar` (charge, default) · `current` (Dirac current for 4-component relativistic GW)

</div>

## How it works {: #what }

By default (`n_centroids = "auto"`, `--refine auto`, and `--refine-step face`), you do not have to guess a point count or tune clustering parameters. LORRAX reads `WFN.h5` and `lorrax.toml`, determines the left and right pair-density band windows, estimates how many points are needed from the wavefunction densities, seeds $N_\mu$ orbit-closed points with fast orbit-summed weighted k-means (on the occupied charge density for 3D bulk, or an unpruned vacuum-masked `pool` start on low-dimensional slabs so vacuum cells do not distort k-means), and refines whole symmetry orbits off the FFT grid to minimize the Coulomb energy of the pair-density error ([Centroid selection](../theory/centroid-selection.md)).

The default `--refine-step face` (`[centroids] refine_step = "face"`) evaluates the refinement objective on a random band sketch with Gen-2 face-sharded analytic derivatives (`ShardedCarriedBands` row-sharded wavefunctions, `SphereBoxPlan`-backed `FACE_NUFFT` interpolation, zero `N × pairs` or $\partial X/\partial\mathbf{u}$ materialization, and exact real TRIM `dpotrf`/`dpotrs` under time-reversal symmetry). It descends on 4 Coulomb probes per $\bq$ and scores each finished seed out-of-sample with **8 validation probes** on the exact bands within 10 eV of the gap. The earlier full-band replicated-Gram step remains available as `--refine-step kernel`.

Always pass `-i lorrax.toml` so LORRAX knows your GW conduction window (`ncond`) and Coulomb truncation (`coulomb_truncation`). The left window $L$ covers all occupied bands plus `ncond`, while the right window $R$ covers all bands in `WFN.h5`. Leaving out `-i` widens $L$ to every band and disables Coulomb refinement.

Off-grid refined point tables work everywhere on the standard route: scalar and two-component spinor GW, BSE (including fine-grid interpolation, exciton bands, and BerkeleyGW exports), downfolding, and `htransform`. Only four-component bispinor GW (`relativity = "4c"`) and TD-aGW still require points on the FFT grid; for those runs, or whenever you pass `--refine none`, LORRAX automatically falls back to an oversampled FFT-grid pool pruned by sketched QR in whole orbits.

## Running {: #run }

=== "Local"
    ```bash
    uv run python -m centroid.kmeans_cli -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m centroid.kmeans_cli -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m centroid.kmeans_cli -i lorrax.toml
    ```

In most workflows you put a small `[centroids]` block (or rely on the defaults) in the same `lorrax.toml` used for GW:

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
refine_step = "face"
```

When `[gw] centroids_file` is omitted, downstream drivers automatically pick up a unique `centroids_frac_*.txt` file in the run directory. Legacy `[cohsex]` INI decks also work, and you can convert them with `python -m common.deck_toml gw.in -o lorrax.toml`.

## Choosing the point count {: #count }

With `n_centroids = "auto"`, LORRAX computes the point count from the local Thomas–Fermi / Weyl phase-space integral of the left and right band-window densities at the requested `--tolerance` (default 5 meV RMS near-gap bare-exchange error; [Centroid selection](../theory/centroid-selection.md#cs-count)). Vacuum in a 2D slab does not inflate the count, and the estimate does not depend on the $\bk$-grid.

To tighten accuracy or fix the count explicitly, override it on the command line or in `[centroids]`:

```bash
python -m centroid.kmeans_cli -i lorrax.toml --tolerance 2     # tighter 2 meV auto count
python -m centroid.kmeans_cli 600 -i lorrax.toml               # explicit target of 600 points
python -m centroid.kmeans_cli -i lorrax.toml --refine none     # unrefined FFT-grid fallback
```

For large-band-sum GW runs or deep semicore states, you may occasionally want $1.4$–$1.8\times$ the default 5 meV exchange count; lowering `--tolerance` or passing an explicit integer handles that cleanly. To inspect the full density and hand-check count-rule breakdown in `kmeans.out`, add `--verbose` (or `[system] verbose = true`).

## Options {: #keywords }

Under `[centroids]` in `lorrax.toml`, six keys are recognized: `n_centroids` (default `"auto"`), `refine` (`"auto"` / `"coulomb"` / `"none"`), `refine_step` (`"face"` / `"kernel"`), `density_mode` (`"scalar"` / `"current"`), `seed` (`0`), and `fit_window` (`"L0:L1,R0:R1"`). Common CLI flags override the deck:

| Flag | Default | Purpose |
|---|---|---|
| `n_centroids` | `auto` | Positional target count, or `auto` from the density count rule (the written count may differ slightly to keep symmetry orbits whole). |
| `-i`, `--input` | unset | Path to `lorrax.toml` (or legacy INI). Required for Coulomb refinement. |
| <span id="-refine"></span>`--refine` | `auto` | `auto` runs off-grid Coulomb refinement whenever eligible (charge channel, insulator, uniform $\bk$-grid, 2D/3D, fits in GPU memory) and falls back cleanly otherwise; `coulomb` requires it; `none` skips it. |
| `--refine-step` | `face` | `face` (default) uses Gen-2 2D face-sharded analytic derivatives on a band sketch with 4 descent probes and 8 validation probes; `kernel` runs the earlier full-band replicated-Gram step. |
| <span id="-tolerance"></span>`--tolerance` | `5.0` | Target near-gap $\Sigma^x$ RMS error in meV (allowed range `1`–`10`). Sets both the automatic count and the multi-start stopping threshold. |
| <span id="-starts"></span>`--starts` | `0` (`auto`) | Number of independent k-means seeds to refine. With `0`, seeds run lazily until the near-gap exchange error (estimated with 8 validation probes on `face`) meets `--tolerance` (up to 3 starts, or 10 for small cells) and the best start is written. |
| <span id="-no-symmetries"></span>`--no-symmetries` | off | Turn off atomic space-group orbit closure (not recommended for production runs, and disallowed in `current` mode). |
| <span id="-density-mode"></span>`--density-mode` | `scalar` | Use `current` (with an explicit count and `--refine none`) to generate `centroids_frac_<N>_current.txt` for four-component relativistic GW. |
| <span id="-start"></span>`--start` | `auto` | Initial placement: under refinement, `auto` uses `density` on 3D bulk (`sys_dim = 3`) and an unpruned full-window `pool` (`oversample = 1`) on `sys_dim < 3` vacuum cells so vacuum regions do not distort k-means; when unrefined, `auto` uses oversampled `pool` + sketched QR pruning. |
| `--seed`, `--fit-window`, `--plot`, `--verbose` | `0`, unset, off, off | Random seed, explicit 0-based band windows `L0:L1,R0:R1`, headless 3D plot `kmeans_centroids.png`, and verbose report blocks. |

For huge supercells or custom tuning, expert flags—including `--refine-probes` (default `4` on `face`, adaptive `8`–`16` on `kernel`), `--refine-iterations`, `--refine-sketch`, `--refine-face-route` (`auto`/`owners`/`mesh`), `--refine-stop-at`, `--oversample`, `--weight-power`, `--sketch-rows`, `--sketch-block`, and `--sketch-gamma`—are listed in `python -m centroid.kmeans_cli --help`.

## Outputs {: #output }

<div class="file-list" markdown>

`centroids_frac_<N>.txt`
:   Fractional coordinates in the unit cell—exact rationals `n1/M1 n2/M2 n3/M3` with a `# centroid lattice:` header when refined, or decimal FFT-grid triples when unrefined—along with provenance headers for the wavefunction, band windows, and symmetry closure.

`kmeans.out`
:   Run report with resource summary, parameters, input files, wavefunction metadata, memory plan, stage timings, compact count-rule and exchange-error summary, and written files.

</div>

Downstream drivers hash the centroid rows and lattice dimensions, so replacing a centroid file automatically invalidates any cached `tmp/zeta_q.h5` or `tmp/isdf_tensors_<N>.h5` files.

## Common errors {: #refusals }

The utility stops with an error before clustering if `n_centroids` exceeds the FFT grid size or is smaller than every symmetry orbit, if `--tolerance` lies outside 1–10 meV, if `[system] kgrid` mismatches `WFN.h5`, or if `--fit-window` omits occupied bands or exceeds the available bands in `WFN.h5`. Under `--refine auto`, ineligible inputs (such as metals, 0D boxes, non-uniform $\bk$-grids, or refinement exceeding 85% of GPU memory after lowering the face-step band sketch down to 1.5 pairs per point) log the reason and fall back to unrefined FFT-grid selection; passing `--refine coulomb` turns those checks into hard errors. Incompatible face-step flags (`--refine-sketch` or `--refine-face-route` with `--refine-step kernel`, or `--refine-face-route mesh` without a distributed solver) stop immediately even under `--refine auto`. Four-component `--density-mode current` requires a two-component spinor `WFN.h5`, symmetries enabled, and an explicit integer count.
