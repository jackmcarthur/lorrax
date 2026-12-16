# ISDF interpolation points

`lorrax interp-points` (`centroid.kmeans_cli`) Selects the $N_\mu$ orbit-closed real-space ISDF interpolation points via weighted k-means and off-grid Coulomb refinement.
{: .page-summary }

<div class="workflow-map" data-driver="centroids" data-page="files"></div>

`lorrax interp-points` selects the $N_\mu$ real-space interpolation points $\br_\mu$ that compress Bloch pair densities across GW and BSE:
{: .lead }

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

!!! note "Most users never run this manually"
    Setting `[gw] restart = "do_preprocessing"` generates missing `interp_points.dat` (and `onebody.h5`) automatically before Stage 1. Invoke `lorrax interp-points` standalone only to tune `p_tolerance`, inspect `interp_points.out`, or share one point table across decks.

## How it works {: #what }

Selection proceeds in two stages ([theory](../theory/centroid-selection.md)). First, **orbit-closed charge-density-weighted k-means** seeds $N_\mu$ points using the occupied density in 3D bulk or a vacuum-masked full-window density in slabs. Second, **off-grid Coulomb refinement** moves entire space-group orbits continuously off the FFT grid to minimize the Coulomb-weighted pair-density fit residual over the left (occupied plus `ncond`) and right (all `WFN.h5` bands) windows. Strict orbit closure preserves multiplet degeneracies and keeps GW, BSE, downfolding, and H-transform confined to irreducible $\bk$- and $\bq$-wedges. Metals, 0D boxes, non-uniform $\bk$-grids, deckless runs, or `--refine none` fall back to orbit-closed FFT-grid k-means with sketched column-pivoted QR (scaling the automatic point count by $1.65\times$).

## Point count {: #count }

As a rule of thumb, converged off-grid tables need **$N_\mu \approx 5 N_b$** for scalar wavefunctions or **$\sim 3 N_b$** with spin–orbit coupling, where $N_b$ is the band count in `WFN.h5`. Under `n_points = "auto"`, LORRAX computes $N_\mu$ directly from the two window densities at `p_tolerance` (`5.0` meV default bare-exchange RMS within 10 eV of the gap, calibrated over `[1.0, 10.0]` meV). Neither slab vacuum nor `kgrid` inflates the count; four-component Dirac current mode (`density_mode = "current"`) halves the `auto` count.

## Running and `[interp_points]` {: #run }

```bash
lorrax interp-points                                   # local (reads ./lorrax.in)
srun -N 1 -n 4 --gpus-per-node=4 lorrax interp-points  # Perlmutter
```

Configure defaults in `[interp_points]` of `lorrax.in`; CLI flags always take precedence:

```toml
[interp_points]
n_points     = "auto"
p_tolerance  = 5.0
density_mode = "scalar"   # or "current" (4c Dirac current)
seed         = 0
```

### Keys and CLI flags {: #keywords }

| `[interp_points]` / CLI | Default | Purpose |
|---|---|---|
| `n_points` / positional | `"auto"` | Target $N_\mu$ (`"auto"` or explicit integer). |
| `p_tolerance` / `--tolerance`, `--p-tolerance` | `5.0` | Near-gap $\Sigma^x$ RMS target in `[1.0, 10.0]` meV (also accepted in `[gw]`). |
| `refine` / `--refine` | `"auto"` | Off-grid refinement policy: `"auto"`, `"coulomb"`, or `"none"`. |
| `density_mode` / `--density-mode` | `"scalar"` | Charge (`"scalar"`) or 4c Dirac transverse-current (`"current"`) channel. |
| `seed` / `--seed` | `0` | RNG seed for k-means initialization and refinement probes. |
| `fit_window` / `--fit-window` | deck | Explicit 0-based half-open `"L0:L1,R0:R1"` band slices. |

Additional CLI flags: `-i`/`--input`, `-o`/`--output`, `--starts` (`0` retries automatically until `p_tolerance` is met), and `--no-symmetries`.

## Outputs and errors {: #output }

`lorrax interp-points` writes `interp_points.dat` (or `interp_points_current.dat` in current mode) with fractional coordinates and provenance headers, together with `interp_points.out` (or `interp_points_current.out`) recording timings and the out-of-sample exchange error. Downstream drivers auto-discover and hash the table, invalidating cached `tmp/interactions.h5` whenever the points change. <span id="refusals"></span>Startup halts on `p_tolerance` outside `[1.0, 10.0]` meV, `kgrid` mismatches, invalid `n_points`, forced `--refine coulomb` on ineligible inputs, or `current` mode without spinor wavefunctions and crystal symmetries.
