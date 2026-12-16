---
driver: exciton-bands
page: overview
---

# Exciton bands

`lorrax exciton-bands` (`bse.exciton_bands`) Finite-momentum exciton dispersion $\Omega_S(\bQ)$ along a Brillouin-zone path.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="overview"></div>

The exciton-bands driver solves the Bethe–Salpeter equation at finite exciton momentum $\bQ$, with the electron at $\bk + \bQ$ and the hole at $\bk$, at every point along a chosen Brillouin-zone path. It runs in a finished GW directory (or a downfolded bundle directory) directly from `tmp/interactions.h5`—requiring no `tmp/zeta.h5` in any mode—and reads the path from `[bse] qpath` in `lorrax.in` (TOML syntax; `lorrax.toml` also accepted). Shifted conduction states at $\bk + \bQ$ are interpolated in memory by H-transform, or taken directly by periodic grid permutation whenever every path point lies on the BSE grid, so no shifted DFT calculation is needed.
{: .lead }

## A first run {: #run }

Add the `[bse]` settings and a `qpath` table to your GW `lorrax.in`, leaving `[system]` and `[gw]` unchanged. The example below follows the monolayer MoS₂ calculation in [`examples/MoS2_SOC_2026`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026): spin–orbit coupling, GW on a 3 × 3 × 1 grid, and the electron–hole sum interpolated onto an 18 × 18 × 1 fine grid.

```toml
[bse]
nval                     = 6
ncond                    = 8
number_cond_bands_coarse = 22
number_eigenvalues       = 8
kgrid_fine               = [18, 18, 1]
eqp_corrections          = "auto"
# Step just off Gamma first to resolve the non-analytic longitudinal branch
qpath = { coords = [[0.0, 0.0, 0.0], [0.003, 0.003, 0.0], [0.333333333333, 0.333333333333, 0.0]], labels = ["G", "", "K"], counts = [2, 4, 1] }
# For standard hexagonal high-symmetry paths, labels can also be given directly:
# qpath = { points = ["G", "M", "K", "G"], n_per_segment = 16 }
```

```bash
lorrax exciton-bands --vq-mode refit --refit-window bse \
    --cert-grade visualization --q-per-segment 1
```

`lorrax exciton-bands` auto-discovers `-i lorrax.in` in the working directory (`lorrax-exciton-bands` and `python -m bse.exciton_bands -i lorrax.in` remain supported). In the `coords`/`counts` form, each count gives the number of steps from that corner to the next (the last count is unused). Notice that the first segment takes a short step away from $\Gamma$; this resolves the non-analytic longitudinal branch near $\bQ \to 0$ ([below](#notes)).

- **Coarse GW grid only.** Omit `kgrid_fine` and `number_cond_bands_coarse` to stay on the coarse GW grid.
- **Full BSE beyond TDA.** Set `full_bse = true` in `[bse]` to couple excitations at $+\bQ$ to de-excitations at $-\bQ$ along the whole path. Both TDA and full BSE apply the finite-$\bQ$ exchange kernel in fused factorized form directly from $V_\bQ$, without hoisting pair-amplitude tensors.

## The exchange at finite Q {: #route }

In the direct term, every momentum transfer $(\bk + \bQ) - (\bk' + \bQ) = \bk - \bk'$ lies on the BSE grid, so static $W$ needs nothing new at finite $\bQ$. By contrast, the bare exchange requires $V_\bQ$ at momenta that generally lie off the grid, and `--vq-mode` chooses how it is obtained (all three routes run directly from `tmp/interactions.h5` with no `tmp/zeta.h5` required):

| `--vq-mode` | Best for | What it does |
|---|---|---|
| `interp` (default) | 2D slabs | Interpolates the stored $V_\bq$ in $\bQ$ using a real-space short-range stencil and a long-range form-factor model built from the embedded low-$\bG$ slab shells `zeta_vq_lr` in `tmp/interactions.h5` (full-BZ or IBZ). Not supported for 3D bulk crystals. |
| `refit` | Any system (3D or 2D) | Runs a fresh ISDF fit for $\zeta_\bQ$ and $V_\bQ$ from the interpolated states using the GW Coulomb kernel and embedded fit metadata in `tmp/interactions.h5`. Automatically checks the result at on-grid path points before writing any output. |
| `ongrid` | Grid momenta only | Uses the stored $V_\bQ$ directly with no model or refit. Every path $\bQ$ must lie on the coarse exchange grid (pass `--q-per-segment 1`). |

By default, `refit` fits on the full GW $\zeta$-fit window (`--refit-window zeta`). When the GW run summed many more empty bands than the quasiparticle window, pass `--refit-window bse` to fit on the active input window instead. In that mode, LORRAX certifies the refit by re-solving every finite on-grid path point with the stored $V_\bQ$ and checking that the exciton energies agree within `--cert-grade`: `0.01` meV for `reference` (the default) or `1.0` meV for `visualization`.

For 2D monolayers such as the MoS₂ example above, either `interp` or `--vq-mode refit --refit-window bse --cert-grade visualization` provides smooth dispersion across the zone. For 3D bulk crystals where GW summed far more bands than the BSE window, `ongrid` is always exact at grid points, whereas off-grid `refit` passes only when the refitted tiles meet the chosen certification tolerance.

## Essential settings {: #keys }

| Setting | Purpose |
|---|---|
| `nval`, `ncond` | Active valence and conduction bands, as in the optical BSE driver. |
| `number_eigenvalues` | Exciton levels solved at each $\bQ$ (default `6`). |
| `eqp_corrections` | Diagonal quasiparticle energies (`"auto"` or `"eqp1.dat"`), applied to both holes at $\bk$ and shifted conduction states at $\bk + \bQ$. |
| `kgrid_fine`, `qgrid` | Optional fine electron–hole grid for bands and $W$, and optional default sub-grid for `--w-coarse-grid`. |
| `qpath`, `--q-per-segment` | Brillouin-zone path in `[bse]` and minimum number of points per segment (default `16`). |
| `--vq-mode`, `--refit-window`, `--cert-grade` | Finite-$\bQ$ exchange method and refit certification tolerance. |
| `--out-prefix`, `--no-plot` | Output file prefix (default `exciton_bands`) and flag to skip writing `<prefix>.png`. |

Every key and command-line option is documented on [Input keywords](keywords.md).

## What it writes {: #files }

Rank 0 writes all outputs once every $\bQ$ on the path has converged; no eigenvectors are written (under H-transform interpolation, the shared IBZ nodal basis may be cached in `interp_basis_<N>.h5` with embedded `/nodes`).

| File | Contents |
|---|---|
| `<prefix>.dat` | Exciton energies $\Omega_S(\bQ)$ in eV along the path, with provenance and certification headers. |
| `<prefix>_continuum.dat` | Independent-particle quasiparticle continuum along the path before the $W$-head shift. |
| `<prefix>.png` | Dispersion plot of the lowest `number_eigenvalues` branches with corner labels (skipped with `--no-plot`). |
| `<prefix>.out` | Run report with parameters, path summary, corner eigenvalues, timings, and written files. |

Full column layouts are given on [Files](files.md).

## Two things to know {: #notes }

- **Non-analytic $\bQ \to 0$ limit.** At finite $\bQ$, the $\bG = 0$ long-range exchange term is retained (BerkeleyGW's `energy_loss` convention), whereas at $\Gamma$ LORRAX solves the optical problem. As a result, longitudinal branches approaching $\Gamma$ do not generally join $\Omega_S(\Gamma)$, and the limit depends on the approach direction.
- **Unsupported BSE keys.** Four `[bse]` options are not accepted here because they conflict with the shifted-$\bk$ Hamiltonian: rotated QSGW states (`sigma_mnk.h5` `/qp_rotations`), `highest_occupied_band`, nonzero `kshift_fine`, and `spin_channel = "rpa"`.

<figure class="flowchart" markdown>
[![Exciton bands at finite momentum](../../assets/figures/x1.png)](../../assets/figures/x1.png)
<figcaption><strong>Fig. X1.</strong> The exciton-bands pipeline: shifted conduction states at $\bk+\bQ$ by H-transform, finite-$\bQ$ bare exchange $V_\bQ$, static screened interaction $W$ (optionally densified), and warm-started block Davidson solves along the path.</figcaption>
</figure>

See [Theory](theory.md) for the complete equations.

## When the run stops {: #refusals }

- **Invalid path or exchange route:** missing `[bse] qpath` (or legacy `K_POINTS crystal_b`), `--vq-mode interp` requested on a 3D bulk crystal, or `--vq-mode ongrid` given an off-grid path point.
- **Refit certification failure:** on-grid tile error above 5% under `--refit-window zeta`, or on-grid exciton eigenvalue discrepancy exceeding `--cert-grade` (stops before writing outputs).
- **Window or interpolation check failure:** a cut degenerate multiplet, a BSE window extending outside the interpolation window, or H-transform conduction energies at $\Gamma$ differing from stored energies by 0.05 Ry or more.
- **Unconverged eigensolve:** Davidson failing to converge at any $\bQ$ along the path stops the run before writing any output files.
