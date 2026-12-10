---
driver: exciton-bands
page: overview
---

# Exciton bands

`bse.exciton_bands` Finite-momentum exciton dispersion $\Omega_S(\bQ)$ along a Brillouin-zone path.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="overview"></div>

Runs in a finished GW (or downfolded) directory to solve the Bethe–Salpeter equation at finite exciton momentum $\bQ$ — electron at $\bk + \bQ$, hole at $\bk$ — along a path specified in `[bse] qpath`. Conduction states at $\bk + \bQ$ come from in-process H-transform interpolation (no shifted DFT run needed), with automatic exact torus permutation when all path $\bQ$ lie on the BSE grid and $\bQ$-star deduplication for orbit-closed centroids.
{: .lead }

## Quick start {: #run }

Add `[bse]` with `qpath` to `lorrax.toml` (leaving `[system]` and `[gw]` unchanged). For a monolayer with a fine electron–hole sum (e.g. MoS₂ with SOC):

```toml
[bse]
nval               = 6
ncond              = 8
number_cond_bands_coarse = 22
number_eigenvalues = 8
kgrid_fine         = [18, 18, 1]
eqp_corrections    = "auto"
# Short step away from Gamma resolves the non-analytic longitudinal branch
qpath = { coords = [[0.0, 0.0, 0.0], [0.003, 0.003, 0.0], [0.333333333333, 0.333333333333, 0.0]], labels = ["G", "", "K"], counts = [2, 4, 1] }
# Or use standard hexagonal labels directly:
# qpath = { points = ["G", "M", "K", "G"], n_per_segment = 16 }
```

```bash
python -m bse.exciton_bands -i lorrax.toml --vq-mode refit --refit-window bse \
    --cert-grade visualization --q-per-segment 1
```

Omit `kgrid_fine` to stay on the coarse GW grid, or set `full_bse = true` for the non-TDA problem coupling $\bQ$ excitations to $-\bQ$ de-excitations.

## Exchange at finite Q {: #route }

Momentum transfers $\bk - \bk'$ in the direct term $W$ always lie on the BSE grid, so $W$ needs no $\bQ$-interpolation. The exchange kernel needs $V_\bQ$ at arbitrary path momenta, controlled by `--vq-mode`:

| `--vq-mode` | Best for | Method |
|---|---|---|
| `interp` (default) | 2D slabs | Short-range stencil + long-range form-factor model from stored $V_\bq$ and `zeta_q.h5` (full-BZ or IBZ). Not supported for 3D bulk. |
| `refit` | Any system (3D or 2D) | Rebuilds $\zeta_\bQ$ and $V_\bQ$ from H-transform states using the GW Coulomb kernel. Certified against stored on-grid tiles/eigenvalues before writing output. |
| `ongrid` | Grid momenta only | Uses stored $V_\bQ$ directly (exact). Every path $\bQ$ must lie on the coarse exchange grid (`--q-per-segment 1`). |

By default `refit` fits on the full GW $\zeta$-fit window (`--refit-window zeta`). When GW summed many more bands than the QP window, pass `--refit-window bse`, which certifies the refit against stored on-grid exciton eigenvalues within `--cert-grade` (`reference`: 0.01 meV; `visualization`: 1.0 meV).

## Essential settings and outputs {: #keys }

<span id="files"></span>Shared `[bse]` keys (`nval`, `ncond`, `kgrid_fine`, `eqp_corrections`, `full_bse`) work as in [`bse.bse_jax`](../bse/index.md), with `number_eigenvalues` defaulting to `6`. Key `exciton_bands`-specific options are `[bse] qpath`, optional `[bse] qgrid` (default for `--w-coarse-grid`), `--vq-mode`, `--q-per-segment` (default `16`), `--out-prefix` (default `exciton_bands`), and `--no-plot`. See [Input keywords](keywords.md).

Outputs written by rank 0: `<prefix>.dat` (energies $\Omega_S(\bQ)$ in eV), `<prefix>_continuum.dat` (independent-particle QP continuum), `<prefix>.png` (dispersion plot, skipped with `--no-plot`), and `<prefix>.out` (92-column run report). See [Files](files.md).

## Key caveats {: #notes }

- **Non-analytic $\bQ \to 0$ limit:** Finite $\bQ$ keeps the $\bG = 0$ long-range exchange (`energy_loss` convention), so the longitudinal branch does not generally match $\Omega_S(\Gamma)$, which solves the optical problem.
- **Unsupported `[bse]` keys:** `qp_wfn_rotations.h5` (`qp_rotations_file`), `highest_occupied_band`, nonzero `kshift_fine`, and `spin_channel = "rpa"` (`local_fields`) stop with an error.

<figure class="flowchart" markdown>
[![Exciton bands at finite momentum](../../assets/figures/x1.png)](../../assets/figures/x1.png)
<figcaption><strong>Fig. X1.</strong> Exciton-bands pipeline: shifted conduction states at $\bk+\bQ$ via H-transform, finite-$\bQ$ exchange $V_\bQ$, static $W$ (optionally densified), and warm-started Davidson solves along the path.</figcaption>
</figure>

See [Theory](theory.md) for the equations.

## Common errors {: #refusals }

!!! warning
    - Missing `[bse] qpath` (or legacy `K_POINTS crystal_b`), `--vq-mode interp` on 3D bulk, or `--vq-mode ongrid` with an off-grid $\bQ$.
    - Refit certification failure: tile error $> 5\%$ (`--refit-window zeta`) or on-grid eigenvalue difference exceeding `--cert-grade`.
    - Cut degenerate multiplet, BSE window outside the interpolation window, or interpolated conduction energies at $\Gamma$ off by $\ge 0.05$ Ry.
    - Davidson fails to converge at any $\bQ$ (stops before writing outputs).
