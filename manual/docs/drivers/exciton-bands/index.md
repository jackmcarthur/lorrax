---
driver: exciton-bands
page: overview
---

# Exciton bands

`lorrax exciton-bands` Finite-momentum exciton dispersion $\Omega_S(\bQ)$ along a Brillouin-zone path.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="overview"></div>

This driver solves the Bethe–Salpeter equation at finite center-of-mass momentum $\bQ$—hole at $\bk$, electron at $\bk+\bQ$—inside a finished GW or downfolded directory. It reads `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`) directly, with **no `tmp/zeta.h5` required** in any mode. Shifted conduction states $\psi_{c,\bk+\bQ}$ are interpolated in memory via the H-transform—or permuted directly on-grid—so you never run shifted DFT calculations.
{: .lead }

## Quick run {: #run }

Add `[bse]` settings and a compact `qpath` to `lorrax.in`; `eqp_corrections = "auto"` reads `eqp1.dat` automatically.

```toml
[bse]
nval                     = 6
ncond                    = 8
number_cond_bands_coarse = 22
number_eigenvalues       = 8
kgrid_fine               = [18, 18, 1]
qpath = [[0.0, 0.0, 0.0, "G"], [0.003, 0.003, 0.0], [0.333333, 0.333333, 0.0, "K"]]
# Hexagonal shorthand: qpath = ["G", "M", "K", "G"]  with  qpath_points = 30
```

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax exciton-bands
```

TOML `[bse] qpath` per-segment counts are honored verbatim (`--q-per-segment` applies only to legacy INI decks). Set `full_bse = true` to couple $+\bQ$ excitations to $-\bQ$ de-excitations without building explicit pair-amplitude matrices.

**H-transform window.** Retain **all valence bands** from band 1 (smooth occupied projector) plus at least four **protecting conduction bands** above `[bse] ncond` (`number_cond_bands_coarse` / `[gw] ncond` $\ge$ `ncond + 4`) to prevent off-grid ringing.

## Exchange at finite Q {: #route }

Direct $W$ sees only on-grid transfers $\bk-\bk'$, whereas bare exchange needs off-grid $V_\bQ$. Every `--vq-mode` reads `tmp/interactions.h5` without `tmp/zeta.h5`:

| `--vq-mode` | Scope | Method |
|---|---|---|
| `interp` (default) | 2D slabs | Real-space stencil plus long-range model from embedded `zeta_vq_lr`. |
| `refit` | 3D or 2D | Per-$\bQ$ ISDF refit, certified on-grid to `--cert-grade` (`reference`: `0.01` meV; `visualization`: `1.0` meV). Use `--refit-window bse` on wide GW band sums. |
| `ongrid` | Grid $\bQ$ | Exact stored coarse $V_\bQ$ (TOML `[bse] qpath` counts are honored verbatim; legacy INI decks need `--q-per-segment 1`). |

## Outputs and caveats {: #keys }

<span id="files"></span><span id="notes"></span><span id="refusals"></span>Once every $\bQ$ converges, rank 0 writes `exciton_bands.out`, `exciton_bands.dat`, `exciton_bands_continuum.dat`, and `exciton_bands.png` ([Files](files.md), [Keywords](keywords.md)).

- **Non-analytic $\bQ \to 0$ limit.** Finite $\bQ$ keeps $\bG=0$ exchange (BerkeleyGW `energy_loss`), whereas $\Gamma$ solves the optical head–body problem; longitudinal branches need not meet $\Omega_S(\Gamma)$ continuously.
- **Refusals.** Gates halt before writing on missing `qpath`, 3D `interp`, off-grid `ongrid`, cutting through degenerate bands, failed certification, unconverged Davidson, or unsupported `[bse]` keys (`sigma_mnk.h5` `/qp_rotations`, `highest_occupied_band`, nonzero `kshift_fine`, `spin_channel = "rpa"`).

<figure class="flowchart" markdown>
[![Exciton bands at finite momentum](../../assets/figures/x1.png)](../../assets/figures/x1.png)
<figcaption markdown="span"><strong>Fig. X1.</strong> Finite-$\bQ$ pipeline: H-transform $\psi_{c,\bk+\bQ}$, finite-$\bQ$ exchange $V_\bQ$, static $W$, and one compiled Davidson solver.</figcaption>
</figure>

See [Theory](theory.md) for the complete equations.
