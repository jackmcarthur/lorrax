---
driver: exciton-bands
page: overview
---

# Exciton bands

`bse.exciton_bands` Exciton energies $\Omega_S(\bQ)$ along a path of exciton momentum $\bQ$.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="overview"></div>

The exciton-bands driver solves the Bethe–Salpeter equation at finite exciton momentum $\bQ$, with the electron at $\bk + \bQ$ and the hole at $\bk$, at every point of a path. It runs in the GW run directory on the same stored interactions as the optical [BSE](../bse/index.md), and it reads the path from the input file. The conduction states at $\bk + \bQ$ come from band interpolation, so no shifted DFT calculation is needed.
{: .lead }

## A first run {: #run }

Add the BSE keys and a path to the GW input file. These lines are those of the MoS₂ example in the repository ([`examples/MoS2_SOC_2026`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026)): a monolayer with spin–orbit coupling, GW on a 3 × 3 × 1 grid, the electron–hole sum on 18 × 18 × 1.

```ini
[cohsex]
# ... the keys of the GW run, unchanged ...

kgrid_fine               = 18 18 1
number_val_bands_fine    = 6
number_cond_bands_fine   = 8
number_cond_bands_coarse = 22
eqp_co_corrections       = eqp1.dat   # quasiparticle energies from the GW run
number_eigenvalues       = 8          # exciton levels at each Q

K_POINTS crystal_b
3
  0.000000000000 0.000000000000 0.000  2   #G
  0.003000000000 0.003000000000 0.000  4
  0.333333333333 0.333333333333 0.000  1   #K
```

```bash
python -m bse.exciton_bands -i gw.in --vq-mode refit --refit-window bse \
    --cert-grade visualization --q-per-segment 1
```

The path is written as in Quantum ESPRESSO's `crystal_b`: three crystal coordinates for each corner and the number of steps from that corner to the next. The count on the last corner is not used. The first segment here is a short step away from Γ, because the bands are not analytic there ([below](#notes)).

- **Without a finer grid.** Leave out `kgrid_fine` and `number_cond_bands_coarse`, and give the quasiparticle energies with `eqp_corrections`.
- **The full BSE.** `full_bse = true` solves the full problem at every $\bQ$, with the coupling between excitations at $\bQ$ and de-excitations at $-\bQ$.

## The exchange at finite Q {: #route }

The direct term needs nothing new: every momentum transfer $\bk - \bk'$ lies on the grid, so the stored $W$ is used as it is. The exchange needs the bare interaction $V_\bQ$ at momenta that are not on the grid. `--vq-mode` chooses where it comes from.

| `--vq-mode` | Use it for | What it does |
|---|---|---|
| `refit` | any system | A new ISDF fit at each $\bQ$ from the interpolated states, with the Coulomb interaction of the GW run. Before anything is written the result is checked at the path points that lie on the grid, and the run stops if the check fails. |
| `interp` (the default) | slabs | Interpolates the stored $V_\bq$ in $\bQ$: a short-range part on a lattice stencil, and a long-range part from a model of the form factors. One evaluation for each $\bQ$. It is not available for bulk crystals. |
| `ongrid` | momenta on the k grid | The stored $V_\bQ$ itself, with no fit and no model. Every $\bQ$ of the path must lie on the k grid: put the corners on the grid and set `--q-per-segment 1`. |

`refit` has two forms. By default it fits on the band window the GW run fitted its ISDF on, which requires `nval` + `ncond` of the input file to equal the band count of that fit; a GW run with many more bands in its sums than in its quasiparticle window does not meet this. `--refit-window bse` fits on the bands of the input file instead. Its check is made on the exciton energies at the path points that lie on the grid, to the tolerance of `--cert-grade`: 0.01 meV (`reference`, the default) or 1 meV (`visualization`).

!!! note
    **Bulk crystals.** In the silicon example of the repository (GW on 6 × 6 × 6, 60 bands in the sums, 28 in the quasiparticle window) `ongrid` runs, the default `refit` does not apply, and `--refit-window bse` misses its check by 2.7 meV, so momenta off the grid are not served there. The MoS₂ example above passes at the `visualization` tolerance.

## The settings you will use {: #keys }

| Setting | What it sets |
|---|---|
| `number_val_bands_fine`, `number_cond_bands_fine` | The bands in the BSE, as in the BSE driver. |
| `number_eigenvalues` | Exciton levels at each $\bQ$. The default is 6. |
| `eqp_corrections`, `eqp_co_corrections` | The quasiparticle energies, as in the BSE driver. |
| `kgrid_fine` | A finer grid for the electron–hole sum, as in the BSE driver. |
| `K_POINTS` | The path. |
| `--vq-mode`, `--refit-window`, `--cert-grade` | Where the exchange at $\bQ$ comes from and how it is checked; see above. |
| `--q-per-segment` | The least number of $\bQ$ on each segment of the path, 16 by default. Segments with fewer points in the input file are filled up to it. `1` keeps the counts of the input file. |
| `--out-prefix` | Prefix of the output files. The default is `exciton_bands`. |

`nval` and `ncond` of the GW part of the input file set the band window of the interpolation. It must contain the bands of the BSE, and four or more conduction bands above them are advised. All settings are on [Input keywords](keywords.md).

## What it writes {: #files }

| File | Holds |
|---|---|
| `exciton_bands.dat` | One row for each $\bQ$: the distance along the path, the coordinates of $\bQ$, where its exchange came from, and the exciton energies in eV. The header records the settings. |
| `exciton_bands.png` | The bands along the path. |
| `exciton_bands.out` | The run report. |

## Two things to know {: #notes }

- **The limit $\bQ \to 0$.** At finite $\bQ$ the long-range term of the exchange, $v(\bQ + \bG)$ at $\bG = 0$, is kept. The longitudinal exciton branch is therefore not analytic at Γ, and $\Omega_S(\bQ \to 0)$ need not equal $\Omega_S(\Gamma)$. At exactly Γ the driver solves the optical problem.
- **Keys of the BSE driver that are not accepted here.** `qp_rotations_file`, `highest_occupied_band`, a nonzero `kgrid_fine_shift` and `local_fields`.

<figure class="flowchart" markdown>
[![Exciton bands at finite momentum](../../assets/figures/x1.png)](../../assets/figures/x1.png)
<figcaption><strong>Fig. X1.</strong> One run in four stages: the conduction states at $\bk+\bQ$ by band interpolation; the exchange $V_\bQ$; the static $W$, interpolated to a finer grid when one is set; the product of the Hamiltonian with a trial vector, solved once for each point of the path.</figcaption>
</figure>

The equations are on [Theory](theory.md).

## When the run stops {: #refusals }

!!! refuses
    - The input file has no `K_POINTS` block.
    - `--vq-mode interp` on a bulk crystal. Use `refit` or `ongrid`.
    - `--vq-mode ongrid` with a $\bQ$ that is not on the k grid.
    - `refit` when `nval` + `ncond` of the input file is not the band count the GW run fitted its ISDF on. Use `--refit-window bse`.
    - The check of a refit fails: the fitted $V$ differs from the stored one by more than 5 %, or the exciton energies differ by more than the tolerance of `--cert-grade`.
    - The band window of the BSE cuts a degenerate multiplet, or does not fit inside the band window of the interpolation. The message names band counts that work.
    - The interpolated conduction energies at Γ differ from the stored ones by more than 0.05 Ry.
    - The Davidson did not converge at some $\bQ$. Nothing is written.
