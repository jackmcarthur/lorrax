---
driver: exciton-bands
page: files
---

# Files

`lorrax exciton-bands` (`bse.exciton_bands`) Inputs and outputs for finite-$\bQ$ exciton bands.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="files"></div>

## Inputs {: #inputs }

`lorrax exciton-bands` auto-discovers `lorrax.in` and needs **no `tmp/zeta.h5`** in any `--vq-mode` (`interp`, `refit`, `ongrid`).

| File | Producer | Role |
|---|---|---|
| `lorrax.in` | user / `downfold` | Deck with `[system]`, `[gw]`, `[bse]`, `qpath`; locates `tmp/`. |
| `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`) | `gw` / `downfold` | Wavefunctions, $V_\bq$, static $W_\bq(0)$, `W0_lr`, heads, 2D `zeta_vq_lr`, and fit metadata. |
| `WFN.h5` / `WFN_qp.h5` | `qe2wfn` / `nscf` / `rotate-wfn` | Occupied count and H-transform input (all valence + protecting conduction bands). |
| `interp_points.dat` | `interp-points` / `downfold` | Auto-discovered ISDF points (child table when downfolded). |
| `eqp1.dat` | `gw` | Diagonal QP energies (`eqp_corrections = "auto"` default; rotated `sigma_mnk.h5` `/qp_rotations` refused—use `eqp1.dat` or `WFN_qp.h5`). |
| `onebody.h5` (`/dipole`) | `onebody` | Only for `head_minibz_average = true` under `interp`. |
| `interp_basis_<N>.h5` | H-transform | Optional immutable IBZ nodal basis cache with embedded `/nodes`. |

## Outputs {: #outputs }

Rank 0 writes four outputs once every $\bQ$ converges (no eigenvectors written):

<div class="file-list" markdown>

`exciton_bands.out` (`<prefix>.out`)
:   Run report (`--report-file`): settings, path, corner eigenvalues, certification, timings.

`exciton_bands.dat` (`<prefix>.dat`)
:   Exciton energies $\Omega_S(\bQ)$ in eV with `# LORRAX 1.0` headers ([below](#dat)).

`exciton_bands_continuum.dat`
:   Independent-particle QP continuum before $W$-head shift (`iQ s_path Qx Qy Qz Econt_eV`).

`exciton_bands.png`
:   Dispersion plot of lowest `number_eigenvalues` branches (skipped via `--no-plot`).

</div>

## `exciton_bands.dat` format {: #dat }

```text
# LORRAX 1.0 | exciton-bands | TDA | 6v x 8c | 18x18x1 | vq=refit
# nodes: 0:G 2: 6:K
# iQ  s_path  Qx  Qy  Qz  mode  E_1..E_neig (eV)
   0 0.000000  0.000000  0.000000  0.000000 gamma  1.924110 1.924110 ...
```

Columns give 0-based `iQ`, Cartesian arc length `s_path` (bohr⁻¹), crystal `Qx Qy Qz`, exchange `mode` (`gamma`, `interp`, `refit`, `ongrid`), and ascending $\Omega_S(\bQ)$ (eV). Visualization-grade refits append `# refit-cert-grade:`; `full_bse = true` appends `# stability:`.
