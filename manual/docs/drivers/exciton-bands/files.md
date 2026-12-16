---
driver: exciton-bands
page: files
---

# Files

`lorrax exciton-bands` Inputs and outputs for finite-$\bQ$ exciton bands.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="files"></div>

## Inputs {: #inputs }

`lorrax exciton-bands` auto-discovers `lorrax.in` and needs **no `tmp/zeta.h5`** in any `--vq-mode` (`interp`, `refit`, `ongrid`).

| File | Producer | Role |
|---|---|---|
| `lorrax.in` | user / `downfold` | Deck with `[system]`, `[gw]`, `[bse]`, `qpath`; locates `tmp/`. |
| `WFN.h5` / `WFN_qp.h5` | [`lorrax qe2wfn`](../../utilities/qe2wfn.md) / `pw2bgw` / `rotate-wfn` | Occupied count and H-transform input (all valence + protecting conduction bands). |
| `interp_points.dat` | [`lorrax interp-points`](../../utilities/centroids.md) / `downfold` | Auto-discovered ISDF points (child table when downfolded). |
| `eqp1.dat` | [`lorrax gw`](../gw/index.md) | Diagonal QP energies (`eqp_corrections = "auto"` default; rotated `sigma_mnk.h5` `/qp_rotations` refused—use `eqp1.dat` or `WFN_qp.h5`). |
| `onebody.h5` (`/dipole`) | [`lorrax onebody`](../../utilities/onebody.md) | Required only for `head_minibz_average = true` under `interp`. |
| `tmp/interactions.h5` *(internal cache)* | `lorrax gw` / [`lorrax downfold`](../../utilities/downfold.md) | Automatic read-only interaction bundle (ISDF wavefunctions, bare/screened static kernels, $\bq \to 0$ head/long-range data, and fit metadata; [GW caches](../gw/files.md#restart)). |
| `interp_basis_<N>.h5` *(internal cache)* | H-transform | Optional automatic IBZ nodal basis cache created and reused under `kgrid_fine`. |

## Outputs {: #outputs }

### User outputs (what you plot or parse)

Rank 0 writes four outputs once every $\bQ$ converges (no eigenvectors are written):

<div class="file-list" markdown>

`exciton_bands.out` (`<prefix>.out`)
:   Run report (`--report-file`): settings, $\bQ$-path, corner eigenvalues, refit certification, and timings.

`exciton_bands.dat` (`<prefix>.dat`)
:   Exciton dispersion $\Omega_S(\bQ)$ in eV along the $\bQ$-path with `# LORRAX 1.0` headers ([format below](#dat)). Used for plotting exciton bands and extracting effective masses.

`exciton_bands_continuum.dat` (`<prefix>_continuum.dat`)
:   All-numeric (`np.loadtxt`-clean) 6-column table (`iQ s_path Qx Qy Qz Econt_eV`; `s_path` in bohr⁻¹, crystal `Qx Qy Qz`, `Econt_eV` in eV) giving the independent-particle QP electron–hole continuum onset before the $W$-head shift. Used alongside `exciton_bands.dat` to plot exciton binding energies relative to the continuum edge.

`exciton_bands.png` (`<prefix>.png`)
:   Dispersion plot of the lowest `number_eigenvalues` branches (skipped via `--no-plot`).

</div>

### Internal caches (managed automatically — do not open manually)

`lorrax exciton-bands` reads `tmp/interactions.h5` read-only and may write or reuse `interp_basis_<N>.h5` under `kgrid_fine` to cache the H-transform IBZ basis across runs on the same fine grid.

## `exciton_bands.dat` format {: #dat }

```text
# LORRAX 1.0 | exciton-bands | TDA | 6v x 8c | 18x18x1 | vq=refit
# nodes: 0:G 2: 6:K
# iQ  s_path  Qx  Qy  Qz  mode  E_1..E_neig (eV)
   0 0.000000  0.000000  0.000000  0.000000 gamma  1.924110 1.924110 ...
```

Columns give 0-based `iQ`, Cartesian arc length `s_path` (bohr⁻¹), crystal `Qx Qy Qz`, exchange `mode` (`gamma`, `interp`, `refit`, or `ongrid`), and ascending $\Omega_S(\bQ)$ (eV). Because column 6 (`mode`) is a text string, `np.loadtxt` requires `usecols` (skipping index `5`) or `dtype=None` / `np.genfromtxt`; `exciton_bands_continuum.dat` is all-numeric and loads directly with `np.loadtxt`. Visualization-grade refits append `# refit-cert-grade:`; `full_bse = true` appends `# stability:`.
