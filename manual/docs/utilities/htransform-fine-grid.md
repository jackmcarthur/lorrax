# Fine-grid interpolation

`bandstructure.bse_setup.compute_wfns_fi` Interpolates wavefunctions and quasiparticle energies from the coarse GW grid to a uniform fine $\bk$-grid for BSE or standalone analysis.
{: .page-summary }

The BSE and exciton-bands drivers call the [H-transform method](htransform.md) in memory to interpolate $\psi_{n\bk}(\br_\mu)$ and $E^{\mathrm{QP}}_{n\bk}$ onto `[bse] kgrid_fine` (and $\psi_{c\,\bk+\bQ}$ for [exciton bands](../drivers/exciton-bands/index.md)), without fine-grid DFT.
{: .lead }

## Band window {: #window }

Uniform fine grids evaluate real-space hoppings via a box-pruned FFT, solve by padded block subspace iteration (`pad 32 bands`), and recover centroid wavefunctions $\psi_{n\bq}(\br_\mu) = [L_\bq c_{n\bq}]_\mu / (-\lambda_n)$ in ascending eigenvalue order.

- **Fit vs. returned window:** The coarse fit window (`nval`/`ncond`, or `number_cond_bands_coarse` in BSE) sets $f(H)$ and solver memory, not the narrower returned BSE slice. BSE routes add no guard bands automatically (`< 4` extra conduction bands warns; exciton bands also warns above `16`).
- **Dipole read & QP scissor:** Fine-grid dipole preparation reads only the guarded fit window of `dipole.h5` (still quadratic in fitted band count). Guard bands above `eqp_corrections` receive the same rigid conduction scissor as [`--eqp-file`](htransform.md#-eqp-file).
- **Off-grid centroids & downfolded BSE bundles:** Off-grid refined centroid tables work directly. On a [downfolded](downfold.md) BSE bundle, the H-transform decouples its orbit-closed FFT-grid nodal basis from the compact BSE centroids (caching `galerkin_dft_b<b0>-<b1>_df<hash>.h5`) while back-mapping $L_\bq$ onto the downfolded targets.

## Keywords {: #keywords }

For standalone fine-grid eigenvalues (`<stem>_fine.h5` with `kpoints`, `energies_ev`, `bands`, and attributes `kgrid`, `kgrid_shift`, `units`), set `[bands] kgrid_fine` in a `lorrax.toml` without `[bse]` (if `[bse]` is present, `[bse] kgrid_fine`/`kshift_fine` drive in-process BSE interpolation):

```toml
[bands]
kgrid_fine  = [16, 16, 1]
kshift_fine = [0.0, 0.0, 0.0]
```

Fine-grid & solver controls
{: .kw-group }

| Key | Default | Meaning |
|---|---|---|
| `kgrid_fine`, `kshift_fine` | unset, `[0, 0, 0]` | Fine $\bk$-grid and shift in fine-step fractions (`kgrid_fine_shift` in INI; shifts break symmetry for DOS; not supported in exciton bands) |
| `number_cond_bands_coarse` | `ncond` | BSE-only coarse conduction fit count (extra bands act as guards). Ignored by standalone `htransform`, which uses `ncond` + `--guard-bands` |
| `wfn_fi_q_chunk` | `0` ($\to N_k^{\mathrm{co}}$) | `[expert]` fine $\bk$-points per BSE eigensolve batch, rounded up to device count |
| `linalg` | `local` | `[expert]` subspace eigensolver routing: `local`, `distributed`, or `auto` (`q-batched` vs. mesh-tiled `face`) |
| `get_centroids_fi` | `false` | Legacy INI toggle for standalone `<stem>_fine.h5` (auto-enabled by `[bands] kgrid_fine` when `[bse]` is absent) |
| `number_val_bands_fine`, `number_cond_bands_fine` | `nval`, `ncond` | Returned fine window (`[bse] nval`/`ncond` in TOML; legacy `wfn_fi_min`/`wfn_fi_max` raise an error) |

Exciton-band flags (`--a-band`, `--refit-guard-bands`, `--q-per-segment`) are on [Exciton bands keywords](../drivers/exciton-bands/keywords.md).

## Input checks and errors {: #refusals }

!!! warning "When the driver stops"
    - Fine/BSE conduction window exceeding fitted H-transform bands (raise `number_cond_bands_coarse`, `ncond`, or `--guard-bands`, or reduce fine conduction bands); `< 4` guard bands above the fine window warns.
    - Standalone `get_centroids_fi = true` without `kgrid_fine` or with an empty fine window; negative `wfn_fi_q_chunk`; legacy `wfn_fi_min`/`wfn_fi_max`; returned band hitting the $f(E) = 0$ shoulder.
