# Fine-grid interpolation

`bandstructure.bse_setup.compute_wfns_fi` Interpolates wavefunctions and quasiparticle energies from the coarse GW grid to a uniform fine $\bk$-grid for BSE or standalone analysis.
{: .page-summary }

`lorrax bse` and `lorrax exciton-bands` call the [H-transform method](htransform.md) in memory to interpolate $\psi_{n\bk}(\br_\mu)$ and $E^{\mathrm{QP}}_{n\bk}$ onto `[bse] kgrid_fine` (and shifted conduction states $\psi_{c\,\bk+\bQ}$ for [exciton bands](../drivers/exciton-bands/index.md)), without running DFT on the fine grid.
{: .lead }

## Band window {: #window }

Uniform fine grids evaluate the real-space hoppings with a box-pruned FFT and recover fine-grid wavefunctions $\psi_{n\bq}(\br_\mu)$ in ascending eigenvalue order. The size of $f(H)$ and the solver workspace is set by the coarse fit window (`nval` and `ncond`, or `number_cond_bands_coarse` in BSE), rather than by the narrower returned BSE slice. Extra bands stored in `WFN.h5` do not enlarge that fit, and narrowing only the returned BSE bands need not reduce memory. Because the BSE route adds no guard bands automatically, it warns when fewer than four extra conduction bands lie above the returned window; exciton-band runs also warn above sixteen, since an overly wide fit asks the shared basis to represent states the kernel never uses.

Fine-grid dipole preparation reads only the guarded fit window from `dipole_qsgw.h5`, `onebody.h5` (`/dipole`), or legacy `dipole.h5`, though the active operator workspace still scales as $N_{\mathrm{fit}}^2$ per component and $\bk$-point. When quasiparticle energies come from `eqp_corrections` and the guarded fit extends past the top band in the file, those extra guard bands receive the same rigid conduction scissor as [`--eqp-file`](htransform.md#-eqp-file).

Off-grid refined interpolation-point tables (`interp_points.dat` or legacy `centroids_frac_*.txt`) work directly without extra settings. On a [downfolded](downfold.md) BSE bundle, the H-transform builds an orbit-closed FFT-grid nodal basis—cached in `interp_basis_<N>_b<b0>-<b1>_df<hash>.h5` with embedded `/nodes` (legacy `galerkin_dft_*.h5` still read)—while projecting the interpolated states back onto the compact downfolded interpolation points. Dense linear algebra routing for fine-grid eigensolves is automatic from problem size and device memory.

## Keywords {: #keywords }

To write standalone fine-grid eigenvalues to `<stem>_fine.h5` (containing `kpoints`, `energies_ev`, `bands`, and the grid attributes) via `lorrax bands -i lorrax.toml`, set `[bands] kgrid_fine` in a `lorrax.toml` that has no `[bse]` section. When `[bse]` is present, `[bse] kgrid_fine` and `kshift_fine` drive in-process BSE interpolation instead:

```toml
[bands]
kgrid_fine  = [16, 16, 1]
kshift_fine = [0.0, 0.0, 0.0]
```

Fine-grid & solver controls
{: .kw-group }

| Key | Default | Meaning |
|---|---|---|
| `kgrid_fine`, `kshift_fine` | unset, `[0, 0, 0]` | Fine $\bk$-grid and offset in fractions of a fine step (`kgrid_fine_shift` in INI); shifts break symmetry for DOS sampling and are disallowed in exciton bands |
| `number_cond_bands_coarse` | `ncond` | BSE-only coarse conduction fit count, where extra bands act as guards; standalone `lorrax bands` uses `ncond` plus `--guard-bands` instead |
| `wfn_fi_q_chunk` | `0` ($\to N_k^{\mathrm{co}}$) | `[expert]` fine $\bk$-points solved per BSE batch, rounded up to a multiple of the device count |
| `get_centroids_fi` | `false` | Legacy INI toggle for standalone `<stem>_fine.h5` (auto-enabled by `[bands] kgrid_fine` when `[bse]` is absent) |
| `number_val_bands_fine`, `number_cond_bands_fine` | `nval`, `ncond` | Returned fine band window (`[bse] nval`/`ncond` in TOML; legacy `wfn_fi_min` and `wfn_fi_max` raise an error) |

Exciton-band flags (`--a-band`, `--refit-guard-bands`, `--q-per-segment`) are documented on [Exciton bands keywords](../drivers/exciton-bands/keywords.md).

## Input checks and errors {: #refusals }

!!! warning "When the driver stops"
    - Fine or BSE conduction window exceeding the fitted H-transform bands (raise `number_cond_bands_coarse`, `ncond`, or `--guard-bands`, or narrow the fine window); fewer than four guard bands above the fine window logs a warning.
    - Standalone `get_centroids_fi = true` without `kgrid_fine` or with an empty fine window, negative `wfn_fi_q_chunk`, legacy `wfn_fi_min`/`wfn_fi_max`, or a returned band hitting the $f(E) = 0$ shoulder.
