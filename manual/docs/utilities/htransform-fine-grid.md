# Fine-grid interpolation

`bandstructure.bse_setup.compute_wfns_fi` In-process H-transform interpolation of fine-grid wavefunctions, QP energies, and dipoles without `WFN_fi`.
{: .page-summary }

`lorrax bse` and `lorrax exciton-bands` invoke the [H-transform](htransform.md) **in process** to build fine-grid wavefunctions $\psi_{n\bk}(\br_\mu)$, QP energies $E^{\mathrm{QP}}_{n\bk}$ (including rotated QSGW states from `sigma_mnk.h5` `/qp_rotations`), and optical dipoles on `[bse] kgrid_fine`. For [exciton bands](../drivers/exciton-bands/index.md), the same pass also supplies shifted electron states $\psi_{c,\bk+\bQ}$, eliminating `WFN_fi` altogether.
{: .lead }

## Band window and BSE interpolation {: #window }

!!! warning "Band 1 (all valence bands) + explicit BSE guard bands"
    Fine-grid H-transform strictly requires **all valence bands from band 1** (barring a verified $\ge 3.0\text{ eV}$ semicore gap) and **at least 4 protecting conduction guard bands** above the optical window. Unlike `lorrax bands`, BSE adds **zero** guards automatically: keep `[bse] number_cond_bands_coarse` (default `[gw] ncond`) $\ge$ `[bse] ncond + 4`, and at most `[bse] ncond + 16` for `exciton-bands` so excess empty states never dilute the basis.

LORRAX evaluates the hoppings $f(H)_\bR$ onto `[bse] kgrid_fine` via box-pruned FFT with bit-exact 1-$\bR$ streaming, so device workspace scales with the coarse fit window (`nval` + `number_cond_bands_coarse`) rather than the narrower BSE slice. Dipoles are read only across that guarded window from `dipole_qsgw.h5` or `onebody.h5` (`/dipole`), and guard bands above `eqp1.dat` receive a rigid scissor ([`--eqp-file`](htransform.md#-eqp-file)). On [downfolded](downfold.md) bundles, LORRAX caches an FFT-grid basis (`interp_basis_<N>_b<b0>-<b1>_df<hash>.h5`) and projects the interpolated states onto the downfolded points.

## Standalone fine grids and keywords {: #keywords }

To dump standalone fine-grid eigenvalues (`<stem>_fine.h5`) with `lorrax bands`, set `[bands] kgrid_fine` in a deck without `[bse]`:

```toml
[bands]
kgrid_fine  = [16, 16, 1]
kshift_fine = [0.0, 0.0, 0.0]
```

| Key | Default | Meaning |
|---|---|---|
| `kgrid_fine`, `kshift_fine` | unset, `[0,0,0]` | Fine mesh and fractional step offset (shifts are forbidden in `exciton-bands`). |
| `[bse] nval`, `ncond` | from `[gw]` | Returned fine-grid BSE valence and conduction bands. |
| `[bse] number_cond_bands_coarse` | `[gw] ncond` | Coarse conduction fit supplying guard bands above `[bse] ncond`. |
| `[expert] wfn_fi_q_chunk` | `0` ($\to N_k^{\mathrm{co}}$) | Fine $\bk$-points per batch (rounded to a device-count multiple). |

Exciton-band flags live on [Exciton bands keywords](../drivers/exciton-bands/keywords.md).

## Input checks {: #refusals }

Startup halts if `[bse] ncond` exceeds the coarse fitted bands, band 1 is dropped without a $\ge 3.0\text{ eV}$ gap, any returned band hits $f(E)=0$, `wfn_fi_q_chunk < 0`, or `kshift_fine` is nonzero in `exciton-bands`; leaving fewer than 4 guard bands emits a warning.
