---
driver: bse
page: keywords
---

# Input keywords

`lorrax bse` (`bse.bse_jax`) Reference for `[bse]`, CLI flags, and `[expert]` options in `lorrax.in`.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="keywords"></div>

All BSE settings live in `[bse]` of `lorrax.in` alongside `[system]` and `[gw]` ([Overview](index.md#keys)).

## `[bse]` table {: #bands }

<span id="fine-grid"></span><span id="spectra"></span><span id="qpath"></span>

| Key | Default | Meaning |
|---|---|---|
| `nval`, `ncond` | *required* | Valence and conduction bands from the gap (spinor counts 1). |
| `number_cond_bands_coarse` | `[gw] ncond` | Coarse conduction bands for H-transform; keep $\ge$ `ncond` + 4. |
| `number_eigenvalues` | `5` | Lowest excitons converged by Davidson. |
| `eqp_corrections` | `"auto"` | Picks `sigma_mnk.h5` `/qp_rotations` (QSGW) or `eqp1.dat` ($G_0W_0$); `"dft"` opts out; or explicit path. |
| `kgrid_fine`, `kshift_fine` | GW grid, `[0,0,0]` | Fine $\bk$-grid `[Nx,Ny,Nz]` and shift for in-memory H-transform + range-split $W(0)$. |
| `full_bse` | `false` | Couple resonant $X^S$ and antiresonant $Y^S$ beyond TDA (no `haydock`). |
| `spin_channel` | `"auto"` | `"auto"`, `"singlet"`, `"triplet"` ($D - W$), `"spinor"`, or `"rpa"` ($D + w_x V$). |
| `dipoles`, `dipole_file` | `true` | `true` auto-discovers `onebody.h5` (`/dipole`); `false` skips optics; `"<path>"` or `dipole_file` overrides. |
| `use_velocity` | `true` | Assert full velocity $\mathbf{p} + i[V^{\mathrm{NL}}, \mathbf{r}]$ (`false` for momentum-only). |
| `write_eigenvectors` | `0` | States written to `eigenvectors.h5`: `0`/`false` none, $N$, `-1`/`true` all. |
| `energy_resolution`, `broadening_type` | `0.1`, `"gaussian"` | Broadening $\eta$ (eV) and `"gaussian"` or `"lorentzian"` line shape. |
| `omega_range_ev` | `"auto"` | `[min, max]` or `[min, max, step]` eV; omitted auto-sizes from solved eigenvalues. |
| `polarization` | 3 Cartesian axes | Reciprocal polarization vector; unset writes `_b1`/`_b2`/`_b3`. |
| `haydock`, `number_iterations` | `false`, `200` | Full-window TDA Lanczos spectrum and step count (no `full_bse`/QSGW/`rpa`). |
| `qpath`, `qpath_points`, `qgrid` | unset, `30`, unset | Finite-$\bQ$ path and grid for [`lorrax exciton-bands`](../exciton-bands/index.md). |
| `exciton_q`, `extended_kernel` | `[0,0,0]`, `false` | Crystal exciton momentum `[Qx,Qy,Qz]` and full-block flag for [`lorrax bsemat`](../berkeleygw-export.md#bsemat). |

## Kernel, shared keys, and CLI {: #kernel }

<span id="gw-keys"></span><span id="cli"></span>Default TDA solves $A = D + w_x V - W$ ($w_x = 2$ singlet, $1$ spinor, $0$ triplet); `full_bse = true` solves the paired $(A, B)$ problem; `spin_channel = "rpa"` drops $W$. Keep `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`) and `[gw]` (`nval`, `ncond`, `number_bands`, `interp_points_file`) unchanged from GW.

CLI flags: `-i`/`--input` (`./lorrax.in`), `--px`/`--py` (verify square mesh), `--report-file` (`bse.out`), `--out-prefix` (`absorption`), `--write-noeh-transitions`.

## Expert options {: #numerics }

??? note "Expert options"
    - **Davidson:** `davidson_tol_mev` (`0.01`), `solver_max_iter`, `davidson_margin` (`8`), `davidson_margin_tol_mev`, `davidson_m_max`, `davidson_precond` (`"exact"`/`"bare"`/`"auto"`), `davidson_olsen` (`false`), `davidson_eps_shift` (`0.001` Ry).
    - **Full BSE & $W$:** `full_bse_solver` (`"davidson"`/`"dense"` $\le 4096$), `full_bse_instability` (`"refuse"`/`"continue"`), `bse_screening_diagrams` (`"w_rpa"`/`"w_bse"`).
    - **Bands, optics & heads:** `band_degeneracy` (`"strict"`/`"snap"`/`"off"`), `highest_occupied_band`, `htransform_qr_eps` (`0.001`), `dipole_position_fix`, `head_minibz_average`, `no_eps1`, `helicity_table`, `write_noeh_transitions`, `vhead`, `whead_0freq`.
