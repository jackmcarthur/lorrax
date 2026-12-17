---
driver: bse
page: keywords
---

# Input keywords

`lorrax bse` Reference for `[bse]`, CLI flags, and `[expert]` options in `lorrax.in`.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="keywords"></div>

All BSE settings live in `[bse]` of `lorrax.in` alongside `[system]` and `[gw]` ([Overview](index.md#keys)).

<span id="bands"></span><span id="fine-grid"></span><span id="spectra"></span><span id="qpath"></span>

Required
{: .kw-group }

### `nval`, `ncond` {: .kw data-type="int, int" data-default="required" #bse_bands }
Valence and conduction bands from the gap entering the BSE basis (each spinor band counts as 1).

Optional
{: .kw-group }

### `kgrid_fine`, `kshift_fine` {: .kw data-type="int[3], float[3]" data-default="GW grid, [0, 0, 0]" #kgrid_fine }
Fine $\bk$-grid `[Nx, Ny, Nz]` and optional subgrid shift (in fractions of one fine grid step, following `kgrid.x`: `(i + dk)/N`) for in-memory H-transform orbital interpolation and short-/long-range $W(0)$ densification.

### `number_cond_bands_coarse` {: .kw data-type="int" data-default="[gw] ncond" #number_cond_bands_coarse }
Coarse conduction bands entering the H-transform; pad by a couple eV (at least `ncond + 4` protecting bands) above the fine BSE window so the smooth upper filter roll-off stays safely above the target bands.

### `number_eigenvalues` {: .kw data-type="int" data-default="5" #number_eigenvalues }
Lowest exciton eigenstates converged by Davidson iterative diagonalization (`0` with `haydock = true` runs Haydock-only absorption without Davidson).

### `eqp_corrections` {: .kw data-type='"auto" | "dft" | path' data-default='"auto"' #eqp_corrections }
Quasiparticle energy source: `"auto"` picks `sigma_mnk.h5` `/qp_rotations` (QSGW) or `eqp1.dat` ($G_0W_0$); `"dft"` uses unshifted DFT energies; a path overrides explicitly.

### `haydock`, `number_iterations` {: .kw data-type="bool, int" data-default="false, 200" #haydock }
Full-window TDA Haydock recursion for broadband absorption spectra with the Haydock–Nex square-root terminator and adaptive early stopping up to `number_iterations` steps (can run alongside Davidson or alone with `number_eigenvalues = 0`; unavailable for `full_bse`, QSGW, or `rpa`).

### `dipoles`, `dipole_file` {: .kw data-type="bool | path" data-default="true" #dipoles }
`true` auto-discovers `onebody.h5` (`/dipole`); `false` skips optical matrix elements and spectra; a path or `dipole_file` overrides explicitly.

### `energy_resolution`, `broadening_type` {: .kw data-type='float (eV), "gaussian" | "lorentzian"' data-default='0.1, "gaussian"' #energy_resolution }
Spectral broadening ($\eta$, in eV) and line shape (`"gaussian"` or `"lorentzian"`).

### `omega_range_ev` {: .kw data-type="[min, max] | [min, max, step]" data-default='"auto"' #omega_range_ev }
Photon energy grid in eV; when omitted, automatically spans the solved eigenvalues and transitions.

### `polarization` {: .kw data-type="float[3]" data-default="3 Cartesian axes" #polarization }
Reciprocal-coordinate light polarization vector; leaving it unset computes all three Cartesian axes (`_b1`, `_b2`, `_b3`).

### `full_bse` {: .kw data-type="bool" data-default="false" #full_bse }
Couples resonant ($X^S$) and antiresonant ($Y^S$) blocks beyond the Tamm–Dancoff approximation (disables `haydock`).

### `spin_channel` {: .kw data-type='"auto" | "singlet" | "triplet" | "spinor" | "rpa"' data-default='"auto"' #spin_channel }
Kernel channel: `"auto"` picks singlet (scalar) or spinor (SOC); `"triplet"` solves $D - W$; `"rpa"` drops $W$ ($D + w_x V$).

### `use_velocity` {: .kw data-type="bool" data-default="true" #use_velocity }
Assert full velocity matrix elements $\mathbf{p} + i[V^{\mathrm{NL}}, \mathbf{r}]$ (`false` allows momentum-only dipoles).

### `write_eigenvectors` {: .kw data-type="bool | int" data-default="0" #write_eigenvectors }
Exciton eigenvectors written to `eigenvectors.h5`: `0`/`false` writes none, integer $N$ writes the lowest $N$, `-1`/`true` writes all solved roots.

### `qpath`, `qpath_points`, `qgrid` {: .kw data-type="list | table, int, int[3]" data-default="unset, 30, unset" #bse_qpath }
Finite-$\bQ$ momentum path and grid consumed by [`lorrax exciton-bands`](../exciton-bands/index.md).

### `exciton_q`, `extended_kernel` {: .kw data-type="float[3], bool" data-default="[0, 0, 0], false" #exciton_q }
Crystal exciton momentum `[Qx, Qy, Qz]` and full-block flag consumed by [`lorrax bsemat`](../berkeleygw-export.md#bsemat).

## Kernel, shared keys, and CLI {: #kernel }

<span id="gw-keys"></span><span id="cli"></span>Default TDA solves $A = D + w_x V - W$ ($w_x = 2$ singlet, $1$ spinor, $0$ triplet); `full_bse = true` solves the coupled $(A, B)$ system. Keep `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`) and `[gw]` (`nval`, `ncond`, `number_bands`, `interp_points_file`) unchanged from GW.

CLI flags: `-i`/`--input` (`./lorrax.in`), `--px`/`--py` (verify square mesh), `--report-file` (`bse.out`), `--out-prefix` (`absorption`).

## Expert options {: #numerics }

??? note "Expert options"
    - **Davidson:** `davidson_tol_mev` (`0.01`), `solver_max_iter`, `davidson_margin` (`8`), `davidson_margin_tol_mev`, `davidson_m_max`, `davidson_precond` (`"exact"`, `"bare"`, `"auto"`), `davidson_olsen` (`false`), `davidson_eps_shift` (`0.001` Ry).
    - **Haydock:** `haydock_terminator` (`true`, Haydock–Nex square-root terminator), `haydock_tol` (`1e-3`, adaptive early-stopping tolerance; `0` runs the full `number_iterations`).
    - **Full BSE & $W$:** `full_bse_solver` (`"davidson"` or `"dense"` $\le 4096$), `full_bse_instability` (`"refuse"` or `"continue"`), `bse_screening_diagrams` (`"w_rpa"` or `"w_bse"`).
    - **Bands, optics & heads:** `band_degeneracy` (`"strict"`, `"snap"`, `"off"`), `highest_occupied_band`, `htransform_qr_eps` (`0.001`), `dipole_position_fix`, `head_minibz_average`, `no_eps1`, `helicity_table`, `write_noeh_transitions`, `vhead`, `whead_0freq`.
