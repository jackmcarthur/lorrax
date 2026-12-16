# For BerkeleyGW users

`WFN.h5` Mapping BerkeleyGW's executables, files, and input keys onto LORRAX 1.0 `lorrax.in`.
{: .page-summary }

BerkeleyGW's plane-wave implementation runs across `epsilon.x` and `sigma.x` for GW and `kernel.x` and `absorption.x` for the BSE. LORRAX instead runs unified `lorrax <subcommand>` drivers (`lorrax gw`, `lorrax bse`, `lorrax bands`, `lorrax exciton-bands`) in an ISDF real-space basis with real-axis self-energies—all auto-discovering `-i lorrax.in` (parsed as TOML; `lorrax.toml` is also accepted as an alias) in the current directory (with `lorrax-<cmd>` and `python -m <module>` aliases supported). Both codes share BerkeleyGW's file formats: [`lorrax qe2wfn`](../utilities/qe2wfn.md) writes the exact same BerkeleyGW `WFN.h5` directly from Quantum ESPRESSO (and stock `pw2bgw.x` + `wfn2hdf.x` files work identically), quasiparticle energies interchange as `eqp0.dat` and `eqp1.dat`, `eigenvectors.h5` and absorption tables use the same layouts, and [`lorrax epsmat` and `lorrax bsemat`](../drivers/berkeleygw-export.md) convert `epsmat.h5`, `eps0mat.h5`, and `bsemat.h5` in both directions. Legacy `[cohsex]` INI decks still parse and convert with `lorrax migrate gw.in -o lorrax.in`.

## How the work divides {: #division }

| BerkeleyGW | LORRAX | Note |
|---|---|---|
| `pw2bgw.x` + `wfn2hdf.x` | [`lorrax qe2wfn`](../utilities/qe2wfn.md) (`file_io.qe2wfn`) | Streams QE `prefix.save` straight to BerkeleyGW `WFN.h5`; stock `pw2bgw.x` files remain fully compatible. |
| `epsilon.x` + `sigma.x` | [`lorrax gw`](../drivers/gw/index.md) (`gw.gw_jax`) | Single run computes $\chi^0$, $W$, and $\Sigma$; `[gw] restart = "do_preprocessing"` also builds missing preprocessing files automatically. |
| `kernel.x` + `absorption.x` | [`lorrax bse`](../drivers/bse/index.md) (`bse.bse_jax`) | Matrix-free BSE (fused factorized exchange for TDA and full BSE) with in-process fine-grid H-transform and `srlr` $W$; optional [`lorrax downfold`](../utilities/downfold.md) compresses $V$ and $W(0)$ first. |
| `absorption.x` (`haydock`) | `lorrax bse` (`[bse] haydock = true`) | Runs Haydock recursion after Davidson in the same job. |
| `inteqp.x` | [`lorrax bands`](../utilities/htransform.md) (`bandstructure.htransform`) | DFT or QP bands on `[bands] kpath` or `kgrid_fine`, caching `interp_basis_<N>.h5`. |
| `kernel.x` (`exciton_Q_shift`) | [`lorrax exciton-bands`](../drivers/exciton-bands/index.md) (`bse.exciton_bands`) | Finite-$\bQ$ exciton dispersion along `[bse] qpath` directly from `tmp/interactions.h5`. |
| `WFNq`, `vxc.dat`, `kih.dat`, `vmtxel` | [`lorrax onebody`](../utilities/kin-ion.md) (`psp.get_onebody_mtxels`) | Single-pass `onebody.h5` holding `/kin_ion` ($T+V^{\mathrm{ion}}$), `/dipole` ($\bq\to 0$ head + optical dipoles), and `/parallel_transport` (QSGW Berry links). Standalone `lorrax kin-ion` and `lorrax dipole` wrappers remain available. |
| `epsilon_cutoff` | `[gw] screened_coulomb_cutoff` + [`lorrax interp-points`](../utilities/centroids.md) | `screened_coulomb_cutoff` directly truncates RPA screening to match `epsilon_cutoff` (unset = full `bare_coulomb_cutoff`); `lorrax interp-points` selects orbit-closed real-space ISDF interpolation points (`interp_points.dat`). |

Stage Quantum ESPRESSO's `data-file-schema.xml` (copied automatically by `lorrax qe2wfn`) and `*.upf` pseudopotential files in the run directory as well ([Required DFT inputs](inputs-from-dft.md)).

### Files {: #files }

| BerkeleyGW | LORRAX | Note |
|---|---|---|
| `WFN.h5` | `WFN.h5` ([`wfn_file`](../drivers/gw/keywords.md#wfn_file)) | Identical BerkeleyGW HDF5 v1 schema, written by [`lorrax qe2wfn`](../utilities/qe2wfn.md) or `pw2bgw.x` + `wfn2hdf.x`; must be complex (`real_or_complex = 2`) with `nspin = 1`, scalar or spinor. |
| `WFNq`, `WFN_fi`, `WFNq_fi` | None needed | The $\bq\to 0$ head comes from `onebody.h5` (`/dipole`); fine grids come from `[bse]` [`kgrid_fine`](../drivers/bse/keywords.md#kgrid_fine). |
| `vxc.dat`, `kih.dat`, `vmtxel` | `onebody.h5` | Single container holding `/kin_ion`, `/dipole`, `/parallel_transport`, and optional `/hall` (legacy standalone `kin_ion.h5` and `dipole.h5` remain readable). |
| `epsmat.h5`, `eps0mat.h5` | `tmp/interactions.h5` | Stores $V_\bq$, static $W_\bq(0)$, `W0_lr`, compact low-$\bG$ slab shells `zeta_vq_lr`, and head tensors (legacy `tmp/isdf_tensors_<N>.h5` remains readable). [`lorrax epsmat`](../drivers/berkeleygw-export.md#epsmat) exports to BGW or projects BGW `epsmat.h5` into LORRAX for $\Sigma$. |
| `eqp0.dat`, `eqp1.dat` | `eqp0.dat`, `eqp1.dat`, `sigma_mnk.h5` | `eqp*.dat` share BerkeleyGW's exact layout ([format](../drivers/gw/files.md#eqp)); `sigma_mnk.h5` also embeds `/qp_rotations` ($U_{mn\bk}$, $E^{\mathrm{QP}}$), replacing standalone `qp_wfn_rotations.h5`. |
| `bsemat.h5` | [`lorrax bsemat`](../drivers/berkeleygw-export.md#bsemat) (`bse.bsemat_cli`) | Export only; `lorrax bse` applies the kernel matrix-free. |
| `eigenvectors.h5`, `absorption_*.dat`, `eigenvalues*.dat` | Same formats (`_b1`–`_b3` per axis) | BerkeleyGW 4.0 layout; Haydock writes `absorption_haydock[_b{1,2,3}]_eh.dat`, and `absorption*_noeh.dat` is always written (per-transition `eigenvalues*_noeh.dat` is opt-in via `[expert] write_noeh_transitions = true`). |

!!! important "`tmp/zeta.h5` is skipped by default (`write_zeta = false`)"
    LORRAX 1.0 skips writing `tmp/zeta.h5` by default (`[gw] write_zeta = false`) because GW restarts, BSE (including `kgrid_fine`), `lorrax exciton-bands` (`ongrid`, `refit`, `interp`), `lorrax downfold`, and TD-aGW all run directly from `tmp/interactions.h5`. **Only** plane-wave BerkeleyGW exports (`lorrax epsmat` and `lorrax bsemat`) require `tmp/zeta.h5`. If a finished GW run skipped it, backfill `tmp/zeta.h5` cheaply without recomputing $\chi^0$ or $W$ by re-running `lorrax gw` in the same directory with `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"` (INI: `compute_mode = x_only`).

## Conceptual differences {: #concepts }

<span id="isdf"></span>**ISDF interpolation points and `screened_coulomb_cutoff`.** LORRAX compresses every pair density onto $N_\mu$ orbit-closed real-space interpolation points $\br_\mu$ (`interp_points.dat`), turning $V_\bq$, $\chi^0_\bq$, and $W_\bq$ into $N_\mu \times N_\mu$ matrices ([ISDF](../theory/isdf.md)). By default, `[centroids] n_centroids = "auto"` and `refine = "auto"` pick the point count from the wavefunction densities and refine whole symmetry orbits off the FFT grid, cutting $N_\mu$ by 32–56% relative to unrefined grids ([Interpolation points](../utilities/centroids.md)). In production, leave `screened_coulomb_cutoff` unset so screening uses the full `bare_coulomb_cutoff` sphere; when benchmarking directly against BerkeleyGW at a lower `epsilon_cutoff`, set `[gw] screened_coulomb_cutoff` to match `epsilon_cutoff` so the RPA Dyson equation uses a truncated screened Coulomb matrix $V_{\mathrm{scr}}$ while bare exchange keeps `bare_coulomb_cutoff`. On large supercells, an optional `lorrax downfold` step projects static $V$, $W(0)$, `W0_lr`, and head wings onto a compact BSE-window basis, cutting BSE memory by $(N_{\mu_L}/N_{\mu_S})^2$ ([Downfold](../utilities/downfold.md)).

<span id="real-time"></span><span id="real-axis"></span>**Real-time $\chi^0$/$\Sigma$ and the tangential real-axis $W$ model.** Rather than summing over $(v, c, \bk)$ transitions with energy denominators, LORRAX forms $\chi^0$ and $\Sigma^c$ from real-time Green's-function products on minimax time nodes ([Time–frequency](../theory/time-frequency.md)). Its default full-frequency treatment (`frequency_dependence = "tangential"`) represents the correlation part of the screened interaction as a single set of shared real poles per $\bq$:

$$
W^c_\bq(\mu,\nu;z) = \sum_j b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z - \Omega_{j\bq}} - \frac{1}{z + \Omega_{j\bq}}\right].
$$

With this shared-pole representation, LORRAX evaluates $\Sigma^c(\omega)$ directly on the real frequency axis without analytic continuation or a dense frequency grid for $\varepsilon^{-1}$ ([Tangential W](../theory/tangential-w.md)). Exact contour deformation via `frequency_dependence = "cd"` is also available as a pole-free reference ([Contour deformation](../theory/contour-deformation.md#compare-bgw)).

<span id="head"></span>**The $\bq \to 0$ head without `WFNq`.** LORRAX constructs the $\bq \to 0$ head analytically from the velocity matrix elements in `onebody.h5` (`/dipole`), including the nonlocal pseudopotential commutator, and folds local-field effects in from the wings and $\Gamma$ body ([q → 0 head](../theory/q0-head.md#bgw)). For code-to-code comparisons, you can still impose BerkeleyGW's head values via `[expert]` `vhead`, `whead_0freq`, and `whead_imfreq`, or read a static head via `wcoul0_source = "epshead"`.

<span id="kpoints"></span>**Full symmetries with `K_POINTS automatic`.** LORRAX unfolds Quantum ESPRESSO's automatic mesh using all symmetry operations in the WFN header together with time-reversal compositions from `data-file-schema.xml` ([Required DFT inputs](inputs-from-dft.md#kgrid)). It also reads `WFN.h5` files built from `kgrid.x`, so one wavefunction file can serve both codes in a benchmark.

<span id="memory"></span>**Memory trade-off.** Keeping $G_{\bk_{\mathrm{irr}}}(\br_\mu,\br_\nu)$ resident across the irreducible $\bk$-grid enables fast FFT convolutions over $\bk$ and $\bq$, but means memory scales as $N_k N_\mu^2 / P$ rather than treating one $\bk$ and $\bq$ at a time ([Running on clusters](clusters.md)).

## Mapping input files to `lorrax.in`

### `epsilon.inp` {: #epsilon }

| BerkeleyGW (`epsilon.inp`) | LORRAX (`lorrax.in`) | Note |
|---|---|---|
| `epsilon_cutoff` | `[gw]` [`screened_coulomb_cutoff`](../drivers/gw/keywords.md#screened_coulomb_cutoff) | Directly truncates RPA screening in Ry (unset = `bare_coulomb_cutoff`). Pair with `[centroids] n_centroids = "auto"` for the ISDF real-space basis ([Interpolation points](../utilities/centroids.md)). |
| `number_bands` | `[gw]` [`number_bands_chi`](../drivers/gw/keywords.md#number_bands_chi) | `[gw]` [`number_bands`](../drivers/gw/keywords.md#number_bands) sets both $\chi^0$ and $\Sigma$ sums. |
| `frequency_dependence` | `[gw]` [`frequency_dependence`](../drivers/gw/keywords.md#frequency_dependence) | Shared by screening and $\Sigma$ (values below). |
| `imaginary_frequency` (eV) | `[expert]` [`ppm_omega_p`](../drivers/gw/keywords.md#ppm_omega_p) (Ry) | Default `2.0` Ry for `gn_ppm`, `200` Ry for `hl_ppm`. |
| `broadening` | `[gw]` [`broadening`](../drivers/gw/keywords.md#broadening) | Enters $\Sigma$ only (default `0.25` eV); $\chi^0$ runs at complex $z$. |
| `cell_slab_truncation` | `[system]` [`coulomb_truncation`](../drivers/gw/keywords.md#coulomb_truncation) `= "slab"` | `"none"` for 3D bulk, `"slab"` for 2D, and `"box"` for 0D preprocessors. |
| `occ_broadening` | `[gw]` [`smearing`](../drivers/gw/keywords.md#smearing) (eV) | Fermi–Dirac $k_B T$ for metals (e.g. `0.1` eV ≈ 1160 K; typical range `0.05`–`0.1` eV). Note that `[expert]` [`occ_broadening`](../drivers/gw/keywords.md#occ_broadening) is a separate key for the MP1 width of QSGW insulator heads. |
| `number_valence_pools`, `nfreq_group`, `accel_*` | `[expert]` [`memory_per_device_gb`](../drivers/gw/keywords.md#memory_per_device_gb) | Layout and memory controls only (linear algebra routing is automatic); physics is unchanged. |

Frequency-grid controls such as `init_frequency`, `delta_frequency`, and `plasma_freq`, along with explicit `qpoints` or `qgrid` blocks, Fermi-level overrides, subspace keys, and `use_wfn_hdf5`, are handled automatically in LORRAX. Wire and spherical truncations, `degeneracy_check_override`, `number_core_excluded`, and one-shot `eqp_corrections` inside $\chi^0$ (use QSGW instead) have no counterpart.

### `sigma.inp` {: #sigma }

| BerkeleyGW (`sigma.inp`) | LORRAX (`lorrax.in`) | Note |
|---|---|---|
| `frequency_dependence -1 / 0 / 1 / 3 / 2` | `[gw]` [`frequency_dependence`](../drivers/gw/keywords.md#frequency_dependence) `= "hf" / "cohsex" / "hl_ppm" / "gn_ppm" / "tangential"` | Use `"cd"` for exact contour deformation ([Frequency treatments](../theory/frequency-treatments.md#compare-table)). |
| `number_bands` | `[gw]` [`number_bands_sigma`](../drivers/gw/keywords.md#number_bands_sigma) | Extrapolated by default via [`band_extrapolation`](../drivers/gw/keywords.md#band_extrapolation) `= true`. |
| `band_index_min`, `band_index_max`, `diag` | `[gw]` [`nval`](../drivers/gw/keywords.md#nval), [`ncond`](../drivers/gw/keywords.md#ncond) | The full band matrix is computed automatically. Always pass an explicit `nval` subset near the VBM or $E_F$ so deep states skip fine near-grid quadrature and stay DFT-pinned in QSGW. |
| `init/delta/max_frequency_eval` | `[gw]` [`sigma_omega_range`](../drivers/gw/keywords.md#sigma_omega_range) `= [lo, hi]` | Active on every dynamic run, in eV relative to $E_F$ or VBM (default: requested QP span ± 2 eV). The ratio $(\omega_{\max}-\omega_{\min})/\eta$ sets the minimax node count and $\Sigma$ runtime. |
| `bare_coulomb_cutoff` | `[expert]` [`bare_coulomb_cutoff`](../drivers/gw/keywords.md#bare_coulomb_cutoff) | Default `ecutwfc`; bounds $V_\bq$ in bare exchange $\Sigma^x$ (and in $W$ when `screened_coulomb_cutoff` is unset). |
| `screened_coulomb_cutoff` | `[gw]` [`screened_coulomb_cutoff`](../drivers/gw/keywords.md#screened_coulomb_cutoff) | Matches BerkeleyGW's `epsilon_cutoff` / `screened_coulomb_cutoff` in Ry ($\le$ `bare_coulomb_cutoff`); leave unset in production to keep full-sphere screening. |
| `cell_average_cutoff` | `[expert]` [`mc_average_vcoul_body`](../drivers/gw/keywords.md#mc_average_vcoul_body) | See [Conventions](#conventions). |
| `write_vcoul` | `[expert]` [`use_bgw_vcoul`](../drivers/gw/keywords.md#use_bgw_vcoul), [`bgw_vcoul_file`](../drivers/gw/keywords.md#bgw_vcoul_file) | Imports `sigma.x`'s `vcoul` table rather than `epsilon.x`'s. |
| `dont_use_vxcdat`, `use_kihdat` | `onebody.h5` (`/kin_ion`) or `[gw]` [`kin_ion_file`](../drivers/gw/keywords.md#kin_ion_file) | Always uses $T + V^{\mathrm{ion}}$ from `onebody.h5` (or legacy `kin_ion.h5`) instead of `vxc.dat` or `kih.dat`. |
| `invalid_gpp_mode` (`3/0/2`) | `[expert]` [`ppm_invalid_mode`](../drivers/gw/keywords.md#ppm_invalid_mode) (`"static_limit"`, `"zero"`, `"2ry"`) | BerkeleyGW mode 1 (`imaginary`) is unsupported. |
| `tol_degeneracy` | `[expert]` [`degen_avg_tol_ry`](../drivers/gw/keywords.md#degen_avg_tol_ry), [`no_degen_averaging`](../drivers/gw/keywords.md#no_degen_averaging) | Both default to $10^{-6}$ Ry. |
| `eqp_corrections` | `[gw]` [`calculation`](../drivers/gw/keywords.md#calculation) `= "qsgw"` | Full self-consistent QSGW ([QSGW](../theory/qsgw.md)). |

Keys with no LORRAX counterpart include `exact_static_ch`, `use_epsilon_remainder`, `gpp_broadening`, `spin_index_*`, `avgpot`, and `spline_scissors`. LORRAX also omits `finite_difference_*` because it differentiates on shell for $Z$, infers `screening_*` from the occupations, and evaluates the full WFN wedge rather than an explicit `kpoints` list—use [`lorrax bands`](../utilities/htransform.md) to interpolate onto arbitrary $\bk$-points.

### `kernel.inp` and `absorption.inp` {: #kernel }

<span id="absorption"></span>There is no separate kernel step for `lorrax bse`, which applies $V$ and $W(0)$ matrix-free from `tmp/interactions.h5` (without needing `tmp/zeta.h5`). When exporting BerkeleyGW's `bsemat.h5`, [`lorrax bsemat`](../drivers/berkeleygw-export.md#bsemat) reads `[bsemat]` (`wfn_co`, `bgw_eps`, `gauge`, `q0_body`, `mu_small`, `output`) alongside `[bse]` `nval`, `ncond`, `extended_kernel`, and `exciton_q_shift`, with CLI flags overriding `[bsemat]` (and requires `tmp/zeta.h5`; see the backfill recipe above if GW used the default `write_zeta = false`).

| BerkeleyGW (`absorption.inp`) | LORRAX (`[bse]` in `lorrax.in`) | Note |
|---|---|---|
| `number_val_bands_fine`, `number_cond_bands_fine` | [`nval`](../drivers/bse/keywords.md#number_val_bands_fine), [`ncond`](../drivers/bse/keywords.md#number_cond_bands_fine) | BerkeleyGW aliases `number_val_bands` and `number_cond_bands` are also accepted. |
| `number_cond_bands_coarse` | [`number_cond_bands_coarse`](../drivers/bse/keywords.md#number_cond_bands_coarse) | Default `[gw] ncond`; keep at least 4 above `[bse] ncond`. |
| `highest_occupied_band` | `[expert]` [`highest_occupied_band`](../drivers/bse/keywords.md#highest_occupied_band) | Default is WFN `ifmax`; `lowest_occupied_band` is unsupported. |
| `WFN_fi` grid and shift | [`kgrid_fine`](../drivers/bse/keywords.md#kgrid_fine), [`kshift_fine`](../drivers/bse/keywords.md#kgrid_fine_shift) | In-process H-transform and `srlr` $W$; no fine-grid DFT file is needed. |
| `eqp_corrections`, `eqp_co_corrections` | [`eqp_corrections`](../drivers/bse/keywords.md#eqp_corrections) | `"auto"` picks `sigma_mnk.h5` (`/qp_rotations`, or legacy `qp_wfn_rotations.h5`) for QSGW or `eqp1.dat` for $G_0W_0$; explicit `.dat` or `.h5` paths are also accepted. |
| `diagonalization` | [`number_eigenvalues`](../drivers/bse/keywords.md#number_eigenvalues) | Distributed block Davidson (`[expert] full_bse_solver = "dense"` is only for `full_bse = true`). |
| `haydock`, `number_iterations` | [`haydock`](../drivers/bse/keywords.md#haydock), `number_iterations` | Lorentzian full-window spectrum (TDA only). |
| `full_bse` | [`full_bse`](../drivers/bse/keywords.md#full_bse) | Default `false` (Tamm–Dancoff approximation). |
| `spin_singlet`, `spin_triplet`, `spinor`, `local_fields` | [`spin_channel`](../drivers/bse/keywords.md#spin_triplet) | `"auto"` (singlet or spinor), `"singlet"`, `"triplet"`, `"spinor"`, or `"rpa"`. |
| `use_velocity` / `use_momentum` | [`use_velocity`](../drivers/bse/keywords.md#dipole_file) (`true` / `false`) | Checked against `onebody.h5` (`/dipole`) or [`dipole_file`](../drivers/bse/keywords.md#dipole_file); build momentum-only files with `lorrax dipole --skip-vnl`. |
| `polarization` | [`polarization`](../drivers/bse/keywords.md#polarization) | Reciprocal-lattice `[b1, b2, b3]`; omit to compute all three Cartesian axes (`_b1`–`_b3`). |
| `energy_resolution`, `gaussian/lorentzian_broadening`, `delta_frequency` | [`energy_resolution`](../drivers/bse/keywords.md#energy_resolution), `broadening_type`, `omega_range_ev` | Default `0.1` eV, `"gaussian"`, and `[0, 15]` (or `[min, max, step]`). |
| `write_eigenvectors` | [`write_eigenvectors`](../drivers/bse/keywords.md#write_eigenvectors) | `-1` or `true` writes all computed states. |
| `degeneracy_check_override` | `[expert]` [`band_degeneracy`](../drivers/bse/keywords.md#band_degeneracy) `= "off"` | Or `"snap"` to widen across split multiplets. |

There is no LORRAX counterpart for `kernel_k_interpolation`, `delaunay_interpolation`, `noeh_only` (broadened `absorption*_noeh.dat` spectra are always written alongside excitonic files, while per-transition `eigenvalues*_noeh.dat` is opt-in via `[expert] write_noeh_transitions = true`), `use_dos`, `voigt_broadening`, `lanczos`, `exchange_factor`, `direct_factor`, `tddft`, or `screen_exchange`.

## Conventions that move numbers {: #conventions }

Each row below is a place where the two codes, given the same `WFN.h5`, compute different objects by default and must be matched explicitly in a comparison:

| Convention | BerkeleyGW default | LORRAX default | How to match |
|---|---|---|---|
| Mini-BZ bare Coulomb average | `cell_average_cutoff` (averages all elements and rescales wings in bulk) | `[expert] mc_average_vcoul_body = true` (averages smallest $|\bq+\bG|$ per $\bq\neq 0$, no wing rescaling) | Set `cell_average_cutoff 1.0d-12` and `mc_average_vcoul_body = false`, or import `sigma.x`'s `vcoul` with `use_bgw_vcoul = true`. |
| Screened Coulomb cutoff | Truncated at `epsilon_cutoff` | Full `bare_coulomb_cutoff` (`ecutwfc`) | Set `[gw] screened_coulomb_cutoff` to match `epsilon_cutoff` (or raise `epsilon_cutoff`). |
| $\Sigma^c$ band sum | Truncated at `number_bands` | Extrapolated (`band_extrapolation = true`) | Set `band_extrapolation = false`, or read the `*_raw` columns of `sigma_diag.dat`. |
| $\bq \to 0$ head | Shifted-$\bq_0$ $\varepsilon^{-1}_{00}$ | Mini-BZ averaged $S^{\mathrm{eff}}_{ab}(z)$ from `onebody.h5` (`/dipole`) | Impose `vhead` (row 1 of `sigma.x` `vcoul`), `whead_0freq`, and for GN-PPM `whead_imfreq` in Ry·bohr³ ([imposed heads](../theory/q0-head.md#bgw-impose)). |
| Plasmon pole & invalid modes | GN (`frequency_dependence 3`, 2 Ry); `invalid_gpp_mode 3` | `gn_ppm` (`ppm_omega_p = 2.0` Ry, `ppm_invalid_mode = "static_limit"`; also clips extreme 0.2% tails) | Compare GN-PPM (`hl_ppm` defaults to 200 Ry and is still in progress). |
| Coulomb hole | `exact_static_ch 1` in COHSEX (`0` in PPM) | Partial sum over `number_bands_sigma` | Set `exact_static_ch 0` in BGW COHSEX and compare the primed `CH'` and `Sig'` columns. |
| $V^{xc}$ subtraction | $E + \Sigma - V^{xc}$ (`vxc.dat`) | $T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma$ (`onebody.h5` `/kin_ion`) | Align both codes to their own VBM before comparing energies. |
| $Z$ factor | Forward finite difference (1.0 eV) | Exact on-shell derivative | Compare `eqp0.dat` first, then `eqp1.dat`. |

### Comparing outputs {: #outputs }

`sigma_diag.dat` uses **0-based** band indices (`n=18` corresponds to BerkeleyGW band 19), in eV, joined by crystal $\bk$-coordinate modulo a reciprocal lattice vector:

| `sigma_diag.dat` | `sigma_hp.log` |
|---|---|
| `sigX` / `sigC` / `sigXC` | `X` / `SX-X + CH'` (PPM) or `Re Cor` (full freq.) / `Sig'` |
| `sigSX` / `sigCOH` / `sigTOT` (COHSEX) | `X + SX-X` / `CH'` / `Sig'` |
| `Eo` / `Z` / `VH` | `Emf` / `Znk` / *(BGW subtracts `Vxc`)* |

## Worked translation {: #translate }

Consider a full-frequency Si calculation with spin–orbit coupling on a 4 × 4 × 4 grid (8 occupied spinor bands). In BerkeleyGW, that workflow spans four input files: `epsilon.inp` sets `epsilon_cutoff 25`, `number_bands 100`, and `frequency_dependence 2`, while `sigma.inp` evaluates bands 1–24 with `cell_average_cutoff 1.0d-12`. On the BSE side, `kernel.inp` requests 4 valence and 4 conduction bands and `absorption.inp` runs 200 Haydock iterations with `use_momentum` and 0.1 eV broadening. In LORRAX 1.0, all four collapse into one `lorrax.in`:

```toml
[system]
coulomb_truncation = "none"
kgrid              = [4, 4, 4]

[gw]
calculation             = "g0w0"
frequency_dependence    = "tangential"       # BGW frequency_dependence 2
restart                 = "do_preprocessing" # auto-builds interp_points.dat and onebody.h5
number_bands            = 100                # leave >= 1 spare band in WFN.h5
nval                    = 8                  # subset near gap (skip deep semicore on larger cells)
ncond                   = 16                 # bands 1-24 = 8 occ + 16 cond
sigma_omega_range       = [-10.0, 10.0]      # eV rel. to VBM
broadening              = 0.25               # eV; (w_max - w_min)/eta sets minimax nodes & Sigma cost
screened_coulomb_cutoff = 25.0               # matches BGW epsilon_cutoff 25 (omit in production)
band_extrapolation      = false              # omit in production; only to match truncated BGW

[interp_points]
n_points    = "auto"                  # off-grid Coulomb refinement enabled by default
p_tolerance = 5.0                     # meV bare-exchange RMS (calibrated range 1.0–10.0)
refine      = "auto"

[bse]
nval               = 4
ncond              = 4
eqp_corrections    = "auto"           # or "eqp1.dat" (BGW eqp1.dat also accepted in WFN k-order)
use_velocity       = false            # matches BGW use_momentum
dipole_file        = "dipole_p_only.h5"
haydock            = true
number_iterations  = 200
energy_resolution  = 0.1

# Optional for large supercells before BSE:
# [downfold]
# output_restart = "bse_small"
# n_centroids    = "auto"

[expert]                              # omit in production; only to match BGW defaults
mc_average_vcoul_body = false         # matches cell_average_cutoff 1.0d-12
```

Run the pipeline with `$RUN` from [Quickstart](quickstart.md#launch) (convert `Si.save` first with `lorrax qe2wfn` if not reusing a `pw2bgw.x` file):

```bash
$RUN gw                                                        # auto-builds interp_points.dat & onebody.h5, then epsilon + sigma
$RUN dipole --skip-vnl --out dipole_p_only.h5                  # momentum-only dipole matching BGW use_momentum
$RUN bse                                                       # replaces kernel.x + absorption.x
```

If you prefer explicit preprocessing steps instead of `restart = "do_preprocessing"`, run `$RUN interp-points` and `$RUN onebody` before `$RUN gw`. For BSE kernel comparisons, pass both codes the same `eqp1.dat`—a BerkeleyGW `eqp1.dat` is accepted when its $\bk$-points match `WFN.h5` order—and compare $\varepsilon_2(\omega)$.

## Measured agreement {: #agreement }

The table below compares LORRAX and BerkeleyGW on the same `WFN.h5` with `band_extrapolation = false` and `[expert] mc_average_vcoul_body = false` against `cell_average_cutoff 1.0d-12`, measured on the $\omega$ grid with a ±0.5 eV $Z$ stencil:

| Run | Quantity | LORRAX − BerkeleyGW |
|---|---|---|
| Full-frequency $G_0W_0$, Si SOC, 4×4×4, 100 bands, 1,100 interpolation points (BGW: CD, `epsilon_cutoff 25`) | Indirect gap (BGW 1.0798 eV) | +0.1 meV |
| | Direct gap (3.0706 eV) | +1.5 meV |
| | `eqp1`, 12 states within ±1 eV of midgap (VBM-aligned) | 0.6 meV std, 1.7 meV max |
| | `eqp1`, 142 states within ±10 eV | 6.4 meV std, 22.8 meV max (`eqp0`: 2.5, 8.7 meV) |
| Static COHSEX, Si 4×4×4, 60 bands, 960 interpolation points (BGW: `exact_static_ch 0`, imposed head) | Screened exchange vs `X + (SX-X)` | 0.10 meV MAE, 0.27 meV max |
| | Coulomb hole vs `CH'` | 0.35 meV MAE, 1.26 meV max |
| | Total vs `Sig'` | 0.34 meV MAE, 1.07 meV max |

Turning LORRAX's two production defaults back on moves the numbers noticeably: `band_extrapolation = true` lowers every state by about 155 meV and opens the indirect gap to 1.1256 eV (+45.8 meV), while `mc_average_vcoul_body = true` shifts COHSEX $\Sigma^x$ by 136 meV MAE. The full-frequency LORRAX run finished in 55 s on four A100 GPUs. No metal or slab has a matched comparison yet.
