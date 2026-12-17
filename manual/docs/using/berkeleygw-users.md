# For BerkeleyGW users

How LORRAX maps onto BerkeleyGW, the differences that matter, and code-to-code benchmarks.
{: .page-summary }

LORRAX combines BerkeleyGW's `epsilon.x` and `sigma.x` into `lorrax gw`, `kernel.x` and `absorption.x` into `lorrax bse`, and `inteqp.x` into `lorrax bands`—all driven by one `lorrax.in` file. Both codes share the `WFN.h5`, `eqp0.dat`/`eqp1.dat`, `eigenvectors.h5`, and `absorption*.dat` file formats.

## Key differences {: #concepts }

- **Real-space basis instead of $\bG$-vectors.** LORRAX replaces the plane-wave $\bG$-vector basis for the dielectric matrix with a compact real-space [ISDF](../theory/isdf.md) basis built on selected real-space interpolation points.

    LORRAX automatically chooses the basis size to target a 5 meV average error in $\Sigma^{GW}$ quasiparticle energies, which you can tighten or relax with `eqp_tolerance`. The two bases are not strictly equivalent, and using LORRAX is effectively equivalent to setting `epsilon_cutoff` / `screened_coulomb_cutoff` to the full wavefunction cutoff at no extra cost.

- **Standard QE `K_POINTS automatic` (no `kgrid.x`, `nosym`, or `noinv`).** BerkeleyGW does not use time-reversal symmetry to fold $\bk$-grids, so it requires generating custom `K_POINTS crystal` lists with `kgrid.x`. LORRAX uses full spatial and time-reversal symmetry natively—just run Quantum ESPRESSO with an unshifted `K_POINTS automatic` mesh and keep symmetries on (never set `nosym`, `noinv`, or `no_t_rev`).

- **One `WFN.h5` instead of many DFT files.** BerkeleyGW requires `WFN`, shifted `WFNq`, `RHO`, `vxc.dat` (or `VXC`/`kih.dat`), and separate fine-grid wavefunctions (`WFN_fi`, `WFNq_fi`, `WFN_inteqp`).

    In LORRAX you only need a single coarse `WFN.h5`—generated with [`lorrax qe2wfn`](../utilities/qe2wfn.md) instead of `pw2bgw.x` (or an existing BerkeleyGW `WFN.h5`)—together with `data-file-schema.xml` (for symmetry, time-reversal, and spin–orbit metadata) and your **norm-conserving `*.upf` pseudopotentials only** (no USPP or PAW; needed for kinetic, ionic, and dipole matrix elements; see [QE requirements](../utilities/qe2wfn.md#dft-requirements)).

- **Empty-band extrapolation.** To accelerate empty-band convergence in $\Sigma^c$, BerkeleyGW adds the static COHSEX remainder (`exact_static_ch`). LORRAX instead evaluates a few partial band sums in one pass and fits a tail function to extrapolate to the complete plane-wave limit (`band_extrapolation = true` by default; [band extrapolation](../theory/band-extrapolation.md)).

- **Real-axis full frequency and plasmon-pole models (`"hl_ppm"`, `"gn_ppm"`, `"tangential"`).** BerkeleyGW's default Hybertsen–Louie generalized plasmon-pole model (`frequency_dependence 1`) is directly available at the top level as `[gw] frequency_dependence = "hl_ppm"` for **one-shot $G_0W_0$ on 3D bulk insulators**: LORRAX evaluates the true plane-wave $\bG$-space $f$-sum rule from static screening and valence $\rho(\bG - \bG')$ (streaming from live $\zeta$, no `write_zeta = true` required) and projects onto $K = 24$ shared real poles plus the exact static remainder in ISDF, matching BerkeleyGW $\Sigma^c$ within ~4–10 meV ([Hybertsen–Louie PPM theory](../theory/frequency-treatments.md#hl-ppm)). Because that $\bG$-space operation is implemented strictly for one-shot $G_0W_0$ (`hl_ppm_one_shot_only` refuses QSGW; `hl_head_3d_only` refuses 2D slabs), LORRAX defaults on insulators to native-ISDF Godby–Needs (`"gn_ppm"`, which works in 2D/3D and QSGW but can differ from BerkeleyGW's plasmon-pole results by ~50 meV due to basis dependence) and provides real-axis full-frequency [tangential interpolation](../theory/tangential-w.md) (`"tangential"`, ~5 meV accuracy) for insulators, metals, magnets, and QSGW.

- **In-memory interpolation and matrix-free BSE.** Both [`lorrax bands`](../utilities/bands.md) and fine-grid `lorrax bse` interpolate wavefunctions via the H-transform, which requires **all valence bands** (from band 1) plus a couple eV of **protecting conduction bands** (at least 4 bands above the target window) for accurate interpolation. `lorrax bse` applies static $V$ and $W(0)$ matrix-free in real space instead of forming `bsemat.h5`; for large systems, run [`lorrax downfold`](../utilities/downfold.md) first to compress $W$ onto the small BSE band window.

- **Optional BerkeleyGW export.** To write `epsmat.h5`/`eps0mat.h5` or `bsemat.h5` for BerkeleyGW, set `[gw] write_zeta = true` and run [`lorrax epsmat` or `lorrax bsemat`](../drivers/berkeleygw-export.md).

## Keyword mapping {: #mapping }

| BerkeleyGW (`.inp`) | LORRAX (`lorrax.in`) | Notes |
|---|---|---|
| `cell_slab_truncation` | `[system] coulomb_truncation` | `"none"`, `"slab"` (`"box"` is preprocessor-only, refused by GW/BSE) |
| `epsilon_cutoff` | `[gw] eqp_tolerance` | ISDF target error in meV (default `5.0`); `screened_coulomb_cutoff` optional for BGW matching |
| `number_bands` | `[gw] number_bands` | Extrapolated by default via `band_extrapolation` |
| `frequency_dependence` | `[gw] frequency_dependence` | `"gn_ppm"` (LORRAX default), `"hl_ppm"` (BerkeleyGW default, one-shot 3D $G_0W_0$), `"tangential"` (full frequency) |
| `band_index_min`/`max` | `[gw] nval`, `ncond` | Bands below/above gap (`nval` defaults to all valence) |
| `broadening`, `occ_broadening` | `[gw] broadening`, `smearing` | `0.25` eV default; Fermi–Dirac $k_B T$ (eV) for metals |
| `number_val`/`cond_bands_fine` | `[bse] nval`, `ncond` | Keep `number_cond_bands_coarse >= ncond + 4` |
| `WFN_fi` grid / shift | `[bse] kgrid_fine`, `kshift_fine` | Interpolated in memory via H-transform |
| `use_haydock` (`absorption.x`) | `[bse] haydock = true` | Matrix-free TDA Lanczos continued fraction (no eigenvectors) |

## Matching defaults and measured agreement {: #agreement }

LORRAX defaults are not identical to BerkeleyGW's—LORRAX enables `band_extrapolation = true`, mini-BZ bare-Coulomb averaging (`[expert] mc_average_vcoul_body = true`), and full wavefunction-cutoff screening (`screened_coulomb_cutoff` unset) by default—so out-of-the-box numbers will differ, though exact comparisons can be made carefully.

Matching all three (`band_extrapolation = false`, `mc_average_vcoul_body = false` against `cell_average_cutoff 1.0d-12`, and `screened_coulomb_cutoff = 25.0`) on 4×4×4 Si SOC (100 bands, 1,100 ISDF points) gives:

- **Full-frequency $G_0W_0$ vs. BGW contour deformation:** indirect gap **+0.1 meV** (BGW 1.0798 eV), direct gap **+1.5 meV** (3.0706 eV), **0.6 meV std** within ±1 eV of midgap.
- **Static COHSEX (60 bands, `exact_static_ch 0`, imposed head):** **0.34 meV MAE** (1.07 meV max) vs. `Sig'`.
- **3D $\bG$-space HL-PPM (`frequency_dependence = "hl_ppm"` vs. BGW `frequency_dependence 1`, 4×4×4 Si SOC, 80 bands, 15 Ry):** $\Sigma^c$ within **4–10 meV** at VBM/CBM (`-4.0` / `+10.1` meV; note use `kih.dat` in BGW when comparing NLCC pseudopotentials).
- **BGW `epsmat` import (`mode = "project"`) → `lorrax bse` vs. BGW 4.0 `absorption.x`:** **+0.67 meV** on 4×4×4 bulk Si SOC (both DFT and HL-PPM QP ladders) and **+1.9 meV** (bright–dark and A–B SOC splittings within **0.04 meV**) on 2D 3×3×1 MoS₂ SOC.

Re-enabling `band_extrapolation = true` opens that Si indirect gap by +45.8 meV; matched metal benchmarks are ongoing.
