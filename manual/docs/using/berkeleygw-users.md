# For BerkeleyGW users

`lorrax.in` Architectural shifts, keyword mappings, and code-to-code parity for BerkeleyGW veterans.
{: .page-summary }

BerkeleyGW separates GW and BSE across `epsilon.x`, `sigma.x`, `kernel.x`, `absorption.x`, and `inteqp.x`, each with its own deck and plane-wave wavefunction file. LORRAX collapses that chain into one TOML deck (`lorrax.in`) and unified `lorrax <subcommand>` drivers using ISDF real-space compression and real-axis self-energies. Both codes share `WFN.h5`, `eqp0.dat`/`eqp1.dat`, `eigenvectors.h5`, and `absorption*.dat` formats.

## Five shifts that matter {: #concepts }

**One `WFN.h5`, no auxiliary wavefunctions.** Run [`lorrax qe2wfn`](../utilities/qe2wfn.md) once on QE's `prefix.save/` (or reuse `pw2bgw.x` + `wfn2hdf.x`), stage `data-file-schema.xml` and `*.upf`, and stop. No fine-grid (`WFN_fi`), shifted-grid (`WFNq`, `WFNq_fi`), or $\bk$-path (`WFN_inteqp`) wavefunctions are needed. Instead, `onebody.h5`—built inline via `restart = "do_preprocessing"`—supplies `/dipole` (optical dipoles and the analytic $\bq \to 0$ head, including the nonlocal commutator) plus `/kin_ion` ($T + V^{\mathrm{ion}}$) in place of `vxc.dat` and `kih.dat`, and LORRAX unfolds QE's automatic mesh directly without `kgrid.x`.

**Real-frequency-axis GW.** Rather than summing plane-wave $(v,c,\bk)$ transitions in $\bG$-space, LORRAX compresses pair densities onto $N_\mu$ orbit-closed real-space points (`p_tolerance = 5.0` meV default) and evaluates $\Sigma(\omega)$ directly on the real axis from real-time Green's functions. Insulators default to `frequency_dependence = "gn_ppm"`; choose `"tangential"` for full-frequency RPA on insulators or metals without analytic continuation. Unlike BerkeleyGW's truncated sums, `band_extrapolation = true` is on by default, screening uses the full bare Coulomb cutoff at no extra cost, and automatic three-tier GPU → host → disk streaming keeps device memory scaling as $N_q^0$.

**H-transform requires all valence bands plus protecting conduction bands.** Both [`lorrax bands`](../utilities/htransform.md) (replacing `inteqp.x`) and fine-grid `lorrax bse` / `exciton-bands` interpolate eigenvalues and eigenvectors, propagating rotated QSGW orbitals directly from coarse `WFN.h5`. Because of the formalism, the H-transform imposes a stricter band window than `inteqp.x` or Wannier90: it requires **all valence bands** from band 1 so the occupied-subspace projector stays analytic in $\bk$ (skipping deep semicore only across a verified $\ge 3$ eV gap), together with at least **four protecting conduction bands** above the target window to absorb the smooth upper spectral cutoff where $f'(E) \to 0$. Standalone `lorrax bands` adds four guard bands automatically; in `[bse]`, keep `number_cond_bands_coarse` (defaulting to `[gw] ncond`) at least 4 above `[bse] ncond`.

**Range-split $W$ interpolation and `lorrax downfold` in BSE.** Instead of dual-grid kernel interpolation, [`lorrax bse`](../drivers/bse/index.md) applies static $V$ and $W(0)$ matrix-free in real space, splitting $W(0) = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ so long-range screening is evaluated analytically on `kgrid_fine` while only smooth $W^{\mathrm{SR}}$ is Fourier-interpolated ([range splitting](../theory/w-range-splitting.md)), avoiding coarse-grid overbinding. Because GW represents $W$ in a basis spanning hundreds of bands while BSE only spans a handful of valence and conduction bands, [`lorrax downfold`](../utilities/downfold.md) shrinks $V$ and $W(0)$ onto a much smaller BSE basis (`downfold/tmp/interactions.h5`, `downfold/lorrax.in`), keeping large fine-grid BSEs fast and low-memory.

**Optional BerkeleyGW export.** Every LORRAX driver reads `tmp/interactions.h5`, so `tmp/zeta.h5` is skipped by default (`write_zeta = false`). To exchange `epsmat.h5`/`eps0mat.h5` via [`lorrax epsmat`](../drivers/berkeleygw-export.md#epsmat) or export `bsemat.h5` via [`lorrax bsemat`](../drivers/berkeleygw-export.md#bsemat), set `[gw] write_zeta = true`—or backfill `tmp/zeta.h5` cheaply afterward with `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"`.

## Keyword mapping {: #mapping }

| BerkeleyGW (`.inp`) | LORRAX (`lorrax.in`) | Notes |
|---|---|---|
| `cell_slab_truncation` | `[system] coulomb_truncation` | `"none"`, `"slab"`, `"box"` |
| `epsilon_cutoff`, `screened_coulomb_cutoff` | `[gw] screened_coulomb_cutoff` | Better left unset in LORRAX (uses bare cutoff at no extra cost) |
| `number_bands` (`epsilon`/`sigma`) | `[gw] number_bands` | Or `number_bands_chi`/`_sigma`; extrapolated by default |
| `frequency_dependence` (`0/1/3/2`) | `[gw] frequency_dependence` | `"gn_ppm"` (default), `"tangential"` (full freq); advanced: `"cohsex"`, `"cd"`, `"hl_ppm"` |
| `band_index_min`/`max` | `[gw] nval`, `ncond` | QP window below/above VBM/$E_F$ (`nval` defaults to all valence) |
| `broadening`, `init..max_frequency_eval` | `[gw] broadening`, `sigma_omega_range` | `0.25` eV default; `sigma_omega_range` optional (QP ± 2 eV) |
| `occ_broadening` | `[gw] smearing` | Fermi–Dirac $k_B T$ (eV) for metals |
| `eqp_corrections` (`sigma.inp`) | `[gw] calculation = "qsgw"` | Self-consistent QSGW ([QSGW](../theory/qsgw.md)) |
| `number_val`/`cond_bands_fine` | `[bse] nval`, `ncond` | Guards via `number_cond_bands_coarse` |
| `WFN_fi` grid / shift | `[bse] kgrid_fine`, `kshift_fine` | In-memory H-transform + `srlr` $W(0)$ |
| `haydock`, `full_bse`, `energy_resolution` | `[bse]` same keys | `spin_channel` replaces `spin_singlet`/`triplet`/`spinor`; `write_eigenvectors = -1` |
| `cell_average_cutoff` | `[expert] mc_average_vcoul_body` | Set `false` to match `1.0d-12` |

Launch syntax follows [Quickstart](quickstart.md#launch).

## Matching defaults and measured agreement {: #agreement }

Three defaults differ from BerkeleyGW on identical `WFN.h5` inputs: `band_extrapolation = true`, mini-BZ bare-Coulomb averaging (`[expert] mc_average_vcoul_body = true`), and full-sphere screening when `screened_coulomb_cutoff` is unset. Matching all three (`band_extrapolation = false`, `mc_average_vcoul_body = false` against `cell_average_cutoff 1.0d-12`, `screened_coulomb_cutoff = 25.0`) on 4×4×4 Si SOC (100 bands, 1,100 ISDF points) yields:

- **Full-frequency $G_0W_0$ vs. BGW contour deformation:** indirect gap **+0.1 meV** (BGW 1.0798 eV), direct gap **+1.5 meV** (3.0706 eV), **0.6 meV std** within ±1 eV of midgap.
- **Static COHSEX (60 bands, `exact_static_ch 0`, imposed head):** **0.34 meV MAE** (1.07 meV max) vs. `Sig'`.

Re-enabling `band_extrapolation = true` opens that Si indirect gap by +45.8 meV; matched metal and slab comparisons remain ongoing.
