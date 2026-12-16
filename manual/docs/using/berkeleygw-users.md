# For BerkeleyGW users

`lorrax.in` Architectural shifts, keyword mappings, and code-to-code parity for BerkeleyGW veterans.
{: .page-summary }

BerkeleyGW separates GW and BSE across `epsilon.x`, `sigma.x`, `kernel.x`, `absorption.x`, and `inteqp.x`, each with its own deck and plane-wave wavefunction file. LORRAX collapses that chain into one TOML deck (`lorrax.in`) and unified `lorrax <subcommand>` drivers using ISDF real-space compression and real-axis self-energies. Crucially, both codes share `WFN.h5`, `eqp0.dat`/`eqp1.dat`, `eigenvectors.h5`, and `absorption*.dat` formats.

## Five shifts that matter {: #concepts }

**One `WFN.h5`, zero auxiliary wavefunctions.** Run [`lorrax qe2wfn`](../utilities/qe2wfn.md) once on QE's `prefix.save/` (or reuse `pw2bgw.x` + `wfn2hdf.x`), stage `data-file-schema.xml` and `*.upf`, and stop. LORRAX never reads `WFNq`, `WFN_fi`, `WFNq_fi`, or `WFN_inteqp`. Instead, `onebody.h5`—auto-built via `restart = "do_preprocessing"`—supplies `/dipole` (optical dipoles and the analytic $\bq \to 0$ head, including the nonlocal commutator) plus `/kin_ion` ($T + V^{\mathrm{ion}}$) in place of `vxc.dat` and `kih.dat`. LORRAX also unfolds QE's automatic mesh directly, obviating `kgrid.x`.

**Real-frequency-axis GW.** Rather than summing plane-wave $(v,c,\bk)$ transitions in $\bG$-space, LORRAX compresses pair densities onto $N_\mu$ orbit-closed real-space points (`p_tolerance = 5.0` meV default) and evaluates $\Sigma(\omega)$ directly on the real axis from real-time Green's functions. Insulators default to `frequency_dependence = "gn_ppm"`; choose `"tangential"` for full-frequency RPA on insulators or metals without analytic continuation, or `"hl_ppm"` for Hybertsen–Louie parity. Unlike BerkeleyGW's truncated sums, `band_extrapolation = true` is on by default, and automatic three-tier GPU → host → disk streaming keeps device memory $O(N_q^0)$.

**H-transform requires all valence bands plus protecting conduction bands.** Both [`lorrax bands`](../utilities/htransform.md) (replacing `inteqp.x`) and fine-grid `lorrax bse` / `exciton-bands` interpolate eigenvalues and eigenvectors, propagating rotated QSGW orbitals directly from coarse `WFN.h5`. This is precisely why the H-transform imposes a stricter band window than `inteqp.x` or Wannier90: it requires **all valence bands** from band 1 so the occupied-subspace projector stays analytic in $\bk$ (skipping deep semicore only across a verified $\ge 3$ eV gap), together with at least **four protecting conduction bands** above the target window to absorb the smooth upper spectral cutoff where $f'(E) \to 0$. Standalone `lorrax bands` adds four guard bands automatically; in `[bse]`, keep `number_cond_bands_coarse` (defaulting to `[gw] ncond`) at least 4 above `[bse] ncond`.

**Range-split $W$ interpolation and `lorrax downfold` in BSE.** Instead of dual-grid kernel interpolation, [`lorrax bse`](../drivers/bse/index.md) applies static $V$ and $W(0)$ matrix-free in real space, splitting $W(0) = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ via an exact Schur complement on singular low-$\bG$ channels ([range splitting](../theory/w-range-splitting.md)). Evaluating $W^{\mathrm{LR}}$ analytically on `kgrid_fine` while Fourier-interpolating only smooth $W^{\mathrm{SR}}$ eliminates spurious coarse-grid overbinding. On large supercells, however, the GW basis $N_{\mu_L}$ dwarfs the optical window; [`lorrax downfold`](../utilities/downfold.md) projects $V$, $W(0)$, and `W0_lr` onto a compact basis $N_{\mu_S}$ (`downfold/tmp/interactions.h5`, `downfold/lorrax.in`), cutting BSE memory by $(N_{\mu_L}/N_{\mu_S})^2$ and keeping large-cell excitons tractable.

**Optional BerkeleyGW export.** Every LORRAX driver reads `tmp/interactions.h5`, so `tmp/zeta.h5` is skipped by default (`write_zeta = false`). To exchange `epsmat.h5`/`eps0mat.h5` via [`lorrax epsmat`](../drivers/berkeleygw-export.md#epsmat) or export `bsemat.h5` via [`lorrax bsemat`](../drivers/berkeleygw-export.md#bsemat), set `[gw] write_zeta = true`—or backfill `tmp/zeta.h5` cheaply afterward with `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"`.

## Keyword mapping {: #mapping }

| BerkeleyGW (`.inp`) | LORRAX (`lorrax.in`) | Notes |
|---|---|---|
| `cell_slab_truncation` | `[system] coulomb_truncation` | `"none"`, `"slab"`, `"box"` |
| `epsilon_cutoff`, `screened_coulomb_cutoff` | `[gw] screened_coulomb_cutoff` | Ry; unset uses `bare_coulomb_cutoff` |
| `number_bands` (`epsilon`/`sigma`) | `[gw] number_bands` | Or `number_bands_chi`/`_sigma`; extrapolated by default |
| `frequency_dependence` (`-1/0/1/3/2`) | `[gw] frequency_dependence` | `"hf"`, `"cohsex"`, `"hl_ppm"`, `"gn_ppm"`, `"tangential"` (`"cd"` for exact CD) |
| `band_index_min`/`max` | `[gw] nval`, `ncond` | Frontier subset near VBM/$E_F$ |
| `broadening`, `init..max_frequency_eval` | `[gw] broadening`, `sigma_omega_range` | `0.25` eV default; $(\omega_{\max}-\omega_{\min})/\eta$ sets $\Sigma$ cost |
| `occ_broadening` | `[gw] smearing` | Fermi–Dirac $k_B T$ (eV) for metals |
| `eqp_corrections` (`sigma.inp`) | `[gw] calculation = "qsgw"` | Self-consistent QSGW ([QSGW](../theory/qsgw.md)) |
| `number_val`/`cond_bands_fine` | `[bse] nval`, `ncond` | Guards via `number_cond_bands_coarse` |
| `WFN_fi` grid / shift | `[bse] kgrid_fine`, `kshift_fine` | In-memory H-transform + `srlr` $W(0)$ |
| `haydock`, `full_bse`, `energy_resolution` | `[bse]` same keys | `spin_channel` replaces `spin_singlet`/`triplet`/`spinor`; `write_eigenvectors = -1` |
| `cell_average_cutoff` | `[expert] mc_average_vcoul_body` | Set `false` to match `1.0d-12` |

Convert legacy INI decks via `lorrax migrate old.in -o lorrax.in`; launch syntax follows [Quickstart](quickstart.md#launch).

## Matching defaults and measured agreement {: #agreement }

Three production defaults deliberately differ from BerkeleyGW on identical `WFN.h5` inputs: `band_extrapolation = true`, mini-BZ bare-Coulomb averaging (`[expert] mc_average_vcoul_body = true`), and full-sphere screening when `screened_coulomb_cutoff` is unset. Matching all three (`band_extrapolation = false`, `mc_average_vcoul_body = false` against `cell_average_cutoff 1.0d-12`, `screened_coulomb_cutoff = 25.0`) on 4×4×4 Si SOC (100 bands, 1,100 ISDF points) yields:

- **Full-frequency $G_0W_0$ vs. BGW contour deformation:** indirect gap **+0.1 meV** (BGW 1.0798 eV), direct gap **+1.5 meV** (3.0706 eV), **0.6 meV std** within ±1 eV of midgap.
- **Static COHSEX (60 bands, `exact_static_ch 0`, imposed head):** **0.34 meV MAE** (1.07 meV max) vs. `Sig'`.

Re-enabling `band_extrapolation = true` opens that Si indirect gap by +45.8 meV; matched metal and slab comparisons remain ongoing.
