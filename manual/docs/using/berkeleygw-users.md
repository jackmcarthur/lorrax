# For BerkeleyGW users

How LORRAX maps onto BerkeleyGW, practical workflow differences, interoperability, and measured code-to-code agreement.
{: .page-summary }

LORRAX combines BerkeleyGW's `epsilon.x` and `sigma.x` into `lorrax gw`, `kernel.x` and `absorption.x` into `lorrax bse`, and `inteqp.x` into `lorrax bands`—all driven by one `lorrax.in` file. Both codes share the `WFN.h5`, `eqp0.dat`/`eqp1.dat`, `eigenvectors.h5`, and `absorption*.dat` formats.

## Key differences {: #concepts }

- **Real-space ISDF basis instead of $\bG$-vectors.** LORRAX replaces the plane-wave $\bG$-vector basis for the dielectric matrix with a compact real-space [ISDF](../theory/isdf.md) basis. It automatically sizes the basis to target a 5 meV average error in $\Sigma^{GW}$ quasiparticle energies (`eqp_tolerance`), and is effectively equivalent to setting `epsilon_cutoff` / `screened_coulomb_cutoff` to the full wavefunction cutoff at no extra cost.

- **Strongly recommended: use QE's `K_POINTS automatic` instead of `kgrid.x`.** Not needing `kgrid.x` is a major workflow win. Because BerkeleyGW does not use time-reversal symmetry to fold $\bk$-grids, it forces manual `K_POINTS crystal` lists from `kgrid.x` (often with `nosym` / `noinv`). LORRAX uses full spatial and time-reversal symmetry natively—**always run QE with an unshifted `K_POINTS automatic` grid and full symmetries enabled** (never set `nosym`, `noinv`, or `no_t_rev`), cutting the IBZ $\bk$-point count by up to 2× with zero manual k-grid generation.

- **One coarse `WFN.h5` + UPFs + `data-file-schema.xml` (no `WFNq`, `vxc.dat`, `WFN_fi`, or 2D NNS).** You do not need shifted wavefunctions (`WFNq`, `WFNq_fi`), `RHO`, `vxc.dat`/`kih.dat`, fine-grid wavefunctions (`WFN_fi`, `WFN_inteqp`), or 2D NNS `subsampling` setups. Provide one coarse `WFN.h5`—either from standard `pw2bgw.x` + `wfn2hdf.x` or via the optional [`lorrax qe2wfn`](../utilities/qe2wfn.md) utility (a faster, simpler single-step alternative)—together with:
    - your **norm-conserving `*.upf` pseudopotentials** (no USPP or PAW; copies or symlinks in `pseudo_dir` are fine): LORRAX builds $H^{\mathrm{QP}} = T + V^{\mathrm{ion}} + V^{\mathrm{H}} + \Sigma^{xc}$ directly from `onebody.h5`—automatically matching BerkeleyGW's `use_kihdat` (`kih.dat`) for NLCC and HSE06 hybrids—and computes the exact velocity operator $\mathbf{p} + i[\mathbf{r}, V_{\mathrm{NL}}]$ analytically (`use_velocity` is always exact with zero shifted grids);
    - QE's `data-file-schema.xml` (copied automatically by optional `lorrax qe2wfn`, or copy/symlink it from `prefix.save/` beside `WFN.h5` when using `pw2bgw.x`), which is **required** to certify spin–orbit, hybrid metadata, and magnetic symmetry when time-reversal symmetry is broken ([QE requirements](../utilities/qe2wfn.md#dft-requirements)).

- **Spinors and metals are auto-detected (no `spinor` or `screening_metal` flags).** LORRAX infers insulators vs. metals and scalar vs. spinor wavefunctions directly from `WFN.h5` (on metals, simply set `[gw] smearing` and `frequency_dependence = "tangential"`). **Collinear spin-polarized `nspin = 2` is unsupported**—run magnetic systems with `noncolin = .true.` spinors in QE.

- **GW frequency models and accuracy vs. BerkeleyGW:**
    - **`"gn_ppm"` (LORRAX insulator default; 2D/3D and QSGW):** native-ISDF Godby–Needs plasmon-pole model; fast, but differs from BerkeleyGW plasmon-pole results by **~50 meV** because the PPM fit is basis-dependent.
    - **`"hl_ppm"` (BerkeleyGW default `frequency_dependence 1`; one-shot 2D/3D $G_0W_0$):** evaluates the true plane-wave $\bG$-space $f$-sum rule (using the truncated Ismail–Beigi kernel and Wigner–Seitz mini-BZ head on 2D slabs, matching BerkeleyGW 2D NNS) and projects onto $K = 24$ shared real poles + exact static remainder in ISDF, matching BerkeleyGW $\Sigma^c$ within **~4–10 meV** ([theory](../theory/frequency-treatments.md#hl-ppm); QSGW refused by `hl_ppm_one_shot_only`).
    - **`"tangential"` (full frequency; 2D/3D, metals, magnets, QSGW):** real-axis [tangential interpolation](../theory/tangential-w.md); **close to exact** vs. BerkeleyGW contour deformation (~1–5 meV).

- **Empty-band extrapolation (no stochastic pseudobands).** Instead of BerkeleyGW's static COHSEX remainder (`exact_static_ch`) or stochastic pseudobands (`pseudobands.py` / `parabands`), LORRAX fits partial band sums to extrapolate to the complete plane-wave limit (`band_extrapolation = true` by default; [theory](../theory/band-extrapolation.md)). Non-unit-norm stochastic pseudoband `WFN.h5` files are refused at startup (`GATE wfn_pseudobands_unsupported`): they preserve $E_{\max}$ and cannot reduce $N_\mu$ (nor GPU memory or screening time), while introducing stochastic bias and breaking time-reversal symmetry at high-symmetry $\bk$-points. Run exact bands with `band_extrapolation = true` instead—shrinking both $N_b$ and $N_\mu$ deterministically—using `ParO` + `cuSOLVERMp` for large supercell NSCF runs ([QE 7.6 GPU (Perlmutter)](qe-76-perlmutter.md#large-nscf)). Keep $\ge 1$ spare band in `WFN.h5` above `number_bands` so the cutoff does not split a degenerate multiplet (`degeneracy_check_override` sits quietly under `[expert]` if needed).

- **Off-diagonal $\Sigma_{mn\bk}$ and QSGW.** While `eqp0.dat` and `eqp1.dat` follow BerkeleyGW's exact diagonal formats, LORRAX also writes off-diagonal self-energy matrices to `sigma_mnk.h5` (both on-shell pair slots $\Sigma_{mn}(E_m), \Sigma_{mn}(E_n)$ and, with `write_qsgw_datasets = true`, the Hermitianized static QSGW form $\frac{1}{2}[\Sigma_{mn}(E_m) + \Sigma_{nm}^*(E_n)]$ in `sigma_xc_qsgw_kij_ev`, alongside `/qp_rotations`).

- **Matrix-free BSE: Haydock vs. Davidson, and H-transform interpolation.** `lorrax bse` never forms `bsemat.h5`; it applies $V$ and $W(0)$ matrix-free in real space (use [`lorrax downfold`](../utilities/downfold.md) first on large cells), evaluates all three Cartesian polarizations (`B1`/`B2`/`B3`) in one pass, and interpolates fine grids via the H-transform (which needs **all valence bands** plus $\ge 4$ protecting conduction bands). Distinguish the two BSE solvers clearly:
    - **Haydock (`haydock = true`)** computes the full TDA absorption spectrum directly via matrix-free Lanczos recursion (fast for huge grids/windows; writes no eigenstates). Set `number_eigenvalues = 0` for Haydock-only.
    - **Davidson (`number_eigenvalues > 0`)** solves explicitly for the lowest-lying exciton energies and wavefunctions (`eigenvalues*.dat`, `eigenvectors.h5`, and the partial spectrum from those states); both can run together in one job.
    - Finite-$\bQ$ exciton bands (`lorrax exciton-bands`) sweep an entire $\bQ$-path in one job without generating separate `WFNq_co` files per `exciton_Q_shift`.

## Interoperability (mix and match) {: #interop }

You can combine BerkeleyGW and LORRAX in either direction on a shared `WFN.h5` (full setups in [BerkeleyGW export and import](../drivers/berkeleygw-export.md)):

- **BerkeleyGW GW → LORRAX BSE (no `WFN_fi` or `bsemat.h5` needed):** Already finished `epsilon.x` + `sigma.x`? Run a fast HF setup (`frequency_dependence = "hf"`, `write_zeta = true`) plus `lorrax onebody -i lorrax.in --components kin_ion,dipole`, import your BGW `eps0mat.h5`/`epsmat.h5` (static, HL-PPM, GN-PPM, full-frequency, or 2D NNS `subsampled`) with `lorrax epsmat` (`mode = "project"`), and run coarse or fine-grid (`kgrid_fine`) `lorrax bse` pointing directly at your BerkeleyGW `eqp1.dat` (including files starting at `band_index_min > 1`).
- **LORRAX GW → BerkeleyGW (`sigma.x`, `kernel.x`, `absorption.x`, `plotxct.x`):** Set `[gw] write_zeta = true` (or backfill `tmp/zeta.h5` afterward via `restart = true`, `write_zeta = true`, `frequency_dependence = "hf"`) and run `lorrax epsmat` (`mode = "export"`) for `eps0mat.h5`/`epsmat.h5` or `lorrax bsemat` for `bsemat.h5`. LORRAX's `eqp0.dat`/`eqp1.dat` and `eigenvectors.h5` are already BerkeleyGW-compatible.

## Keyword mapping {: #mapping }

| BerkeleyGW (`.inp`) | LORRAX (`lorrax.in`) | Notes |
|---|---|---|
| `cell_slab_truncation` | `[system] coulomb_truncation` | `"none"`, `"slab"` (`"box"` is preprocessor-only, refused by GW/BSE) |
| `epsilon_cutoff` | `[gw] eqp_tolerance` | ISDF target error in meV (default `5.0`); `screened_coulomb_cutoff` optional for BGW matching |
| `number_bands` | `[gw] number_bands` | Extrapolated by default via `band_extrapolation`; keep $\ge 1$ spare band in `WFN.h5` |
| `frequency_dependence` | `[gw] frequency_dependence` | `"gn_ppm"` (LORRAX default), `"hl_ppm"` (BGW default, one-shot 2D/3D $G_0W_0$), `"tangential"` (full frequency) |
| `band_index_min`/`max` | `[gw] nval`, `ncond` | Bands below/above gap (`nval` defaults to all valence) |
| `broadening`, `occ_broadening` | `[gw] broadening`, `smearing` | `0.25` eV default; Fermi–Dirac $k_B T$ (eV) for metals (`screening_metal` auto-detected) |
| `number_val`/`cond_bands_fine` | `[bse] nval`, `ncond` | Keep `number_cond_bands_coarse >= ncond + 4` |
| `WFN_fi` grid / shift | `[bse] kgrid_fine`, `kshift_fine` | Interpolated in memory via H-transform (`use_velocity` exact from UPFs) |
| `use_haydock` (`absorption.x`) | `[bse] haydock = true` | Matrix-free TDA Lanczos spectrum; set `number_eigenvalues = 0` to skip Davidson |

## Matching defaults and measured agreement {: #agreement }

LORRAX defaults are not identical to BerkeleyGW's—LORRAX enables `band_extrapolation = true`, mini-BZ bare-Coulomb averaging (`[expert] mc_average_vcoul_body = true`), and full wavefunction-cutoff screening (`screened_coulomb_cutoff` unset) by default—so out-of-the-box numbers will differ, though exact comparisons can be made carefully.

Matching all three (`band_extrapolation = false`, `mc_average_vcoul_body = false` against `cell_average_cutoff 1.0d-12`, and `screened_coulomb_cutoff` set to BGW's `epsilon_cutoff`) gives:

- **Full-frequency $G_0W_0$ vs. BGW contour deformation (4×4×4 Si SOC, 100 bands, 25 Ry):** indirect gap **+0.1 meV** (BGW 1.0798 eV), direct gap **+1.5 meV** (3.0706 eV), **0.6 meV std** within ±1 eV of midgap.
- **Static COHSEX (60 bands, `exact_static_ch 0`, imposed head):** **0.34 meV MAE** (1.07 meV max) vs. `Sig'`.
- **2D and 3D $\bG$-space HL-PPM (`frequency_dependence = "hl_ppm"` vs. BGW `frequency_dependence 1`):** $\Sigma^c$ within **4–10 meV** at VBM/CBM on 3D 4×4×4 Si SOC (80 bands, 15 Ry: `-4.0` / `+10.1` meV), and **9.3 meV MAE** in $\Sigma^{xc}$ across 72 states on 2D 3×3×1 MoS₂ SOC (76 bands, 10 Ry; the ~15 meV VBM/CBM residual reflects LORRAX's 2D Wigner–Seitz mini-BZ head vs. non-NNS BGW; use `kih.dat` in BGW when comparing NLCC pseudopotentials).
- **BGW `epsmat` import (`mode = "project"`) → `lorrax bse` vs. BGW 4.0 `absorption.x`:** **+0.67 meV** on 4×4×4 bulk Si SOC (both DFT and HL-PPM QP ladders) and **+3.7 meV** (bright–dark split **+0.04 meV**, A–B SOC split **+0.15 meV**) on 2D 3×3×1 MoS₂ SOC.

Re-enabling `band_extrapolation = true` opens that Si indirect gap by +45.8 meV; matched metal benchmarks are ongoing.

## 2D material $\bk$-grid convergence (no NNS required) {: #2d-convergence }

BerkeleyGW users working on 2D semiconductors are accustomed to the slow $O(1/N_k)$ gap convergence of uniform grids—requiring $100\times 100$–$200\times 200$ meshes without non-uniform neck subsampling (NNS) [1, 2]—because the 2D macroscopic dielectric function $\varepsilon_M(\bq_\parallel, z)$ rises linearly as $1 + 2\pi \alpha_{\mathrm{2D}}(z)\, q_\parallel$ from $\varepsilon_M(0) = 1$, peaks sharply at the dielectric "neck" ($q_\parallel \sim 0.05$–$0.07\;\mathrm{bohr}^{-1}$ in MoS$_2$), and turns back down at larger momenta.

LORRAX does **not** require NNS or shifted `WFNq` grids. Instead, its default 2D head (`coulomb_truncation = "slab"`, `head_correction = "full"`) integrates the exact Ismail–Beigi bare kernel $v_{\mathrm{2D}}(\bq_\parallel)$ and local-field-dressed long-wavelength screening $\chi_{00}(\bq_\parallel, z) = \bq_\parallel^\top S^{\mathrm{eff}}(z)\,\bq_\parallel$ deterministically over the exact hexagonal/rectangular 2D Wigner–Seitz mini-BZ via Duffy–Gauss quadrature ([the $\bq \to 0$ head](../theory/q0-head.md#minibz)).

<figure markdown>
[![2D MoS2 real-axis dielectric neck and G0W0 k-grid convergence](../assets/figures/mos2_2d_convergence.png)](../assets/figures/mos2_2d_convergence.png)
<figcaption markdown="span"><strong>2D screening and $\bk$-grid convergence on monolayer MoS$_2$ (+ SOC, 1,204 bands + band extrapolation, full-frequency tangential $G_0W_0$, $L_z = 15\;\text{\AA}$).</strong> (a) Exact ab initio $\varepsilon_M(q_\parallel, z)$ along $\Gamma \to M$ at static $z = 0$ ($\alpha_{\mathrm{2D}} = 12.11\;\mathrm{bohr}$) and on the real frequency axis ($\omega = 3.0 + 0.25i\;\mathrm{eV}$ inside the interband continuum and $\omega = 4.5 + 0.25i\;\mathrm{eV}$ showing anomalous dispersion below 1), alongside the $q \to 0$ linear tangent $1 + 2\pi\alpha_{\mathrm{2D}} q$, the $q_1$-anchored Padé turnover model, and the first-shell momenta $q_1$ of $6\times 6$ vs. $36\times 36$ meshes. (b) Direct $K \to K$ $G_0W_0$ gap vs. uniform $\bk$-grid with LORRAX's default 2D Wigner–Seitz head vs. <code>head_correction = "off"</code>.</figcaption>
</figure>

| $\bk$-grid | `head_correction = "off"` | **LORRAX default 2D WS head** | $\Delta E_g$ vs. `36×36` |
|---|---:|---:|---:|
| `6×6×1` | 2.161 eV | 2.660 eV | +248 meV |
| `12×12×1` | 2.079 eV | 2.464 eV | +52 meV |
| `18×18×1` | 2.115 eV | 2.428 eV | +16 meV |
| `24×24×1` | 2.151 eV | **2.417 eV** | **+5.0 meV** |
| `36×36×1` | 2.205 eV (−207 meV) | **2.412 eV** | 0 meV |

Without the mini-BZ head (`head_correction = "off"`), the gap at `36×36×1` (1,296 $\bk$-points) is still **207 meV too low**, reproducing the slow $O(1/N_k)$ crawl documented in Refs. [1, 2]. With LORRAX's default 2D Wigner–Seitz head, monolayer MoS$_2$ is already within **16 meV at `18×18×1`** and **5.0 meV at `24×24×1`** (running `36×36×1` with 1,204 spinor bands in 15 min on one A100-80GB node).

**References**

1. D. Y. Qiu, F. H. da Jornada, and S. G. Louie, *Phys. Rev. B* **93**, 235435 (2016).
2. F. H. da Jornada, D. Y. Qiu, and S. G. Louie, *Phys. Rev. B* **95**, 035109 (2017).
