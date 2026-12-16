# MoS₂ with spin–orbit coupling

`MoS2` End-to-end two-component relativistic $G_0W_0$, H-transform bands, downfolded $30\times 30\times 1$ optical BSE, finite-$\bQ$ exciton dispersion, and optional BerkeleyGW export from one `lorrax.in`.
{: .page-summary }

This tutorial walks through a complete LORRAX 1.0 calculation of monolayer MoS₂ with spin–orbit coupling (SOC) on a single four-GPU Perlmutter node (4×A100-80GB). Every file sits in [`examples/MoS2_SOC_2026/`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026). From a single Quantum ESPRESSO `WFN.h5`, one `lorrax.in` drives full-frequency tangential $G_0W_0$ (600 spinor bands, 5 meV ISDF tolerance), quasiparticle band interpolation, BSE downfolding, converged $30\times 30\times 1$ absorption spectra, and finite-$\bQ$ exciton bands—all without writing `tmp/zeta.h5`.

## 1. Mean field and `lorrax qe2wfn` {: #mean-field }

Start in a `$PSCRATCH` directory containing the two fully relativistic ONCV pseudopotentials (`Mo_ONCV_PBE_FR-1.0.upf`, `S_ONCV_PBE_FR-1.1.upf`, 26 valence electrons in two-component spinor form) and the QE inputs in `examples/MoS2_SOC_2026/qe/`: a 50 Ry, 15 Å slab `scf.in` ($12\times 12\times 1$, `assume_isolated = '2D'`, `noncolin = .true.`, `lspinorb = .true.`) followed by an unshifted $6\times 6\times 1$ `nscf.in` (7 IBZ $\bk$-points, `nbnd = 616` so `number_bands = 600` retains spare bands above the GW cutoff). On four Perlmutter GPUs, QE SCF takes 13 s and the 616-band NSCF takes 14 s (DFT+SOC direct gap 1.700 eV at $\mathrm{K}$, VBM SOC splitting 146.8 meV).

Load the shared LORRAX 1.0 module on a login node and convert `MoS2.save/` directly—no `pw2bgw.x` input file or CLI flags are needed:

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax/1.0

lorrax qe2wfn   # auto-detects MoS2.save/ -> WFN.h5 (0.73 GB) + data-file-schema.xml in 0.97 s
```

## 2. Unified `lorrax.in` deck {: #deck }

Copy `examples/MoS2_SOC_2026/lorrax.in` next to `WFN.h5` and the `.upf` files:

```toml
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
restart              = "do_preprocessing"   # auto-builds interp_points.dat & onebody.h5
number_bands         = 600
nval                 = 14                   # frontier valence subset (skips deep Mo 4s)
ncond                = 22
sigma_omega_range    = [-8.5, 13.0]         # eV rel. midgap; width / broadening sets Sigma cost
broadening           = 0.25                 # eV (eta)

[interp_points]
p_tolerance = 5.0                           # meV bare-exchange RMS -> 1,145 orbit-closed points

[bands]
kpath        = ["G", "M", "K", "G"]
kpath_points = 30

[downfold]
output_restart = "downfold"
n_points       = "auto"                     # compresses 1,145 -> 453 points onto 6v x 8c

[bse]
nval                     = 6
ncond                    = 8
number_cond_bands_coarse = 22               # protecting conduction bands for H-transform
kgrid_fine               = [30, 30, 1]
polarization             = [1, 1, 0]
number_eigenvalues       = 64
haydock                  = true
number_iterations        = 200
energy_resolution        = 0.05
omega_range_ev           = [0.0, 4.5, 0.005]
qpath                    = [
    [0.0, 0.0, 0.0, "G", 8],
    [0.004, 0.004, 0.0, 20],
    [0.333333333333, 0.333333333333, 0.0, "K"],
]
```

Four contrasts with a traditional BerkeleyGW setup matter right here:

1. **One `WFN.h5`, no shifted `WFNq` or fine `WFN_fi`.** LORRAX evaluates the $\bq \to 0$ head analytically from `onebody.h5` and interpolates orbitals onto `kgrid_fine` in memory via the [H-transform](../utilities/htransform.md).
2. **Frontier GW window, protecting H-transform bands.** Setting `nval = 14` skips the deep Mo 4s/4p semicore states separated by a wide gap, cutting `sigma_omega_range` and minimax $\Sigma(\omega)$ cost. Crucially, the H-transform must still fit **all remaining valence bands** above that gap plus **protecting conduction bands** (`number_cond_bands_coarse = 22`, leaving 14 guard bands above the 8 conduction BSE bands) so the $f(H)$ shoulder never touches active states.
3. **Real-axis full frequency without plasmon poles.** `frequency_dependence = "tangential"` builds a low-rank tangential interpolant of $W(\bq, \omega)$ and evaluates $\Sigma(\omega)$ directly on the real axis at `broadening = 0.25` eV (still include `broadening` explicitly—its ratio with `sigma_omega_range` governs minimax quadrature cost).
4. **No `tmp/zeta.h5` by default.** Every LORRAX driver reads `tmp/interactions.h5` directly, avoiding hundreds of megabytes to terabytes of plane-wave $\zeta$ storage.

## 3. Run the pipeline {: #run }

On one 4×A100-80GB node (square mesh $P = 2^2 = 4$; see `examples/MoS2_SOC_2026/run_perlmutter.sbatch`):

```bash
RUN="srun --kill-on-bad-exit=1 -N 1 -n 4 --gpus-per-node=4 lorrax"

$RUN gw              # auto-preproc + 600-band tangential G0W0 -> eqp1.dat, tmp/interactions.h5
$RUN bands           # H-transform QP bands along G-M-K-G -> bandstructure.dat
$RUN downfold        # project V & W(0) onto 6v x 8c -> downfold/tmp/interactions.h5, downfold/lorrax.in

cd downfold
$RUN bse             # 30x30x1 BSE: 64 Davidson roots + 200-step Haydock + dipoles in one call

cp lorrax.in lorrax_exb.in
sed -i 's/kgrid_fine.*/kgrid_fine = [18, 18, 1]/; s/number_eigenvalues.*/number_eigenvalues = 16/' lorrax_exb.in
$RUN exciton-bands -i lorrax_exb.in
```

## 4. Quasiparticle bands, downfolded BSE, and SR/LR interpolation {: #results }

<div style="display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start;" markdown="1">

<figure style="width:3.1in; max-width:100%; margin:0;" markdown="1">

[![Monolayer MoS₂ DFT vs. 600-band LORRAX G0W0 band structure along G-M-K-G.](../assets/figures/tutorial-mos2-soc-bands.png){ width="300" }](../assets/figures/tutorial-mos2-soc-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Band structure.** Dashed gray: PBE+SOC; solid blue: 600-band full-frequency $G_0W_0$ (`eqp1.dat`) via H-transform (0.0000 meV on-grid error; dots mark the $6\times 6\times 1$ coarse $\bk$-points). At $\mathrm{K}$, the direct gap opens from 1.700 to 2.693 eV while VBM SOC splitting shifts from 146.8 to 131.3 meV.
</figcaption>
</figure>

<figure style="width:3.1in; max-width:100%; margin:0;" markdown="1">

[![Monolayer MoS₂ 30x30x1 optical absorption spectrum from downfolded LORRAX BSE showing A, B, and C exciton peaks.](../assets/figures/tutorial-mos2-soc-absorption.png){ width="300" }](../assets/figures/tutorial-mos2-soc-absorption.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Optical absorption ($30\times 30\times 1$).** Solid blue: downfolded Haydock BSE ($\eta = 0.05$ eV); dashed slate: independent-particle spectrum. Davidson locates the spin-forbidden dark A doublet at 2.164 eV (binding 0.528 eV), bright A at 2.185 eV (+20.4 meV bright–dark split), bright B at 2.311 eV, and the band-nesting C peak at 2.86 eV.
</figcaption>
</figure>

</div>

### Why `lorrax downfold` and SR/LR kernel interpolation matter {: #downfold-srlr }

For optical BSE, **`lorrax downfold`** projects $V_\bq$, $W_\bq(0)$, and the long-range channels from the full 600-band GW basis ($N_\mu = 1,145$) onto a compact $6\text{v}\times 8\text{c}$ basis ($N_\mu = 453$—a $6.39\times$ tensor reduction). Even on this 3-atom unit cell, downfolding cuts `tmp/interactions.h5` from 507 to 135 MB, drops peak BSE GPU memory from 5.48 to 3.16 GB, and accelerates both Davidson iterations (82.2 → 15.0 s) and 200-step Haydock recursion (29.2 → 5.4 s) by **5.5×**, while preserving bright A/B energies to **1.2 meV** (2.1848 vs. 2.1836 eV; bright–dark split +20.38 vs. +20.46 meV). On large supercells, downfolding is indispensable: without it, carrying the full GW $N_\mu$ into fine-grid BSE blows up device memory.

Second, LORRAX's coarse-to-fine BSE splits $W(\bq)$ into its analytical **long-range** $\bq \to 0$ 2D dielectric form and a smooth **short-range** part Fourier-interpolated onto `kgrid_fine` ([W range splitting](../theory/w-range-splitting.md)). Unlike BerkeleyGW's dual-grid kernel interpolation—which freezes the coarse-grid binding energy when the coarse $\bk$-grid is underconverged—LORRAX's SR/LR split tracks direct fine-grid BSE closely (2.65 meV MAE over the lowest 40 excitons on MoS₂ $9\times 9 \to 12\times 12$, 1.41 meV on Si $4^3 \to 8^3$):

[![SR/LR coarse-to-fine BSE interpolation validation on MoS2 (9x9 to 12x12) and Si (4x4x4 to 8x8x8) against direct fine-grid BSE and BerkeleyGW dual-grid interpolation.](../assets/figures/bse-interp-comparison.png)](../assets/figures/bse-interp-comparison.png)

## 5. Finite-$\bQ$ exciton bands {: #exciton-bands }

Running `lorrax exciton-bands` inside `downfold/` evaluates 16 exciton bands across 29 momenta from $\Gamma$ to $\mathrm{K}$ on an $18\times 18\times 1$ grid in **1 min 44 s** (2.57 GB/GPU, zero `tmp/zeta.h5` needed—the low-$\mathbf{G}$ exchange shell lives inside `tmp/interactions.h5`).

<figure style="width:3.2in; max-width:100%; margin:1em 0;" markdown="1">

[![MoS2 finite-Q exciton bands along Gamma to K on an 18x18x1 grid with near-Gamma linear vs parabolic splitting.](../assets/figures/tutorial-mos2-exciton-bands.png){ width="310" }](../assets/figures/tutorial-mos2-exciton-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
Top: lowest 16 exciton bands along $\Gamma\text{–}\mathrm{K}$ showing the indirect $\mathrm{K}\text{–}\Lambda$ exciton minimum (~2.11 eV) and the $\mathrm{K}\text{–}\mathrm{K}'$ intervalley valley alongside the independent-particle continuum edge. Bottom: near-$\Gamma$ dispersion across $0 \le |\bQ| \le 0.016\;\text{\AA}^{-1}$ resolving the linear 2D longitudinal branch (State 4, $+6.9$ meV) against the parabolic transverse and dark branches. [Download PDF](../assets/figures/tutorial-mos2-exciton-bands.pdf).
</figcaption>
</figure>

## 6. Optional BerkeleyGW export (`epsmat.h5` & `bsemat.h5`) {: #bgw-export }

Because `lorrax gw` omits `tmp/zeta.h5` by default, backfill it afterward in **17.3 s** using `examples/MoS2_SOC_2026/lorrax_bgw_export.in` (`restart = true`, `write_zeta = true`, `frequency_dependence = "hf"`—preserving `W0_qmunu` in `tmp/interactions.h5`), then export plane-wave matrices directly:

```bash
$RUN gw      -i lorrax_bgw_export.in   # backfills tmp/zeta.h5 (682 MB) in 17.3 s
$RUN epsmat  -i lorrax_bgw_export.in   # writes eps0mat.h5 (34 MB) + epsmat.h5 (1.03 GB) in 21.3 s
$RUN bsemat  -i lorrax_bgw_export.in   # writes bsemat.h5 (203 MB) in 25.7 s
```

`lorrax epsmat` exports at `epsmat_ecut = 20.0` Ry (roundtrip block identity $8.1\times 10^{-13}$). `lorrax bsemat` requires a full-BZ coarse wavefunction (`WFN_co.h5`, built with QE `nosym = .true., noinv = .true.`, `nbnd = 48` in 17 s + `lorrax qe2wfn --save-dir ... --out WFN_co.h5 --no-copy-schema` in 0.74 s) to match BerkeleyGW's `no_symmetries_coarse_grid` gauge.

## 7. Measured Perlmutter timings and memory {: #timings }

All stages below were measured on one Perlmutter GPU node (**4×A100-80GB**, `module load lorrax/1.0`):

| Stage | Total wall | Bring-up + I/O / Preproc | Cold JAX compile | Core compute | Peak GPU / Host |
|---|---:|---:|---:|---:|---:|
| QE SCF ($12^2\times 1$) + NSCF ($6^2\times 1$, 616 b) | 27.0 s | — | — | 13 s + 14 s | — |
| `lorrax qe2wfn` (login node, 0.73 GB `WFN.h5`) | 0.97 s | 0.97 s | — | — | host only |
| `lorrax gw` (600 b tangential + auto preproc) | 108.6 s | 6.9 s + 44.6 s¹ + 4.3 s I/O | 46.3 s | 10.8 s (excl. compile) | 7.52 / 3.43 GB |
| `lorrax bands` (QP G–M–K–G; DFT cached reuse) | 17.5 s (7.4 s) | 5.3 s | 7.8 s (0.1 s) | 4.2 s (1.5 s) | 1.21 / 2.25 GB |
| `lorrax downfold` ($1,145 \to 453$ pts, $6\text{v}\times 8\text{c}$) | 22.4 s | 6.2 s + 1.1 s I/O | 9.2 s | 5.9 s | 0.21 / 1.92 GB |
| `lorrax bse` ($30^2\times 1$, **downfolded**, Dav + Hay) | **53.7 s** | 5.6 s + 0.6 s I/O | 18.6 s | 28.9 s² | **3.16** / 2.28 GB |
| `lorrax bse` ($30^2\times 1$, direct control, Dav + Hay) | 134.5 s | 5.4 s + 0.9 s I/O | 7.5 s | 120.7 s² | 5.48 / 2.54 GB |
| `lorrax exciton-bands` ($18^2\times 1$, 29 $\bQ$, 16 roots) | 104.2 s | 6.2 s + 18.8 s setup | 22.4 s | 56.8 s | 2.57 / 3.39 GB |
| Optional: `gw` HF zeta backfill (682 MB) | 17.3 s | 5.0 s | 7.0 s | 5.3 s | 7.56 / 2.44 GB |
| Optional: `lorrax epsmat` (20 Ry, 36 $\bq$) | 21.3 s | 5.5 s | 9.3 s | 6.5 s | 0.23 / 1.88 GB |
| Optional: `lorrax bsemat` (`bsemat.h5`, 203 MB) | 25.7 s | 13.1 s + 2.0 s I/O | 5.8 s | 4.9 s | 0.17 / 1.95 GB |

¹ Automatic `restart = "do_preprocessing"` built `interp_points.dat` (1,145 points) in 38.3 s and single-pass `onebody.h5` (`kin_ion` + `dipole`, 626.5 MB) in 5.2 s.  
² Downfolded BSE spent 15.0 s in Davidson iterate and 5.4 s in 200-step Haydock recursion, vs. 82.2 s and 29.2 s un-downfolded (**5.5×** matvec speedup).

Total end-to-end GPU wall time for the entire GW → bands → downfold → $30\times 30$ BSE → $18\times 18$ exciton-bands pipeline is **5 min 6 s** on one 4×A100-80GB node (plus **1 min 4 s** if you run the optional BerkeleyGW `epsmat`/`bsemat` export).

The archived 2026 BerkeleyGW workshop `6a-SOC` parity overlay ($3\times 3\times 1 \to 8\times 8\times 1$, originally by Bradford A. Barker, [Phys. Rev. B **106**, 115127 (2022)](https://doi.org/10.1103/PhysRevB.106.115127)) remains under [`examples/MoS2_SOC_2026/results/`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026/results).
