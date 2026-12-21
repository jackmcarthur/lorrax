# MoS₂ with spin–orbit coupling

`MoS2` `lorrax/1.0` calculation of monolayer MoS₂ with SOC.
{: .page-summary }

This tutorial walks through a complete relativistic calculation of monolayer MoS₂ with spin–orbit coupling—from a **single SCF and single NSCF Quantum ESPRESSO run** (`WFN.h5`, with no fine-grid, shifted-grid, or $\bk$-path wavefunctions) through GW quasiparticle energies, band structures, downfolded $30\times 30$ optical BSE absorption, and finite-$\bQ$ exciton bands. Ready-to-run input decks sit in [`examples/MoS2_SOC_2026/`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026), with two GW subdirectories: `gw_gnppm/` (Godby–Needs plasmon-pole) and `gw_ff/` (full-frequency tangential, feeding the downstream bands, downfold, BSE, and exciton-bands steps).

## 1. Mean field and `lorrax qe2wfn` {: #mean-field }

In a `$PSCRATCH` directory with the exact **norm-conserving** fully relativistic ONCV pseudopotentials (`Mo_ONCV_PBE_FR-1.0.upf`, `S_ONCV_PBE_FR-1.1.upf`—symlinks or `[system] pseudo_dir` are fine; needed by LORRAX for kinetic, ionic, and dipole matrix elements) and `examples/MoS2_SOC_2026/qe/`, run QE `scf.in` (50 Ry, 15 Å slab, $12\times 12\times 1$, `assume_isolated = '2D'`, `noncolin = .true.`, `lspinorb = .true.`) followed by unshifted `nscf.in` using standard QE `K_POINTS automatic` ($6\times 6\times 1$, full symmetries kept, `nbnd = 616` for 600 GW bands with spare states—unlike BerkeleyGW, LORRAX uses time-reversal symmetry natively, so no `kgrid.x`, `nosym`, or `noinv` is needed).

To convert `MoS2.save/` to `WFN.h5`, standard **`pw2bgw.x` + `wfn2hdf.x`** works identically (just copy or symlink `data-file-schema.xml` beside `WFN.h5`). Optionally, [`lorrax qe2wfn`](../utilities/qe2wfn.md) provides a faster, simpler single-step alternative that runs on a login node and copies `data-file-schema.xml` automatically:

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax

# Optional (faster, simpler alternative to pw2bgw.x + wfn2hdf.x; standard pw2bgw.x works too):
lorrax qe2wfn -i gw_ff/lorrax_ff.in   # or bare `lorrax qe2wfn` -> WFN.h5 (0.73 GB) + data-file-schema.xml
```

## 2. Input decks (`gw_gnppm/` and `gw_ff/`) {: #deck }

Copy `gw_gnppm/` and `gw_ff/` alongside `WFN.h5` and the `.upf` files. Both share `../WFN.h5` and `pseudo_dir = ".."`.

- **`gw_gnppm/lorrax_gnppm.in`** runs GN-PPM $G_0W_0$ (`frequency_dependence = "gn_ppm"`, omitting `[bands]`/`[downfold]`/`[bse]`).
- **`gw_ff/lorrax_ff.in`** runs full-frequency $G_0W_0$ (`frequency_dependence = "tangential"`) and drives the rest of the pipeline:

```toml
[system]
wfn_file           = "../WFN.h5"
pseudo_dir         = ".."                   # UPFs needed for kinetic, ionic, and dipole matrix elements (symlinks fine)
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[qe2wfn]                                    # optional: faster, simpler alternative to pw2bgw.x + wfn2hdf.x
save_dir = "../MoS2.save"                   # omit this table if you convert with standard pw2bgw.x + wfn2hdf.x
out      = "../WFN.h5"

[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"         # "gn_ppm" in gw_gnppm/lorrax_gnppm.in
restart              = "do_preprocessing"   # builds interp_points.dat & onebody.h5
number_bands         = 600
nval                 = 14                   # skips deep Mo 4s/4p and S 3s semicore
ncond                = 22
broadening           = 0.25                 # eV

[interp_points]
eqp_tolerance = 5.0                           # approx. error (meV) in Sigma_xc(m,n,k)

[bands]
kpath        = ["G", "M", "K", "G"]
kpath_points = 30

[downfold]
output_restart = "downfold"
n_points       = "auto"

[bse]
nval                     = 6
ncond                    = 8
number_cond_bands_coarse = 22               # >= ncond + 4 protecting bands (~2+ eV above ncond) for H-transform
kgrid_fine               = [30, 30, 1]
# kshift_fine            = [0.5, 0.5, 0.0]  # optional fine-grid shift (fractions of one step)
number_eigenvalues       = 64
write_eigenvectors       = -1               # write all converged states (omit or 0 to skip)
energy_resolution        = 0.05             # broadening in eV
haydock                  = true             # full-window TDA absorption spectrum (writes _b1, _b2, _b3)
number_iterations        = 200
omega_range_ev           = [0.0, 4.5, 0.005]
qpath                    = [                # for exciton-bands
    [0.0, 0.0, 0.0, "G", 8],
    [0.004, 0.004, 0.0, 20],
    [0.333333333333, 0.333333333333, 0.0, "K"],
]
```

Omitting `sigma_omega_range` auto-sizes the frequency grid to the requested QP span $\pm 2\;\text{eV}$ (for other GW defaults, see [GW keywords](../drivers/gw/keywords.md)). The `[qe2wfn]` table is purely optional—used only if you run `lorrax qe2wfn`; you can omit it and use standard `pw2bgw.x` + `wfn2hdf.x` instead. For H-transform `bands` and fine-grid `bse`, keep all valence bands above any semicore gap and pad the top conduction window by a couple eV (`number_cond_bands_coarse >= ncond + 4`) so the smooth upper filter shoulder stays well above the target bands.

## 3. Run the pipeline {: #run }

On one 4×A100-80GB node (see `examples/MoS2_SOC_2026/run_perlmutter.sbatch`):

```bash
# Optional GN-PPM comparison:
(cd gw_gnppm && srun -N 1 -n 4 --gpus-per-node=4 lorrax gw -i lorrax_gnppm.in)

# Full-frequency GW -> bands -> downfold -> BSE -> exciton bands:
cd gw_ff
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw -i lorrax_ff.in
srun -N 1 -n 4 --gpus-per-node=4 lorrax bands -i lorrax_ff.in
srun -N 1 -n 4 --gpus-per-node=4 lorrax downfold -i lorrax_ff.in

cd downfold
srun -N 1 -n 4 --gpus-per-node=4 lorrax bse

cp lorrax.in lorrax_exb.in
sed -i 's/kgrid_fine.*/kgrid_fine = [18, 18, 1]/' lorrax_exb.in
sed -i 's/number_eigenvalues.*/number_eigenvalues = 16/' lorrax_exb.in
srun -N 1 -n 4 --gpus-per-node=4 lorrax exciton-bands -i lorrax_exb.in
```

## 4. Bands, downfolded BSE, and exciton dispersion {: #results }

<div style="display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start;" markdown="1">

<figure style="width:3.1in; max-width:100%; margin:0;" markdown="1">

[![Monolayer MoS₂ DFT vs. 600-band LORRAX G0W0 band structure along G-M-K-G.](../assets/figures/tutorial-mos2-soc-bands.png){ width="300" }](../assets/figures/tutorial-mos2-soc-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Band structure.** Dashed gray: PBE+SOC; solid blue: 600-band full-frequency $G_0W_0$ (`eqp1.dat`) via H-transform (dots mark the $6\times 6\times 1$ coarse grid). At $\mathrm{K}$, the direct gap opens from 1.700 to 2.693 eV (quick tutorial mesh; see [2D material $\bk$-grid convergence](../using/berkeleygw-users.md#2d-convergence) for production `18×18`/`24×24` convergence without NNS).
</figcaption>
</figure>

<figure style="width:3.1in; max-width:100%; margin:0;" markdown="1">

[![Monolayer MoS₂ 30x30x1 optical absorption spectrum from downfolded LORRAX BSE.](../assets/figures/tutorial-mos2-soc-absorption.png){ width="300" }](../assets/figures/tutorial-mos2-soc-absorption.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Optical absorption ($30\times 30\times 1$).** Solid blue: downfolded Haydock BSE ($\eta = 0.05$ eV); dashed slate: independent-particle spectrum. Bright exciton onset sits at 2.185 eV (0.528 eV binding for the dark A doublet).
</figcaption>
</figure>

</div>

GW represents $W$ on the 1,145-point basis needed for all 600 bands, whereas the BSE only acts on 6 valence and 8 conduction bands. `lorrax downfold` compresses $V$ and $W(0)$ onto 453 points—cutting `tmp/interactions.h5` from 507 to 135 MB and speeding up the $30\times 30$ BSE matvec by 5.5× while preserving exciton energies to 1.2 meV—so large fine-grid BSEs run with low memory.

For fine grids, LORRAX splits $W(0)$ into an analytical long-range $\bq \to 0$ part and a smooth short-range part Fourier-interpolated onto `kgrid_fine` ([W range splitting](../theory/w-range-splitting.md)), avoiding coarse-grid overbinding:

[![SR/LR coarse-to-fine BSE interpolation validation on MoS2 and Si.](../assets/figures/bse-interp-comparison.png)](../assets/figures/bse-interp-comparison.png)

Running `lorrax exciton-bands` inside `gw_ff/downfold/` evaluates 16 exciton bands along $\Gamma\text{–}\mathrm{K}$ on $18\times 18\times 1$ (29 $\bQ$-points, ~104 s) without needing `tmp/zeta.h5`. Below we show the quick tutorial output alongside a densely sampled $24\times 24\times 1$ reference across the full $\Gamma\text{–}\mathrm{M}\text{–}\mathrm{K}\text{–}\Gamma$ path and near-$\Gamma$ longitudinal–transverse splitting:

<div style="display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start; margin:1em 0;" markdown="1">

<figure style="width:3.0in; max-width:100%; margin:0;" markdown="1">

[![MoS2 finite-Q exciton bands along Gamma to K on an 18x18x1 grid.](../assets/figures/tutorial-mos2-exciton-bands.png){ width="290" }](../assets/figures/tutorial-mos2-exciton-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Tutorial run ($18\times 18\times 1$, 29 $\bQ$):** lowest 16 exciton bands along $\Gamma\text{–}\mathrm{K}$ and near-$\Gamma$ LT splitting. [PDF](../assets/figures/tutorial-mos2-exciton-bands.pdf).
</figcaption>
</figure>

<figure style="width:4.4in; max-width:100%; margin:0;" markdown="1">

[![Converged MoS2 SOC exciton dispersion along G-M-K-G and near-Gamma splitting on a 24x24x1 grid.](../assets/figures/tutorial-mos2-exciton-bands-ref.png){ width="420" }](../assets/figures/tutorial-mos2-exciton-bands-ref.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Densely sampled reference ($24\times 24\times 1$):** lowest 20 exciton bands across $\Gamma\text{–}\mathrm{M}\text{–}\mathrm{K}\text{–}\Gamma$ (left) and lowest 8 levels near $\Gamma$ (right), computed with `lorrax exciton-bands` from a coarse GW grid with no fine-grid DFT.
</figcaption>
</figure>

</div>

## 5. Optional BerkeleyGW export (`epsmat.h5` & `bsemat.h5`) {: #bgw-export }

Because `lorrax gw` skips `tmp/zeta.h5` by default, backfill it inside `gw_ff/` using `lorrax_bgw_export.in` (`restart = true`, `write_zeta = true`, `frequency_dependence = "hf"` — does $\Sigma^x$ only, very fast), then export:

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw     -i lorrax_bgw_export.in   # backfills tmp/zeta.h5 (682 MB)
srun -N 1 -n 4 --gpus-per-node=4 lorrax epsmat -i lorrax_bgw_export.in   # writes bgw_out/eps0mat.h5 + epsmat.h5
srun -N 1 -n 4 --gpus-per-node=4 lorrax bsemat -i lorrax_bgw_export.in   # writes bgw_out/bsemat.h5 (needs full-BZ ../WFN_co.h5)
```

## 6. Measured Perlmutter timings {: #timings }

Measured on one Perlmutter GPU node (**4×A100-80GB**, `module load lorrax`):

| Stage | Total runtime | Physics compute | Peak GPU |
|---|---:|---:|---:|
| QE SCF ($12^2\times 1$) + NSCF ($6^2\times 1$, 616 b) | 27.0 s | 27.0 s | — |
| `lorrax qe2wfn` (login node) | 1.0 s | — | host |
| `lorrax gw` (600 b full-freq + auto preproc) | 108.6 s | 54.3 s¹ | 7.52 GB |
| `lorrax bands` (QP G–M–K–G) | 17.5 s | 4.2 s | 1.21 GB |
| `lorrax downfold` ($1,145 \to 453$ pts) | 22.4 s | 5.9 s | 0.21 GB |
| `lorrax bse` ($30^2\times 1$, downfolded) | 53.7 s | 28.9 s | 3.16 GB |
| `lorrax exciton-bands` ($18^2\times 1$, 29 $\bQ$) | 104.2 s | 56.8 s | 2.57 GB |
| Optional: `zeta` backfill + `epsmat` + `bsemat` | 64.3 s | 16.7 s | 7.56 GB |

¹ Includes 43.5 s for one-time inline preprocessing (`interp_points.dat` + `onebody.h5`) and 10.8 s of GW compute (excluding cold JAX compile). Un-downfolded $30^2\times 1$ BSE takes 134.5 s (120.7 s compute, 5.48 GB/GPU).

The archived 2026 BerkeleyGW workshop `6a-SOC` parity overlay ([Phys. Rev. B **106**, 115127 (2022)](https://doi.org/10.1103/PhysRevB.106.115127)) remains under [`examples/MoS2_SOC_2026/results/`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026/results). For short copy-ready setups covering metals, HSE06 starting points, QSGW, and `bse_ladder` screening, see [Metals, HSE06, and QSGW examples](recipes.md).
