# MoS₂ with spin–orbit coupling

Hands-on two-component GW, BSE, and finite-momentum exciton bands for monolayer MoS₂ alongside the 2026 BerkeleyGW workshop (`6a-SOC`).
{: .page-summary }

## Overview {: #overview }

This tutorial computes the quasiparticle band structure, optical absorption, and finite-momentum exciton dispersion of monolayer MoS₂ with spin–orbit coupling (SOC). It reuses the fully relativistic Quantum ESPRESSO mean field from the [2026 BerkeleyGW workshop](https://workshop.berkeleygw.org/home) and places parallel LORRAX directories (`2-gw/3-lorrax_fully_rel`, `3-bse/3-lorrax_fully_rel`) using unified `lorrax.toml` decks beside the workshop's plane-wave tracks.

Because the workshop interpolates from a sparse 3 × 3 × 1 coarse grid to a shifted 8 × 8 × 1 fine grid, the two codes differ noticeably on the fine-grid BSE onset. As the [converged-grid benchmark below](#interpolation-validation) shows, they agree closely once the coarse grid is converged. See the [example directory](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026) for stage-by-stage notes.

## Goals {: #goals }

1. Run two-component spinor wavefunctions through LORRAX GW and BSE with `lorrax.toml`.
2. Export screening (`eps0mat.h5`, `epsmat.h5`) and a BSE kernel (`bsemat.h5`) in BerkeleyGW format.
3. Compare band structures and optical absorption against the plane-wave workshop track.
4. Compute finite-momentum exciton bands along $\Gamma\text{–}\mathrm{K}$.

## Settings {: #prerequisites }

Requires a [built LORRAX checkout](../using/installation.md), one 128-core CPU node (QE and the plane-wave reference), and one four-GPU node (LORRAX).

| Setting | Value |
|---|---|
| Mean field | Fully relativistic Mo/S ONCV pseudopotentials; two-component spinors; 45 Ry cutoff |
| Coarse GW grid | 3 × 3 × 1 (4 stored k-points) |
| GW sums & ISDF | 200 bands (`band_extrapolation = false`); 1,000 ISDF points requested (996 symmetry-closed written) |
| QP Hamiltonian | 48 bands (`nval = 26`, `ncond = 22`); Hybertsen–Louie PPM (`hl_ppm`), full head correction |
| Optical BSE | Shifted 8 × 8 × 1 grid `(0.47, 0.37, 0)`, 6 valence × 8 conduction bands, all 3,072 TDA roots |
| Absorption | 0.15 eV Gaussian broadening, 0.01 eV grid spacing, 0–17 eV |
| Exciton bands | Γ-centered 18 × 18 × 1 grid, 6v × 8c, 128 roots at 37 $\bQ$ points along $\Gamma\text{–}\mathrm{K}$ |

## Steps {: #instructions }

Download the checksum-pinned workshop archive and overlay the LORRAX directories into a fresh working tree:

```bash
export LORRAX=/path/to/lorrax
python3 "$LORRAX/examples/MoS2_SOC_2026/perlmutter/prepare_meanfield.py" \
  --tutorial "$SCRATCH/MoS2_SOC_2026/6a-SOC" init
```

Each stage directory has its own README with checks; the full workflow has four parts:

1. **Mean field.** Run QE SCF/NSCF and `WFN.h5` conversion (`perlmutter/01-run-meanfield.sh`), including `2c-Wfn_full` (40 bands on all 9 coarse k-points) and `2d-Wfn_guarded` (204 bands so the 200-band fit edge is verified).
2. **Plane-wave reference.** Run the workshop's CPU BerkeleyGW track (`perlmutter/03-run-reference-cpu.sh`), which the comparison plots read.
3. **LORRAX GW.** `2-gw/3-lorrax_fully_rel/1-epsilon` builds the ISDF points, kinetic/ionic matrix, and velocity matrix; `2-sigma` computes screening and $\Sigma$ together and exports `eps0mat.h5`/`epsmat.h5` at `epsmat_ecut = 25.0`; `3-bs` interpolates bands with [`htransform`](../utilities/htransform-bands.md).
4. **LORRAX BSE.** `3-bse/3-lorrax_fully_rel/1-kernel` exports `bsemat.h5`; `2-absorption` solves the optical BSE; `3-exciton-bands` computes the $\Gamma\text{–}\mathrm{K}$ dispersion.

Run parts 3 and 4 plus all comparison plots on a four-GPU allocation (`--gpus-per-node=4`, handled automatically by `lorrax_env.sh`):

```bash
bash 00-run-lorrax.sh
```

Each stage reads a minimal `lorrax.toml` (see [For BerkeleyGW users](../using/berkeleygw-users.md) for the `.inp` → `lorrax.toml` map). For example, `2-sigma/lorrax.toml` configures GW, kernel export, and `epsmat` export in one file:

```toml
[system]
coulomb_truncation = "slab"
kgrid = [3, 3, 1]

[gw]
calculation = "g0w0"
frequency_dependence = "hl_ppm"
number_bands = 200
nval = 26                            # matches workshop band_index_min = 1
ncond = 22
sigma_omega_range = [-65.0, 14.0]    # eV rel. midgap (covers Mo 4s semicore)
broadening = 0.25                    # eV; (omega_max - omega_min) / broadening sets real-axis Sigma cost
band_extrapolation = false
centroids_file = "centroids.txt"

[bse]
nval = 12
ncond = 12

[epsmat]
mode = "export"
source_restart = "."
output_dir = "../1-epsilon"
epsmat_ecut = 25.0
q0_vector = [0.001, 0.0, 0.0]

# [expert] pins workshop parity settings: zeta_nband, ppm_invalid_mode, ppm_omega_p, mc_average_vcoul_body
```

!!! tip "Production GW and large-cell BSE tips"
    This tutorial keeps all 26 valence bands down to Mo 4s (−61.7 eV) to match the workshop's `band_index_min = 1`. In production GW runs, pick a frontier `nval` subset (e.g., `nval = 14` for MoS₂) to skip deep semicore states and shrink `sigma_omega_range`—for real-axis GW (`frequency_dependence = "tangential"`), the ratio $(\omega_{\max} - \omega_{\min}) / \eta$ sets the minimax time-node count and directly governs $\Sigma$ runtime. On larger cells where BSE is ISDF-rank limited, you can optionally insert [downfolding](../utilities/downfold.md) (`gw.downfold_cli` with a `[downfold]` table) between GW and BSE to compress the ISDF basis to the active BSE window.

## Exciton bands {: #exciton-bands }

To run the finite-momentum exciton stage standalone after GW and `3-bse/3-lorrax_fully_rel/01-link_files.sh`:

```bash
cd 3-bse/3-lorrax_fully_rel/3-exciton-bands
bash 01-run_exciton_bands.run
source ../../../2-gw/3-lorrax_fully_rel/lorrax_env.sh
lorrax_python 02-plot_exciton_bands.py
```

`3-exciton-bands/lorrax.toml` uses 6 valence × 8 conduction bands on a Γ-centered 18 × 18 × 1 integration grid, interpolating electron states at $\bk + \bQ$ via H-transform from the same 3 × 3 × 1 coarse GW run. It solves 128 roots (0.25 meV Davidson tolerance) at 37 $\bQ$ points along $\Gamma\text{–}\mathrm{K}$—8 steps from $\Gamma$ to `(0.003, 0.003, 0)`, then 28 steps to `K = (1/3, 1/3, 0)`—using arbitrary-$\bQ$ exchange refits (`--vq-mode refit`) with the 1 meV `visualization` exchange certificate. On four Perlmutter A100 80 GB GPUs, the scan takes 24 min 11 s with 9.23 GB peak device memory per rank.

<figure style="width:3in; max-width:100%; margin:1em 0;" markdown="1">

[![The lowest 128 LORRAX exciton levels along Gamma-K up to 3.0 eV, and energy shifts of ordered levels 3 and 4 near Gamma.](../assets/figures/tutorial-mos2-exciton-bands.png){ width="288" }](../assets/figures/tutorial-mos2-exciton-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
Lowest 128 exciton levels along $\Gamma\text{–}\mathrm{K}$ (top) and $E_j(\bQ) - E_j(\Gamma)$ in meV for ordered levels 3 and 4 across 11 momenta through $|\bQ| = 0.1056\;\text{\AA}^{-1}$ (bottom). The dashed curve is the matched independent-particle threshold (reached by the 128th root at 27 of 37 $\bQ$ points). [Download PDF](../assets/figures/tutorial-mos2-exciton-bands.pdf).
</figcaption>
</figure>

Near $\Gamma$, level 3 shows resolved quadratic dispersion while level 4 rises linearly, consistent with 2D long-range exchange splitting (shifts below 0.5 meV lie inside twice the 0.25 meV solver tolerance, and energies alone do not assign longitudinal/transverse or bright/dark character). Relative to the saved [24 × 24 reference](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026/results/lorrax/exciton/reference_k24), the lowest eight levels on 18 × 18 shift by up to 30.3 meV; see the [stage README](https://github.com/jackmcarthur/lorrax/blob/main/examples/MoS2_SOC_2026/3-bse/3-lorrax_fully_rel/3-exciton-bands/README.md) for coordinates, residuals, and certification details.

## Results {: #results }

<div style="display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start;" markdown="1">

<figure style="width:3in; max-width:100%; margin:0;" markdown="1">

[![MoS₂ DFT bands in light gray, LORRAX GW in blue and plane-wave GW in orange on Γ–M–K–Γ, with dots at the coarse k-points.](../assets/figures/tutorial-mos2-soc-bands.png){ width="288" }](../assets/figures/tutorial-mos2-soc-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Band structure.** Gray: QE DFT; blue: LORRAX GW; orange: plane-wave GW, each aligned to its own VBM. Dots mark the 3 × 3 × 1 coarse k-points computed directly.
</figcaption>
</figure>

<figure style="width:3in; max-width:100%; margin:0;" markdown="1">

[![MoS₂ optical absorption: LORRAX in blue and the plane-wave code in orange, with solid BSE and dashed independent-particle curves.](../assets/figures/tutorial-mos2-soc-absorption.png){ width="288" }](../assets/figures/tutorial-mos2-soc-absorption.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Absorption (0–5 eV).** Blue: LORRAX; orange: plane-wave code. Solid: BSE; dashed: independent particle on the shifted 8 × 8 × 1 grid.
</figcaption>
</figure>

</div>

| Quantity (eV) | LORRAX | Plane wave |
|---|---:|---:|
| Coarse-grid EQP1 minimum gap | 3.208396 | 3.123690 |
| Path EQP1 indirect gap | 2.872913 | 3.071206 |
| Lowest fine-grid BSE state | 2.511020 | 1.591552 |
| Largest interacting spectral peak | 3.18 | 2.60 |

### Why the onsets differ {: #onset }

The lowest excitons differ by 0.92 eV while the fine-grid QP gaps differ by only 0.075 eV (3.233 eV in LORRAX vs 3.159 eV in plane-wave), so the gap is almost entirely exciton binding. On the 3 × 3 × 1 coarse grid both codes agree (1.544 eV vs 1.536 eV), but that grid is far too coarse to resolve the 2D exciton envelope.

LORRAX interpolates $W$ onto the fine grid via its [short- and long-range split](../theory/w-range-splitting.md), so its binding drops toward the converged limit as the BSE grid densifies, whereas plane-wave dual-grid interpolation retains the coarse binding (1.567 eV on shifted 8 × 8 × 1):

| BSE grid (same 3 × 3 × 1 GW) | 3 × 3 | 6 × 6 | 8 × 8 shifted | 12 × 12 | 24 × 24 |
|---|---:|---:|---:|---:|---:|
| LORRAX binding (eV) | 1.544 | 0.860 | 0.722 | 0.594 | 0.526 |

A direct 6 × 6 × 1 GW+BSE control gives 0.928 eV binding versus 0.856 eV interpolated from 3 × 3 × 1 (DFT energies in both): interpolating from 3 × 3 × 1 underbinds by 72 meV, while keeping the coarse binding overbinds by ~0.6 eV.

### Interpolation on converged grids {: #interpolation-validation }

With a converged coarse grid and fixed QP energies, LORRAX's SR/LR interpolation tracks direct fine-grid BSE closely:

[![Interpolation validation: MoS₂ uses a 9×9 coarse and 12×12 fine grid; Si uses 4³ coarse and 8³ fine grids. LORRAX full SR/LR interpolation follows the direct fine-grid absorption, while the plane-wave dual-grid curve deviates more strongly. Lower panels show residuals as a percentage of the spectral peak.](../assets/figures/bse-interp-comparison.png)](../assets/figures/bse-interp-comparison.png)

**Denser-grid validation.** MoS₂ (9 × 9 → 12 × 12, panels **a, c**) and Si (4³ → 8³, **b, d**). Gray: direct coarse; green: direct fine; light blue: plane-wave dual-grid interpolation; blue dashed: LORRAX. Mean absolute offsets across the lowest 40 excitons are **2.65 meV for MoS₂** and **1.41 meV for Si** ([details](../theory/w-range-splitting.md#example)).

Full tables, plots, and plane-wave interoperability checks are in [saved results](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026/results).

**Check your understanding.** Where do SOC splittings appear along $\Gamma\text{–}\mathrm{M}\text{–}\mathrm{K}\text{–}\Gamma$? How do GW corrections shift them? Which absorption features map onto those splittings, and which need a finer k-grid?

## Credits {: #credits }

Original SOC exercise by Bradford A. Barker (2022), distributed in the 2026 BerkeleyGW workshop; see [Barker et al., Phys. Rev. B **106**, 115127 (2022)](https://doi.org/10.1103/PhysRevB.106.115127).
