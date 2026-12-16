# MoS₂ with spin–orbit coupling

`6a-SOC` Hands-on two-component GW, BSE, and finite-momentum exciton bands for monolayer MoS₂ alongside the 2026 BerkeleyGW workshop.
{: .page-summary }

## Overview {: #overview }

In this exercise, we will compute the quasiparticle band structure, optical absorption, and finite-momentum exciton dispersion of monolayer MoS₂ with spin–orbit coupling (SOC). We use the fully relativistic Quantum ESPRESSO mean field from the [2026 BerkeleyGW workshop](https://workshop.berkeleygw.org/home) and add parallel LORRAX directories (`2-gw/3-lorrax_fully_rel` and `3-bse/3-lorrax_fully_rel`) alongside its plane-wave calculations, driven by unified `lorrax.in` decks (parsed as TOML; `lorrax.toml` also accepted) and the `lorrax <subcommand>` CLI. The link scripts, numbered stages, and output filenames follow the original workshop exercise.

Both tracks interpolate from a 3 × 3 × 1 coarse grid to a shifted 8 × 8 × 1 fine grid. This comparison is underconverged, which leads to some differences in the final results between the plane-wave code and LORRAX. However, the [figures below](#interpolation-validation) show that at converged $\bk$-grid sizes the two are very similar. See the [example directory](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026) for stage-by-stage notes comparing both tracks.

### Goals {: #goals }

1. Follow fully relativistic, two-component DFT wavefunctions through LORRAX GW and BSE with `lorrax.in`.
2. Export the screening files `eps0mat.h5` and `epsmat.h5` and the BSE kernel `bsemat.h5` in BerkeleyGW format.
3. Compare quasiparticle band structures and optical absorption spectra against the plane-wave workshop track.
4. Follow the finite-momentum exciton bands from $\Gamma$ to $\mathrm{K}$.

### Settings and prerequisites {: #prerequisites }

This tutorial uses a [built LORRAX checkout](../using/installation.md), one 128-core CPU node for Quantum ESPRESSO and the plane-wave reference, and one four-GPU node for LORRAX.

| Setting | Value |
|---|---|
| Mean field | Fully relativistic Mo/S ONCV pseudopotentials; two spinor components; 45 Ry cutoff |
| Coarse GW grid | 3 × 3 × 1, four stored $\bk$-points |
| GW sums and ISDF | 200 bands (`band_extrapolation = false`); 1,000 interpolation points requested, 996 symmetry-closed written |
| QP Hamiltonian | 48 bands (`nval = 26`, `ncond = 22`); Hybertsen–Louie plasmon pole (`hl_ppm`), full head correction |
| Optical BSE | Shifted 8 × 8 × 1 grid `(0.47, 0.37, 0)`, 6 valence and 8 conduction bands, all 3,072 TDA roots |
| Absorption spectrum | 0.15 eV Gaussian broadening, 0.01 eV spacing, 0–17 eV |
| Exciton bands | $\Gamma$-centered 18 × 18 × 1 grid, 6 valence and 8 conduction bands, 128 roots at 37 $\bQ$ points along $\Gamma\text{–}\mathrm{K}$ |

## Running the workflow {: #instructions }

Download the checksum-pinned workshop archive and overlay the LORRAX directories into a fresh working tree:

```bash
export LORRAX=/path/to/lorrax
python3 "$LORRAX/examples/MoS2_SOC_2026/perlmutter/prepare_meanfield.py" \
  --tutorial "$SCRATCH/MoS2_SOC_2026/6a-SOC" init
```

The calculation then runs in four parts. The README in each directory gives its commands and what to check.

1. **Mean field.** Run Quantum ESPRESSO SCF, NSCF, and `WFN.h5` conversion with `perlmutter/01-run-meanfield.sh` (or `lorrax qe2wfn` directly). Two extra NSCF runs prepare `2c-Wfn_full` with 40 bands on all 9 coarse $\bk$-points and `2d-Wfn_guarded` with 204 bands so the 200-band fit edge can be verified.
2. **Plane-wave reference.** Run the workshop's CPU BerkeleyGW workflow (`perlmutter/03-run-reference-cpu.sh`), which generates the reference curves read by the comparison plots.
3. **LORRAX GW.** `2-gw/3-lorrax_fully_rel/1-epsilon` builds the interpolation points (`lorrax interp-points` → `interp_points.dat`) and one-body operators (`lorrax onebody` → `onebody.h5` holding `/kin_ion`, `/dipole`, `/parallel_transport`). Next, `2-sigma` runs `lorrax gw` to compute screening and $\Sigma$ together (writing `gw.out`, `eqp*.dat`, `sigma_mnk.h5` with embedded `/qp_rotations`, and `tmp/interactions.h5`) and runs `lorrax epsmat` to export `eps0mat.h5` and `epsmat.h5` at `epsmat_ecut = 25.0`. Then `3-bs` interpolates the band structure with [`lorrax bands`](../utilities/htransform-bands.md) (caching `interp_basis_<N>.h5`).
4. **LORRAX BSE.** `3-bse/3-lorrax_fully_rel/1-kernel` exports `bsemat.h5` with `lorrax bsemat`, `2-absorption` runs `lorrax bse` to solve the optical BSE and write absorption spectra, and `3-exciton-bands` runs `lorrax exciton-bands` for the $\Gamma\text{–}\mathrm{K}$ exciton dispersion.

Run parts 3 and 4 together with all comparison plots on a four-GPU allocation, where `lorrax_env.sh` handles `--gpus-per-node=4` automatically:

```bash
bash 00-run-lorrax.sh
```

Each stage reads a minimal `lorrax.in` (see [For BerkeleyGW users](../using/berkeleygw-users.md) for the `.inp` to `lorrax.in` mapping). For example, `2-sigma/lorrax.in` configures GW, kernel export, and `epsmat` export in one file:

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
write_zeta = true                    # default is false; enabled here only for BGW epsmat/bsemat export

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

Downstream drivers auto-discover `interp_points.dat` (and still read legacy `centroids.txt` transparently). Because `write_zeta` defaults to `false` in LORRAX 1.0, `write_zeta = true` is set above strictly so `lorrax epsmat` and `lorrax bsemat` have `tmp/zeta.h5`. If you skip `tmp/zeta.h5` during GW and later decide to export to BerkeleyGW, backfill it cheaply in the same directory with `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"` ([BerkeleyGW export](../drivers/berkeleygw-export.md)).

!!! tip "Standalone LORRAX 1.0 production workflow (outside the workshop)"
    For your own monolayer MoS₂ calculation without BerkeleyGW export, you do not need separate workshop directories, all 26 valence bands down to Mo 4s at −61.7 eV, or `tmp/zeta.h5`. Put a single `lorrax.in` in the run directory with full-frequency tangential GW, a frontier valence subset, and `restart = "do_preprocessing"` so `lorrax gw` builds missing `interp_points.dat` and `onebody.h5` automatically before Stage 1:

    ```toml
    [gw]
    calculation          = "g0w0"
    frequency_dependence = "tangential"
    restart              = "do_preprocessing"  # auto-builds interp_points.dat and onebody.h5
    number_bands         = 200
    nval                 = 14                  # frontier subset (skip deep Mo 4s semicore)
    ncond                = 22
    sigma_omega_range    = [-12.0, 10.0]       # eV; narrower range cuts minimax nodes & Sigma runtime
    broadening           = 0.25                # eV (eta)
    ```

    Then run the full pipeline directly in one folder with `lorrax gw` → `lorrax bands` → `lorrax bse` → `lorrax exciton-bands` (or run `lorrax interp-points` and `lorrax onebody` explicitly ahead of `lorrax gw`). On large supercells, insert `lorrax downfold` before `lorrax bse` to compress `tmp/interactions.h5` onto the active BSE window ([Downfold](../utilities/downfold.md)).

## Exciton bands {: #exciton-bands }

To run the finite-momentum exciton stage on its own after GW and `3-bse/3-lorrax_fully_rel/01-link_files.sh`:

```bash
cd 3-bse/3-lorrax_fully_rel/3-exciton-bands
bash 01-run_exciton_bands.run        # invokes lorrax exciton-bands -i lorrax.in
source ../../../2-gw/3-lorrax_fully_rel/lorrax_env.sh
lorrax_python 02-plot_exciton_bands.py
```

`3-exciton-bands/lorrax.in` retains six valence and eight conduction bands on a $\Gamma$-centered 18 × 18 × 1 integration grid. H-transform supplies the electron states at $\bk + \bQ$ while the hole remains at $\bk$, reading `tmp/interactions.h5` and `eqp1.dat` from the same 3 × 3 × 1 coarse GW run with no `tmp/zeta.h5` required (in any `--vq-mode`: `refit`, `interp`, or `ongrid`).

The 37-point path takes 8 steps from $\Gamma$ to `(0.003, 0.003, 0)` and then 28 steps to `K = (1/3, 1/3, 0)` in fractional reciprocal coordinates. At each momentum, LORRAX solves for 128 finite-$\bQ$ roots to a 0.25 meV Davidson tolerance, using arbitrary-$\bQ$ exchange refits (`--vq-mode refit`) verified against the 1 meV `visualization` exchange certificate. On four Perlmutter A100 80 GB GPUs, the full scan takes 24 min 11 s with a peak device memory of 9.23 GB per rank.

<figure style="width:3in; max-width:100%; margin:1em 0;" markdown="1">

[![The lowest 128 LORRAX exciton levels along Gamma-K up to 3.0 eV, and energy shifts of ordered levels 3 and 4 near Gamma.](../assets/figures/tutorial-mos2-exciton-bands.png){ width="288" }](../assets/figures/tutorial-mos2-exciton-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
Top: lowest 128 exciton levels along $\Gamma\text{–}\mathrm{K}$ up to 3.0 eV. Bottom: $E_j(\bQ) - E_j(\Gamma)$ in meV for ordered levels 3 and 4 across 11 momenta through $|\bQ| = 0.1056\;\text{\AA}^{-1}$. The dashed curve marks the matched independent-particle threshold, which the 128th root reaches at 27 of 37 $\bQ$ points. [Download PDF](../assets/figures/tutorial-mos2-exciton-bands.pdf).
</figcaption>
</figure>

Near $\Gamma$, level 3 shows resolved quadratic dispersion over the displayed window while level 4 rises linearly, consistent with two-dimensional long-range exchange splitting. Shifts below 0.5 meV remain conservatively unresolved because they lie within twice the 0.25 meV solver tolerance, and energies alone do not assign longitudinal/transverse or bright/dark character.

The 18 × 18 grid retains the $\mathrm{K}$ valleys, though it is not yet fully converged: relative to the saved [24 × 24 reference](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026/results/lorrax/exciton/reference_k24), the lowest eight levels shift by up to 30.3 meV at the same $\bQ$ points. See the [stage README](https://github.com/jackmcarthur/lorrax/blob/main/examples/MoS2_SOC_2026/3-bse/3-lorrax_fully_rel/3-exciton-bands/README.md) for the reciprocal coordinates, residuals, and certification details.

## Results {: #results }

<div style="display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start;" markdown="1">

<figure style="width:3in; max-width:100%; margin:0;" markdown="1">

[![MoS₂ DFT bands in light gray, LORRAX GW in blue and plane-wave GW in orange on Γ–M–K–Γ, with dots at the coarse k-points.](../assets/figures/tutorial-mos2-soc-bands.png){ width="288" }](../assets/figures/tutorial-mos2-soc-bands.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Band structure.** Light gray: QE DFT; blue: LORRAX GW; orange: plane-wave GW. Dots mark the 3 × 3 × 1 coarse $\bk$-points computed directly; between them the bands are interpolated, with each dataset aligned to its own VBM.
</figcaption>
</figure>

<figure style="width:3in; max-width:100%; margin:0;" markdown="1">

[![MoS₂ optical absorption: LORRAX in blue and the plane-wave code in orange, with solid BSE and dashed independent-particle curves.](../assets/figures/tutorial-mos2-soc-absorption.png){ width="288" }](../assets/figures/tutorial-mos2-soc-absorption.png)

<figcaption style="font-size:0.86em; line-height:1.45;" markdown="1">
**Absorption (0–5 eV).** Blue: LORRAX; orange: plane-wave code. Solid curves show BSE absorption and dashed curves show independent-particle transitions on the shifted 8 × 8 × 1 grid.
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

The lowest excitons differ by 0.92 eV, whereas the fine-grid quasiparticle gaps differ by only 0.075 eV (3.233 eV in LORRAX versus 3.159 eV in the plane-wave code). The difference is therefore almost entirely exciton binding. On the 3 × 3 × 1 coarse grid itself, the two codes agree closely, with binding energies of 1.544 eV and 1.536 eV—that grid is simply too sparse to resolve the 2D exciton envelope, so the coarse binding is far too large.

LORRAX interpolates $W$ onto the fine grid through its [short- and long-range split](../theory/w-range-splitting.md), so its binding energy falls toward the converged limit as the BSE grid densifies. Plane-wave dual-grid interpolation instead retains the coarse binding, giving 1.567 eV on the shifted 8 × 8 × 1 grid:

| BSE grid (same 3 × 3 × 1 GW) | 3 × 3 | 6 × 6 | 8 × 8 shifted | 12 × 12 | 24 × 24 |
|---|---:|---:|---:|---:|---:|
| LORRAX binding (eV) | 1.544 | 0.860 | 0.722 | 0.594 | 0.526 |

A direct control run on 6 × 6 × 1, with both GW and BSE computed directly on that grid and DFT energies in both runs, gives a binding energy of 0.928 eV compared with 0.856 eV interpolated from 3 × 3 × 1. Starting from such a sparse coarse grid underbinds the interpolated exciton by 72 meV, while keeping the coarse binding overbinds it by about 0.6 eV. Converged grids remove the discrepancy between the two codes, as the next section shows.

### Interpolation on converged grids {: #interpolation-validation }

On better-converged coarse grids—with screening and BSE also computed directly on the fine grid and the quasiparticle energies held fixed—LORRAX's interpolated spectra follow direct fine-grid BSE calculations closely:

[![Interpolation validation: MoS₂ uses a 9×9 coarse and 12×12 fine grid; Si uses 4³ coarse and 8³ fine grids. LORRAX full SR/LR interpolation follows the direct fine-grid absorption, while the plane-wave dual-grid curve deviates more strongly. Lower panels show residuals as a percentage of the spectral peak.](../assets/figures/bse-interp-comparison.png)](../assets/figures/bse-interp-comparison.png)

**Denser-grid validation.** Panels **a, c** show MoS₂ interpolated from 9 × 9 to 12 × 12, and panels **b, d** show Si from 4³ to 8³. Gray shows the direct coarse grid, green the direct fine grid, light blue plane-wave dual-grid interpolation, and dashed blue LORRAX. Over the lowest 40 excitons, mean absolute offsets from direct fine-grid BSE are **2.65 meV for MoS₂** and **1.41 meV for Si** ([details](../theory/w-range-splitting.md#example)).

Full tables, plots, and plane-wave interoperability checks are stored in [saved results](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026/results).

**Questions.** Where are the SOC splittings visible along $\Gamma\text{–}\mathrm{M}\text{–}\mathrm{K}\text{–}\Gamma$? How do quasiparticle corrections shift them? Which changes in optical absorption correspond to those transitions, and which features require a finer $\bk$-grid to interpret?

## Credits {: #credits }

The original SOC exercise is by Bradford A. Barker (2022), distributed in the 2026 BerkeleyGW workshop; see [Barker et al., Phys. Rev. B **106**, 115127 (2022)](https://doi.org/10.1103/PhysRevB.106.115127).
