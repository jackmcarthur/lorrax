---
driver: bse
page: overview
---

# BSE driver

`lorrax bse` Optical excitons, eigenvectors, and absorption spectra from the matrix-free Bethe–Salpeter equation.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="overview"></div>

`lorrax bse` runs inside a GW directory or downfolded bundle, reading `lorrax.in` and `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`)—no `WFN_fi`, `WFNq_fi`, or `tmp/zeta.h5` required. Distributed block Davidson solves the optical ($\bQ = 0$) BSE matrix-free with a live progress bar, writing `bse.out`, `eigenvalues.dat`, BerkeleyGW-compatible `eigenvectors.h5`, `absorption_eh.dat`, and `absorption_noeh.dat`.
{: .lead }

## Launch and minimal deck {: #recipes }

Launch with one MPI rank per GPU on a square number of GPUs ($P = 1, 4, 9, 16, \dots$); `lorrax bse` auto-reads `lorrax.in`:

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax bse
```

Add `[bse]` to your GW `lorrax.in`:

```toml
[bse]
nval                     = 8
ncond                    = 8
number_cond_bands_coarse = 16       # >= ncond + 4 protecting bands (~2+ eV above ncond)
kgrid_fine               = [12, 12, 12]
kshift_fine              = [0.47, 0.37, 0.31]  # optional fine-grid shift (fractions of one step)
number_eigenvalues       = 20
write_eigenvectors       = -1       # write all converged states
energy_resolution        = 0.1      # broadening in eV
```

By default, `eqp_corrections = "auto"` selects `sigma_mnk.h5` (`/qp_rotations`) for QSGW or `eqp1.dat` for $G_0W_0$ (set `"dft"` to opt out). `dipoles` auto-discovers `onebody.h5` (`/dipole`), and omitted `omega_range_ev` auto-sizes from the solved roots. Set `full_bse = true` for resonant–antiresonant coupling or `haydock = true` for the full-window TDA spectrum.

## Fine grids, band windows, and downfolding {: #what }

- **Range-split $W(0)$ interpolation (`kgrid_fine`, `kshift_fine`).** Dual-grid kernel interpolation inherits severe coarse-grid exciton overbinding. LORRAX removes this error without any fine-grid DFT run by splitting $W(0) = W^{\mathrm{SR}} + W^{\mathrm{LR}}$, reconstructing singular long-range screening analytically on `kgrid_fine`, and Fourier-interpolating only the smooth remainder ([Short- and long-range W](../../theory/w-range-splitting.md)).
- **H-transform band window.** In-memory wavefunction interpolation requires **all valence bands** (barring a $\ge 3$ eV semicore gap) plus a couple eV of **protecting conduction bands** (`number_cond_bands_coarse >= ncond + 4`, more if conduction bands are closely spaced) so the smooth upper filter shoulder stays well above the BSE target window.
- **Downfolding large BSEs.** GW represents $W$ on the basis needed for hundreds of bands, whereas BSE only spans a handful of valence and conduction bands. Run [`lorrax downfold`](../../utilities/downfold.md) before large fine-grid BSEs to shrink $V$ and $W(0)$ onto a much smaller BSE basis (`lorrax downfold && cd downfold && lorrax bse`), cutting memory and matvec cost by $(N_\mu / N_{\mu_S})^2$.

<figure class="flowchart" markdown>
[![BSE driver overview](../../assets/figures/b1.png)](../../assets/figures/b1.png)
<figcaption markdown="span"><strong>Fig. B1.</strong> The four BSE stages: interpolating bands and range-split $W(0)$, defining the Hamiltonian, applying exchange and direct terms matrix-free, and solving for excitons and absorption.</figcaption>
</figure>

## Convergence, QSGW, and guards {: #keys }

<span id="files"></span><span id="converge"></span><span id="qsgw"></span><span id="refusals"></span>

- **Convergence:** Converge `kgrid_fine` first (monolayer MoS₂ binding drops from 0.86 eV on 6×6 to 0.53 eV on 24×24), then `(nval, ncond)` and Haydock `number_iterations` (`200` hits $10^{-5}$ peak accuracy on CrI₃).
- **QSGW and spin:** `eqp_corrections = "auto"` solves QSGW in its rotated eigenbasis (pass `"eqp1.dat"` for DFT orbitals; incompatible with `haydock = true`). Spin-restricted and 2c spinor wavefunctions are supported; collinear `nspin = 2` is not.
- **Preflight guards:** Cutting through a degenerate set of bands, bundle mismatches, missing static $W(0)$, or hitting `solver_max_iter` aborts before writing partial outputs.

See [Input keywords](keywords.md#kernel), [Theory](theory.md), [Files](files.md), and [Exciton bands](../exciton-bands/index.md).
