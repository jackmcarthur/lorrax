---
driver: bse
page: overview
---

# BSE driver

`lorrax bse` Optical excitons, eigenvectors, and absorption spectra from the matrix-free Bethe–Salpeter equation.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="overview"></div>

`lorrax bse` runs inside a GW directory or downfolded bundle, reading `lorrax.in` and `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`)—no `WFN_fi`, `WFNq_fi`, or `tmp/zeta.h5` required. Because the matrix-free ISDF matvec never forms the $(n_c n_v N_k) \times (n_c n_v N_k)$ kernel, it scales cleanly to **many hundreds of bands** and millions of transitions—where explicit dense BSE is prohibitive—writing `bse.out`, `eigenvalues*.dat`, BerkeleyGW-compatible `eigenvectors.h5`, `absorption*_eh.dat`, and `absorption*_noeh.dat` (tagged `_b1`, `_b2`, `_b3` when `polarization` is omitted).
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

By default, `eqp_corrections = "auto"` selects `sigma_mnk.h5` (`/qp_rotations`) for QSGW or `eqp1.dat` for $G_0W_0$ (set `"dft"` to opt out). `dipoles` auto-discovers `onebody.h5` (`/dipole`), and omitted `omega_range_ev` auto-sizes from the solved roots. Set `full_bse = true` for resonant–antiresonant coupling. On large systems or dense fine grids with thousands of optical eigenstates, set `haydock = true` to converge the full-window TDA absorption spectrum finely (even at meV broadenings) via continued-fraction Lanczos recursion without solving for any eigenvectors ([Haydock recursion](theory.md#abs-haydock)).

## Fine grids, band windows, and downfolding {: #what }

- **Range-split $W(0)$ interpolation (`kgrid_fine`, `kshift_fine`).** Dual-grid kernel interpolation inherits severe coarse-grid exciton overbinding. Borrowing the short-range/long-range separation from electron–phonon and polar-phonon interpolation, LORRAX removes this error without any fine-grid DFT run by splitting $W(0) = W^{\mathrm{SR}} + W^{\mathrm{LR}}$, reconstructing singular long-range screening analytically on `kgrid_fine`, and Fourier-interpolating only the smooth remainder ([Short- and long-range W](../../theory/w-range-splitting.md)).
- **H-transform band window.** In-memory wavefunction interpolation requires **all valence bands** (barring a $\ge 3$ eV semicore gap) plus a couple eV of **protecting conduction bands** (`number_cond_bands_coarse >= ncond + 4`, more if conduction bands are closely spaced) so the smooth upper filter shoulder stays well above the BSE target window.
- **Downfolding large BSEs.** GW represents $W$ on the basis needed for hundreds of bands, whereas BSE only spans a handful of valence and conduction bands. Run [`lorrax downfold`](../../utilities/downfold.md) before large fine-grid BSEs to shrink $V$ and $W(0)$ onto a much smaller BSE basis (`lorrax downfold && cd downfold && lorrax bse`), cutting memory and matvec cost by $(N_\mu / N_{\mu_S})^2$.

<figure class="flowchart" markdown>
[![BSE driver overview](../../assets/figures/b1.png)](../../assets/figures/b1.png)
<figcaption markdown="span"><strong>Fig. B1.</strong> The four BSE stages: interpolating bands and range-split $W(0)$, defining the Hamiltonian, applying exchange and direct terms matrix-free, and solving for excitons and absorption.</figcaption>
</figure>

## Memory sizing {: #memory }

- **Resident $W_\bR$:** Unlike GW ($N_q^0$ streaming), BSE keeps real `float64` $W_\bR$ GPU-resident across the full BSE mesh at **$8 N_k N_\mu^2 / P$ bytes/GPU**. On coarse BSE the one-time `W_q -> W_R` IFFT peaks at $5\times$, whereas `kgrid_fine` builds $W_\bR$ via a $\le 1\;\text{GiB}$ tiled scan at only $1\times$ fine + $2\times$ coarse.
- **Downfolding savings:** Running [`lorrax downfold`](../../utilities/downfold.md) shrinks $W_\bR$ memory (and matvec cost) by **$(N_\mu / N_{\mu_S})^2$** (typically $10\text{–}50\times$).
- **Davidson subspace:** Subspace vectors add **$32\, m_{\max}\, n_v n_c N_k s / P$ bytes/GPU** ($s = 1$ for TDA, $2$ for full BSE; default $m_{\max} = \max(10 N_{\mathrm{eig}}, 2(N_{\mathrm{eig}}+8))$, tunable via `[expert] davidson_m_max`).

For example, on 4 GPUs, downfolded $N_{\mu_S} = 2{,}000$ on a $24^2\times 1$ fine grid holds $W_\bR$ in **4.6 GB/GPU** (vs. **41.5 GB/GPU** at $N_\mu = 6{,}000$). `bse.out` prints the exact `MEMORY PLAN` before Stage 1.

## Convergence, QSGW, and guards {: #keys }

<span id="files"></span><span id="converge"></span><span id="qsgw"></span><span id="refusals"></span>

- **Convergence:** Converge `kgrid_fine` first (monolayer MoS₂ binding drops from 0.86 eV on 6×6 to 0.53 eV on 24×24), then `(nval, ncond)` and Haydock `number_iterations` (`200` hits $10^{-5}$ peak accuracy on CrI₃).
- **QSGW and spin:** `eqp_corrections = "auto"` solves QSGW in its rotated eigenbasis (pass `"eqp1.dat"` for DFT orbitals; incompatible with `haydock = true`). Spin-restricted and 2c spinor wavefunctions are supported; collinear `nspin = 2` is not.
- **Preflight guards:** Cutting through a degenerate set of bands, bundle mismatches, missing static $W(0)$, or hitting `solver_max_iter` aborts before writing partial outputs.

See [Input keywords](keywords.md#kernel), [Theory](theory.md), [Files](files.md), and [Exciton bands](../exciton-bands/index.md).
