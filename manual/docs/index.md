# LORRAX

`LORRAX` Low-scaling real-space, real-axis GW and BSE in JAX.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="deps"></div>

LORRAX computes GW quasiparticle energies $E^{\mathrm{QP}}_{n\bk}$ and Bethe–Salpeter excitons from Quantum ESPRESSO `WFN.h5` files using ISDF compression onto $N_\mu$ points $\br_\mu$ and real-axis $\Sigma$ from real-time Green's functions. One `lorrax.toml` configures every step (`[system]`, `[gw]`, `[bse]`, `[bands]`, `[centroids]`, `[nscf]`, `[downfold]`, `[epsmat]`, `[expert]`), running one MPI rank per GPU or CPU device.
{: .lead }

## Workflow {: #chain }

<div class="stages" markdown>

1. **Quantum ESPRESSO** — Run `pw.x` SCF/NSCF and export `WFN.h5` via `pw2bgw.x` + `wfn2hdf.x` (or [`nscf`](drivers/nscf/index.md) for nonmagnetic PBE insulators).
2. **Preprocessing** — Driven by the same `lorrax.toml`: [`centroids`](utilities/centroids.md) chooses $N_\mu$ orbit-closed ISDF points (`n_centroids = "auto"` + off-grid Coulomb refinement), while [`kin-ion`](utilities/kin-ion.md) ($T + V^{\mathrm{ion}}$) and [`dipole`](utilities/dipole.md) (velocity matrix elements and Berry curvature for $[\mathbf{A}_\bk, \Sigma_\bk]$) inherit `[system]` and `[gw]` directly.
3. **GW** — [`gw`](drivers/gw/index.md) builds $V_\bq$ and $W_\bq(z)$, evaluates real-axis $\Sigma^{xc}(\omega)$ ($G_0W_0$, QSGW, or one-shot ladder vertex corrections), and writes `eqp0/1.dat`, `qp_wfn_rotations.h5`, and `tmp/isdf_tensors_<N>.h5`.
4. **Downfold, excitons, and bands** — Optional [`downfold`](utilities/downfold.md) projects static $V_\bq$, $W_\bq(0)$, `W0_lr`, and head wings onto a compact BSE-window basis (frequency-dependent $\Sigma$ poles are not downfolded). [`bse`](drivers/bse/index.md) computes $\bQ=0$ excitons and spectra with in-process fine-grid interpolation, [`exciton-bands`](drivers/exciton-bands/index.md) computes $\Omega_S(\bQ)$, and [`htransform`](utilities/htransform.md) interpolates bands onto `[bands] kpath` or `kgrid_fine`.

</div>

## Drivers {: #drivers }

| Driver | Module | Computes | Pages |
|---|---|---|---|
| [`nscf`](drivers/nscf/index.md) | `psp.run_nscf` | Kohn–Sham bands from a QE SCF density, written as `WFN.h5` | [keywords](drivers/nscf/keywords.md) · [theory](drivers/nscf/theory.md) · [files](drivers/nscf/files.md) · [dependencies](drivers/nscf/dependencies.md) |
| [`gw`](drivers/gw/index.md) | `gw.gw_jax` | One-shot ($G_0W_0$) and self-consistent (QSGW) quasiparticle energies | [keywords](drivers/gw/keywords.md) · [theory](drivers/gw/theory.md) · [files](drivers/gw/files.md) · [dependencies](drivers/gw/dependencies.md) |
| [`bse`](drivers/bse/index.md) | `bse.bse_jax` | $\bQ=0$ exciton energies, eigenvectors, and optical absorption spectra | [keywords](drivers/bse/keywords.md) · [theory](drivers/bse/theory.md) · [files](drivers/bse/files.md) · [dependencies](drivers/bse/dependencies.md) |
| [`exciton-bands`](drivers/exciton-bands/index.md) | `bse.exciton_bands` | Finite-$\bQ$ exciton dispersion $\Omega_S(\bQ)$ along a $\bQ$-path | [keywords](drivers/exciton-bands/keywords.md) · [theory](drivers/exciton-bands/theory.md) · [files](drivers/exciton-bands/files.md) · [dependencies](drivers/exciton-bands/dependencies.md) |
| [`berkeleygw-export`](drivers/berkeleygw-export.md) | `gw.epsmat_cli`, `bse.bsemat_cli` | Export/import BerkeleyGW `epsmat.h5`, `eps0mat.h5`, and `bsemat.h5` | [guide](drivers/berkeleygw-export.md) |

## Utilities {: #utilities }

| Utility | Module | Writes |
|---|---|---|
| [`centroids`](utilities/centroids.md) | `centroid.kmeans_cli` | `centroids_frac_<N>.txt`, orbit-closed ISDF interpolation points $\br_\mu$ |
| [`kin-ion`](utilities/kin-ion.md) | `gw.kin_ion_io` | `kin_ion.h5`, kinetic-plus-ionic matrix elements $\langle m\bk\vert T+V^{\mathrm{ion}}\vert n\bk\rangle$ |
| [`dipole`](utilities/dipole.md) | `psp.get_dipole_mtxels` | `dipole.h5` (velocity matrix elements) and `parallel_transport.h5` (Berry curvature for $[\mathbf{A}_\bk, \Sigma_\bk]$) |
| [`htransform`](utilities/htransform.md) | `bandstructure.htransform` | `bandstructure.dat` or `<stem>_fine.h5`, DFT/QP bands on `[bands] kpath` or `kgrid_fine` |
| [`downfold`](utilities/downfold.md) | `gw.downfold_cli` | `tmp/isdf_tensors_<N_σ>.h5` and `bse.in`, compressing static $V_\bq$, $W_\bq(0)$, `W0_lr`, and head wings for BSE |

## Theory {: #theory }

| Page | Covers |
|---|---|
| [Physics overview](theory/physics.md) | Governing equations from $G$ and $W$ to $\Sigma$ and the BSE |
| [Frequency treatments of Σ](theory/frequency-treatments.md) | `"hf"`, `"cohsex"`, `"gn_ppm"`, `"hl_ppm"`, `"tangential"`, `"cd"` |
| [Time–frequency transforms](theory/time-frequency.md) | Real-time $\chi^0$ and $\Sigma$ convolutions, minimax rules, and product windows |
| [Analytic structure of W](theory/w-structure.md) | $W^c$ as a particle–hole resolvent and the models built on it |
| [Tangential W model](theory/tangential-w.md) | Default full-frequency model: shared real poles per $\bq$ |
| [Ladder vertex corrections](theory/ladder-w.md) | Electron–hole ladder screening in $W$ via matrix-free resolvent solves |
| [Contour deformation](theory/contour-deformation.md) | Exact pole-free reference self-energy integration (`frequency_dependence = "cd"`) |
| [The q → 0 head](theory/q0-head.md) | Macroscopic head and local fields from velocity matrix elements, without `WFNq` |
| [Short- and long-range W](theory/w-range-splitting.md) | Fine-$\bk$-grid `srlr` $W$ interpolation combining $\bR$-space decay with $\bG$-space long-range channels |
| [Metals](theory/metals.md) | Fermi–Dirac occupations, intraband head, and metallic $\chi^0$/$\Sigma$ |
| [Band extrapolation](theory/band-extrapolation.md) | Extrapolating the $\Sigma^c$ conduction-band sum to the complete-basis limit |
| [Quasiparticle self-consistency](theory/qsgw.md) | The QSGW map, rotated eigenbasis, and Anderson mixing |
| [ISDF and V(q)](theory/isdf.md) | Fitting $\zeta_{\bq\mu}(\bG)$ and assembling $V_\bq(\mu,\nu)$ |
| [Centroid selection](theory/centroid-selection.md) | Auto count rule, weighted k-means, sketched QRCP pruning, and off-grid Coulomb refinement |
| [Symmetry](theory/symmetry.md) | Space-group operations, time reversal, irreducible $\bk$/$\bq$ wedges, and unfolding |
| [Velocity operator](theory/velocity-operator.md) | $\hat{\mathbf v} = \partial_\bk H$ with the nonlocal pseudopotential term, and Berry curvature for $[\mathbf{A}_\bk, \Sigma_\bk]$ |
| [Orbital magnetization](theory/orbital-magnetization.md) | Modern-theory orbital moment per band and cell (in development) |
| [Parallel algorithms](theory/parallel-algorithms.md) | Square 2D device mesh, $\bk$-convolutions, G-space $\zeta$ fit, memory planning, and collective HDF5 I/O |

## Where to start {: #start }

- **New to LORRAX:** [Installation](using/installation.md), then [Quickstart](using/quickstart.md) for an end-to-end `pw.x` to absorption-spectrum run.
- **Worked example:** [MoS₂ with spin–orbit coupling](tutorials/mos2-soc.md) walks through a relativistic 2D GW/BSE workflow with reference plots.
- **Preparing DFT inputs:** [Required DFT inputs](using/inputs-from-dft.md) details QE settings, pseudopotentials, and `WFN.h5` requirements.
- **Coming from BerkeleyGW:** [For BerkeleyGW users](using/berkeleygw-users.md) maps `epsilon.inp`, `sigma.inp`, `kernel.inp`, and `absorption.inp` to `lorrax.toml`.
- **Reference:** Each driver has an Input keywords page; runtime switches are on [Environment variables](using/environment.md).
