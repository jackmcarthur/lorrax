# LORRAX

`LORRAX` The Low-scaling Real-space Real-Axis eXcited-state module in BerkeleyGW.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="deps"></div>

LORRAX computes quasiparticle energies $E^{\mathrm{QP}}_{n\bk}$ in the GW approximation and neutral excitations from the Bethe–Salpeter equation, starting from a Quantum ESPRESSO calculation in BerkeleyGW's `WFN.h5` format. Every two-particle object is compressed by interpolative separable density fitting (ISDF) onto $N_\mu$ real-space points $\br_\mu$, and $\Sigma$ is evaluated on the real frequency axis from real-time Green's functions. One `lorrax.toml` file drives the entire workflow, running through JAX with one MPI process per GPU or CPU device.
{: .lead }

## Workflow {: #chain }

<div class="stages" markdown>

1. **Quantum ESPRESSO**
   Quantum ESPRESSO `pw.x` SCF and NSCF calculations, exported with `pw2bgw.x` to a single wavefunction file, `WFN.h5` (or generated directly with the [`nscf`](drivers/nscf/index.md) driver for PBE insulators).
2. **GW inputs**
   Pre-processing from the same `lorrax.toml`. [`centroids`](utilities/centroids.md) selects the ISDF interpolation points $\br_\mu$ by weighted k-means and off-grid Coulomb refinement, [`kin-ion`](utilities/kin-ion.md) writes $\langle m\bk|T + V^{\mathrm{ion}}|n\bk\rangle$, and [`dipole`](utilities/dipole.md) writes the velocity matrix elements for the $\bq \to 0$ head (and Berry curvature for QSGW). Both `kin-ion` and `dipole` inherit their settings directly from `[system]` and `[gw]`.
3. **GW**
   [`gw`](drivers/gw/index.md) builds $V_\bq$ and $W_\bq(z)$ in the ISDF basis, and computes self-energy matrix elements $\Sigma^{xc}(\omega)$ and quasiparticle energies, with one-shot $G_0W_0$, quasiparticle self-consistent QSGW, and one-shot ladder vertex corrections. It writes `eqp0.dat`, `eqp1.dat`, `qp_wfn_rotations.h5`, and the restart tensors used by BSE.
4. **Excitons and bands**
   [`bse`](drivers/bse/index.md) solves the Bethe–Salpeter equation for $\bQ = 0$ excitons and optical absorption, and [`exciton-bands`](drivers/exciton-bands/index.md) computes finite-momentum exciton dispersion along a $\bQ$ path. [`htransform`](utilities/htransform.md) interpolates bands onto arbitrary fine $\bk$-grids and high-symmetry paths. The [`downfold`](utilities/downfold.md) routine optionally compresses static $V_\bq$ and $W_\bq(0)$ into a smaller BSE-window basis to reduce cost on large cells, but is not necessary.

</div>

## Drivers {: #drivers }

| Driver | Module | Computes | Pages |
|---|---|---|---|
| [`nscf`](drivers/nscf/index.md) | `psp.run_nscf` | Kohn–Sham bands from a QE SCF density, written as `WFN.h5` | [keywords](drivers/nscf/keywords.md) · [theory](drivers/nscf/theory.md) · [files](drivers/nscf/files.md) · [dependencies](drivers/nscf/dependencies.md) |
| [`gw`](drivers/gw/index.md) | `gw.gw_jax` | One-shot $G_0W_0$ and self-consistent QSGW quasiparticle energies | [keywords](drivers/gw/keywords.md) · [theory](drivers/gw/theory.md) · [files](drivers/gw/files.md) · [dependencies](drivers/gw/dependencies.md) |
| [`bse`](drivers/bse/index.md) | `bse.bse_jax` | Optical exciton energies, eigenvectors, and absorption spectra | [keywords](drivers/bse/keywords.md) · [theory](drivers/bse/theory.md) · [files](drivers/bse/files.md) · [dependencies](drivers/bse/dependencies.md) |
| [`exciton-bands`](drivers/exciton-bands/index.md) | `bse.exciton_bands` | Finite-momentum exciton dispersion $\Omega_S(\bQ)$ along a $\bQ$ path | [keywords](drivers/exciton-bands/keywords.md) · [theory](drivers/exciton-bands/theory.md) · [files](drivers/exciton-bands/files.md) · [dependencies](drivers/exciton-bands/dependencies.md) |

## Utilities {: #utilities }

| Utility | Module | Role |
|---|---|---|
| [`centroids`](utilities/centroids.md) | `centroid.kmeans_cli` | Selects $N_\mu$ orbit-closed ISDF points by weighted k-means and Coulomb refinement |
| [`kin-ion`](utilities/kin-ion.md) | `gw.kin_ion_io` | Builds $\langle m\bk|T + V^{\mathrm{ion}}|n\bk\rangle$ from `WFN.h5` and UPF pseudopotentials |
| [`dipole`](utilities/dipole.md) | `psp.get_dipole_mtxels` | Builds velocity matrix elements (`dipole.h5`) and QSGW Berry curvature (`parallel_transport.h5`) |
| [`htransform`](utilities/htransform.md) | `bandstructure.htransform` | Interpolates DFT or GW bands along a $\bk$-path or onto a fine $\bk$-grid |
| [`downfold`](utilities/downfold.md) | `gw.downfold_cli` | Compresses static $V_\bq$, $W_\bq(0)$, and `W0_lr` onto a compact BSE-window basis |
| [`berkeleygw-export`](drivers/berkeleygw-export.md) | `gw.epsmat_cli` · `bse.bsemat_cli` | Exports or imports BerkeleyGW `epsmat.h5`, `eps0mat.h5`, and `bsemat.h5` |

## Where to start {: #start }

- New to LORRAX: start with [Installation](using/installation.md), then walk through [Quickstart](using/quickstart.md) from `pw.x` to an absorption spectrum with one `lorrax.toml`.
- Following a worked example: [MoS₂ with spin–orbit coupling](tutorials/mos2-soc.md) runs a full relativistic GW, BSE, and exciton-band workflow alongside the 2026 BerkeleyGW workshop.
- Preparing a material: [Required DFT inputs](using/inputs-from-dft.md) explains what `WFN.h5` needs and which Quantum ESPRESSO settings to use.
- Coming from BerkeleyGW: [For BerkeleyGW users](using/berkeleygw-users.md) maps `epsilon.inp`, `sigma.inp`, `kernel.inp`, and `absorption.inp` keywords to `lorrax.toml`.
- Looking up physics or keywords: see [Physics overview](theory/physics.md), the Input keywords page of each driver, or [Environment variables](using/environment.md).
