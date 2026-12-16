# LORRAX

`LORRAX` The Low-scaling Real-space Real-Axis eXcited-state module in BerkeleyGW.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="deps"></div>

LORRAX computes quasiparticle energies $E^{\mathrm{QP}}_{n\bk}$ in the GW approximation and neutral excitations from the Bethe–Salpeter equation, starting from a Quantum ESPRESSO calculation in BerkeleyGW's `WFN.h5` format. Every two-particle object is compressed by interpolative separable density fitting (ISDF) onto $N_\mu$ real-space points $\br_\mu$, and $\Sigma$ is evaluated on the real frequency axis from real-time Green's functions. One `lorrax.in` file (TOML syntax; `lorrax.toml` is also accepted as an alias) drives the entire workflow via the unified `lorrax <subcommand>` CLI, running through JAX with one MPI process per GPU or CPU device.
{: .lead }

## Workflow {: #chain }

<div class="stages" markdown>

1. **Quantum ESPRESSO**
   Quantum ESPRESSO `pw.x` SCF and NSCF calculations, converted directly to `WFN.h5` (and `data-file-schema.xml`) with [`lorrax qe2wfn`](utilities/qe2wfn.md)—or via `pw2bgw.x` + `wfn2hdf.x`, or generated directly with the [`nscf`](drivers/nscf/index.md) driver for PBE insulators.
2. **GW preprocessing**
   Run automatically inside `lorrax gw` via `[gw] restart = "do_preprocessing"`, or explicitly from the same `lorrax.in`: [`lorrax interp-points`](utilities/centroids.md) selects orbit-closed ISDF interpolation points $\br_\mu$ (`interp_points.dat`) by weighted k-means and off-grid Coulomb refinement, and [`lorrax onebody`](utilities/kin-ion.md) writes `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`, and optional `/hall`) in a single pass. Standalone `lorrax kin-ion` and `lorrax dipole` wrappers remain supported.
3. **GW**
   [`lorrax gw`](drivers/gw/index.md) builds $V_\bq$ and $W_\bq(z)$ in the ISDF basis, evaluates self-energy matrix elements $\Sigma^{xc}(\omega)$ and quasiparticle energies (one-shot $G_0W_0$, self-consistent QSGW, and BSE-ladder vertex corrections `screening = "bse_ladder"`), and writes `gw.out`, `eqp0.dat`, `eqp1.dat`, `sigma_diag.dat`, `sigma_mnk.h5` (with embedded `/qp_rotations`), and `tmp/interactions.h5`. By default `[gw] write_zeta = false` skips `tmp/zeta.h5`.
4. **Excitons and bands**
   [`lorrax bse`](drivers/bse/index.md) solves the Bethe–Salpeter equation for $\bQ = 0$ excitons and optical absorption, [`lorrax exciton-bands`](drivers/exciton-bands/index.md) computes finite-momentum exciton dispersion along a $\bQ$ path, [`lorrax bands`](utilities/htransform.md) interpolates quasiparticle bands onto fine $\bk$-grids and high-symmetry paths (caching `interp_basis_<N>.h5`), and [`lorrax downfold`](utilities/downfold.md) optionally compresses static $V_\bq$ and $W_\bq(0)$ onto a compact BSE-window basis on large supercells. All four run directly from `tmp/interactions.h5` without needing `tmp/zeta.h5`.

</div>

## Drivers {: #drivers }

| Driver | Command (`python -m`) | Computes | Pages |
|---|---|---|---|
| [`nscf`](drivers/nscf/index.md) | `psp.run_nscf` | Kohn–Sham bands from a QE SCF density, written as `WFN.h5` | [keywords](drivers/nscf/keywords.md) · [theory](drivers/nscf/theory.md) · [files](drivers/nscf/files.md) · [dependencies](drivers/nscf/dependencies.md) |
| [`gw`](drivers/gw/index.md) | `lorrax gw` (`gw.gw_jax`) | One-shot $G_0W_0$, self-consistent QSGW, and $W_{\mathrm{BSE}}$ (QSGW-hat) quasiparticle energies | [keywords](drivers/gw/keywords.md) · [theory](drivers/gw/theory.md) · [files](drivers/gw/files.md) · [dependencies](drivers/gw/dependencies.md) |
| [`bse`](drivers/bse/index.md) | `lorrax bse` (`bse.bse_jax`) | Optical exciton energies, eigenvectors, and absorption spectra | [keywords](drivers/bse/keywords.md) · [theory](drivers/bse/theory.md) · [files](drivers/bse/files.md) · [dependencies](drivers/bse/dependencies.md) |
| [`exciton-bands`](drivers/exciton-bands/index.md) | `lorrax exciton-bands` (`bse.exciton_bands`) | Finite-momentum exciton dispersion $\Omega_S(\bQ)$ along a $\bQ$ path | [keywords](drivers/exciton-bands/keywords.md) · [theory](drivers/exciton-bands/theory.md) · [files](drivers/exciton-bands/files.md) · [dependencies](drivers/exciton-bands/dependencies.md) |

## Utilities {: #utilities }

| Utility | Command (`python -m`) | Role |
|---|---|---|
| [`qe2wfn`](utilities/qe2wfn.md) | `lorrax qe2wfn` (`file_io.qe2wfn`) | Converts Quantum ESPRESSO `prefix.save` directly to `WFN.h5` and `data-file-schema.xml` |
| [`interp-points`](utilities/centroids.md) | `lorrax interp-points` (`centroid.kmeans_cli`) | Selects $N_\mu$ orbit-closed ISDF interpolation points (`interp_points.dat`) by weighted k-means and Coulomb refinement |
| [`onebody` / `kin-ion`](utilities/kin-ion.md) | `lorrax onebody` (`psp.get_onebody_mtxels`) · `lorrax kin-ion` (`gw.kin_ion_io`) | Builds `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`, optional `/hall`) in a single pass |
| [`dipole`](utilities/dipole.md) | `lorrax dipole` (`psp.get_dipole_mtxels`) | Standalone wrapper for velocity matrix elements and QSGW Berry curvature links |
| [`bands` (`htransform`)](utilities/htransform.md) | `lorrax bands` (`bandstructure.htransform`) | Interpolates DFT or GW bands along `[bands] kpath` or onto `kgrid_fine`, caching `interp_basis_<N>.h5` |
| [`downfold`](utilities/downfold.md) | `lorrax downfold` (`gw.downfold_cli`) | Compresses static $V_\bq$, $W_\bq(0)$, `W0_lr`, and `zeta_vq_lr` onto a compact BSE-window basis |
| [`berkeleygw-export`](drivers/berkeleygw-export.md) | `lorrax epsmat` · `lorrax bsemat` (`gw.epsmat_cli` · `bse.bsemat_cli`) | Exports or imports BerkeleyGW `epsmat.h5`, `eps0mat.h5`, and `bsemat.h5` |

Installing LORRAX provides the unified `lorrax <subcommand>` dispatcher (`qe2wfn`, `interp-points`, `onebody`, `gw`, `downfold`, `bse`, `bands`, `exciton-bands`, `kin-ion`, `dipole`, `epsmat`, `bsemat`, `rotate-wfn`, `tdgw`, `chain`, `doctor`, and `migrate`, auto-discovering `-i lorrax.in` in the working directory), alongside legacy `lorrax-*` console scripts and `python -m <module>` entry points.

## Where to start {: #start }

- New to LORRAX: start with [Installation](using/installation.md), then walk through [Quickstart](using/quickstart.md) from `pw.x` to an absorption spectrum with one `lorrax.in`.
- Following a worked example: [MoS₂ with spin–orbit coupling](tutorials/mos2-soc.md) runs a full relativistic GW, BSE, and exciton-band workflow alongside the 2026 BerkeleyGW workshop.
- Preparing a material: [Required DFT inputs](using/inputs-from-dft.md) explains what `WFN.h5` needs and which Quantum ESPRESSO settings to use.
- Coming from BerkeleyGW: [For BerkeleyGW users](using/berkeleygw-users.md) maps `epsilon.inp`, `sigma.inp`, `kernel.inp`, and `absorption.inp` keywords to `lorrax.in`.
- Looking up physics or keywords: see [Physics overview](theory/physics.md), the Input keywords page of each driver, or [Environment variables](using/environment.md).
