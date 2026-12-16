---
driver: bse
page: files
---

# Files

`lorrax bse` (`bse.bse_jax`) Inputs and outputs of the BSE driver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="files"></div>

`lorrax bse` auto-reads `lorrax.in` and opens `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`) read-only—no `WFN_fi`, `WFNq_fi`, or `tmp/zeta.h5` required. Under `kgrid_fine`, H-transform interpolation runs in memory ([Theory](theory.md#grid-bands)) and may cache its IBZ nodal basis in `interp_basis_<N>.h5`.

## Inputs {: #inputs }

<span id="bundle"></span>

| File | Key | Producer | Role |
|---|---|---|---|
| `lorrax.in` | `-i` | User or `lorrax downfold` | Unified TOML deck; locates `tmp/`. |
| `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`) | — | `lorrax gw` or [`lorrax downfold`](../../utilities/downfold.md) | Read-only bundle holding ISDF wavefunctions, `enk_full`, $V_{\bq=0}$, static $W(0)$, $\bq\to 0$ heads, `W0_lr/`, and slab shells ([GW files](../gw/files.md#restart)). |
| `WFN.h5` | `[system] wfn_file` | `lorrax qe2wfn` / `pw2bgw` | Coarse wavefunctions (all valence + protecting conduction bands for H-transform), volume, and hash. |
| `interp_points.dat` | `[gw] interp_points_file` | `lorrax interp-points` / `downfold` | Auto-discovered ISDF points; hash-checked against the bundle. |
| `eqp1.dat` or `sigma_mnk.h5` | `[bse] eqp_corrections` | `lorrax gw` | Auto-discovered under `"auto"`: $G_0W_0$ `eqp1.dat` or QSGW `/qp_rotations` in `sigma_mnk.h5`. |
| `onebody.h5` (`/dipole`) | `[bse] dipoles` | `lorrax onebody` / GW | Auto-discovered velocity dipoles (`dipole.h5` also read) for oscillator strengths, spectra, and Haydock seeds. |

Relative deck paths resolve against the directory of `lorrax.in`; CLI paths resolve against the working directory.

## Outputs {: #outputs }

<div class="file-list" markdown>

`bse.out`
:   Rank-0 run report configured by `--report-file` ([below](#report)).

`eigenvalues.dat`
:   Exciton energies (eV) and oscillator strengths in BerkeleyGW format: unsuffixed for an explicit `polarization` (or without dipoles), or `_b1`/`_b2`/`_b3` for Cartesian axes. Triplets carry the `mg` header. Opt-in `eigenvalues*_noeh.dat` requires `[expert] write_noeh_transitions = true`.

`eigenvectors.h5`
:   Written when `write_eigenvectors != 0` via collective parallel HDF5 in BerkeleyGW 4.0 layout (`exciton_header`, `mf_header`, `kpts`, amplitudes $A^S_{cv\bk}$ or $X^S, Y^S$ with $v$ counted down from the VBM, and `exciton_data/dipoles`).

`absorption_eh.dat`, `absorption_noeh.dat`
:   BerkeleyGW four-column spectra ($\omega$, $\varepsilon_2$, $\varepsilon_1$, independent-particle $\varepsilon_2^0$) on an auto-sized or `omega_range_ev` grid (`_b1`/`_b2`/`_b3` when `polarization` is unset; prefix via `--out-prefix`). With `haydock = true`, Lanczos recursion builds the full-window spectrum directly ([Theory](theory.md#abs-haydock)).

</div>

## `bse.out` report {: #report }

Rank 0 logs compute resources, resolved settings, provenance checks, memory plan, stage timings, and live Davidson convergence. Its closing summary tabulates the lowest and brightest excitons, oscillator strengths, QP/DFT gap, binding energy, optical onset, bright–dark splitting, warnings, and written files.
