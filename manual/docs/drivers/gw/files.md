---
driver: gw
page: files
---

# Files

`lorrax gw` (`gw.gw_jax`) Canonical inputs, outputs, and cache layouts for the GW driver.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="files"></div>

Paths resolve relative to `<run>` (the `lorrax.in` directory), and `tmp/` always lives at `<run>/tmp`. On CFS or DVS filesystems, symlink `tmp` to a striped directory on `$PSCRATCH` so collective HDF5 writes pass preflight.

## Inputs {: #inputs }

| File | Key / Discovery | Role |
|---|---|---|
| `lorrax.in` | `-i` (auto-discovered) | Unified TOML input deck shared across drivers. |
| `WFN.h5` | `[system] wfn_file` | Coarse BerkeleyGW wavefunction from [`lorrax qe2wfn`](../../utilities/qe2wfn.md), `pw2bgw`, or [`lorrax nscf`](../nscf/index.md); its SHA-256 authenticates caches. |
| `data-file-schema.xml` | sibling of `WFN.h5` | QE XML (copied by `lorrax qe2wfn`) authenticating symmetry, TRS, SOC, pseudopotentials, and DFT+U. |
| `interp_points.dat` | `[gw] interp_points_file` (auto) | $N_\mu$ orbit-closed ISDF points from [`lorrax interp-points`](../../utilities/centroids.md) or `do_preprocessing` (`interp_points_current.dat` for 4c). |
| `onebody.h5` | `[gw] onebody_file` (auto) | Single-pass container from [`lorrax onebody`](../../utilities/kin-ion.md) or `do_preprocessing` holding `/kin_ion`, `/dipole`, `/parallel_transport`, and optional `/hall`. |

On restarts or QSGW seeds, `lorrax gw` also reads `tmp/interactions.h5`, `tmp/screening/`, `tmp/sc_seed/`, or an earlier `sigma_mnk.h5` (`/qp_rotations`).

## Outputs {: #outputs }

Text outputs sit on the irreducible `WFN.h5` $\bk$-wedge.

| File | When written | Contents |
|---|---|---|
| <span id="report"></span>`gw.out` | always | 92-column rank-0 report (mirrored to stdout): resources, non-default flags, upfront `PREPROCESSING`/`RESTART CHECKLIST`, `BAND WINDOWS`, `MEMORY PLAN` (device/host peaks and minimum $P$), stage milestones, gaps/shifts, and timings. |
| <span id="eqp"></span>`eqp0.dat`, `eqp1.dat` | always | BerkeleyGW-format `(3f13.9,i8)`/`(2i8,2f15.9)` QP energies with `#` footer provenance: unlinearized vs $Z$-linearized one-shot values, or identical converged eigenvalues in QSGW. |
| <span id="sigma-diag"></span>`sigma_diag.dat` | always | Per-$\bk$ band diagnostics in eV (`sigX`, `sigC`, `sigXC`, `VH`, `Eo`, unclipped `Z`), plus `*_raw` columns under band extrapolation and `sigCC`/`sigCT`/`sigTT` on 4c. |
| <span id="sigma-mnk"></span>`sigma_mnk.h5` | always | Star-wedge on-shell self-energy (`sigma_total_kij_ev`, `sigma_c_kij_ev`, `sigma_sx_kij_ev`, `hartree_kij_ev`, exact `sigma_c_onshell_dsigma_kn`) and **embedded `/qp_rotations`** (`U_mnk`, `E_qp_nk_rydberg`, `band_range`, WFN SHA-256). Match $\bk$-rows via `kpoints_stored_crys`, never by index. |
| `tmp/interactions.h5` | always | Reusable ISDF bundle ([below](#restart)). |
| `tmp/screening/` | `"tangential"` | Shared-pole `model.h5` ($\sqrt{2\Omega_{j\bq}}b_{j\bq}$, $\Omega_{j\bq}^2$, `K`), verification receipts, and optional `<label>_poles.h5` (`write_poles = true`). |
| `tmp/sc_seed/` | `"qsgw"` | Continuation `sigma_mnk.h5` (`/qp_rotations`) and Anderson `sc_checkpoint.h5` (with per-map `eqp0_iter<NNNN>.dat` and `dipole_qsgw.h5` in `<run>`). |
| `tmp/zeta.h5` | `[gw] write_zeta = true` | Optional reciprocal-space $\zeta_{\bq\mu}(\bG)$ vectors; **off by default** ([below](#zeta)). |
| <span id="wfn-qp"></span>`WFN_qp.h5` | `[gw] write_wfn = true` | Optional rotated BerkeleyGW wavefunction (active bands rotated by $U_\bk$, eigenvalues updated to $E^{\mathrm{QP}}$; also producible offline via `lorrax rotate-wfn`). |

## Caches {: #restart }

**`tmp/interactions.h5`** stores `psi_parent_y`, `V_qmunu` (plus optional `V_qmunu_scr` when `screened_coulomb_cutoff` is set), static `W0_qmunu`, head scalars, long-range `W0_lr/` and `W0_lr_bare/`, embedded 2D-slab low-$\bG$ shells `zeta_vq_lr`, and full provenance. This bundle alone drives GW restarts, `lorrax downfold`, `lorrax bse` (including `kgrid_fine`), and `lorrax exciton-bands`.

<span id="zeta"></span>**`tmp/zeta.h5`** stores $\zeta_{\bq\mu}(\bG)$ and is **skipped by default** (`write_zeta = false`), saving ~0.4–5 TB on large grids. Enable it only for BerkeleyGW exports (`lorrax epsmat`, `lorrax bsemat`), or backfill afterward without recomputing $\chi^0$ via `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"`.
