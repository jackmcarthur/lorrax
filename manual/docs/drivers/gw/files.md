---
driver: gw
page: files
---

# Files

`lorrax gw` Canonical inputs, outputs, and cache layouts for the GW driver.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="files"></div>

Paths resolve relative to `<run>` (the `lorrax.in` directory), and `tmp/` always lives at `<run>/tmp`. On CFS or DVS filesystems, symlink `tmp` to a striped directory on `$PSCRATCH` so collective HDF5 writes pass preflight.

## Inputs {: #inputs }

| File | Key / Discovery | Role |
|---|---|---|
| `lorrax.in` | `-i` (auto-discovered) | Unified TOML input deck shared across drivers. |
| `WFN.h5` | `[system] wfn_file` | Coarse BerkeleyGW wavefunction from [`lorrax qe2wfn`](../../utilities/qe2wfn.md) or `pw2bgw`; its SHA-256 authenticates caches. |
| `data-file-schema.xml` | sibling of `WFN.h5` | QE XML (copied by `lorrax qe2wfn`) authenticating symmetry, TRS, SOC, pseudopotentials, and DFT+$U$. |
| `interp_points.dat` | `[gw] interp_points_file` (auto) | $N_\mu$ orbit-closed ISDF points from [`lorrax interp-points`](../../utilities/centroids.md) or `do_preprocessing` (`interp_points_current.dat` for 4c). |
| `onebody.h5` | `[gw] onebody_file` (auto) | Single-pass operator container from [`lorrax onebody`](../../utilities/onebody.md) or `do_preprocessing` holding `/kin_ion`, `/dipole`, `/parallel_transport`, and optional `/hall`. |

On restarts or QSGW seeds, `lorrax gw` also reads `tmp/interactions.h5`, `tmp/screening/`, `tmp/sc_seed/`, or a prior `sigma_mnk.h5` (`/qp_rotations`).

## Outputs {: #outputs }

### User outputs (what you plot or parse)

Text outputs are written on the irreducible `WFN.h5` $\bk$-wedge.

| File | When written | Contents & format | Consumed by |
|---|---|---|---|
| <span id="report"></span>`gw.out` | always | 92-column rank-0 report (mirrored to stdout): compute resources, non-default flags, upfront `PREPROCESSING` / `RESTART CHECKLIST`, `BAND WINDOWS`, `MEMORY PLAN` (device/host peaks and minimum $P$), stage milestones, gaps/shifts, and timings. | User diagnostics |
| <span id="eqp"></span>`eqp0.dat`, `eqp1.dat` | always | Exact BerkeleyGW fixed-width ASCII on the IBZ wedge: per-$\bk$ header `kx ky kz (nspin*nb)` (`(3f13.9,i8)`), body rows `ispin iband E_DFT_eV E_QP_eV` (`(2i8,2f15.9)`, 1-based band, raw eV), and a trailing `#` provenance footer after all $\bk$-blocks so BerkeleyGW `eqpcor.f90` stops cleanly before comments. One-shot $G_0W_0$ writes diagonal unlinearized $E^{\mathrm{QP}}_0$ (`eqp0.dat`) and exact-derivative $Z$-linearized $E^{\mathrm{QP}}_1$ (`eqp1.dat`; identical in static COHSEX where $Z = 1$). QSGW writes the identical converged Hermitian eigenvalues to both files. | [`lorrax bands`](../../utilities/bands.md), [`lorrax bse`](../bse/index.md), [`lorrax exciton-bands`](../exciton-bands/index.md), BerkeleyGW `inteqp.x` / `absorption.x` |
| <span id="sigma-diag"></span>`sigma_diag.dat` | always | Per-`k-point` blocks (`# kcrys` headers) of `key=value` rows (`n=<0-based> sigX=... sigC=... sigXC=... VH=... Eo=... Z=...` in eV, with unclipped $Z$) plus `# star_spread_ev*` symmetry diagnostics—**not** `np.loadtxt`-clean. Labels switch to `sigSX`/`sigCOH`/`sigTOT` in static COHSEX, `Hdir` plus `sigCC`/`sigTT`/`sigCT` in 4c Dirac runs, QSGW omits `sigC`/`sigXC` (no DFT-basis $\Sigma_c(E_{\mathrm{DFT}})$), and band extrapolation appends `sigC_raw`, `eqp0_raw`, `eqp1_raw`. | Band-by-band $\Sigma$ inspection and convergence checks |
| <span id="sigma-mnk"></span>`sigma_mnk.h5` | always | Star-wedge on-shell self-energy matrices and embedded `/qp_rotations` ([schema below](#sigma-mnk-schema)). Match $\bk$-rows via `kpoints_stored_crys`, never by `WFN.h5` index. | QSGW [`lorrax bands`](../../utilities/bands.md), [`lorrax bse`](../bse/index.md), `lorrax rotate-wfn`, QSGW seeding, user matrix analysis |
| `dipole_qsgw.h5` | `"qsgw"` | QP-rotated velocity matrix $U^\dagger \hat{\mathbf{v}} U$ and QP band energies in `dipole.h5` layout, bound to `WFN_qp.h5` provenance when written. | QSGW [`lorrax bse`](../bse/index.md) optical absorption and `lorrax bands --color orbital` |

#### `sigma_mnk.h5` layout {: #sigma-mnk-schema }

| Dataset / group | Shape & dtype | Units & meaning |
|---|---|---|
| `sigma_total_kij_ev`, `sigma_c_kij_ev` | `(2, nk_star, nb, nb)` `complex128` | eV; axis 0 (`pair_slots`) stores `[0]` $= \Sigma_{mn}(E_m)$ and `[1]` $= \Sigma_{mn}(E_n)$. |
| `sigma_sx_kij_ev`, `hartree_kij_ev` | `(nk_star, nb, nb)` `complex128` | eV; bare/screened exchange and direct Hartree matrix elements (4c runs also write `hartree_scalar_kij_ev` and `hartree_transverse_kij_ev`). |
| `sigma_c_onshell_dsigma_kn` | `(nk_star, nb)` `complex128` | Dimensionless exact on-shell derivative $d\Sigma_c/d\omega$. |
| `kpoints_stored_crys` | `(nk_star, 3)` `float64` | Fractional crystal coordinates of the retained star-wedge $\bk$-rows. |
| `/qp_rotations` | `U_mnk` `(nk_rot, nb, nb)` `complex128`, `E_qp_nk_rydberg` `(nk_rot, nb)` `float64`, `band_range` `(2,)` `int32` | Unitary rotation $U_{mn\bk} = \langle m^{\mathrm{DFT}}_\bk \vert n^{\mathrm{QP}}_\bk \rangle$, QP eigenvalues (Ry), active band window, and `WFN.h5` SHA-256; read automatically by QSGW `lorrax bands`, `lorrax bse`, and `lorrax rotate-wfn`. |
| `sigma_xc_qsgw_kij_ev`, `qp_static_cohsex_ev`, `qp_omega0_ev` | `(nk_star, nb, nb)` / `(nk_star, nb)` | eV; appended only when `[gw] write_qsgw_datasets = true` (the ladder datasets are written when their channels exist in the run mode and layout). |

## Internal caches and restart files {: #restart }

These binary files are managed automatically by LORRAX—do not open or edit them manually.

| File | When written | Role & downstream readers |
|---|---|---|
| `tmp/interactions.h5` | always | Reusable ISDF interaction bundle holding compressed wavefunctions, bare $V_\bq$, static screened $W_\bq(0)$, $\bq \to 0$ head/wing data, long-range screening channels, and provenance. Alone drives GW restarts, [`lorrax downfold`](../../utilities/downfold.md), [`lorrax bse`](../bse/index.md) (coarse and `kgrid_fine`), and [`lorrax exciton-bands`](../exciton-bands/index.md). |
| `tmp/screening/model.h5` | `"tangential"` | Shared-pole tangential screening model, verification receipts, and optional `<label>_poles.h5` (`write_poles = true`) inside `tmp/screening/`; reused automatically on tangential GW restarts. |
| `tmp/sc_seed/` | `"qsgw"` | QSGW continuation state (`sigma_mnk.h5` `/qp_rotations` and Anderson `sc_checkpoint.h5`); per-iteration `eqp0_iter<NNNN>.dat` diagnostic snapshots also land in `<run>`. |
| <span id="zeta"></span>`tmp/zeta.h5` | `[gw] write_zeta = true` | Optional reciprocal-space fitting vectors $\zeta_{\bq\mu}(\bG)$, **skipped by default** (`write_zeta = false`) to save ~0.4–5 TB on large grids. Required only for BerkeleyGW exports ([`lorrax epsmat` / `lorrax bsemat`](../berkeleygw-export.md)), and backfillable afterward without recomputing $\chi^0$ via `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"` (does $\Sigma^x$ only, very fast). |
| <span id="wfn-qp"></span>`WFN_qp.h5` | `[gw] write_wfn = true` | Optional rotated BerkeleyGW wavefunction (active bands rotated by $U_\bk$, eigenvalues updated to $E^{\mathrm{QP}}$; also producible offline via `lorrax rotate-wfn`). Consumed by BerkeleyGW tools and [`lorrax exciton-bands`](../exciton-bands/index.md) on QSGW states. |

**Automatic cache invalidation.** Under `restart = "auto"` or `"do_preprocessing"`, startup fingerprints every cached artifact against the active inputs and rebuilds stale stages automatically whenever `WFN.h5`, `interp_points.dat`, `coulomb_truncation`, `number_bands`, or `screened_coulomb_cutoff` changes. Valid upstream caches remain untouched; set `restart = false` only to force a full rebuild from scratch.

??? note "Internal HDF5 layout (`tmp/interactions.h5` and `tmp/screening/model.h5`)"
    - `tmp/interactions.h5`: `psi_parent_y`, `enk_full`, `V_qmunu` (plus `V_qmunu_scr` when `screened_coulomb_cutoff` is set), static `W0_qmunu`, $\bq \to 0$ head scalars/wings, long-range `W0_lr/` and `W0_lr_bare/`, embedded 2D-slab low-$\bG$ shells `zeta_vq_lr`, and provenance attributes.
    - `tmp/screening/model.h5`: shared-pole model tensors $\sqrt{2\Omega_{j\bq}}\,b_{j\bq}$, $\Omega_{j\bq}^2$, and `K`.
