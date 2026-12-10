---
driver: bse
page: files
---

# Files

`bse.bse_jax` Input and output file formats for the BSE driver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="files"></div>

## Inputs {: #inputs }

Relative deck paths resolve against the directory of `-i`; CLI paths resolve against the current working directory. Under `kgrid_fine`, H-transform runs in memory and reads no external interpolation files.

| File | Key | Producer | Role |
|---|---|---|---|
| `lorrax.toml` (or `bse.in`) | `-i` | user or downfold | Input deck; its directory locates the restart bundle. |
| `tmp/isdf_tensors_<N_mu>.h5` | — | gw or downfold | Unique restart bundle (in `tmp/` or deck dir). Read-only. |
| `WFN.h5` (or `WFN_qp.h5`) | `wfn_file` | nscf / pw2bgw / QSGW | Occupied count, cell volume, bundle validation, and H-transform input under `kgrid_fine`. |
| `centroids_frac_<N>.txt` | `centroids_file` | centroids or downfold | Auto-discovered if unique; hash checked against bundle. Downfolded bundles use `tmp/centroids_frac_<N_S>_downfold.txt`. |
| `eqp1.dat` or `qp_wfn_rotations.h5` | `eqp_corrections` | gw | Auto-discovered when `eqp_corrections = "auto"`. Diagonal QP energies (IBZ or full BZ) or QSGW basis rotations. |
| `dipole.h5` (or `dipole_qsgw.h5`) | `dipole_file` | dipole or QSGW | Auto-discovered if `dipole.h5` exists; provides dipoles, spectra, Haydock seed, and fallback $S$ tensor. `dipole_qsgw.h5` pairs only with `WFN_qp.h5`. |
| `zeta_q.h5` | — | gw or downfold | Needed only for an in-memory $W(0)$ rebuild or `head_minibz_average = true` under `kgrid_fine`. |

## Restart bundle datasets {: #bundle }

Current bundles use format version 3 (single-orientation `psi_parent_y` without `psi_parent_y_mun`; version 2 files remain readable). Full GW schema is on [GW files](../gw/files.md#restart). `bse.bse_jax` reads:

- **Commit & geometry:** `lorrax_io_committed`, `kgrid`, `n_rmu_logical`, `band_window*`, `zeta_fit_windows`, `qp_state_source_provenance`, `@centroids_charge_md5`.
- **Wavefunctions & energies:** `psi_parent_y` and `psi_parent_k_rows` (window slice only, unfolded to full BZ on load), `enk_full`.
- **Interactions & heads:** `V_qmunu` ($\bq = 0$ tile), `W0_qmunu` (or `W0_ladder_qmunu` / `whead_ladder` when `bse_screening_diagrams = "w_bse"`), native wedge tables (`V_qmunu__qirr/`, `W0_qmunu__qirr/`), `G0_mu_nu`, `vhead`, `whead`, `S_cart_head`.
- **Fine-grid & downfold metadata:** `W0_lr/` (long-range channels from GW or transported by [`gw.downfold_cli`](../../utilities/downfold.md#bundle)) and `downfold_provenance/`.

## Outputs {: #outputs }

<div class="file-list" markdown>

`bse.out`
:   Run report (`--report-file`), written by rank 0 ([layout below](#report)).

`eigenvalues*.dat`
:   Exciton energies (eV) and oscillator strengths in BerkeleyGW format: `eigenvalues.dat` (single polarization or no dipoles) or `eigenvalues_b{1,2,3}.dat` (Cartesian $x, y, z$). Triplets use BerkeleyGW's `mg` header.

`eigenvalues*_noeh.dat`
:   With dipoles: independent-particle transitions (`ik ic iv is`, $E_c$, $E_v$, $E_c - E_v$ in eV, $|d|^2$, dipole components) in BerkeleyGW `absorption.x` format.

`<prefix>*_eh.dat`, `<prefix>*_noeh.dat`
:   With dipoles (default `--out-prefix absorption`): BerkeleyGW four-header `4f16.9` tables ($\omega$, $\varepsilon_2$, $\varepsilon_1$, DOS) from the computed roots and without e–h interaction.

`eigenvectors.h5`
:   With `write_eigenvectors != 0`: BerkeleyGW 4.0 layout (`exciton_header`, `mf_header`, `kpts`, amplitudes $(N_Q, N, N_k, n_c, n_v, n_s, 2)$ with $v$ counted down from VBM, plus LORRAX `exciton_data/dipoles` when dipoles are loaded). Written **collectively in parallel PHDF5** across all ranks (each rank writes its local `(nc_loc, nv_loc)` hyperslab directly; serial rank-0 fallback only if PHDF5 is unavailable).

`<prefix>_haydock.h5`, `<prefix>_haydock*_eh.dat`
:   With `haydock = true`: full-window Haydock spectrum and continued-fraction coefficients. With `--out-prefix P`, files are `P_haydock.h5` and `P_haydock*_eh.dat` (not `P.h5`).

</div>

The restart bundle is never modified and no cache files are written. BerkeleyGW text/HDF5 specs are documented in the [BerkeleyGW 4.0 manual](https://manual.berkeleygw.org/4.0/absorption-overview/).

## bse.out report {: #report }

Plain-text 92-column report with sections in order:

1. **Header & setup:** banner (`LORRAX bse · Bethe-Salpeter eigensolve`), `RESOURCES`, `INPUT FLAGS`, compact `METHOD` (calculation, H-transform interpolation, solver, energies, optics, band window, fine $\bk$-grid, eigenvalue count), `INPUT FILES` (upfront preflight check directly before `WAVEFUNCTIONS`), `WAVEFUNCTIONS (WFN.h5)` (including inline symmetry count), and `MEMORY PLAN`.
2. **Numbered stages:** `[1/3]` reading inputs and assembling the BSE matvec (with compact H-transform card and single-line `W densify (srlr)` summary under `kgrid_fine`), `[2/3]` Davidson iterative diagonalization (framed progress bar showing iteration and converged root count), `[3/3]` absorption and post-processing (plus `[4/4]` Haydock absorption when `haydock = true`).
3. **Summary:** `RESULTS` (top 6 states `S001..S006` — full list in `eigenvalues*.dat` — plus brightest 5 if a top-5 bright root lies beyond `S006`, $|D_\alpha|^2/N_k$ table, optional circular helicity table, QP/DFT gap, S1 binding energy, optical onset, and bright–dark split), 4-column `TIMING` table with device/host memory peaks, `WARNINGS`, and `OUTPUT FILES AND INPUTS`.

## absorption_haydock.h5 {: #haydock-h5 }

Written when `haydock = true` as `absorption_haydock.h5` (or `<out_prefix>_haydock.h5`).

| Dataset / Attribute | Shape / Type | Contents |
|---|---|---|
| `@route`, `@V_cell_bohr3`, `@N_k`, `@eta_eV`, `@n_spin`, `@n_spinor`, `@n_iter` | scalars / str | `"haydock"`, cell volume, BSE $N_k$, broadening $\eta$, spin counts, step count. |
| `@polarizations`, `@polarization_vectors`, `@dipole_*` | str / float | Column labels, Cartesian directions, and (under `kgrid_fine`) dipole interpolation provenance. |
| `omega_eV` | `(n_omega,)` float64 | Frequency grid (eV). |
| `eps2`, `eps1`, `jdos` | `(n_omega, n_pol)` float64 | Columns 2–4 of the `.dat` files (`jdos` is independent-particle $\varepsilon_2^0$; `eps1 = 1` if `no_eps1`). |
| `haydock_alphas`, `haydock_betas`, `haydock_norms` | `(n_pol, n_iter)` / `(n_pol,)` | Lanczos $a_n, b_n$ (Ry) and seed norms $\|d^\alpha\|$ (bohr); reuse to re-evaluate $\varepsilon_2(\omega)$ at any $\eta$ without re-running the matvec ([Theory §5.3](theory.md#abs-haydock)). |
