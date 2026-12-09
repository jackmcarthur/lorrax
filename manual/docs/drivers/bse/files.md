---
driver: bse
page: files
---

# Files

`bse.bse_jax` Formats of the files the BSE driver reads and writes.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="files"></div>

## Inputs {: #inputs }

Relative `wfn_file` and `centroids_file` resolve against the input file's directory. Paths given on the command line resolve against the working directory.

| File | Input key | Produced by | Note |
|---|---|---|---|
| input file | `-i` | user | The GW input file. Its directory locates the ISDF tensor file. |
| `isdf_tensors_<N_mu>.h5` | — | gw | The GW run's ISDF tensor file. Exactly one, beside the input file or in its `tmp/`. Read, never written. |
| `WFN.h5` | `wfn_file` | nscf, or DFT + pw2bgw | Occupied count, cell volume and the check of the ISDF tensor file. Under `kgrid_fine`, the band interpolation. `WFN_qp.h5` from a QSGW run is accepted. |
| `centroids_frac_<N>.txt` | `centroids_file` | centroids | Its content hash is checked against the ISDF tensor file. Under `kgrid_fine`, the interpolation points. For a downfolded file, the self-contained $N_{\mu_S}$-row child table (`centroids_frac_<N_σ>_downfold.txt`, auto-staged into `bse.in`, or recorded in `downfold_provenance`), with legacy parent-table + `keep_idx` fallback for older CUR bundles. Rows on the FFT grid or on the centroid lattice its header names (a refined table). |
| `eqp1.dat` | `eqp_corrections` | gw | Diagonal QP energies, on the irreducible wedge (unfolded on load) or on the full zone. Format: [GW files](../gw/files.md#eqp). |
| `dipole.h5` | `dipole_file` | dipole | Velocity matrix elements and `band_energies`. They give the per-state dipoles, `eigenvalues*_noeh.dat`, `absorption_eh.dat`, `absorption_noeh.dat` and the Haydock seed (TDA). |
| `dipole_qsgw.h5` | `dipole_file` | gw (QSGW) | Same layout, stamped `basis = qp`. It pairs only with `WFN_qp.h5`. |
| `dipole.h5` beside the input file | — | dipole | The head tensor $S$, when the ISDF tensor file has no `S_cart_head`: under `kgrid_fine` and in a $W(0)$ rebuild. |
| `zeta_q.h5` beside the ISDF tensor file | — | gw | Only for a $W(0)$ rebuild and for `head_minibz_average = true` under `kgrid_fine`. |
| `eps0mat.h5` beside the input file | — | BerkeleyGW `epsilon.x` | Only for a $W(0)$ rebuild with `wcoul0_source = epshead`. |

No file from the [htransform](../../utilities/htransform.md) utility is read. Under `kgrid_fine` the band interpolation runs inside the driver ([Theory §1.3](theory.md#grid-bands)).

## What is read from the ISDF tensor file {: #bundle }

The full schema is on the [GW Files](../gw/files.md#restart) page. The BSE reads these names from it:

| Dataset | Read for |
|---|---|
| `lorrax_io_committed` | Write-commit flag. A file that is not committed stops the run. |
| `psi_parent_y`, `psi_parent_y_mun`, `psi_parent_k_rows`, `band_window`, `band_window_schema`, `enk_full`, `kgrid` | Must all be present: the current raw-parent format. |
| `enk_full` | $E_{n\bk}$ in Ry on the full coarse grid, shape $(N_k, N_b)$. |
| `kgrid` | The coarse grid $(N_x, N_y, N_z)$. |
| `psi_parent_y` | $\psi_{n\bk}(\br_\mu)$ on the parent k rows, $(k_{\mathrm{parent}}, N_b, n_{\mathrm{spinor}}, N_\mu)$. Only the window bands are read and unfolded to the full grid. |
| `psi_parent_k_rows` | Parent rows, checked against the WFN's wedge. |
| `band_window`, `band_window_split`, `band_window_carrier`, `n_rmu_logical` | Check against the input file's band keys and $N_\mu$. |
| `zeta_fit_windows` | The ζ-fit legs that must hold the BSE window. Older files fall back on `band_window`. |
| `V_qmunu` (`V_ready`) | The $V_{\bq=0}(\mu,\nu)$ tile only. |
| `W0_qmunu` (`W0_ready`) | $W_\bq(\mu,\nu;0)$, unfolded from its q parents to the full grid on load. Absent or not ready: rebuilt in memory. After a GW run with `screening_diagrams = w_bse` it is the RPA $W(0)$, not the ladder $W$. The log line `W0 provenance:` names the $W$ that was read. With `bse_screening_diagrams = w_bse` the direct term reads `W0_ladder_qmunu` and `whead_ladder` instead. |
| `G0_mu_nu`, `vhead`, `whead` | Head vector $g_0(\mu)$ and the head scalars, Ry·bohr³. |
| `S_cart_head` | Head tensor $S$, under `kgrid_fine`. |
| `W0_lr/` | Long-range channels, under `w_head_densify = srlr`. |
| `qp_state_source_provenance` | Fingerprint of the WFN the file's ψ and $E$ came from. |
| `downfold_provenance/` | Child centroid table (`centroids_file`), parent metadata, ranks, and (for `mode = cur`) kept rows of a downfolded file. |
| `@centroids_charge_md5` | Centroid content hash. |

## Outputs {: #outputs }

<div class="file-list" markdown>

`bse.out`
:   The run report (`--report-file`). [Sections below](#report).

`eigenvalues.dat`, `eigenvalues_b1.dat` … `eigenvalues_b3.dat`
:   Every root, in BerkeleyGW's format. `eigenvalues.dat` is written for one polarization (`polarization` set, or no `dipole_file`) and `eigenvalues_b1.dat` … `_b3.dat` for the three Cartesian axes. A triplet run writes the same files and rows, with BerkeleyGW's ` mg ` in the column header.

`eigenvalues_noeh.dat`, `eigenvalues_b1_noeh.dat` … `eigenvalues_b3_noeh.dat`
:   With `dipole_file` (TDA or `full_bse`): the window's non-interacting transitions, as BerkeleyGW's `absorption.x` writes them, named per polarization as the eigenvalue files. Four header lines give `neig`, the supercell volume $N_k\Omega_{\mathrm{cell}}$, `nspin, nspinor, nkpt, ncb, nvb` and the column labels. Each row is one transition, in the order $\bk$, $c$, $v$, and holds `ik ic iv is`, then $E_c$, $E_v$ and $E_c - E_v$ in eV, $|d|^2$, and the real and imaginary parts of the window dipole along the polarization. The valence index counts down from the VBM, the energies are the quasiparticle energies wherever they are corrected, and `is` is 1.

`absorption_eh.dat`, `absorption_noeh.dat` (or `absorption_b1_eh.dat` … `_b3_noeh.dat`)
:   With `dipole_file` (TDA or `full_bse`): BerkeleyGW's four header lines and `4f16.9` rows ($\omega$, $\varepsilon_2$, $\varepsilon_1$, DOS), named per polarization as the eigenvalue files.

`eigenvectors.h5`
:   `write_eigenvectors`: the lowest $N$ exciton energies and amplitudes in BerkeleyGW's layout, read unchanged by its readers. It holds `exciton_header/versionnumber`, 32-bit integer scalars, `kpts` $(N_k, 3)$, the four eigenvector datasets $(N_Q, N, N_k, n_c, n_v, n_s, 2)$ with the valence index counted down from the VBM, `spin_kernel` (3 spinor, 1 singlet, 0 triplet, 2 local fields) and the WFN's `mf_header`. On a `kgrid_fine` grid the `mf_header` has the k list replaced and the per-k band data left out. Under the TDA the left and de-excitation datasets are zeros. With `full_bse` they hold $X$, $-Y$ and $Y$. With `dipole_file` the file also holds the per-state dipoles as `exciton_data/dipoles`, a LORRAX addition that BerkeleyGW readers ignore.

`absorption_haydock.h5`
:   `haydock = true`: $\varepsilon_2$, $\varepsilon_1$ and the independent-particle spectrum on the frequency grid, with the continued-fraction coefficients.

`absorption_haydock_b1_eh.dat`, `…_b2_eh.dat`, `…_b3_eh.dat`
:   `haydock = true`: one four-column spectrum for each Cartesian polarization $x$, $y$, $z$. With `polarization` set the single file is `absorption_haydock_eh.dat`. Column 4 is headed `eps2(omega) without electron-hole interaction`. It is the independent-particle spectrum at the same transition energies and broadening.

standard output
:   Progress and timing.

</div>

Rank 0 writes `bse.out`, the eigenvalue files, `eigenvectors.h5` and the Haydock files. Every rank takes part in writing `eigenvalues*_noeh.dat`. `eigenvectors.h5` goes to the working directory and is overwritten. The ISDF tensor file is never modified, and no cache is written.

The eigenvalue files, `eigenvectors.h5` and the Haydock spectra are written in BerkeleyGW's formats, which the BerkeleyGW manual documents ([absorption outputs](https://manual.berkeleygw.org/4.0/absorption-overview/), [`eigenvectors.h5`](https://manual.berkeleygw.org/4.0/eigenvectors_h5_spec/)). The rest of this page describes the files that are specific to LORRAX.

## bse.out {: #report }

Plain text. Sections in order: the devices; the settings (Hamiltonian, interaction, eigensolver, iteration mode, band boundary); the WFN environment; the symmetry and the k points; under `kgrid_fine`, the band-interpolation compression and quality receipts; the results, with the window (valence and conduction counts, padded and physical transition counts, requested roots) and the exciton spectrum, one line `S<nnn>  <energy in eV>` for each root; the stage timings, from reading the ISDF tensor file to the Haydock absorption; the files read and written.

## absorption_haydock.h5 {: #haydock-h5 }

Written by `absorption_common.write_absorption_h5` as `absorption_haydock.h5`, or as `<--out-prefix>.h5` when the flag is given. The arrays have one column for each computed polarization: the Cartesian directions $x, y, z$, or the one direction of `polarization`.

```tree
absorption_haydock.h5
  @route                     str = haydock
  @V_cell_bohr3              float
  @N_k                       int
  @eta_eV                    float
  @n_spin                    int
  @n_spinor                  int
  @n_iter                    int
  omega_eV                   float64 (n_omega)
  eps2                       float64 (n_omega, n_pol)
  eps1                       float64 (n_omega, n_pol)
  jdos                       float64 (n_omega, n_pol)
  haydock_alphas             float64 (n_pol, n_iter)
  haydock_betas              float64 (n_pol, n_iter)
  haydock_norms              float64 (n_pol)
```

| Name | Content |
|---|---|
| `@V_cell_bohr3`, `@eta_eV`, `@n_spin`, `@n_spinor`, `@n_iter` | The run's cell volume and spinor count (from the WFN; `n_spin` = 1), `energy_resolution` and `number_iterations`. |
| `@N_k` | $N_k$ of the BSE grid, in the prefactor $\kappa$. |
| `@polarizations`, `@polarization_vectors` | The polarizations of the columns and their Cartesian vectors. |
| `@dipole_route`, `@dipole_source`, `@dipole_on_grid_rel` | Written under `kgrid_fine` only: where the dipoles on the fine grid came from. |
| `omega_eV` | The frequency grid, eV. |
| `eps2`, `eps1`, `jdos` | Columns 2, 3 and 4 of the `.dat` files. `jdos` is the independent-particle spectrum, not a joint density of states. `eps1` is ones with `no_eps1`. |
| `haydock_alphas` | $a_n = \langle s_n\lvert H\rvert s_n\rangle$, Ry. |
| `haydock_betas` | $b_n = \lVert r_n\rVert$, Ry. $b_n$ couples steps $n$ and $n+1$, so the last one is not used. |
| `haydock_norms` | $\lVert d^\alpha\rVert$, bohr. |

The stored coefficients give the spectrum on another grid or $\eta$ without the matvec ([Theory §5.4](theory.md#abs-haydock)).

