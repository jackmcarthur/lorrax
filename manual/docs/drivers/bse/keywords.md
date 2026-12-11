---
driver: bse
page: keywords
---

# Input keywords

`bse.bse_jax` Every input key of the BSE driver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="keywords"></div>

The BSE settings are lines in the GW input file, the file passed with `-i`. A key is written `key = value`. BerkeleyGW's forms are accepted as well, `key value` and a bare flag such as `full_bse`, so lines of an `absorption.inp` can be pasted. A key that means the same as in BerkeleyGW has BerkeleyGW's name. The few keys most runs set are in the table on the [Overview](index.md#keys); this page lists all of them.

## Bands and energies {: #bands }

### `number_val_bands_fine` {: .kw data-type="int" data-default="required" }
Number of valence bands in the BSE, counted down from the highest occupied band. Spinor bands count one each.

### `number_cond_bands_fine` {: .kw data-type="int" data-default="required" }
Number of conduction bands in the BSE, counted up from the lowest empty band.

Both must lie inside the bands the GW run fitted. A count larger than the bands available stops the run.
{: .kw-details }

### `eqp_corrections` {: .kw data-type="path" data-default="none: DFT energies" }
File of quasiparticle energies in BerkeleyGW's `eqp1.dat` format, on the GW grid. LORRAX's GW writes it as `eqp1.dat`. The energies replace the DFT ones on the diagonal of the Hamiltonian; the wavefunctions do not change.

A bare `eqp_corrections` reads `eqp.dat` beside the input file, as in BerkeleyGW. The file may hold the irreducible wedge or the full zone.
{: .kw-details }

### `eqp_co_corrections` {: .kw data-type="path" data-default="none" }
The same file for a run with `kgrid_fine`: the energies are interpolated to the fine grid together with the bands. Use this key with `kgrid_fine` and `eqp_corrections` without it.

### `qp_rotations_file` {: .kw data-type="path" data-default="none" }
The file `qp_wfn_rotations.h5` of a GW run. The BSE is then solved in the eigenbasis of that run's quasiparticle Hamiltonian, so the states as well as the energies are quasiparticle ones. It cannot be combined with the eqp keys or with `haydock`.

Under `kgrid_fine` the quasiparticle Hamiltonian is what is interpolated. Set `dipole_position_fix = true` there, and raise `number_cond_bands_coarse` until the quasiparticle bands lie inside the interpolated set.
{: .kw-details }

### `highest_occupied_band` {: .kw data-type="int" data-default="from the WFN" }
Number of occupied bands, when it should differ from the count stored in the WFN.

### `band_degeneracy` {: .kw data-type="enum" data-default="strict" }
What to do when an edge of the band window falls inside a degenerate multiplet, such as a Kramers pair. `strict` stops and names band counts that work. `snap` widens the window to the edge of the multiplet. `off` goes on with the multiplet cut.

`strict` `snap` `off`
{: .kw-values }

Two bands belong to one multiplet when their energies differ by less than `degeneracy_tol_ry`, 1 meV by default.
{: .kw-details }

## Fine grid {: #fine-grid }

### `kgrid_fine` {: .kw data-type="int[3]" data-default="none: the GW grid" }
The k grid of the BSE, `NX NY NZ`, when it is finer than the GW grid. The bands, the energies, the dipoles and $W$ are interpolated to it before the solve. It takes the place of BerkeleyGW's `WFN_fi`, and no wavefunction file on the fine grid is needed.

Each axis must be at least as dense as the GW grid; the two grids need not be commensurate. The GW run must have included the $\bq \to 0$ head and stored the long-range part of $W$. The plasmon-pole, static and one-shot tangential runs do; self-consistent and bispinor tangential runs do not.
{: .kw-details }

### `kgrid_fine_shift` {: .kw data-type="float[3]" data-default="0 0 0" }
Shift of the fine grid in units of one grid step, as `kgrid.x` defines it: $\bk_i = (i + \delta)/N$. A shifted grid has no symmetry-equivalent points and samples the zone more evenly. BerkeleyGW's silicon example uses `0.47 0.37 0.31`.

### `number_cond_bands_coarse` {: .kw data-type="int" data-default="ncond" }
Number of conduction bands of the GW grid that enter the band interpolation. Keep it at least four above `number_cond_bands_fine`, because the highest interpolated bands are the least accurate.

## Kernel {: #kernel }

| Keys | Hamiltonian | BerkeleyGW |
|---|---|---|
| none (the default) | $A = D + w_x V - W$ | the default: Tamm–Dancoff, `spin_singlet` |
| `full_bse = true` | $\begin{pmatrix}A & B\\ -B^* & -A^*\end{pmatrix}$ | `full_bse` |
| `spin_triplet = true` | $D - W$ | `spin_triplet` |
| `local_fields = true` | $D + w_x V$ | `local_fields` |

$D$ is the diagonal of quasiparticle transition energies, $V$ the bare exchange and $W$ the screened direct interaction. The exchange weight $w_x$ is 2 for the singlet of a calculation without spinors and 1 with spinors.

### `full_bse` {: .kw data-type="bool" data-default="false" }
Solve the full BSE, which couples excitations to de-excitations, instead of the Tamm–Dancoff approximation. The eigenvectors are then pairs $(X, Y)$ with $X^\dagger X - Y^\dagger Y = 1$, and each exciton's dipole takes both halves. `haydock` needs the Tamm–Dancoff approximation.

### `spin_triplet` {: .kw data-type="bool" data-default="false" }
Triplet excitons of a calculation without spinors: the exchange term is left out. The default there is the singlet. A calculation with spinors has a single kernel and does not accept the key.

### `local_fields` {: .kw data-type="bool" data-default="false" }
Leave out the screened direct term. This is the RPA with local fields, without excitons.

### `bse_screening_diagrams` {: .kw data-type="enum" data-default="w_rpa" }
Which static $W$ the direct term uses. `w_rpa` is the RPA $W(0)$. `w_bse` is the $W(0)$ with ladder vertex corrections, which a GW run with [`screening_diagrams = w_bse`](../gw/keywords.md#screening_diagrams) stores under `cohsex` or `gn_ppm`; the self-energy and the BSE kernel then use the same $W$. `w_bse` is not available with `kgrid_fine`.

`w_rpa` `w_bse`
{: .kw-values }

## Excitons {: #excitons }

### `number_eigenvalues` {: .kw data-type="int" data-default="5" }
Number of lowest excitons to compute.

### `write_eigenvectors` {: .kw data-type="int" data-default="0" }
Number of eigenvectors written to `eigenvectors.h5`: 0 writes none, $N > 0$ the lowest $N$, a negative number all that were computed. The convention is BerkeleyGW's.

### `write_noeh_transitions` {: .kw data-type="bool" data-default="false" }
Write per-transition independent-particle ASCII tables (`eigenvalues*_noeh.dat`) alongside `eigenvalues*.dat` when `dipole_file` is set. Off by default because dense fine-grid windows can emit gigabytes of ASCII; the broadened independent-particle spectrum (`absorption*_noeh.dat`) is always written.

## Dipoles and spectra {: #spectra }

### `dipole_file` {: .kw data-type="path" data-default="none" }
The dipole file `dipole.h5`, made by [`psp.get_dipole_mtxels`](../../utilities/dipole.md). With it every exciton gets its dipole $\langle 0|\hat r|S\rangle$ and oscillator strength, and the spectra are written. With `kgrid_fine` it is still the file of the GW grid; the dipoles are interpolated with the bands.

### `polarization` {: .kw data-type="float[3]" data-default="none: three spectra" }
Polarization of the light, three components along the reciprocal lattice vectors $\mathbf b_1$, $\mathbf b_2$, $\mathbf b_3$ as in BerkeleyGW. Without the key the driver writes one spectrum for each Cartesian axis, in files with the suffixes `_b1`, `_b2`, `_b3`. With it there is one spectrum, in files without a suffix.

### `haydock` {: .kw data-type="bool" data-default="false" }
After the eigensolve, compute $\varepsilon_2(\omega)$ of the whole band window by Haydock recursion, without eigenvectors. Needs `dipole_file` and the Tamm–Dancoff approximation. `number_iterations` sets the number of recursion steps, 200 by default.

### `energy_resolution` {: .kw data-type="float" data-default="0.1" }
Broadening of the spectra in eV. The spectra of the computed excitons use a Gaussian of this standard deviation, or a Lorentzian of this half width with `lorentzian_broadening`. The Haydock spectrum is always a Lorentzian of this half width.

### `omega_min_ev`, `omega_max_ev`, `delta_frequency` {: .kw data-type="float" data-default="0, 15, 1500 points" }
The frequency grid of the spectra in eV. Without `delta_frequency` the grid has 1500 points.

### `no_eps1` {: .kw data-type="bool" data-default="false" }
Skip the Kramers–Kronig transform. The $\varepsilon_1$ column is then written as 1.

### `helicity_table` {: .kw data-type="bool" data-default="false" }
Add each exciton's strength for the two in-plane circular polarizations to the report.

## Numerical controls {: #numerics }

The defaults are meant to serve every run. The keys are listed so that a run can be reproduced.

??? treatment "All numerical controls"
    | Key | Default | Meaning |
    |---|---|---|
    | `davidson_tol_mev` | 0.01 | The eigensolver stops when the residual $\lVert Hx - \Omega x\rVert$ of every exciton is below this value, in meV. |
    | `solver_max_iter` | $\max(30, \min(200, N/2))$ | Cap on the eigensolver's iterations, for $N$ transitions. A run that reaches it stops without writing results. |
    | `davidson_margin` | 8 | Extra excitons carried above `number_eigenvalues`, so that a multiplet at the top converges whole. They are not reported. |
    | `davidson_m_max` | 10 × `number_eigenvalues` | Size of the search space before it is restarted. 20 × for the full BSE. |
    | `davidson_precond`, `davidson_olsen`, `davidson_eps_shift`, `davidson_margin_tol_mev` | `exact`, false, 0.001 Ry, the tolerance | The preconditioner and its regularization, and the tolerance of the extra excitons. |
    | `full_bse_solver` | `davidson` | `dense` builds the matrices of the full BSE and diagonalizes them, for at most 4096 transitions. It is the reference the Davidson is checked against. |
    | `full_bse_instability` | `refuse` | With `full_bse`, when the ground state is unstable, that is when the stability matrix has a negative eigenvalue: `refuse` stops and prints the eigenvalue; `continue` reports the unstable modes and returns the excitons above them. |
    | `dipole_position_fix` | false | With `kgrid_fine` and quasiparticle energies: take the dipoles from the position matrix elements of the fine-grid states, instead of the velocity divided by the energy difference. |
    | `head_minibz_average` | false | With `kgrid_fine`: average the $\bq \to 0$ head of the exchange over the central cell of the fine grid. It must have the value the GW run had. |
    | `wfn_fi_q_chunk` | 0 | Fine-grid points in each batch of the band interpolation; 0 takes the number of GW k points. It changes memory use only. |
    | `htransform_qr_eps` | 0.001 | Cutoff of the band interpolation, on the [htransform](../../utilities/htransform.md#htransform_qr_eps) page. |
    | `vhead`, `whead_0freq` | none | Replace the stored $\bq \to 0$ head of $V$ and of $W(0)$, in Ry bohr³. For comparisons with another code. |

## BerkeleyGW keys that are accepted {: #bgw }

These keys of `absorption.inp` are accepted so that the file can be pasted. They do not change the calculation.

??? treatment "The accepted keys"
    | Key | What happens |
    |---|---|
    | `spin_singlet`, `gaussian_broadening` | The defaults. |
    | `spinor` | Checked against the WFN; a mismatch stops the run. |
    | `use_momentum`, `use_velocity` | Checked against the dipole file. The operator is chosen when `dipole.h5` is made: the velocity $p + i[V^{\mathrm{NL}}, r]$ by default, the momentum with `--skip-vnl`. |
    | `degeneracy_check_override` | The same as `band_degeneracy = off`. |
    | `number_val_bands_coarse` | Ignored with a warning: every valence band of the GW run enters the band interpolation. |
    | `extended_kernel` | No effect here: `full_bse` alone selects the full problem. The [kernel export](../berkeleygw-export.md#bsemat) reads it. |

## Keys of the GW run {: #gw-keys }

The BSE reads `nval`, `ncond` (or `number_bands_protected`), `number_bands`, `centroids_file` and `wfn_file` from the GW part of the input file. Leave them as the GW run had them: the ISDF tensor file is checked against them, and a mismatch stops the run.

## Command line {: #cli }

### `-i`, `--input` {: .kw data-type="path" data-default="required" }
The GW input file. Exactly one ISDF tensor file `isdf_tensors_*.h5` must lie beside it or in its `tmp/`.

### `--report-file` {: .kw data-type="path" data-default="bse.out" }
Name of the run report.

### `--out-prefix` {: .kw data-type="str" data-default="absorption" }
Prefix of the spectrum files.

## Renamed and retired {: #retired }

An old name stops the run with a message that gives the new one.

??? treatment "All renamed and retired names"
    | Old | Now |
    |---|---|
    | `python -m bse.absorption_haydock` | retired 2026-12-01: `haydock = true` in the input file of `bse.bse_jax` |
    | `kpm_dos` and the `kpm_*` keys | retired 2026-12-01: the spectrum from `haydock`, the energies from the eigensolve |
    | `solver = block_lanczos`, `solver = trlan`, `block_size`, the `lanczos_*` and `trlan_*` keys | retired 2026-11-27: the Davidson is the eigensolver. `solver = davidson` is still accepted and changes nothing. |
    | `feast`, the `feast_*` and `gmres_*` keys | retired 2026-11-27: `full_bse = true` |
    | `w_head_densify = c1` or `legacy` | retired: `srlr` is the only model and need not be written |
    | `bse_k_grid` | `kgrid_fine` |
    | `--n-val`, `--n-cond`, `--n-occ` | `number_val_bands_fine`, `number_cond_bands_fine`, `highest_occupied_band` |
    | `--tda`, `--bse`, `--rpa` | Tamm–Dancoff with the screened kernel is the default; `full_bse = true`, `local_fields = true` |
    | `--eqp`, `--dipole`, `--qp-rotations` | `eqp_corrections` or `eqp_co_corrections`, `dipole_file`, `qp_rotations_file` |
    | `--n-eig`, `--write-eigs` | `number_eigenvalues`, `write_eigenvectors` |
    | `--haydock-iter`, `--haydock-eta-ev`, `--haydock-n-omega`, `--haydock-pol` | `haydock` with `number_iterations`, `energy_resolution`, `delta_frequency`, `polarization` |
    | other `--davidson-*` flags | the input key of the same name |
