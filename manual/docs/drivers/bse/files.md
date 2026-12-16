---
driver: bse
page: files
---

# Files

`lorrax bse` Inputs and outputs of the BSE driver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="files"></div>

`lorrax bse` auto-reads `lorrax.in` and opens `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`) read-only—no `WFN_fi`, `WFNq_fi`, or `tmp/zeta.h5` required. Under `kgrid_fine`, H-transform interpolation runs in memory ([Theory](theory.md#grid-bands)) and may cache its IBZ basis in `interp_basis_<N>.h5`.

## Inputs {: #inputs }

<span id="bundle"></span>

| File | Key | Producer | Role |
|---|---|---|---|
| `lorrax.in` | `-i` | User or `lorrax downfold` | Unified TOML deck; locates `tmp/`. |
| `WFN.h5` | `[system] wfn_file` | [`lorrax qe2wfn`](../../utilities/qe2wfn.md) / `pw2bgw` | Coarse wavefunctions (all valence + protecting conduction bands for H-transform), cell volume, and hash. |
| `interp_points.dat` | `[gw] interp_points_file` | [`lorrax interp-points`](../../utilities/centroids.md) / `downfold` | Auto-discovered ISDF points; hash-checked against the interaction bundle. |
| `eqp1.dat` or `sigma_mnk.h5` | `[bse] eqp_corrections` | [`lorrax gw`](../gw/index.md) | Auto-discovered under `"auto"`: $G_0W_0$ `eqp1.dat` or QSGW `/qp_rotations` in `sigma_mnk.h5`. |
| `onebody.h5` (`/dipole`) | `[bse] dipoles` | [`lorrax onebody`](../../utilities/onebody.md) / GW | Auto-discovered velocity dipoles (`dipole.h5` and QSGW `dipole_qsgw.h5` also read) for oscillator strengths, absorption spectra, and Haydock seeds. |
| `tmp/interactions.h5` *(internal cache)* | — | `lorrax gw` or [`lorrax downfold`](../../utilities/downfold.md) | Automatic read-only interaction bundle (ISDF wavefunctions, bare/screened static kernels, and $\bq \to 0$ head/long-range data; [GW caches](../gw/files.md#restart)). |
| `interp_basis_<N>.h5` *(internal cache)* | — | H-transform | Optional automatic IBZ nodal basis cache created and reused under `kgrid_fine`. |

Relative deck paths resolve against the directory of `lorrax.in`; CLI paths resolve against the working directory.

## Outputs {: #outputs }

### User outputs (what you plot or parse)

<div class="file-list" markdown>

`bse.out`
:   Rank-0 run report configured by `--report-file` ([below](#report)). Used to read exciton tables, optical gap, binding energy, and convergence diagnostics.

`eigenvalues*.dat`
:   Exciton energies and oscillator strengths in BerkeleyGW format: unsuffixed `eigenvalues.dat` for an explicit `polarization` (or without dipoles), or `eigenvalues_b{1,2,3}.dat` for Cartesian axes $x, y, z$ (triplets carry `mg` in the header). Four `#` header lines followed by 4 `np.loadtxt`-clean columns: `eig_eV`, `|dipole|^2` [bohr²], `Re(dipole)` [bohr], `Im(dipole)` [bohr] (1 column `eig_eV` without dipoles). Used for binding energies, dark–bright splitting, and stick spectra.

`eigenvalues*_noeh.dat`
:   Opt-in independent-particle window transitions (`[expert] write_noeh_transitions = true`, same polarization suffixing). Four `#` header lines followed by 10 `np.loadtxt`-clean columns: `ik ic iv is ec_eV ev_eV eig_eV |d|^2 Re(d) Im(d)` (1-based indices, `iv` counted down from the VBM; energies in eV, dipoles in bohr / bohr²).

`absorption[_b{1,2,3}]_eh.dat`, `absorption[_b{1,2,3}]_noeh.dat` *(Davidson)*
:   Written by the eigensolver whenever dipoles are present (prefix via `--out-prefix`, default `absorption`; `_b1`/`_b2`/`_b3` when `polarization` is unset) on an auto-sized or `omega_range_ev` grid with Gaussian (default) or Lorentzian broadening. Both files have 4 `#` header lines and 4 `np.loadtxt`-clean columns: `*_eh.dat` gives `omega_eV  eps2_eh  eps1_eh  exciton_DOS` (sum over solved excitons; column 4 is exciton state density in eV⁻¹), and `*_noeh.dat` gives `omega_eV  eps2_noeh  eps1_noeh  JDOS` (window transitions; column 4 is joint DOS in eV⁻¹).

`absorption_haydock[_b{1,2,3}]_eh.dat`, `absorption_haydock.h5` *(Haydock)*
:   Written when `haydock = true` (prefix `<prefix>_haydock` if `--out-prefix <prefix>` is given) for the full-window TDA Lanczos spectrum ([Theory](theory.md#abs-haydock)). Haydock writes **only** `*_eh.dat` (**no** `_noeh.dat` file): 4 `#` header lines + 4 `np.loadtxt`-clean columns `omega_eV  eps2_eh  eps1_eh  eps2_noeh`, where column 4 **is** the independent-particle $\varepsilon_2^0(\omega)$. The companion HDF5 file `absorption_haydock.h5` (`<haydock_prefix>.h5`) stores `omega_eV` (`(n_omega,)` eV), `eps2`, `eps1`, `jdos` (storing independent-particle $\varepsilon_2^0(\omega)$, shape `(n_omega, n_pol)`), and Lanczos coefficients `haydock_alphas` (`(n_pol, n_iter)`), `haydock_betas`, and `haydock_norms` (`(n_pol,)`) for rebroadening without rerunning recursion.

`eigenvectors.h5`
:   Written when `write_eigenvectors != 0` via collective parallel HDF5 in BerkeleyGW 4.0 layout. Key groups and datasets: `exciton_header` (parameters `nv`, `nc`, `ns`, `nevecs`, `use_tda`, `spin_kernel`, `kpoints/kpts`), `mf_header` (mean-field header), `exciton_data/eigenvalues` (`(nevecs,)` `float64`, eV), `exciton_data/eigenvectors` (`(1, nevecs, nk, nc, nv, ns, 2)` `float64` real/imag for $A^S_{cv\bk}$ with $v$ counted down from the VBM, plus `eigenvectors_left`, `eigenvectors_deexcitation`, and `eigenvectors_deexcitation_left` for full-BSE $X^S, Y^S$), and `exciton_data/dipoles` (`(1, nevecs, 3, 2)` `float64`, bohr; LORRAX extension ignored by BerkeleyGW). Consumed by BerkeleyGW `plotxct.x` and user exciton wavefunction analysis.

</div>

### Internal caches (managed automatically — do not open manually)

`lorrax bse` never mutates `tmp/interactions.h5`; under `kgrid_fine`, it may write or reuse `interp_basis_<N>.h5` beside the deck to cache the H-transform IBZ basis across repeated BSE or `exciton-bands` runs on the same fine grid.

## `bse.out` report {: #report }

Rank 0 logs compute resources, resolved settings, provenance checks, memory plan, stage timings, and live Davidson convergence. Its closing summary tabulates the lowest and brightest excitons, oscillator strengths, QP/DFT gap, binding energy, optical onset, bright–dark splitting, warnings, and written files.
