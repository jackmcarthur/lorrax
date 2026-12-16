---
driver: bse
page: files
---

# Files

`lorrax bse` (`bse.bse_jax`) Input and output file formats for the BSE driver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="files"></div>

## Inputs {: #inputs }

`lorrax bse` auto-discovers `-i lorrax.in` in the current directory (`lorrax-bse` and `python -m bse.bse_jax` aliases remain supported). Relative paths in the deck resolve against the directory containing `-i`, while CLI paths resolve against the working directory. When `kgrid_fine` is set, band interpolation runs inside the driver and reads no external `htransform` outputs ([Theory](theory.md#grid-bands)).

| File | Key | Producer | Role |
|---|---|---|---|
| `lorrax.in` (or `bse.in`) | `-i` | user or downfold | Input deck (TOML syntax; `lorrax.toml` also accepted); `lorrax downfold` stages `<output>/lorrax.in` (`bse.in` for legacy INI parents). Its directory locates `tmp/`. |
| `tmp/interactions.h5` | — | `lorrax gw` or `lorrax downfold` | Unique restart bundle (legacy `tmp/isdf_tensors_<N_mu>.h5` also read transparently), opened read-only. |
| `WFN.h5` (or `WFN_qp.h5`) | `wfn_file` | `lorrax qe2wfn`, `nscf`, `pw2bgw`, or `rotate-wfn` | Occupied band count, cell volume, bundle consistency checks, and H-transform input under `kgrid_fine`. |
| `interp_points.dat` | `centroids_file` | `lorrax interp-points` or `downfold` | Auto-discovered if unique (legacy `centroids_frac_<N>.txt` still read); hash checked against the bundle. Downfolded bundles read `<output>/tmp/`. |
| `eqp1.dat` or `sigma_mnk.h5` (`/qp_rotations`) | `eqp_corrections` | `lorrax gw` | Auto-discovered with `eqp_corrections = "auto"`. Diagonal QP energies (`eqp1.dat`) or QSGW basis rotations embedded in `sigma_mnk.h5` (no standalone `qp_wfn_rotations.h5` is written; legacy files still read). |
| `onebody.h5` (`/dipole`) | `dipole_file` | `lorrax onebody` or GW `do_preprocessing` | Auto-discovered (legacy standalone `dipole.h5` still read); gives oscillator strengths, spectra, Haydock seed, and fallback head tensor $S$. `dipole_qsgw.h5` pairs only with `WFN_qp.h5`. |
| `interp_basis_<N>.h5` | — | `lorrax bands` / H-transform | Optional immutable IBZ H-transform basis cache with embedded `/nodes` (zero `galerkin_nodes_*.txt` sidecars; legacy `galerkin_dft.h5` still read). |

Neither coarse BSE nor fine-grid `kgrid_fine` BSE requires `tmp/zeta.h5` (which GW skips by default via `[gw] write_zeta = false`): `tmp/interactions.h5` carries static $W(0)$, `W0_lr/`, and the compact low-$\bG$ slab shells `zeta_vq_lr`. Both TDA and full BSE apply the bare exchange kernel directly in fused factorized form from `V_qmunu`, without materializing a hoisted pair-amplitude tensor.

## Restart bundle datasets {: #bundle }

The complete schema of the GW restart bundle is documented on [GW files](../gw/files.md#restart). From `tmp/interactions.h5` (or legacy `tmp/isdf_tensors_<N_mu>.h5`), `lorrax bse` reads four groups of data:

- **Provenance and geometry:** commit flag, coarse `kgrid`, interpolation-point count $N_\mu$, band-window and $\zeta$-fit-window bounds, wavefunction fingerprint, and interpolation-point hash.
- **Wavefunctions and band energies:** the active BSE band slice of the parent-wedge wavefunctions (unfolded to the full coarse grid on load) and the full-grid mean-field energies `enk_full`.
- **Interactions and heads:** the $\bq = 0$ tile of `V_qmunu`, static `W0_qmunu` (or `W0_ladder_qmunu` and `whead_ladder` when `bse_screening_diagrams = "w_bse"`), irreducible-wedge interaction tables, the head vector `G0_mu_nu`, head scalars `vhead` and `whead`, and the macroscopic head tensor `S_cart_head`.
- **Fine-grid and downfold metadata:** the long-range `W0_lr/` channels and compact low-$\bG$ slab shells `zeta_vq_lr` written by GW or transported by [`lorrax downfold`](../../utilities/downfold.md#bundle), plus `downfold_provenance/` on compressed bundles.

## Outputs {: #outputs }

<div class="file-list" markdown>

`bse.out`
:   Human-readable run report configured by `--report-file` and written by rank 0 ([summary below](#report)).

`eigenvalues*.dat`
:   Exciton energies in eV and oscillator strengths in BerkeleyGW format: `eigenvalues.dat` for a single polarization (or without dipoles), or `eigenvalues_b1.dat`, `_b2`, and `_b3` for Cartesian $x$, $y$, and $z$. Triplets use BerkeleyGW's `mg` header.

`eigenvalues*_noeh.dat`
:   Opt-in only (written when dipoles are present and `[expert] write_noeh_transitions = true` or `--write-noeh-transitions`, default `false`): per-transition independent-particle ASCII table (`ik ic iv is`, $E_c$, $E_v$, $E_c - E_v$ in eV, $|d|^2$, and dipole components) in BerkeleyGW `absorption.x` format. Skipped by default to avoid multi-gigabyte text files on dense fine grids; the broadened `<prefix>*_noeh.dat` spectrum is still written automatically whenever dipoles are present.

`<prefix>*_eh.dat`, `<prefix>*_noeh.dat`
:   Written when dipoles are present, with default prefix `absorption`: BerkeleyGW four-column tables ($\omega$, $\varepsilon_2$, $\varepsilon_1$, and the independent-particle spectrum) from the computed roots and without the electron–hole interaction.

`eigenvectors.h5`
:   Written when `write_eigenvectors != 0`: exciton amplitudes in BerkeleyGW 4.0 layout (`exciton_header`, `mf_header`, `kpts`, amplitudes with $v$ counted down from the VBM, and LORRAX `exciton_data/dipoles` when dipoles are loaded). Written collectively in parallel HDF5 across all ranks, with a serial rank-0 fallback only if parallel HDF5 is unavailable.

`<prefix>_haydock.h5`, `<prefix>_haydock*_eh.dat`
:   Written when `haydock = true`: full-window Haydock absorption spectrum and continued-fraction coefficients. With `--out-prefix P`, the files are `P_haydock.h5` and `P_haydock*_eh.dat`.

</div>

The restart bundle is never modified; under `kgrid_fine`, the shared H-transform nodal basis may be cached in `interp_basis_<N>.h5` (with embedded `/nodes`). Exact BerkeleyGW text and HDF5 conventions are documented in the [BerkeleyGW 4.0 manual](https://manual.berkeleygw.org/4.0/absorption-overview/).

## bse.out report {: #report }

`bse.out` is a plain-text run report written by rank 0. It opens with the run header, compute resources, active settings, input-file checks, wavefunction metadata, and memory plan, then logs each stage as it executes: input loading and optional fine-grid interpolation, Davidson iteration progress, optical post-processing, and optional Haydock recursion. At the end, it summarizes the lowest exciton states (plus the brightest states if they lie higher), oscillator strengths, QP/DFT gap, lowest exciton binding energy, optical onset, bright–dark splitting, stage timings with peak memory, any warnings, and the list of written files.

## absorption_haydock.h5 {: #haydock-h5 }

Written when `haydock = true` as `absorption_haydock.h5` (or `<out_prefix>_haydock.h5`).

| Dataset / Attribute | Shape / Type | Contents |
|---|---|---|
| `@route`, `@V_cell_bohr3`, `@N_k`, `@eta_eV`, `@n_spin`, `@n_spinor`, `@n_iter` | scalars / str | `"haydock"`, cell volume, BSE $N_k$, broadening $\eta$, spin counts, and Haydock iteration count. |
| `@polarizations`, `@polarization_vectors`, `@dipole_*` | str / float | Polarization labels, Cartesian unit vectors, and (under `kgrid_fine`) dipole interpolation provenance. |
| `omega_eV` | `(n_omega,)` float64 | Frequency grid in eV. |
| `eps2`, `eps1`, `jdos` | `(n_omega, n_pol)` float64 | Columns 2–4 of the `.dat` files; `jdos` holds the independent-particle optical spectrum $\varepsilon_2^0$ rather than a bare joint density of states, and `eps1` is all ones when `no_eps1 = true`. |
| `haydock_alphas`, `haydock_betas`, `haydock_norms` | `(n_pol, n_iter)` / `(n_pol,)` | Lanczos coefficients $a_n$ and $b_n$ in Ry, and seed dipole norms $\lVert d^\alpha\rVert$ in bohr. |

Because the Lanczos coefficients and seed norms are stored in the file, you can re-evaluate $\varepsilon_2(\omega)$ on any frequency grid or broadening $\eta$ directly from the continued fraction without rerunning the BSE matvec ([Theory](theory.md#abs-haydock)).
