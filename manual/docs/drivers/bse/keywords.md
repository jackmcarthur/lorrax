---
driver: bse
page: keywords
---

# Input keywords

`lorrax bse` (`bse.bse_jax`) Input keys in `[bse]` and `[expert]` of `lorrax.in`, plus command-line flags.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="keywords"></div>

All physics settings for the BSE go in the `[bse]` table of `lorrax.in` (TOML syntax; `lorrax.toml` also accepted), alongside `[system]` and `[gw]`. Legacy `[cohsex]` INI decks with BerkeleyGW `absorption.inp` spellings remain supported, and you can convert an existing INI deck with `lorrax migrate gw.in -o lorrax.in`. The handful of keys most runs set are summarized on the [Overview](index.md#keys).

## Bands and energies {: #bands }

Required
{: .kw-group }

### `nval` {: #number_val_bands_fine .kw data-type="int" data-default="required" }
Number of valence bands included in the BSE, counted down from the highest occupied band, with spinor bands counting one each.

### `ncond` {: #number_cond_bands_fine .kw data-type="int" data-default="required" }
Number of conduction bands included in the BSE, counted up from the lowest empty band.

Both counts must lie inside the band windows of the parent GW (or downfolded) $\zeta$-fit; asking for more bands than are available stops the run. In `lorrax.in`, the older `[bse]` aliases `number_val_bands` and `number_cond_bands` are retired and refused (`GATE toml_retired_alias`); legacy `[cohsex]` INI decks continue to accept `number_val_bands_fine` and `number_cond_bands_fine`.
{: .kw-details }

Optional
{: .kw-group }

### `number_eigenvalues` {: #number_eigenvalues .kw data-type="int" data-default="5" }
Number of lowest excitons to converge.

### `eqp_corrections` {: #eqp_corrections .kw data-type="str | bool" data-default="none (DFT)" }
<span id="eqp_co_corrections"></span><span id="qp_rotations_file"></span>Quasiparticle energies or QSGW state rotations applied to the BSE Hamiltonian. Omitting this key (or setting `"none"` or `false`) uses the DFT band energies stored in the restart bundle.

- Setting `"auto"` or `true` detects `sigma_mnk.h5` (`/qp_rotations`, or a legacy `qp_wfn_rotations.h5`) for a QSGW run, or `eqp1.dat` for a $G_0W_0$ run (falling back to `eqp_co.dat` or `eqp.dat`), and routes the energies through coarse-to-fine interpolation automatically when `kgrid_fine` is set.
- Passing an explicit `.dat` path such as `"eqp1.dat"` applies diagonal quasiparticle energies (unfolded from the irreducible wedge if needed) without changing the wavefunctions. In legacy INI decks, use `eqp_co_corrections` with `kgrid_fine` and `eqp_corrections` without it.
- Passing an explicit `.h5` path such as `"sigma_mnk.h5"` (legacy `qp_wfn_rotations.h5` or INI `qp_rotations_file`) solves the BSE in the rotated QSGW eigenbasis. This mode cannot be combined with `haydock = true`; under `kgrid_fine`, raise `number_cond_bands_coarse` until all rotated quasiparticle states lie inside the interpolated window, and consider enabling `dipole_position_fix = true` in `[expert]`.
{: .kw-details }

## Fine grid {: #fine-grid }

### `kgrid_fine` {: #kgrid_fine .kw data-type="int[3]" data-default="GW grid" }
Fine BSE $\bk$-grid `[Nx, Ny, Nz]`, used for standard production calculations. Wavefunctions, quasiparticle energies, dipoles, and static $W(0)$ are interpolated from the coarse GW grid in memory via H-transform and direct real-space `srlr` assembly, taking the place of BerkeleyGW's `WFN_fi` without requiring a fine-grid DFT run or `tmp/zeta.h5`.

Each axis must be at least as dense as the GW grid, though the two grids do not need to be commensurate. The GW (or downfolded) bundle `tmp/interactions.h5` must include the $\bq \to 0$ head and the long-range `W0_lr` channels (plus embedded `zeta_vq_lr` for 2D-slab fine exchange heads).
{: .kw-details }

### `kshift_fine` {: #kgrid_fine_shift .kw data-type="float[3]" data-default="[0, 0, 0]" }
Subgrid shift `[dx, dy, dz]` of the fine grid in units of one grid step, $\bk_i = (i + \delta)/N$ (legacy INI `kgrid_fine_shift`). A shifted grid breaks symmetry degeneracies among $\bk$-points and samples the Brillouin zone more evenly; BerkeleyGW's silicon example uses `[0.47, 0.37, 0.31]`.

### `number_cond_bands_coarse` {: #number_cond_bands_coarse .kw data-type="int" data-default="[gw] ncond" }
Number of coarse-grid conduction bands that enter the H-transform interpolation basis. Keep this at least four bands above `[bse] ncond`, because the highest interpolated conduction bands are the least accurate.

## Kernel and spin {: #kernel }

| `[bse]` settings | Hamiltonian | BerkeleyGW equivalent |
|---|---|---|
| default (`full_bse = false`, `spin_channel = "auto"`) | $A = D + w_x V - W$ | TDA, `spin_singlet` (or `spinor`) |
| `full_bse = true` | $\begin{pmatrix}A & B \\ -B^* & -A^*\end{pmatrix}$ | `full_bse` |
| `spin_channel = "triplet"` | $D - W$ | `spin_triplet` |
| `spin_channel = "rpa"` | $D + w_x V$ | `local_fields` |

Here $D$ is the diagonal of quasiparticle transition energies, $V$ is the bare exchange, and $W$ is the statically screened direct interaction. The exchange spin weight is $w_x = 2$ for spin-restricted singlets, $1$ for two-component spinors, and $0$ for triplets. Both TDA and full BSE (`full_bse = true`, including folded RPA) apply $V$ directly in fused factorized form from `V_qmunu` without materializing a hoisted pair-amplitude tensor.

### `full_bse` {: #full_bse .kw data-type="bool" data-default="false" }
Couple resonant excitations $X^S$ to antiresonant de-excitations $Y^S$ instead of using the Tamm–Dancoff approximation; this option cannot be combined with `haydock = true`.

### `spin_channel` {: #spin_triplet .kw data-type="enum" data-default="auto" }
<span id="local_fields"></span>Selects the exchange and direct kernel channel. The default `"auto"` chooses singlet for `nspinor = 1` and the spinor kernel for `nspinor = 2`. Legacy INI flags `spin_singlet`, `spin_triplet`, `spinor`, and `local_fields` remain accepted.

`auto` `singlet` `triplet` `spinor` `rpa`
{: .kw-values }

## Dipoles, eigenvectors, and spectra {: #spectra }

### `dipole_file` {: #dipole_file .kw data-type="path" data-default="auto (onebody.h5 / dipole.h5)" }
Velocity matrix elements from [`lorrax onebody`](../../utilities/dipole.md) (`onebody.h5` `/dipole`, or legacy standalone `dipole.h5`). Auto-discovered when present in the run directory; set `dipoles = false` to skip optical post-processing altogether.

Set `use_velocity = false` (legacy INI `use_momentum`) to verify a momentum-only file built with `--skip-vnl`, or `use_velocity = true` to verify the full velocity operator $p + i[V^{\mathrm{NL}}, r]$.
{: .kw-details }

### `write_eigenvectors` {: #write_eigenvectors .kw data-type="int | bool" data-default="0" }
Number of exciton states to write to `eigenvectors.h5`: `0` or `false` writes none, a positive integer $N$ writes the lowest $N$ states, and `-1` or `true` writes all computed states.

### `energy_resolution` {: #energy_resolution .kw data-type="float" data-default="0.1" }
Spectral broadening width $\eta$ in eV (standard deviation for Gaussian broadening, half-width at half-maximum for Lorentzian broadening and Haydock recursion).

### `broadening_type` {: .kw data-type="enum" data-default="gaussian" }
Line shape for sum-over-states spectra (`"gaussian"` or `"lorentzian"`). Haydock spectra always use Lorentzian broadening with half-width `energy_resolution`.

`gaussian` `lorentzian`
{: .kw-values }

### `omega_range_ev` {: .kw data-type="float[]" data-default="[0.0, 15.0]" }
Frequency grid for output spectra in eV, written either as `[min_ev, max_ev]` (1500 evenly spaced points) or `[min_ev, max_ev, step_ev]`.

### `polarization` {: #polarization .kw data-type="float[3]" data-default="3 Cartesian axes" }
Light polarization vector in reciprocal-lattice coordinates $(\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3)$. Leaving it unset writes three Cartesian spectra (`_b1`, `_b2`, `_b3`); setting it writes a single unsuffixed spectrum.

### `haydock` {: #haydock .kw data-type="bool" data-default="false" }
When `true`, runs a Haydock recursion after the Davidson solve to compute the full-window $\varepsilon_2(\omega)$ without needing all eigenvectors. Requires TDA and dipoles, and cannot be combined with rotated QSGW states (`sigma_mnk.h5` `/qp_rotations`) or `spin_channel = "rpa"`.

### `number_iterations` {: #number_iterations .kw data-type="int" data-default="200" }
Number of Haydock Lanczos steps when `haydock = true`.

## Shared GW keys {: #gw-keys }

The BSE driver also reads `coulomb_truncation`, `kgrid`, `kshift`, and `wfn_file` from `[system]`, along with `nval`, `ncond`, `number_bands`, and `interp_points_file` from `[gw]` (auto-discovered from `interp_points.dat`, or a unique legacy `centroids_frac_*.txt`). Leave these settings identical to the GW run; any mismatch against `tmp/interactions.h5` stops the calculation before solving.

## Command line {: #cli }

| Flag | Default | Meaning |
|---|---|---|
| `-i`, `--input` | `./lorrax.in` via `lorrax bse` | Path to `lorrax.in` (or legacy INI deck; required when invoking `python -m bse.bse_jax` directly). |
| `--px`, `--py` | startup mesh | Assert square 2D processor-grid dimensions (`px == py`, `px * py == ranks`). |
| `--report-file` | `bse.out` | Path for the human-readable run report. |
| `--out-prefix` | `absorption` | Prefix for output spectra `<prefix>*_{eh,noeh}.dat` and Haydock files `<prefix>_haydock.h5` and `<prefix>_haydock*_eh.dat`. |
| `--write-noeh-transitions` | `false` | Emit per-transition ASCII `eigenvalues*_noeh.dat` when dipoles are present (same as `[expert] write_noeh_transitions = true`). |

## Expert and numerical controls {: #numerics }

The defaults serve standard production runs cleanly; place low-level overrides in `[expert]` of `lorrax.in`. Fine-grid interpolation batching is automatic (override only via [`LORRAX_WFN_FI_Q_CHUNK`](../../using/environment.md#memory)).

??? treatment "All `[expert]` numerical and compatibility keys"
    | Key | Default | Meaning |
    |---|---|---|
    | <span id="highest_occupied_band"></span>`highest_occupied_band` | WFN `ifmax` | Override the occupied band count stored in `WFN.h5`. |
    | <span id="band_degeneracy"></span>`band_degeneracy` | `"strict"` | Handling when a band-window edge splits a degenerate multiplet (bands within `degeneracy_tol_ry = 7.3499e-5` Ry, or 1 meV). `"strict"` stops and lists valid counts, `"snap"` widens outward, and `"off"` (legacy `degeneracy_check_override = true`) proceeds. |
    | <span id="bse_screening_diagrams"></span>`bse_screening_diagrams` | `"w_rpa"` | Static direct kernel source: `"w_rpa"` or `"w_bse"` (ladder $W(0)$ from `cohsex` or `gn_ppm`; not supported with `kgrid_fine`). |
    | `davidson_tol_mev` | `0.01` | Residual convergence threshold $\lVert Hx - \Omega x\rVert$ in meV required for every reported exciton. |
    | `solver_max_iter` | $\max(30, \min(200, N/2))$ | Maximum Davidson iterations; exceeding the cap stops the run without writing partial outputs. |
    | `davidson_margin` | `8` | Extra roots converged above `number_eigenvalues` so that a multiplet at the top converges whole; they are not reported. |
    | `davidson_margin_tol_mev` | `davidson_tol_mev` | Residual tolerance in meV for the extra margin roots. |
    | `davidson_m_max` | `10 * n_eig` (`20 *` full) | Maximum search-subspace dimension before restarting. |
    | `davidson_precond` | `"exact"` | Diagonal preconditioner (`"exact"` uses the exact diagonal of $H$, `"bare"` uses transition energies, `"auto"` chooses automatically). |
    | `davidson_olsen`, `davidson_eps_shift` | `false`, `0.001` Ry | Optional Olsen correction step and denominator regularization shift. |
    | `full_bse_solver` | `"davidson"` | Full-BSE solver: `"davidson"` for production runs, or `"dense"` to assemble and diagonalize the full matrix as a small-system reference (up to 4096 transitions). |
    | `full_bse_instability` | `"refuse"` | Behavior under `full_bse` when the stability matrix has a negative eigenvalue. `"refuse"` stops and prints the offending eigenvalue, while `"continue"` reports the unstable modes and returns the positive excitons above them. |
    | `dipole_position_fix` | `false` | Under `kgrid_fine` with quasiparticle energies or rotations, take dipoles from fine-grid position matrix elements instead of velocity divided by the energy difference. |
    | `head_minibz_average` | `false` | Under `kgrid_fine`, average the $\bq \to 0$ exchange head over the central cell of the fine grid (must match the GW run). |
    | `htransform_qr_eps` | `0.001` | Nodal Gram cutoff used during H-transform band interpolation ([htransform](../../utilities/htransform.md#htransform_qr_eps)). |
    | `no_eps1`, `helicity_table` | `false`, `false` | Skip Kramers–Kronig $\varepsilon_1$ (writes 1); print an in-plane circular-polarization table in `bse.out`. |
    | <span id="write_noeh_transitions"></span>`write_noeh_transitions` | `false` | Opt-in write of per-transition ASCII `eigenvalues*_noeh.dat` when dipoles are present (also `--write-noeh-transitions` on the CLI). Default `false` skips the per-transition text dump—which can reach gigabytes on dense fine grids—while still writing the broadened independent-particle spectrum `absorption*_noeh.dat`. |
    | `vhead`, `whead_0freq` | none | Override the stored $\bq \to 0$ bare and static screened heads (in Ry·bohr³) for comparisons with another code. |
    | `extended_kernel` | `false` | Also accepted in `[bse]`; ignored with a note by `lorrax bse` (use `full_bse = true`) and read by [`lorrax bsemat`](../berkeleygw-export.md#bsemat). |

Retired keys (`[bse] number_val_bands`, `[bse] number_cond_bands`, `wfn_fi_q_chunk`, `w_head_densify`, `linalg`, `feast*`, `gmres_*`, `kpm_*`, `trlan_*`, `lanczos_*`, and `block_size`) stop the run with a message pointing to their supported `lorrax.in` or environment-variable replacements.
