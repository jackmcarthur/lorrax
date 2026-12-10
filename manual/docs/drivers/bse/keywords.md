---
driver: bse
page: keywords
---

# Input keywords

`bse.bse_jax` Input keys in `[bse]` (and `[expert]`) of `lorrax.toml` plus CLI flags.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="keywords"></div>

All physics settings go in the `[bse]` table of `lorrax.toml`, alongside `[system]` and `[gw]`. Legacy `[cohsex]` INI decks with BerkeleyGW `absorption.inp` spellings remain supported and convert via `python -m common.deck_toml gw.in -o lorrax.toml`.

## Bands and energies {: #bands }

Required
{: .kw-group }

### `nval`, `ncond` {: #number_val_bands_fine .kw data-type="int" data-default="required" }
<span id="number_cond_bands_fine"></span>Number of valence bands below the VBM and conduction bands above the CBM included in the BSE. Spinor bands count one each.

BerkeleyGW aliases `number_val_bands` / `number_cond_bands` (and legacy INI `number_val_bands_fine` / `number_cond_bands_fine`) are equivalent. Both must lie inside the parent GW (or downfolded) $\zeta$-fit window.
{: .kw-details }

Optional
{: .kw-group }

### `number_eigenvalues` {: #number_eigenvalues .kw data-type="int" data-default="5" }
Number of lowest excitons to converge.

### `eqp_corrections` {: #eqp_corrections .kw data-type="str | bool" data-default="none (DFT)" }
<span id="eqp_co_corrections"></span><span id="qp_rotations_file"></span>Quasiparticle energies or QSGW state rotations. Omitting this key (or setting `"none"` / `false`) uses DFT energies.

- `"auto"` (or `true`): discovers `qp_wfn_rotations.h5` for QSGW runs or `eqp1.dat` (then `eqp_co.dat`, `eqp.dat`) for G0W0 runs, and automatically routes to coarse-to-fine interpolation when `kgrid_fine` is set.
- Explicit `.dat` path (e.g. `"eqp1.dat"`): applies diagonal QP energies (unfolded from IBZ if needed); wavefunctions stay unchanged. In legacy INI decks, use `eqp_co_corrections` with `kgrid_fine` and `eqp_corrections` without it.
- Explicit `.h5` path (e.g. `"qp_wfn_rotations.h5"`, legacy INI `qp_rotations_file`): solves the BSE in the rotated QSGW eigenbasis. Incompatible with `haydock = true`.
{: .kw-details }

## Fine grid {: #fine-grid }

### `kgrid_fine` {: #kgrid_fine .kw data-type="int[3]" data-default="GW grid" }
Fine BSE $\bk$-grid `[Nx, Ny, Nz]` (recommended production route). Wavefunctions, QP energies, dipoles, and $W(0)$ are interpolated from the coarse GW grid in memory via H-transform and direct $\bR$-space `srlr` densification; no fine-grid DFT file is required.

Each axis must be $\ge$ the GW grid (nesting is not required). Requires a GW (or downfolded) bundle containing `W0_lr` and the $\bq \to 0$ head.
{: .kw-details }

### `kshift_fine` {: #kgrid_fine_shift .kw data-type="float[3]" data-default="[0, 0, 0]" }
Subgrid shift `[dx, dy, dz]` of the fine grid in grid-step units, $\bk_i = (i + \delta)/N$ (legacy INI `kgrid_fine_shift`). Shifting breaks symmetry degeneracies for denser zone sampling (e.g. `[0.47, 0.37, 0.31]` in bulk Si).

### `number_cond_bands_coarse` {: #number_cond_bands_coarse .kw data-type="int" data-default="[gw] ncond" }
Coarse-grid conduction bands entering the H-transform basis (defaults to `[gw] ncond`). Keep at least 4 bands above `[bse] ncond` to avoid edge ringing in the highest interpolated conduction states.

## Kernel and spin {: #kernel }

| `[bse]` settings | Hamiltonian | BerkeleyGW equivalent |
|---|---|---|
| default (`full_bse = false`, `spin_channel = "auto"`) | $A = D + w_x V - W$ | TDA, `spin_singlet` (or `spinor`) |
| `full_bse = true` | $\begin{pmatrix}A & B \\ -B^* & -A^*\end{pmatrix}$ | `full_bse` |
| `spin_channel = "triplet"` | $D - W$ | `spin_triplet` |
| `spin_channel = "rpa"` | $D + w_x V$ | `local_fields` |

$w_x = 2$ for spin-restricted singlets, $1$ for spinors, and $0$ for triplets.

### `full_bse` {: #full_bse .kw data-type="bool" data-default="false" }
Couple resonant excitations $X^S$ to antiresonant de-excitations $Y^S$ instead of using the Tamm–Dancoff approximation. Incompatible with `haydock = true`.

### `spin_channel` {: #spin_triplet .kw data-type="enum" data-default="auto" }
<span id="local_fields"></span>Selects the exchange/direct kernel channel (`"auto"` chooses singlet for `nspinor = 1` and the unique spinor kernel for `nspinor = 2`). Legacy INI keys `spin_singlet`, `spin_triplet`, `spinor`, and `local_fields` remain accepted.

`auto` `singlet` `triplet` `spinor` `rpa`
{: .kw-values }

## Dipoles, eigenvectors, and spectra {: #spectra }

### `dipole_file` {: #dipole_file .kw data-type="path" data-default="auto (dipole.h5)" }
Velocity matrix elements from [`psp.get_dipole_mtxels`](../../utilities/dipole.md). Auto-discovered if `dipole.h5` exists alongside `lorrax.toml`; set `dipoles = false` to disable optical post-processing.

Set `use_velocity = false` (legacy INI `use_momentum`) to assert a momentum-only (`--skip-vnl`) dipole file, or `use_velocity = true` to assert velocity $p + i[V^{\mathrm{NL}}, r]$.
{: .kw-details }

### `write_eigenvectors` {: #write_eigenvectors .kw data-type="int | bool" data-default="0" }
Number of exciton states written to `eigenvectors.h5`: `0` / `false` writes none, $N > 0$ writes the lowest $N$, `-1` / `true` writes all computed states.

### `energy_resolution`, `broadening_type`, `omega_range_ev` {: #energy_resolution .kw data-type="float / enum / float[]" data-default="0.1 / gaussian / [0, 15]" }
Broadening width in eV, line shape (`"gaussian"` default or `"lorentzian"` for sum-over-states; Haydock always uses Lorentzian half-width `energy_resolution`), and frequency grid `[min_ev, max_ev]` (1500 points) or `[min_ev, max_ev, step_ev]`.

### `polarization` {: #polarization .kw data-type="float[3]" data-default="3 Cartesian axes" }
Light polarization in reciprocal-lattice coordinates $(\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3)$. Omitting it writes three Cartesian spectra (`_b1`, `_b2`, `_b3`); setting it writes one unsuffixed spectrum.

### `haydock`, `number_iterations` {: #haydock .kw data-type="bool / int" data-default="false / 200" }
When `haydock = true`, computes the full-window $\varepsilon_2(\omega)$ via Haydock recursion after the Davidson solve (requires TDA and dipoles; incompatible with `qp_wfn_rotations.h5` and `spin_channel = "rpa"`).

## Shared GW keys {: #gw-keys }

The BSE reads `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`) and `[gw]` (`nval`, `ncond`, `number_bands`, `centroids_file`, which is auto-discovered if a unique `centroids_frac_*.txt` exists). Leave them identical to the GW run; mismatches against `tmp/isdf_tensors_*.h5` stop with an error.

## Command line {: #cli }

| Flag | Default | Meaning |
|---|---|---|
| `-i`, `--input` | required | Path to `lorrax.toml` (or legacy INI deck). |
| `--px`, `--py` | startup mesh | Square 2D device-mesh dimensions (`px == py`, `px * py == ranks`). |
| `--report-file` | `bse.out` | Human-readable run report path. |
| `--out-prefix` | `absorption` | Prefix for spectra (`<prefix>*_{eh,noeh}.dat`) and Haydock outputs (`<prefix>_haydock.h5`, `<prefix>_haydock*_eh.dat`). |

## Expert and numerical controls {: #numerics }

Place low-level overrides in `[expert]` of `lorrax.toml`. Defaults work for standard production runs.

??? treatment "All `[expert]` numerical and compatibility keys"
    | Key | Default | Meaning |
    |---|---|---|
    | <span id="highest_occupied_band"></span>`highest_occupied_band` | WFN `ifmax` | Override occupied band count. |
    | <span id="band_degeneracy"></span>`band_degeneracy` | `"strict"` | Multiplet boundary check (`strict`, `snap`, `off`; tolerance `degeneracy_tol_ry = 7.3499e-5` Ry = 1 meV; legacy `degeneracy_check_override = true` equals `off`). |
    | <span id="bse_screening_diagrams"></span>`bse_screening_diagrams` | `"w_rpa"` | Static direct kernel: `"w_rpa"` or `"w_bse"` (ladder $W(0)$ from `cohsex`/`gn_ppm`; not supported with `kgrid_fine`). |
    | `davidson_tol_mev` | `0.01` | Residual convergence threshold $\|Hx - \Omega x\|$ in meV for every reported root. |
    | `solver_max_iter` | $\max(30, \min(200, N/2))$ | Iteration cap; stops without writing if exceeded. |
    | `davidson_margin`, `davidson_margin_tol_mev` | `8`, `davidson_tol_mev` | Extra buffer roots above `number_eigenvalues` so top multiplets converge cleanly. |
    | `davidson_m_max` | `10 * n_eig` (`20 *` full) | Subspace size before restart. |
    | `davidson_precond`, `davidson_olsen`, `davidson_eps_shift` | `"exact"`, `false`, `0.001` Ry | Preconditioner (`exact` / `bare` / `auto`), Olsen step, and denominator shift. |
    | `full_bse_solver`, `full_bse_instability` | `"davidson"`, `"refuse"` | Full-BSE solver (`davidson` or `dense` for $N \le 4096$) and negative stability-matrix handling (`refuse` or `continue`). |
    | `dipole_position_fix` | `false` | Under `kgrid_fine` + QP energies/rotations, use fine-grid position matrix elements instead of velocity divided by $\Delta E$. |
    | `head_minibz_average` | `false` | Average the $\bq \to 0$ exchange head over the fine mini-BZ (must match the GW run). |
    | `htransform_qr_eps` | `0.001` | Relative pseudo-inverse cutoff (`refit_rcond`) of the refit node Gram; the nodal H-transform Galerkin basis itself has no QR rank cutoff ([htransform](../../utilities/htransform.md#htransform_qr_eps)). |
    | `wfn_fi_q_chunk` | `0` | Batch size of fine $\bk$-points during H-transform (`0` = coarse $N_k$; memory tuning only). |
    | `no_eps1`, `helicity_table` | `false`, `false` | Skip Kramers–Kronig $\varepsilon_1$ (writes 1); print in-plane circular-polarization table in `bse.out`. |
    | `vhead`, `whead_0freq` | none | Override stored $\bq \to 0$ bare and static screened heads (Ry·bohr³). |
    | `extended_kernel` | `false` | Also accepted in `[bse]`; ignored with a note by `bse.bse_jax` (use `full_bse = true`); read by [`bse.bsemat_cli`](../berkeleygw-export.md#bsemat). |

Obsolete solver keys (`feast*`, `gmres_*`, `kpm_*`, `trlan_*`, `lanczos_*`, `block_size`, `w_head_densify = c1/legacy`) stop with an error directing to the supported `lorrax.toml` options.
