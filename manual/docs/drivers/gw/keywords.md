---
driver: gw
page: keywords
---

# Input keywords

`gw.gw_jax` Every key in `lorrax.toml` read by the GW driver and its preprocessors.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="keywords"></div>

A single `lorrax.toml` file drives `kin-ion`, `dipole`, `gw.gw_jax`, `bse`, and `htransform` through its `[system]`, `[gw]`, and `[expert]` tables. Unknown tables, top-level keys outside a table, and unknown keywords stop with an error at startup. Legacy `[cohsex]` INI decks remain supported and can be converted automatically with `python -m common.deck_toml gw.in -o lorrax.toml`.

## Minimal `lorrax.toml` {: #minimal }

```toml
[system]
coulomb_truncation = "none"     # "none" (3D bulk) or "slab" (2D)
kgrid              = [4, 4, 4]  # verified against WFN.h5 at startup

[gw]
calculation          = "qsgw"        # "g0w0" or "qsgw"
frequency_dependence = "tangential"  # full-frequency real-axis minimax (recommended)
number_bands         = 200           # total bands in chi0 and Sigma sums
nval                 = 8             # valence subset near VBM/E_F (skip deep semicore!)
ncond                = 24            # conduction bands above CBM/E_F
sigma_omega_range    = [-8.0, 8.0]   # eV relative to E_F/VBM (default: QP span +/- 2 eV)
broadening           = 0.25          # eV (eta); (w_max - w_min)/eta sets minimax nodes & Sigma runtime
sc                   = { max_iter = 6, tol_ev = 0.005 }
```

`[system]` — Shared across all drivers
{: .kw-group }

### `coulomb_truncation` {: .kw data-type="str" data-default="required" }
<span id="sys_dim"></span>Coulomb truncation geometry: `"none"` for 3D bulk, `"slab"` for 2D slabs with vacuum along $c$, or `"box"` for isolated 0D systems.

GWJAX supports `"none"` (3D bulk) and `"slab"` (2D slab) only—setting `"box"` (`sys_dim = 0`) or 1D stops GWJAX at startup (`GATE sys_dim_unsupported`), though `kin-ion` and `dipole` accept `"box"`. The chosen geometry enters $V_\bq$, $W$, and $V^{\mathrm H}$. The legacy integer alias `sys_dim` (`3`, `2`, `0`) is still accepted.
{: .kw-details }

`"none"` `"slab"` `"box"`
{: .kw-values }

### `kgrid` {: .kw data-type="int[3]" data-default="required" }
Monkhorst–Pack grid `[Nx, Ny, Nz]`, checked against `WFN.h5` at startup so that any mismatch stops the run immediately.

### `kshift` {: .kw data-type="float[3]" data-default="[0.0, 0.0, 0.0]" }
$\bk$-grid shift `[dx, dy, dz]`, verified against `WFN.h5` at startup.

### `wfn_file` {: .kw data-type="path" data-default="WFN.h5" }
Mean-field wavefunction in BerkeleyGW HDF5 format, resolved relative to the `lorrax.toml` directory.

### `pseudo_dir` {: .kw data-type="path" data-default="auto" }
Directory containing `*.upf` pseudopotentials, inherited by [kin-ion](../../utilities/kin-ion.md) and [dipole](../../utilities/dipole.md). Command-line `--pseudo_dir` on `kin-ion` and `--pseudo-dir` or `--pseudo_dir` on `dipole` take precedence.

### `verbose` {: .kw data-type="bool" data-default="false" }
Enables verbose diagnostic sections in `.out` reports, matching the `--verbose` flag.

`[gw]` — Required and core settings
{: .kw-group }

### `calculation` {: .kw data-type="str" data-default="required" }
<span id="qp_solver"></span><span id="self_consistent"></span>Quasiparticle solver: `"g0w0"` for a one-shot run or `"qsgw"` for quasiparticle self-consistency.

One-shot `"g0w0"` builds and diagonalizes the static Hermitian QP Hamiltonian once at DFT energies, whereas `"qsgw"` iterates the orbitals and Hamiltonian under Anderson mixing. Legacy INI names `qp_solver = one_shot_dft` and `self_consistent` remain supported.
{: .kw-details }

`"g0w0"` `"qsgw"`
{: .kw-values }

### `frequency_dependence` {: .kw data-type="str" data-default="required" }
<span id="compute_mode"></span>Frequency model for $W^c(z)$ (legacy `compute_mode`). See [Frequency treatments](../../theory/frequency-treatments.md).

`"tangential"` is the production full-frequency route for insulators, metals, and systems with broken time-reversal symmetry, while `"mpa"` selects the older elementwise multipole fit. `"gn_ppm"` and `"hl_ppm"` are plasmon-pole models for insulators only, with `"hl_ppm"` also requiring time-reversal symmetry. `"cd"` runs exact one-shot contour deformation and requires `head_correction = "off"`, `band_extrapolation = false`, and `linalg = "local"`. `"cohsex"` evaluates static screening on insulators, and `"hf"` (alias `"x_only"`) evaluates bare exchange alone.
{: .kw-details }

`"tangential"` `"gn_ppm"` `"hl_ppm"` `"mpa"` `"cd"` `"cohsex"` `"hf"`
{: .kw-values }

### `number_bands` {: .kw data-type="int" data-default="required" }
Total occupied plus empty bands in the $\chi^0$ and $\Sigma$ sums (legacy alias `nband`).

Choose this for $\chi^0$, which is not extrapolated, with $N \ge 2 n_{\mathrm{occ}}$ when band extrapolation is enabled. Keep at least one spare band in `WFN.h5` above `number_bands` so multiplet closure can be verified.
{: .kw-details }

### `number_bands_chi`, `number_bands_sigma` {: .kw data-type="int" data-default="number_bands" }
<span id="number_bands_chi"></span><span id="number_bands_sigma"></span>Independent top band counts for the $\chi^0$ and $\Sigma$ sums.

Setting either key to a value that conflicts with an explicit `number_bands` stops with an error. Both edges enforce strict multiplet closure within 1 meV.
{: .kw-details }

### `nval` {: .kw data-type="int" data-default="recommended" }
Number of valence bands below the VBM or $E_F$ in the requested QP window ($b_1 = n_{\mathrm{occ}} - n_{\mathrm{val}}$).

Specify an explicit frontier subset near the gap or Fermi level rather than requesting deep semicore states, which waste compute and stay pinned to DFT in QSGW under the default `sc.semicore = "auto"`. If you omit `nval` while setting `ncond`, LORRAX automatically selects every valence band in `WFN.h5`. Interior cuts that would split a degenerate multiplet expand automatically at each $\bk$-point, and the resolved ranges appear under `BAND WINDOWS` in `gwjax.out`.
{: .kw-details }

### `ncond` {: .kw data-type="int" data-default="required" }
<span id="number_bands_protected"></span>Number of conduction bands above the CBM or $E_F$ in the active QP window $[0, n_{\mathrm{occ}} + n_{\mathrm{cond}})$.

In QSGW this sets the top $b_3$ of the rotating QP matrix, while bands above it form a scissored tail. The outer edge $b_3$ must land on a clean multiplet boundary within 1 meV. Legacy decks may set `number_bands_protected` instead of `nval` and `ncond`, though combining both stops with an error.
{: .kw-details }

### `sigma_omega_range` {: .kw data-type="float[2]" data-default="QP span ± 2 eV" }
<span id="sigma_omega_min_ev"></span><span id="sigma_omega_max_ev"></span>Energy window `[min_ev, max_ev]` for $\Sigma(\omega)$ in eV relative to $E_F$ (or the DFT VBM/midgap).

When omitted, LORRAX sets the range automatically from the requested QP band energy span padded by 2 eV on both sides. In QSGW this acts as a minimum floor: under the default `sigma_out_of_grid = "cover"`, the range expands if an updated QP eigenvalue moves outside it. Scalar forms `sigma_omega_min_ev`, `sigma_omega_max_ev`, and `qp_window_ev` are also accepted.
{: .kw-details }

### `broadening` {: .kw data-type="float" data-default="0.25" }
<span id="sigma_regularization_ev"></span>Finite, positive retarded broadening $\eta$ of $\Sigma^c(\omega)$ in eV (legacy `sigma_regularization_ev`).

On crossing product windows, the minimax real-time quadrature node count scales proportionally to $(\omega_{\max} - \omega_{\min}) / \eta$. Widening `sigma_omega_range` or lowering `broadening` therefore increases $\Sigma$ runtime directly ([Time–frequency transforms](../../theory/time-frequency.md#windows)).
{: .kw-details }

`[gw]` — Optional common settings
{: .kw-group }

### `band_extrapolation` {: .kw data-type="bool" data-default="true" }
<span id="use_band_extrapolation"></span><span id="sigma_band_extrapolation"></span>Extrapolates the dynamic $\Sigma^c$ band sum past `number_bands_sigma` using three multiplet-clean brackets, requiring `number_bands_sigma` $\ge 2 n_{\mathrm{occ}}$ ([Band extrapolation](../../theory/band-extrapolation.md)). Band extrapolation is disabled automatically on static modes (`cohsex` and `hf`) and must be set to `false` for `cd`.

### `head_correction` {: .kw data-type="str" data-default="auto" }
Treatment of the singular $\bq \to 0$ Coulomb head ([the q → 0 head](../../theory/q0-head.md)).

`"auto"` or `"full"` includes the macroscopic head, wings, and body local-field fold, and also enables the four-current direct head on 4c `full_tangential` and the dressed head on `bse_ladder`. Setting `"off"` disables the head for debugging, while passing an HDF5 path supplies a dense-$\bk$ `dipole.h5` head on scalar insulator DFT runs (`head_dense_file`). Two geometry gates apply to `"full"`: `hl_ppm` requires 3D bulk (`GATE hl_head_3d_only`) unless `ppm_head_omega_h_ry` is set explicitly, and 2D slab metals refuse the scalar local-field head (`GATE slab_2d_scalar_metal_unsupported`; use `bispinor_route = "full_tangential"`, `head_correction = "off"`, or `"hf"`).
{: .kw-details }

`"auto"` `"full"` `"off"` `"<dense_dipole.h5>"`
{: .kw-values }

### `smearing` {: .kw data-type="float" data-default="unset" }
<span id="occ_smearing_width_ry"></span>Fermi–Dirac electronic temperature $k_B T$ in eV for metals (converted internally to `occ_smearing_width_ry`). It is required when `WFN.h5` has fractional occupations and disallowed on insulators ([Metals](../../theory/metals.md)).

### `restart` {: .kw data-type="str | bool" data-default="fresh" }
<span id="restart_1"></span>Controls reuse of `tmp/isdf_tensors_<N_mu>.h5` instead of refitting $\zeta$ and rebuilding $V_\bq$ ([Caches](dependencies.md#caches)).

`"auto"` reuses `tmp/isdf_tensors_<N_mu>.h5` when present and builds fresh otherwise, `"fresh"` or `false` always builds fresh, and `true` requires a matching bundle and stops on a mismatch.
{: .kw-details }

`"auto"` `"fresh"` `true` `false`
{: .kw-values }

### `screening` {: .kw data-type="str" data-default="rpa" }
<span id="screening_diagrams"></span>Diagrammatic channel for $W$: `"rpa"` (default) for standard RPA screening, or `"bse_ladder"` for electron–hole BSE ladder vertex corrections on time-reversal-symmetric insulating scalar or two-component decks.

Ladder screening supports both one-shot `"g0w0"` (`"tangential"`, `"cohsex"`, `"gn_ppm"`, `"mpa"`) and quasiparticle self-consistent `"qsgw"` ($\mathrm{QSG\hat{W}}$) under `"tangential"`, `"cohsex"`, and `"gn_ppm"`. Self-consistent `"bse_ladder"` refuses `"mpa"` (`GATE w_bse_mpa_sc_unimplemented`) and, when `head_correction = "full"`, requires `sc.head_update != "off"` (`GATE w_bse_sc_head_requires_velocity`). Both routes require an insulator, orbit-closed centroids, verified time-reversal symmetry, and `relativity != "4c"`, and keep the RPA $W(0)$ rung in `tmp/isdf_tensors_<N>.h5`. `"w_rpa_resolvent"` is also accepted for one-shot COHSEX and GN-PPM resolvent cross-checks ([Ladder vertex corrections](../../theory/ladder-w.md)).
{: .kw-details }

`"rpa"` `"bse_ladder"`
{: .kw-values }

### `relativity` {: .kw data-type="str" data-default="scalar / 2c" }
<span id="bispinor"></span><span id="bispinor_gw"></span>Spinor carrier: `"scalar"` or `"2c"` for standard charge-only GW, or `"4c"` for four-component kinetic-balance Dirac current with Pauli charge.

Four-component runs (legacy `bispinor = true`) require `centroids_file_current` and unrefined FFT-grid centroids. Pair `"4c"` with `bispinor_route` (legacy `bispinor_gw`): `"bare_transverse"` is the default static Breit exchange for time-reversal-invariant crystals, `"full_tangential"` adds full-frequency four-current screening under tangential RPA with `head_correction = "full"`, and `"full_static_cohsex"` runs a one-shot static cross-check requiring `coulomb_truncation = "slab"` when the head is enabled.
{: .kw-details }

`"scalar"` `"2c"` `"4c"`
{: .kw-values }

### `sc` {: .kw data-type="table" data-default="max_iter = 30, tol_ev = 1e-4" }
QSGW self-consistency inline table, such as `sc = { max_iter = 6, tol_ev = 0.005, semicore = "auto", head_update = "berry" }`:

- `max_iter` <span id="sc_max_iter"></span>(default `30`): Anderson iteration budget. Reaching the limit unconverged stops with an error while preserving per-map outputs.
- `tol_ev` <span id="sc_tol_ev"></span>(default `1e-4` eV): convergence threshold on $\max\lvert E^{\mathrm{out}} - E^{\mathrm{in}}\rvert$ across the QP matrix. Typical production values are `0.005`–`1e-3` eV.
- `semicore` <span id="sc_semicore"></span>(default `"auto"`): pins deep semicore bands `[1:b1]` to DFT under `"auto"` or `"dft"`, or updates them with $\Sigma$ at their QP energies under `"qp"`.
- `frozen_core_bands` <span id="sc_frozen_core_bands"></span>(default `0`): keeps the lowest $N$ bands at their DFT block while keeping them in all band sums.
- `initial_qp_rotations_file` <span id="sc_initial_qp_rotations_file"></span>(default `""`): warm-starts QSGW from an earlier `qp_wfn_rotations.h5`. A matching `sc_checkpoint.h5` in the same directory resumes Anderson history.
- `head_update` <span id="sc_head_update"></span>(default `"berry"` when available): sets how the $\bq \to 0$ head tracks each QSGW map among `"berry"`, `"parallel_transport"`, `"dft_velocity"`, `"interband_commutator"`, and `"off"`. `"berry"` uses Berry curvature from `parallel_transport.h5` for $[\mathbf{A}_\bk, \Sigma_\bk]$ and is selected automatically on tangential QSGW when that file exists. Under QSGW with `screening = "bse_ladder"` and `head_correction = "full"`, `"off"` is refused (`GATE w_bse_sc_head_requires_velocity`).

### `centroids_file` {: .kw data-type="path" data-default="auto-discovered" }
<span id="centroids_file_current"></span>ISDF centroid table from [centroids](../../utilities/centroids.md). It is discovered automatically when a single `centroids_frac_*.txt` or `centroids.txt` exists in the run directory, whereas multiple matches stop with an error. On `"4c"` runs, `centroids_file_current` (`centroids_frac_*_current.txt`) is discovered the same way.

### `kin_ion_file`, `parallel_transport_file` {: .kw data-type="path" data-default="kin_ion.h5, parallel_transport.h5" }
<span id="kin_ion_file"></span><span id="parallel_transport_file"></span>Paths relative to the deck directory for the kinetic plus ionic operator from [kin-ion](../../utilities/kin-ion.md) and the QSGW Berry curvature file from [dipole](../../utilities/dipole.md). `dipole.h5` is always read from the run directory. Optional DFT+U inputs `hubbard_input` and `hubbard_occupations`, along with `report_file` (default `"gwjax.out"`), are also placed under `[gw]`.

### `write_wfn_h5`, `write_restart_tensors`, `write_zeta_file` {: .kw data-type="bool" data-default="true, true, true" }
<span id="write_wfn_h5"></span><span id="write_restart_tensors"></span><span id="write_zeta_file"></span>Control whether to write `WFN_qp.h5` (skipped on symmetry-reduced one-shot runs), `tmp/isdf_tensors_<N_mu>.h5` (required by downstream BSE and downfolding runs), and `tmp/zeta_q.h5`.

Setting `write_zeta_file = false` skips writing `tmp/zeta_q.h5`—saving roughly 0.4–5 TB of scratch space on large grids—while keeping GW `restart = true`, `downfold`, and default `kgrid_fine` BSE working, because Stage 1 embeds the compact bare long-range channels `W0_lr_bare` directly in `tmp/isdf_tensors_<N_mu>.h5`. Keep `write_zeta_file = true` only when you need BerkeleyGW `epsmat`/`bsemat` export, `exciton_bands --vq-mode interp`, `bgw_metal_q0_treatment = "bgw_q0shift"` restarts, or legacy `w_head_densify = zeta` / in-memory static $W(0)$ rebuilds.
{: .kw-details }

## Expert overrides {: #expert }

Place any low-level GW override inside `[expert]` in `lorrax.toml`, or directly under `[cohsex]` in a legacy INI deck. Energies in `[expert]` are in Ry unless the key ends in `_ev`.

### Screening, tangential model, and PPM

| Key | Default | Role |
|---|---|---|
| <span id="sigma_w_accuracy"></span>`sigma_w_accuracy` | `"production"` | Tangential pole recipe tier: `production`, `compact`, `compact_narrow`, `optical`, `ordered_optical`, or `relaxed`. `relaxed` also sets an omitted `sigma_quadrature_eps` to `5e-4` ([Tangential W](../../theory/tangential-w.md#sup-line)). |
| <span id="sigma_w_qp_window_ev"></span>`sigma_w_qp_window_ev` | `"-2.5:2.5"` | Optical accuracy window in eV relative to $E_F$ for `optical` and `ordered_optical` ([optical pole prescription](../../theory/tangential-w.md#sup-line)). |
| <span id="sigma_w_support_sites_ev"></span>`sigma_w_support_sites_ev` | `""` | Debug override `"<line list> \| <imag list>"` in eV replacing the tangential support ladders. |
| <span id="minimax_target_error"></span>`minimax_target_error` | `1e-6` | Target accuracy for $\chi^0$ minimax rules: absolute in Ry⁻¹ for static and HL-probe, relative for GN-probe; ignored by tangential. |
| <span id="minimax_max_nodes"></span>`minimax_max_nodes` | `64` | Node cap for static and HL-probe $\chi^0$ rules. |
| <span id="screening_source"></span>`screening_source` | `"compute"` | `"compute"` for native $\chi^0$ and Dyson solves, or `"bgw_epsmat"` to import projected BerkeleyGW $W$ on one-shot COHSEX or GN-PPM with `restart = true`. |
| <span id="ladder_probe_chunk"></span>`ladder_probe_chunk` | `0` | Probe columns per block in ladder solves; `0` uses the automatic planner. |
| <span id="write_poles"></span>`write_poles` | `false` | Export tangential pole factors $\sqrt{2\Omega}\,b$ and $\Omega^2$ to `tmp/mpa/<label>_poles.h5`. |
| <span id="write_w"></span>`write_w` | `false` | Debug dump of the full tangential $W^c$ response bank, roughly 16 times larger than the pole export and unused by downstream drivers. |
| <span id="ppm_omega_p"></span>`ppm_omega_p` | `2.0` GN, `200` HL | Plasmon-pole probe frequency in Ry: imaginary $i\omega_p$ for GN-PPM, or real $\omega_p > \Delta_{\max}$ for HL-GPP. |
| <span id="ppm_invalid_mode"></span>`ppm_invalid_mode` | `"static_limit"` | Fallback for modes without a valid $\Omega^2$: `static_limit` matches BGW mode 3, `zero` matches mode 0, and `2ry` matches mode 2 using `ppm_fallback_omega` (default `2.0` Ry). |
| `ppm_head_omega_h_ry`, `screening_method` | computed, `"minimax"` | Optional PPM head-pole override in Ry; `screening_method` accepts only `"minimax"`. |

### Self-energy quadrature and band extrapolation

| Key | Default | Role |
|---|---|---|
| <span id="sigma_quadrature_eps"></span>`sigma_quadrature_eps` | `1e-4` | Certified error bound for every $\Sigma$ time–frequency rule ($\eta\lvert Q - 1/d\rvert \le \varepsilon$ on crossing windows). |
| <span id="sigma_omega_step_ev"></span>`sigma_omega_step_ev` | `0.25` | $\Sigma(\omega)$ grid spacing in eV; sampled densely only when `sigma_omega_grid_debug = true`. |
| <span id="sigma_out_of_grid"></span>`sigma_out_of_grid` | `"cover"` | QSGW evaluation outside `sigma_omega_range`: `cover` expands the range, `clamp` reads the edge, and `static` reads $\omega = 0$; the last two require explicit min and max. |
| <span id="sigma_omega_grid_debug"></span>`sigma_omega_grid_debug` | `false` | Debug option that evaluates the full $\Sigma^c(\omega)$ cube on the frequency grid instead of on shell. |
| `sigma_omega_patches_ev` | `""` | Custom `"lo:hi"` or coarse semicore `"lo:hi:eta"` energy patches in eV. |
| <span id="sigma_window_edge_factor"></span>`sigma_window_edge_factor` | `1.5` | Product-window margin (`factor * eta`); adds no extra broadening. |
| <span id="band_extrapolation_bracket_scheme"></span>`band_extrapolation_bracket_scheme` | `"total_fractions"` | Bracket selection scheme: `total_fractions` (70/85/100%), `conduction_fractions`, or `conduction_energy_midpoint`. |
| <span id="band_extrapolation_estimator"></span>`band_extrapolation_estimator` | `"spectral_shell"` | Extrapolation estimator (`spectral_shell` only), with optional `band_extrapolation_checkpoints`. |
| <span id="no_degen_averaging"></span>`no_degen_averaging`, <span id="degen_avg_tol_ry"></span>`degen_avg_tol_ry` | `false`, `1e-6` | Disable or adjust the tolerance in Ry for BerkeleyGW-style averaging of written $\Sigma$ diagonals over degenerate DFT states. |

### Contour deformation {: #cd }

Active only when `frequency_dependence = "cd"`, which sets <span id="sigma_frequency_integration"></span>`sigma_frequency_integration = "contour_deformation"` and `compute_mode = "mpa"` ([Contour deformation](../../theory/contour-deformation.md)).

| Key | Default | Role |
|---|---|---|
| <span id="cd_imaginary_nodes"></span>`cd_imaginary_nodes` | `96` | Gauss–Legendre nodes on the imaginary axis (at least 5). |
| <span id="cd_knot_step_ev"></span>`cd_knot_step_ev` | `0.0625` | Real-axis knot spacing $h$ in eV ($0 < h \le \eta/4$). |
| <span id="cd_residue_reach_ev"></span>`cd_residue_reach_ev` | `"auto"` | Extent of the real-axis knot line in eV; `"auto"` covers the largest active $\lvert E - E_l\rvert$. |
| <span id="cd_own_energy_band_min"></span>`cd_own_energy_band_min` | `1` | First 1-based band included in own-energy rows and `"auto"` reach; raise this to exclude semicore states. |
| <span id="cd_chi0_rule_tolerance"></span>`cd_chi0_rule_tolerance`, <span id="cd_chi0_rule_capacity"></span>`cd_chi0_rule_capacity` | `1e-8`, `1088` | Relative tolerance and maximum node count for CD $\chi^0$ response-bank rules. |
| <span id="cd_chi0_band_windows"></span>`cd_chi0_band_windows`, <span id="cd_chi0_remote_margin_ev"></span>`cd_chi0_remote_margin_ev` | `"off"`, `4.0` | Split CD pair space into crossing and remote windows on insulators (`"auto"`) and set the remote margin in eV. |
| <span id="cd_chi0_rules_file"></span>`cd_chi0_rules_file` | `""` | Precomputed $\chi^0$ rule pickle from `gw.cd.chi0_rules`, resolved against the working directory. |
| <span id="cd_checkpoint"></span>`cd_checkpoint` | `"off"` | Per-chunk accumulator checkpoint `tmp/cd_checkpoint.h5`: `off`, `write`, or `resume`. |
| <span id="cd_knot_chunk"></span>`cd_knot_chunk`, <span id="cd_band_tile"></span>`cd_band_tile` | `0`, `0` | Streamed knot chunk and $l$-sum band tile; `0` lets the automatic planner choose. |

### Head, Coulomb, QSGW, and four-current overrides

| Key | Default | Role |
|---|---|---|
| <span id="wcoul0_source"></span>`wcoul0_source` | `"s_tensor"` | Direct head source: `"s_tensor"` from `dipole.h5`, or `"epshead"` from static `eps0mat.h5`. |
| <span id="vhead"></span>`vhead`, <span id="whead_0freq"></span>`whead_0freq`, <span id="whead_imfreq"></span>`whead_imfreq` | computed | Manual overrides for the bare head, static screened head $W_h(0)$, and GN probe head $W_h(i\omega_p)$. |
| `head_dense_file`, `head_minibz_average`, `wcoul0_eta` | `""`, `false`, `0.0` | Dense-$\bk$ scalar DFT head file, mini-BZ cell-average head (which must match fine-grid BSE), and head broadening in Ry. Metallic head runs also accept `head_drude_gamma0_ev`, `head_drude_gamma_width_ev`, `bgw_metal_q0_treatment` (default `"exact"`; `"bgw_q0shift"` requires `frequency_dependence = "mpa"`, `GATE bgw_q0shift_requires_mpa`), and `bgw_metal_q0_vector`. |
| <span id="bare_coulomb_cutoff"></span>`bare_coulomb_cutoff`, `zeta_cutoff` | WFN `ecutwfc` | G-sphere cutoffs in Ry for $V_\bq$ and $\zeta_{\bq\mu}(\bG)$, ordered as `bare_coulomb_cutoff <= zeta_cutoff <= density cutoff`. |
| <span id="screened_coulomb_cutoff"></span>`screened_coulomb_cutoff` | unset (refused) | Refused in GWJAX (`GATE screened_coulomb_cutoff_unwired`); use `zeta_cutoff` / `bare_coulomb_cutoff` for GW or `[epsmat] epsmat_ecut` for BerkeleyGW export. |
| `zeta_rcond`, `zeta_nband` | `1e-8`, top band | Charge $\zeta$ Gram pseudo-inverse cutoff and optional narrowed $\zeta$-fit band ceiling. |
| <span id="mc_average_vcoul_body"></span>`mc_average_vcoul_body` | `true` | Monte Carlo mini-BZ average of $v(\bq+\bG)$ at every $\bq \neq 0$; see also `mc_average_placement` (`off` or `bgw`) and `mc_average_placement_vcoul`. |
| <span id="use_bgw_vcoul"></span>`use_bgw_vcoul`, <span id="bgw_vcoul_file"></span>`bgw_vcoul_file`, <span id="bgw_vcoul_sym_wfn"></span>`bgw_vcoul_sym_wfn` | `false`, `""`, `""` | Read $v(\bq,\bG)$ from a BerkeleyGW `vcoul` file for cross-code comparisons only. |
| <span id="density_self_consistent"></span>`density_self_consistent` | `true` (QSGW) | Rebuild $V^{\mathrm H}$ from rotated QP orbitals on every QSGW map; `false` is disallowed on four-component runs. |
| <span id="sc_accelerator"></span>`sc_accelerator`, <span id="sc_history_depth"></span>`sc_history_depth`, <span id="sc_on_ibz"></span>`sc_on_ibz`, <span id="sc_dump_dir"></span>`sc_dump_dir` | `"anderson"`, `20`, `true`, `""` | QSGW Anderson accelerator (`anderson` only), history depth, IBZ storage for $H$, $E$, and $U$, and diagnostic dump directory. |
| <span id="occ_broadening"></span>`occ_broadening`, `occupation_clamp_tol` | `0.0`, `1e-8` | Methfessel–Paxton smearing in eV for the QSGW insulator velocity head, and snap tolerance for metallic occupations near 0 or 1. |
| `bispinor_transverse_hartree`, `bispinor_transverse_exchange`, `bispinor_transverse_exchange_skip_bands`, `bispinor_semicore_fold`, `static_gauge_hall_file`, `sigma_lorentz_debug_output` | `true`, `true`, `0`, `false`, `""`, `false` | Four-current channel switches, Hall pseudovector file, and per-map Lorentz matrix debug dumps. |

### Runtime, storage, and shared driver overrides

| Key | Default | Role |
|---|---|---|
| <span id="linalg"></span>`linalg` | `"local"` | Dense linear algebra routing: `local`, `distributed`, or `auto` ([clusters](../../using/clusters.md#linalg)). Changes no result and does not invalidate a restart. |
| <span id="memory_per_device_gb"></span>`memory_per_device_gb` | `0.0` | Per-device planning budget in decimal GB (`0` auto-detects). Positive values can lower the automatic budget, but they do not act as a hard allocator limit or guarantee that the smallest batch fits. |
| <span id="restart_q_storage"></span>`restart_q_storage`, <span id="qp_rotations_k_storage"></span>`qp_rotations_k_storage` | `"auto"`, `"auto"` | Wedge versus full-BZ storage: `auto` or `ibz` for `tmp/isdf_tensors_<N>.h5`, and `auto`, `ibz`, or `full` for `qp_wfn_rotations.h5`. |
| `write_qsgw_datasets` | `false` | Add `sigma_xc_qsgw_kij_ev` to `sigma_mnk.h5`. |
| `sigma_diag_file`, `eqp0_file`, `eqp1_file`, `sigma_omega_h5_file`, `sigma_freq_debug_output`, `sigma_freq_debug_file` | standard names | Override default output filenames or enable `sigma_freq_debug.dat`. |
| `vq_g_chunk_size`, `gamma_contract_mode`, `ecutrho`, `htransform_qr_eps` | `0`, `"take"`, `ecutwfc`, `1e-3` | $V_\bq$ G-tile size, spinor contraction variant, preprocessor density cutoff, and rank cutoff of the `htransform` nodal basis. |

### Strict validation gates

Incompatible combinations stop before Stage 1 with a named gate rather than silently ignoring a key or applying an uncalibrated formula:

| Gate | Trigger | Fix |
|---|---|---|
| `screened_coulomb_cutoff_unwired` | `screened_coulomb_cutoff` set in GWJAX | Remove it; use `zeta_cutoff` / `bare_coulomb_cutoff` (or `[epsmat] epsmat_ecut`). |
| `sys_dim_unsupported` | `coulomb_truncation = "box"` (`sys_dim = 0`) or 1D in GWJAX | Use `"none"` (3D) or `"slab"` (2D). |
| `hl_head_3d_only` | `hl_ppm` with `head_correction = "full"` on 2D slab | Use `gn_ppm` or `tangential`, set `ppm_head_omega_h_ry`, or set `head_correction = "off"`. |
| `slab_2d_scalar_metal_unsupported` | 2D slab metal with scalar local-field `head_correction = "full"` | Use `bispinor_route = "full_tangential"`, `head_correction = "off"`, or `"hf"`. |
| `bgw_q0shift_requires_mpa` | `bgw_metal_q0_treatment = "bgw_q0shift"` outside `mpa` | Use `frequency_dependence = "mpa"` or set `bgw_metal_q0_treatment = "exact"`. |
| `w_bse_mpa_sc_unimplemented` | `calculation = "qsgw"` + `screening = "bse_ladder"` + `mpa` | Switch to `"tangential"` (or `"cohsex"` / `"gn_ppm"`). |
| `w_bse_sc_head_requires_velocity` | QSGW `bse_ladder` with `head_correction = "full"` and `sc.head_update = "off"` | Enable a velocity head update (`"berry"`, `"interband_commutator"`, or `"dft_velocity"`) or set `head_correction = "off"`. |

## Retired and deprecated keys {: #retired }

Deprecated legacy INI aliases still parse with a note, though setting one alongside a conflicting modern key stops with an error:

| Legacy INI key | Modern `lorrax.toml` key |
|---|---|
| `nband` | `number_bands` |
| `do_screened = false` | `frequency_dependence = "hf"` |
| `use_ppm_sigma`, `ppm_model` | `frequency_dependence = "gn_ppm"` or `"hl_ppm"` |
| `self_consistent`, `sigma_at_dft_energies` | `calculation` |
| `sigma_band_extrapolation` | `band_extrapolation` |
| `do_G0` | `head_correction` |

The legacy keys `zeta_ridge = 0.0` and <span id="sc_mixing"></span>`sc_mixing = 1.0` parse only at their default values and stop with an error otherwise, while `chunk_size`, `output_file`, and `eqp_output_file` are ignored with a warning.

The following removed keys and enum values stop immediately at startup and should be deleted from old decks:

- **Removed solver and chunking keys:** `distributed_zeta_solve`, `distributed_cholesky`, `distributed_lu`, `w_dyson_solver`, `distrib_la_batched_route`, `charge_zeta_solve`, `transverse_zeta_solve`, `eigh_backend`, `sc_eigh`, and `use_low_mem_eigh` are replaced by `linalg`. `band_chunk_size`, `low_mem_bands`, `r_chunk_size`, and `gflat_chunk_size` are replaced by `memory_per_device_gb`.
- **Removed quadrature, eqp2, and legacy I/O keys:** `ppm_sigma_*`, `mpa_sigma_*`, `sigma_quadrature_reduction_*`, `sigma_regularization_floor_ev`, `occ_smearing_family`, `use_shipped_minimax_tables`, `regenerate_minimax_tables`, `sigma_quadrature_cache_dir`, `write_eqp2`, `eqp2_*`, `htransform_rank_multiplier`, `htransform_qrcp_seed`, `slab_io`, `use_ffi_io`, `gspace_mode`, `hartree_source`, `bispinor_tt_head_correction`, `transverse_zeta_rcond`, `strict_keys`, `sc_exact_degeneracy_tol_ev`, `sc_tail_fit`, `sc_buffer_*`, `sigma_at_dft_extrapolate`, and `occupation_window_threshold`.
- **Removed enum values:** `qp_solver = fixed_point`, `sc_accelerator = rcrop | linear`, `band_extrapolation_estimator = band_index_only`, `screening_method = ctsp`, `ppm_invalid_mode = imaginary`, `head_correction = no_local_fields`, and `bispinor_gw = charge_hall_cubature | pauli_reference_bare_transverse | isometric_kinetic_balance_bare_transverse`.
