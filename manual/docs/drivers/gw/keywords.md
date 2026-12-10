---
driver: gw
page: keywords
---

# Input keywords

`gw.gw_jax` Every key in `lorrax.toml` read by the GW driver and its preprocessors.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="keywords"></div>

One `lorrax.toml` file drives `kin-ion`, `dipole`, `gw.gw_jax`, `bse`, and `htransform` through clean tables (`[system]`, `[gw]`, `[expert]`, etc.). Unknown tables, top-level keys outside a table, and unknown keys stop with an error. Legacy `[cohsex]` INI decks remain supported and convert automatically with `python -m common.deck_toml gw.in -o lorrax.toml`.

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
<span id="sys_dim"></span>Coulomb truncation geometry: `"none"` (3D bulk, `sys_dim = 3`), `"slab"` (2D with vacuum along $c$, `sys_dim = 2`), or `"box"` (0D, `sys_dim = 0`).

GW currently supports `"none"` and `"slab"`; `"box"` is accepted by `kin-ion` and `dipole`. Enters $V_\bq$, $W$, and $V^{\mathrm H}$. Legacy alias `sys_dim` is accepted.
{: .kw-details }

`"none"` `"slab"` `"box"`
{: .kw-values }

### `kgrid` {: .kw data-type="int[3]" data-default="required" }
Monkhorst–Pack grid `[Nx, Ny, Nz]`, checked against `WFN.h5` at startup. Mismatches stop with an error.

### `kshift` {: .kw data-type="float[3]" data-default="[0.0, 0.0, 0.0]" }
$\bk$-grid shift `[dx, dy, dz]`, verified against `WFN.h5` at startup.

### `wfn_file` {: .kw data-type="path" data-default="WFN.h5" }
Mean-field wavefunction in BerkeleyGW HDF5 format, resolved relative to the `lorrax.toml` directory.

### `pseudo_dir` {: .kw data-type="path" data-default="auto" }
Directory containing `*.upf` pseudopotentials, inherited by [kin-ion](../../utilities/kin-ion.md) and [dipole](../../utilities/dipole.md) (overridden by CLI `--pseudo_dir` on `kin-ion`, or `--pseudo-dir` / `--pseudo_dir` on `dipole`).

### `verbose` {: .kw data-type="bool" data-default="false" }
Enables verbose diagnostic sections in `.out` reports (same as `--verbose`).

`[gw]` — Required & core settings
{: .kw-group }

### `calculation` {: .kw data-type="str" data-default="required" }
<span id="qp_solver"></span><span id="self_consistent"></span>Quasiparticle solver: `"g0w0"` (one-shot diagonalization of the Hermitian QP Hamiltonian at DFT energies; legacy `qp_solver = one_shot_dft`) or `"qsgw"` (self-consistent Anderson loop; legacy `qp_solver = self_consistent`).

`"g0w0"` `"qsgw"`
{: .kw-values }

### `frequency_dependence` {: .kw data-type="str" data-default="required" }
<span id="compute_mode"></span>Frequency model for $W^c(z)$ (legacy `compute_mode`). See [Frequency treatments](../../theory/frequency-treatments.md).

`"tangential"` is the production full-frequency route for insulators, metals, and broken-TR systems (`"mpa"` selects the legacy elementwise multipole fit instead). `"gn_ppm"` and `"hl_ppm"` are plasmon-pole models (insulators only; `"hl_ppm"` also requires time reversal). `"cd"` runs exact contour deformation (one-shot only, `head_correction = "off"`, `band_extrapolation = false`, `linalg = "local"`). `"cohsex"` is static (insulators only) and `"hf"` (`"x_only"`) evaluates bare exchange.
{: .kw-details }

`"tangential"` `"gn_ppm"` `"hl_ppm"` `"mpa"` `"cd"` `"cohsex"` `"hf"`
{: .kw-values }

### `number_bands` {: .kw data-type="int" data-default="required" }
Total empty + occupied bands in the $\chi^0$ and $\Sigma$ sums (legacy alias `nband`).

Choose this for $\chi^0$, which is never extrapolated, with $N \ge 2 n_{\mathrm{occ}}$ when band extrapolation is on. Keep at least one spare band in `WFN.h5` above `number_bands` so multiplet closure can be verified.
{: .kw-details }

### `number_bands_chi`, `number_bands_sigma` {: .kw data-type="int" data-default="number_bands" }
<span id="number_bands_chi"></span><span id="number_bands_sigma"></span>Independent top band counts for the $\chi^0$ and $\Sigma$ sums.

Setting either key to a value that conflicts with an explicit `number_bands` raises an error. Both edges enforce strict multiplet closure (1 meV tolerance).
{: .kw-details }

### `nval` {: .kw data-type="int" data-default="recommended" }
Number of valence bands below VBM/$E_F$ in the requested QP window ($b_1 = n_{\mathrm{occ}} - n_{\mathrm{val}}$).

Always specify an explicit valence subset near the gap or $E_F$: including deep semicore states wastes compute (and in QSGW deep semicore states stay pinned to DFT under default `sc.semicore = "auto"`). If you omit `nval` while setting `ncond`, LORRAX automatically selects every valence band in `WFN.h5`. Interior cuts that split a degenerate multiplet at any $\bk$-point are automatically expanded to keep the multiplet intact, and the actual windows are reported under `BAND WINDOWS` in `gwjax.out`.
{: .kw-details }

### `ncond` {: .kw data-type="int" data-default="required" }
<span id="number_bands_protected"></span>Number of conduction bands above CBM/$E_F$ in the active QP window $[0, n_{\mathrm{occ}} + n_{\mathrm{cond}})$.

In QSGW this sets the rotating QP matrix size ($b_3$); bands above it form a scissored tail. The outer edge $b_3$ must land on a clean multiplet boundary (1 meV tolerance). Legacy decks may set `number_bands_protected` instead of `nval`/`ncond` (combining both raises an error).
{: .kw-details }

### `sigma_omega_range` {: .kw data-type="float[2]" data-default="QP span ± 2 eV" }
<span id="sigma_omega_min_ev"></span><span id="sigma_omega_max_ev"></span>Energy window `[min_ev, max_ev]` for $\Sigma(\omega)$ in eV relative to $E_F$ (or DFT VBM/midgap).

When omitted, LORRAX sets the range automatically from the requested QP band energy span padded by 2 eV on both sides. In QSGW this acts as a minimum floor; under default `sigma_out_of_grid = "cover"`, the range expands if a requested QP eigenvalue moves outside it. Scalar forms `sigma_omega_min_ev` / `sigma_omega_max_ev` and `qp_window_ev` are also accepted.
{: .kw-details }

### `broadening` {: .kw data-type="float" data-default="0.25" }
<span id="sigma_regularization_ev"></span>Retarded broadening $\eta$ of $\Sigma^c(\omega)$ in eV (legacy `sigma_regularization_ev`; must be finite and positive).

On crossing product windows the minimax real-time quadrature node count scales proportionally to $(\omega_{\max} - \omega_{\min}) / \eta$, so widening `sigma_omega_range` or shrinking `broadening` directly increases $\Sigma$ runtime ([Time–frequency transforms §4](../../theory/time-frequency.md#windows)).
{: .kw-details }

`[gw]` — Optional common settings
{: .kw-group }

### `band_extrapolation` {: .kw data-type="bool" data-default="true" }
<span id="use_band_extrapolation"></span><span id="sigma_band_extrapolation"></span>Extrapolates the dynamic $\Sigma^c$ band sum past `number_bands_sigma` using three multiplet-clean brackets ([Band extrapolation](../../theory/band-extrapolation.md)). Requires `number_bands_sigma` $\ge 2 n_{\mathrm{occ}}$. Auto-disabled on static modes (`cohsex`, `hf`); set `false` for `cd`.

### `head_correction` {: .kw data-type="str" data-default="auto" }
Treatment of the singular $\bq \to 0$ head ([the q → 0 head](../../theory/q0-head.md)).

`"auto"` / `"full"` includes the macroscopic head, wings, and body fold (also supported on 4c `full_tangential` as the four-current direct head and on `bse_ladder`). `"off"` skips the head for debugging. Passing a `.h5` file path enables a dense-$\bk$ `dipole.h5` head on scalar insulator DFT runs (`head_dense_file`).
{: .kw-details }

`"auto"` `"full"` `"off"` `"<dense_dipole.h5>"`
{: .kw-values }

### `smearing` {: .kw data-type="float" data-default="unset" }
<span id="occ_smearing_width_ry"></span>Fermi–Dirac electronic temperature $k_B T$ in eV for metals (converted to internal `occ_smearing_width_ry`). Required when `WFN.h5` has fractional occupations; disallowed on insulators ([Metals](../../theory/metals.md)).

### `restart` {: .kw data-type="str | bool" data-default="fresh" }
<span id="restart_1"></span>Controls reuse of `tmp/isdf_tensors_<N_mu>.h5` instead of refitting $\zeta$ and rebuilding $V_\bq$ ([Caches](dependencies.md#caches)).

`"auto"` reuses `tmp/isdf_tensors_<N_mu>.h5` if present and builds fresh otherwise; `"fresh"` / `false` always builds fresh; `true` requires a matching bundle and raises an error on mismatch.
{: .kw-details }

`"auto"` `"fresh"` `true` `false`
{: .kw-values }

### `screening` {: .kw data-type="str" data-default="RPA (omitted)" }
<span id="screening_diagrams"></span>Diagrammatic channel for $W$. Omit for standard RPA (`w_rpa`), or set `"bse_ladder"` for one-shot BSE ladder vertex corrections on time-reversal-symmetric scalar/2c decks (`"w_rpa_resolvent"` is also supported under COHSEX/GN-PPM).

Ladder screening requires an orbit-closed centroid set, is one-shot only (not QSGW or 4c), and keeps the RPA $W(0)$ rung in `tmp/isdf_tensors_<N>.h5` ([Ladder vertex corrections](../../theory/ladder-w.md)).
{: .kw-details }

`"bse_ladder"` `"w_rpa_resolvent"`
{: .kw-values }

### `relativity` {: .kw data-type="str" data-default="scalar / 2c" }
<span id="bispinor"></span><span id="bispinor_gw"></span>Spinor carrier: `"scalar"` / `"2c"` (standard charge-only GW) or `"4c"` (four-component kinetic-balance Dirac current + Pauli charge; legacy `bispinor = true`, requires `centroids_file_current` and unrefined centroids).

Pair `"4c"` with `bispinor_route` (legacy `bispinor_gw`): `"bare_transverse"` (default; static Breit exchange, ideal for TR-invariant systems), `"full_tangential"` (full-frequency 4-current screening; requires `frequency_dependence = "tangential"` and RPA screening; supports `head_correction = "full"`), or `"full_static_cohsex"` (one-shot static cross-check; `coulomb_truncation = "slab"` when head is on).
{: .kw-details }

`"scalar"` `"2c"` `"4c"`
{: .kw-values }

### `sc` {: .kw data-type="table" data-default="{ max_iter = 30, tol_ev = 1e-4 }" }
QSGW self-consistency inline table, e.g. `sc = { max_iter = 6, tol_ev = 0.005, semicore = "auto", head_update = "berry" }`:

- `max_iter` <span id="sc_max_iter"></span>(default `30`): Anderson iteration budget; reaching it unconverged stops with an error while keeping per-map outputs.
- `tol_ev` <span id="sc_tol_ev"></span>(default `1e-4` eV; `0.005`–`1e-3` eV is typical in production): $\max\lvert E^{\mathrm{out}} - E^{\mathrm{in}}\rvert$ threshold across the QP matrix.
- `semicore` <span id="sc_semicore"></span>(`"auto"` / `"dft"`, or `"qp"`): pins deep semicore bands `[1:b1]` to DFT by default, or updates them with $\Sigma$ at their QP energies.
- `frozen_core_bands` <span id="sc_frozen_core_bands"></span>(default `0`): lowest $N$ bands kept at their DFT block while staying in band sums.
- `initial_qp_rotations_file` <span id="sc_initial_qp_rotations_file"></span>(default `""`): warm-start from `qp_wfn_rotations.h5` (an adjacent `sc_checkpoint.h5` resumes Anderson history).
- `head_update` <span id="sc_head_update"></span>(`"berry"` / `"parallel_transport"`, `"dft_velocity"`, `"interband_commutator"`, `"off"`): how the $\bq \to 0$ head tracks each QSGW map; `"berry"` uses Berry curvature (`parallel_transport.h5`) for $[\mathbf{A}_\bk, \Sigma_\bk]$ and is chosen automatically on tangential QSGW when `parallel_transport.h5` exists.

### `centroids_file` {: .kw data-type="path" data-default="auto-discovered" }
<span id="centroids_file_current"></span>ISDF centroid table from [centroids](../../utilities/centroids.md). Auto-discovered when a single `centroids_frac_*.txt` (or `centroids.txt`) exists in the run directory; multiple matches raise an error. On `"4c"` runs, `centroids_file_current` (`centroids_frac_*_current.txt`) is discovered the same way.

### `kin_ion_file`, `parallel_transport_file` {: .kw data-type="path" data-default="kin_ion.h5, parallel_transport.h5" }
<span id="kin_ion_file"></span>Paths relative to the deck directory for the kinetic+ionic operator ([kin-ion](../../utilities/kin-ion.md)) and QSGW Berry curvature file ([dipole](../../utilities/dipole.md)). `dipole.h5` is always read from the run directory. Optional DFT+U inputs `hubbard_input` and `hubbard_occupations`, and `report_file` (`"gwjax.out"`), are also set under `[gw]`.

### `write_wfn_h5`, `write_restart_tensors` {: .kw data-type="bool" data-default="true, true" }
<span id="write_wfn_h5"></span><span id="write_restart_tensors"></span>Control writing `WFN_qp.h5` (skipped on symmetry-reduced one-shot runs) and `tmp/isdf_tensors_<N_mu>.h5` (required by downstream BSE/downfolding).

## Expert overrides {: #expert }

Place any low-level `gw_config` override inside `[expert]` in `lorrax.toml` (or directly under `[cohsex]` in legacy INI). Energies in `[expert]` are in Ry unless the key ends in `_ev`.

### Screening, tangential model & PPM

| Key | Default | Role |
|---|---|---|
| <span id="sigma_w_accuracy"></span>`sigma_w_accuracy` | `"production"` | Tangential pole recipe tier: `production`, `compact`, `compact_narrow`, `optical`, `ordered_optical`, `relaxed` (`relaxed` sets omitted `sigma_quadrature_eps = 5e-4`; [Tangential W](../../theory/tangential-w.md#sup-line)). |
| <span id="sigma_w_qp_window_ev"></span>`sigma_w_qp_window_ev` | `"-2.5:2.5"` | Optical accuracy window (eV rel. $E_F$) for `optical` / `ordered_optical` ([optical pole prescription](../../theory/tangential-w.md#sup-line)). |
| <span id="sigma_w_support_sites_ev"></span>`sigma_w_support_sites_ev` | `""` | Debug override `"<line list> \| <imag list>"` (eV) replacing tangential support ladders. |
| <span id="minimax_target_error"></span>`minimax_target_error` | `1e-6` | Target error for static/HL (abs. Ry⁻¹) and GN (rel.) $\chi^0$ minimax rules; ignored by tangential. |
| <span id="minimax_max_nodes"></span>`minimax_max_nodes` | `64` | Node cap for static and HL-probe $\chi^0$ rules. |
| <span id="screening_source"></span>`screening_source` | `"compute"` | `"compute"` (native $\chi^0$/Dyson) or `"bgw_epsmat"` (import projected BerkeleyGW $W$; COHSEX/GN-PPM one-shot with `restart = true`). |
| <span id="ladder_probe_chunk"></span>`ladder_probe_chunk` | `0` | Probe columns per block in ladder solves (`0` = automatic planner). |
| <span id="write_poles"></span>`write_poles` | `false` | Export tangential pole factors $\sqrt{2\Omega}\,b$ and $\Omega^2$ to `tmp/mpa/<label>_poles.h5`. |
| <span id="write_w"></span>`write_w` | `false` | Debug dump of the full tangential $W^c$ response bank (`~16x` larger; unused by BSE). |
| <span id="ppm_omega_p"></span>`ppm_omega_p` | `2.0` GN, `200` HL | Plasmon-pole probe frequency (Ry): $i\omega_p$ for GN-PPM, real $\omega_p > \Delta_{\max}$ for HL-GPP. |
| <span id="ppm_invalid_mode"></span>`ppm_invalid_mode` | `"static_limit"` | Fallback for invalid $\Omega^2$ modes: `static_limit` (BGW mode 3), `zero` (mode 0), `2ry` (mode 2; uses `ppm_fallback_omega`, default `2.0` Ry). |
| `ppm_head_omega_h_ry`, `screening_method` | computed, `"minimax"` | Optional PPM head-pole override (Ry); `screening_method` only accepts `"minimax"`. |

### Self-energy quadrature & band extrapolation

| Key | Default | Role |
|---|---|---|
| <span id="sigma_quadrature_eps"></span>`sigma_quadrature_eps` | `1e-4` | Certified error bound for every $\Sigma$ time–frequency rule ($\eta\lvert Q - 1/d\rvert \le \varepsilon$ on crossing windows). |
| <span id="sigma_omega_step_ev"></span>`sigma_omega_step_ev` | `0.25` | $\Sigma(\omega)$ grid step (eV); only sampled densely when `sigma_omega_grid_debug = true`. |
| <span id="sigma_out_of_grid"></span>`sigma_out_of_grid` | `"cover"` | QSGW read outside `sigma_omega_range`: `cover` (expand), `clamp` (edge), or `static` ($\omega = 0$; last two require explicit min/max). |
| <span id="sigma_omega_grid_debug"></span>`sigma_omega_grid_debug` | `false` | Debug: evaluate full $\Sigma^c(\omega)$ cube on the grid instead of on-shell. |
| `sigma_omega_patches_ev` | `""` | Custom `"lo:hi"` or coarse semicore `"lo:hi:eta"` energy patches (eV). |
| <span id="sigma_window_edge_factor"></span>`sigma_window_edge_factor` | `1.5` | Product-window margin (`factor * eta`); adds no extra broadening. |
| <span id="band_extrapolation_bracket_scheme"></span>`band_extrapolation_bracket_scheme` | `"total_fractions"` | Bracket scheme: `total_fractions` (70/85/100%), `conduction_fractions`, or `conduction_energy_midpoint`. |
| <span id="band_extrapolation_estimator"></span>`band_extrapolation_estimator` | `"spectral_shell"` | Extrapolation estimator (`spectral_shell` only); optional `band_extrapolation_checkpoints`. |
| <span id="no_degen_averaging"></span>`no_degen_averaging`, <span id="degen_avg_tol_ry"></span>`degen_avg_tol_ry` | `false`, `1e-6` | Disable or adjust tolerance (Ry) for BerkeleyGW-style averaging of written $\Sigma$ diagonals over degenerate DFT states. |

### Contour deformation {: #cd }

Active only when `frequency_dependence = "cd"` (sets <span id="sigma_frequency_integration"></span>`sigma_frequency_integration = "contour_deformation"` and `compute_mode = "mpa"`; [Contour deformation](../../theory/contour-deformation.md)).

| Key | Default | Role |
|---|---|---|
| <span id="cd_imaginary_nodes"></span>`cd_imaginary_nodes` | `96` | Gauss–Legendre nodes on the imaginary axis ($\ge 5$). |
| <span id="cd_knot_step_ev"></span>`cd_knot_step_ev` | `0.0625` | Real-axis knot spacing $h$ (eV, $0 < h \le \eta/4$). |
| <span id="cd_residue_reach_ev"></span>`cd_residue_reach_ev` | `"auto"` | Extent of the real-axis knot line (eV); `"auto"` covers the largest active $\lvert E - E_l\rvert$. |
| <span id="cd_own_energy_band_min"></span>`cd_own_energy_band_min` | `1` | First 1-based band included in own-energy rows and `"auto"` reach (raise to exclude semicore). |
| <span id="cd_chi0_rule_tolerance"></span>`cd_chi0_rule_tolerance`, <span id="cd_chi0_rule_capacity"></span>`cd_chi0_rule_capacity` | `1e-8`, `1088` | Relative tolerance and max node count for CD $\chi^0$ response-bank rules. |
| <span id="cd_chi0_band_windows"></span>`cd_chi0_band_windows`, <span id="cd_chi0_remote_margin_ev"></span>`cd_chi0_remote_margin_ev` | `"off"`, `4.0` | Split CD pair space into crossing/remote windows (`"auto"`, insulators only) and remote margin (eV). |
| <span id="cd_chi0_rules_file"></span>`cd_chi0_rules_file` | `""` | Precomputed $\chi^0$ rule pickle from `gw.cd.chi0_rules` (resolved against working directory). |
| <span id="cd_checkpoint"></span>`cd_checkpoint` | `"off"` | Per-chunk accumulator checkpoint `tmp/cd_checkpoint.h5` (`off`, `write`, `resume`). |
| <span id="cd_knot_chunk"></span>`cd_knot_chunk`, <span id="cd_band_tile"></span>`cd_band_tile` | `0`, `0` | Streamed knot chunk and $l$-sum band tile (`0` = automatic planner). |

### Head, Coulomb, QSGW & four-current overrides

| Key | Default | Role |
|---|---|---|
| <span id="wcoul0_source"></span>`wcoul0_source` | `"s_tensor"` | Direct head source: `"s_tensor"` (`dipole.h5`) or `"epshead"` (static `eps0mat.h5`). |
| <span id="vhead"></span>`vhead`, <span id="whead_0freq"></span>`whead_0freq`, <span id="whead_imfreq"></span>`whead_imfreq` | computed | Manual overrides for bare head, static screened head $W_h(0)$, and GN probe head $W_h(i\omega_p)$. |
| `head_dense_file`, `head_minibz_average`, `wcoul0_eta` | `""`, `false`, `0.0` | Dense-$\bk$ scalar DFT head file; mini-BZ cell-average head (must match fine-grid BSE); head broadening (Ry). Also `head_drude_gamma0_ev`, `head_drude_gamma_width_ev`, `bgw_metal_q0_treatment` (`"exact"`), `bgw_metal_q0_vector`. |
| <span id="bare_coulomb_cutoff"></span>`bare_coulomb_cutoff`, `zeta_cutoff` | WFN `ecutwfc` | G-sphere cutoffs (Ry) for $V_\bq$ and $\zeta_{\bq\mu}(\bG)$ (`bare_coulomb_cutoff <= zeta_cutoff <= density cutoff`). |
| <span id="screened_coulomb_cutoff"></span>`screened_coulomb_cutoff` | WFN `ecutwfc` | Unused legacy key (kept for schema compatibility). |
| `zeta_rcond`, `zeta_nband` | `1e-8`, top band | Charge $\zeta$ Gram pseudo-inverse cutoff and optional narrowed $\zeta$-fit band ceiling. |
| <span id="mc_average_vcoul_body"></span>`mc_average_vcoul_body` | `true` | Monte Carlo mini-BZ average of $v(\bq+\bG)$ at every $\bq \neq 0$; see also `mc_average_placement` (`off`/`bgw`) and `mc_average_placement_vcoul`. |
| <span id="use_bgw_vcoul"></span>`use_bgw_vcoul`, <span id="bgw_vcoul_file"></span>`bgw_vcoul_file`, <span id="bgw_vcoul_sym_wfn"></span>`bgw_vcoul_sym_wfn` | `false`, `""`, `""` | Read $v(\bq,\bG)$ from a BerkeleyGW `vcoul` file (cross-code comparisons only). |
| <span id="density_self_consistent"></span>`density_self_consistent` | `true` (QSGW) | Rebuild $V^{\mathrm H}$ from rotated QP orbitals every QSGW map (`false` disallowed on 4c runs). |
| <span id="sc_accelerator"></span>`sc_accelerator`, <span id="sc_history_depth"></span>`sc_history_depth`, <span id="sc_on_ibz"></span>`sc_on_ibz`, <span id="sc_dump_dir"></span>`sc_dump_dir` | `"anderson"`, `20`, `true`, `""` | QSGW Anderson accelerator (`anderson` only), history depth, IBZ storage for $H/E/U$, and diagnostic dump directory. |
| <span id="occ_broadening"></span>`occ_broadening`, `occupation_clamp_tol` | `0.0`, `1e-8` | Methfessel–Paxton smearing (eV) for QSGW insulator velocity head; snap tolerance for metallic occupations near 0/1. |
| `bispinor_transverse_hartree`, `bispinor_transverse_exchange`, `bispinor_transverse_exchange_skip_bands`, `bispinor_semicore_fold`, `static_gauge_hall_file`, `sigma_lorentz_debug_output` | `true`, `true`, `0`, `false`, `""`, `false` | Four-current channel switches, Hall pseudovector file, and per-map Lorentz matrix debug dumps. |

### Runtime, storage & shared driver overrides

| Key | Default | Role |
|---|---|---|
| <span id="linalg"></span>`linalg` | `"local"` | Dense LA routing (`local`, `distributed`, or `auto`; [clusters](../../using/clusters.md#linalg)). Does not affect results or invalidate restarts. |
| <span id="memory_per_device_gb"></span>`memory_per_device_gb` | `0.0` | Planning memory budget per device in decimal GB (`0` = auto-detect; positive values can only lower the automatic budget). |
| <span id="restart_q_storage"></span>`restart_q_storage`, <span id="qp_rotations_k_storage"></span>`qp_rotations_k_storage` | `"auto"`, `"auto"` | Wedge vs full-BZ storage for `tmp/isdf_tensors_<N>.h5` (`auto`/`ibz`) and `qp_wfn_rotations.h5` (`auto`/`ibz`/`full`). |
| `write_zeta_file`, `write_qsgw_datasets` | `true`, `false` | Write `tmp/zeta_q.h5` (within `write_restart_tensors`); add `sigma_xc_qsgw_kij_ev` to `sigma_mnk.h5`. |
| `sigma_diag_file`, `eqp0_file`, `eqp1_file`, `sigma_omega_h5_file`, `sigma_freq_debug_output`, `sigma_freq_debug_file` | standard names | Override output filenames or enable `sigma_freq_debug.dat`. |
| `vq_g_chunk_size`, `gamma_contract_mode`, `ecutrho`, `htransform_qr_eps` | `0`, `"take"`, `ecutwfc`, `1e-3` | $V_\bq$ G-tile, spinor contraction variant, preprocessor density cutoff, and `htransform` nodal-basis Gram `refit_rcond`. |

## Retired and deprecated keys {: #retired }

Deprecated legacy INI aliases still parse with a note (conflicting with their replacement raises an error): `nband` (`number_bands`), `do_screened = false` (`frequency_dependence = "hf"`), `use_ppm_sigma` / `ppm_model` (`frequency_dependence = "gn_ppm"` or `"hl_ppm"`), `self_consistent` / `sigma_at_dft_energies` (`calculation`), `sigma_band_extrapolation` (`band_extrapolation`), and `do_G0` (`head_correction`). `zeta_ridge = 0.0` and <span id="sc_mixing"></span>`sc_mixing = 1.0` parse only at their default values; any other value stops with an error. `chunk_size`, `output_file`, and `eqp_output_file` are ignored with a warning.

The following removed keys and values stop immediately with an error—delete them from old decks:

- **Removed solver / chunking keys:** `distributed_zeta_solve`, `distributed_cholesky`, `distributed_lu`, `w_dyson_solver`, `distrib_la_batched_route`, `charge_zeta_solve`, `transverse_zeta_solve`, `eigh_backend`, `sc_eigh`, `use_low_mem_eigh` (use `linalg`); `band_chunk_size`, `low_mem_bands`, `r_chunk_size`, `gflat_chunk_size` (use `memory_per_device_gb`).
- **Removed quadrature / eqp2 / htransform QRCP keys:** `ppm_sigma_*`, `mpa_sigma_*`, `sigma_quadrature_reduction_*`, `sigma_regularization_floor_ev`, `occ_smearing_family`, `use_shipped_minimax_tables`, `regenerate_minimax_tables`, `sigma_quadrature_cache_dir`, `write_eqp2`, `eqp2_*`, `htransform_rank_multiplier`, `htransform_qrcp_seed`, `slab_io`, `use_ffi_io`, `gspace_mode`, `hartree_source`, `bispinor_tt_head_correction`, `transverse_zeta_rcond`, `strict_keys`, `sc_exact_degeneracy_tol_ev`, `sc_tail_fit`, `sc_buffer_*`, `sigma_at_dft_extrapolate`, `occupation_window_threshold`.
- **Removed enum values:** `qp_solver = fixed_point`, `sc_accelerator = rcrop | linear`, `band_extrapolation_estimator = band_index_only`, `screening_method = ctsp`, `ppm_invalid_mode = imaginary`, `head_correction = no_local_fields`, `bispinor_gw = charge_hall_cubature | pauli_reference_bare_transverse | isometric_kinetic_balance_bare_transverse`.
