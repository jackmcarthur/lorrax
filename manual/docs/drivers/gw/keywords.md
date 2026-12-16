---
driver: gw
page: keywords
---

# Input keywords

`lorrax gw` (`gw.gw_jax`) Canonical `lorrax.in` keys for GW and inline preprocessing.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="keywords"></div>

One TOML deck, `lorrax.in`, drives `lorrax interp-points`, `lorrax onebody`, `lorrax gw`, `lorrax bands`, `lorrax downfold`, and `lorrax bse`. Unknown or retired keys fail loudly at startup; legacy `[cohsex]` INI decks convert with `lorrax migrate`.

```toml
[system]
coulomb_truncation = "none"         # "none" (3D) or "slab" (2D)
kgrid              = [4, 4, 4]

[gw]
calculation          = "qsgw"       # "g0w0" or "qsgw"
frequency_dependence = "tangential" # "gn_ppm" default on insulators
restart              = "do_preprocessing"
number_bands         = 200
nval                 = 8            # frontier subset, not all valence
ncond                = 24
sigma_omega_range    = [-8.0, 8.0]  # eV rel. E_F/midgap
broadening           = 0.25         # eV
sc                   = { max_iter = 6, tol_ev = 0.005 }
```

## Required keywords {: #required }

| Table & Key | Type / Default | Purpose |
|---|---|---|
| <span id="coulomb_truncation"></span>`[system] coulomb_truncation` | `str` / required | `"none"` (3D bulk), `"slab"` (2D, vacuum along $c$), or `"box"` (0D, preprocessors only; GWJAX supports `"none"` and `"slab"`). |
| <span id="kgrid"></span>`[system] kgrid` | `int[3]` / required | Monkhorst–Pack `[Nx, Ny, Nz]`, verified against `WFN.h5` (`kshift`, default `[0, 0, 0]`, is also checked). |
| <span id="calculation"></span>`[gw] calculation` | `str` / required | `"g0w0"` (one-shot static Hermitian QP diagonalization) or `"qsgw"` (Anderson-iterated self-consistency). |
| <span id="frequency_dependence"></span>`[gw] frequency_dependence` | `str` / `"gn_ppm"` | `"tangential"` (full-frequency RPA for insulators and metals), `"gn_ppm"` (insulator default), `"hl_ppm"` (TRS insulators), `"cohsex"`, `"hf"` (`"x_only"`), or `"cd"` (one-shot contour deformation; needs `head_correction = "off"`, `band_extrapolation = false`). |
| <span id="number_bands"></span>`[gw] number_bands` | `int` / required | Total bands in $\chi^0$ and $\Sigma$ (or split `number_bands_chi`, `number_bands_sigma`); needs $\ge 1$ spare band in `WFN.h5` and 1 meV multiplet-clean edges. |
| <span id="nval"></span><span id="ncond"></span>`[gw] nval`, `ncond` | `int` / rec., req. | Frontier QP window around VBM/$E_F$. Request only frontier valence bands in `nval` rather than all valence states (omitting `nval` selects every valence band). `ncond` sets the rotating QSGW top $b_3$ (alternative: `number_bands_protected`). |
| <span id="sigma_omega_range"></span>`[gw] sigma_omega_range` | `float[2]` / QP ± 2 eV | `[min_ev, max_ev]` in eV relative to $E_F$/midgap; `(omega_max - omega_min) / broadening` sets minimax node count and real-axis $\Sigma$ cost. |
| <span id="broadening"></span>`[gw] broadening` | `float` / `0.25` eV | Retarded broadening $\eta$ of $\Sigma^c(\omega)$. Keep `0.25` eV unless you need finer spectral features; halving $\eta$ roughly doubles $\Sigma$ cost. |

## Optional keywords {: #optional }

| Table & Key | Type / Default | Purpose |
|---|---|---|
| <span id="restart"></span>`[gw] restart` | `bool \| str` / `false` | `false` starts fresh; `true` enforces strict reuse of `tmp/interactions.h5` and checkpoints; `"auto"` reuses valid caches; `"do_preprocessing"` auto-builds missing `interp_points.dat` and `onebody.h5` inline and prints a unified restart checklist. |
| <span id="p_tolerance"></span>`[interp_points]` / `[gw] p_tolerance` | `float` / `5.0` meV | Bare-exchange RMS target for automatic ISDF sizing; valid range `[1.0, 10.0]` meV. |
| <span id="n_points"></span>`[interp_points] n_points` | `"auto" \| int` / `"auto"` | Explicit point count overriding `p_tolerance` (`[interp_points]` also accepts `refine`, `density_mode`, `seed`, `fit_window`). |
| <span id="band_extrapolation"></span>`[gw] band_extrapolation` | `bool` / `true` | Extrapolates dynamic $\Sigma^c$ past `number_bands_sigma` (needs $\ge 2n_{\mathrm{occ}}$; auto-off on static modes; `false` for `"cd"`). |
| <span id="head_correction"></span>`[gw] head_correction` | `str` / `"auto"` (`"full"`) | $\bq\to 0$ head: `"full"` (head, wings, local-field fold), `"off"`, or dense-$\bk$ HDF5 path. |
| <span id="smearing"></span>`[gw] smearing` | `float` / unset | Fermi–Dirac $k_B T$ in eV; **mandatory on metals** (`0.05`–`0.1` eV ≈ 580–1160 K), refused on insulators. |
| <span id="screened_coulomb_cutoff"></span>`[gw] screened_coulomb_cutoff` | `float` / `ecutwfc` | Ry cutoff for RPA Dyson $V_\bq^{\mathrm{scr}}$ for BGW `epsilon_cutoff` parity (`bare_coulomb_cutoff`, `zeta_cutoff` also in `[gw]`). |
| <span id="screening"></span>`[gw] screening` | `str` / `"rpa"` | `"rpa"` or `"bse_ladder"` (TRS insulators; $G_0W_0$ and $\mathrm{QSG\hat{W}}$). |
| <span id="relativity"></span>`[gw] relativity`, `bispinor_route` | `str` / `"scalar"`, `"bare_transverse"` | `"scalar"`/`"2c"`, or `"4c"` Dirac current with `"bare_transverse"`, `"full_tangential"`, or `"full_static_cohsex"`. |
| <span id="sc"></span>`[gw] sc` | `table` / `{ max_iter = 30, tol_ev = 1e-4 }` | QSGW controls: `max_iter`, `tol_ev`, `semicore` (`"auto"` pins deep blocks; `"qp"` updates them), `frozen_core_bands` (`0`), `initial_qp_rotations_file`, `head_update` (`"berry"`, `"dft_velocity"`, `"off"`). |
| <span id="write_zeta"></span>`[gw] write_zeta` | `bool` / `false` | Writes `tmp/zeta.h5`; enable only for `epsmat`/`bsemat` exports. |
| <span id="write_wfn"></span><span id="write_poles"></span>`[gw] write_wfn`, `write_poles`, `write_qsgw_datasets` | `bool` / `false` | Opt-in writers for `WFN_qp.h5`, `tmp/screening/<label>_poles.h5`, and extra QSGW matrices in `sigma_mnk.h5`. |
| <span id="interp_points_file"></span><span id="onebody_file"></span>`[gw] interp_points_file`, `onebody_file` | `path` / auto | Override `interp_points.dat` (`interp_points_file_current` for 4c) or `onebody.h5` (plus `hubbard_input`, `hubbard_occupations`). |
| <span id="wfn_file"></span><span id="pseudo_dir"></span><span id="verbose"></span>`[system] wfn_file`, `pseudo_dir`, `verbose` | `"WFN.h5"`, auto, `false` | Wavefunction path, `*.upf` directory for `onebody`/`do_preprocessing`, and verbose logs. |

??? note "Expert options"

    <span id="expert"></span>Place low-level numerical, contour-deformation, and diagnostic overrides inside `[expert]` in `lorrax.in`. Energies are in Ry unless the key ends in `_ev`. Internal chunking and storage residency are tuned automatically; override only via [Environment variables](../../using/environment.md#memory).

    | Key | Default | Role |
    |---|---|---|
    | <span id="memory_per_device_gb"></span>`memory_per_device_gb` | `0.0` | Per-device memory planning budget in decimal GB (`0` auto-detects; dense LA routing and three-tier spill are automatic). |
    | <span id="screening_diagrams"></span>`screening_diagrams`, `screening_source`, `write_w` | `"w_rpa"`, `"compute"`, `false` | Diagram channel (`w_rpa`, `w_bse`, `w_rpa_resolvent`), native vs `"bgw_epsmat"` $W$ source, and debug response-bank dump. |
    | <span id="sigma_w_accuracy"></span>`sigma_w_accuracy`, `sigma_w_qp_window_ev`, `sigma_w_support_sites_ev` | `"production"`, `"-2.5:2.5"`, `""` | Tangential pole tier (`production`, `compact`, `compact_narrow`, `optical`, `ordered_optical`, `relaxed`), optical window, and custom support sites. |
    | <span id="minimax_target_error"></span>`minimax_target_error`, <span id="minimax_max_nodes"></span>`minimax_max_nodes` | `1e-6`, `64` | Static/PPM $\chi^0$ minimax tolerance (Ry⁻¹ abs. for static/HL, rel. for GN) and node cap. |
    | <span id="sigma_quadrature_eps"></span>`sigma_quadrature_eps`, `sigma_out_of_grid`, `sigma_window_edge_factor` | `1e-4`, `"cover"`, `1.5` | Certified $\Sigma$ time–frequency error bound, QSGW out-of-range policy (`cover`, `clamp`, `static`), and window margin (`factor * eta`). |
    | `sigma_omega_patches_ev`, `sigma_omega_step_ev`, `sigma_omega_grid_debug` | `""`, `0.25`, `false` | Custom `"lo:hi[:eta]"` semicore patches, frequency step, and full $\Sigma^c(\omega)$ cube debug mode. |
    | `band_extrapolation_bracket_scheme`, `band_extrapolation_checkpoints` | `"total_fractions"`, `""` | Bracket geometry (`total_fractions`, `conduction_fractions`, `conduction_energy_midpoint`) and multi-cutoff convergence checkpoints. |
    | `no_degen_averaging`, `degen_avg_tol_ry` | `false`, `1e-6` | Disable or adjust BerkeleyGW-style averaging of written $\Sigma$ diagonals across degenerate DFT multiplets. |
    | `ppm_omega_p`, `ppm_invalid_mode`, `ppm_fallback_omega`, `ppm_head_omega_h_ry` | `2.0` GN / `200` HL, `"static_limit"`, `2.0`, auto | Plasmon-pole probe frequency (Ry), invalid-pole policy (`static_limit`, `zero`, `2ry`), fallback pole, and head pole override. |
    | <span id="cd"></span>`cd_imaginary_nodes`, `cd_knot_step_ev`, `cd_residue_reach_ev`, `cd_own_energy_band_min` | `96`, `0.0625`, `"auto"`, `1` | Contour-deformation imaginary GL nodes, real-axis knot spacing ($h \le \eta/4$), residue reach, and first own-energy band. |
    | `cd_chi0_rule_tolerance`, `cd_chi0_rule_capacity`, `cd_chi0_band_windows`, `cd_chi0_remote_margin_ev`, `cd_chi0_rules_file`, `cd_checkpoint` | `1e-8`, `1088`, `"off"`, `4.0`, `""`, `"off"` | CD $\chi^0$ response-bank accuracy/cap, crossing-vs-remote band split, precomputed rule pickle, and `tmp/cd_checkpoint.h5` (`off`/`write`/`resume`). |
    | `zeta_rcond`, `zeta_nband`, `ecutrho` | `1e-8`, top band, `ecutwfc` | Charge $\zeta$ Gram pseudo-inverse cutoff, narrowed $\zeta$-fit ceiling, and preprocessor density-grid cutoff (Ry). |
    | `mc_average_vcoul_body`, `mc_average_placement`, `mc_average_placement_vcoul`, `head_minibz_average` | `true`, `"off"`, `""`, `false` | Mini-BZ Monte Carlo averaging of $v(\bq+\bG)$ (`"bgw"` placement for parity) and cell-averaged exchange head. |
    | `wcoul0_source`, `wcoul0_eta`, `head_dense_file`, `head_drude_gamma0_ev`, `head_drude_gamma_width_ev` | `"s_tensor"`, `0.0`, `""`, `0.0`, `1.0` | Direct head source (`s_tensor` or `epshead`), head broadening, dense-$\bk$ head file, and metallic Drude Fermi-liquid damping. |
    | `vhead`, `whead_0freq`, `whead_imfreq`, `use_bgw_vcoul`, `bgw_vcoul_file`, `bgw_vcoul_sym_wfn` | auto / `false` | Manual $\bq \to 0$ head overrides and external BerkeleyGW `vcoul` import for cross-code verification. |
    | `density_self_consistent`, `sc_history_depth`, `sc_on_ibz`, `sc_dump_dir`, `occ_broadening`, `occupation_clamp_tol` | `true`, `20`, `true`, `""`, `0.0`, `1e-8` | QSGW Hartree updates, Anderson depth, IBZ storage, history dump dir, MP1 velocity broadening, and metallic occupation snap tolerance. |
    | `bispinor_transverse_hartree`, `bispinor_transverse_exchange`, `bispinor_transverse_exchange_skip_bands`, `bispinor_semicore_fold`, `static_gauge_hall_file`, `sigma_lorentz_debug_output` | `true`, `true`, `0`, `false`, `""`, `false` | Four-current Breit/Hartree switches, skipped semicore shells, Hall pseudovector input, and per-map Lorentz matrix dumps. |
    | `report_file`, `sigma_diag_file`, `eqp0_file`, `eqp1_file`, `sigma_omega_h5_file`, `sigma_freq_debug_output` | standard names / `false` | Override output filenames or emit `sigma_freq_debug.dat`. |
