---
driver: gw
page: keywords
---

# Input keywords

`lorrax gw` Canonical `lorrax.in` keys for GW and inline preprocessing.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="keywords"></div>

One TOML deck, `lorrax.in`, drives `lorrax interp-points`, `lorrax onebody`, `lorrax gw`, `lorrax bands`, `lorrax downfold`, and `lorrax bse`.

```toml
[system]
pseudo_dir         = "."            # UPFs needed for kinetic, ionic, and dipole matrix elements
coulomb_truncation = "none"         # "none" (3D) or "slab" (2D)
kgrid              = [4, 4, 4]

[gw]
calculation          = "g0w0"       # "g0w0" or "qsgw"
frequency_dependence = "tangential" # "gn_ppm" default; "hl_ppm" (one-shot 2D/3D), "tangential" (full-freq)
restart              = "do_preprocessing"
number_bands         = 200
nval                 = 8
ncond                = 24
broadening           = 0.25         # eV
```

!!! note "What this default deck already turns on (vs. BerkeleyGW)"
    With no extra flags, this minimal deck runs to **5 meV ISDF accuracy** (`eqp_tolerance = 5.0`), includes a **full $\bq \to 0$ head correction** (`head_correction = "full"`), applies **band extrapolation to the complete Coulomb-hole sum limit** (`band_extrapolation = true`), screens at the **full bare Coulomb cutoff** at no extra cost, evaluates $\Sigma^c(\omega)$ directly on the real axis at `broadening = 0.25` eV, and skips writing `tmp/zeta.h5`.

<span id="required"></span>

Required
{: .kw-group }

### `[system] coulomb_truncation` {: .kw data-type='"none" | "slab"' data-default="required" #coulomb_truncation }
Coulomb truncation geometry: `"none"` for 3D bulk or `"slab"` for 2D slabs with vacuum along $c$ (`"box"` is supported only by preprocessors).

### `[system] kgrid` {: .kw data-type="int[3]" data-default="required" #kgrid }
Monkhorst–Pack grid `[Nx, Ny, Nz]`, verified against `WFN.h5` at startup (`[system] kshift`, default `[0, 0, 0]`, is also checked).

### `[gw] calculation` {: .kw data-type='"g0w0" | "qsgw"' data-default="required" #calculation }
`"g0w0"` performs a one-shot static Hermitian QP diagonalization; `"qsgw"` iterates the orbitals and QP Hamiltonian to self-consistency under Anderson mixing.

### `[gw] number_bands` {: .kw data-type="int" data-default="required" #number_bands }
Total occupied plus empty bands in $\chi^0$ and $\Sigma$ (or split via `number_bands_chi` and `number_bands_sigma`). Keep at least one extra band in `WFN.h5` above `number_bands`, and avoid cutting through a degenerate set of bands.

### `[gw] ncond` {: .kw data-type="int" data-default="required" #ncond }
Conduction bands above the CBM / $E_F$ included in the QP window; in QSGW this sets the top of the rotated QP subspace (alternative: `number_bands_protected`).

<span id="optional"></span>

Optional
{: .kw-group }

### `[gw] frequency_dependence` {: .kw data-type='"gn_ppm" | "hl_ppm" | "tangential" | "cohsex" | "cd" | "hf"' data-default='"gn_ppm"' #frequency_dependence }
Frequency model for the dynamically screened interaction $W^c(\omega)$:

- **`"gn_ppm"`** *(default on insulators)* — Godby–Needs plasmon-pole model; fast, native ISDF, works for both $G_0W_0$ and QSGW (2D/3D and broken-TRS magnets).
- **`"hl_ppm"`** *(one-shot $G_0W_0$ only, 2D and 3D insulators)* — Hybertsen–Louie generalized plasmon-pole model, **BerkeleyGW's default** (`frequency_dependence 1`). Evaluates the plane-wave $\bG$-space $f$-sum rule from static screening and valence $\rho(\bG - \bG')$ (using the truncated Ismail–Beigi kernel and Wigner–Seitz mini-BZ head on 2D slabs) and projects into ISDF ($K = 24$ shared real poles plus the exact static remainder), matching BerkeleyGW $\Sigma^c$ within ~4–10 meV without requiring `write_zeta = true`. Refused on QSGW (`hl_ppm_one_shot_only`); see [Hybertsen–Louie PPM theory](../../theory/frequency-treatments.md#hl-ppm).
- **`"tangential"`** — full-frequency real-axis tangential interpolation model (~5 meV accuracy; insulators, metals, magnets, and QSGW).

??? note "Advanced frequency models (`cohsex`, `cd`, `hf`)"
    - `"cohsex"` — static COHSEX screening on insulators.
    - `"cd"` — one-shot contour deformation benchmark (requires `head_correction = "off"` and `band_extrapolation = false`).
    - `"hf"` — bare exchange $\Sigma^x$ only, very fast; useful for `tmp/zeta.h5` backfill or [BerkeleyGW projection](../berkeleygw-export.md#import).

### `[gw] nval` {: .kw data-type="int" data-default="all valence" #nval }
Valence bands below the VBM / $E_F$ included in the QP window. Omitting `nval` selects every valence band; setting a smaller `nval` skips deep semicore states (in QSGW, occupied states below `nval` remain fixed at their DFT block unless `sc.semicore = "qp"`).

### `[gw] sigma_omega_range` {: .kw data-type="float[2] (eV)" data-default="auto (QP ± 2 eV)" #sigma_omega_range }
Optional `[min_ev, max_ev]` frequency range in eV relative to $E_F$ / midgap. When omitted, LORRAX automatically spans all requested QP states padded by $\pm 2\;\text{eV}$; the range width divided by `broadening` controls minimax node count and real-axis $\Sigma$ cost.

### `[gw] broadening` {: .kw data-type="float (eV)" data-default="0.25" #broadening }
Retarded broadening ($\eta$, in eV) of $\Sigma^c(\omega)$. Leave at `0.25` eV unless you need finer spectral features; halving $\eta$ roughly doubles $\Sigma$ cost.

### `[gw] restart` {: .kw data-type='false | true | "auto" | "do_preprocessing"' data-default="false" #restart }
Controls checkpoint reuse and inline preprocessing. `false` runs from scratch; `"do_preprocessing"` builds missing `interp_points.dat` and `onebody.h5` automatically before GW and reuses valid caches; `"auto"` reuses valid `tmp/interactions.h5`, screening, and QSGW checkpoints while rebuilding stale stages; `true` enforces strict reuse and stops if a required restart file is missing.

### `[interp_points] eqp_tolerance` {: .kw data-type="1.0 .. 10.0 meV" data-default="5.0" #eqp_tolerance }
Approximate error target (meV) in $\Sigma^{xc}_{mn\bk}$ used to size the orbit-closed ISDF interpolation points automatically (also accepted in `[gw]`).

### `[interp_points] n_points` {: .kw data-type='"auto" | int' data-default='"auto"' #n_points }
Explicit interpolation point count overriding `eqp_tolerance` ([`lorrax interp-points`](../../utilities/centroids.md)).

### `[gw] band_extrapolation` {: .kw data-type="bool" data-default="true" #band_extrapolation }
Extrapolates dynamical $\Sigma^c$ to the complete Coulomb-hole sum limit past `number_bands_sigma` (requires $\ge 2 n_{\mathrm{occ}}$; automatically off on static modes, `false` for `"cd"`, and disabled automatically when `sigma_band_tail = true`).

### `[gw] w_band_tail` {: .kw data-type="bool" data-default="false" #w_band_tail }
Completes $\chi^0$ and $W$ with the bands above `number_bands_chi` using four Kohn–Sham closure moments without computing empty states or adding poles to the tangential $W$ model. Supported on one-shot $G_0W_0$ RPA runs with `frequency_dependence = "tangential"`, `relativity = "scalar"` or `"2c"`, nonmagnetic time-reversal-symmetric semilocal DFT starts (requires `jax_xc`). Set `write_zeta = true` if you plan to restart with `w_band_tail = true`. The persisted `W0_qmunu` includes the tail and omits `W0_lr` (fine-grid BSE `srlr` requires `w_band_tail = false`).

### `[gw] sigma_band_tail` {: .kw data-type="bool" data-default="false" #sigma_band_tail }
Closes $\Sigma^c$'s own empty-band sum above `number_bands_sigma` with the same four closure moments in place of `band_extrapolation`. Requires `w_band_tail = true` and a $G_q$-closed $\bk$-grid on reduced $\bq$-wedges; refuses when `band_extrapolation = true` is also set explicitly.

### `[gw] nlcc` {: .kw data-type="bool" data-default="true" #nlcc }
Keeps DFT's exchange–correlation between the valence electrons and the core charge of the pseudopotentials (nonlinear core correction) in `/kin_ion`: $V^{xc}[\rho_{\mathrm{val}}+\rho_{\mathrm{core}}]-V^{xc}[\rho_{\mathrm{val}}]$. Such pseudopotentials do not contain this interaction, and $\Sigma$ sums valence bands only. BerkeleyGW keeps it with `vxc.dat` and drops it with `use_kihdat` (`false` matches the latter). Changes nothing without a core charge; nonmagnetic PBE starts only (others run without it and warn). A `/kin_ion` made with the other setting is refused, or rewritten under `restart = "do_preprocessing"`.

### `[gw] head_correction` {: .kw data-type='"full" | "off" | path' data-default='"full"' #head_correction }
$\bq \to 0$ head treatment: `"full"` includes the optical head, wings, and local-field fold; `"off"` disables head corrections; a file path loads a dense-$\bk$ head HDF5 file.

### `[gw] smearing` {: .kw data-type="float (eV)" data-default="unset" #smearing }
Fermi–Dirac $k_B T$ in eV. Mandatory on metals (`0.05`–`0.1` eV $\approx$ 580–1160 K); refused on insulators.

### `[gw] screened_coulomb_cutoff` {: .kw data-type="float (Ry)" data-default="bare cutoff" #screened_coulomb_cutoff }
Better left unset in LORRAX: because screening operates in the real-space ISDF basis rather than a plane-wave matrix, LORRAX effectively uses the full bare Coulomb cutoff at no extra cost. Set this only when matching a finite BerkeleyGW `epsilon_cutoff` for cross-code comparisons (`bare_coulomb_cutoff` and `zeta_cutoff` also live in `[gw]`).

### `[gw] screening` {: .kw data-type='"rpa" | "bse_ladder"' data-default='"rpa"' #screening }
Screening diagrams: standard `"rpa"`, or `"bse_ladder"` for electron–hole ladder vertex corrections in $G_0W_0$ and $\mathrm{QSG}\hat{W}$ (time-reversal-symmetric insulators).

### `[gw] sc` {: .kw data-type="table" data-default="{ max_iter = 30, tol_ev = 1e-4 }" #sc }
QSGW controls: `max_iter`, `tol_ev`, `semicore` (`"dft"` pins states below `nval`; `"qp"` updates them), `frozen_core_bands` (`0`), `initial_qp_rotations_file`, and `head_update` (`"berry"`, `"interband_commutator"`, `"dft_velocity"`, or `"off"`; `"berry"` auto-enables when `/parallel_transport` links exist in `onebody.h5`).

### `[gw] write_zeta`, `write_wfn`, `write_poles`, `write_qsgw_datasets` {: .kw data-type="bool" data-default="false" #write_zeta }
<span id="write_wfn"></span><span id="write_poles"></span>Optional extra outputs: `write_zeta` writes `tmp/zeta.h5` (needed for `lorrax epsmat`/`bsemat` and for `restart = true` runs with `w_band_tail = true`), `write_wfn` writes `WFN_qp.h5`, `write_poles` writes `tmp/screening/<label>_poles.h5`, and `write_qsgw_datasets` writes extra QSGW matrices to `sigma_mnk.h5`.

### `[system] wfn_file`, `pseudo_dir`, `verbose` {: .kw data-type="path, path, bool" data-default='"WFN.h5", auto, false' #wfn_file }
<span id="pseudo_dir"></span><span id="verbose"></span><span id="interp_points_file"></span><span id="onebody_file"></span>Override the wavefunction path, `*.upf` pseudopotential directory (needed for kinetic, ionic, and dipole matrix elements), or verbose log output (`[gw] interp_points_file`, `onebody_file`, `hubbard_input`, and `hubbard_occupations` override default preprocessing paths).

<span id="relativity"></span>
??? note "Experimental: 4-component Dirac-current GW (`relativity`, `bispinor_route`)"
    - **`[gw] relativity`** (`"scalar" | "2c" | "4c"`, default `"scalar"`): standard non-relativistic or two-component spinor GW (`"scalar"`/`"2c"`), or four-component Dirac-current GW (`"4c"`).
    - **`[gw] bispinor_route`** (`"bare_transverse" | "full_tangential" | "full_static_cohsex"`, default `"bare_transverse"`): transverse-current screening route under `relativity = "4c"`.

??? note "Expert options"

    <span id="expert"></span>Place low-level numerical, contour-deformation, and diagnostic overrides inside `[expert]` in `lorrax.in`. Energies are in Ry unless the key ends in `_ev`. Chunking and GPU/host/disk residency are automatic (low-level `LORRAX_*` debug overrides are documented in [`docs/reference/env_vars.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/reference/env_vars.md)).

    | Key | Default | Role |
    |---|---|---|
    | <span id="memory_per_device_gb"></span>`memory_per_device_gb` | `0.0` | Per-device memory planning budget in decimal GB (`0` auto-detects). |
    | <span id="screening_diagrams"></span>`screening_diagrams`, `screening_source`, `write_w` | `"w_rpa"`, `"compute"`, `false` | Diagram channel (`w_rpa`, `w_bse`, `w_rpa_resolvent`), native vs. `"bgw_epsmat"` $W$ source, and response-bank dump. |
    | <span id="sigma_w_accuracy"></span>`sigma_w_accuracy`, `sigma_w_qp_window_ev`, `sigma_w_support_sites_ev` | `"production"`, `"-2.5:2.5"`, `""` | Tangential pole tier (`production`, `compact`, `compact_narrow`, `optical`, `ordered_optical`, `relaxed`), optical QP window (`sigma_w_qp_window_ev` applies only under `"optical"` / `"ordered_optical"`), and custom support sites. |
    | <span id="minimax_target_error"></span>`minimax_target_error`, <span id="minimax_max_nodes"></span>`minimax_max_nodes` | `1e-6`, `64` | Static/PPM $\chi^0$ minimax tolerance and node cap. |
    | <span id="sigma_quadrature_eps"></span>`sigma_quadrature_eps`, `sigma_out_of_grid`, `sigma_window_edge_factor` | `1e-4`, `"cover"`, `1.5` | Certified $\Sigma$ time–frequency error bound, QSGW out-of-range policy (`cover`, `clamp`, `static`), and window margin (`factor * eta`). |
    | `sigma_omega_patches_ev`, `sigma_omega_step_ev` | `""`, `0.25` | Custom `"lo:hi[:eta]"` semicore patches and frequency step. |
    | `band_extrapolation_bracket_scheme`, `band_extrapolation_checkpoints` | `"total_fractions"`, `""` | Bracket geometry (`total_fractions`, `conduction_fractions`, `conduction_energy_midpoint`) and multi-cutoff checkpoints. |
    | `no_degen_averaging`, `degen_avg_tol_ry` | `false`, `1e-6` | Disable or adjust BerkeleyGW-style averaging of written $\Sigma$ diagonals across degenerate DFT multiplets. |
    | `ppm_omega_p`, `ppm_invalid_mode`, `ppm_fallback_omega`, `ppm_head_omega_h_ry` | `2.0`, `"static_limit"`, `2.0`, auto | GN-PPM imaginary probe frequency (Ry), invalid-pole policy (`static_limit`, `zero`, `2ry`), fallback pole, and head pole override. |
    | <span id="cd"></span>`cd_imaginary_nodes`, `cd_knot_step_ev`, `cd_residue_reach_ev`, `cd_own_energy_band_min` | `96`, `0.0625`, `"auto"`, `1` | Contour-deformation imaginary GL nodes, real-axis knot spacing ($h \le \eta/4$), residue reach, and first own-energy band. |
    | `cd_chi0_rule_tolerance`, `cd_chi0_rule_capacity`, `cd_chi0_band_windows`, `cd_chi0_remote_margin_ev`, `cd_chi0_rules_file`, `cd_checkpoint` | `1e-8`, `1088`, `"off"`, `4.0`, `""`, `"off"` | CD $\chi^0$ response-bank accuracy/cap, crossing-vs.-remote split, precomputed rules, and `tmp/cd_checkpoint.h5`. |
    | `zeta_rcond`, `zeta_nband`, `ecutrho` | `1e-8`, top band, `ecutwfc` | Charge $\zeta$ Gram cutoff, narrowed $\zeta$-fit ceiling, and preprocessor density-grid cutoff (Ry). |
    | `mc_average_vcoul_body`, `mc_average_placement`, `mc_average_placement_vcoul`, `head_minibz_average` | `true`, `"off"`, `""`, `false` | Mini-BZ Monte Carlo averaging of $v(\bq+\bG)$ (`"bgw"` placement for parity) and cell-averaged exchange head. |
    | `wcoul0_source`, `wcoul0_eta`, `head_dense_file`, `head_drude_gamma0_ev`, `head_drude_gamma_width_ev` | `"s_tensor"`, `0.0`, `""`, `0.0`, `1.0` | Direct head source (`s_tensor` or `epshead`), head broadening, dense-$\bk$ head file, and metallic Drude damping. |
    | `vhead`, `whead_0freq`, `whead_imfreq`, `use_bgw_vcoul`, `bgw_vcoul_file`, `bgw_vcoul_sym_wfn` | auto / `false` | Manual $\bq \to 0$ head overrides and external BerkeleyGW `vcoul` import. |
    | `density_self_consistent`, `sc_history_depth`, `sc_on_ibz`, `occ_broadening`, `occupation_clamp_tol` | `true`, `20`, `true`, `0.0`, `1e-8` | QSGW Hartree updates, Anderson depth, IBZ storage, MP1 velocity broadening, and metallic occupation snap tolerance. |
    | `bispinor_transverse_hartree`, `bispinor_transverse_exchange`, `bispinor_transverse_exchange_skip_bands`, `bispinor_semicore_fold`, `static_gauge_hall_file` | `true`, `true`, `0`, `false`, `""` | Four-current Breit/Hartree switches, skipped semicore shells, and Hall pseudovector input. |
    | `report_file`, `sigma_diag_file`, `eqp0_file`, `eqp1_file`, `sigma_omega_h5_file` | standard names | Override output filenames. |
