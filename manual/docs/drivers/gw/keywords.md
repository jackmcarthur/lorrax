---
driver: gw
page: keywords
---

# Input keywords

`lorrax gw` (`gw.gw_jax`) Every key in `lorrax.in` read by the GW driver and its preprocessors.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="keywords"></div>

A single `lorrax.in` file (parsed as TOML; `lorrax.toml` is also accepted as an alias) drives `lorrax interp-points`, `lorrax onebody`, `lorrax gw`, `lorrax bse`, `lorrax bands`, `lorrax exciton-bands`, and `lorrax downfold` through its `[system]`, `[interp_points]`, `[gw]`, `[bse]`, `[bands]`, and `[expert]` tables. Unknown tables, top-level keys outside a table, and unknown or retired keywords stop with an error at startup. Legacy `[cohsex]` INI decks remain supported and convert automatically with `lorrax migrate gw.in -o lorrax.in`.

## Minimal `lorrax.in` {: #minimal }

```toml
[system]
coulomb_truncation = "none"               # "none" (3D bulk) or "slab" (2D)
kgrid              = [4, 4, 4]            # verified against WFN.h5 at startup

[gw]
calculation          = "qsgw"             # "g0w0" or "qsgw"
frequency_dependence = "tangential"       # full-frequency real-axis minimax (default: "gn_ppm" on insulators)
restart              = "do_preprocessing" # auto-builds missing interp_points.dat and onebody.h5
number_bands         = 200                # total bands in chi0 and Sigma sums
nval                 = 8                  # valence subset near VBM/E_F (skip deep semicore!)
ncond                = 24                 # conduction bands above CBM/E_F
sigma_omega_range    = [-8.0, 8.0]        # eV relative to E_F/VBM (default: QP span +/- 2 eV)
broadening           = 0.25               # eV (eta); (w_max - w_min)/eta sets minimax nodes & Sigma runtime
sc                   = { max_iter = 6, tol_ev = 0.005 }
```

`[system]` — Shared across all drivers
{: .kw-group }

### `coulomb_truncation` {: .kw data-type="str" data-default="required" }
<span id="sys_dim"></span>Coulomb truncation geometry: `"none"` for 3D bulk, `"slab"` for 2D slabs with vacuum along $c$, or `"box"` for isolated 0D systems.

GWJAX supports `"none"` (3D bulk) and `"slab"` (2D slab) only—setting `"box"` or 1D stops GWJAX at startup (`GATE sys_dim_unsupported`), though `lorrax onebody` / `kin-ion` / `dipole` accept `"box"`. The chosen geometry enters $V_\bq$, $W$, and $V^{\mathrm H}$. In `lorrax.in`, the legacy integer spelling `sys_dim` is retired and refused (`GATE toml_retired_alias`); it remains accepted only in legacy `[cohsex]` INI decks.
{: .kw-details }

`"none"` `"slab"` `"box"`
{: .kw-values }

### `kgrid` {: .kw data-type="int[3]" data-default="required" }
Monkhorst–Pack grid `[Nx, Ny, Nz]`, checked against `WFN.h5` at startup so that any mismatch stops the run immediately.

### `kshift` {: .kw data-type="float[3]" data-default="[0.0, 0.0, 0.0]" }
$\bk$-grid shift `[dx, dy, dz]`, verified against `WFN.h5` at startup.

### `wfn_file` {: .kw data-type="path" data-default="WFN.h5" }
Mean-field wavefunction in BerkeleyGW HDF5 format, resolved relative to the `lorrax.in` directory.

### `pseudo_dir` {: .kw data-type="path" data-default="auto" }
Directory containing `*.upf` pseudopotentials, inherited by [`lorrax onebody`](../../utilities/kin-ion.md) (`kin-ion` and `dipole`) and inline `do_preprocessing`. Command-line `--pseudo-dir` / `--pseudo_dir` takes precedence.

### `verbose` {: .kw data-type="bool" data-default="false" }
Enables verbose diagnostic sections in `.out` reports, matching `--verbose` and `LORRAX_DEBUG_PRINT=1`.

`[interp_points]` — ISDF point selection (alias `[centroids]`)
{: .kw-group }

Optional table read by [`lorrax interp-points`](../../utilities/centroids.md) and by inline `restart = "do_preprocessing"`. Accepts `p_tolerance` (default `5.0`, continuous float in the calibrated range `1.0`–`10.0` meV bare-exchange RMS; values outside `[1.0, 10.0]` are rejected; also accepted in `[gw]`), `n_points` (alias `n_centroids`, default `"auto"`), `refine` (`"auto"` / `"coulomb"` / `"none"`), `density_mode` (`"scalar"` / `"current"`), `seed` (`0`), and `fit_window` (`"L0:L1,R0:R1"`). Defining both `[interp_points]` and `[centroids]` in the same deck refuses.

`[gw]` — Required and core settings
{: .kw-group }

### `calculation` {: .kw data-type="str" data-default="required" }
<span id="qp_solver"></span><span id="self_consistent"></span>Quasiparticle solver: `"g0w0"` for a one-shot run or `"qsgw"` for quasiparticle self-consistency.

One-shot `"g0w0"` builds and diagonalizes the static Hermitian QP Hamiltonian once at DFT energies, whereas `"qsgw"` iterates the orbitals and Hamiltonian under Anderson mixing. Legacy INI names `qp_solver = one_shot_dft` and `qp_solver = self_consistent` remain supported in `[cohsex]` decks.
{: .kw-details }

`"g0w0"` `"qsgw"`
{: .kw-values }

### `frequency_dependence` {: .kw data-type="str" data-default='"gn_ppm"' }
<span id="compute_mode"></span>Frequency model for $W^c(z)$ (INI key `compute_mode`). Defaults to `"gn_ppm"` on insulators; set `"tangential"` explicitly for full-frequency GW, metals, or QSGW. See [Frequency treatments](../../theory/frequency-treatments.md).

`"tangential"` is the recommended full-frequency route for insulators, metals, and systems with broken time-reversal symmetry. `"gn_ppm"` (the default on insulators) and `"hl_ppm"` are plasmon-pole models for insulators only, with `"hl_ppm"` also requiring time-reversal symmetry. `"cd"` runs exact one-shot contour deformation and requires `head_correction = "off"` and `band_extrapolation = false`. `"cohsex"` evaluates static screening on insulators, and `"hf"` (alias `"x_only"`) evaluates bare exchange alone. Elementwise body MPA (`"mpa"`) is removed and refuses at startup.
{: .kw-details }

`"tangential"` `"gn_ppm"` `"hl_ppm"` `"cd"` `"cohsex"` `"hf"`
{: .kw-values }

### `number_bands` {: .kw data-type="int" data-default="required" }
Total occupied plus empty bands in the $\chi^0$ and $\Sigma$ sums.

Choose this for $\chi^0$, which is not extrapolated, with $N \ge 2 n_{\mathrm{occ}}$ when band extrapolation is enabled. Keep at least one spare band in `WFN.h5` above `number_bands` so multiplet closure can be verified.
{: .kw-details }

### `number_bands_chi`, `number_bands_sigma` {: .kw data-type="int" data-default="number_bands" }
<span id="number_bands_chi"></span><span id="number_bands_sigma"></span>Independent top band counts for the $\chi^0$ and $\Sigma$ sums.

Setting either key to a value that conflicts with an explicit `number_bands` stops with an error. Both edges enforce strict multiplet closure within 1 meV.
{: .kw-details }

### `nval` {: .kw data-type="int" data-default="recommended" }
Number of valence bands below the VBM or $E_F$ in the requested QP window ($b_1 = n_{\mathrm{occ}} - n_{\mathrm{val}}$).

Specify an explicit frontier subset near the gap or Fermi level rather than requesting deep semicore states, which waste compute and stay pinned to DFT in QSGW under the default `sc.semicore = "auto"`. If you omit `nval` while setting `ncond`, LORRAX automatically selects every valence band in `WFN.h5`. Interior cuts that would split a degenerate multiplet expand automatically at each $\bk$-point, and the resolved ranges appear under `BAND WINDOWS` in `gw.out`.
{: .kw-details }

### `ncond` {: .kw data-type="int" data-default="required" }
<span id="number_bands_protected"></span>Number of conduction bands above the CBM or $E_F$ in the active QP window $[0, n_{\mathrm{occ}} + n_{\mathrm{cond}})$.

In QSGW this sets the top $b_3$ of the rotating QP matrix, while bands above it form a scissored tail. The outer edge $b_3$ must land on a clean multiplet boundary within 1 meV. You may alternatively set `number_bands_protected` instead of `nval` and `ncond` (every occupied band plus conduction bands up to that total), though combining both forms stops with an error.
{: .kw-details }

### `sigma_omega_range` {: .kw data-type="float[2]" data-default="QP span ± 2 eV" }
<span id="sigma_omega_min_ev"></span><span id="sigma_omega_max_ev"></span>Energy window `[min_ev, max_ev]` for $\Sigma(\omega)$ in eV relative to $E_F$ (or the DFT VBM/midgap).

When omitted, LORRAX sets the range automatically from the requested QP band energy span padded by 2 eV on both sides. In QSGW this acts as a minimum floor: under the default `sigma_out_of_grid = "cover"`, the range expands if an updated QP eigenvalue moves outside it. Scalar forms `sigma_omega_min_ev`, `sigma_omega_max_ev`, and `qp_window_ev` are also accepted.
{: .kw-details }

### `broadening` {: .kw data-type="float" data-default="0.25" }
<span id="sigma_regularization_ev"></span>Finite, positive retarded broadening $\eta$ of $\Sigma^c(\omega)$ in eV (INI key `sigma_regularization_ev`).

On crossing product windows, the minimax real-time quadrature node count scales proportionally to $(\omega_{\max} - \omega_{\min}) / \eta$. Widening `sigma_omega_range` or lowering `broadening` therefore increases $\Sigma$ runtime directly ([Time–frequency transforms](../../theory/time-frequency.md#windows)).
{: .kw-details }

`[gw]` — Optional common settings
{: .kw-group }

### `band_extrapolation` {: .kw data-type="bool" data-default="true" }
<span id="use_band_extrapolation"></span><span id="sigma_band_extrapolation"></span>Extrapolates the dynamic $\Sigma^c$ band sum past `number_bands_sigma` using three multiplet-clean brackets, requiring `number_bands_sigma` $\ge 2 n_{\mathrm{occ}}$ ([Band extrapolation](../../theory/band-extrapolation.md)). Band extrapolation is disabled automatically on static modes (`cohsex` and `hf`) and must be set to `false` for `cd`.

### `head_correction` {: .kw data-type="str" data-default="auto" }
Treatment of the singular $\bq \to 0$ Coulomb head ([the q → 0 head](../../theory/q0-head.md)).

`"auto"` or `"full"` includes the macroscopic head, wings, and body local-field fold, and also enables the four-current direct head on 4c `full_tangential` and the dressed head on `bse_ladder`. Setting `"off"` disables the head for debugging, while passing an HDF5 path supplies a dense-$\bk$ `dipole.h5` / `onebody.h5` head on scalar insulator DFT runs (`head_dense_file`). Two geometry gates apply to `"full"`: `hl_ppm` requires 3D bulk (`GATE hl_head_3d_only`) unless `ppm_head_omega_h_ry` is set explicitly, and 2D slab metals refuse the scalar local-field head (`GATE slab_2d_scalar_metal_unsupported`; use `bispinor_route = "full_tangential"`, `head_correction = "off"`, or `"hf"`).
{: .kw-details }

`"auto"` `"full"` `"off"` `"<dense_dipole.h5>"`
{: .kw-values }

### `smearing` {: .kw data-type="float" data-default="unset" }
<span id="occ_smearing_width_ry"></span>Fermi–Dirac electronic temperature $k_B T$ in eV for metals (e.g. `0.1` eV ≈ 1160 K; typical literature range `0.05`–`0.1` eV ≈ 580–1160 K; converted internally to `occ_smearing_width_ry`). It is required when `WFN.h5` has fractional occupations and disallowed on insulators ([Metals](../../theory/metals.md)).

### `p_tolerance` {: .kw data-type="float" data-default="5.0" }
Target bare-exchange RMS error in meV for automatic ISDF point selection (`n_points = "auto"` and multi-start Coulomb refinement, in `[interp_points]` or `[gw]`; CLI `--tolerance`). Accepts any continuous float in the calibrated range `[1.0, 10.0]` meV; values outside `[1.0, 10.0]` are rejected ([Interpolation points](../../utilities/centroids.md)).

### `restart`, `do_preprocessing` {: .kw data-type="str | bool, bool" data-default="false, false" }
<span id="restart_1"></span><span id="do_preprocessing"></span>Controls inline preprocessing and authenticated reuse of `tmp/interactions.h5` and checkpoints ([Caches](dependencies.md#caches)).

- `false` (or `"fresh"`, the default) builds fresh ISDF interactions.
- `true` requires a committed, matching `tmp/interactions.h5` (and checkpoints when present) and stops on any missing or mismatched artifact; if `write_zeta = true` is requested while `tmp/zeta.h5` is absent, Stage 1 backfills `tmp/zeta.h5` without recomputing `W0_qmunu`.
- `"auto"` performs one collective rank-0 probe, reusing valid `tmp/interactions.h5` and checkpoints when present and building fresh otherwise.
- `"do_preprocessing"` enables `do_preprocessing = true` plus `"auto"` restart: `lorrax gw` probes `interp_points[_current].dat` and `onebody.h5` groups, prints both `PREPROCESSING CHECKLIST` and `RESTART CHECKLIST` in `gw.out`, and builds any missing preprocessing files in-process before Stage 1.
{: .kw-details }

`false` `true` `"auto"` `"do_preprocessing"`
{: .kw-values }

### `screening` {: .kw data-type="str" data-default="rpa" }
<span id="screening_diagrams"></span>Diagrammatic channel for $W$: `"rpa"` (default) for standard RPA screening, or `"bse_ladder"` for electron–hole BSE ladder vertex corrections on time-reversal-symmetric insulating scalar or two-component decks.

Ladder screening supports both one-shot `"g0w0"` and quasiparticle self-consistent `"qsgw"` ($\mathrm{QSG\hat{W}}$) under `"tangential"`, `"cohsex"`, and `"gn_ppm"`. Self-consistent `"bse_ladder"` with `head_correction = "full"` requires `sc.head_update != "off"` (`GATE w_bse_sc_head_requires_velocity`). Both routes require an insulator, orbit-closed interpolation points, verified time-reversal symmetry, and `relativity != "4c"`, and keep the RPA $W(0)$ rung in `tmp/interactions.h5`. `"w_rpa_resolvent"` is also accepted for one-shot COHSEX and GN-PPM resolvent cross-checks ([Ladder vertex corrections](../../theory/ladder-w.md)).
{: .kw-details }

`"rpa"` `"bse_ladder"`
{: .kw-values }

### `relativity` {: .kw data-type="str" data-default="scalar / 2c" }
<span id="bispinor"></span><span id="bispinor_gw"></span>Spinor carrier: `"scalar"` or `"2c"` for standard charge-only GW, or `"4c"` for four-component kinetic-balance Dirac current with Pauli charge.

Four-component runs (INI `bispinor = true`) use a second transverse-current point table (`interp_points_current.dat`, generated with `--density-mode current` or inline `do_preprocessing`). Pair `"4c"` with `bispinor_route` (INI `bispinor_gw`): `"bare_transverse"` is the default static Breit exchange for time-reversal-invariant crystals, `"full_tangential"` adds full-frequency four-current screening under tangential RPA with `head_correction = "full"`, and `"full_static_cohsex"` runs a one-shot static cross-check requiring `coulomb_truncation = "slab"` when the head is enabled.
{: .kw-details }

`"scalar"` `"2c"` `"4c"`
{: .kw-values }

### `sc` {: .kw data-type="table" data-default="max_iter = 30, tol_ev = 1e-4" }
QSGW self-consistency inline table, such as `sc = { max_iter = 6, tol_ev = 0.005, semicore = "auto", head_update = "berry" }`:

- `max_iter` <span id="sc_max_iter"></span>(default `30`): Anderson iteration budget. Reaching the limit unconverged stops with an error while preserving per-map outputs.
- `tol_ev` <span id="sc_tol_ev"></span>(default `1e-4` eV): convergence threshold on $\max\lvert E^{\mathrm{out}} - E^{\mathrm{in}}\rvert$ across the QP matrix. Typical production values are `0.005`–`1e-3` eV.
- `semicore` <span id="sc_semicore"></span>(default `"auto"`): pins deep semicore bands `[1:b1]` to DFT under `"auto"` or `"dft"`, or updates them with $\Sigma$ at their QP energies under `"qp"`.
- `frozen_core_bands` <span id="sc_frozen_core_bands"></span>(default `0`): keeps the lowest $N$ bands at their DFT block while keeping them in all band sums.
- `initial_qp_rotations_file` <span id="sc_initial_qp_rotations_file"></span>(default `""`): warm-starts QSGW from an earlier `sigma_mnk.h5` (`/qp_rotations`; legacy `qp_wfn_rotations.h5` also read). A matching `sc_checkpoint.h5` in the same directory resumes Anderson history.
- `head_update` <span id="sc_head_update"></span>(default `"berry"` when available): sets how the $\bq \to 0$ head tracks each QSGW map among `"berry"`, `"parallel_transport"`, `"dft_velocity"`, `"interband_commutator"`, and `"off"`. `"berry"` uses Berry curvature from `onebody.h5` (`/parallel_transport`, or legacy `parallel_transport.h5`) for $[\mathbf{A}_\bk, \Sigma_\bk]$ and is selected automatically on tangential QSGW when those links exist. Under QSGW with `screening = "bse_ladder"` and `head_correction = "full"`, `"off"` is refused (`GATE w_bse_sc_head_requires_velocity`).

### `interp_points_file`, `interp_points_file_current`, `onebody_file` {: .kw data-type="path" data-default="auto-discovered" }
<span id="centroids_file"></span><span id="centroids_file_current"></span><span id="onebody_file"></span>Optional overrides for the charge interpolation points (`interp_points.dat`), 4c current interpolation points (`interp_points_current.dat`), and unified one-body container (`onebody.h5`). Aliases `centroids_file` and `centroids_file_current` remain accepted.

When omitted, LORRAX auto-discovers `interp_points[_current].dat` (falling back to a unique legacy `centroids_frac_*[_current].txt`) and `onebody.h5` (falling back to legacy standalone `kin_ion.h5`, `dipole.h5`, and `parallel_transport.h5`). Optional DFT+U inputs `hubbard_input` and `hubbard_occupations` also sit in `[gw]`; overrides for legacy standalone `kin_ion_file`, `parallel_transport_file`, and `report_file` live under `[expert]`.
{: .kw-details }

### `bare_coulomb_cutoff`, `screened_coulomb_cutoff`, `zeta_cutoff` {: .kw data-type="float" data-default="WFN ecutwfc" }
<span id="bare_coulomb_cutoff"></span><span id="screened_coulomb_cutoff"></span><span id="zeta_cutoff"></span>Plane-wave $\bG$-sphere cutoffs in Ry for bare exchange $V_\bq$, screened Dyson $V_\bq^{\mathrm{scr}}$, and optional `tmp/zeta.h5` writes (`screened_coulomb_cutoff <= bare_coulomb_cutoff <= zeta_cutoff`).

Leaving `screened_coulomb_cutoff` unset (or equal to `bare_coulomb_cutoff`) uses a single $V_\bq$ with zero overhead. Setting `screened_coulomb_cutoff < bare_coulomb_cutoff` splits a separate `V_qmunu_scr` in `tmp/interactions.h5` built at `screened_coulomb_cutoff` for RPA Dyson screening while keeping bare exchange at `bare_coulomb_cutoff`—useful for direct comparisons against BerkeleyGW `epsilon_cutoff`. Split cutoffs require RPA screening (`screening = "rpa"`), `screening_source = "compute"`, and non-packed relativity (`scalar`, `2c`, or `4c` `bare_transverse`), and must exceed the long-range channel plane waves.
{: .kw-details }

### `write_zeta`, `write_wfn`, `write_poles`, `write_qsgw_datasets` {: .kw data-type="bool" data-default="false" }
<span id="write_zeta_file"></span><span id="write_wfn_h5"></span><span id="write_poles"></span><span id="write_qsgw_datasets"></span>Opt-in output switches in `[gw]`, all `false` by default (aliases `write_zeta_file` and `write_wfn_h5` remain accepted):

- **`write_zeta`** (default `false`): writes `tmp/zeta.h5` (roughly 0.4–5 TB on large grids). Leave `false` for all native LORRAX workflows—GW restarts, BSE (including `kgrid_fine`), `lorrax exciton-bands`, `lorrax downfold`, and TD-aGW all read `tmp/interactions.h5` alone. Set `true` only when exporting plane-wave `epsmat.h5`/`bsemat.h5` to BerkeleyGW (or backfill later via `restart = true`, `write_zeta = true`, `frequency_dependence = "hf"`).
- **`write_wfn`** (default `false`): writes rotated `WFN_qp.h5` at end of run (rotations are always written to `sigma_mnk.h5` `/qp_rotations`, and `lorrax rotate-wfn` can generate `WFN_qp.h5` offline).
- **`write_poles`** (default `false`): exports tangential pole factors $\sqrt{2\Omega}\,b$ and $\Omega^2$ to `tmp/mpa/<label>_poles.h5`.
- **`write_qsgw_datasets`** (default `false`): adds `sigma_xc_qsgw_kij_ev` (plus `qp_static_cohsex_ev` on COHSEX and `qp_omega0_ev` under `sigma_omega_grid_debug = true`) to `sigma_mnk.h5`.
{: .kw-details }

## Expert overrides {: #expert }

Place low-level GW overrides inside `[expert]` in `lorrax.in`, or directly under `[cohsex]` in a legacy INI deck. Energies in `[expert]` are in Ry unless the key ends in `_ev`.

### Screening, tangential model, and PPM

| Key | Default | Role |
|---|---|---|
| <span id="sigma_w_accuracy"></span>`sigma_w_accuracy` | `"production"` | Tangential pole recipe tier: `production`, `compact`, `compact_narrow`, `optical`, `ordered_optical`, or `relaxed`. `relaxed` also sets an omitted `sigma_quadrature_eps` to `5e-4` ([Tangential W](../../theory/tangential-w.md#sup-line)). |
| <span id="sigma_w_qp_window_ev"></span>`sigma_w_qp_window_ev` | `"-2.5:2.5"` | Optical accuracy window in eV relative to $E_F$ for `optical` and `ordered_optical` ([optical pole prescription](../../theory/tangential-w.md#sup-line)). |
| <span id="sigma_w_support_sites_ev"></span>`sigma_w_support_sites_ev` | `""` | Debug override `"<line list> \| <imag list>"` (optional `\| <line height>`) in eV replacing the tangential support ladders. |
| <span id="minimax_target_error"></span>`minimax_target_error` | `1e-6` | Target accuracy for $\chi^0$ minimax rules: absolute in Ry⁻¹ for static and HL-probe, relative for GN-probe; ignored by tangential. |
| <span id="minimax_max_nodes"></span>`minimax_max_nodes` | `64` | Node cap for static and HL-probe $\chi^0$ rules. |
| <span id="screening_source"></span>`screening_source` | `"compute"` | `"compute"` for native $\chi^0$ and Dyson solves, or `"bgw_epsmat"` to import projected BerkeleyGW $W$ on one-shot COHSEX or GN-PPM with `restart = true`. |
| <span id="write_w"></span>`write_w` | `false` | Debug dump of the full tangential $W^c$ response bank, roughly 16 times larger than `write_poles` and unused by downstream drivers. |
| <span id="ppm_omega_p"></span>`ppm_omega_p` | `2.0` GN, `200` HL | Plasmon-pole probe frequency in Ry: imaginary $i\omega_p$ for GN-PPM, or real $\omega_p > \Delta_{\max}$ for HL-GPP. |
| <span id="ppm_invalid_mode"></span>`ppm_invalid_mode` | `"static_limit"` | Fallback for modes without a valid $\Omega^2$: `static_limit` matches BGW mode 3, `zero` matches mode 0, and `2ry` matches mode 2 using `ppm_fallback_omega` (default `2.0` Ry). |
| `ppm_head_omega_h_ry` | computed | Optional direct override of the PPM $\bq \to 0$ head pole frequency $\Omega_h$ in Ry. |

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
| `band_extrapolation_checkpoints` | `""` | Comma-separated absolute band counts read off the same $\Sigma$ sweep for convergence studies (one-shot scalar tangential only). |
| <span id="no_degen_averaging"></span>`no_degen_averaging`, <span id="degen_avg_tol_ry"></span>`degen_avg_tol_ry` | `false`, `1e-6` | Disable or adjust the tolerance in Ry for BerkeleyGW-style averaging of written $\Sigma$ diagonals over degenerate DFT states. |

### Contour deformation {: #cd }

Active only when `frequency_dependence = "cd"` (`compute_mode = "cd"`, [Contour deformation](../../theory/contour-deformation.md)). Knot chunks and internal band tiles are sized automatically (override only via [`LORRAX_CD_KNOT_CHUNK` / `LORRAX_CD_BAND_TILE`](../../using/environment.md#memory)).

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

### Head, Coulomb, QSGW, and four-current overrides

| Key | Default | Role |
|---|---|---|
| <span id="wcoul0_source"></span>`wcoul0_source` | `"s_tensor"` | Direct head source: `"s_tensor"` from `onebody.h5` (`/dipole`) / `dipole.h5`, or `"epshead"` from static `eps0mat.h5`. |
| <span id="vhead"></span>`vhead`, <span id="whead_0freq"></span>`whead_0freq`, <span id="whead_imfreq"></span>`whead_imfreq` | computed | Manual overrides for the bare head, static screened head $W_h(0)$, and GN probe head $W_h(i\omega_p)$. |
| `head_dense_file`, `head_minibz_average`, `wcoul0_eta` | `""`, `false`, `0.0` | Dense-$\bk$ scalar DFT head file, mini-BZ cell-average head (must match fine-grid BSE), and head broadening in Ry. Metallic head runs also accept `head_drude_gamma0_ev` and `head_drude_gamma_width_ev`. |
| `zeta_rcond`, `zeta_nband` | `1e-8`, top band | Charge $\zeta$ Gram pseudo-inverse cutoff and optional narrowed $\zeta$-fit band ceiling. |
| <span id="mc_average_vcoul_body"></span>`mc_average_vcoul_body` | `true` | Monte Carlo mini-BZ average of $v(\bq+\bG)$ at every $\bq \neq 0$; see also `mc_average_placement` (`off` or `bgw`) and `mc_average_placement_vcoul`. |
| <span id="use_bgw_vcoul"></span>`use_bgw_vcoul`, <span id="bgw_vcoul_file"></span>`bgw_vcoul_file`, <span id="bgw_vcoul_sym_wfn"></span>`bgw_vcoul_sym_wfn` | `false`, `""`, `""` | Read $v(\bq,\bG)$ from a BerkeleyGW `vcoul` file for cross-code comparisons only. |
| <span id="density_self_consistent"></span>`density_self_consistent` | `true` (QSGW) | Rebuild $V^{\mathrm H}$ from rotated QP orbitals on every QSGW map; `false` is disallowed on four-component runs. |
| <span id="sc_history_depth"></span>`sc_history_depth`, <span id="sc_on_ibz"></span>`sc_on_ibz`, <span id="sc_dump_dir"></span>`sc_dump_dir` | `20`, `true`, `""` | QSGW Anderson history depth, IBZ storage for $H$, $E$, and $U$, and diagnostic dump directory. |
| <span id="occ_broadening"></span>`occ_broadening`, `occupation_clamp_tol` | `0.0`, `1e-8` | Methfessel–Paxton smearing in eV for the QSGW insulator velocity head, and snap tolerance for metallic occupations near 0 or 1. |
| `bispinor_transverse_hartree`, `bispinor_transverse_exchange`, `bispinor_transverse_exchange_skip_bands`, `bispinor_semicore_fold`, `static_gauge_hall_file`, `sigma_lorentz_debug_output` | `true`, `true`, `0`, `false`, `""`, `false` | Four-current channel switches, Hall pseudovector file, and per-map Lorentz matrix debug dumps. |

### Runtime, storage, and file overrides

| Key | Default | Role |
|---|---|---|
| <span id="write_restart_tensors"></span>`write_restart_tensors` | `true` | Persist `tmp/interactions.h5` (and 4c `tmp/v_bispinor.h5`). Required for restarts, downfolding, and BSE. |
| <span id="report_file"></span>`report_file` | `"gw.out"` | Path of the rank-0 production report. |
| <span id="kin_ion_file"></span>`kin_ion_file`, <span id="parallel_transport_file"></span>`parallel_transport_file` | `"kin_ion.h5"`, `"parallel_transport.h5"` | Legacy standalone one-body overrides used when `onebody.h5` is absent or explicitly bypassed. |
| <span id="memory_per_device_gb"></span>`memory_per_device_gb` | `0.0` | Per-device planning budget in decimal GB (`0` auto-detects). Dense linear algebra routing (local vs distributed cuSOLVERMp/ELPA/ScaLAPACK) and three-tier residency spill are automatic from live headroom ([clusters](../../using/clusters.md#linalg)). |
| `sigma_diag_file`, `eqp0_file`, `eqp1_file`, `sigma_omega_h5_file`, `sigma_freq_debug_output`, `sigma_freq_debug_file` | standard names | Override default output filenames or enable `sigma_freq_debug.dat`. |
| `ecutrho`, `htransform_qr_eps` | `ecutwfc`, `1e-3` | Preprocessor density-grid cutoff in Ry and rank cutoff of the `htransform` nodal Gram pseudo-inverse. |

### Strict validation gates

Incompatible combinations stop before Stage 1 with a named gate rather than silently ignoring a key or applying an uncalibrated formula:

| Gate | Trigger | Fix |
|---|---|---|
| `screened_coulomb_cutoff_*` | `screened_coulomb_cutoff` exceeds `bare_coulomb_cutoff`, falls below LR channels, or is paired with `bse_ladder`, `bgw_epsmat`, or packed 4c screening | Set `screened_coulomb_cutoff <= bare_coulomb_cutoff` above the LR shell on scalar/2c/`bare_transverse` RPA runs, or leave unset. |
| `sys_dim_unsupported` | `coulomb_truncation = "box"` or 1D in GWJAX | Use `"none"` (3D) or `"slab"` (2D). |
| `hl_head_3d_only` | `hl_ppm` with `head_correction = "full"` on 2D slab | Use `gn_ppm` or `tangential`, set `ppm_head_omega_h_ry`, or set `head_correction = "off"`. |
| `slab_2d_scalar_metal_unsupported` | 2D slab metal with scalar local-field `head_correction = "full"` | Use `bispinor_route = "full_tangential"`, `head_correction = "off"`, or `"hf"`. |
| `w_bse_sc_head_requires_velocity` | QSGW `bse_ladder` with `head_correction = "full"` and `sc.head_update = "off"` | Enable a velocity head update (`"berry"`, `"interband_commutator"`, or `"dft_velocity"`) or set `head_correction = "off"`. |

## Retired keys and environment-only overrides {: #retired }

All retired keys below **refuse at parse time** with exact replacement instructions so old decks never silently drift:

- **Retired legacy INI aliases:** `nband` → `number_bands`; `do_screened` → `compute_mode`; `use_ppm_sigma` / `ppm_model` → `compute_mode = gn_ppm | hl_ppm`; `self_consistent` → `qp_solver = self_consistent`; `sigma_at_dft_energies` → `qp_solver = one_shot_dft`; `sigma_band_extrapolation` → `use_band_extrapolation`; `do_G0` → `head_correction = full | off`. In `lorrax.in`, `[system] sys_dim` is retired in favor of `coulomb_truncation`.
- **Retired single-value dead keys:** `screening_method` (always minimax), `w_head_densify` (always `srlr`), <span id="band_extrapolation_estimator"></span>`band_extrapolation_estimator` (always `spectral_shell`), `zeta_ridge` (always rank-truncated `zeta_rcond`), `gamma_contract_mode` (fixed `take`), <span id="sc_accelerator"></span>`sc_accelerator` (always Anderson), and <span id="sc_mixing"></span>`sc_mixing` (linear mixing retired).
- **Removed MPA and legacy keys:** `compute_mode = mpa` / `frequency_dependence = "mpa"` and all `mpa_*` keys (scalar head fit uses its converged defaults), `bgw_metal_q0_treatment`, `bgw_metal_q0_vector`, `sigma_frequency_integration`, `sigma_w_model`, `fermi_reference`, `minimax_energy_reference`, `sigma_quadrature_cache_dir`, `write_eqp2`, `eqp2_*`, `htransform_rank_multiplier`, `htransform_qrcp_seed`, and retired solver keys (`linalg`, `distributed_*`, `w_dyson_solver`, `eigh_backend`, `sc_eigh`, `qp_solver = fixed_point`).
- **Chunk, tile, and storage keys moved to environment variables:** `vq_g_chunk_size` (`LORRAX_VQ_G_CHUNK_SIZE`), <span id="ladder_probe_chunk"></span>`ladder_probe_chunk` (`LORRAX_LADDER_PROBE_CHUNK`), <span id="cd_knot_chunk"></span>`cd_knot_chunk` (`LORRAX_CD_KNOT_CHUNK`), <span id="cd_band_tile"></span>`cd_band_tile` (`LORRAX_CD_BAND_TILE`), `wfn_fi_q_chunk` (`LORRAX_WFN_FI_Q_CHUNK`), <span id="restart_q_storage"></span>`restart_q_storage` (`LORRAX_RESTART_Q_STORAGE`), and <span id="qp_rotations_k_storage"></span>`qp_rotations_k_storage` (`LORRAX_QP_ROTATIONS_K_STORAGE`). Leave them unset in normal runs; see [Environment variables](../../using/environment.md#memory).
