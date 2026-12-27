# GW driver and configuration contracts

Binding contracts of `gw.gw_jax` and `gw.gw_config` (whose docstrings point
here). Users want the [input reference](../input_reference.md), which owns
every deck key and default; [design decisions](../architecture/decisions.md)
override anything here.

## Driver invariants (`gw.gw_jax`)

- **One timing table summing to wall.** `main()` calls `timing.reset()` and
  `_close_timing` closes with `timing.report(wall=...)`, decomposing startup
  (`RUNTIME.facts["elapsed"]`) into `gw_jax.runtime_stack.*` and
  `gw_jax.imports`. Refused runs print the same table (`_report_refused_run`).
- **Refuse before compute.** Deck-only checks run in
  `LorraxConfig.from_input_file` (`_apply_input_envelope`, screening-diagram,
  HL-PPM, CD, bispinor, metal-q0 refusals), followed by
  `refuse_unimplemented_compute_mode` and `validate_band_extrapolation` before
  opening `WFN.h5`. Material checks (`validate_material_inputs`) run right
  after the WFN header, and TRS checks once symmetry tables exist — never
  after a $\zeta$ fit.
- **Single mesh & HDF5 probe.** `runtime.initialize_communicator_stack` builds
  and warms `RUNTIME.mesh` once (never call `prepare_mesh()` again).
  `file_io.hdf5_owner.probe` checks `/proc/self/maps` at startup and after
  each SC store cycle for dual-`libhdf5` writes.
- **Provenance, single `HeadResolver`, & SC map 0.** `gwjax.out` logs the head
  policy, bispinor route (`packed_bare_transverse_route`), and resolved
  $\zeta$-fit edge (`resolve_zeta_fit_edge`). One `HeadResolver` in
  `_run_gw_stages` memoizes $q \to 0$ samples across all stages. Under
  `qp_solver = self_consistent`, `_run_oneshot_sigma` is skipped so map 0
  evaluates $\Sigma$ at $U = I$
  ([self-consistency §2](../self_consistency.md#2-band-treatment)).
- **Numerical & output guards.** One-shot $\Sigma_x$ diagonals are checked
  negative (`sanity.check_sign`; `LORRAX_SANITY=strict` refuses).
  `common.sanity.refuse_nonfinite` refuses non-finite `kin_ion`, $\Sigma$, or
  $E_{\mathrm{QP}}$ before/after QP `eigh` (`LORRAX_ALLOW_NONFINITE_RESULT=1`
  downgrades to a warning). Writers read bounded `(nk, nb)` diagonals only (no
  band-sharded `(nk, nb, nb)` host gathers). `degen_average` touches reported
  diagonals only, never operators being diagonalized.
- **Retired keys refuse by name.** `write_eqp2` and `eqp2_*` refuse at parse
  time (`GATE eqp2_retired`); `sigma_omega_grid_debug` is a live opt-in debug
  key (`DebugConfig.sigma_omega_grid_debug`, default `false`).

## Configuration contracts (`gw.gw_config`)

### Parsing & normalization

- **TOML (`lorrax.in` / `lorrax.toml`) and legacy INI (`[cohsex]`).**
  `common.deck_toml` maps TOML tables (`[gw]`, `[interp_points]`, etc.) into
  the flat deck dict before `read_lorrax_input` validates it. Parsing is
  strict: unknown keys aggregate with line numbers (`_deck_key_line`), retired
  keys refuse with replacements, trailing `;` comments refuse, and missing
  `sys_dim` refuses (`GATE sys_dim_required`). `LorraxConfig.raw_input_keys`
  tracks explicitly named keys.
- **`LorraxConfig.from_input_file`** builds the frozen record once
  (`resolve_hardware=False` skips device probes for preflight). Only explicit
  `restart = true` enters the restart loader.
- **`env_float` & strict normalizers.** Unparseable env floats print a sanity
  notice or raise (`refuse=True`), never silently defaulting.
  `coerce_compute_mode`, `coerce_screening_diagrams`, `coerce_head_correction`,
  `coerce_bispinor_gw_mode`, and `head_channel.normalize_placement` refuse
  typos naming the legal set.

### Self-energy, solver & frequency axes

- **`ComputeMode` (6 live values)** & TOML **`[gw] frequency_dependence`**:
  `x_only`, `cohsex`, `gn_ppm`, `hl_ppm`, `cd`, `tangential`. Elementwise body
  MPA is removed (`GATE compute_mode_mpa_removed` in `coerce_compute_mode`;
  `GATE mpa_removed` in `src/common/deck_toml.py`). TOML
  `[gw] frequency_dependence` (`_FREQ_TO_MODE`) maps `"tangential"`,
  `"gn_ppm"`, `"hl_ppm"`, `"cd"` / `"contour_deformation"`, `"cohsex"`, and
  `"hf"` / `"x_only"` directly to `compute_mode`. `is_dynamic` is true for
  `gn_ppm`, `hl_ppm`, `cd`, `tangential`; `is_pole_route` is `tangential`
  only; `ppm_model` is `'gn'`, `'hl'`, or `None`; `sigma_w_model_of` returns
  `"tangential"`, `"cd"`, or `"none"`. `compute_mode = auto` resolves to
  `gn_ppm` / `hl_ppm` / `x_only` (refused on metals).
- **`QPSolver` & `SigmaChannel`.** `QPSolver` (`one_shot_dft`,
  `self_consistent`; `fixed_point` retired) is orthogonal to `compute_mode`
  ([self-consistency](../self_consistency.md)). `hl_ppm` refuses
  `self_consistent` (`GATE hl_ppm_one_shot_only`). `SigmaChannel`
  (`X`, `SX`, `COH`, `C_OMEGA`) and `MODE_SIGMA_CHANNELS` govern outputs.
- **Band extrapolation & $\omega$ grid.** `resolve_band_extrapolation`
  resolves `use_band_extrapolation` (legacy alias `sigma_band_extrapolation`
  is retired and refuses at parse time via `runtime.renames`);
  `band_extrapolation_is_consumable` is true for GN/HL-PPM and tangential
  scalar / bispinor (`bare_transverse`, `full_tangential` CC) routes
  (`mpa_sigma_runs_scalar_executor`). `sigma_stage_modes` returns all stage
  modes for run-level refusals. `omega_grid_ev` returns `sc_omega_grid_ev`
  once `gw.qp_support` grows it, else the requested grid/patches
  (`GATE sigma_coarse_window`); on shell only its extent is read.
- **Band tail.** `refuse_unsupported_band_tail` refuses at parse time every
  route that would ignore `w_band_tail` / `sigma_band_tail`
  (`_band_tail_extrapolation` pairs the two keys and turns the extrapolation
  off); `gw.band_tail` refuses what needs the WFN. `band_tail_identity` adds
  the keys, `number_bands_sigma` and `BAND_TAIL_SCHEME` to the W-model,
  Σ-checkpoint and artifact identities, and nothing when both keys are off.
  The W model's identity leaves the Σ band count out, because a restart may
  change it. `BAND_TAIL_SCHEME` goes up whenever the same deck gives other
  numbers. `band_tail_stamp` names the tail in the eqp headers and
  `sigma_mnk.h5`.

### Screening, layout & automatic linear algebra

- **`HeadCorrection` & `ScreeningConfig`.** `HeadCorrection` is `full` or
  `off`. `ScreeningConfig.method` accepts `minimax` only; `diagrams`
  (`ScreeningDiagrams`) selects `w_rpa`, `w_bse`, or `w_rpa_resolvent`.
  `refuse_unsupported_screening_diagrams` enforces `_W_BSE_REFUSALS` (refuses
  `x_only`, `hl_ppm`, `cd`, `mc_average_placement != off`, `bispinor = true`,
  constant tangential head overrides, and SC `head_correction = full` with
  `sc_head_update = off`; metals refuse at stage; `w_bse` requires measured
  TRS) and `_W_RPA_RESOLVENT_REFUSALS` (refuses `x_only`, `hl_ppm`,
  `tangential`, `cd`, `self_consistent`, `mc_average_placement != off`).
  `refuse_unsupported_screening_source` gates `screening_source = bgw_epsmat`
  to `cohsex` / `gn_ppm`.
- **Automatic linear algebra (`linalg` key retired).** `linalg` and all legacy
  per-op LA keys are retired and refused at parse time (full list in
  `UPGRADE_NOTES.md`, "Automatic LA routing"). Local-batch vs 2-D distributed
  routing is automatic from device room, mesh, and matrix size via
  `distrib_la.plan.decide_route` ([`distrib_la`](../services/distrib_la.md),
  [dense LA](../architecture/dense_linear_algebra.md)).
- **`BackendConfig` & `MemoryConfig`.** `BackendConfig` holds live deck key
  `zeta_rcond` plus internal fixed fields `charge_zeta_solve = "rank_truncate"`,
  `zeta_ridge`, and `gamma_contract_mode = "take"` (none of these three are live
  deck keys — all refuse at parse time via `runtime.renames`).
  `MemoryConfig.per_device_gb` holds the run budget
  ([memory model](../architecture/memory-model.md#budget)).

### Band counts, four-current envelope & loop configs

- **`resolve_band_counts` / `BandCounts`.** Single precedence owner:
  `number_bands` sets the umbrella count (legacy alias `nband` is retired and
  refuses at parse time via `runtime.renames`), `number_bands_chi` and
  `number_bands_sigma` override their consumers, conflicting values raise
  `BandCountConflict`, and `BandCounts.isdf = max(chi, sigma)`. `zeta_nband`
  may only narrow `[1, isdf]` and resolves against padded `b4` in
  `resolve_zeta_fit_edge`.
- **`BispinorGWMode` & packed envelope.** Values: `bare_transverse`,
  `full_tangential`, `full_static_cohsex` (retired spellings refuse in
  `coerce_bispinor_gw_mode`). `packed_static_envelope` is the single condition
  table read by `packed_bare_transverse_route` and
  `refuse_unsupported_bispinor_gw` (which requires live direct fields for
  bispinor QSGW, `GATE bispinor_self_consistency_requires_live_four_current`).
  Route predicates (`packed_photon_screens_current`,
  `uses_static_photon_response`, `packed_photon_replaces_charge_sigma`,
  `uses_dynamic_packed_photon_route`, `uses_coupled_photon_head`,
  `uses_direct_bispinor_tangential_head`, `folds_scalar_head`) and
  `incumbent_bispinor_head_record` govern driver dispatch.
- **Occupations, `SCConfig`, `BSEConfig` & `LorraxConfig`.**
  `occ_broadening_ry` prefers metal Fermi-Dirac `occ_smearing_width_ry` over
  MP1 `occ_broadening` (half of QE `degauss`); `_validate_occupation_smearing`
  forbids combining both (`GATE metal_sc_head_update_disabled`).
  `infer_material_class` + `validate_material_inputs` require `tangential`,
  `cd`, or `x_only` plus Fermi-Dirac width on metals. `SCConfig` fixes
  `accelerator = "anderson"` (the `sc_accelerator` deck key is retired and
  refuses at parse time via `runtime.renames`; direct API construction enforces
  `GATE sc_accelerator_anderson_only`), `semicore` (`dft`/`qp`), and
  `head_update` (`uses_metal_direct_drude_head`).
  `BSEConfig.get_centroids_fi` gates `compute_wfns_fi`. `LorraxConfig` is the
  frozen top-level record threaded through the driver.
