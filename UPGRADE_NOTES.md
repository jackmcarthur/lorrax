# Upgrade notes

User-visible breaking changes, default changes, and key retirements since
v1.0 (Dec 2026), newest first. Binding rulings:
[Design decisions](docs/architecture/decisions.md); pre-1.0 entries
(Aug–Nov 2026): `git log -p UPGRADE_NOTES.md`.

---

## v1.0+ Breaking Changes & Defaults (Dec 2026)

### 2027-01-01 — forces on atoms with fewer projector functions than their neighbours

- **Forces move in cells that meet two conditions:** the atoms have different numbers of
  projector functions (one per projector and $m$; for example O with 13 next to C with 14 or
  Mg with 17), and the projectors are transformed in pairs, which the band tail does if all
  FFT grid sizes are odd or every axis with an even size is orthogonal to the others (the
  cubic box of a molecule, cubic, tetragonal and orthorhombic cells). What moves is the $E_c$
  part of `rpa_forces.dat` and the forces on carriers and excitons (`gw_density_forces.dat`).
  A zero row that pads the smaller atom came back from a shared transform as rounding and was
  counted as a projector in the envelope behind the local functions; the force pass divided
  by another envelope ([theory](docs/theory/rpa-forces.md#closure)). In a CO molecule the
  $E_c$ force on O changes by up to 0.054 eV/Å of 3.6 and its error against the exact
  derivative falls from 0.098 to 0.049 eV/Å. In MgO (27³ grid) the force on O differed
  between one and four GPUs by 0.006 eV/Å of 0.028 and is now the one-GPU value on any
  number of GPUs. Silicon, GaAs, NaCl and the hBN sheet at 60 Ry (fcc and hexagonal cells
  with even grid sizes) keep every digit. $E_c$ does not change.
- **Quasiparticle levels of such cells move a little** (default closure, `w_band_tail` with
  `sigma_band_tail`), because the local functions are cut by their weight under the envelope:
  in CO by 0.07 meV or less near the gap and up to 0.5 meV for states 18 eV above the highest
  occupied level; in MgO at 60 Ry the levels differed between one and four GPUs by up to
  0.36 meV (0.07 near the gap) and now agree in every digit. With `band_tail_moments = 5` the
  projector rows were never transformed in pairs, and nothing changes.
- **The warning `w_band_tail_atom_overlap`** counted the same row: it no longer appears in
  MgO on several GPUs (0.014 → 0.001) and reports 0.022 instead of 0.026 in CO.

### 2027-01-01 — band tail scheme 5; new contents of `exciton_gradient.h5`

- **Runs with `w_band_tail`:** the closure above the stored bands no longer chooses
  between discrete repairs, and with `band_tail_moments = 5` the omitted bands count
  from the mean energy of the first one. Levels near the gap move by up to 0.3 meV, with
  five moments and few bands by several meV. `BAND_TAIL_SCHEME` is 5.
- **Runs with `band_tail_exact`** (and with `band_tail = true`): the stored pairs of two filled bands leave the closure of W with
  one exact product ([theory](docs/theory/band-tail.md#filled)). The levels no longer depend on the set of interpolation points
  through these pairs; they move by up to 0.7 meV in MgO and by up to 5 meV in a sheet with vacuum (hBN, single point sets). The
  identity of the W model names the key: a W model made without it, or before this change with it, is not reused.
- **Old files:** W models (`tmp/screening/*/model.h5`) and Sigma checkpoints of scheme 4
  are refused on a restart (`GATE tangential_store`): repeat the GW run in a new
  directory. `zeta.h5` and the V(q) and orbitals in `interactions.h5` stay valid. The BSE still
  reads a static W0 of scheme 4 and names its scheme in the log.
- **`exciton_gradient.h5`** holds the amplitudes and band energies of the excitons instead of
  slopes at the interpolation points. Files of older BSE runs are refused
  (`GATE exciton_gradient_amplitudes`): repeat the BSE run.
- **Forces** refuse `band_tail_moments = 5`, `band_tail_outside`, `band_tail_exact` and
  `w_imaginary_samples` when the deck is read (`GATE band_tail_outside_forces`); with
  `forces_only` the first three were ignored before.
- **New keys:** `band_tail = true` sets the recommended closure
  ([settings](docs/theory/band-tail.md#settings)); `zeta_rank` keeps the same number of
  functions in every ISDF fit ([input reference](docs/input_reference.md));
  `rpa_forces_outside = true` adds to the RPA correlation energy of the force pass, and to
  its force, the pairs of omitted transitions outside of the space of the interpolation
  vectors ([equations and numbers](docs/theory/rpa-forces.md#outside)). It is off by
  default, and nothing changes without it.
- **New keys of the quasiparticle path, all `false` by default:** `band_tail_indicators = true`
  writes `band_tail_indicators.dat` beside `sigma_diag.dat` (output only): for every state,
  half the distance of the two estimates of the closure and the term outside of the
  interpolation space; use it to judge whether a run has enough stored bands
  ([what the numbers are worth](docs/theory/band-tail.md#indicators)).
  `w_imaginary_samples = true` takes W from eight samples on the imaginary axis, with the
  band tail in them, in the place of the complete pole model; use it for band-diagonal
  one-shot energies near the gap, without head correction, forces or a BSE run after it
  ([theory and limits](docs/theory/band-tail.md#samples)). `w_samples_without_poles = true`
  (only with the former) leaves the single poles out, for comparisons.
  `band_tail_indicators` is refused together with `w_imaginary_samples`
  (`GATE w_imaginary_samples_indicators`): the stage that reads the samples does not form
  the two estimates apart.

### 2026-12-30 — `nlcc = true`: the core charge's exchange–correlation is in the energies

- **Results move for pseudopotentials with a core charge** (nonlinear core
  correction; in PseudoDojo for example Al, Si, O, Cl and S). `/kin_ion` now also
  holds $V_{xc}[\rho_\mathrm{val}+\rho_\mathrm{core}] - V_{xc}[\rho_\mathrm{val}]$, the
  interaction of the valence electrons with the core charge, which neither the
  pseudopotential nor $\Sigma$ contains. In NaCl the $G_0W_0$ gaps grow by 0.29 to
  0.40 eV and then agree to 3 meV with a pseudopotential that needs no core
  charge. Without a core charge nothing changes.
- **BerkeleyGW:** the new default matches `vxc.dat`; `nlcc = false` keeps the old
  energies and matches `use_kihdat`
  ([§4.5](docs/how-to/berkeleygw-users.md#vxc)).
- **Old files:** a `kin_ion.h5` or `onebody.h5` from before the key is refused if a
  pseudopotential of the run has a core charge (`GATE kin_ion_nlcc`);
  `restart = do_preprocessing` rewrites it. Magnetic, hybrid and other non-PBE
  runs go on without the term and warn.
- **No new package:** `psp.xc` now evaluates nonmagnetic PBE itself. Only the
  spin-polarized PBE of a magnetic `psp.run_dense_h` still imports `jax_xc`.

### 2026-12 — Single `lorrax` CLI, TOML `lorrax.in`, MPA removal, and automatic LA routing

- **Single `lorrax` CLI & TOML deck (`lorrax.in` / `lorrax.toml`).** Installs
  `lorrax <subcommand>` (`qe2wfn`, `interp-points`, `onebody`, `gw`, `bands`,
  `bse`, `exciton-bands`, `downfold`, `epsmat`, `bsemat`, `rotate-wfn`, `tdgw`,
  `doctor`, `migrate`) and retires `lorrax-*` scripts. Convert legacy
  `[cohsex]` INI decks with `lorrax migrate -i old.in -o lorrax.in`, then check
  with `lorrax doctor -i lorrax.in`. Note: `lorrax migrate` parses the input
  via `gw_config.read_lorrax_input` first, so remove any retired keys from old
  INI decks before migrating.
- **Elementwise body MPA removed & manual LA keys retired.** `ComputeMode` has
  six live values (`x_only`, `cohsex`, `gn_ppm`, `hl_ppm`, `cd`, `tangential`);
  requesting `mpa` or any manual LA key refuses at parse time (see Tombstone
  Table below; dense-LA routing is automatic via `distrib_la.plan.decide_route`,
  [`distrib_la`](docs/services/distrib_la.md)).
- **Unified `onebody.h5` & rectangular `dipole.h5`.** `file_io.onebody` unifies
  `/kin_ion`, `/dipole`, `/parallel_transport`, and `/hall`;
  `psp.get_dipole_mtxels --dipole-band-rows N` writes `(3, nk, N, nb)` rows
  (`DIPOLE_BAND_ROWS_ATTR`).
- **Compact & optical tangential accuracy presets.** `compute_mode = tangential`
  accepts `sigma_w_accuracy = compact`, `compact_narrow`, `optical`, and
  `ordered_optical` (plus `production` default and `relaxed`) to cut samples
  and poles; existing restart identities stay intact.

### 2026-12-15 — `write_wfn_h5` defaults to `false`; QP wavefunction rotation hardened

- `write_wfn_h5` now defaults to `false` (compact `qp_wfn_rotations.h5` is still
  written unconditionally for BSE, `htransform`, and SC restart). No results move;
  `write_wfn_h5 = true` also now writes `WFN_qp.h5` on symmetry-reduced IBZ WFNs
  via `reduce_full_bz_to_file_wedge` (preserving metallic `occ`/`ifmin`/`ifmax`
  and `mf_header`). Set `write_wfn_h5 = true` or run
  `lorrax rotate-wfn WFN.h5 qp_wfn_rotations.h5` on demand.

### 2026-12-08 / 2026-12-07 — `kmeans_cli`: auto count, Coulomb refinement, and `--refine-step face`

- **Defaults:** `n_centroids = auto` (`centroid.count_rule` for `--tolerance` in
  `[1.0, 10.0]` meV, default `5.0`), `--refine = auto`, `--refine-step = face`
  (sole supported 2-D sharded band-sketch step;
  [Coulomb refinement](docs/architecture/coulomb_refinement.md#refine-face)).
- **Refined tables move:** descends Coulomb objective $J$ with validation-probe
  exchange-error seed scoring (up to 10 starts if $< 12$ orbits, else 3;
  `--starts K`), L-BFGS-B, and minimum sketch floor `1.5` pairs/point (`K >= 32`;
  `GATE refine_memory` on `--refine coulomb`, fallback on `auto`). Unrefined
  runs (`--refine none`, current channel, metals, bispinors) do not move.
- **`--refine-face-route mesh` rebuilt:** replaced owner-transfer `potrf` with
  2-D mesh-sharded distributed solve (`distrib_la.plan`, Cholesky + LU fallback;
  `GATE refine_face_route`, `GATE refine_face_value`, cross-rank agreed
  `memory_per_device_gb`).

### 2026-12-05 — `kmeans_cli`: phase-space count rule & occupied-density start

- `kmeans.out` reports `POINT COUNT RULE` from local Thomas–Fermi overlap
  (`centroid.count_rule.phase_space_floor`; selected by `n_centroids = auto`).
- Default `--start` under `--refine coulomb` is `density` (weighted k-means on
  occupied bands; `--start pool` recovers the earlier table byte-for-byte and
  remains default without refinement and for `--density-mode current`).

### 2026-12-05 — Retired legacy drivers/shims & added `python -m runtime.chain`

- **Removed:** `psp.get_DFT_mtxels`, `gw.kin_ion_io.get_kin_ion_k` (helpers in
  `psp.dft_scalars`), `solvers.pseudobands` v1 (`GATE pseudobands_v1_retired`),
  `psp.finite_q_head_interp`, `gw.experimental.head_wing_schur`,
  `symmetry_maps._compat`.
- **Added:** `python -m runtime.chain` runs `kin_ion`, `dipole`, `gw`, `bse`,
  `htransform`, and/or `exciton_bands` in one communicator-stack process.

### 2026-12-03 — Fine invariant centroid lattice & `--refine coulomb`

- **Rational lattice tables:** refined tables carry `# centroid lattice: M1 M2 M3`
  with exact rational rows `n1/M1 n2/M2 n3/M3` ($0 \le n < M \le 2097151$;
  `GATE centroid_lattice_{header,rows,range,nyquist,int32}`,
  `GATE centroid_rows_duplicate`). FFT-box files are byte-identical.
- **Downstream gates & `symmetry_maps` API:** `isdf_header/centroids` stamps
  `centroid_lattice` for off-box sets (`GATE isdf_centroid_lattice`,
  `GATE centroid_lattice_unported`). `PackedCentroidBasis` requires `lattice`,
  `centroid_source_map_and_wrap` takes `lattice`, and `unfold_orbits_on_lattice`
  replaces `unfold_orbit_unique_with_id`.

### 2026-12-02 — Settled serial HDF5 opens & in-process bispinor `V`

- Serial HDF5 opens run through `file_io.commit_state.open_h5_settled` (bounded
  retry on short Lustre/GPFS size views).
- `write_restart_tensors = false` on bispinor decks holds the seven unique bare
  four-current tiles in host RAM instead of writing `tmp/v_q_bispinor.h5`
  (ignored under `restart = true`).

### 2026-12-01 — BSE: Davidson default for full BSE, retired routes, and strict refusals

- **Default:** `full_bse = true` defaults to `full_bse_solver = davidson`
  (no 4096-state cap; `dense` stays reference; no energies move).
- **Retired:** KPM DOS (`kpm_dos`, `kpm_*`, `GATE bse_retired_key`),
  `bse.absorption_haydock` (`GATE bse_retired_entry`; set `haydock = true` in
  `bse.bse_jax`), and diagnostic `bse.exciton_bands` flags (`--vq-mode both`,
  `--refit-points`, `--rerun-check`, `--extra-q`, CLI duplicates of deck keys).
- **Strict refusals & Haydock labels:** `GATE bse_{band_count,q0_head,head_override}`
  and `GATE exb_htransform_on_grid` refuse; Haydock column 4 is
  `eps2(omega) without electron-hole interaction`; `--out-prefix P` prefixes
  `P_haydock*`.

---

## Retired Keys & Schema Tombstone Table

All keys/values below refuse by name at parse or dispatch time (the four
runtime-cited headings follow directly beneath the table):

| Label / Date | Retired Surface | Refusal / Replacement | Owner Doc |
|---|---|---|---|
| **MPA removal** (2026-12) | `compute_mode = mpa`, `[gw] frequency_dependence = "mpa"` | `GATE compute_mode_mpa_removed` / `GATE mpa_removed` → `tangential` or `cd` | [Input reference](docs/input_reference.md) |
| **TOML 1.0 retired aliases** (2026-12) | `[centroids]` table; `[system] sys_dim`; `[gw] write_zeta_file`, `write_wfn_h5`, `centroids_file`, `centroids_file_current`, `sigma_omega_{min,max}_ev`, `qp_window_ev`, `do_preprocessing`, `p_tolerance`; `[interp_points] n_centroids`, `tolerance`; `[bse] number_{val,cond}_bands`, `exciton_q_shift` (`src/common/deck_toml.py`) | TOML parse refusal → `[interp_points]`, `coulomb_truncation`, `[gw] write_zeta`, `write_wfn`, `interp_points_file`, `sigma_omega_range`, `restart = "do_preprocessing"`, `eqp_tolerance`, `n_points`, `nval`/`ncond`, `exciton_q` | [Renaming](docs/dev/renaming.md) · [Input reference](docs/input_reference.md) |
| **Downfold retired keys** (2026-11–12) | `[downfold] plan`, `linalg`, `n_val`/`n_cond` (`src/gw/downfold_config.py`) | `GATE downfold_retired_{plan,linalg,n_val}` → delete `plan`/`linalg`; use `bse_val_bands`/`bse_cond_bands` or `band_range` | [Downfold](docs/downfold.md) |
| **Automatic LA routing** (2026-12) | `linalg`, `distributed_{zeta_solve,cholesky,lu}`, `w_dyson_solver`, `distrib_la_batched_route`, `{charge,transverse}_zeta_solve`, `eigh_backend`, `sc_eigh`, `use_low_mem_eigh` | Retired parse error → delete keys (automatic via `distrib_la.plan.decide_route`) | [`distrib_la`](docs/services/distrib_la.md) |
| **BSE eigensolver & KPM** (2026-11-27 / 12-01) | `solver = trlan \| block_lanczos`, `feast*`, `gmres_*`, `lanczos_*`, `trlan_*`, `kpm_dos`, `kpm_*`, `bse.absorption_haydock` | `GATE bse_retired_{key,entry}` → `solver = davidson`, `full_bse_solver = davidson`, `haydock = true` | [BSE](docs/architecture/bse.md#solvers) |
| **Misc. retired keys & shims** (2026-09–12) | `sc_accelerator = rcrop`, `fermi_reference`, `minimax_energy_reference`, `bispinor_tt_head_correction`, `r_chunk_size`, `gflat_chunk_size`, `low_mem_bands`, `sigma_quadrature_cache_dir`, `strict_keys`, `pb_version = 1`, `psp.get_DFT_mtxels`, `symmetry_maps._compat` | Named parse/gate refusals → delete key or use replacement named in error | [Design decisions](docs/architecture/decisions.md) |

### Runtime-Cited Tombstone Anchors

#### Sigma_c on shell only
Dynamic $\Sigma_c$ evaluates on shell (`OnShellSigma`, analytic $Z$ gated by `GATE z_factor_finite`); `sigma_mnk.h5` stores the `(2, nk, nb, nb)` on-shell pair and diagonal slots. Fixed-$\Sigma$ evSC (`write_eqp2`, `eqp2_*`, `eqp2.dat`, rCROP) refuses (`GATE eqp2_retired`; [On-shell Σ_c](docs/theory/sigma-on-shell.md#retired)).

#### Sigma(omega) grid debug restored
Opt-in `sigma_omega_grid_debug = true` (default `false`) restores full-grid `(n_ω, nk, nb, nb)` cubes, stencil Z, `sigma_freq_debug.dat`, `qp_omega0_ev`, and one-shot sweep checkpoints (`tmp/sigma_checkpoint_oneshot.h5`). `write_eqp2` / `eqp2_*` remain retired (`GATE eqp2_retired`; [§grid-debug](docs/theory/sigma-on-shell.md#grid-debug)).

#### htransform nodal basis
`isdf.galerkin` replaced randomized-QRCP with an orbit-closed nodal basis, orbit-tied quadrature metric, per-$k$ Löwdin frame, and per-pair WS continuation (`common.ws_images`). `htransform_rank_multiplier` and `htransform_qrcp_seed` refuse (`GATE htransform_qrcp_retired`); non-closed sets refuse ([Band & exciton interpolation](docs/how-to/htransform-and-exciton-bands.md)).

#### 2026-10-23 — SLATE removed
SLATE (`src/ffi/cpp/slate/`, `distrib_la._slate`, `LORRAX_*SLATE*`) was removed at FFI ABI 11 (`distrib_la.resolve` refuses `backend = "slate"`). Use automatic routing (`distributed`: CUDA cuSOLVERMp, ROCm ELPA `eigh` / `one_device` LU within room else `native2d`, CPU ScaLAPACK; `native2d` Cholesky; [`distrib_la`](docs/services/distrib_la.md#roundoff)).
