# symmetry_maps — k-grid reduction, star maps, unfolds, and the 2c TRS check

`services/symmetry_maps/` is the single entry point for crystal symmetry:
IBZ ⇄ full-BZ tables (`SymMaps`), band-index star maps (`KStarMap`, `star_*`),
sharded 2D-mesh ISDF/spin operator unfolds, device-resident unfold-on-load
tables (`QirrOperator`, `DeviceLoadTables`), directed band-matrix edges,
real-space FFT-grid and refined-lattice orbits, q-wedge restart persistence,
and the automatic 2c time-reversal check (with Wave 19.5 host KV-store gather
at `P > 1`). It is independently installable (depends on `lxkit`, JAX, NumPy;
lazy `h5py` in `qirr_store`, lazy `scipy.spatial.cKDTree` in TRS evidence
planning, lazy `ffi.lg_project` on CUDA/ROCm). Import top-level names only
(`tools/lint/test_layering.py` fails submodule imports).

Derivations: [`theory/symmetry.md`](../theory/symmetry.md). Cross-object
register: [`architecture/symmetry_register.md`](../architecture/symmetry_register.md).

## Reuse this for…

| task | exact symbol | module | mesh sharding (`('x','y')`) | inputs → outputs |
|---|---|---|---|---|
| Build canonical k/q/space-group tables | `SymMaps(wfn)` | `symmetry_maps` | host NumPy (requires `wfn.trs_holds`) | `wfn` → `irr_idx_{k,q}`, `sym_idx_{k,q}`, `operation_rows`, `cartesian_action`, `lorentz_action`, `fft_grid_pullback`, `spinor_action` |
| Unfold band-index objects (file wedge vs star wedge) | `KStarMap`, `unfold_file_wedge_to_full_bz`, `unfold_star_wedge_to_full_bz`, `unfold_file_wedge_band_operator`, `reduce_full_bz_to_file_wedge` | `symmetry_maps` | device-sharded or host (never gathers sharded arrays) | `(sym, data, *, trs_rule='conj'\|'transpose')` → full-BZ or file-wedge array |
| Unfold centroid-indexed ISDF / spin operators | `unfold_isdf_operator`, `unfold_operator_local`, `unfold_spin_centroid_operator`, `unfold_isdf_one_leg` | `symmetry_maps` | `P(None, 'x', 'y')` (paired `all_to_all`, 1× single-tile peak) | `V_q_ibz` + tables → full-BZ operator at `P(None, 'x', 'y')` |
| Zero-HLO-constant device unfold-on-load tables (Wave 18) | `QirrOperator`, `unfold_load_tables`, `device_load_tables`, `DEVICE_LOAD_SPECS`, `apply_unfold_load_tables_local` | `symmetry_maps` | `row/trs/spin` `P()`; `lsrc/mph` `P(None,'x')`; `rsrc/nph` `P(None,'y')` | host `UnfoldLoadTables` → `DeviceLoadTables` (passed as jit args / `QirrOperator` leaves) |
| Unfold μ-sharded ψ or bounded endpoint panel | `unfold_wavefunction_local`, `unfold_endpoint_panel`, `certify_endpoint_locality`, `endpoint_panel_cost` | `symmetry_maps` | `P(None,'x',None,'y')` or `P(None,'y',None,'x')` | parent face + tables → unfolded child face (+ cost) |
| Real-space FFT-grid pullback (for ρ symmetrization) | `fft_grid_pullback_perm`, `SymMaps.fft_grid_pullback(..., cache=False)` | `symmetry_maps` | host int32 `(n_sym, n_rtot)` | `(sym_matrices, translations, fft_grid)` → pullback indices |
| Centroid orbit closure, source maps & refined lattices | `centroid_source_map_and_wrap`, `verify_centroid_orbit_closure`, `resolve_qgrid_symmetry`, `fine_lattice`, `lattice_integer_action` | `symmetry_maps` | host NumPy int64 | centroids + Seitz ops → source map + lattice wrap / `QgridSymmetryResolution` |
| Little-group Reynolds projection & q-axis TRS policy | `build_qgrid_trs_policy`, `project_little_group_operator`, `little_group_projection_is_identity` | `symmetry_maps` | `P(None, 'x', 'y')` (lazy CUDA/ROCm `lorrax_lg_project` FFI) | `(operator, transposed_partner, ...)` → projected pair |
| Directed band-matrix edges & q-stencil orbits | `directed_edge_orbit_table`, `q_stencil_orbit_table`, `apply_band_matrix_symmetry` | `symmetry_maps` | host integer tables; distributed band products | source links + endpoint sewings → full-BZ directed links |
| Monomial current basis & Lorentz sector mixing | `select_current_basis`, `current_component_action`, `CIRCULAR_CURRENT_ROWS`, `mix_lorentz_blocks` | `symmetry_maps` | host metadata / sharded `blocks` | `sym` → `('circular'\|'cartesian', B)` / mixed charge-current blocks |
| Persist/restore q-IBZ restart tensors | `write_qirr_tensor`, `read_tensor`, `read_tables`, `QirrTables` | `symmetry_maps` | `P(None, 'x', 'y')` via SlabIO / lazy h5py | pre-unfold wedge + tables on disk ↔ unfolded full-BZ tensor |
| Automatic 2c TRS check & QE XML binding | `cached_density_symmetry_check`, `check_spinor_reference_trs`, `resolve_qe_symmetry_binding` | `symmetry_maps` | host KV-store gather at `P > 1` (Wave 19.5) | `loader` → `DensitySymmetryReport` / `QESymmetryBinding` |

## API

| name | contract |
|---|---|
| `SymMaps(wfn)` | Canonical operation source; requires `wfn.trs_holds` (`trs_allowed`; missing verdict or `allow_trs=` refuses). `operation_rows`, `cartesian_action(rows, *, axial, time_odd)`, `lorentz_action`, `fft_grid_pullback(..., cache=True\|False)` (`cache=False` bypasses the 4-entry host pullback cache for one-pass centroid scans), `spinor_action`, `reciprocal_phase`, `unfold_wavefunction`, `validate_kgrid_unfolding`. |
| `read_qe_symmetry_receipt`, `bind_qe_symmetry_receipt`, `resolve_qe_symmetry_binding`, `discover_qe_schema_paths`, `qe_xml_seitz_to_bgw` | Bounded `data-file-schema.xml` reader and WFN authentication (rotation orientation, translations, k grid, spinor count, per-row `t_rev` antiunitary bits, QE pure-TR permission, `assume_isolated`, SCF magnetization). |
| `build_spatial_operator_tables(wfn)` | `mtrx.T`, translation, Cartesian, and spinor tables without a k-map (for 2c TRS checks on reduced WFNs). |
| `KStarMap(irr_idx, sym_idx, n_sym_spatial)`, `.from_sym`, `.identity`, `star_wedge_rows`, `star_wedge_tables`, `star_select`, `star_broadcast`, `star_spread` | Band-index star maps. `star_select` keeps the **first** occurrence per star in full-BZ order. `star_broadcast(..., trs_reference='star_row'\|'ibz_slab', trs_rule='conj'\|'transpose')` requires explicit `trs_reference`. `star_spread` catches gauge/conjugation errors invisible to diagonals or norms. |
| `unfold_file_wedge_to_full_bz`, `unfold_star_wedge_to_full_bz`, `unfold_file_wedge_polar_matrix`, `unfold_file_wedge_band_operator(sym, data, *, trs_rule)`, `reduce_full_bz_to_file_wedge`, `star_tables_of` | Named unfolds taking `SymMaps` directly (distinguishing FILE wedge `wfn.kpoints` from STAR wedge, which differ on most decks). `trs_rule='conj'` for observables, `'transpose'` for G/Σ-like operators. |
| `directed_edge_orbit_table`, `q_stencil_orbit_table`, `apply_band_matrix_symmetry` | Signed directed-edge and q-stencil orbit tables + band-matrix action, § [Directed band-matrix edges](#directed-band-matrix-edges). |
| `unfold_isdf_operator`, `unfold_operator_local`, `unfold_isdf_one_leg`, `isdf_one_leg_source_slots`, `unfold_spin_centroid_operator`, `open_spin_block_coefficient` | Sharded `P(None,'x','y')` centroid-indexed operator unfolds (paired `all_to_all`, 1× tile peak; `unfold_operator_local` for manual `shard_map` with runtime table operands). |
| `UnfoldLoadTables`, `unfold_load_tables`, `local_unfold_load_tables`, `DeviceLoadTables`, `DEVICE_LOAD_SPECS`, `device_load_tables`, `apply_unfold_load_tables_local`, `umklapp_phase` | Typed spin-centroid / interaction unfold-on-load tables (`trs_rule='pair_transpose'\|'conj'`, host-computed `umklapp_phase`). `device_load_tables` places `row`/`trs`/`spin` replicated and `lsrc`/`mph` on `'x'`, `rsrc`/`nph` on `'y'` so jitted k-convolutions take tables as arguments with zero multi-MB HLO constants. |
| `QirrOperator`, `.from_tables(values, tables)`, `.unfold(mesh, rows=None)`, `.minus_q_partner(kgrid, mesh_xy)` | Typed q-wedge interaction carrying `DeviceLoadTables` as pytree leaves. `unfold(rows=...)` takes runtime row indices (reuses one executable per query length; invalid host rows refuse, traced invalid rows return NaN). |
| `mix_lorentz_blocks`, `select_current_basis`, `current_component_action`, `CIRCULAR_CURRENT_ROWS` | Lorentz `Λ⊗Λ` block mixing and monomial current-component basis selection (`circular` about $z$ for $C_3/C_4/C_6$/magnetic $M\parallel z$; `cartesian` for cubic; refuses non-isometric cells via `GATE current_fit_basis_isometry`). |
| `unfold_wavefunction_local`, `certify_endpoint_locality`, `endpoint_panel_cost`, `unfold_endpoint_panel` | μ-local ψ unfold and bounded endpoint-panel unfolds, § [Endpoint panels](#endpoint-panels). |
| `unfold_psi`, `spinor_rotation_for_sym_row`, `apply_spinor_rotation`, `tau_phase_row`, `tau_phase_row_jax`, `unfold_reciprocal_carriers`, `slice_q_full_to_ibz` | Pure-array ψ(G) unfold (`unfold_psi` requires `len(sym_mats_k) == 2·len(U_spinor_spatial)`) and sharding-preserving full→IBZ q gather. |
| `kgrid_shift_map`, `bgw_signed_q_representative`, `bgw_integer_q_to_fractional`, `q_negation_index`, `common_uniform_grid_indices`, `find_irreducible_bz_points`, `map_full_kpoints_to_irreducible` | Pure-NumPy grid algebra; `map_full_kpoints_to_irreducible` returns a coverage mask so incomplete tables refuse before indexing. |
| `real_space_action_tables`, `centroid_source_map_and_wrap`, `fft_grid_pullback_perm`, `grid_point_image_perm`, `orbit_images`, `canonicalize_orbit`, `permutation_orbit_labels`, `r_action_forward`, `snap_to_grid_and_split_wrap`, `project_polar_fft_field`, `lattice_grid_point_group` | Real-space FFT-grid orbits. `centroid_source_map_and_wrap` returns a **source** map + wrap; `fft_grid_pullback_perm` returns a **pull-back** permutation (opposite directions!). |
| `lattice_integer_action`, `require_invariant_lattice`, `invariant_lattice`, `fine_lattice`, `unfold_orbits_on_lattice`, `lattice_orbit_structure`, `snap_representatives_to_lattice`, `rows_on_lattice` | Exact int64 lattice actions $n' = (A_s n + t_s) \bmod M$ on FFT boxes or refined centroid lattices (`fine_lattice` builds a group-invariant lattice containing the FFT box up to `FINE_LATTICE_EXTENT`); refuses non-invariant lattices and $> 2^{63}-1$ cells. |
| `recover_atomic_space_group`, `recover_symmorphic_density_point_group` | Centroid-only Seitz rows from lattice/atoms (never authorize electronic reductions). |
| `verify_centroid_orbit_closure`, `CentroidClosureVerdict`, `resolve_qgrid_symmetry`, `QgridSymmetryResolution` | Measures orbit closure (exclusive `tnp=`/`tau=` keywords) and takes the single `"ibz"` vs `"full_bz"` q-grid decision + announcement text. |
| `write_qirr_tensor`, `read_tensor`, `read_tables`, `allocate_qirr_placeholder`, `QirrTables`, `QirrHeader`, `validate_qirr_tables`, `dataset_q_storage`, `stamp_qirr_tensor` | Pre-unfold q-IBZ restart persistence (unfolded on read; refuses non-closed centroids, version/hash/table drift, or unpersisted placeholders; attr-less files read as full BZ). |
| `check_spinor_reference_trs`, `check_density_symmetries`, `cached_density_symmetry_check`, `DensitySymmetryReport`, `occupation_operator_residual`, `trs_check_mode` | Automatic 2c TRS check and stamp cache, § [Contract](#contract). |
| `build_qgrid_trs_policy`, `QgridTrsPolicy`, `little_group_covariance_residual`, `project_little_group_operator`, `little_group_projection_is_identity`, `self_negative_q_mask`, `minus_q_parent_partners`, `trs_pair_coherent_unfold_sym_idx`, `trs_project_self_negative_q_rows` | Sole q-axis consumer of `trs_measured` (keyword-only, no default), little-group covariance measurement, and Reynolds averaging at `P(None,'x','y')` (`little_group_projection_is_identity` skips trivial single-identity stabilizers). |

*(Retired legacy aliases `unfold_v_q`, `trs_augment_U`, `compute_centroid_sym_perm`,
`compute_rgrid_sym_perm`, `build_real_space_syms`, and `RENAMES` have been
removed; use the primary names above.)*

## Contract

- **One TRS verdict (`WfnLoader.trs_holds` → `SymMaps.trs_allowed`).**
  QE's authenticated `data-file-schema.xml` decides: for a 2c WFN, TRS holds
  only if no QE row is typed `t_rev = 1` and the SCF absolute magnetization is
  `< 1e-4 μB/cell` (read from the selected SCF schema, or the matched SCF
  schema whose charge-density file the NSCF `.save` holds byte-for-byte). No
  schema or no SCF magnetization means TRS off. Every downstream consumer reads
  `SymMaps.trs_allowed` with no override.
- **2c wavefunction consistency guard:** runs only when QE says nonmagnetic,
  checking raw `k/-k` pairs, spatially unfolded partners, and TRIM Kramers
  closure via occupied one-particle G-space subspace residuals. A raw-pair or
  TRIM failure at `m = 0` refuses (`GATE trs_qe_nonmagnetic_wfn_consistent`);
  `0 < m < 1e-4` or a spatial-pair failure disables TRS with a warning.
- **Cross-process TRS stamp & Wave 19.5 host KV-store gather:** completed
  measurements stamp into `lxkit.user_cache_dir("wfn_trs")` (never beside the
  WFN), keyed on file identity + header/G SHA-256 (band energies fingerprint
  coefficients) + algorithm/source digest + `(tol, max_k, nocc)`. At `P > 1`,
  processes split evidence round-robin and gather the tiny float64 summary rows
  through **JAX's distributed host KV store**
  (`density_symmetry_check._kv_gather_process_rows` via `global_state.client`,
  zero XLA compile and zero GPU clique), falling back to
  `multihost_utils.process_allgather` only when the KV client is absent.
- **Env surface:** `LORRAX_TRS_CHECK` accepts `1`/`on` (default) or `strict`
  (broken/inconclusive refuses); `0`/`off` refuses
  (`GATE retired_LORRAX_TRS_CHECK_off`).
- **Single conjugation predicate (`_star_conj_flags`):**
  `trs(member) XOR trs(reference_row)` for `trs_reference='star_row'` (values
  at `star_select` rows), vs `sym_idx >= n_sym_spatial` for
  `trs_reference='ibz_slab'` (raw IBZ slabs). `trs_reference` is mandatory.
- **Frozen op-selection policy:** `SymMaps.find_symmetry_ops_simple` (and
  `find_irreducible_bz_points`' anchored branch) picks the highest matching
  irreducible k, then lowest symmetry index — pinned bit-for-bit across decks.
- **Translations (`2π` convention):** `SymMaps.translations` is raw BGW `tnp =
  2π·τ`. G-space (`tau_phase_row`) uses it undivided; every `orbit_syms`
  real-space routine divides by `2π`. `verify_centroid_orbit_closure` enforces
  mutually exclusive `tnp=`/`tau=` keywords.
- **Refusals:** incomplete k-grid coverage never falls back to Γ/identity; a
  TRS-reduced WFN with TRS disallowed refuses (`noinv=.true.`); non-closed
  centroids refuse in `centroid_source_map_and_wrap`; `unfold_isdf_operator`
  validates all table shapes before tracing.
- **Spinor vs SOC:** `nspinor = 2` means noncollinear, never SOC.
- **q-axis TRS & reciprocity:** `trs_measured=True` enables pair-coherent
  `q/-q` rows and the fixed-q Θ projector; `False` keeps individually
  authenticated magnetic antiunitary rows and solves `q` and `-q` separately.
  $V_{-q} = \overline{V_q}$ holds for any mean field (not a TRS property), so
  reciprocity stays armed on magnets.

### Directed band-matrix edges

`directed_edge_orbit_table` builds `(n_k_full, n_target_step)` dense action
tables (`source_row`, `source_direction`, `reverse`, `antiunitary`, `sym_idx`,
endpoints) from canonical `SymMaps` arrays. `apply_band_matrix_symmetry`
applies $M(gk_0, gk_1) = B_g(k_0)\,M(k_0, k_1)\,B_g(k_1)^\dagger$ (conjugating
on antiunitary rows without transposing non-Hermitian links, adjointing and
swapping endpoints on reverse edges, and optionally mixing components via
`component_mix` from `SymMaps.cartesian_action`). Refuses operations that map
elementary steps outside the closed direction basis.

### q-stencil orbits

`q_stencil_orbit_table` closes integer q-step seeds under `active_symmetry_rows`,
returning symmetry-inequivalent source q rows, target→source actions, and
target→seed masks. Sum finite-q responses over full k at each source q, then
unfold with `apply_band_matrix_symmetry`. Aliasing steps modulo the mesh refuse.

### Endpoint panels

`unfold_endpoint_panel` unfolds a bounded child-q panel of a
`[parent, μ, spin, K]` factor at `P(None,'x',None,'y')` or
`P(None,'y',None,'x')`, returning `(child_face, cost)`.
`certify_endpoint_locality` verifies `source_perm` preserves `active_mask` and
reports shard-locality (nonlocal panels use a `P_axis - 1` ring permute).
`endpoint_panel_cost` gives analytical per-rank bounds (`2·parent + 6·child` +
metadata) for `max_live_bytes` admission. Delegates phase/spin/TR actions to
`unfold_wavefunction_local`.

## Backends

Primarily pure JAX (`shard_map` + cached jits with explicit output shardings;
sharded arrays are never pulled to host for indexing) and NumPy (`scipy.spatial`
lazily in TRS planning; `h5py` lazily in `qirr_store`).
`project_little_group_operator` lazily dispatches shard-local projections to
the native `ffi.lg_project` (`lorrax_lg_project`) FFI kernel on CUDA/ROCm when
available and falls back to pure JAX/XLA standalone or on nonlocal permutations.
`spread_rel` on device operands costs one reduction + one 16-byte host read.

## Antipatterns

- **Reading `R_cart` or re-deriving det/TR signs in a driver** (use
  `SymMaps.cartesian_action`).
- **Re-deriving the conjugation predicate** (`sidx >= n_sym_spatial` corrupts
  star-row references whenever a star's first member is time-reversed).
- **Using a diagonal spread as a symmetry gate** (blind to conjugation errors;
  use off-diagonal `star_spread`).
- **Testing symmetry on Si only** (Si 4³ has zero TRS rows) or deriving test
  star tables from lex-min generated grids (all spatial).
- **Regenerating production centroids** to test non-closure (drop a centroid
  from a closed test set instead).
