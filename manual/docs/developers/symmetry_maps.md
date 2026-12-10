# symmetry_maps

`import symmetry_maps` Crystal symmetry for LORRAX: IBZ $\rightleftarrows$ full-grid tables, k stars, wavefunction and centroid-operator unfolding, spinor rotations, lattice-orbit closure, and time-reversal verification.
{: .page-summary }

LORRAX evaluates wavefunctions, $\zeta$, $V_\bq$, $W_\bq$, and band matrices on irreducible wedges and reconstructs full Brillouin-zone grids via space-group operations $\{R_s \vert \boldsymbol\tau_s\}$ and optional time reversal $\Theta$ ([Symmetry](../theory/symmetry.md)). `symmetry_maps` owns the operation tables, the measured time-reversal verdict, centroid orbit-closure maps, sharded operator unfolds on the `('x', 'y')` mesh, and versioned q-wedge HDF5 storage.
{: .lead }

<div class="glance" markdown>

Import
:   `import symmetry_maps` (top-level names only). Direct-library callers run `runtime.source_closure.ensure_source_closure()` first (`ffi._services.ensure_on_path()` is a compatibility delegate).

Depends on
:   `lxkit`, JAX, NumPy; `h5py` lazily (q-wedge storage only). No dependency on LORRAX drivers.

Devices
:   Tables are host NumPy. Operator unfolds run in `shard_map` at `P(None, 'x', 'y')`; $\psi$ and band helpers follow operand type (NumPy or `jax.Array`).

Used by
:   `wfn_loader`, GW, ISDF, BSE, `file_io`, `centroid`, `psp` ([below](#used-by))

</div>

## Conventions {: #conventions }

| Object | Convention |
|---|---|
| Operation rows | `0 … n_t - 1` spatial; `n_t … 2n_t - 1` composed with $\Theta$ (antiunitary). `n_sym_spatial = n_t = len(sym_matrices)` |
| `sym_matrices`, `sym_mats_k` | `(n_t, 3, 3)` int BGW `mtrx` ($\br' = \mathtt{mtrx}^{-1}\br + \boldsymbol\tau$); `(2n_t, 3, 3)` reciprocal action (`mtrx.T`, negated on $\Theta$ rows) |
| `translations` | `(n_t, 3)` float BGW `tnp` $= 2\pi\boldsymbol\tau$ ($\boldsymbol\tau$ fractional). G-space functions take `tnp`; real-space functions divide by $2\pi$ |
| `sym_perm`, `L_table` | `(n_rows, N_μ)` source map $\alpha_s$ and `(n_rows, N_μ, 3)` wraps $\mathbf L_s$ from `centroid_source_map_and_wrap` |
| File vs star wedge | File wedge = `WFN.h5` k rows (`nk_red`); star wedge = first full-grid member per orbit (often smaller) |
| `nspinor = 2` | noncollinear (with or without SOC); branch on spinor axis, never on SOC |

## SymMaps {: #symmaps }

```python
sym = SymMaps(wfn)          # or wfn.symmetry() on a WfnLoader
```

`wfn` must expose `mf_header` fields and an explicit boolean `trs_holds` (missing raises `GATE SymMaps_needs_measured_trs`). Construction builds host k and q parent maps eagerly and raises if `kgrid` is not fully covered or requires $\Theta$ when disallowed (fix: regenerate DFT with `noinv = .true.`).

| Attribute / method | Shape / return | Meaning |
|---|---|---|
| `trs_allowed`, `active_symmetry_rows` | `bool`, `(n,)` int | measured $\Theta$ switch; authorized operation rows |
| `sym_matrices`, `translations`, `sym_mats_k`, `R_cart`, `U_spinor` | see above; `(2n_t,3,3)`, `(n_t,2,2)` | crystal/Cartesian rotations and SU(2) spinor images of $\det(R)R$ |
| `unfolded_kpts`, `irr_idx_k`, `sym_idx_k`, `kirr_fullids`, `nk_tot`, `nk_red`, `kvecs_asints` | full-k tables | crystal/int full-grid k points and parent/op indices |
| `irr_idx_q`, `sym_idx_q`, `q_irr_full_idx`, `q_irr_kgrid_int` | full-q tables | irreducible-q parent/op maps (`bgw_integer_q_to_fractional` gives `q_irr_frac`) |
| `qe_symmetry_binding`, `operation_typing_source`, `kq_map`, `kqfull_map` | metadata / lazy maps | QE schema binding; lazy $\bk-\bq$ index tables |
| `operation_rows(rows)` | `(sym_mats_k, translations, is_antiunitary)` | unpack row indices |
| `cartesian_action(rows, *, axial, time_odd)` | `(n, 3, 3)` | polar/axial ($\times \det R$), time-even/time-odd (negated on $\Theta$) |
| `lorentz_action(rows)` | `(n, 4, 4)` | $\mathrm{diag}(1, R_{\text{polar, time-odd}})$ for charge/current |
| `spinor_action(rows, *, nspinor)` | `(n, n_s, n_s)` | 1, $U_s$, or $\mathrm{diag}(U_s, \det R\, U_s)$; $i\sigma_y \overline{U_s}$ on $\Theta$ |
| `reciprocal_phase(row, carriers)` | `(n_G,)` or `None` | $e^{-i(S\bG)\cdot\mathbf t}$ (`None` if $\boldsymbol\tau = 0$) |
| `fft_grid_pullback(rows, fft_grid, *, validate=True, cache=True)` | `(n, n_rtot)` | pull-back permutations over the FFT grid |
| `unfold_wavefunction(coefficients, *, row, g_parent)` | child coeffs | plane-wave unfold ([below](#psi)) |
| `validate_atomic_symmetries(wfn)`, `trivial_view()` | `list[str]`, `SymMaps` | atomic symmetry check; identity-only view over full-grid parents |

`SpatialOperatorTables` and `build_spatial_operator_tables(wfn)` provide `sym_matrices`, `sym_mats_k`, `translations`, `R_cart`, `U_spinor` without building k maps (for diagnosing WFNs that `SymMaps` rejects).

## Time reversal {: #trs }

For two-component WFNs, $\Theta$ is enabled only if QE's schema marks no operation antiunitary, SCF absolute magnetization is $< 10^{-4}\,\mu_B$/cell, and the occupied one-particle density operator agrees at raw $\bk/-\bk$ pairs, spatially unfolded partners, and TRIM points ([Symmetry §2](../theory/symmetry.md#sym-trs)). The result is stored on `WfnLoader.trs_holds` and propagated to `SymMaps.trs_allowed` without override hooks.

| Function | Role |
|---|---|
| `check_spinor_reference_trs(loader, *, tol_trs=None, max_k=None, nocc=None) -> DensitySymmetryReport` | runs measurement (`TOL_TRS = 1e-6`, `MAX_K_DEFAULT = 12`; `check_density_symmetries` is a retained alias) |
| `cached_density_symmetry_check(loader)` | process cache + on-disk cache keyed on file identity and content hash |
| `occupation_operator_residual(overlap, target_occupations, source_occupations)` | density-operator distance metric |
| `trs_check_mode()` | reads `LORRAX_TRS_CHECK` (`on` default or `strict`; `0`/`off` raises `GATE retired_LORRAX_TRS_CHECK_off`) |
| `read_qe_symmetry_receipt(path) -> QESymmetryReceipt`, `bind_qe_symmetry_receipt(wfn, receipt) -> QESymmetryBinding`, `resolve_qe_symmetry_binding(wfn, *, wfn_path, schema=None)`, `discover_qe_schema_paths(*wfn_paths)`, `qe_xml_seitz_to_bgw(rotation, fractional_translation)` | QE `data-file-schema.xml` discovery, authentication, and `tnp` conversion |

Under default `on`, a raw-pair failure when QE reports zero magnetization raises `GATE trs_qe_nonmagnetic_wfn_consistent`; other failures disable $\Theta$ with a warning. Under `strict`, any broken or inconclusive check raises.

## Grid algebra {: #grid-algebra }

Host NumPy helpers (parent selection is frozen to highest matching parent, then lowest operation index):

| Function | Signature / return |
|---|---|
| `kgrid_shift_map(nkx, nky, nkz, q_off)` | C-order index of $\bk + \bq_{\rm off}$ and umklapp $\bG$ |
| `bgw_integer_q_to_fractional(q_int_kgrid, kgrid)`, `bgw_signed_q_representative(qvec)` | BGW fractional wrap (wrap then divide) and signed representative |
| `q_negation_index(kgrid)`, `common_uniform_grid_indices(grid_a, grid_b)` | $\bq \to -\bq$ permutation; shared rows of two unshifted grids |
| `find_irreducible_bz_points(full_kgrid_int, sym_mats_k, *, irr_kgrid_int=None)` | parent and op row for each full-grid point |
| `map_full_kpoints_to_irreducible(kpoints, sym_mats_k, full_kpoints, *, tol=1e-6)` | parent, op, and coverage mask |
| `lattice_grid_point_group(bvec, kgrid)` | reciprocal-lattice point group acting on integer grid offsets |

## k stars and band-index objects {: #stars }

Band matrices $A_\bk$ unfold by indexing plus conjugation/transposition on $\Theta$ rows (NumPy or sharded `jax.Array`, keeping device arrays on device):

```python
star_broadcast(A_irr, irr_idx_k, sym_idx_k, n_sym_spatial, irr_labels=None, *,
               trs_reference, trs_rule="conj", rows=None)
unfold_file_wedge_to_full_bz(sym, data, *, rows=None)
unfold_star_wedge_to_full_bz(sym, data, *, rows=None)
reduce_full_bz_to_file_wedge(sym, data)
unfold_vector(sym, data_wedge, *, wedge="star", axial=False, time_odd=True,
              component_axis=-3, rows=None)
```

- `star_select(A_full, irr_idx_k)`: picks the first full-grid member per star.
- `star_broadcast`: requires `trs_reference="star_row"` (for `star_select` output) or `"ibz_slab"` (raw `WFN.h5` rows) and `trs_rule="conj"` (observables) or `"transpose"` (Green/$\Sigma$-like operators).
- `star_spread(A_full, irr_idx_k, sym_idx_k, n_sym_spatial)`: max residual against own star (catches off-diagonal conjugation/gauge bugs).
- `unfold_file_wedge_polar_matrix(sym, data, *, component_axis=-3, time_odd=True, rows=None)` and `unfold_file_wedge_band_operator(sym, data, *, trs_rule)`.
- `star_tables_of(sym)`, `star_wedge_rows(sym)`, `star_wedge_tables(sym)`, and `KStarMap(irr_idx, sym_idx, n_sym_spatial, labels=None)` (`.from_sym`, `.identity`, `.select`, `.broadcast`, `.spread`, `.spread_rel`, `.rows`, `.take`, `.reduction`, `.is_identity`, `.nk_full`, `.nk_irr`).

### Directed edges and q stencils {: #edges }

- `directed_edge_orbit_table(*, kgrid, kgrid_shift, sym_mats_k, irr_idx_k=None, sym_idx_k=None, source_full_ids=None, source_steps, n_sym_spatial, target_steps=None, active_symmetry_rows=None, minimal_orbits=False)`: full-grid lookup for wedge-stored links $M(\bk_0, \bk_0 + \boldsymbol\delta)$.
- `apply_band_matrix_symmetry(matrix, *, antiunitary=False, reverse=False, sewing_start=None, sewing_end=None, component_mix=None, component_axis=-3)`: applies $B_g(\bk_0) M B_g(\bk_1)^\dagger$ plus adjoint/conjugation/Cartesian mixing.
- `q_stencil_orbit_table(*, kgrid, sym_mats_k, irr_idx_q, sym_idx_q, seed_steps, n_sym_spatial, active_symmetry_rows)`: closes integer q-step seeds under authorized ops (no nearest-direction fallback).

## Wavefunctions {: #psi }

Plane-wave transport: $c_{\bk}(S_s\bG-\mathbf g_0) = \mathcal U_s\,e^{-i(S_s\bG)\cdot\mathbf t_s}\,c_{\bar{\bk}}(\bG)$ (conjugated with $-S_s\bG$ and $+i$ on $\Theta$ rows; the band-independent gauge $e^{-2\pi i(S_s\bar{\bk})\cdot\boldsymbol\tau_s}$ cancels in $G_\bk$ and same-k band matrices):

| Function | Role |
|---|---|
| `unfold_psi(cnk_kbar, *, sym_idx, g_kbar, sym_mats_k, translations, U_spinor_spatial, R_cart=None)` | unfolds `(nb, n_s, ngk)` coefficients (`R_cart` required for `nspinor=4`); checks `len(sym_mats_k) == 2 * len(U_spinor_spatial)` |
| `spinor_rotation_for_sym_row(U_spinor_spatial, sym_idx, n_sym_spatial, *, nspinor=2, R_cart=None)`, `apply_spinor_rotation(U, coeff_last)` | spinor factor and trailing-axis application |
| `tau_phase_row(sym_mat_k, tau, g_kbar)`, `tau_phase_row_jax(sym_mat_k, tau, g_kbar)`, `unfold_reciprocal_carriers(sym_mat_k, g_parent, umklapp)` | nonsymmorphic phases (`tau = tnp`; JAX version never `None`) and child Miller indices |
| `unfold_wavefunction_local(psi_parent_local, *, irr_idx, sym_idx, k_irr_frac, local_perm, L_table, spin_action_full, n_sym_spatial, spin_axis, mu_axis, mesh_axis=None)` | centroid-basis unfold on one $\mu$-local slab |
| `unfold_endpoint_panel(factor_face, *, irr_idx, sym_idx, q_irr_frac, source_perm, L_table, spin_action_full, n_sym_spatial, active_mask, mesh, mesh_axis, max_live_bytes)` | bounded-memory child panels for `[parent, μ, spin, K]` faces; checked with `certify_endpoint_locality(source_perm, *, mesh, mesh_axis, active_mask=None)` and priced with `endpoint_panel_cost(shape, n_children, *, mesh, mesh_axis, dtype)` |

## Centroid-basis operators on the q axis {: #operators }

### unfold_isdf_operator {: #unfold-isdf-operator }

```python
unfold_isdf_operator(V_q_ibz, *, irr_idx, sym_idx, sym_perm, L_table, q_irr_frac, mesh_xy,
                     n_sym_spatial, trs_rule="conj", right_sym_perm=None, right_L_table=None,
                     left_logical_extent=None, right_logical_extent=None, trs_pair_q_ibz=None,
                     axis_local_sym_perm=None, right_axis_local_sym_perm=None,
                     q_rows=None, prepare=False) -> jax.Array
```

Computes $V[\bq,\mu,\nu] = C_s\big[e^{2\pi i\,\bar{\bq}\cdot(\mathbf L_{s\mu}-\mathbf L_{s\nu})}\,V_{\rm ibz}[p, \alpha_s(\mu), \alpha_s(\nu)]\big]$ at `P(None, 'x', 'y')` (optionally only at `q_rows`; `prepare=True` returns a prepared callable). `trs_rule` is `"conj"` (static Hermitian) or `"pair_transpose"` (complex time/frequency with transposed partner `trs_pair_q_ibz`). Passing orbit-packed `*_axis_local_sym_perm` eliminates `all_to_all`. Table or shape mismatches raise `ValueError` eagerly.

### Related operator transports {: #operators-related }

| Name | Role |
|---|---|
| `unfold_operator_local(operator_parent_local, *, irr_idx, sym_idx, q_irr_frac, left_local_perm, left_L_table, right_local_perm, right_L_table, n_sym_spatial, trs_rule="conj", transposed_parent_local=None, left_mesh_axis="x", right_mesh_axis="y", transposed_output=False)` | shard-local unfold inside an `('x','y')` `shard_map` with runtime table operands |
| `unfold_spin_centroid_operator(operator_ibz, *, irr_idx, sym_idx, sym_perm, L_table, k_irr_frac, spin_action_full, n_sym_spatial, mesh_xy, logical_centroid_extent=None, axis_local=False, operator_transpose=None, right_sym_perm=None, right_L_table=None, conjugate=False)` | open-spin `(nk_parent, μ, s, ν, s)` unfold with $U(\cdot)U^\dagger$; `open_spin_block_coefficient(spin_action_full, a, b)` gives one block |
| `unfold_isdf_one_leg(zeta_ibz, *, gvec_components=None, source_gvec_components=None, sym, sym_idx, sym_perm, L_table, q_irr_frac, kgrid, mesh_xy, component_action, source_component=None, component_basis=...)`, `isdf_one_leg_source_slots(gvec_components, *, sym, sym_idx, q_irr_frac, kgrid)` | single-centroid $\zeta$-like Fourier leg unfold and $\bG=0$ parent slots |
| `mix_lorentz_blocks(blocks, *, sym, sym_idx, mesh_xy, keys=None)`, `select_current_basis(sym)`, `current_component_action(sym, rows, basis_rows)`, `CIRCULAR_CURRENT_ROWS` | charge/current $\Lambda \otimes \Lambda$ mixing and monomial current bases |
| `slice_q_full_to_ibz(arr_full, q_irr_full_idx, *, out_sharding=None)`, `QirrOperator` | wedge slicing; bundled wedge operator (`whole_zone`, `restrict`, `at_rows`, `unfold`, `load_tables`, `at_minus_q`, bool-native shard-local `minus_q_partner`, and 1-q streaming `q_conjugate_pair_stats`) |
| `unfold_load_tables(...) -> UnfoldLoadTables`, `local_unfold_load_tables`, `apply_unfold_load_tables_local`, `device_load_tables(t, mesh_xy) -> DeviceLoadTables`, `DEVICE_LOAD_SPECS`, `umklapp_phase(q_per, L)` | gather tables consumed by fused k-convolution kernels ([Kernels](kernels.md#kconv-contract)) |

## Real-space orbits and invariant lattices {: #orbits }

| Function | Role |
|---|---|
| `centroid_source_map_and_wrap(r_mu_rows, sym_matrices, translations, lattice, *, validate=True, extend_trs=False, required_rows=None)` | `(sym_perm, L_table)` for centroid rows on `lattice` (`tnp` translations; `extend_trs=True` appends $\Theta$ rows); raises if not orbit-closed |
| `fft_grid_pullback_perm(sym_matrices, translations, fft_grid, *, validate=True)`, `grid_point_image_perm(fft_grid, M)` | full FFT-grid pull-back permutation (`perm[s, r_new] = r_old`) |
| `real_space_action_tables(wfn, sym, validate=True, *, charge_density=None)` | `(R, Rinv, tau)` with fractional `tau` |
| `orbit_images(reps, Rinv, tau)`, `canonicalize_orbit(reps, Rinv, tau)`, `r_action_forward(points, Rinv, tau, *, wrap)`, `r_action_forward_one(points, Rinv_s, tau_s, *, wrap)`, `snap_to_grid_and_split_wrap(images_frac, fft_grid)`, `permutation_orbit_labels(permutations)` | real-space orbit generation and snapping |
| `project_polar_fft_field(field, sym) -> PolarFFTFieldProjection`, `symmetrize_scalar_fft_field(field, sym)` | symmetrizes `(3, nx, ny, nz)` polar and `(nx, ny, nz)` scalar FFT fields |
| `recover_atomic_space_group(avec, atom_crys, atom_types, *, tol=1e-6)`, `recover_symmorphic_density_point_group(avec, charge_density, *, tol_rho=1e-3)` | centroid-closure groups only (never authorize electronic reductions) |
| `verify_centroid_orbit_closure(centroids_frac, sym_matrices, *, tnp=None, tau=None, fft_grid=None, tol=CLOSURE_TOL_DEFAULT) -> CentroidClosureVerdict` | closure check (`CLOSURE_TOL_DEFAULT = 1e-5`; pass exactly one of `tnp` or `tau`) |
| `resolve_qgrid_symmetry(r_mu_fft_idx, sym_matrices, *, tnp=None, tau=None, fft_grid, extend_trs=True, tol=CLOSURE_TOL_DEFAULT, context="", required_rows=None) -> QgridSymmetryResolution` | picks `mode` (`"ibz"` or `"full_bz"`; `FULL_BZ_CONSEQUENCE` suffix on fallback) |

**Invariant fine-lattice rows (`lattice_rows`):** off-box refined centroids require a uniform lattice closed under all fractional translations (`LATTICE_TAU_STEP_TOL = 0.01`, `FINE_LATTICE_EXTENT = 483840`). `invariant_lattice(tau, *, extent=FINE_LATTICE_EXTENT)` and `fine_lattice(fft_grid, Rinv, tau, *, extent=FINE_LATTICE_EXTENT)` choose the lattice; `lattice_integer_action(lattice, Rinv, tau, *, tau_step_tol=0.01)` / `require_invariant_lattice(...)` build exact integer row actions; `unfold_orbits_on_lattice(rep_rows, lattice, Rinv, tau, *, require_distinct=False)`, `lattice_orbit_structure(rows, lattice, Rinv, tau)`, `snap_representatives_to_lattice(rep_frac, lattice, Rinv, tau, *, stabilizer=None)`, and `rows_on_lattice(rows, lattice, new_lattice)` generate, inspect, snap, and convert closed centroid orbits across lattices.

## q-axis time-reversal policy {: #qgrid-trs }

```python
policy = build_qgrid_trs_policy(*, trs_measured, irr_idx_q, sym_idx_q, q_irr_full_idx,
                                kgrid, n_sym_spatial, active_symmetry_rows=None,
                                context="") -> QgridTrsPolicy
```

Pass `trs_measured=bool(sym.trs_allowed)` (required, no default). When true, $\pm\bq$ children share one spatial row (`unfold_sym_idx`) and self-negative $\bq \equiv -\bq$ rows apply the $\Theta$ projector; when false, $\bq$ and $-\bq$ are independent parents.

- `policy.project_fixed_q(operator, q_full_idx, *, transposed_partner=None, antiunitary_partner=None, measure=True, donate=False)` returns `(op, removed_rel)`.
- `policy.measure_covariance(V_ibz, **kwargs)` and `little_group_covariance_residual(V_ibz, *, q_irr_frac, q_irr_full_idx, sym_mats_k, sym_perm, L_table, kgrid, n_sym_spatial, active_symmetry_rows=None, parents="self_negative", ops_budget=64)` measure stabilizer covariance (`nan` if trivial).
- `project_little_group_operator(operator, *, transposed_partner, q_full_idx, q_irr_frac, sym_mats_k, sym_perm, L_table, active_symmetry_rows, kgrid, n_sym_spatial, mesh, active_mask=None, fixed_q_trs=False, partner_is_untransposed=False)` averages over every authorized little-group stabilizer (using `ffi.lg_project` when available); `little_group_projection_is_identity(q_full_idx, *, kgrid, sym_mats_k, sym_perm, L_table, active_symmetry_rows, n_sym_spatial)` tests triviality.
- Composing primitives: `self_negative_q_mask`, `minus_q_parent_partners`, `trs_pair_coherent_unfold_sym_idx`, `trs_project_self_negative_q_rows`.

## q-wedge tensor storage {: #qirr }

Wedge-stored centroid tensors ($V_\bq$, $W_0$ in `tmp/isdf_tensors_<N_mu>.h5`) store their unfold tables in `<name>__qirr` (`QIRR_FORMAT_VERSION = 1`, `QIRR_RANK_BY_VERSION`, `QIRR_VERSION_ATTR`, `QIRR_TABLE_SUFFIX`):

| Name | Role |
|---|---|
| `QirrTables(irr_idx_q, sym_idx_q, q_irr_frac, sym_perm, L_table, n_sym_spatial)` | table bundle with `padded(n)`, `logical(n)`, `digest()` |
| `write_qirr_tensor(dest, name, X_ibz, *, tables, closure_verdict=None, centroids_frac=None, sym_matrices=None, tnp=None, tau=None, fft_grid=None, tol=1e-5, n_rmu_logical=None, provenance=None, data_ready=True, mode="a")` | writes wedge tensor and tables (requires closed centroids) |
| `stamp_qirr_tensor(dest, name, *, tables, closure_verdict, n_rmu_logical=None, provenance=None, data_ready=True, trailing_3d=False, mode="a")`, `allocate_qirr_placeholder(dest, name, shape, *, tables, dtype=None, mode="a", **kw)` | attaches q-wedge tables/metadata to an existing or placeholder dataset |
| `read_tensor(src, name, *, mesh_xy=None, unfold=True, n_mu_padded=None, require_persisted=True, expect_centroid_hash=None, expect_table_hash=None, metadata_only=False)` | returns `(array, QirrHeader)`, unfolding wedge datasets and rejecting version/hash drift or unpersisted placeholders |
| `read_tables(src, name)`, `dataset_q_storage(ds)`, `validate_qirr_tables(tables, n_q_on_disk, n_mu)`, `QirrHeader`, `QirrDest`, `qirr_attr_str`, `qirr_generator_commit` | metadata inspection and provenance helpers |

## Invariants and gotchas {: #gotchas }

- **Source map vs pull-back point in opposite directions.** `centroid_source_map_and_wrap` gives target-to-source $\alpha_s$ plus wraps; `fft_grid_pullback_perm` gives pull-back over the FFT grid; $\alpha_s^{-1}$ differs from $\alpha_s$ for order-3 rotations.
- **Keep `tnp` ($2\pi\boldsymbol\tau$) and fractional $\boldsymbol\tau$ separate.** Passing the wrong scaling passes shape checks silently.
- **`trs_reference` matters off-diagonal.** Mixing `"star_row"` and `"ibz_slab"` leaves Hermitian diagonals intact while corrupting off-diagonal $\Sigma$; verify with `star_spread`.
- **$V_{-\bq} = \overline{V_\bq}$ follows from Hermiticity, not time reversal.** It holds in magnetic systems too.
- **Do not test antiunitary code on Si alone.** Si's 64-k grid has no time-reversed rows, leaving antiunitary branches unexercised.

## Where LORRAX uses it {: #used-by }

| File | Purpose |
|---|---|
| `services/wfn_loader` | $\psi$ unfold, star streaming, time-reversal check |
| `src/gw/qgrid_symmetry.py`, `src/gw/isdf_fitting.py`, `src/isdf/{core,galerkin}.py` | q-grid policy, wedge $\zeta$ fit, centroid maps |
| `src/gw/{v_q_g_flat,v_q_bispinor,w_isdf,screening,centroid_k_unfold,tangential_screening}.py`, `src/common/centroid_basis.py` | `unfold_isdf_operator`, unfold load tables, little-group projection |
| `src/file_io/{restart_bundle,tagged_arrays,mpa_store,kin_ion,sigma_output}.py`, `src/gw/sc_iteration.py` | q-wedge storage (`qirr`) and band-matrix star broadcasts |
| `src/centroid/`, `src/gw/qsgw_density.py`, `src/psp/{dft_scalars,get_dipole_mtxels,orbital_magnetization,run_sternheimer,scf_potential,vnl_ops}.py` | orbit-closed centroids, FFT-grid pull-backs, density/vector unfolding |
| `src/bse/` | wedge-to-full $W$ and QP rotation transport |
