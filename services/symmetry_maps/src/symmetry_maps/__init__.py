"""``symmetry_maps`` — the crystal-symmetry service: tables, unfolds, verdict.

Everything LORRAX knows about the space group of a deck, in one package:
the k-grid reduction and the IBZ⇄full-BZ tables (:class:`SymMaps`), the
band-index k-star map (:class:`KStarMap` and the ``star_*`` helpers), the
sharded q-axis unfolds (:func:`unfold_isdf_operator`,
:func:`unfold_isdf_one_leg`, :func:`mix_channels_by_proper_rotation`),
the ψ-unfold antiunitary rule
(:func:`unfold_psi`, :func:`spinor_rotation_for_sym_row`,
:func:`apply_spinor_rotation`,
:func:`tau_phase_row`), the real-space orbit machinery the ISDF
quadrature is built on (:func:`real_space_action_tables`,
:func:`centroid_source_map_and_wrap`, …), and
the 2c DFT-reference check (:func:`check_spinor_reference_trs`) that decides
whether the flags in the file may be believed at all.

THE PACKAGE IS THE PUBLIC API.  There is no separate facade module: everything a
consumer needs is a top-level name here, and importing
``symmetry_maps.<submodule>`` from outside is a layering violation the
monorepo's ``tools/lint/test_layering.py`` fails on.  The private names
(``_I_SIGMA_Y``, the ``_star_*`` helpers) are deliberately NOT re-exported:
they are the service's own tests' business.

SIX NAMES WERE RENAMED ON 2026-08-08 and every old spelling still
resolves.  Operations are named for what they mathematically DO, not for
what they are applied to — ``unfold_v_q`` unfolded any ISDF-basis
operator and V was merely its most frequent customer, so it is
:func:`unfold_isdf_operator` now.  The pre-sweep spellings are bound as
call-through aliases here AND on their defining modules; the map, the
reason and the retirement gate are in :mod:`symmetry_maps._compat` and
in :data:`RENAMES`.  The pair that mattered most is
:func:`centroid_source_map_and_wrap` (a SOURCE map plus a lattice wrap)
against :func:`fft_grid_pullback_perm` (a PULL-BACK permutation): they
used to share a name shape and return opposite directions, which is the
recorded mechanism of a silent 4 eV gap on hex systems.

TWO THINGS THAT LOOK ALIKE AND ARE NOT.  :func:`star_broadcast` moves a
BAND-INDEX object (a self-energy, an eigenvector matrix) from the IBZ to
the full BZ, and that is pure indexing plus a conjugation on
time-reversed rows.  :func:`unfold_isdf_operator` moves a CENTROID-indexed
object and needs the double gather, the umklapp phase and the TRS conjugation,
because a symmetry moves r and does not move bands.  The two are not
variants of each other; the argument is written out above
:func:`star_select` in :mod:`symmetry_maps.maps`.

TIME REVERSAL IS CHECKED, NOT INFERRED.  The 2c check compares occupied
density operators using raw partners, spatial-only partners, or TRIM
closure.  It excludes antiunitary-generated partners.  Its verdict lands
on the loader as ``trs_holds`` and gates antiunitary rows in :class:`SymMaps`.

The surface
-----------
``SymMaps(wfn)``
    The eager table builder and operation source of truth.  Consumers use
    ``operation_rows`` for reciprocal rotation/translation/TR typing,
    ``cartesian_action`` for polar or axial and time-even or time-odd
    indices, ``fft_grid_pullback`` for typed real-space gathers, and
    ``spinor_action``/``unfold_wavefunction`` for states.
``KStarMap`` / ``star_select`` / ``star_broadcast`` / ``star_spread``
    IBZ⇄full-BZ for band-index objects, and the residual that checks the
    premise.
``directed_edge_orbit_table`` / ``apply_band_matrix_symmetry``
    Pure-array signed directed-edge metadata, and the one endpoint-sewn
    unitary/antiunitary band-matrix action.  Nonsymmorphic phases enter through
    the endpoint sewing matrices; vector/covector mixing is an explicit
    caller-supplied component representation.
``unfold_file_wedge_to_full_bz`` / ``unfold_star_wedge_to_full_bz`` /
``unfold_file_wedge_polar_matrix``
    THE TWO NAMED UNFOLDS, taking a ``SymMaps`` rather than index tables
    so a driver never holds one.  TWO, because there are two different
    IBZs and they are NOT the same size: the FILE wedge (``wfn.kpoints``,
    ``nk_red``, what every .dat is indexed by and what BerkeleyGW means)
    and the STAR wedge (``star_select``'s, one row per orbit).  Measured,
    they coincide on ``si_cohsex_debug`` (8 = 8) and diverge on
    ``cohsex_debug`` (4 vs 3) and ``gnppm_debug`` (9 vs 5) — so ONE name
    would have been right on the deck most gates run and silently wrong
    elsewhere.  Both are thin wrappers over ONE backend
    (``star_broadcast``); a THIRD means the parameterisation is wrong.
``reduce_full_bz_to_file_wedge``
    The one reduction: full BZ → the rows that ARE ``wfn.kpoints``, so a
    writer never holds ``kirr_fullids``.  Pure selection.  NOT the exact
    inverse of the file-wedge unfold — see its docstring.  There is no
    star-wedge twin because that is ``star_select``.
``unfold_isdf_operator`` / ``unfold_isdf_one_leg`` /
``mix_channels_by_proper_rotation`` / ``slice_q_full_to_ibz``
    The sharded q-axis actions.  The one-leg action owns exact parent-G
    relabelling and scalar/polar component transport without materialising a
    full-zone G-sphere; the bilinear actions keep their 1× single-tile memory
    contract on an ``('x','y')`` mesh.
``unfold_psi`` / ``spinor_rotation_for_sym_row`` /
``apply_spinor_rotation`` / ``tau_phase_row``
    Pure-array backends used by the corresponding ``SymMaps`` methods.
``kgrid_shift_map`` / ``bgw_signed_q_representative`` /
``bgw_integer_q_to_fractional`` / ``common_uniform_grid_indices`` /
``find_irreducible_bz_points``
    Pure k/q-grid algebra: the C-order fold with its umklapp G, BGW's shared
    signed-q representative and positive half-grid tie for fractional and
    integer labels, the exact intersection of two native uniform grids, and
    the IBZ reduction (derive-IBZ and anchored-IBZ branches).
``real_space_action_tables`` / ``orbit_images`` / ``canonicalize_orbit`` /
``centroid_source_map_and_wrap`` /
``fft_grid_pullback_perm`` / ``recover_atomic_space_group`` /
``recover_symmorphic_density_point_group``
    Real space: the FFT-grid permutation tables the ISDF centroids and
    the ρ symmetrisation ride on, and the holohedry recovery for decks
    whose header symmetry list is a subset of the true point group.
``lattice_integer_action`` / ``require_invariant_lattice`` /
``invariant_lattice`` / ``unfold_orbits_on_lattice`` /
``lattice_orbit_structure`` / ``snap_representatives_to_lattice`` /
``rows_on_lattice``
    The exact integer action on rows of a lattice ``(M1, M2, M3)`` (the
    FFT box or a centroid lattice): one test of invariance, one unfold,
    the orbit structure with its site symmetry.  Host NumPy only.
``write_qirr_tensor`` / ``read_tensor`` / ``read_tables`` /
``allocate_qirr_placeholder`` / ``QirrTables`` / ``QirrHeader``
    q_irr restart tensors: the PRE-UNFOLD wedge on disk with the tables
    that unfold it in the same file, unfolded on read.  The writer
    REFUSES against a non-closed centroid set; the reader takes the
    SHAPE as the primary discriminant and the ``q_storage`` attr as its
    cross-check, refuses on version / hash / table drift, and refuses a
    placeholder whose data was never persisted.  A file with no attrs is
    read as full-BZ, unchanged.  h5py is imported lazily inside the two
    functions that open a file, so ``import symmetry_maps`` still needs
    nothing but jax and numpy.
``verify_centroid_orbit_closure`` / ``CentroidClosureVerdict``
    Orbit closure as a MEASUREMENT rather than an exception:
    ``centroid_source_map_and_wrap`` refuses on a non-closed set, this says
    by how much and on which ops.  It has no positional slot for the
    translations, and enforces a mutually-exclusive ``tnp=``/``tau=``
    keyword pair, precisely so that no caller can pass the wrong
    convention silently.

    IT IS NOT "the one place the 2π is divided" — this doc used to say
    that, and it is false: ``orbit_syms`` divides at :192, :478, :887 and
    :1308, and multiplies back at :1224.  THE REAL RULE, which is what a
    caller needs:

      ``SymMaps.translations`` is RAW BGW ``tnp`` (= 2π·τ).
      G-space consumes it UNDIVIDED — :func:`tau_phase_row` wants ``tnp``.
      Real space DIVIDES by 2π — every ``orbit_syms`` entry point does.

    So ``tau_phase_row(S, sym.translations[s], G)`` and
    ``centroid_source_map_and_wrap(..., sym.translations)`` take the SAME
    array and mean DIFFERENT things by it.  Both are right today only
    because each happens to want the convention it gets; nothing checks
    it.  Passing one's argument to the other is a 2π error that no shape
    or dtype catches.
``resolve_qgrid_symmetry`` / ``QgridSymmetryResolution``
    The DECISION, taken once: verdict → mode (``"ibz"`` | ``"full_bz"``)
    → tables → reason, in one object.  Consumers of the q-axis unfold
    used to each wrap the table builder in their own
    ``except RuntimeError`` and silently drop the whole run to the full
    BZ; they now read ``use_ibz`` and announce the fallback exactly once.
    The resolution COMPOSES the announcement and does not print it —
    rank and once-per-run memory belong to the process running the deck,
    not to a table library.
``DensitySymmetryReport`` / ``check_density_symmetries`` /
``cached_density_symmetry_check`` / ``trs_check_mode``
    The automatic measurement, its cached entry point, and the
    ``LORRAX_TRS_CHECK`` strictness control. Historical ``0/off`` values
    refuse because they asserted TR by skipping the verdict.
``QgridTrsPolicy`` / ``build_qgrid_trs_policy`` /
``little_group_covariance_residual``
    What the MEASURED verdict is allowed to do to the q axis, in one
    object every charge-channel producer consumes: the pair-coherent row
    map, the one-element Θ projector (with the anti-Θ residual it removed,
    returned rather than swallowed), and the point-group covariance of the
    stored parent tiles that the IBZ→full-BZ unfold assumes and which
    ``check_q_conjugate_reciprocity`` is structurally blind to at a
    self-negative q.  ``trs_measured`` is keyword-only with NO DEFAULT.

Op-selection policy: REGISTERED, NOT TOUCHED
--------------------------------------------
``SymMaps.find_symmetry_ops_simple`` has no ``break`` on its inner loop,
so the HIGHEST matching irreducible k wins and then the lowest symmetry
index for that k.  ``find_irreducible_bz_points``' anchored branch
reproduces the same policy independently and says so at the site.  Both
moved into this package VERBATIM.  The policy is not a bug to be tidied:
changing it was measured to move ``test_gw_jax_matches_reference[cohsex]``
past tolerance (360/1620 elements, max abs **15.9 eV** in the V_H column)
and to break ``test_fixed_point_frozen_qp_rotations``, while ``diag(V_H)``
stays bit-identical — so the 15.9 eV originates downstream and is not
localised.  Owner row.  The bit-equality of ``(irr_idx_k, sym_idx_k)`` on
all four in-tree decks against ``tests/data/star_tables_e9340d1.json`` is
the tripwire that says if it ever moves.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # density_symmetry_check
    "DensitySymmetryReport": ("symmetry_maps.density_symmetry_check", "DensitySymmetryReport"),
    "cached_density_symmetry_check": ("symmetry_maps.density_symmetry_check", "cached_density_symmetry_check"),
    "check_density_symmetries": ("symmetry_maps.density_symmetry_check", "check_density_symmetries"),
    "check_spinor_reference_trs": ("symmetry_maps.density_symmetry_check", "check_spinor_reference_trs"),
    "occupation_operator_residual": ("symmetry_maps.density_symmetry_check", "occupation_operator_residual"),
    "trs_check_mode": ("symmetry_maps.density_symmetry_check", "trs_check_mode"),
    # directed_edges
    "apply_band_matrix_symmetry": ("symmetry_maps.directed_edges", "apply_band_matrix_symmetry"),
    "directed_edge_orbit_table": ("symmetry_maps.directed_edges", "directed_edge_orbit_table"),
    # maps
    "KStarMap": ("symmetry_maps.maps", "KStarMap"),
    "SpatialOperatorTables": ("symmetry_maps.maps", "SpatialOperatorTables"),
    "SymMaps": ("symmetry_maps.maps", "SymMaps"),
    "bgw_integer_q_to_fractional": ("symmetry_maps.maps", "bgw_integer_q_to_fractional"),
    "bgw_signed_q_representative": ("symmetry_maps.maps", "bgw_signed_q_representative"),
    "find_irreducible_bz_points": ("symmetry_maps.maps", "find_irreducible_bz_points"),
    "build_spatial_operator_tables": ("symmetry_maps.maps", "build_spatial_operator_tables"),
    "map_full_kpoints_to_irreducible": ("symmetry_maps.maps", "map_full_kpoints_to_irreducible"),
    "kgrid_shift_map": ("symmetry_maps.maps", "kgrid_shift_map"),
    "q_negation_index": ("symmetry_maps.maps", "q_negation_index"),
    "slice_q_full_to_ibz": ("symmetry_maps.maps", "slice_q_full_to_ibz"),
    "star_broadcast": ("symmetry_maps.maps", "star_broadcast"),
    "reduce_full_bz_to_file_wedge": ("symmetry_maps.maps", "reduce_full_bz_to_file_wedge"),
    "star_tables_of": ("symmetry_maps.maps", "star_tables_of"),
    "star_wedge_rows": ("symmetry_maps.maps", "star_wedge_rows"),
    "star_wedge_tables": ("symmetry_maps.maps", "star_wedge_tables"),
    "unfold_file_wedge_polar_matrix": ("symmetry_maps.maps", "unfold_file_wedge_polar_matrix"),
    "unfold_file_wedge_to_full_bz": ("symmetry_maps.maps", "unfold_file_wedge_to_full_bz"),
    "unfold_file_wedge_band_operator": ("symmetry_maps.maps", "unfold_file_wedge_band_operator"),
    "unfold_wavefunction_local": ("symmetry_maps.maps", "unfold_wavefunction_local"),
    "unfold_star_wedge_to_full_bz": ("symmetry_maps.maps", "unfold_star_wedge_to_full_bz"),
    "unfold_vector": ("symmetry_maps.maps", "unfold_vector"),
    "star_select": ("symmetry_maps.maps", "star_select"),
    "star_spread": ("symmetry_maps.maps", "star_spread"),
    "tau_phase_row": ("symmetry_maps.maps", "tau_phase_row"),
    "tau_phase_row_jax": ("symmetry_maps.maps", "tau_phase_row_jax"),
    "unfold_reciprocal_carriers": ("symmetry_maps.maps", "unfold_reciprocal_carriers"),
    "spinor_rotation_for_sym_row": ("symmetry_maps.maps", "spinor_rotation_for_sym_row"),
    "apply_spinor_rotation": ("symmetry_maps.maps", "apply_spinor_rotation"),
    "unfold_psi": ("symmetry_maps.maps", "unfold_psi"),
    "unfold_isdf_operator": ("symmetry_maps.maps", "unfold_isdf_operator"),
    "unfold_operator_local": ("symmetry_maps.maps", "unfold_operator_local"),
    "certify_endpoint_locality": ("symmetry_maps.maps", "certify_endpoint_locality"),
    "endpoint_panel_cost": ("symmetry_maps.maps", "endpoint_panel_cost"),
    "unfold_endpoint_panel": ("symmetry_maps.maps", "unfold_endpoint_panel"),
    "open_spin_block_coefficient": ("symmetry_maps.maps", "open_spin_block_coefficient"),
    "unfold_spin_centroid_operator": ("symmetry_maps.maps", "unfold_spin_centroid_operator"),
    "unfold_isdf_one_leg": ("symmetry_maps.maps", "unfold_isdf_one_leg"),
    "isdf_one_leg_source_slots": ("symmetry_maps.maps", "isdf_one_leg_source_slots"),
    "mix_lorentz_blocks": ("symmetry_maps.maps", "mix_lorentz_blocks"),
    "CIRCULAR_CURRENT_ROWS": ("symmetry_maps.maps", "CIRCULAR_CURRENT_ROWS"),
    "current_component_action": ("symmetry_maps.maps", "current_component_action"),
    "select_current_basis": ("symmetry_maps.maps", "select_current_basis"),
    # unfold_load
    "QirrOperator": ("symmetry_maps.unfold_load", "QirrOperator"),
    "DeviceLoadTables": ("symmetry_maps.unfold_load", "DeviceLoadTables"),
    "DEVICE_LOAD_SPECS": ("symmetry_maps.unfold_load", "DEVICE_LOAD_SPECS"),
    "device_load_tables": ("symmetry_maps.unfold_load", "device_load_tables"),
    "umklapp_phase": ("symmetry_maps.unfold_load", "umklapp_phase"),
    "UnfoldLoadTables": ("symmetry_maps.unfold_load", "UnfoldLoadTables"),
    "unfold_load_tables": ("symmetry_maps.unfold_load", "unfold_load_tables"),
    "local_unfold_load_tables": ("symmetry_maps.unfold_load", "local_unfold_load_tables"),
    "apply_unfold_load_tables_local": ("symmetry_maps.unfold_load", "apply_unfold_load_tables_local"),
    # qirr_store
    "QIRR_FORMAT_VERSION": ("symmetry_maps.qirr_store", "QIRR_FORMAT_VERSION"),
    "QIRR_RANK_BY_VERSION": ("symmetry_maps.qirr_store", "QIRR_RANK_BY_VERSION"),
    "QIRR_TABLE_SUFFIX": ("symmetry_maps.qirr_store", "QIRR_TABLE_SUFFIX"),
    "QIRR_VERSION_ATTR": ("symmetry_maps.qirr_store", "QIRR_VERSION_ATTR"),
    "QirrDest": ("symmetry_maps.qirr_store", "QirrDest"),
    "QirrHeader": ("symmetry_maps.qirr_store", "QirrHeader"),
    "QirrTables": ("symmetry_maps.qirr_store", "QirrTables"),
    "dataset_q_storage": ("symmetry_maps.qirr_store", "dataset_q_storage"),
    "qirr_attr_str": ("symmetry_maps.qirr_store", "qirr_attr_str"),
    "qirr_generator_commit": ("symmetry_maps.qirr_store", "qirr_generator_commit"),
    "read_tables": ("symmetry_maps.qirr_store", "read_tables"),
    "read_tensor": ("symmetry_maps.qirr_store", "read_tensor"),
    "stamp_qirr_tensor": ("symmetry_maps.qirr_store", "stamp_qirr_tensor"),
    "validate_qirr_tables": ("symmetry_maps.qirr_store", "validate_qirr_tables"),
    "write_qirr_tensor": ("symmetry_maps.qirr_store", "write_qirr_tensor"),
    # lattice_rows
    "FINE_LATTICE_EXTENT": ("symmetry_maps.lattice_rows", "FINE_LATTICE_EXTENT"),
    "LATTICE_TAU_STEP_TOL": ("symmetry_maps.lattice_rows", "LATTICE_TAU_STEP_TOL"),
    "fine_lattice": ("symmetry_maps.lattice_rows", "fine_lattice"),
    "invariant_lattice": ("symmetry_maps.lattice_rows", "invariant_lattice"),
    "lattice_integer_action": ("symmetry_maps.lattice_rows", "lattice_integer_action"),
    "lattice_orbit_structure": ("symmetry_maps.lattice_rows", "lattice_orbit_structure"),
    "require_invariant_lattice": ("symmetry_maps.lattice_rows", "require_invariant_lattice"),
    "rows_on_lattice": ("symmetry_maps.lattice_rows", "rows_on_lattice"),
    "snap_representatives_to_lattice": ("symmetry_maps.lattice_rows", "snap_representatives_to_lattice"),
    "unfold_orbits_on_lattice": ("symmetry_maps.lattice_rows", "unfold_orbits_on_lattice"),
    # orbit_syms
    "FFT_GRID_TAU_STEP_TOL": ("symmetry_maps.orbit_syms", "FFT_GRID_TAU_STEP_TOL"),
    "TAU_SNAP_DENOMINATOR": ("symmetry_maps.orbit_syms", "TAU_SNAP_DENOMINATOR"),
    "TAU_SNAP_TOL": ("symmetry_maps.orbit_syms", "TAU_SNAP_TOL"),
    "exact_translations": ("symmetry_maps.orbit_syms", "exact_translations"),
    "filter_lattice_invariant_group": ("symmetry_maps.orbit_syms", "filter_lattice_invariant_group"),
    "lattice_grid_point_group": ("symmetry_maps.orbit_syms", "lattice_grid_point_group"),
    "CLOSURE_TOL_DEFAULT": ("symmetry_maps.orbit_syms", "CLOSURE_TOL_DEFAULT"),
    "FULL_BZ_CONSEQUENCE": ("symmetry_maps.orbit_syms", "FULL_BZ_CONSEQUENCE"),
    "CentroidClosureVerdict": ("symmetry_maps.orbit_syms", "CentroidClosureVerdict"),
    "PolarFFTFieldProjection": ("symmetry_maps.orbit_syms", "PolarFFTFieldProjection"),
    "QgridSymmetryResolution": ("symmetry_maps.orbit_syms", "QgridSymmetryResolution"),
    "canonicalize_orbit": ("symmetry_maps.orbit_syms", "canonicalize_orbit"),
    "centroid_source_map_and_wrap": ("symmetry_maps.orbit_syms", "centroid_source_map_and_wrap"),
    "fft_grid_pullback_affine": ("symmetry_maps.orbit_syms", "fft_grid_pullback_affine"),
    "fft_grid_pullback_perm": ("symmetry_maps.orbit_syms", "fft_grid_pullback_perm"),
    "project_polar_fft_field": ("symmetry_maps.orbit_syms", "project_polar_fft_field"),
    "symmetrize_scalar_fft_field": ("symmetry_maps.orbit_syms", "symmetrize_scalar_fft_field"),
    "band_tail_orbital_rep": ("symmetry_maps.orbit_syms", "band_tail_orbital_rep"),
    "symmetrize_band_tail_theta": ("symmetry_maps.orbit_syms", "symmetrize_band_tail_theta"),
    "symmetrize_band_tail_pull": ("symmetry_maps.orbit_syms", "symmetrize_band_tail_pull"),
    "symmetrize_band_tail_theta_g": ("symmetry_maps.orbit_syms", "symmetrize_band_tail_theta_g"),
    "symmetrize_band_tail_pull_g": ("symmetry_maps.orbit_syms", "symmetrize_band_tail_pull_g"),
    "can_symmetrize_band_tail_k": ("symmetry_maps.orbit_syms", "can_symmetrize_band_tail_k"),
    "WyckoffAtomOrbits": ("symmetry_maps.orbit_syms", "WyckoffAtomOrbits"),
    "build_wyckoff_atom_orbits": ("symmetry_maps.orbit_syms", "build_wyckoff_atom_orbits"),
    "SymmetrizedSpheres": ("symmetry_maps.orbit_syms", "SymmetrizedSpheres"),
    "symmetrized_sphere_points": ("symmetry_maps.orbit_syms", "symmetrized_sphere_points"),
    "grid_point_image_perm": ("symmetry_maps.orbit_syms", "grid_point_image_perm"),
    "orbit_images": ("symmetry_maps.orbit_syms", "orbit_images"),
    "permutation_orbit_labels": ("symmetry_maps.orbit_syms", "permutation_orbit_labels"),
    "r_action_forward_one": ("symmetry_maps.orbit_syms", "r_action_forward_one"),
    "snap_to_grid_and_split_wrap": ("symmetry_maps.orbit_syms", "snap_to_grid_and_split_wrap"),
    "recover_atomic_space_group": ("symmetry_maps.orbit_syms", "recover_atomic_space_group"),
    "resolve_qgrid_symmetry": ("symmetry_maps.orbit_syms", "resolve_qgrid_symmetry"),
    "verify_centroid_orbit_closure": ("symmetry_maps.orbit_syms", "verify_centroid_orbit_closure"),
    # qgrid_trs
    "QgridTrsPolicy": ("symmetry_maps.qgrid_trs", "QgridTrsPolicy"),
    "build_qgrid_trs_policy": ("symmetry_maps.qgrid_trs", "build_qgrid_trs_policy"),
    "little_group_covariance_residual": ("symmetry_maps.qgrid_trs", "little_group_covariance_residual"),
    "little_group_projection_is_identity": ("symmetry_maps.qgrid_trs", "little_group_projection_is_identity"),
    "project_little_group_operator": ("symmetry_maps.qgrid_trs", "project_little_group_operator"),
    "self_negative_q_mask": ("symmetry_maps.qgrid_trs", "self_negative_q_mask"),
    "trs_pair_coherent_unfold_sym_idx": ("symmetry_maps.qgrid_trs", "trs_pair_coherent_unfold_sym_idx"),
    "trs_project_self_negative_q_rows": ("symmetry_maps.qgrid_trs", "trs_project_self_negative_q_rows"),
    # qe_schema
    "QESymmetryBinding": ("symmetry_maps.qe_schema", "QESymmetryBinding"),
    "QESymmetryReceipt": ("symmetry_maps.qe_schema", "QESymmetryReceipt"),
    "bind_qe_symmetry_receipt": ("symmetry_maps.qe_schema", "bind_qe_symmetry_receipt"),
    "discover_qe_schema_paths": ("symmetry_maps.qe_schema", "discover_qe_schema_paths"),
    "qe_xml_seitz_to_bgw": ("symmetry_maps.qe_schema", "qe_xml_seitz_to_bgw"),
    "read_qe_symmetry_receipt": ("symmetry_maps.qe_schema", "read_qe_symmetry_receipt"),
    "resolve_qe_symmetry_binding": ("symmetry_maps.qe_schema", "resolve_qe_symmetry_binding"),
}


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    # tables
    "SymMaps", "SpatialOperatorTables", "build_spatial_operator_tables",
    "kgrid_shift_map", "bgw_integer_q_to_fractional",
    "bgw_signed_q_representative",
    "q_negation_index",
    "find_irreducible_bz_points",
    "map_full_kpoints_to_irreducible",
    # QE schema receipt: the operation-type provenance missing from WFN.h5
    "QESymmetryBinding", "QESymmetryReceipt",
    "bind_qe_symmetry_receipt", "discover_qe_schema_paths",
    "qe_xml_seitz_to_bgw", "read_qe_symmetry_receipt",
    "resolve_qe_symmetry_binding",
    # k-stars (band-index IBZ<->full BZ)
    "KStarMap", "star_select", "star_broadcast", "star_spread",
    # directed band-matrix edges: pure table + the one symmetry action
    "directed_edge_orbit_table",
    "apply_band_matrix_symmetry",
    # the two named unfolds (file wedge vs star wedge) + canonical flat-IBZ primitives
    "unfold_file_wedge_to_full_bz", "unfold_star_wedge_to_full_bz",
    "unfold_file_wedge_polar_matrix", "unfold_file_wedge_band_operator",
    "unfold_vector",
    "unfold_wavefunction_local",
    "reduce_full_bz_to_file_wedge", "star_tables_of",
    "star_wedge_rows", "star_wedge_tables",
    # sharded q-axis unfolds
    "slice_q_full_to_ibz", "unfold_isdf_operator",
    "unfold_operator_local", "open_spin_block_coefficient",
    "certify_endpoint_locality", "endpoint_panel_cost", "unfold_endpoint_panel",
    "unfold_spin_centroid_operator", "unfold_isdf_one_leg",
    "QirrOperator", "DeviceLoadTables", "DEVICE_LOAD_SPECS", "device_load_tables",
    "umklapp_phase",
    "UnfoldLoadTables", "unfold_load_tables", "local_unfold_load_tables",
    "apply_unfold_load_tables_local",
    "isdf_one_leg_source_slots",
    "mix_lorentz_blocks",
    "CIRCULAR_CURRENT_ROWS", "current_component_action", "select_current_basis",
    # psi unfold / antiunitary rule
    "unfold_psi", "spinor_rotation_for_sym_row", "apply_spinor_rotation",
    "tau_phase_row", "tau_phase_row_jax", "unfold_reciprocal_carriers",
    # real-space orbits
    "lattice_grid_point_group", "orbit_images", "canonicalize_orbit",
    "centroid_source_map_and_wrap",
    "permutation_orbit_labels",
    "fft_grid_pullback_affine", "fft_grid_pullback_perm", "grid_point_image_perm",
    "PolarFFTFieldProjection", "project_polar_fft_field",
    "symmetrize_scalar_fft_field",
    "band_tail_orbital_rep",
    "symmetrize_band_tail_theta", "symmetrize_band_tail_pull",
    "symmetrize_band_tail_theta_g", "symmetrize_band_tail_pull_g",
    "can_symmetrize_band_tail_k",
    "WyckoffAtomOrbits", "build_wyckoff_atom_orbits",
    "SymmetrizedSpheres", "symmetrized_sphere_points",
    "r_action_forward_one",
    "snap_to_grid_and_split_wrap",
    "recover_atomic_space_group",
    "exact_translations",
    "filter_lattice_invariant_group",
    "TAU_SNAP_DENOMINATOR",
    "TAU_SNAP_TOL",
    "FFT_GRID_TAU_STEP_TOL",
    # exact integer action on rows of a lattice (the FFT box or a centroid lattice)
    "lattice_integer_action", "require_invariant_lattice", "invariant_lattice", "fine_lattice",
    "unfold_orbits_on_lattice", "lattice_orbit_structure",
    "snap_representatives_to_lattice", "rows_on_lattice",
    "LATTICE_TAU_STEP_TOL", "FINE_LATTICE_EXTENT",
    # orbit closure: the measurement, its verdict, its tolerance
    "verify_centroid_orbit_closure", "CentroidClosureVerdict",
    "CLOSURE_TOL_DEFAULT",
    # orbit closure: the RESOLUTION the consumers branch on
    "resolve_qgrid_symmetry", "QgridSymmetryResolution",
    "FULL_BZ_CONSEQUENCE",
    # q_irr restart tensors: the wedge on disk, the unfold on read
    "write_qirr_tensor", "read_tensor", "read_tables",
    "dataset_q_storage", "stamp_qirr_tensor",
    "QirrTables", "QirrHeader",
    "QIRR_FORMAT_VERSION", "QIRR_RANK_BY_VERSION",
    # ...and the format's own PLUMBING, on the public API rather than reached
    # for through ``symmetry_maps.qirr_store``.  A second store writing
    # this layout — the frequency-resolved W — opens the same handles,
    # reads the same attrs, stamps the same provenance and owes the
    # tables the same validation; underscoring these would not keep it
    # out, it would only make it copy them, and a copied validator is a
    # second answer to "do these tables describe this tensor".  Same
    # reason ``vcoul`` puts ``_minibz_kernel_bare`` on its public API: a
    # consumer reaching the submodule for one of these is a
    # past-the-API edge and ``tools/lint/test_layering.py`` rule 6 counts it.
    "QIRR_VERSION_ATTR", "QIRR_TABLE_SUFFIX", "QirrDest", "qirr_attr_str",
    "qirr_generator_commit", "validate_qirr_tables",
    # the 2c TRS reference check
    "DensitySymmetryReport", "check_density_symmetries",
    "check_spinor_reference_trs",
    "cached_density_symmetry_check", "occupation_operator_residual",
    "trs_check_mode",
    # the q-axis TRS POLICY that consumes that measurement, and the
    # covariance statistic the unfold's own contract rests on
    "QgridTrsPolicy", "build_qgrid_trs_policy",
    "little_group_covariance_residual",
    "project_little_group_operator", "little_group_projection_is_identity",
    "self_negative_q_mask",
    "trs_pair_coherent_unfold_sym_idx", "trs_project_self_negative_q_rows",
]
