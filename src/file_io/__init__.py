"""I/O module for reading and writing various file formats.

This module contains:
- wfn_loader: Reading BerkeleyGW WFN.h5 wavefunction files
- wfn_writer: Writing BGW-compatible WFN.h5 from LORRAX NSCF
- qe_save_reader: Reading QE .save directories (crystal + charge density)
- epsreader: Reading epsilon/eps0mat.h5 dielectric files
- tagged_arrays: Reading/writing ISDF tagged arrays (restart files)
- qp_wfn: QP rotation matrices and eigenvalue I/O
- centroids: Centroid file loading
- kin_ion: Kinetic + ionic Hamiltonian I/O (``write_kin_ion`` over SlabIO)
- dipole: dipole.h5 over SlabIO; ΔE derived from band energies on read
"""

# THE TWO LOADERS ARE SERVICES NOW, and this package reaches their public APIs
# like any other consumer.  ``file_io/wfn_loader.py`` and
# ``file_io/zeta_loader.py`` were transitional re-export shims and were
# deleted by the phase-wide cleanup commit (wave-1 ruling 2); these two
# lines used to be relative imports of them.
#
# THE RE-EXPORTS STAY, and they are not a new shim.  ``from file_io import
# EPSReader, resolve_input_paths`` is how this package has always been
# spelled, and a caller wanting a loader alongside those is asking
# ``file_io`` for a name it can legitimately provide.  What changed is
# where the object comes from: the public API, once, with no second module
# object in between.
from __future__ import annotations

import importlib

_SERVICE_MODULES = frozenset({"wfn_loader", "vcoul"})

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Service re-exports (WFNReader is a back-compat alias for WfnLoader)
    "WfnLoader": ("wfn_loader", "WfnLoader"),
    "WFNReader": ("wfn_loader", "WfnLoader"),
    "ZetaLoader": ("file_io.restart_bundle", "open_zeta"),
    "read_bgw_vcoul": ("vcoul", "read_bgw_vcoul"),
    "fill_v_grid_for_q": ("vcoul", "fill_v_grid_for_q"),
    "BGWVcoulTable": ("vcoul", "BGWVcoulTable"),
    # Readers / writers / paths
    "CrystalData": ("file_io.qe_save_reader", "CrystalData"),
    "WFNWriter": ("file_io.wfn_writer", "WFNWriter"),
    "EPSReader": ("file_io.epsreader", "EPSReader"),
    "write_qp_rotations_h5": ("file_io.qp_wfn", "write_qp_rotations_h5"),
    "resolve_input_paths": ("file_io.paths", "resolve_input_paths"),
    # tagged_arrays
    "COULOMB_POLICY_DATASET": ("file_io.tagged_arrays", "COULOMB_POLICY_DATASET"),
    "COULOMB_POLICY_KEYS": ("file_io.tagged_arrays", "COULOMB_POLICY_KEYS"),
    "DOWNFOLD_PROVENANCE_GROUP": ("file_io.tagged_arrays", "DOWNFOLD_PROVENANCE_GROUP"),
    "compare_coulomb_policy": ("file_io.tagged_arrays", "compare_coulomb_policy"),
    "coulomb_policy_from_config": ("file_io.tagged_arrays", "coulomb_policy_from_config"),
    "format_coulomb_policy": ("file_io.tagged_arrays", "format_coulomb_policy"),
    "parse_coulomb_policy": ("file_io.tagged_arrays", "parse_coulomb_policy"),
    # restart_bundle
    "read_downfold_provenance": ("file_io.restart_bundle", "read_downfold_provenance"),
    "assert_restart_window_matches": ("file_io.restart_bundle", "assert_restart_window_matches"),
    "describe_coulomb_policy_match": ("file_io.restart_bundle", "describe_coulomb_policy_match"),
    "read_coulomb_policy_from_h5": ("file_io.restart_bundle", "read_coulomb_policy_from_h5"),
    "read_restart_state_from_h5": ("file_io.restart_bundle", "read_restart_state_from_h5"),
    "read_munu_tensor_from_h5": ("file_io.restart_bundle", "read_munu_tensor_from_h5"),
    "load_restart_state_from_h5": ("file_io.restart_bundle", "load_restart_state_from_h5"),
    "read_full_bz_dataset": ("file_io.restart_bundle", "read_full_bz_dataset"),
    "read_star_map": ("file_io.restart_bundle", "read_star_map"),
    "load_kin_ion_submatrix": ("file_io.restart_bundle", "load_kin_ion_submatrix"),
    "read_kin_ion_provenance": ("file_io.restart_bundle", "read_kin_ion_provenance"),
    "validate_kin_ion_against_run": ("file_io.restart_bundle", "validate_kin_ion_against_run"),
    "read_eqp_assembly_receipt": ("file_io.restart_bundle", "read_eqp_assembly_receipt"),
    "read_eval_energies": ("file_io.restart_bundle", "read_eval_energies"),
    # sigma_output
    "QSGW_PLOT_DATASETS": ("file_io.sigma_output", "QSGW_PLOT_DATASETS"),
    "SIGMA_CUBE_DATASETS": ("file_io.sigma_output", "SIGMA_CUBE_DATASETS"),
    "SIGMA_K_AXIS": ("file_io.sigma_output", "SIGMA_K_AXIS"),
    "SPREAD_ATTR_PREFIX": ("file_io.sigma_output", "SPREAD_ATTR_PREFIX"),
    "append_eqp_assembly_receipt_h5": ("file_io.sigma_output", "append_eqp_assembly_receipt_h5"),
    "append_qsgw_datasets_h5": ("file_io.sigma_output", "append_qsgw_datasets_h5"),
    "extract_and_stamp_k_irr": ("file_io.sigma_output", "extract_and_stamp_k_irr"),
    "k_irr_rows_for": ("file_io.sigma_output", "k_irr_rows_for"),
    "sigma_star_spread_stats": ("file_io.sigma_output", "sigma_star_spread_stats"),
    "star_select_k_irr": ("file_io.sigma_output", "star_select_k_irr"),
    "write_sigma_to_file": ("file_io.sigma_output", "write_sigma_to_file"),
    "write_eqp_g0w0": ("file_io.sigma_output", "write_eqp_g0w0"),
    "write_sigma_omega_h5": ("file_io.sigma_output", "write_sigma_omega_h5"),
    "write_sigma_freq_debug_table": ("file_io.sigma_output", "write_sigma_freq_debug_table"),
    # kin_ion
    "IRR_IDX_DATASET": ("file_io.kin_ion", "IRR_IDX_DATASET"),
    "K_STORAGE_ATTR": ("file_io.kin_ion", "K_STORAGE_ATTR"),
    "K_STORAGE_FULL": ("file_io.kin_ion", "K_STORAGE_FULL"),
    "K_STORAGE_IBZ": ("file_io.kin_ion", "K_STORAGE_IBZ"),
    "K_STORAGE_VERSION": ("file_io.kin_ion", "K_STORAGE_VERSION"),
    "K_STORAGE_VERSION_ATTR": ("file_io.kin_ion", "K_STORAGE_VERSION_ATTR"),
    "N_SYM_SPATIAL_ATTR": ("file_io.kin_ion", "N_SYM_SPATIAL_ATTR"),
    "SYM_IDX_DATASET": ("file_io.kin_ion", "SYM_IDX_DATASET"),
    "broadcast_ibz_to_full_bz": ("file_io.kin_ion", "broadcast_ibz_to_full_bz"),
    # hybrid_metadata
    "ResolvedHybridMetadata": ("file_io.hybrid_metadata", "ResolvedHybridMetadata"),
    "WFN_ATTR_DFT_FUNCTIONAL": ("file_io.hybrid_metadata", "WFN_ATTR_DFT_FUNCTIONAL"),
    "WFN_ATTR_EXX_FRACTION": ("file_io.hybrid_metadata", "WFN_ATTR_EXX_FRACTION"),
    "WFN_ATTR_SCREENING_PARAMETER": ("file_io.hybrid_metadata", "WFN_ATTR_SCREENING_PARAMETER"),
    "read_qe_xml_hybrid_attrs": ("file_io.hybrid_metadata", "read_qe_xml_hybrid_attrs"),
    "read_wfn_hybrid_attrs": ("file_io.hybrid_metadata", "read_wfn_hybrid_attrs"),
    "resolve_hybrid_metadata": ("file_io.hybrid_metadata", "resolve_hybrid_metadata"),
    "resolve_wfn_hybrid_metadata": ("file_io.hybrid_metadata", "resolve_wfn_hybrid_metadata"),
    "write_wfn_hybrid_attrs": ("file_io.hybrid_metadata", "write_wfn_hybrid_attrs"),
    # centroids
    "LoadedCentroids": ("file_io.centroids", "LoadedCentroids"),
    "load_centroid_basis": ("file_io.centroids", "load_centroid_basis"),
    "load_centroids": ("file_io.centroids", "load_centroids"),
    "read_centroid_table": ("file_io.centroids", "read_centroid_table"),
    "refuse_lattice_rows": ("file_io.centroids", "refuse_lattice_rows"),
    "validate_centroid_selection": ("file_io.centroids", "validate_centroid_selection"),
    "write_centroid_file": ("file_io.centroids", "write_centroid_file"),
    # forces_output
    "FORCES_H5_FILENAME": ("file_io.forces_output", "FORCES_H5_FILENAME"),
    "write_forces_h5": ("file_io.forces_output", "write_forces_h5"),
    "read_forces_h5": ("file_io.forces_output", "read_forces_h5"),
    "merge_forces_h5": ("file_io.forces_output", "merge_forces_h5"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        if mod_name in _SERVICE_MODULES:
            from ffi import _services
            _services.ensure_on_path()
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
