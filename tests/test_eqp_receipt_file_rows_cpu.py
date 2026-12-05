"""A WFN file wedge selects exact rows from an unreduced self-energy."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from file_io import read_eqp_assembly_receipt
from file_io import sigma_output as so


def test_file_wedge_receipt_reads_its_own_evaluation_energies(tmp_path):
    path = tmp_path / "sigma_mnk.h5"
    full = np.array([[i / 4, 0., 0.] for i in range(4)])
    rows = np.array([2, 0])
    energy = np.arange(8.).reshape(4, 2)
    with h5py.File(path, "w") as f:
        f["irr_idx_k"] = np.arange(4)
        f["sym_idx_k"] = np.zeros(4, dtype=int)
        f["kpoints_full_crys"] = full
        f[so.EQP_ASSEMBLY_EXPECTED_DATASET] = so.EQP_ASSEMBLY_SCHEMA_VERSION
        f["sigma_c_kij_ev"] = np.zeros((2, 4, 2, 2), complex)
        f[so.SIGMA_EVAL_DATASET] = energy
        for name in ("sigma_c_kij_ev", so.SIGMA_EVAL_DATASET):
            f[name].attrs.update(k_storage="ibz", k_storage_version=1, n_sym_spatial=1)
        f["sigma_c_kij_ev"].attrs[so.SIGMA_OPERATOR_STATE_ATTR] = so.SIGMA_OPERATOR_STATE_RAW
        f["sigma_c_kij_ev"].attrs[so.SIGMA_OPERATOR_STATE_VERSION_ATTR] = so.SIGMA_OPERATOR_STATE_VERSION
    val = energy[rows]
    assembly = SimpleNamespace(
        kpoints_irr_frac=full[rows], band_offset=0, z_factor=np.ones_like(val),
        hartree_diag_ev=val, sigma_x_diag_ev=val, sigma_c_at_dft_diag_ev=val,
        sigma_c_on_shell=np.stack([val] * 4), sigma_c_omega_diag_ev=None)
    options = dict(assembly=assembly, degeneracy_policy=so.EQP_ASSEMBLY_DEGENERACY_POLICIES[0],
                   degeneracy_tol_ry=1e-8, print_fn=None)
    with pytest.raises(ValueError, match="k_list_mismatch"):
        so.append_eqp_assembly_receipt_h5(path, file_wedge_full_bz_rows=rows[::-1], **options)
    so.append_eqp_assembly_receipt_h5(path, file_wedge_full_bz_rows=rows, **options)
    receipt = read_eqp_assembly_receipt(path)
    np.testing.assert_array_equal(receipt["file_wedge_full_bz_rows"], rows)
    np.testing.assert_array_equal(receipt["eval_energies_rel_ev"], val)
    # A raw star with no stored physical row for k=2 must still refuse.
    with h5py.File(path, "a") as f:
        del f[so.SIGMA_EVAL_DATASET]
        ds = f.create_dataset(so.SIGMA_EVAL_DATASET, data=energy[:2])
        ds.attrs.update(k_storage="ibz", k_storage_version=1, n_sym_spatial=1)
        f["irr_idx_k"][:] = [0, 1, 0, 1]
    with pytest.raises(ValueError, match="not stored rows"):
        read_eqp_assembly_receipt(path)
