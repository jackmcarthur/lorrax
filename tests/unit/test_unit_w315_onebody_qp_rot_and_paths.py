"""Wave 3B-1 unit tests: /qp_rotations in sigma_mnk.h5, onebody.h5 readers, and 1.0 paths.

Covers:
1. ``_read_star_map_from_handle`` wedge isolation when ``sigma_mnk.h5`` root
   holds a STAR-wedge ``irr_idx_k`` while ``/qp_rotations`` holds a DIFFERENT
   FILE-wedge ``irr_idx_k`` (zero wedge cross-contamination).
2. ``write_qp_rotations_h5(..., group="qp_rotations")`` appended onto an
   existing ``sigma_mnk.h5`` (serial & 2x2 collective, full-BZ & IBZ):
   preserves root sigma datasets and round-trips through
   ``read_qp_rotations_metadata``, ``read_qp_rotations_header``,
   ``read_qp_rotations_artifact``, ``read_qp_rotations_full_bz``,
   ``read_kirr_to_kfull``, ``_read_eval_energies_ev``,
   ``QPRotationsSlabSource``, and ``rotate_wfn_coefficients``.
3. ``load_kin_ion_submatrix``, ``read_kin_ion_full_bz``,
   ``read_kin_ion_diagonal``, ``read_kin_ion_provenance``,
   ``validate_kin_ion_against_run``, ``check_kpoints_against_run``,
   ``load_dipole_h5``, ``read_dipole_metadata``, ``read_dipole_cv_block``,
   ``read_dipole_parent_window``, ``dipole_operator_mismatches``, and
   ``check_dipole_provenance`` reading BOTH unified ``onebody.h5`` AND legacy
   standalone ``kin_ion.h5`` / ``dipole.h5``.
4. ``sc_iteration.dump_qp_wfn_artifacts`` / ``run_sc_driver`` order flip &
   ``gw_output.write_results`` appending ``/qp_rotations`` into
   ``sigma_mnk.h5`` with zero standalone ``qp_wfn_rotations.h5``.
5. Canonical 1.0 ``tmp/interactions.h5``, ``tmp/zeta[_mu{1,2,3}].h5``, and
   ``tmp/v_bispinor.h5`` paths (with transparent legacy fallbacks) in
   ``restart_bundle``, ``gw_init``, ``gw_init_vcoul``, ``epsmat_export``,
   ``downfold_run``, and ``qsgw_head``.
"""
from __future__ import annotations

import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import runtime  # bootstrap before h5py/numpy/jax
import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

_RUNTIME_BOOT = runtime
jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _allow_serial_slab_io_on_cpu(monkeypatch):
    """Allow emulated SlabIO tests on CPU hosts without liblorrax_ffi_host.so."""
    from file_io import _slab_io_serial, slab_io

    if not slab_io.probe_availability()[0]:
        orig_slab = slab_io.mesh_is_emulated
        orig_ser = _slab_io_serial.mesh_is_emulated
        monkeypatch.setattr(
            slab_io, "mesh_is_emulated",
            lambda m: True if int(m.size) == 1 else orig_slab(m),
        )
        monkeypatch.setattr(
            _slab_io_serial, "mesh_is_emulated",
            lambda m: True if int(m.size) == 1 else orig_ser(m),
        )


def _mesh_2x2() -> Mesh:
    cpus = jax.devices("cpu")
    if len(cpus) < 4:
        pytest.skip(
            "needs 4 host CPU devices "
            "(XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.array(cpus[:4]).reshape(2, 2), ("x", "y"))


def _random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    phase = np.where(np.abs(d) > 0, d / np.abs(d), 1.0)
    return (q * phase[None, :]).astype(np.complex128)


def _make_ibz_3k_2x2x1_wfn(path: Path, *, nbands: int = 8, seed: int = 17) -> dict:
    """Create a valid BGW WFN.h5 with 3 IBZ k-points on a 2x2x1 grid (4 full-BZ k)."""
    from tests.unit.test_unit_rotate_wfn_hardening import _make_ibz_3k_2x2x1_wfn as _mk

    return _mk(path, nbands=nbands, metallic=False, seed=seed)


# ==========================================================================
# 1. _read_star_map_from_handle wedge isolation (root STAR vs /qp_rotations FILE)
# ==========================================================================


def test_star_map_group_isolation_prevents_root_wedge_contamination(tmp_path):
    """Root STAR-wedge irr_idx_k must NEVER bleed into /qp_rotations FILE-wedge reads."""
    from file_io.commit_state import open_h5_settled, set_commit_state
    from file_io.kin_ion import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_IBZ,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
        broadcast_ibz_to_full_bz,
    )
    from file_io.qp_wfn import QP_ROTATIONS_GROUP
    from file_io.restart_bundle import (
        _read_star_map_from_handle,
        read_qp_rotations_full_bz,
        read_qp_rotations_header,
        read_star_map,
    )

    sigma_path = tmp_path / "sigma_mnk.h5"
    rng = np.random.default_rng(7)

    # Root `/` stores a 2-star STAR wedge over 4 full-BZ k-points
    star_irr = np.array([0, 1, 1, 0], dtype=np.int32)
    star_sym = np.array([0, 0, 2, 2], dtype=np.int32)  # n_sym_spatial=2 -> 2 is TRS conj
    sigma_c_star = rng.standard_normal((2, 2, 3, 3)) + 1j * rng.standard_normal((2, 2, 3, 3))

    # `/qp_rotations` stores a DIFFERENT 3-row FILE wedge over the same 4 full-BZ k-points
    file_irr = np.array([0, 1, 2, 1], dtype=np.int32)
    file_sym = np.array([0, 0, 0, 2], dtype=np.int32)
    U_file = np.stack([_random_unitary(rng, 3) for _ in range(3)], axis=0)
    E_file_ry = np.array(
        [[-0.4, 0.1, 0.6], [-0.3, 0.2, 0.7], [-0.2, 0.3, 0.8]], dtype=np.float64
    )
    kpts_full = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.0]],
        dtype=np.float64,
    )

    with h5py.File(sigma_path, "w") as f:
        set_commit_state(f, True)
        f.create_dataset(IRR_IDX_DATASET, data=star_irr)
        f.create_dataset(SYM_IDX_DATASET, data=star_sym)
        ds_sig = f.create_dataset("sigma_c_omega", data=sigma_c_star)
        ds_sig.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
        ds_sig.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
        ds_sig.attrs[N_SYM_SPATIAL_ATTR] = 2

        g = f.create_group(QP_ROTATIONS_GROUP)
        g.create_dataset(IRR_IDX_DATASET, data=file_irr)
        g.create_dataset(SYM_IDX_DATASET, data=file_sym)
        for name, data in (
            ("U_mnk", U_file),
            ("E_qp_nk_rydberg", E_file_ry),
            ("E_qp_nk_hartree", E_file_ry * 0.5),
        ):
            ds = g.create_dataset(name, data=data)
            ds.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
            ds.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
            ds.attrs[N_SYM_SPATIAL_ATTR] = 2
        g.create_dataset("band_range", data=np.array([1, 4], dtype=np.int32))
        g.create_dataset("kpoints_crys", data=kpts_full)
        g.create_dataset("kgrid", data=np.array([2, 2, 1], dtype=np.int32))
        g.create_dataset("kirr_to_kfull", data=np.array([0, 1, 2], dtype=np.int32))

        # Subgroup with NO local irr_idx_k falls back cleanly to root `/`
        g_fb = f.create_group("fallback_grp")
        ds_fb = g_fb.create_dataset("mat", data=sigma_c_star[0])
        ds_fb.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
        ds_fb.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
        ds_fb.attrs[N_SYM_SPATIAL_ATTR] = 2

    with open_h5_settled(str(sigma_path), "r") as f:
        got_root = _read_star_map_from_handle(f, "sigma_c_omega", k_axis=1, path=str(sigma_path))
        got_rot = _read_star_map_from_handle(f, "qp_rotations/U_mnk", k_axis=0, path=str(sigma_path))
        got_fb = _read_star_map_from_handle(f, "fallback_grp/mat", k_axis=0, path=str(sigma_path))

    np.testing.assert_array_equal(got_root[0], star_irr)
    np.testing.assert_array_equal(got_root[1], star_sym)
    np.testing.assert_array_equal(got_rot[0], file_irr)
    np.testing.assert_array_equal(got_rot[1], file_sym)
    np.testing.assert_array_equal(got_fb[0], star_irr)

    # read_star_map & read_qp_rotations_* must unfold with FILE wedge, NOT root STAR wedge!
    st_public = read_star_map(str(sigma_path), "qp_rotations/U_mnk")
    np.testing.assert_array_equal(st_public[0], file_irr)

    want_U_full = np.asarray(broadcast_ibz_to_full_bz(U_file, file_irr, file_sym, 2))
    want_E_full = np.asarray(broadcast_ibz_to_full_bz(E_file_ry, file_irr, file_sym, 2))
    got_full = read_qp_rotations_full_bz(str(sigma_path))
    np.testing.assert_allclose(got_full["U_mnk"], want_U_full, rtol=0, atol=0)
    np.testing.assert_allclose(got_full["E_qp_nk_rydberg"], want_E_full, rtol=0, atol=0)

    hdr = read_qp_rotations_header(str(sigma_path))
    assert hdr["qp_rotations_group"] == QP_ROTATIONS_GROUP
    assert hdr["U_shape"] == (3, 3, 3)
    np.testing.assert_array_equal(hdr["star_tables"][0], file_irr)
    np.testing.assert_allclose(hdr["E_qp_nk_rydberg"], want_E_full, rtol=0, atol=0)


# ==========================================================================
# 2. write_qp_rotations_h5(..., group="qp_rotations") onto existing sigma_mnk.h5
# ==========================================================================


@pytest.mark.parametrize("writer_mode", ["serial", "collective_2x2"])
@pytest.mark.parametrize("k_storage", ["full", "ibz"])
def test_qp_rotations_append_to_sigma_mnk_roundtrip_and_rotate_wfn(
    tmp_path, monkeypatch, writer_mode, k_storage
):
    """Appending /qp_rotations onto sigma_mnk.h5 preserves root sigma & round-trips through every reader."""
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps as _sm
    from wfn_loader import WfnLoader

    from common.units import RYD_TO_EV
    from file_io import restart_bundle as rb
    from file_io.commit_state import read_commit_state, set_commit_state
    from file_io.kin_ion import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_IBZ,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
        broadcast_ibz_to_full_bz,
    )
    from file_io.qp_wfn import (
        QP_ROTATIONS_GROUP,
        QPRotationsSlabSource,
        has_qp_rotations,
        write_qp_rotations_h5,
    )
    from postprocess.rotate_wfn_to_qp import rotate_wfn_coefficients

    mesh = _mesh_2x2()
    wfn_path = tmp_path / "WFN.h5"
    sigma_path = tmp_path / "sigma_mnk.h5"
    out_wfn_path = tmp_path / "WFN_qp.h5"
    info = _make_ibz_3k_2x2x1_wfn(wfn_path, nbands=8, seed=29)

    b0, b1 = 2, 6  # nb = 4 (divisible by 2x2 for sharded collective write!)
    rng = np.random.default_rng(101)

    # Pre-populate sigma_mnk.h5 with root datasets AND a DISTINCT root STAR-wedge irr_idx_k
    root_sig_x = rng.standard_normal((2, 4, 4)) + 1j * rng.standard_normal((2, 4, 4))
    root_irr = np.array([0, 1, 1, 0], dtype=np.int32)
    root_sym = np.array([0, 0, 1, 1], dtype=np.int32)
    with h5py.File(sigma_path, "w") as f:
        set_commit_state(f, True)
        f.attrs["sigma_test_sentinel"] = "preserved_root_attr"
        f.create_dataset(IRR_IDX_DATASET, data=root_irr)
        f.create_dataset(SYM_IDX_DATASET, data=root_sym)
        ds_sx = f.create_dataset("sigma_x", data=root_sig_x)
        ds_sx.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
        ds_sx.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
        ds_sx.attrs[N_SYM_SPATIAL_ATTR] = 2

    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        star_tables = _sm.star_tables_of(sym)
        kirr = np.asarray(sym.kirr_fullids, dtype=np.int32)
        U_ibz = np.stack([_random_unitary(rng, b1 - b0) for _ in range(int(wfn.nkpts))], axis=0)
        E_ibz_ry = np.linspace(-0.6, 0.7, int(wfn.nkpts) * (b1 - b0)).reshape(int(wfn.nkpts), b1 - b0)
        U_full = np.asarray(broadcast_ibz_to_full_bz(U_ibz, *star_tables))
        E_full_ry = np.asarray(broadcast_ibz_to_full_bz(E_ibz_ry, *star_tables))

        if writer_mode == "collective_2x2":
            U_arg = jax.device_put(U_full, NamedSharding(mesh, P(None, "x", "y")))
            mesh_arg = mesh
        else:
            U_arg = U_full
            mesh_arg = None

        stored = write_qp_rotations_h5(
            str(sigma_path),
            U_mnk=U_arg,
            E_qp_nk=E_full_ry * 0.5,
            band_start=b0,
            band_stop=b1,
            kpoints_crys=np.asarray(sym.unfolded_kpts, dtype=np.float64),
            nkx=2, nky=2, nkz=1,
            kpoints_reduced=np.asarray(wfn.kpoints, dtype=np.float64),
            kirr_to_kfull=kirr,
            k_storage=k_storage,
            star_tables=star_tables,
            source_wfn=wfn,
            qp_solver="self_consistent",
            qp_energy_definition="qsgw_hermitian_eigh",
            sigma_eval_provenance="at_eqp",
            mesh=mesh_arg,
            group=QP_ROTATIONS_GROUP,
        )
        assert stored == k_storage
        assert not (tmp_path / "qp_wfn_rotations.h5").exists()
        assert read_commit_state(str(sigma_path)) == 1
        assert has_qp_rotations(str(sigma_path), mesh=mesh)

        # Verify root sigma datasets and root STAR wedge stayed 100% intact!
        with h5py.File(sigma_path, "r") as f:
            assert f.attrs["sigma_test_sentinel"] == "preserved_root_attr"
            np.testing.assert_array_equal(np.asarray(f["sigma_x"]), root_sig_x)
            np.testing.assert_array_equal(np.asarray(f[IRR_IDX_DATASET]), root_irr)
            assert isinstance(f[QP_ROTATIONS_GROUP], h5py.Group)

        want_nk_stored = 3 if k_storage == "ibz" else 4
        meta = rb.read_qp_rotations_metadata(str(sigma_path), mesh=mesh)
        assert meta["qp_rotations_group"] == QP_ROTATIONS_GROUP
        assert meta["U_shape"] == (want_nk_stored, 4, 4)
        np.testing.assert_array_equal(meta["band_range"], [b0, b1])

        hdr = rb.read_qp_rotations_header(str(sigma_path), mesh=mesh)
        assert hdr["qp_rotations_group"] == QP_ROTATIONS_GROUP
        assert hdr["U_k_storage"] == k_storage
        assert hdr["qp_solver"] == "self_consistent"
        np.testing.assert_allclose(hdr["E_qp_nk_rydberg"], E_full_ry, rtol=0, atol=1e-14)

        art = rb.read_qp_rotations_artifact(str(sigma_path))
        np.testing.assert_allclose(art["U_mnk"], U_full, rtol=0, atol=1e-14)
        np.testing.assert_allclose(art["E_qp_nk_rydberg"], E_full_ry, rtol=0, atol=1e-14)

        full_bz = rb.read_qp_rotations_full_bz(str(sigma_path))
        np.testing.assert_allclose(full_bz["U_mnk"], U_full, rtol=0, atol=1e-14)
        np.testing.assert_allclose(full_bz["E_qp_nk_rydberg"], E_full_ry, rtol=0, atol=1e-14)

        got_kirr = rb.read_kirr_to_kfull(str(sigma_path), wfn.kpoints, sym.unfolded_kpts)
        np.testing.assert_array_equal(got_kirr, kirr)

        eval_ev = rb._read_eval_energies_ev(
            str(sigma_path), kirr_to_kfull=kirr, band_start=b0, band_stop=b1,
        )
        np.testing.assert_allclose(eval_ev, E_ibz_ry * RYD_TO_EV, rtol=0, atol=1e-13)

        # QPRotationsSlabSource picks up qp_rotations_group automatically
        slab_src = QPRotationsSlabSource(str(sigma_path), header=hdr, kirr_to_kfull=kirr)
        assert slab_src.group == QP_ROTATIONS_GROUP
        assert slab_src.shape == (3, 4, 4)

    # Streaming rotate_wfn_coefficients must work directly from sigma_mnk.h5 (/qp_rotations)
    monkeypatch.setattr(
        rb, "read_qp_rotations_artifact",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must stream via SlabIO")),
    )
    kirr_ret = rotate_wfn_coefficients(
        str(wfn_path), str(sigma_path), str(out_wfn_path), verbose=False, mesh=mesh,
    )
    np.testing.assert_array_equal(kirr_ret, kirr)

    with h5py.File(out_wfn_path, "r") as f:
        got_ri = f["wfns/coeffs"][:]
        got_c = got_ri[..., 0] + 1j * got_ri[..., 1]
        src_c = info["coeffs_c"]
        assert np.array_equal(got_c[:b0], src_c[:b0])
        assert np.array_equal(got_c[b1:], src_c[b1:])
        for ik in range(3):
            g0, g1 = int(info["starts"][ik]), int(info["starts"][ik + 1])
            want = np.einsum("mn,msg->nsg", U_ibz[ik], src_c[b0:b1, :, g0:g1])
            np.testing.assert_allclose(got_c[b0:b1, :, g0:g1], want, rtol=1e-12, atol=1e-12)


# ==========================================================================
# 3. kin_ion & dipole readers on unified onebody.h5 AND legacy standalone files
# ==========================================================================


@pytest.mark.parametrize("container", ["onebody", "legacy"])
def test_kin_ion_and_dipole_readers_onebody_and_legacy(tmp_path, container):
    """All restart_bundle kin_ion & dipole readers work on BOTH onebody.h5 and legacy files."""
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps as _sm
    from wfn_loader import WfnLoader

    from common.parallel_transport import WFN_FINGERPRINT_SCHEME, wfn_fingerprint
    from file_io.dipole import write_dipole
    from file_io.kin_ion import (
        broadcast_ibz_to_full_bz,
        star_wedge_kpoints,
        write_kin_ion,
    )
    from file_io.onebody import ONEBODY_FILENAME, ONEBODY_FORMAT_VERSION, ONEBODY_SCHEMA
    from file_io.restart_bundle import (
        check_dipole_provenance,
        check_kpoints_against_run,
        dipole_operator_mismatches,
        load_dipole_h5,
        load_kin_ion_submatrix,
        read_dipole_cv_block,
        read_dipole_metadata,
        read_dipole_parent_window,
        read_kin_ion_diagonal,
        read_kin_ion_full_bz,
        read_kin_ion_provenance,
        validate_kin_ion_against_run,
    )
    from file_io.slab_io import SlabIO
    from psp.get_dipole_mtxels import _DIPOLE_Q0_OPERATOR_SCHEME

    mesh = _mesh_2x2()
    wfn_path = tmp_path / "WFN.h5"
    _make_ibz_3k_2x2x1_wfn(wfn_path, nbands=6, seed=41)

    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        wfn_fp = wfn_fingerprint(wfn)
        star_tables = _sm.star_wedge_tables(sym)
        kpts_meta = star_wedge_kpoints(sym)
        n_star = int(kpts_meta[0].shape[0])
        nk_full = int(sym.nk_tot)
        nb = 6

        rng = np.random.default_rng(55)
        h_raw = rng.standard_normal((n_star, nb, nb)) + 1j * rng.standard_normal((n_star, nb, nb))
        H_irr = 0.5 * (h_raw + np.conj(np.swapaxes(h_raw, -1, -2)))
        H_full_want = np.asarray(broadcast_ibz_to_full_bz(H_irr, *star_tables))

        # Hermitian velocity matrix (3, nk_full, nb, nb) and band energies (nk_full, nb)
        v_raw = rng.standard_normal((3, nk_full, nb, nb)) + 1j * rng.standard_normal((3, nk_full, nb, nb))
        V_dip = 0.5 * (v_raw + np.conj(np.swapaxes(v_raw, -1, -2)))
        E_dip = np.linspace(-0.5, 0.9, nk_full * nb).reshape(nk_full, nb)

        kin_attrs = {
            "has_hartree": False,
            "bispinor": False,
            "sys_dim": 3,
            "nspinor": int(wfn.nspinor),
            "wfn_fingerprint": wfn_fp,
            "soc": False,
            "truncation_2d": False,
            "fft_grid": np.asarray(wfn.fft_grid, dtype=np.int32),
            "ngkmax": int(wfn.ngkmax),
        }
        dip_attrs = {
            "wfn_file": str(wfn_path),
            "nk": int(nk_full),
            "nbands": int(nb),
            "prov_wfn_file": str(wfn_path),
            "prov_wfn_sha256": wfn_fp,
            "prov_wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
            "prov_nval": 3,
            "prov_ncond": 3,
            "prov_nband": int(nb),
            "prov_nb_written": int(nb),
            "prov_nspinor": int(wfn.nspinor),
            "prov_bispinor": False,
            "prov_skip_vnl": False,
            "prov_vnl_mode": "analytic",
            "prov_hubbard": "none",
            "prov_q0_operator_scheme": _DIPOLE_Q0_OPERATOR_SCHEME,
        }

        H_sh = jax.device_put(H_irr, NamedSharding(mesh, P(None, "x", "y")))
        V_kmajor = np.moveaxis(V_dip, 0, 1)  # (nk, 3, nb, nb)
        V_sh = jax.device_put(V_kmajor, NamedSharding(mesh, P(None, None, "x", "y")))

        if container == "onebody":
            ob_path = tmp_path / ONEBODY_FILENAME
            with SlabIO(str(ob_path), mode="w", mesh=mesh) as io:
                write_kin_ion(
                    str(ob_path), H_sh, mesh=mesh, nb=nb,
                    star=star_tables, kpoints=kpts_meta, attrs=kin_attrs,
                    io=io, group="kin_ion",
                )
                write_dipole(
                    str(ob_path), V_sh, E_dip, attrs=dip_attrs,
                    mesh=mesh, io=io, group="dipole",
                )
                io.stamp_dataset_attrs("/", {
                    "onebody_format_version": np.int32(ONEBODY_FORMAT_VERSION),
                    "onebody_schema": ONEBODY_SCHEMA,
                    "onebody_components": "kin_ion,dipole",
                    "wfn_fingerprint": wfn_fp,
                })
            kin_path = str(ob_path)
            dip_path = str(ob_path)
            with h5py.File(ob_path, "r") as f:
                assert isinstance(f["kin_ion"], h5py.Group)
                assert isinstance(f["kin_ion/kin_ion"], h5py.Dataset)
                assert isinstance(f["dipole"], h5py.Group)
                assert isinstance(f["dipole/dipole_cart"], h5py.Dataset)
        else:
            kin_path = str(tmp_path / "kin_ion.h5")
            dip_path = str(tmp_path / "dipole.h5")
            write_kin_ion(
                kin_path, H_sh, mesh=mesh, nb=nb,
                star=star_tables, kpoints=kpts_meta, attrs=kin_attrs,
            )
            write_dipole(dip_path, V_sh, E_dip, attrs=dip_attrs, mesh=mesh)

        # ---- kin_ion readers ----
        prov = read_kin_ion_provenance(kin_path)
        assert prov["_nk_logical"] == nk_full
        assert prov["_shape"] == (n_star, nb, nb)
        assert prov["wfn_fingerprint"] == wfn_fp

        val_attrs = validate_kin_ion_against_run(
            kin_path,
            expected_bispinor=False,
            sys_dim=3,
            nk=nk_full,
            band_stop=nb,
            nspinor=int(wfn.nspinor),
            kpoints_full_crys=np.asarray(sym.unfolded_kpts, dtype=np.float64),
            wfn=wfn,
            expected_soc=False,
            expected_truncation_2d=False,
            print_fn=lambda *_a: None,
        )
        assert val_attrs["_nk_logical"] == nk_full

        assert check_kpoints_against_run(
            kin_path, np.asarray(sym.unfolded_kpts, dtype=np.float64),
            print_fn=lambda *_a: None,
        ) is True
        with pytest.raises(ValueError, match="GATE k_list_mismatch"):
            check_kpoints_against_run(
                kin_path, np.asarray(sym.unfolded_kpts, dtype=np.float64) + 0.123,
                print_fn=lambda *_a: None,
            )

        sub = np.asarray(load_kin_ion_submatrix(kin_path, 1, 5, mesh=mesh))
        np.testing.assert_allclose(sub, H_full_want[:, 1:5, 1:5], rtol=0, atol=1e-13)

        full_h = read_kin_ion_full_bz(kin_path)
        np.testing.assert_allclose(full_h, H_full_want, rtol=0, atol=1e-13)

        diag = read_kin_ion_diagonal(kin_path, band_start=1, band_stop=5)
        want_diag = np.diagonal(H_full_want[:, 1:5, 1:5], axis1=1, axis2=2)
        np.testing.assert_allclose(diag, want_diag, rtol=0, atol=1e-13)

        # ---- dipole readers ----
        dmeta = read_dipole_metadata(dip_path, mesh=mesh)
        assert dmeta["stored_bands"] == nb
        assert dmeta["stored_band_rows"] == nb

        assert dipole_operator_mismatches(
            dip_path, skip_vnl=False, vnl_mode="analytic", hubbard="none", bispinor=False,
        ) == []
        assert dipole_operator_mismatches(
            dip_path, skip_vnl=True, vnl_mode="analytic",
        ) != []

        meta_out = {}
        assert check_dipole_provenance(
            dip_path, wfn=wfn, nval=3, ncond=3, nband=nb,
            bispinor=False, skip_vnl=False, vnl_mode="analytic", hubbard="none",
            print_fn=lambda *_a: None, mesh=mesh, meta_out=meta_out,
        ) is True
        assert meta_out["dipole_shape"] == (3, nk_full, nb, nb)

        v_got, de_got, lattrs = load_dipole_h5(
            dip_path, wfn_path=wfn_path, mesh_xy=mesh, band_rows=(0, 4), band_cols=(2, 6),
        )
        np.testing.assert_allclose(np.asarray(v_got), V_dip[:, :, 0:4, 2:6], rtol=0, atol=1e-13)
        want_de = E_dip[:, 0:4, None] - E_dip[:, None, 2:6]
        np.testing.assert_allclose(np.asarray(de_got), want_de, rtol=0, atol=1e-13)
        assert lattrs["stored_bands"] == nb

        v_cv, de_cv = read_dipole_cv_block(dip_path, nelec=3, mesh=mesh, wfn_path=wfn_path)
        np.testing.assert_allclose(
            np.asarray(v_cv)[:, :, :3, :3], V_dip[:, :, 3:6, 0:3], rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            np.asarray(de_cv)[:, :3, :3], E_dip[:, 3:6, None] - E_dip[:, None, 0:3], rtol=0, atol=1e-13
        )

        # Parent window: sharded (with & without pre-passed _dipole_shape) and host gather
        parent_rows = np.asarray(sym.kirr_fullids, dtype=np.int64)
        pw_sh = np.asarray(read_dipole_parent_window(
            dip_path, parent_rows, 1, 5, nk_full=nk_full, mesh=mesh, carrier=4,
        ))
        np.testing.assert_allclose(pw_sh, V_dip[:, parent_rows, 1:5, 1:5], rtol=0, atol=1e-13)

        pw_sh2 = np.asarray(read_dipole_parent_window(
            dip_path, parent_rows, 1, 5, nk_full=nk_full, mesh=mesh, carrier=4,
            _dipole_shape=meta_out["dipole_shape"],
        ))
        np.testing.assert_allclose(pw_sh2, V_dip[:, parent_rows, 1:5, 1:5], rtol=0, atol=1e-13)

        pw_host = read_dipole_parent_window(
            dip_path, parent_rows, 1, 5, nk_full=nk_full, mesh=mesh, carrier=None,
        )
        np.testing.assert_allclose(
            pw_host, np.moveaxis(V_dip[:, parent_rows, 1:5, 1:5], 1, 0), rtol=0, atol=1e-13
        )


# ==========================================================================
# 4. sc_iteration & gw_output write /qp_rotations inside sigma_mnk.h5
# ==========================================================================


def test_sc_iteration_order_flip_and_dump_qp_wfn_artifacts_into_sigma_mnk(tmp_path):
    """run_sc_driver dumps sigma_mnk.h5 BEFORE dump_qp_wfn_artifacts; dump_qp_wfn_artifacts appends /qp_rotations."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader

    from file_io.commit_state import set_commit_state
    from file_io.qp_wfn import QP_ROTATIONS_GROUP, has_qp_rotations
    from file_io.restart_bundle import read_qp_rotations_artifact
    from gw import sc_iteration as sc

    # Verify CRITICAL ORDER FLIP in run_sc_driver source
    src = inspect.getsource(sc.run_sc_driver)
    idx_sigma = src.index("dump_sigma_omega_h5_final(")
    idx_rot = src.index("dump_qp_wfn_artifacts(")
    assert idx_sigma < idx_rot, (
        "dump_sigma_omega_h5_final must run BEFORE dump_qp_wfn_artifacts so "
        "sigma_mnk.h5 is written before /qp_rotations is appended"
    )

    mesh = _mesh_2x2()
    wfn_path = tmp_path / "WFN.h5"
    _make_ibz_3k_2x2x1_wfn(wfn_path, nbands=6, seed=71)

    sigma_h5 = tmp_path / "sigma_mnk.h5"
    root_sentinel = np.arange(12, dtype=np.float64).reshape(3, 4)
    with h5py.File(sigma_h5, "w") as f:
        set_commit_state(f, True)
        f.create_dataset("sigma_c_sentinel", data=root_sentinel)

    rng = np.random.default_rng(72)
    b0, b1 = 1, 5
    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        nk_full = int(sym.nk_tot)
        nb = b1 - b0
        U_full = np.stack([_random_unitary(rng, nb) for _ in range(nk_full)], axis=0)
        E_full = np.linspace(-0.4, 0.6, nk_full * nb).reshape(nk_full, nb)
        H_full = np.einsum("kmn,kn,kln->kml", U_full, E_full, np.conj(U_full))
        state = SimpleNamespace(
            H_qp_dft=H_full,
            outputs=None,
            occupation_state=None,
            partition=None,
        )
        band_slices = SimpleNamespace(b0=b0, b3=b1)
        wfn_out, rot_out, _ef, _enk = sc.dump_qp_wfn_artifacts(
            state,
            n_occ=3,
            mesh_xy=mesh,
            kstar=None,
            state_on_ibz=False,
            wfn=wfn,
            sym=sym,
            band_slices=band_slices,
            logical_band_stop=6,
            kgrid=(2, 2, 1),
            output_dir=str(tmp_path),
            sigma_h5_path=str(sigma_h5),
            qp_rotations_k_storage="full",
            write_wfn_h5=False,
            print_fn=lambda *_a: None,
            eigensystem=(E_full, U_full, 0.05),
        )
        assert wfn_out is None
        assert os.path.abspath(rot_out) == os.path.abspath(str(sigma_h5))
        assert not (tmp_path / "qp_wfn_rotations.h5").exists()
        assert has_qp_rotations(str(sigma_h5), mesh=mesh)

        # Root dataset preserved + /qp_rotations readable!
        with h5py.File(sigma_h5, "r") as f:
            np.testing.assert_array_equal(np.asarray(f["sigma_c_sentinel"]), root_sentinel)
            assert isinstance(f[QP_ROTATIONS_GROUP], h5py.Group)
        art = read_qp_rotations_artifact(str(sigma_h5))
        np.testing.assert_allclose(art["U_mnk"], U_full, rtol=0, atol=1e-14)
        np.testing.assert_allclose(art["E_qp_nk_rydberg"], E_full, rtol=0, atol=1e-14)


def test_gw_output_write_results_appends_qp_rotations_into_sigma_mnk(tmp_path):
    """gw_output.write_results writes /qp_rotations inside sigma_mnk.h5 with no standalone file."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader

    from file_io.commit_state import set_commit_state
    from file_io.qp_wfn import QP_ROTATIONS_GROUP, has_qp_rotations
    from file_io.restart_bundle import read_qp_rotations_artifact
    from gw.gw_config import QPSolver
    from gw.gw_output import GWResults, write_results

    mesh = _mesh_2x2()
    wfn_path = tmp_path / "WFN.h5"
    _make_ibz_3k_2x2x1_wfn(wfn_path, nbands=6, seed=81)

    sigma_h5 = tmp_path / "sigma_mnk.h5"
    with h5py.File(sigma_h5, "w") as f:
        set_commit_state(f, True)
        f.create_dataset("sigma_root_keep", data=np.array([42.0, 43.0], dtype=np.float64))

    rng = np.random.default_rng(82)
    b0, b1 = 1, 5
    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        nk_full = int(sym.nk_tot)
        nb = b1 - b0
        U_full = np.stack([_random_unitary(rng, nb) for _ in range(nk_full)], axis=0)
        E_full_ry = np.linspace(-0.5, 0.5, nk_full * nb).reshape(nk_full, nb)
        zeros_3d = np.zeros((nk_full, nb, nb), dtype=np.complex128)
        results = GWResults(
            E_dft_ry=E_full_ry - 0.05,
            E_qp_ry=E_full_ry,
            U_qp=U_full,
            sig_x=zeros_3d,
            sig_sx=zeros_3d,
            sig_coh=zeros_3d,
            sig_h=zeros_3d,
            kin_ion_ry=zeros_3d,
            band_start=b0,
            band_stop=b1,
            use_ppm=False,
            sigma_omega_h5_path=None,
        )
        write_results(
            results,
            str(tmp_path / "sigma_diag.dat"),
            str(tmp_path / "eqp0.dat"),
            str(tmp_path / "eqp1.dat"),
            str(tmp_path),
            (2, 2, 1),
            sym,
            wfn,
            print_fn=lambda *_a: None,
            degeneracy_policy="disabled",
            degeneracy_tol_ry=1e-4,
            write_qp_rotations=True,
            qp_rotations_k_storage="full",
            qp_solver=QPSolver.ONE_SHOT_DFT,
        )

    assert not (tmp_path / "qp_wfn_rotations.h5").exists()
    assert has_qp_rotations(str(sigma_h5), mesh=mesh)
    with h5py.File(sigma_h5, "r") as f:
        np.testing.assert_array_equal(np.asarray(f["sigma_root_keep"]), [42.0, 43.0])
        assert isinstance(f[QP_ROTATIONS_GROUP], h5py.Group)
    art = read_qp_rotations_artifact(str(sigma_h5))
    np.testing.assert_allclose(art["U_mnk"], U_full, rtol=0, atol=1e-14)
    np.testing.assert_allclose(art["E_qp_nk_rydberg"], E_full_ry, rtol=0, atol=1e-14)


def test_sc_seed_writes_sigma_mnk_and_resolves_canonical_and_legacy(tmp_path):
    """sc_iteration._write_sc_seed writes sc_seed/sigma_mnk.h5 (/qp_rotations) and resolve_qp_rotations_path reads both."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader

    from file_io.paths import SIGMA_MNK_FILENAME, resolve_qp_rotations_path
    from file_io.qp_wfn import QP_ROTATIONS_GROUP, has_qp_rotations
    from file_io.restart_bundle import read_qp_rotations_artifact
    from gw import sc_iteration as sc

    mesh = _mesh_2x2()
    wfn_path = tmp_path / "WFN.h5"
    _make_ibz_3k_2x2x1_wfn(wfn_path, nbands=6, seed=91)

    rng = np.random.default_rng(92)
    b0, b1 = 1, 5
    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        nk_full = int(sym.nk_tot)
        nb = b1 - b0
        U_full = np.stack([_random_unitary(rng, nb) for _ in range(nk_full)], axis=0)
        E_full = np.linspace(-0.3, 0.5, nk_full * nb).reshape(nk_full, nb)
        H_full = np.einsum("kmn,kn,kln->kml", U_full, E_full, np.conj(U_full))
        state = SimpleNamespace(
            H_qp_dft=H_full,
            outputs=None,
            occupation_state=None,
            partition=None,
        )
        inputs = SimpleNamespace(
            input_dir=str(tmp_path),
            meta=SimpleNamespace(nelec=3, kgrid=(2, 2, 1), b_id_4_user=6),
            mesh_xy=mesh,
            kstar=None,
            wfn=wfn,
            sym=sym,
            band_slices=SimpleNamespace(b0=b0, b3=b1),
            config=SimpleNamespace(
                qp_rotations_k_storage="full",
                occupation_clamp_tol=1e-12,
                sc=SimpleNamespace(kind="qsgw", flavor="qsgw"),
            ),
            print_fn=lambda *_a: None,
            sc_log=[],
        )
        sc._write_sc_seed(inputs, state, eigensystem=(E_full, U_full, 0.02))

    seed_dir = tmp_path / "tmp" / "sc_seed"
    seed_h5 = seed_dir / SIGMA_MNK_FILENAME
    assert seed_h5.is_file()
    assert not (seed_dir / "qp_wfn_rotations.h5").exists()
    assert has_qp_rotations(str(seed_h5), mesh=mesh)
    assert os.path.abspath(resolve_qp_rotations_path(seed_dir)) == os.path.abspath(str(seed_h5))
    # Explicit legacy path falls back to sibling sigma_mnk.h5
    assert os.path.abspath(
        resolve_qp_rotations_path(tmp_path, "tmp/sc_seed/qp_wfn_rotations.h5")
    ) == os.path.abspath(str(seed_h5))
    art = read_qp_rotations_artifact(str(seed_h5))
    assert art["qp_rotations_group"] == QP_ROTATIONS_GROUP if "qp_rotations_group" in art else True
    np.testing.assert_allclose(art["U_mnk"], U_full, rtol=0, atol=1e-14)
    np.testing.assert_allclose(art["E_qp_nk_rydberg"], E_full, rtol=0, atol=1e-14)


# ==========================================================================
# 5. Canonical 1.0 paths (interactions.h5 / zeta.h5 / v_bispinor.h5 / onebody.h5)
#    and transparent legacy fallbacks across GW consumers
# ==========================================================================


def test_find_restart_file_and_downfold_and_epsmat_bundle_discovery(tmp_path):
    """_find_restart_file, downfold_run.resolve_restart_file, epsmat_export._bundle_file prefer interactions.h5 with legacy fallback."""
    from file_io.paths import INTERACTIONS_FILENAME, ZETA_FILENAME
    from file_io.restart_bundle import _find_restart_file
    from gw.downfold_run import _isdf_fft_grid, resolve_restart_file
    from gw.epsmat_export import _bundle_file, open_export_source

    mesh = _mesh_2x2()

    # Case A: legacy tmp/isdf_tensors_12.h5 only -> transparent fallback
    d_leg = tmp_path / "legacy_run"
    (d_leg / "tmp").mkdir(parents=True)
    leg_deck = d_leg / "lorrax.toml"
    leg_deck.write_text("", encoding="utf-8")
    leg_h5 = d_leg / "tmp" / "isdf_tensors_12.h5"
    leg_h5.write_bytes(b"")

    assert _find_restart_file(str(leg_deck)) == str(leg_h5)
    assert resolve_restart_file(str(d_leg)) == str(leg_h5.resolve())
    assert _bundle_file(str(d_leg), mesh=mesh) == str(leg_h5)

    # Case B: canonical tmp/interactions.h5 added -> preferred over legacy!
    canon_h5 = d_leg / "tmp" / INTERACTIONS_FILENAME
    canon_h5.write_bytes(b"")
    assert _find_restart_file(str(leg_deck)) == str(canon_h5)
    assert resolve_restart_file(str(d_leg)) == str(canon_h5.resolve())
    assert _bundle_file(str(d_leg), mesh=mesh) == str(canon_h5.resolve())

    # Case C: two legacy files without canonical -> still trips ambiguity gate!
    d_amb = tmp_path / "ambig_run"
    (d_amb / "tmp").mkdir(parents=True)
    amb_deck = d_amb / "cohsex.in"
    amb_deck.write_text("", encoding="utf-8")
    (d_amb / "tmp" / "isdf_tensors_8.h5").write_bytes(b"")
    (d_amb / "tmp" / "isdf_tensors_16.h5").write_bytes(b"")
    with pytest.raises(ValueError, match="GATE bse_restart_ambiguous"):
        _find_restart_file(str(amb_deck))
    with pytest.raises(ValueError, match="GATE downfold_bundle_ambiguous"):
        resolve_restart_file(str(d_amb))

    # Case D: downfold_run._isdf_fft_grid reads canonical zeta.h5 AND legacy zeta_q.h5
    from tests.unit.test_unit_rotate_wfn_hardening import _write_synthetic_bgw_wfn
    for fname, grid in (("zeta_q.h5", (4, 4, 4)), (ZETA_FILENAME, (6, 6, 6))):
        d_z = tmp_path / f"z_{fname}"
        (d_z / "tmp").mkdir(parents=True)
        rst = d_z / "tmp" / INTERACTIONS_FILENAME
        rst.write_bytes(b"")
        _write_synthetic_bgw_wfn(
            d_z / "tmp" / fname, nk=1, nbands=6, kgrid=(1, 1, 1),
            fft_grid=grid, metallic=False, seed=11,
        )
        assert _isdf_fft_grid(str(rst)) == grid

    # Case E: epsmat_export.open_export_source refuses missing zeta naming canonical tmp/zeta.h5
    d_eps = tmp_path / "eps_no_zeta"
    (d_eps / "tmp").mkdir(parents=True)
    b_eps = d_eps / "tmp" / INTERACTIONS_FILENAME
    b_eps.write_bytes(b"")
    cfg_eps = SimpleNamespace(
        source_restart=str(d_eps), zeta_file="", parent_input_file=str(d_eps / "lorrax.toml"),
    )
    with pytest.raises(ValueError, match=r"GATE epsmat_missing_zeta.*zeta\.h5"):
        open_export_source(cfg_eps, mesh, require_w0=True)


def test_gw_init_zeta_contract_reuses_legacy_and_writes_canonical(tmp_path, monkeypatch):
    """_resolve_zeta_fit_contract reuses valid legacy zeta_q.h5 and targets canonical zeta.h5 for writes."""
    from gw import gw_init
    from file_io.paths import ZETA_FILENAME

    mesh = _mesh_2x2()
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    leg_z = tmp_dir / "zeta_q.h5"
    leg_z.write_bytes(b"legacy")

    checked = []
    reuse_flags = {"val": True}
    monkeypatch.setattr(gw_init, "_check_zeta_h5_matches_basis", lambda p, *a, **k: checked.append(p))
    monkeypatch.setattr(gw_init, "_zeta_reuse_ok", lambda p, *a, **k: reuse_flags["val"])
    monkeypatch.setattr(gw_init, "_zeta_fit_provenance", lambda **k: '{"schema":2}')
    monkeypatch.setattr(gw_init, "assert_isdf_window_is_the_max", lambda *a, **k: None)
    monkeypatch.setattr(gw_init, "check_zeta_fit_windows", lambda *a, **k: None)

    wfn = SimpleNamespace(ecutwfc=20.0, ecutrho=80.0, ngkmax=32, energies=None, band_norms=None)
    sym = SimpleNamespace(q_irr_is_full_identity=True)
    meta = SimpleNamespace(
        n_rmu=8, nk_tot=4, nspinor=1, fft_grid=(4, 4, 4), b_id_4_user=6,
        b_id_4_chi_user=6, mu_basis=SimpleNamespace(lattice=(4, 4, 4)),
    )
    cent_file = tmp_path / "interp_points.dat"
    cent_file.write_text("# centroids\n0.0 0.0 0.0\n", encoding="utf-8")
    cfg = SimpleNamespace(
        bispinor=False,
        bispinor_gw="bare_transverse",
        zeta_nband=None,
        screening=SimpleNamespace(diagrams="w_rpa"),
        head=SimpleNamespace(bare_coulomb_cutoff=20.0, zeta_cutoff=20.0),
        memory=SimpleNamespace(band_chunk_size=4),
        paths=SimpleNamespace(centroids_file=str(cent_file), centroids_file_current=""),
    )
    band_slices = SimpleNamespace(
        b0=0, b1=2, b2=4, b3=6, b4=6, b4_chi=6, b4_sigma=6, b4_logical=6,
        full_range=(0, 6),
    )

    # 1. Legacy zeta_q.h5 valid -> reuses legacy zeta_q.h5!
    c1 = gw_init._resolve_zeta_fit_contract(
        wfn, sym, meta, np.zeros((8, 3), dtype=np.int32), mesh, cfg, band_slices, str(tmp_dir),
    )
    assert c1.reuse_charge is True
    assert os.path.basename(c1.zeta_h5_path) == "zeta_q.h5"
    assert os.path.basename(checked[-1]) == "zeta_q.h5"

    # 2. Legacy zeta_q.h5 stale (reuse=False) -> writes canonical zeta.h5!
    reuse_flags["val"] = False
    c2 = gw_init._resolve_zeta_fit_contract(
        wfn, sym, meta, np.zeros((8, 3), dtype=np.int32), mesh, cfg, band_slices, str(tmp_dir),
    )
    assert c2.reuse_charge is False
    assert os.path.basename(c2.zeta_h5_path) == ZETA_FILENAME


def test_v_bispinor_and_transverse_zeta_and_onebody_head_source(tmp_path):
    """read_photon_gamma, _vcoul_transverse_inputs, and qsgw_head.head_source prefer canonical 1.0 paths with legacy fallback."""
    from file_io.commit_state import set_commit_state
    from file_io.onebody import ONEBODY_FILENAME, ONEBODY_FORMAT_VERSION, ONEBODY_SCHEMA
    from file_io.paths import V_BISPINOR_FILENAME
    from file_io.restart_bundle import read_photon_gamma
    from file_io.slab_io import SlabIO
    from gw.gw_init_vcoul import _vcoul_transverse_inputs
    from gw.qsgw_head import head_source

    mesh = _mesh_2x2()

    # 1. read_photon_gamma: canonical v_bispinor.h5 vs legacy v_q_bispinor.h5
    for fname in ("v_q_bispinor.h5", V_BISPINOR_FILENAME):
        d = tmp_path / f"pg_{fname}"
        d.mkdir()
        p = d / fname
        g0_vec = np.array([[1.0 + 0.5j, -2.0 + 0.25j, 0.5 - 1.0j, 3.0 + 0.0j]], dtype=np.complex128)
        with SlabIO(str(p), mode="w", mesh=mesh) as io:
            io.create_dataset("photon_g0_vectors_0", shape=(1, 4), dtype=np.complex128)
            io.write_slab("photon_g0_vectors_0", jax.device_put(g0_vec, NamedSharding(mesh, P(None, "x"))))
        basis = SimpleNamespace(n_logical=4, n_canonical=4)
        (got,) = read_photon_gamma(str(d), mesh, (basis,))
        np.testing.assert_allclose(np.asarray(got), g0_vec, rtol=0, atol=1e-14)

    # 2. _vcoul_transverse_inputs: canonical zeta_mu{1,2,3}.h5 AND legacy zeta_q_mu{1,2,3}.h5
    cfg_bi = SimpleNamespace(bispinor=True)
    for pattern in ("zeta_q_mu{c}.h5", "zeta_mu{c}.h5"):
        d = tmp_path / f"zt_{pattern.replace('{c}', 'x')}"
        d.mkdir()
        for c in (1, 2, 3):
            (d / pattern.format(c=c)).write_bytes(b"")
        _, paths, ready = _vcoul_transverse_inputs(cfg_bi, str(d / "zeta.h5"), mesh=mesh)
        assert ready is True
        assert [os.path.basename(p) for p in paths] == [pattern.format(c=c) for c in (1, 2, 3)]

    # 3. qsgw_head.head_source prefers onebody.h5 (/dipole) over legacy dipole.h5
    d_ob = tmp_path / "head_ob"
    d_ob.mkdir()
    ob_p = d_ob / ONEBODY_FILENAME
    with h5py.File(ob_p, "w") as f:
        set_commit_state(f, True)
        f.attrs["onebody_format_version"] = np.int32(ONEBODY_FORMAT_VERSION)
        f.attrs["onebody_schema"] = ONEBODY_SCHEMA
        f.attrs["onebody_components"] = "dipole"
        gd = f.create_group("dipole")
        gd.attrs["format_version"] = np.int32(2)
        gd.create_dataset("dipole_cart", data=np.zeros((3, 1, 2, 2), dtype=np.complex128))
    cfg_h = SimpleNamespace(head=SimpleNamespace(dense_file=""), input_dir=str(d_ob))
    wfn_s = SimpleNamespace(kgrid=(1, 1, 1))
    meta_s = SimpleNamespace(b_id_0=0, b_id_4_chi_user=2, nk_tot=1)
    src = head_source(cfg_h, wfn=wfn_s, meta=meta_s, input_dir=str(d_ob), mesh=mesh)
    assert src.velocity_path == str(ob_p)

    # Without onebody.h5, falls back to legacy dipole.h5
    d_leg = tmp_path / "head_leg"
    d_leg.mkdir()
    (d_leg / "dipole.h5").write_bytes(b"")
    src_leg = head_source(cfg_h, wfn=wfn_s, meta=meta_s, input_dir=str(d_leg), mesh=mesh)
    assert src_leg.velocity_path == str(d_leg / "dipole.h5")
