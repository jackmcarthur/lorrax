"""Unit tests for unified single-pass ``onebody.h5`` and group-scoped ``SlabIO``.

Covers:
1. ``SlabIO(..., group=...)`` and ``io.scoped(...)`` roundtrip for slabs, small
   arrays, multi-slab reads, prefetching, group-root attr stamping before any
   dataset exists, strict failure on missing datasets, and legacy unscoped I/O.
2. ``file_io.onebody`` container helpers (``open_onebody_group``,
   ``detect_slab_group``, ``resolve_onebody_path``, ``probe_onebody_components``)
   distinguishing ``onebody.h5`` (``/kin_ion`` Group) from legacy standalone
   ``kin_ion.h5`` (``/kin_ion`` Dataset), ``dipole.h5``, ``parallel_transport.h5``,
   and ``static_gauge_hall.h5``, plus group-aware ``file_io/{dipole,kin_ion,
   parallel_transport,static_gauge_head}`` roundtrips.
3. End-to-end ``psp.get_onebody_mtxels.run_onebody_in_process`` on real DFT
   WFN + UPF fixtures (3D Na 3x3x3 V_loc+V_NL with 48 symmetries and 2D H 5x5x1
   SOC ``nspinor=2``), verifying:
   - ``WFN.h5`` is read strictly ONCE across ``kin_ion + dipole + parallel_transport``,
   - exact ``< 1e-12`` parity against standalone ``gw.kin_ion_io`` and
     ``psp.get_dipole_mtxels`` (including ``parallel_transport``),
   - ``nb_kin < nb_head`` (e.g. ``nb_kin=8, nb_head=13``) produces exact shapes
     and ``< 1e-12`` parity,
   - streamed k-tile path matches monolithic output to ``< 1e-12``,
   - defaulted PT failure rollback leaves ``/kin_ion`` and ``/dipole`` committed
     and readable while marking ``/parallel_transport`` incomplete,
   - ``psp.pseudos.load_pseudopotentials_agreed`` performs a single rank-0 read
     and ``psp.get_onebody_mtxels.build_parser`` handles all CLI flags cleanly.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import runtime  # bootstrap before h5py/numpy/jax
import h5py
import numpy as np
import pytest
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

_RUNTIME_BOOT = runtime
jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"
_FIXTURE_SOC = _REPO_ROOT / "tests" / "hsuite" / "fixture"


def _mesh_for(side: int) -> Mesh:
    """Return an emulated ``(side, side)`` CPU mesh, skipping if unavailable."""
    cpus = jax.devices("cpu")
    need = side * side
    if len(cpus) < need:
        pytest.skip(
            f"needs {need} host CPU devices "
            f"(XLA_FLAGS=--xla_force_host_platform_device_count={need})"
        )
    mesh = Mesh(np.array(cpus[:need]).reshape(side, side), ("x", "y"))
    if mesh.devices.flat[0].platform != "cpu":
        pytest.skip("CPU-only unit test")
    return mesh


def _put(mesh: Mesh, host: np.ndarray, spec: P):
    return jax.device_put(host, NamedSharding(mesh, spec))


@pytest.fixture(autouse=True)
def _deterministic_cpu_room(monkeypatch):
    """Keep CPU unit tests deterministic regardless of host container RSS pressure."""
    import common.gpu_utils as gpu_utils

    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda *_a, **_k: 64 * (1 << 30))
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _stage: 32 * (1 << 30))


def _write_lorrax_in(
    path: Path,
    *,
    wfn_path: Path,
    nval: int,
    ncond: int,
    nband: int,
    sys_dim: int = 3,
    extra: str = "",
) -> Path:
    text = (
        "[cohsex]\n"
        f"wfn_file = {wfn_path}\n"
        f"nval = {int(nval)}\n"
        f"ncond = {int(ncond)}\n"
        f"number_bands = {int(nband)}\n"
        f"sys_dim = {int(sys_dim)}\n"
        f"{extra}"
    )
    path.write_text(text, encoding="utf-8")
    return path


# ==========================================================================
# 1. SlabIO group scoping & io.scoped(...) roundtrip
# ==========================================================================

def _is_committed(path) -> bool:
    from file_io.commit_state import read_commit_state
    return read_commit_state(str(path)) == 1


def _cpu_mesh() -> Mesh:
    """Emulated 2x2 host CPU mesh (required by SlabIO's serial backend)."""
    return _mesh_for(2)


def _runtime_mesh() -> Mesh:
    """Initialize LORRAX runtime stack once on the emulated 2x2 CPU mesh.

    The CPU dev environment does not compile ``liblorrax_ffi_host.so`` (needed
    only for real MPI-rank FFI kconv/phdf5); bypassing the startup FFI check
    strictly in this test helper lets standalone ``kin_ion_io.main`` and
    ``get_dipole_mtxels.main`` execute unmodified on the serial SlabIO tier.
    """
    import runtime as rt_mod

    cpus = jax.devices("cpu")
    if len(cpus) < 4:
        pytest.skip("needs 4 host CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    with patch.object(rt_mod, "_enforce_required_ffi", lambda *a, **kw: None):
        rt = rt_mod.initialize_communicator_stack(platform="cpu")
    return rt.mesh


def test_slab_io_group_and_scoped_roundtrip(tmp_path):
    from file_io.slab_io import SlabIO

    mesh = _cpu_mesh()
    spec_3d = P(None, "x", "y")
    spec_4d = P(None, None, "x", "y")
    path = str(tmp_path / "scoped_2x2.h5")
    rng = np.random.default_rng(102)

    kin = rng.standard_normal((4, 6, 6)) + 1j * rng.standard_normal((4, 6, 6))
    dip = rng.standard_normal((3, 5, 6, 8)) + 1j * rng.standard_normal((3, 5, 6, 8))
    fq = rng.standard_normal((2, 4, 4)) + 1j * rng.standard_normal((2, 4, 4))
    energies = rng.standard_normal((5, 8))
    kpts = rng.standard_normal((4, 3))

    # Write multiple logical components through ONE SlabIO using .scoped(...)
    with SlabIO(path, mode="w", mesh=mesh) as io:
        assert io.group == ""

        kin_io = io.scoped("kin_ion")
        assert kin_io.group == "kin_ion"
        with kin_io:
            # Scoped __exit__ must NOT close or commit the parent handle.
            kin_io.create_dataset(
                "kin_ion", shape=kin.shape, dtype=np.complex128,
                attrs={"k_storage": "ibz"},
            )
            kin_io.write_slab("kin_ion", _put(mesh, kin, spec_3d), offset=(0, 0, 0))
            kin_io.write_attr("kpoints", kpts)
            kin_io.stamp_dataset_attrs("/", {"nb": np.int32(6), "nrk": np.int32(4)})

        assert not io._closed

        dip_io = io.scoped("dipole")
        dip_io.create_dataset("dipole_cart", shape=dip.shape, dtype=np.complex128)
        dip_io.write_slab("dipole_cart", _put(mesh, dip, spec_4d), offset=(0, 0, 0, 0))
        dip_io.write_attr("band_energies", energies)
        dip_io.stamp_dataset_attrs("/", {"format_version": np.int32(2)})

        # Nested scoping: dipole -> finite_q
        fq_io = dip_io.scoped("finite_q")
        assert fq_io.group == "dipole/finite_q"
        fq_io.create_dataset("rho_cvkq", shape=fq.shape, dtype=np.complex128)
        fq_io.write_slab("rho_cvkq", _put(mesh, fq, spec_3d), offset=(0, 0, 0))
        fq_io.stamp_dataset_attrs("/", {"n_q": np.int32(2)})

        # Group-root attrs stamped BEFORE any dataset is created inside group
        pt_io = io.scoped("parallel_transport")
        pt_io.stamp_dataset_attrs("/", {"complete": np.int32(0), "reason": "staged"})

        # File-root attrs
        io.stamp_dataset_attrs("/", {"onebody_format_version": np.int32(1)})

    assert _is_committed(path)
    with h5py.File(path, "r") as h5:
        assert int(h5.attrs["onebody_format_version"]) == 1
        assert isinstance(h5["kin_ion"], h5py.Group)
        assert isinstance(h5["kin_ion/kin_ion"], h5py.Dataset)
        assert h5["kin_ion/kin_ion"].attrs["k_storage"] == "ibz"
        assert int(h5["kin_ion"].attrs["nb"]) == 6
        assert int(h5["dipole"].attrs["format_version"]) == 2
        assert int(h5["dipole/finite_q"].attrs["n_q"]) == 2
        assert isinstance(h5["parallel_transport"], h5py.Group)
        assert int(h5["parallel_transport"].attrs["complete"]) == 0
        assert h5["parallel_transport"].attrs["reason"] == "staged"

    # Read back via SlabIO(..., group=...) AND via io.scoped(...)
    with SlabIO(path, mode="r", mesh=mesh, group="kin_ion") as r_kin:
        got_kin = np.asarray(r_kin.read_slab("kin_ion", offset=(0, 0, 0), shape=kin.shape, partition_spec=spec_3d))
        got_kpts = np.asarray(r_kin.read_small("kpoints"))
        np.testing.assert_allclose(got_kin, kin, rtol=0, atol=0)
        np.testing.assert_allclose(got_kpts, kpts, rtol=0, atol=0)

    with SlabIO(path, mode="r", mesh=mesh) as r_root:
        r_dip = r_root.scoped("dipole")
        got_dip = np.asarray(r_dip.read_slab(
            "dipole_cart", offset=(0, 0, 0, 0), shape=dip.shape, partition_spec=spec_4d
        ))
        got_en = np.asarray(r_dip.read_small("band_energies"))
        np.testing.assert_allclose(got_dip, dip, rtol=0, atol=0)
        np.testing.assert_allclose(got_en, energies, rtol=0, atol=0)

        # read_slabs + read_multi + open_prefetch on scoped proxy
        slabs = r_dip.read_slabs(
            "dipole_cart",
            shape=(3, 2, 6, 8),
            offsets=[(0, 0, 0, 0), (0, 2, 0, 0)],
            valid_shapes=[(3, 2, 6, 8), (3, 2, 6, 8)],
            partition_spec=spec_4d,
            window_axis=1,
        )
        slabs_np = np.asarray(slabs)
        assert slabs_np.shape == (3, 2, 2, 6, 8)
        np.testing.assert_allclose(slabs_np[:, 0], dip[:, 0:2], rtol=0, atol=0)
        np.testing.assert_allclose(slabs_np[:, 1], dip[:, 2:4], rtol=0, atol=0)

        multi = r_dip.read_multi(
            [
                {"name": "dipole_cart", "offset": (0, 1, 0, 0), "shape": (3, 2, 6, 8)},
                {"name": "dipole_cart", "offset": (0, 3, 0, 0), "shape": (3, 2, 6, 8)},
            ],
            partition_spec=spec_4d,
        )
        np.testing.assert_allclose(np.asarray(multi[0]), dip[:, 1:3], rtol=0, atol=0)
        np.testing.assert_allclose(np.asarray(multi[1]), dip[:, 3:5], rtol=0, atol=0)

        got_fq = np.asarray(r_dip.scoped("finite_q").read_slab(
            "rho_cvkq", offset=(0, 0, 0), shape=fq.shape, partition_spec=spec_3d,
        ))
        np.testing.assert_allclose(got_fq, fq, rtol=0, atol=0)

        pf = r_dip.open_prefetch("dipole_cart", partition_spec=spec_4d)
        try:
            tok = pf.submit(offset=(0, 0, 0, 0), shape=(3, 5, 6, 8))
            got_pf = np.asarray(pf.get(tok))
            np.testing.assert_allclose(got_pf, dip, rtol=0, atol=0)
        finally:
            pf.close()


def test_scoped_missing_dataset_attr_still_refuses_commit(tmp_path):
    """Existing strict commit guard must stay active for missing datasets in scoped groups."""
    from file_io.slab_io import SlabIO

    mesh = _cpu_mesh()
    path = str(tmp_path / "missing_ds.h5")
    with pytest.raises(RuntimeError, match="GATE io_global_commit:.*dipole/no_such_ds"):
        with SlabIO(path, mode="w", mesh=mesh) as io:
            dip = io.scoped("dipole")
            dip.write_attr("band_energies", np.zeros((2, 2), dtype=np.float64))
            dip.stamp_dataset_attrs("no_such_ds", {"must_fail": True})

    assert not _is_committed(path)


# ==========================================================================
# 2. file_io.onebody helpers & group-aware file_io/{dipole,kin_ion,pt,hall}
# ==========================================================================

@pytest.mark.parametrize("side", [1, 2])
def test_onebody_helpers_distinguish_container_from_legacy_files(tmp_path, side):
    from file_io.commit_state import set_commit_state
    from file_io.onebody import (
        ONEBODY_COMPONENTS,
        ONEBODY_FILENAME,
        ONEBODY_FORMAT_VERSION,
        ONEBODY_SCHEMA,
        detect_slab_group,
        open_onebody_group,
        probe_onebody_components,
        resolve_onebody_path,
    )

    mesh = _mesh_for(side)
    run_dir = tmp_path / f"run_{side}"
    run_dir.mkdir()

    # Build a canonical onebody.h5 with all 4 groups
    ob_path = run_dir / ONEBODY_FILENAME
    with h5py.File(ob_path, "w") as h5:
        h5.attrs["onebody_format_version"] = np.int32(ONEBODY_FORMAT_VERSION)
        h5.attrs["onebody_schema"] = ONEBODY_SCHEMA
        h5.attrs["onebody_components"] = ",".join(ONEBODY_COMPONENTS)
        h5.attrs["wfn_fingerprint"] = "fp_unit_test"

        g_kin = h5.create_group("kin_ion")
        g_kin.create_dataset("kin_ion", data=np.zeros((2, 4, 4), dtype=np.complex128))
        g_kin.attrs["nb"] = np.int32(4)

        g_dip = h5.create_group("dipole")
        g_dip.create_dataset("dipole_cart", data=np.zeros((3, 2, 4, 4), dtype=np.complex128))
        g_dip.create_dataset("band_energies", data=np.zeros((2, 4), dtype=np.float64))
        g_dip.attrs["format_version"] = np.int32(2)

        g_pt = h5.create_group("parallel_transport")
        g_pt.create_dataset("connection_cart", data=np.zeros((3, 2, 4, 4), dtype=np.complex128))
        g_pt.create_dataset("connection_complete", data=np.int32(1))
        g_pt.attrs["complete"] = np.int32(1)

        g_hall = h5.create_group("hall")
        g_hall.create_dataset("sigma_H_cart", data=np.zeros((3,), dtype=np.float64))
        g_hall.create_dataset("complete", data=np.int32(1))
        g_hall.attrs["schema_version"] = np.int32(1)

        set_commit_state(h5, True)

    # Build legacy standalone files (critically: kin_ion.h5 has /kin_ion as a DATASET!)
    legacy_kin = run_dir / "kin_ion.h5"
    with h5py.File(legacy_kin, "w") as h5:
        h5.create_dataset("kin_ion", data=np.zeros((2, 4, 4), dtype=np.complex128))
        set_commit_state(h5, True)

    legacy_dip = run_dir / "dipole.h5"
    with h5py.File(legacy_dip, "w") as h5:
        h5.create_dataset("dipole_cart", data=np.zeros((3, 2, 4, 4), dtype=np.complex128))
        h5.create_dataset("band_energies", data=np.zeros((2, 4), dtype=np.float64))
        h5.attrs["format_version"] = np.int32(2)
        set_commit_state(h5, True)

    legacy_pt = run_dir / "parallel_transport.h5"
    with h5py.File(legacy_pt, "w") as h5:
        h5.create_dataset("connection_cart", data=np.zeros((3, 2, 4, 4), dtype=np.complex128))
        h5.create_dataset("connection_complete", data=np.int32(1))
        set_commit_state(h5, True)

    legacy_hall = run_dir / "static_gauge_hall.h5"
    with h5py.File(legacy_hall, "w") as h5:
        h5.create_dataset("sigma_H_cart", data=np.zeros((3,), dtype=np.float64))
        h5.create_dataset("complete", data=np.int32(1))
        set_commit_state(h5, True)

    # open_onebody_group + detect_slab_group distinguish Group vs Dataset
    for comp, legacy in (
        ("kin_ion", legacy_kin),
        ("dipole", legacy_dip),
        ("parallel_transport", legacy_pt),
        ("hall", legacy_hall),
    ):
        with h5py.File(ob_path, "r") as h5:
            grp, gname = open_onebody_group(h5, comp)
            assert gname == comp
            assert isinstance(grp, h5py.Group) and grp.name == f"/{comp}"
        with h5py.File(legacy, "r") as h5:
            grp, gname = open_onebody_group(h5, comp)
            assert gname == ""
            assert grp.name == "/"
        assert detect_slab_group(ob_path, comp, mesh=mesh) == comp
        assert detect_slab_group(legacy, comp, mesh=mesh) == ""

    # probe_onebody_components reports all 4 present and complete
    probed = probe_onebody_components(ob_path, mesh=mesh)
    for comp in ONEBODY_COMPONENTS:
        assert probed[comp]["present"] is True
        assert probed[comp]["complete"] is True
        assert probed[comp]["committed"] is True
        assert probed[comp]["group"] == comp

    # resolve_onebody_path priority:
    # (1) explicit non-default path wins (detects group automatically)
    custom_kin = run_dir / "custom_kin_ion.h5"
    with h5py.File(custom_kin, "w") as h5:
        h5.create_dataset("kin_ion", data=np.zeros((2, 4, 4), dtype=np.complex128))
        set_commit_state(h5, True)

    p1, g1 = resolve_onebody_path(
        run_dir, str(custom_kin), component="kin_ion", legacy_name="kin_ion.h5", mesh=mesh,
    )
    assert Path(p1) == custom_kin and g1 == ""

    # Explicit default name with explicit=True also honors the explicit legacy file
    p1e, g1e = resolve_onebody_path(
        run_dir, str(legacy_kin), component="kin_ion", legacy_name="kin_ion.h5",
        mesh=mesh, explicit=True,
    )
    assert Path(p1e) == legacy_kin and g1e == ""

    # Default name without explicit=True upgrades to onebody.h5 when complete
    p1d, g1d = resolve_onebody_path(
        run_dir, str(legacy_kin), component="kin_ion", legacy_name="kin_ion.h5", mesh=mesh,
    )
    assert Path(p1d) == ob_path and g1d == "kin_ion"

    p1b, g1b = resolve_onebody_path(
        run_dir, str(ob_path), component="kin_ion", legacy_name="kin_ion.h5", mesh=mesh,
    )
    assert Path(p1b) == ob_path and g1b == "kin_ion"

    # (2) no explicit path -> onebody.h5 wins over legacy_name when complete
    p2, g2 = resolve_onebody_path(
        run_dir, None, component="dipole", legacy_name="dipole.h5", mesh=mesh,
    )
    assert Path(p2) == ob_path and g2 == "dipole"

    # (3) mark parallel_transport incomplete in onebody.h5 -> falls through to legacy!
    with h5py.File(ob_path, "a") as h5:
        h5["parallel_transport"].attrs["complete"] = np.int32(0)
        h5.attrs["onebody_components"] = "kin_ion,dipole,hall"
        set_commit_state(h5, True)
    # Bump mtime/size to also verify stat-cache invalidation on detect_slab_group
    st = os.stat(ob_path)
    os.utime(ob_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    probed_after = probe_onebody_components(ob_path, mesh=mesh)
    assert probed_after["parallel_transport"]["present"] is True
    assert probed_after["parallel_transport"]["complete"] is False
    assert probed_after["kin_ion"]["complete"] is True
    assert probed_after["dipole"]["complete"] is True

    p3, g3 = resolve_onebody_path(
        run_dir, None, component="parallel_transport",
        legacy_name="parallel_transport.h5", mesh=mesh,
    )
    assert Path(p3) == legacy_pt and g3 == ""

    # (4) neither exists -> returns fallback default path with group ""
    empty_dir = tmp_path / f"empty_{side}"
    empty_dir.mkdir()
    p4, g4 = resolve_onebody_path(
        empty_dir, None, component="kin_ion", legacy_name="kin_ion.h5", mesh=mesh,
    )
    assert Path(p4) == empty_dir / "kin_ion.h5" and g4 == ""


def test_group_aware_file_io_dipole_kin_ion_and_hall_roundtrip(tmp_path):
    from file_io.dipole import (
        authenticate_dipole_h5,
        delta_e_block,
        delta_e_sharded,
        read_band_energies,
        write_dipole,
    )
    from file_io.kin_ion import write_kin_ion
    from file_io.slab_io import SlabIO
    from file_io.static_gauge_head import (
        hall_operator_stamps,
        load_static_gauge_hall_artifact,
        write_static_gauge_hall_artifact,
    )
    from gw.qsgw_head import _static_gauge_hall_transaction_from_artifact

    mesh = _cpu_mesh()
    path = tmp_path / "onebody_manual_2.h5"
    rng = np.random.default_rng(79)

    nk_irr, nk_full, nb = 2, 4, 4
    kin = rng.standard_normal((nk_irr, nb, nb)) + 1j * rng.standard_normal((nk_irr, nb, nb))
    kin = 0.5 * (kin + np.swapaxes(kin.conj(), -1, -2))
    vel = rng.standard_normal((nk_full, 3, nb, nb)) + 1j * rng.standard_normal((nk_full, 3, nb, nb))
    vel = 0.5 * (vel + np.swapaxes(vel.conj(), -1, -2))
    energies = np.stack([np.linspace(-2.0, 3.0, nb) + 0.1 * k for k in range(nk_full)])
    irr = np.array([0, 0, 1, 1], dtype=np.int32)
    sidx = np.array([0, 1, 0, 1], dtype=np.int32)
    kpts_stored = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    kpts_full = np.array([
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.5, 0.0, 0.0],
    ], dtype=np.float64)
    kpts = (kpts_stored, kpts_full)

    from common.parallel_transport import wfn_fingerprint
    from wfn_loader import WfnLoader

    with WfnLoader(str(_FIXTURE_NA / "WFN.h5"), mesh=mesh) as wfn_ref:
        wfn_fp = wfn_fingerprint(wfn_ref)
        ham_fp = "sha256:" + "a" * 64
        op_stamps = hall_operator_stamps(
            skip_vnl=False, vnl_mode="analytic", kinetic_balance_lift="large_block",
        )
        hall_tx = _static_gauge_hall_transaction_from_artifact(
            sigma_H=np.array([0.1, -0.2, 0.3], dtype=np.float64),
            hamiltonian_config_operator_fingerprint=ham_fp,
            wfn_fingerprint=wfn_fp,
            band_start=0,
            band_stop=nb,
            nk_tot=nk_full,
            operator_stamps=op_stamps,
            mesh=mesh,
        )

        with SlabIO(str(path), mode="w", mesh=mesh) as io:
            write_kin_ion(
                path,
                _put(mesh, kin, P(None, "x", "y")),
                mesh=mesh,
                nb=nb,
                star=(irr, sidx, 2),
                kpoints=kpts,
                attrs={"wfn_fingerprint": "fp_test", "nb": nb},
                io=io,
                group="kin_ion",
            )
            write_dipole(
                path,
                _put(mesh, vel, P(None, None, "x", "y")),
                energies,
                mesh=mesh,
                attrs={
                    "basis": "dft",
                    "prov_wfn_sha256": "fp_test",
                    "prov_skip_vnl": False,
                    "prov_vnl_mode": "analytic",
                    "prov_bispinor": False,
                },
                io=io,
                group="dipole",
            )
            write_static_gauge_hall_artifact(
                path,
                hall_tx,
                mesh_xy=mesh,
                operator_stamps=op_stamps,
                io=io,
                group="hall",
            )
            io.stamp_dataset_attrs("/", {
                "onebody_format_version": np.int32(1),
                "onebody_schema": "lorrax.onebody/v1",
                "onebody_components": "kin_ion,dipole,hall",
            })

        # Authenticate & read dipole group transparently from onebody.h5
        auth = authenticate_dipole_h5(path, mesh=mesh)
        assert auth["group"] == "dipole"
        assert auth["shape"] == (3, nk_full, nb, nb)
        assert auth["basis"] == "dft"
        assert auth["wfn_sha256"] == "fp_test"
        assert auth["skip_vnl"] is False
        assert auth["vnl_mode"] == "analytic"

        np.testing.assert_allclose(read_band_energies(path), energies, rtol=0, atol=0)
        with h5py.File(path, "r") as h5:
            de_blk = delta_e_block(h5, row_slice=(1, 3), col_slice=(0, 2))
            np.testing.assert_allclose(
                de_blk, energies[:, 1:3, None] - energies[:, None, 0:2], rtol=0, atol=0,
            )
        de_sh = np.asarray(delta_e_sharded(path, mesh=mesh))
        np.testing.assert_allclose(de_sh, energies[:, :, None] - energies[:, None, :], rtol=0, atol=0)

        # Load hall artifact both with explicit group="hall" and auto-detected group=""
        for g_arg in ("hall", ""):
            loaded_hall = load_static_gauge_hall_artifact(
                path,
                mesh_xy=mesh,
                wfn=wfn_ref,
                expected_band_start=0,
                expected_band_stop=nb,
                expected_nk_tot=nk_full,
                expected_operator=op_stamps,
                group=g_arg,
            )
            np.testing.assert_allclose(loaded_hall.sigma_H, hall_tx.sigma_H, rtol=0, atol=0)
            assert loaded_hall.wfn_fingerprint == wfn_fp
            assert loaded_hall.hamiltonian_config_operator_fingerprint == ham_fp


# ==========================================================================
# 3. Shared UPF loader (load_pseudopotentials_agreed)
# ==========================================================================

def test_load_pseudopotentials_agreed_reads_once_on_rank0():
    from psp import pseudos as psp_pseudos

    mesh = _mesh_for(2) if len(jax.devices("cpu")) >= 4 else _mesh_for(1)
    calls = []
    real_load = psp_pseudos.load_pseudopotentials

    def spy_load(d):
        calls.append(str(d))
        return real_load(d)

    with patch.object(psp_pseudos, "load_pseudopotentials", side_effect=spy_load):
        pps, used_dir = psp_pseudos.load_pseudopotentials_agreed(str(_FIXTURE_NA), mesh=mesh)
    assert "Na" in pps
    assert Path(used_dir) == _FIXTURE_NA
    assert len(calls) == 1


# ==========================================================================
# 4. End-to-end run_onebody_in_process parity, single WFN read & rollback
# ==========================================================================

def _run_standalone_kin_ion(
    work_dir: Path, *, input_file: Path, pseudo_dir: Path, out_path: Path,
) -> None:
    from gw import kin_ion_io

    kin_ion_io.main([
        "-i", str(input_file),
        "-o", str(out_path),
        "--pseudo-dir", str(pseudo_dir),
        "--report-file", str(work_dir / "kin_ion.out"),
    ])


def _run_standalone_dipole(
    work_dir: Path,
    *,
    input_file: Path,
    pseudo_dir: Path,
    out_path: Path,
    pt_out: Path | None = None,
    pt_bands: int | None = None,
) -> None:
    from psp import get_dipole_mtxels

    argv = [
        "-i", str(input_file),
        "-o", str(out_path),
        "--pseudo-dir", str(pseudo_dir),
        "--report-file", str(work_dir / "dipole.out"),
    ]
    if pt_out is not None:
        argv += ["--parallel-transport-out", str(pt_out)]
        if pt_bands is not None:
            argv += ["--parallel-transport-bands", str(int(pt_bands))]
    else:
        argv += ["--no-parallel-transport"]
    get_dipole_mtxels.main(argv)


def test_onebody_end_to_end_single_wfn_read_and_exact_parity_with_standalone(tmp_path):
    """End-to-end parity on Na 3x3x3 (48 symmetries, V_loc + V_NL + PT):

    - ``nb_kin == nb_head == 10`` (fused separable VNL+velocity fast path),
    - ``WfnLoader.load`` called STRICTLY ONCE across ``kin_ion + dipole + parallel_transport``,
    - ``< 1e-12`` parity against standalone ``gw.kin_ion_io`` and ``psp.get_dipole_mtxels``!
    """
    from file_io.dipole import authenticate_dipole_h5, read_band_energies, velocity_stamp
    from file_io.onebody import probe_onebody_components
    from file_io.parallel_transport import (
        CONNECTION_CART_DATASET,
        CONNECTION_REDUCED_DATASET,
        SINGULAR_VALUES_DATASET,
        VELOCITY_DFT_DATASET,
        VELOCITY_KINETIC_DATASET,
        load_full_bz_links,
        load_link_singular_values,
        load_parallel_transport_tensor,
        validate_parallel_transport_artifact,
    )
    from psp.get_onebody_mtxels import run_onebody_in_process
    from wfn_loader import WfnLoader

    # Prepare active mesh via RUNTIME so standalone drivers and onebody share the exact mesh
    mesh = _runtime_mesh()

    wfn_path = _FIXTURE_NA / "WFN.h5"
    # Clean multiplet cut: 5 occupied + 5 conduction = 10 bands (gap = 0.0486 Ry!)
    inp = _write_lorrax_in(
        tmp_path / "lorrax.in",
        wfn_path=wfn_path,
        nval=5,
        ncond=5,
        nband=10,
        sys_dim=3,
    )

    # 1. Run standalone kin_ion_io & get_dipole_mtxels (+ PT with same 10 bands)
    st_dir = tmp_path / "standalone"
    st_dir.mkdir()
    st_kin = st_dir / "kin_ion.h5"
    st_dip = st_dir / "dipole.h5"
    st_pt = st_dir / "parallel_transport.h5"
    _run_standalone_kin_ion(st_dir, input_file=inp, pseudo_dir=_FIXTURE_NA, out_path=st_kin)
    _run_standalone_dipole(
        st_dir, input_file=inp, pseudo_dir=_FIXTURE_NA, out_path=st_dip,
        pt_out=st_pt, pt_bands=10,
    )

    # 2. Run unified single-pass onebody.h5 builder while counting WfnLoader.load calls!
    ob_path = tmp_path / "onebody.h5"
    wfn_loads = []
    real_wfn_load = WfnLoader.load

    def spy_wfn_load(self, *args, **kwargs):
        wfn_loads.append((args, dict(kwargs)))
        return real_wfn_load(self, *args, **kwargs)

    with patch.object(WfnLoader, "load", spy_wfn_load):
        receipt = run_onebody_in_process(
            input_file=str(inp),
            out_path=str(ob_path),
            mesh=mesh,
            components=("kin_ion", "dipole", "parallel_transport"),
            pt_bands=10,
            pseudo_dir=str(_FIXTURE_NA),
        )

    # CRITICAL CONTRACT: WFN.h5 wavefunctions read ONLY ONCE across all 3 components!
    assert len(wfn_loads) == 1, f"Expected 1 WfnLoader.load call, got {len(wfn_loads)}: {wfn_loads}"
    assert set(receipt.components_written) == {"kin_ion", "dipole", "parallel_transport"}
    assert receipt.nb_kin == 10
    assert receipt.nb_head == 10
    assert receipt.nb_pt == 10
    assert receipt.pt_dropped_reason is None

    # Verify container metadata & readers
    probed = probe_onebody_components(ob_path, mesh=mesh)
    assert probed["kin_ion"]["complete"] is True
    assert probed["dipole"]["complete"] is True
    assert probed["parallel_transport"]["complete"] is True
    assert probed["hall"]["present"] is False

    auth = authenticate_dipole_h5(ob_path, mesh=mesh)
    assert auth["group"] == "dipole"
    assert auth["shape"] == (3, 4, 10, 10)
    assert auth["nk"] == 27
    assert auth["nrk"] == 4
    assert auth["k_storage"] == "ibz"

    # Verify exact < 1e-12 parity on every dataset!
    with h5py.File(ob_path, "r") as ob, \
            h5py.File(st_kin, "r") as fk, \
            h5py.File(st_dip, "r") as fd, \
            h5py.File(st_pt, "r") as fp:
        np.testing.assert_allclose(
            ob["kin_ion/kin_ion"][:], fk["kin_ion"][:], rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            ob["dipole/dipole_cart"][:], fd["dipole_cart"][:], rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            ob["dipole/band_energies"][:], fd["band_energies"][:], rtol=0, atol=1e-14,
        )
        en_full_ob = read_band_energies(ob_path)
        en_full_st = read_band_energies(st_dip)
        assert en_full_ob.shape == (27, 10)
        np.testing.assert_allclose(en_full_ob, en_full_st, rtol=0, atol=1e-14)
        # Compact PT layout: unused berry_connection_* omitted by default,
        # velocity_dft_cart delegated to /dipole/dipole_cart (no duplicate slab),
        # and velocity_kinetic_cart stored on the IBZ star wedge (nrk=4 < nk=27).
        assert CONNECTION_CART_DATASET not in ob["parallel_transport"]
        assert CONNECTION_REDUCED_DATASET not in ob["parallel_transport"]
        assert VELOCITY_DFT_DATASET not in ob["parallel_transport"]
        assert int(ob["parallel_transport/velocity_dft_from_dipole"][()]) == 1
        assert int(ob["parallel_transport/pt_k_storage_ibz"][()]) == 1
        assert ob[f"parallel_transport/{VELOCITY_KINETIC_DATASET}"].shape == (3, 4, 10, 10)
        np.testing.assert_allclose(
            ob[f"parallel_transport/{SINGULAR_VALUES_DATASET}"][:],
            fp[SINGULAR_VALUES_DATASET][:], rtol=0, atol=1e-12,
        )
        fp_v_dft = np.asarray(fp[VELOCITY_DFT_DATASET][:])
        fp_v_kin = np.asarray(fp[VELOCITY_KINETIC_DATASET][:])

    # Group-aware dipole velocity_stamp + PT validator & loaders work directly on onebody.h5
    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        v_label, v_basis, v_en = velocity_stamp(ob_path, wfn=wfn, wfn_path=wfn_path)
        assert "V_NL" in v_label
        assert v_basis == "dft"
        assert v_en.shape == (27, 10)

        val = validate_parallel_transport_artifact(
            ob_path,
            mesh=mesh,
            kgrid=wfn.kgrid,
            bvec_cart=np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat),
            nbands=10,
            atol=5.0e-4,
            rtol=5.0e-3,
            group="parallel_transport",
        )
        assert "passed" in val and np.isfinite(float(val["max_abs"]))
        from file_io.slab_io import SlabIO

        with SlabIO(str(ob_path), mode="r", mesh=mesh) as pt_io:
            v_dft_ob = np.asarray(load_parallel_transport_tensor(
                pt_io, VELOCITY_DFT_DATASET, mesh=mesh, nk=27, nb_storage=10,
                nb_logical=10, group="parallel_transport",
            ))
            assert v_dft_ob.shape == (3, 27, 10, 10)
            np.testing.assert_allclose(v_dft_ob, fp_v_dft, rtol=0, atol=1e-12)
            v_kin_ob = np.asarray(load_parallel_transport_tensor(
                pt_io, VELOCITY_KINETIC_DATASET, mesh=mesh, nk=27, nb_storage=10,
                nb_logical=10, group="parallel_transport",
            ))
            assert v_kin_ob.shape == (3, 27, 10, 10)
            np.testing.assert_allclose(v_kin_ob, fp_v_kin, rtol=0, atol=1e-12)
            sv = load_link_singular_values(
                pt_io, nb_logical=10, group="parallel_transport",
            )
            assert sv.shape[-1] == 10
            links = np.asarray(load_full_bz_links(
                pt_io, mesh=mesh, nk=27, nb_storage=12, nb_logical=10,
                group="parallel_transport",
            ))
            assert links.shape[-2:] == (12, 12)


def test_onebody_nb_kin_less_than_nb_head_exact_shapes_and_parity(tmp_path):
    """Verify ``nb_kin < nb_head`` (``nb_kin=8, nb_head=13``) slices psi on device,
    runs V_loc FFTs only on ``[0, 8)``, reads WFN once, and matches standalone to ``< 1e-12``!
    """
    from psp.get_onebody_mtxels import run_onebody_in_process
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()
    wfn_path = _FIXTURE_NA / "WFN.h5"

    # nb_kin = nval + ncond = 5 + 3 = 8; nb_head = nband = 13 (both clean multiplet cuts!)
    inp = _write_lorrax_in(
        tmp_path / "lorrax_split.in",
        wfn_path=wfn_path,
        nval=5,
        ncond=3,
        nband=13,
        sys_dim=3,
    )

    st_dir = tmp_path / "standalone_split"
    st_dir.mkdir()
    st_kin = st_dir / "kin_ion.h5"
    st_dip = st_dir / "dipole.h5"
    _run_standalone_kin_ion(st_dir, input_file=inp, pseudo_dir=_FIXTURE_NA, out_path=st_kin)
    _run_standalone_dipole(st_dir, input_file=inp, pseudo_dir=_FIXTURE_NA, out_path=st_dip, pt_out=None)

    ob_path = tmp_path / "onebody_split.h5"
    wfn_loads = []
    real_wfn_load = WfnLoader.load

    def spy_wfn_load(self, *args, **kwargs):
        wfn_loads.append((args, dict(kwargs)))
        return real_wfn_load(self, *args, **kwargs)

    with patch.object(WfnLoader, "load", spy_wfn_load):
        receipt = run_onebody_in_process(
            input_file=str(inp),
            out_path=str(ob_path),
            mesh=mesh,
            components=("kin_ion", "dipole"),
            pseudo_dir=str(_FIXTURE_NA),
        )

    assert len(wfn_loads) == 1
    assert receipt.nb_kin == 8
    assert receipt.nb_head == 13
    assert receipt.components_written == ("kin_ion", "dipole")

    with h5py.File(ob_path, "r") as ob, \
            h5py.File(st_kin, "r") as fk, \
            h5py.File(st_dip, "r") as fd:
        assert ob["kin_ion/kin_ion"].shape == (4, 8, 8)
        assert ob["dipole/dipole_cart"].shape == (3, 4, 13, 13)
        assert str(ob["dipole/dipole_cart"].attrs["k_storage"]) == "ibz"
        assert int(ob["dipole"].attrs["nk"]) == 27
        assert int(ob["dipole"].attrs["nrk"]) == 4
        assert ob["dipole/band_energies"].shape == (4, 13)
        np.testing.assert_allclose(
            ob["kin_ion/kin_ion"][:], fk["kin_ion"][:], rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            ob["dipole/dipole_cart"][:], fd["dipole_cart"][:], rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            ob["dipole/band_energies"][:], fd["band_energies"][:], rtol=0, atol=1e-14,
        )


def test_onebody_streamed_path_matches_monolithic_parity(tmp_path, monkeypatch):
    """Forcing k-tiled streaming must produce bit-equivalent (< 1e-12) onebody.h5."""
    from psp import get_onebody_mtxels as gom

    mesh = _runtime_mesh()
    wfn_path = _FIXTURE_NA / "WFN.h5"
    inp = _write_lorrax_in(
        tmp_path / "lorrax_stream.in",
        wfn_path=wfn_path,
        nval=5,
        ncond=3,
        nband=8,
        sys_dim=3,
    )

    mono_path = tmp_path / "onebody_mono.h5"
    stream_path = tmp_path / "onebody_stream.h5"

    r_mono = gom.run_onebody_in_process(
        input_file=str(inp),
        out_path=str(mono_path),
        mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8,
        pseudo_dir=str(_FIXTURE_NA),
    )
    assert r_mono.streamed is False

    monkeypatch.setattr(gom, "_should_stream_onebody", lambda *a, **kw: True)
    monkeypatch.setattr(gom, "_onebody_k_tile", lambda *a, **kw: 2)
    r_stream = gom.run_onebody_in_process(
        input_file=str(inp),
        out_path=str(stream_path),
        mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8,
        pseudo_dir=str(_FIXTURE_NA),
    )
    assert r_stream.streamed is True
    assert r_stream.k_tile == 2

    from file_io.parallel_transport import (
        LINKS_DATASET,
        SINGULAR_VALUES_DATASET,
        VELOCITY_KINETIC_DATASET,
    )

    with h5py.File(mono_path, "r") as fm, h5py.File(stream_path, "r") as fs:
        np.testing.assert_allclose(
            fs["kin_ion/kin_ion"][:], fm["kin_ion/kin_ion"][:], rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            fs["dipole/dipole_cart"][:], fm["dipole/dipole_cart"][:], rtol=0, atol=1e-12,
        )
        for ds in (LINKS_DATASET, VELOCITY_KINETIC_DATASET, SINGULAR_VALUES_DATASET):
            np.testing.assert_allclose(
                fs[f"parallel_transport/{ds}"][:],
                fm[f"parallel_transport/{ds}"][:],
                rtol=0, atol=1e-12,
            )


def test_onebody_soc_nspinor2_and_hall_single_wfn_read(tmp_path):
    """Verify SOC ``nspinor=2`` fixture (2D 5x5x1 H) with ``kin_ion + dipole + hall``
    reads WFN strictly ONCE and matches standalone ``kin_ion`` and ``dipole`` to ``< 1e-12``.
    """
    from file_io.static_gauge_head import load_static_gauge_hall_artifact
    from psp.get_onebody_mtxels import run_onebody_in_process
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()
    wfn_path = _FIXTURE_SOC / "WFN.h5"
    inp = _write_lorrax_in(
        tmp_path / "lorrax_soc.in",
        wfn_path=wfn_path,
        nval=3,
        ncond=3,
        nband=6,
        sys_dim=2,
        extra="bispinor = true\n",
    )

    st_dir = tmp_path / "standalone_soc"
    st_dir.mkdir()
    st_kin = st_dir / "kin_ion.h5"
    st_dip = st_dir / "dipole.h5"
    _run_standalone_kin_ion(st_dir, input_file=inp, pseudo_dir=_FIXTURE_SOC, out_path=st_kin)
    _run_standalone_dipole(st_dir, input_file=inp, pseudo_dir=_FIXTURE_SOC, out_path=st_dip, pt_out=None)

    ob_path = tmp_path / "onebody_soc.h5"
    wfn_loads = []
    real_wfn_load = WfnLoader.load

    def spy_wfn_load(self, *args, **kwargs):
        wfn_loads.append((args, dict(kwargs)))
        return real_wfn_load(self, *args, **kwargs)

    with patch.object(WfnLoader, "load", spy_wfn_load):
        receipt = run_onebody_in_process(
            input_file=str(inp),
            out_path=str(ob_path),
            mesh=mesh,
            components=("kin_ion", "dipole"),
            with_hall=True,
            pseudo_dir=str(_FIXTURE_SOC),
        )

    assert len(wfn_loads) == 1
    assert set(receipt.components_written) == {"kin_ion", "dipole", "hall"}
    assert receipt.sigma_H is not None and len(receipt.sigma_H) == 3

    from common.four_current_model import resolve_four_current_representation
    from file_io.static_gauge_head import hall_operator_stamps

    fc_rep = resolve_four_current_representation(True, None)
    with WfnLoader(str(wfn_path), mesh=mesh) as wfn_soc:
        hall_loaded = load_static_gauge_hall_artifact(
            ob_path,
            mesh_xy=mesh,
            wfn=wfn_soc,
            expected_band_start=0,
            expected_band_stop=6,
            expected_nk_tot=25,
            expected_operator=hall_operator_stamps(
                skip_vnl=False,
                vnl_mode="analytic",
                kinetic_balance_lift=fc_rep.current_lift,
            ),
            group="hall",
        )
    np.testing.assert_allclose(hall_loaded.sigma_H, receipt.sigma_H, rtol=0, atol=1e-14)

    with h5py.File(ob_path, "r") as ob, \
            h5py.File(st_kin, "r") as fk, \
            h5py.File(st_dip, "r") as fd:
        np.testing.assert_allclose(
            ob["kin_ion/kin_ion"][:], fk["kin_ion"][:], rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            ob["dipole/dipole_cart"][:], fd["dipole_cart"][:], rtol=0, atol=1e-12,
        )


def test_onebody_defaulted_pt_failure_rolls_back_leaving_kin_and_dipole_intact(tmp_path, monkeypatch):
    """When PT is defaulted (not explicit) and Phase-2 PT raises ``ValueError``,
    ``/parallel_transport`` is marked ``complete=0`` and removed from ``onebody_components``,
    root commit state is restored, and ``/kin_ion`` + ``/dipole`` remain intact and readable.
    When PT IS explicit, the ``ValueError`` propagates!
    """
    from file_io.dipole import authenticate_dipole_h5, read_band_energies
    from file_io.onebody import probe_onebody_components
    from psp import get_onebody_mtxels as gom

    mesh = _runtime_mesh()
    wfn_path = _FIXTURE_NA / "WFN.h5"
    inp = _write_lorrax_in(
        tmp_path / "lorrax_rb.in",
        wfn_path=wfn_path,
        nval=5,
        ncond=3,
        nband=8,
        sys_dim=3,
    )

    # First produce a clean reference without PT
    ref_path = tmp_path / "onebody_ref.h5"
    gom.run_onebody_in_process(
        input_file=str(inp),
        out_path=str(ref_path),
        mesh=mesh,
        components=("kin_ion", "dipole"),
        pseudo_dir=str(_FIXTURE_NA),
    )

    # Ensure lazy deps are loaded before patching complete_parallel_transport
    gom._load_deps()

    def _boom(*args, **kwargs):
        raise ValueError("PT-CONNECTION-ZERO: injected unit-test PT failure")

    monkeypatch.setattr(gom, "complete_parallel_transport", _boom)

    # Case A: Defaulted PT (components=None) -> rolls back PT cleanly!
    rb_path = tmp_path / "onebody_rollback.h5"
    receipt = gom.run_onebody_in_process(
        input_file=str(inp),
        out_path=str(rb_path),
        mesh=mesh,
        components=None,
        pt_bands=8,
        pseudo_dir=str(_FIXTURE_NA),
    )
    assert receipt.pt_dropped_reason is not None
    assert "PT-CONNECTION-ZERO" in receipt.pt_dropped_reason
    assert receipt.components_written == ("kin_ion", "dipole")
    assert receipt.nb_pt == 0

    assert _is_committed(rb_path)
    with h5py.File(rb_path, "r") as h5, h5py.File(ref_path, "r") as href:
        assert h5.attrs["onebody_components"] == "kin_ion,dipole"
        assert int(h5["parallel_transport"].attrs["complete"]) == 0
        np.testing.assert_allclose(
            h5["kin_ion/kin_ion"][:], href["kin_ion/kin_ion"][:], rtol=0, atol=1e-12,
        )
        np.testing.assert_allclose(
            h5["dipole/dipole_cart"][:], href["dipole/dipole_cart"][:], rtol=0, atol=1e-12,
        )

    probed = probe_onebody_components(rb_path, mesh=mesh)
    assert probed["kin_ion"]["complete"] is True
    assert probed["dipole"]["complete"] is True
    assert probed["parallel_transport"]["present"] is True
    assert probed["parallel_transport"]["complete"] is False

    # Dipole consumers still authenticate and read band energies from rolled-back onebody.h5
    auth = authenticate_dipole_h5(rb_path, mesh=mesh)
    assert auth["group"] == "dipole"
    assert read_band_energies(rb_path).shape == (27, 8)

    # Case B: Explicit PT -> ValueError propagates!
    with pytest.raises(ValueError, match="PT-CONNECTION-ZERO"):
        gom.run_onebody_in_process(
            input_file=str(inp),
            out_path=str(tmp_path / "onebody_explicit_fail.h5"),
            mesh=mesh,
            components=("kin_ion", "dipole", "parallel_transport"),
            pt_bands=8,
            pseudo_dir=str(_FIXTURE_NA),
        )


def test_onebody_cli_parser_defaults_and_flags():
    from psp.get_onebody_mtxels import build_parser

    p = build_parser()
    ns = p.parse_args(["-i", "lorrax.in"])
    assert ns.input == "lorrax.in"
    assert ns.output is None  # resolved in main() to <input_dir>/onebody.h5
    assert ns.components == "kin_ion,dipole,parallel_transport"
    assert ns.with_hall is False
    assert ns.skip_vnl is False
    assert ns.pseudo_dir is None
    assert ns.report_file is None  # resolved in main() to <input_dir>/onebody.out

    ns2 = p.parse_args([
        "-i", "custom.in",
        "-o", "out.h5",
        "--components", "kin_ion,dipole",
        "--with-hall",
        "--skip-vnl",
        "--pseudo-dir", "/tmp/upfs",
        "--report-file", "custom.out",
    ])
    assert ns2.input == "custom.in"
    assert ns2.output == "out.h5"
    assert ns2.components == "kin_ion,dipole"
    assert ns2.with_hall is True
    assert ns2.skip_vnl is True
    assert ns2.pseudo_dir == "/tmp/upfs"
    assert ns2.report_file == "custom.out"


def test_onebody_cli_main_produces_report_and_artifact(tmp_path):
    """End-to-end standalone CLI ``psp.get_onebody_mtxels.main`` test."""
    from file_io.onebody import probe_onebody_components
    from psp import get_onebody_mtxels as gom

    mesh = _runtime_mesh()
    wfn_path = _FIXTURE_NA / "WFN.h5"
    inp = _write_lorrax_in(
        tmp_path / "lorrax_cli.in",
        wfn_path=wfn_path,
        nval=5,
        ncond=3,
        nband=8,
        sys_dim=3,
    )
    out_h5 = tmp_path / "onebody_cli.h5"
    rep_out = tmp_path / "onebody_cli.out"
    rc = gom.main([
        "-i", str(inp),
        "-o", str(out_h5),
        "--components", "kin_ion,dipole",
        "--pseudo-dir", str(_FIXTURE_NA),
        "--report-file", str(rep_out),
    ])
    assert rc == 0
    assert out_h5.is_file()
    assert rep_out.is_file()
    rep_text = rep_out.read_text(encoding="utf-8")
    assert "LORRAX" in rep_text and "COMPLETED" in rep_text
    probed = probe_onebody_components(out_h5, mesh=mesh)
    assert probed["kin_ion"]["complete"] is True
    assert probed["dipole"]["complete"] is True
    assert probed["parallel_transport"]["present"] is False
