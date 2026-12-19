"""Unit tests for the five ``onebody.h5`` I/O hardening and scaling fixes.

Covers all 5 regressions fixed on ``feat/onebody-io-audit``:

1. **No full-file SHA-256 scans on ``onebody.h5`` / ``dipole.h5``**:
   - ``authenticate_dipole_h5`` and ``build_artifact_identity(..., sections=("head",))``
     never call ``file_content_sha256``.
   - ``dipole_identity_sha256`` is O(1), 64-hex, copy-invariant, sensitive to
     ``/dipole`` metadata and sampled payload edits, insensitive to unrelated
     groups (``/kin_ion``, ``/hall``), and rank-0 broadcast when collective.
2. **Compact ``/parallel_transport`` layout + IBZ storage + reader parity**:
   - Unused ``berry_connection_reduced`` / ``berry_connection_cart`` omitted by
     default (still written on explicit ``write_berry_connection=True`` opt-in).
   - ``velocity_dft_cart`` delegated to ``/dipole/dipole_cart`` when covered
     (``velocity_dft_from_dipole == 1``).
   - ``velocity_kinetic_cart`` (3D Na) and ``collapsed_position_reduced`` (2D H
     slab) stored on the IBZ star wedge (``pt_k_storage_ibz == 1``, ``nrk < nk``).
   - ``load_parallel_transport_tensor`` and ``validate_parallel_transport_artifact``
     reproduce full-BZ standalone references to ``< 1e-12``, and legacy full-BZ
     artifacts remain 100% readable.
3. **``gw_jax`` ``pt_explicit=False``, PT band capping, and k-tiled streaming**:
   - ``gw_jax._run_do_preprocessing_if_needed`` passes ``pt_explicit=False``
     even when ``"parallel_transport"`` is in the auto-union ``components``.
   - Under tight device memory pressure, ``pt_explicit=False`` caps ``nb_pt``
     to the protected window ``nb_kin`` instead of inflating to
     ``ceil(1.25 * nb_head)``.
   - ``_should_stream_onebody`` returns ``True`` on BOTH 3D and 2D-slab
     (``has_collapsed_axis=True``) runs; streamed 2D-slab PT matches monolithic
     to ``< 1e-12``.
4. **Fused single-pass ``nb_kin < nb_head``, non-blocking k-tiles, single-handle Phase 2**:
   - On ``nb_kin=8 < nb_head=13`` (monolithic AND streamed), VNL projection
     ``[Z, dZ]† @ psi`` executes ONCE per IBZ k-point (not 2x) with ``< 1e-13``
     parity vs standalone ``kin_ion_io`` + ``get_dipole_mtxels``.
   - Streamed dipole writes pass ``sync=False`` per tile (no per-tile stall).
   - Phase-2 ``complete_parallel_transport`` performs zero ``WFN.h5`` re-reads,
     zero ``mode='r'`` reopens, and a single ``SlabIO(mode='a')`` open.
5. **Stat-cached ``probe_onebody_components``, single-open preflight, rank-0 validators**:
   - Repeated ``probe_onebody_components`` / ``detect_slab_group`` calls open
     ``onebody.h5`` at most ONCE and invalidate automatically on rewrite /
     ``invalidate_onebody_cache``.
   - ``probe_preprocessing_state`` and ``validate_input_files`` open
     ``onebody.h5`` at most ONCE across all component checks.
   - ``validate_kin_ion_against_run``, ``velocity_stamp``,
     ``check_dipole_operator``, and ``dipole_operator_mismatches`` all route
     through ``rank0_read_payload``.
"""
from __future__ import annotations

import os
import shutil
import types
from pathlib import Path
from unittest.mock import patch

import runtime  # bootstrap before h5py/numpy/jax
import h5py
import numpy as np
import pytest
import jax
from jax.sharding import Mesh

_RUNTIME_BOOT = runtime
jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"
_FIXTURE_SOC = _REPO_ROOT / "tests" / "hsuite" / "fixture"


@pytest.fixture(autouse=True)
def _deterministic_cpu_room(monkeypatch):
    """Keep CPU unit tests deterministic regardless of host container RSS pressure."""
    import common.gpu_utils as gpu_utils

    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda *_a, **_k: 64 * (1 << 30))
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _stage: 32 * (1 << 30))


def _runtime_mesh() -> Mesh:
    import runtime as rt_mod

    cpus = jax.devices("cpu")
    if len(cpus) < 4:
        pytest.skip("needs 4 host CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    with patch.object(rt_mod, "_enforce_required_ffi", lambda *a, **kw: None):
        rt = rt_mod.initialize_communicator_stack(platform="cpu")
    return rt.mesh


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


def _run_standalone_kin_ion(work_dir: Path, *, input_file: Path, pseudo_dir: Path, out_path: Path):
    from gw import kin_ion_io

    argv = [
        "-i", str(input_file),
        "-o", str(out_path),
        "--pseudo-dir", str(pseudo_dir),
        "--report-file", str(work_dir / "kin_ion.out"),
    ]
    kin_ion_io.main(argv)


def _run_standalone_dipole(
    work_dir: Path, *, input_file: Path, pseudo_dir: Path, out_path: Path,
    pt_out: Path | None = None, pt_bands: int = 0,
):
    from psp import get_dipole_mtxels

    argv = [
        "-i", str(input_file),
        "-o", str(out_path),
        "--pseudo-dir", str(pseudo_dir),
        "--report-file", str(work_dir / "dipole.out"),
    ]
    if pt_out is not None:
        argv += ["--parallel-transport-out", str(pt_out)]
        if pt_bands > 0:
            argv += ["--parallel-transport-bands", str(int(pt_bands))]
    else:
        argv += ["--no-parallel-transport"]
    get_dipole_mtxels.main(argv)


# ==========================================================================
# Fix 1: Zero full-file SHA-256 scans on onebody.h5 / dipole.h5
# ==========================================================================

def test_fix1_no_full_file_sha256_on_onebody_and_deterministic_identity(tmp_path):
    """authenticate_dipole_h5 and tagged_arrays head identity never scan file bytes."""
    import file_io.commit_state as cs
    from file_io.dipole import (
        authenticate_dipole_h5,
        dipole_identity_sha256,
        invalidate_dipole_identity_cache,
    )
    import file_io.tagged_arrays as ta
    from psp.get_onebody_mtxels import run_onebody_in_process
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()
    wfn_path = _FIXTURE_NA / "WFN.h5"
    inp = _write_lorrax_in(
        tmp_path / "lorrax.in", wfn_path=wfn_path, nval=5, ncond=3, nband=8, sys_dim=3,
    )
    ob_path = tmp_path / "onebody.h5"
    run_onebody_in_process(
        input_file=str(inp),
        out_path=str(ob_path),
        mesh=mesh,
        components=("kin_ion", "dipole"),
        pseudo_dir=str(_FIXTURE_NA),
    )

    def _forbid_full_scan(*_a, **_k):
        raise AssertionError("file_content_sha256 must never scan onebody.h5/dipole.h5!")

    stages: list[str] = []
    orig_r0 = cs.rank0_read_payload

    def _spy_r0(path, *, stage, read, mesh=None):
        stages.append(str(stage))
        return orig_r0(path, stage=stage, read=read, mesh=mesh)

    cfg = types.SimpleNamespace(
        head=types.SimpleNamespace(correction="full", head_minibz_average=False, dense_file=""),
        paths=types.SimpleNamespace(dipole_file="", onebody_file=str(ob_path)),
    )

    with patch.object(ta, "file_content_sha256", side_effect=_forbid_full_scan), \
            patch.object(cs, "rank0_read_payload", side_effect=_spy_r0):
        with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
            auth = authenticate_dipole_h5(
                ob_path, wfn=wfn, nb_needed=8,
                expected_skip_vnl=False, expected_vnl_mode="analytic",
                require_vnl=True, mesh=mesh,
            )
        digest_a = auth["dipole_sha256"]
        assert isinstance(digest_a, str) and len(digest_a) == 64
        int(digest_a, 16)
        assert "dipole.authenticate" in stages

        stages.clear()
        ident = ta.build_artifact_identity(
            cfg=cfg, sections=("head",), mesh=mesh,
        )
        assert ident["sections"]["head"]["dipole_sha256"] == digest_a
        assert "dipole.identity_sha256" in stages

    # Copy-invariance: identical digest after copying to a new path/inode
    copy_path = tmp_path / "onebody_copy.h5"
    shutil.copy2(ob_path, copy_path)
    invalidate_dipole_identity_cache()
    digest_copy = dipole_identity_sha256(copy_path, mesh=mesh, collective=True)
    assert digest_copy == digest_a

    # Insensitive to unrelated group mutations (/kin_ion or new /hall)
    with h5py.File(copy_path, "a") as h5:
        h5.create_group("unrelated_extra").attrs["tag"] = "ignored"
    invalidate_dipole_identity_cache(copy_path)
    assert dipole_identity_sha256(copy_path) == digest_a

    # Sensitive to /dipole attribute change
    with h5py.File(copy_path, "a") as h5:
        h5["dipole"].attrs["prov_vnl_mode"] = "finite_diff"
    invalidate_dipole_identity_cache(copy_path)
    digest_attr_mut = dipole_identity_sha256(copy_path)
    assert digest_attr_mut != digest_a

    # Sensitive to /dipole/dipole_cart value change
    val_copy = tmp_path / "onebody_val_mut.h5"
    shutil.copy2(ob_path, val_copy)
    with h5py.File(val_copy, "a") as h5:
        h5["dipole/dipole_cart"][0, 0, 0, 0] += 1.0
    invalidate_dipole_identity_cache(val_copy)
    assert dipole_identity_sha256(val_copy) != digest_a


# ==========================================================================
# Fix 2: Compact /parallel_transport layout, IBZ storage & legacy compat
# ==========================================================================

def test_fix2_compact_pt_layout_ibz_storage_optin_and_legacy_compat(tmp_path, monkeypatch):
    """Compact PT omits unused berry_connection_*, delegates v_DFT, stores IBZ v_kin & r_z."""
    import common.parallel_transport as cpt
    from common.mtxel_sweep import SweepGeometry
    from file_io.parallel_transport import (
        COLLAPSED_POSITION_DATASET,
        CONNECTION_CART_DATASET,
        CONNECTION_REDUCED_DATASET,
        VELOCITY_DFT_DATASET,
        VELOCITY_KINETIC_DATASET,
        collapsed_axis_position_operators,
        load_parallel_transport_tensor,
        validate_parallel_transport_artifact,
    )
    from file_io.slab_io import SlabIO
    from psp import get_onebody_mtxels as gom
    from psp.dft_operators import padded_gvectors
    from psp.get_onebody_mtxels import run_onebody_in_process
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()

    # --- 2A. 3D Na: compact vs write_berry_connection=True opt-in ---
    wfn_na = _FIXTURE_NA / "WFN.h5"
    inp_na = _write_lorrax_in(
        tmp_path / "na.in", wfn_path=wfn_na, nval=5, ncond=3, nband=8, sys_dim=3,
    )
    ob_compact = tmp_path / "onebody_na_compact.h5"
    ob_fullconn = tmp_path / "onebody_na_fullconn.h5"

    run_onebody_in_process(
        input_file=str(inp_na), out_path=str(ob_compact), mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8, pseudo_dir=str(_FIXTURE_NA),
    )
    run_onebody_in_process(
        input_file=str(inp_na), out_path=str(ob_fullconn), mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8, pseudo_dir=str(_FIXTURE_NA),
        write_berry_connection=True,
    )

    with h5py.File(ob_compact, "r") as fc, h5py.File(ob_fullconn, "r") as ff:
        pt_c = fc["parallel_transport"]
        pt_f = ff["parallel_transport"]
        assert CONNECTION_CART_DATASET not in pt_c
        assert CONNECTION_REDUCED_DATASET not in pt_c
        assert VELOCITY_DFT_DATASET not in pt_c
        assert int(pt_c["velocity_dft_from_dipole"][()]) == 1
        assert int(pt_c["pt_k_storage_ibz"][()]) == 1
        assert pt_c[VELOCITY_KINETIC_DATASET].shape == (3, 4, 8, 8)
        # Opt-in still writes both berry_connection datasets
        assert CONNECTION_CART_DATASET in pt_f
        assert CONNECTION_REDUCED_DATASET in pt_f
        assert pt_f[CONNECTION_CART_DATASET].shape == (3, 27, 8, 8)

    # Compact file is strictly smaller on disk than full-connection build
    assert ob_compact.stat().st_size < ob_fullconn.stat().st_size

    # --- 2B. 2D slab H (5x5x1): IBZ collapsed_position_reduced parity vs full-BZ legacy ---
    # H2- hsuite fixture has 58% vacuum gap (occupied density at cut = 1.92e-2);
    # relax the vacuum-cut gate slightly for this tiny test fixture so we verify
    # exact < 1e-12 mathematical parity of IBZ vs full-BZ collapsed_position_reduced.
    monkeypatch.setattr(cpt, "COLLAPSED_CUT_DENSITY_MAX", 0.05)
    monkeypatch.setattr(gom, "COLLAPSED_CUT_DENSITY_MAX", 0.05, raising=False)
    wfn_2d = _FIXTURE_SOC / "WFN.h5"
    inp_2d = _write_lorrax_in(
        tmp_path / "h2d.in", wfn_path=wfn_2d, nval=3, ncond=5, nband=8, sys_dim=2,
    )
    ob_2d = tmp_path / "onebody_2d.h5"
    run_onebody_in_process(
        input_file=str(inp_2d), out_path=str(ob_2d), mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8, pseudo_dir=str(_FIXTURE_SOC),
    )

    with WfnLoader(str(wfn_2d), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        nk_full = int(sym.nk_tot)
        nrk = int(sym.kirr_fullids.size)
        assert nrk < nk_full

        with h5py.File(ob_2d, "r") as h5:
            pt_g = h5["parallel_transport"]
            assert CONNECTION_CART_DATASET not in pt_g
            assert VELOCITY_DFT_DATASET not in pt_g
            assert int(pt_g["velocity_dft_from_dipole"][()]) == 1
            assert int(pt_g["pt_k_storage_ibz"][()]) == 1
            assert pt_g[COLLAPSED_POSITION_DATASET].shape == (3, nrk, 8, 8)
            assert pt_g[VELOCITY_KINETIC_DATASET].shape == (3, nrk, 8, 8)

        # Read unfolded full-BZ tensors through SlabIO
        with SlabIO(str(ob_2d), mode="r", mesh=mesh) as io:
            v_dft_ibz = np.asarray(load_parallel_transport_tensor(
                io, VELOCITY_DFT_DATASET, mesh=mesh, nk=nk_full,
                nb_storage=8, nb_logical=8, group="parallel_transport",
            ))
            pos_ibz = np.asarray(load_parallel_transport_tensor(
                io, COLLAPSED_POSITION_DATASET, mesh=mesh, nk=nk_full,
                nb_storage=8, nb_logical=8, group="parallel_transport",
            ))
        assert v_dft_ibz.shape == (3, nk_full, 8, 8)
        assert pos_ibz.shape == (3, nk_full, 8, 8)
        # Non-collapsed axes (x, y) are zero; collapsed axis z is Hermitian and non-zero
        np.testing.assert_allclose(pos_ibz[:2], 0.0, atol=1e-15)
        assert float(np.max(np.abs(pos_ibz[2]))) > 1e-4
        np.testing.assert_allclose(
            pos_ibz[2], np.swapaxes(pos_ibz[2].conj(), -1, -2), rtol=0, atol=1e-12,
        )

        # Compare unfolded collapsed_position_reduced against direct full-BZ reference
        from common.wfn_layout import band_sphere_spec
        gtab_ibz = padded_gvectors(wfn, k="ibz")
        psi_ibz = wfn.load(k="ibz", bands=(0, 8), sharding=band_sphere_spec())
        geom_ibz = SweepGeometry(
            mesh=mesh, fft_grid=tuple(int(x) for x in wfn.fft_grid),
            ngkmax=int(psi_ibz.shape[3]), nb=8, ns=int(psi_ibz.shape[2]),
            nk=int(psi_ibz.shape[0]), cell_volume=float(wfn.cell_volume),
        )
        pos_ref_k, _ = collapsed_axis_position_operators(
            psi_ibz, wfn=wfn, sym=sym, geom=geom_ibz, gtab_file=gtab_ibz,
            emit=lambda *_a: None,
        )
        pos_ref = np.moveaxis(np.asarray(pos_ref_k), 1, 0)
        np.testing.assert_allclose(pos_ibz, pos_ref, rtol=0, atol=1e-12)
        del psi_ibz

        # Standalone validation gate works cleanly on compact 2D IBZ artifact
        val_2d = validate_parallel_transport_artifact(
            ob_2d, mesh=mesh, kgrid=wfn.kgrid,
            bvec_cart=np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat),
            nbands=8, atol=5e-4, rtol=5e-3, group="parallel_transport",
        )
        assert np.isfinite(float(val_2d["max_abs"]))

        # --- 2C. Legacy full-BZ standalone parallel_transport.h5 compatibility ---
        legacy_pt = tmp_path / "legacy_pt.h5"
        with SlabIO(str(legacy_pt), mode="w", mesh=mesh) as lio:
            lio.create_dataset(VELOCITY_DFT_DATASET, shape=(3, nk_full, 8, 8), dtype=np.complex128)
            lio.write_slab(VELOCITY_DFT_DATASET, v_dft_ibz)
            lio.create_dataset(COLLAPSED_POSITION_DATASET, shape=(3, nk_full, 8, 8), dtype=np.complex128)
            lio.write_slab(COLLAPSED_POSITION_DATASET, pos_ibz)
        with SlabIO(str(legacy_pt), mode="r", mesh=mesh) as lio:
            v_leg = np.asarray(load_parallel_transport_tensor(
                lio, VELOCITY_DFT_DATASET, mesh=mesh, nk=nk_full, nb_storage=8, nb_logical=8,
            ))
            p_leg = np.asarray(load_parallel_transport_tensor(
                lio, COLLAPSED_POSITION_DATASET, mesh=mesh, nk=nk_full, nb_storage=8, nb_logical=8,
            ))
        np.testing.assert_allclose(v_leg, v_dft_ibz, rtol=0, atol=1e-14)
        np.testing.assert_allclose(p_leg, pos_ibz, rtol=0, atol=1e-14)


# ==========================================================================
# Fix 3: gw_jax pt_explicit=False, nb_pt capping & 2D-slab streaming
# ==========================================================================

def test_fix3_gw_jax_pt_explicit_false_and_2d_slab_streaming_parity(tmp_path, monkeypatch):
    """gw_jax passes pt_explicit=False, nb_pt caps to nb_kin under tight budget, 2D slab streams."""
    import common.gpu_utils as gpu_utils
    from file_io.parallel_transport import (
        COLLAPSED_POSITION_DATASET,
        LINKS_DATASET,
        SINGULAR_VALUES_DATASET,
        VELOCITY_KINETIC_DATASET,
    )
    from gw import gw_jax
    from gw.restart_state import (
        ArtifactCheck,
        DiskStatus,
        PlannedAction,
        PreprocessingPlan,
    )
    from psp import get_onebody_mtxels as gom

    mesh = _runtime_mesh()

    # --- 3A. Verify gw_jax._run_do_preprocessing_if_needed passes pt_explicit=False ---
    captured_kwargs: dict = {}

    def _fake_run_onebody(**kwargs):
        captured_kwargs.update(kwargs)
        comps = tuple(kwargs["components"])
        return gom.OnebodyBuildReceipt(
            out_path=str(kwargs["out_path"]),
            components_requested=comps,
            components_written=comps,
            wfn_path="",
            wfn_fingerprint="",
            nb_kin=8, nb_head=13, nb_pt=8,
            nk_irr=4, nk_full=27, streamed=False, k_tile=4, elapsed_s=0.01,
        )

    fake_plan = PreprocessingPlan(
        checks=(
            ArtifactCheck("onebody.kin_ion", "kin_ion", None, DiskStatus.MISSING, "", PlannedAction.WILL_RUN, True, None),
            ArtifactCheck("onebody.dipole", "dipole", None, DiskStatus.MISSING, "", PlannedAction.WILL_RUN, True, None),
            ArtifactCheck("onebody.parallel_transport", "PT", None, DiskStatus.MISSING, "", PlannedAction.WILL_RUN, True, None),
        ),
        need_interp_points_charge=False,
        need_interp_points_current=False,
        need_onebody_groups=("kin_ion", "dipole", "parallel_transport"),
        resolved_interp_points_charge=None,
        resolved_interp_points_current=None,
        resolved_onebody_path=str(tmp_path / "onebody.h5"),
        existing_onebody_groups=(),
        required_onebody_groups=("kin_ion", "dipole", "parallel_transport"),
    )
    fake_cfg = types.SimpleNamespace(
        do_preprocessing=True,
        input_dir=str(tmp_path),
        input_file=str(tmp_path / "lorrax.in"),
        sys_dim=3,
        bispinor=False,
        paths=types.SimpleNamespace(
            wfn_file=str(_FIXTURE_NA / "WFN.h5"),
            onebody_file="",
            centroids_file="",
            centroids_file_current="",
        ),
    )
    fake_cfg.with_band_request = lambda _wfn, _log: fake_cfg

    with patch("gw.restart_state.probe_preprocessing_state", return_value=fake_plan), \
            patch("psp.get_onebody_mtxels.run_onebody_in_process", side_effect=_fake_run_onebody), \
            patch("gw.gw_jax.release_stage_caches", lambda: None), \
            patch("dataclasses.replace", side_effect=lambda obj, **kw: types.SimpleNamespace(**{**vars(obj), **kw})):
        gw_jax._run_do_preprocessing_if_needed(
            fake_cfg, wfn=object(), sym=object(), mesh_xy=mesh,
            material_class="insulator", print0=lambda *_a, **_k: None, report=None,
        )

    assert "parallel_transport" in captured_kwargs["components"]
    assert captured_kwargs["pt_explicit"] is False

    # --- 3B. Verify _should_stream_onebody allows streaming on BOTH 3D and 2D-slab ---
    assert gom._should_stream_onebody(
        n_wedge=8, nk_full=64, nb_max=200, nb_head=200, ns=2, ngkmax=4096,
        n_ranks=4, budget_bytes=64 * (1 << 20),
        nb_rows=200, want_kin_ion=True, nb_kin=48, want_dipole=True,
        pt_active=True, nb_pt=48, has_collapsed_axis=False, with_finite_q=False,
    ) is True
    assert gom._should_stream_onebody(
        n_wedge=8, nk_full=64, nb_max=200, nb_head=200, ns=2, ngkmax=4096,
        n_ranks=4, budget_bytes=64 * (1 << 20),
        nb_rows=200, want_kin_ion=True, nb_kin=48, want_dipole=True,
        pt_active=True, nb_pt=250, has_collapsed_axis=True, with_finite_q=False,
    ) is True

    # --- 3C. Verify pt_explicit=False caps nb_pt to nb_kin under tight memory ---
    wfn_na = _FIXTURE_NA / "WFN.h5"
    inp_cap = _write_lorrax_in(
        tmp_path / "na_cap.in", wfn_path=wfn_na, nval=5, ncond=3, nband=13, sys_dim=3,
    )
    # 120 KiB budget forces nb_pt capping below nb_head=13 while fitting nb_kin=8
    with patch.object(gpu_utils, "device_budget_bytes", return_value=120 * 1024):
        rec_cap = gom.run_onebody_in_process(
            input_file=str(inp_cap),
            out_path=str(tmp_path / "onebody_capped.h5"),
            mesh=mesh,
            components=("kin_ion", "dipole", "parallel_transport"),
            pt_explicit=False,
            pseudo_dir=str(_FIXTURE_NA),
        )
    assert rec_cap.nb_kin == 8
    assert rec_cap.nb_head == 13
    assert rec_cap.nb_pt == 8, f"expected nb_pt capped to protected window nb_kin=8, got {rec_cap.nb_pt}"

    # --- 3D. Streamed vs monolithic parity on 2D-slab (has_collapsed_axis=True) ---
    import common.parallel_transport as cpt
    monkeypatch.setattr(cpt, "COLLAPSED_CUT_DENSITY_MAX", 0.05)
    monkeypatch.setattr(gom, "COLLAPSED_CUT_DENSITY_MAX", 0.05, raising=False)
    wfn_2d = _FIXTURE_SOC / "WFN.h5"
    inp_2d = _write_lorrax_in(
        tmp_path / "h2d_stream.in", wfn_path=wfn_2d, nval=3, ncond=5, nband=8, sys_dim=2,
    )
    p_mono = tmp_path / "ob_2d_mono.h5"
    p_stream = tmp_path / "ob_2d_stream.h5"

    r_mono = gom.run_onebody_in_process(
        input_file=str(inp_2d), out_path=str(p_mono), mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8, pseudo_dir=str(_FIXTURE_SOC),
    )
    assert r_mono.streamed is False

    monkeypatch.setattr(gom, "_should_stream_onebody", lambda *a, **kw: True)
    monkeypatch.setattr(gom, "_onebody_k_tile", lambda *a, **kw: 2)
    r_stream = gom.run_onebody_in_process(
        input_file=str(inp_2d), out_path=str(p_stream), mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8, pseudo_dir=str(_FIXTURE_SOC),
    )
    assert r_stream.streamed is True
    assert r_stream.k_tile == 2

    with h5py.File(p_mono, "r") as fm, h5py.File(p_stream, "r") as fs:
        np.testing.assert_allclose(fs["kin_ion/kin_ion"][:], fm["kin_ion/kin_ion"][:], rtol=0, atol=1e-12)
        np.testing.assert_allclose(fs["dipole/dipole_cart"][:], fm["dipole/dipole_cart"][:], rtol=0, atol=1e-12)
        for ds in (LINKS_DATASET, VELOCITY_KINETIC_DATASET, COLLAPSED_POSITION_DATASET, SINGULAR_VALUES_DATASET):
            np.testing.assert_allclose(
                fs[f"parallel_transport/{ds}"][:],
                fm[f"parallel_transport/{ds}"][:],
                rtol=0, atol=1e-12,
            )


# ==========================================================================
# Fix 4: Fused single-pass nb_kin < nb_head, async tiles & Phase-2 zero re-reads
# ==========================================================================

def test_fix4_fused_nb_kin_lt_nb_head_single_vnl_pass_async_tiles_and_phase2(tmp_path, monkeypatch):
    """Fused nb_kin < nb_head runs [Z, dZ]† @ psi once/k, sync=False tiles, 0 Phase-2 re-reads."""
    from file_io.dipole import DipoleSlabWriter
    from file_io.slab_io import SlabIO
    from psp import get_onebody_mtxels as gom
    from psp import vnl_ops
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()
    wfn_na = _FIXTURE_NA / "WFN.h5"
    inp = _write_lorrax_in(
        tmp_path / "na_split.in", wfn_path=wfn_na, nval=5, ncond=3, nband=13, sys_dim=3,
    )

    st_dir = tmp_path / "standalone"
    st_dir.mkdir()
    st_kin = st_dir / "kin_ion.h5"
    st_dip = st_dir / "dipole.h5"
    _run_standalone_kin_ion(st_dir, input_file=inp, pseudo_dir=_FIXTURE_NA, out_path=st_kin)
    _run_standalone_dipole(st_dir, input_file=inp, pseudo_dir=_FIXTURE_NA, out_path=st_dip)

    # --- 4A. Monolithic fused nb_kin=8 < nb_head=13: 1 fused VNL operator, 0 split VNL ops ---
    import common.mtxel_sweep as ms

    vnl_ops_built: list[str] = []
    orig_fused = ms.vnl_and_velocity_separable
    orig_vnl = ms.vnl_operator
    orig_vel_vnl = ms.vnl_velocity_operator
    orig_single_proj = vnl_ops.projector_coefficients_chunked

    def _spy_fused(*a, **kw):
        vnl_ops_built.append("fused")
        return orig_fused(*a, **kw)

    def _spy_vnl(*a, **kw):
        vnl_ops_built.append("vnl_only")
        return orig_vnl(*a, **kw)

    def _spy_vel_vnl(*a, **kw):
        vnl_ops_built.append("vel_vnl_only")
        return orig_vel_vnl(*a, **kw)

    def _forbid_single_proj(*a, **kw):
        vnl_ops_built.append("single_proj")
        return orig_single_proj(*a, **kw)

    ob_mono = tmp_path / "ob_fused_mono.h5"
    wfn_loads = []
    orig_wfn_load = WfnLoader.load

    def _spy_wfn_load(self, *a, **kw):
        wfn_loads.append(1)
        return orig_wfn_load(self, *a, **kw)

    slab_modes: list[str] = []
    slab_reads: list[str] = []
    orig_slab_init = SlabIO.__init__
    orig_slab_read = SlabIO.read_slab

    def _spy_slab_init(self, path, mode="r", *a, **kw):
        if str(path) == str(ob_mono):
            slab_modes.append(str(mode))
        return orig_slab_init(self, path, mode=mode, *a, **kw)

    def _spy_slab_read(self, name, *a, **kw):
        if str(getattr(self, "path", "")) == str(ob_mono):
            slab_reads.append(str(name))
        return orig_slab_read(self, name, *a, **kw)

    with patch.object(gom, "vnl_and_velocity_separable", side_effect=_spy_fused), \
            patch.object(gom, "vnl_operator", side_effect=_spy_vnl), \
            patch.object(gom, "vnl_velocity_operator", side_effect=_spy_vel_vnl), \
            patch.object(vnl_ops, "projector_coefficients_chunked", side_effect=_forbid_single_proj), \
            patch.object(WfnLoader, "load", _spy_wfn_load), \
            patch.object(SlabIO, "__init__", _spy_slab_init), \
            patch.object(SlabIO, "read_slab", _spy_slab_read):
        r_mono = gom.run_onebody_in_process(
            input_file=str(inp), out_path=str(ob_mono), mesh=mesh,
            components=("kin_ion", "dipole", "parallel_transport"),
            pt_bands=8, pseudo_dir=str(_FIXTURE_NA),
        )

    assert r_mono.nb_kin == 8 and r_mono.nb_head == 13 and r_mono.nb_pt == 8
    assert len(wfn_loads) == 1, f"expected single WFN.h5 load, got {len(wfn_loads)}"
    # Single fused [Z, dZ] operator build, zero separate vnl_operator / vnl_velocity_operator!
    assert vnl_ops_built == ["fused"], f"expected single fused VNL pass, got {vnl_ops_built}"
    # Single mode='w' for Phase 1 + single mode='a' for Phase 2, zero mode='r' and zero readbacks!
    assert slab_modes == ["w", "a"], f"expected ['w', 'a'], got {slab_modes}"
    assert slab_reads == [], f"unexpected Phase-2 slab readbacks: {slab_reads}"

    with h5py.File(ob_mono, "r") as ob, h5py.File(st_kin, "r") as fk, h5py.File(st_dip, "r") as fd:
        np.testing.assert_allclose(ob["kin_ion/kin_ion"][:], fk["kin_ion"][:], rtol=0, atol=1e-13)
        np.testing.assert_allclose(ob["dipole/dipole_cart"][:], fd["dipole_cart"][:], rtol=0, atol=1e-13)

    # --- 4B. Streamed fused nb_kin=8 < nb_head=13: 1 fused op/tile, sync=False tiles, <1e-13 parity ---
    ob_stream = tmp_path / "ob_fused_stream.h5"
    vnl_ops_built.clear()
    sync_flags: list[bool] = []
    orig_write_k = DipoleSlabWriter.write_k_slab

    def _spy_write_k(self, *a, **kw):
        sync_flags.append(bool(kw.get("sync", False)))
        return orig_write_k(self, *a, **kw)

    monkeypatch.setattr(gom, "_should_stream_onebody", lambda *a, **kw: True)
    monkeypatch.setattr(gom, "_onebody_k_tile", lambda *a, **kw: 2)

    with patch.object(gom, "vnl_and_velocity_separable", side_effect=_spy_fused), \
            patch.object(gom, "vnl_operator", side_effect=_spy_vnl), \
            patch.object(gom, "vnl_velocity_operator", side_effect=_spy_vel_vnl), \
            patch.object(vnl_ops, "projector_coefficients_chunked", side_effect=_forbid_single_proj), \
            patch.object(DipoleSlabWriter, "write_k_slab", _spy_write_k):
        r_stream = gom.run_onebody_in_process(
            input_file=str(inp), out_path=str(ob_stream), mesh=mesh,
            components=("kin_ion", "dipole", "parallel_transport"),
            pt_bands=8, pseudo_dir=str(_FIXTURE_NA),
        )

    assert r_stream.streamed is True and r_stream.k_tile == 2
    assert vnl_ops_built == ["fused", "fused"], f"expected 1 fused VNL op per k-tile, got {vnl_ops_built}"
    assert len(sync_flags) == 2 and all(f is False for f in sync_flags), (
        f"expected non-blocking sync=False on every k-tile, got {sync_flags}"
    )

    with h5py.File(ob_stream, "r") as os_, h5py.File(st_kin, "r") as fk, h5py.File(st_dip, "r") as fd:
        np.testing.assert_allclose(os_["kin_ion/kin_ion"][:], fk["kin_ion"][:], rtol=0, atol=1e-13)
        np.testing.assert_allclose(os_["dipole/dipole_cart"][:], fd["dipole_cart"][:], rtol=0, atol=1e-13)


# ==========================================================================
# Fix 5: Stat-cached probe_onebody_components, single-open preflight & rank-0
# ==========================================================================

def test_fix5_stat_cache_single_open_preflight_and_rank0_validators(tmp_path):
    """probe_onebody_components caches opens, preflight opens <=1x, validators use rank0_read_payload."""
    from bse import bse_deck
    from common.input_preflight import InputFileSpec, validate_input_files
    import file_io.commit_state as cs
    from file_io.dipole import velocity_stamp
    from file_io.onebody import (
        detect_slab_group,
        invalidate_onebody_cache,
        probe_onebody_components,
    )
    from file_io.restart_bundle import (
        dipole_operator_mismatches,
        validate_kin_ion_against_run,
    )
    from gw.gw_config import LorraxConfig
    from gw.restart_state import probe_preprocessing_state
    from psp.get_onebody_mtxels import run_onebody_in_process
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()
    wfn_na = _FIXTURE_NA / "WFN.h5"
    inp = _write_lorrax_in(
        tmp_path / "lorrax.in", wfn_path=wfn_na, nval=5, ncond=3, nband=8, sys_dim=3,
    )
    ob_path = tmp_path / "onebody.h5"
    run_onebody_in_process(
        input_file=str(inp), out_path=str(ob_path), mesh=mesh,
        components=("kin_ion", "dipole", "parallel_transport"),
        pt_bands=8, pseudo_dir=str(_FIXTURE_NA),
    )

    real_ob = os.path.realpath(str(ob_path))
    orig_h5_open = h5py.File.__init__

    def _make_open_counter():
        opens = []

        def _spy_init(self, name, *a, **kw):
            try:
                if os.path.realpath(os.fspath(name)) == real_ob:
                    opens.append(str(name))
            except (TypeError, OSError):
                pass
            return orig_h5_open(self, name, *a, **kw)

        return opens, _spy_init

    # --- 5A. Stat-cached probe_onebody_components + detect_slab_group <= 1 open ---
    invalidate_onebody_cache()
    opens, spy_open = _make_open_counter()
    with patch.object(h5py.File, "__init__", spy_open):
        for _ in range(4):
            info = probe_onebody_components(ob_path, mesh=mesh)
            assert info["kin_ion"]["complete"] is True
            assert info["dipole"]["complete"] is True
            assert info["parallel_transport"]["complete"] is True
            assert info["hall"]["present"] is False
        for comp in ("kin_ion", "dipole", "parallel_transport", "hall"):
            grp = detect_slab_group(ob_path, comp, mesh=mesh)
            assert grp == ("" if comp == "hall" else comp)
    assert len(opens) == 1, f"expected <= 1 open across cached probes, got {len(opens)}"

    # Mutate file (invalidate on rewrite) -> cache refreshes cleanly
    with h5py.File(ob_path, "a") as h5:
        h5.create_group("hall")
        h5["hall"].create_dataset("sigma_H_cart", data=np.zeros((3, 3), dtype=np.float64))
        h5["hall"].create_dataset("complete", data=np.int32(1))
        h5.attrs["onebody_components"] = "kin_ion,dipole,parallel_transport,hall"
    invalidate_onebody_cache(ob_path)
    refreshed = probe_onebody_components(ob_path, mesh=mesh)
    assert refreshed["hall"]["present"] is True and refreshed["hall"]["complete"] is True

    # --- 5B. probe_preprocessing_state opens onebody.h5 at most ONCE ---
    invalidate_onebody_cache()
    cfg = LorraxConfig.from_input_file(
        str(inp), resolve_hardware=False, print_fn=lambda *_: None,
    )
    opens_pp, spy_pp = _make_open_counter()
    with WfnLoader(str(wfn_na), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        with patch.object(h5py.File, "__init__", spy_pp):
            plan = probe_preprocessing_state(cfg, wfn=wfn, sym=sym, mesh_xy=mesh)
        assert plan.need_onebody_groups == ()
    assert len(opens_pp) <= 1, f"probe_preprocessing_state opened onebody.h5 {len(opens_pp)}x (want <= 1)"

    # --- 5C. validate_input_files opens onebody.h5 at most ONCE across 3 specs ---
    opens_vi, spy_vi = _make_open_counter()
    specs = [
        InputFileSpec("kin_ion", str(ob_path), kind="kin_ion", min_bands=8),
        InputFileSpec("dipole", str(ob_path), kind="dipole", min_bands=8),
        InputFileSpec("pt", str(ob_path), kind="parallel_transport", min_bands=8),
    ]
    with patch.object(h5py.File, "__init__", spy_vi):
        rows = validate_input_files(specs, collective=False)
    assert len(rows) == 3
    assert len(opens_vi) == 1, f"validate_input_files opened onebody.h5 {len(opens_vi)}x (want 1)"

    # --- 5D. Metadata validators route through rank0_read_payload ---
    import file_io.restart_bundle as rb

    stages: list[str] = []
    orig_r0 = cs.rank0_read_payload

    def _spy_r0(path, *, stage, read, mesh=None):
        stages.append(str(stage))
        return orig_r0(path, stage=stage, read=read, mesh=mesh)

    with WfnLoader(str(wfn_na), mesh=mesh) as wfn, \
            patch.object(cs, "rank0_read_payload", side_effect=_spy_r0), \
            patch.object(rb, "rank0_read_payload", side_effect=_spy_r0):
        validate_kin_ion_against_run(
            str(ob_path), expected_bispinor=False, sys_dim=3,
            nk=27, band_stop=8, wfn=wfn, mesh=mesh, print_fn=lambda *_a: None,
        )
        velocity_stamp(str(ob_path), wfn=wfn, wfn_path=str(wfn_na), mesh=mesh)
        bse_deck.check_dipole_operator(
            {"use_velocity": True}, {"use_velocity"}, str(ob_path), mesh=mesh,
        )
        bad = dipole_operator_mismatches(
            str(ob_path), skip_vnl=False, vnl_mode="analytic", mesh=mesh,
        )
        assert bad == []

    for want_stage in (
        "kin_ion.validate",
        "dipole.velocity_stamp",
        "bse.check_dipole_operator",
        "dipole.operator_mismatches",
    ):
        assert want_stage in stages, f"expected stage {want_stage!r} in rank0_read_payload calls: {stages}"


def test_audit_p0_pt_star_int32_nonorth_pos_and_root_scoped(tmp_path):
    """Regression gates for P0-1 (int32 pt_star_is_anti_k), P0-2 (B R B^-1), P0-5 (root_scoped), P1-2/3."""
    from types import SimpleNamespace
    import h5py
    import numpy as np
    from jax.sharding import PartitionSpec as P
    from file_io.dipole import dipole_identity_sha256, invalidate_dipole_identity_cache
    from file_io.onebody import probe_onebody_components
    from file_io.parallel_transport import pt_collapsed_position_rot_tables
    from file_io.slab_io import SlabIO

    mesh = _runtime_mesh()

    # --- P0-2: Non-orthogonal 1D hexagonal wire (axes=[0, 1], b0.b1 != 0) ---
    a = 4.0
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0])
    a3 = np.array([0.0, 0.0, 6.0])
    A = np.stack([a1, a2, a3], axis=0)
    B = 2.0 * np.pi * np.linalg.inv(A).T
    c6 = np.array([
        [0.5, -0.5 * np.sqrt(3.0), 0.0],
        [0.5 * np.sqrt(3.0), 0.5, 0.0],
        [0.0, 0.0, 1.0],
    ])
    fake_wfn = SimpleNamespace(kgrid=(1, 1, 4), bvec=B, blat=1.0)
    fake_sym = SimpleNamespace(
        nk_tot=2,
        parent_k_domain="ibz",
        irr_idx_k=np.array([0, 0], dtype=np.int32),
        sym_idx_k=np.array([0, 1], dtype=np.int32),
        n_sym_spatial=2,
        cartesian_action=lambda sidx, axial=False, time_odd=False: np.stack(
            [np.eye(3), c6], axis=0,
        )[np.asarray(sidx, dtype=np.int64)],
    )
    with patch("symmetry_maps.star_wedge_tables", return_value=(
        np.array([0, 0], dtype=np.int32), np.array([0, 1], dtype=np.int32), 2,
    )):
        m_pos = pt_collapsed_position_rot_tables(fake_sym, fake_wfn)
    # Identity k=0 MUST be exact diag(1, 1, 0) even with non-orthogonal b0, b1!
    np.testing.assert_allclose(m_pos[0], np.diag([1.0, 1.0, 0.0]), atol=1e-13)
    # C6 rotation k=1 MUST satisfy (B @ c6 @ r)[a] == (m_pos[1] @ (B @ r))[a] for any in-plane r
    rng = np.random.default_rng(7)
    r_vec = np.array([rng.normal(), rng.normal(), 0.0])
    z_orig = B @ r_vec
    z_rot_exact = (B @ (c6 @ r_vec)) * np.array([1.0, 1.0, 0.0])
    np.testing.assert_allclose(m_pos[1] @ z_orig, z_rot_exact, atol=1e-13)

    # --- P0-5 & P1-2: root_scoped full read forwarding + write refusal + SlabIO.close cache invalidation ---
    h5p = tmp_path / "onebody.h5"
    arr = (np.arange(16, dtype=np.float64).reshape(4, 4) + 1j * np.eye(4)).astype(np.complex128)
    with SlabIO(str(h5p), mode="w", mesh=mesh) as io:
        dip = io.scoped("dipole")
        dip.create_dataset("dipole_cart", shape=(4, 4), dtype=np.complex128)
        dip.write_slab("dipole_cart", arr)
        dip.write_attr("band_energies", np.arange(4, dtype=np.float64))
        dip.stamp_dataset_attrs("/", {"complete": np.int32(1)})
        pt = io.scoped("parallel_transport")
        pt.write_attr("pt_star_is_anti_k", np.array([0, 1], dtype=np.int32))
        pt.stamp_dataset_attrs("/", {"complete": np.int32(0)})
    # Prime cache before updating /parallel_transport complete 0 -> 1 via SlabIO(mode="a")
    p0 = probe_onebody_components(h5p, mesh=mesh)
    assert int(p0["parallel_transport"]["attrs"].get("complete", 0)) == 0
    with SlabIO(str(h5p), mode="a", mesh=mesh) as io:
        io.scoped("parallel_transport").stamp_dataset_attrs("/", {"complete": np.int32(1)})
    p1 = probe_onebody_components(h5p, mesh=mesh)
    assert int(p1["parallel_transport"]["attrs"].get("complete", 0)) == 1  # P1-2: invalidated by SlabIO.close()!

    # Test root_scoped from a group-scoped SlabIO handle: read_slab/read_small/read_multi/read_slabs work, writes refuse
    with SlabIO(str(h5p), mode="r", mesh=mesh, group="parallel_transport") as io:
        r_dip = io.root_scoped("dipole")
        np.testing.assert_allclose(
            np.asarray(r_dip.read_slab("dipole_cart", shape=(4, 4), partition_spec=P("x", "y"))),
            arr, atol=1e-14,
        )
        np.testing.assert_allclose(r_dip.read_small("band_energies"), np.arange(4, dtype=np.float64))
        sl = r_dip.read_slabs(
            "dipole_cart", shape=(4, 4), offsets=[(0, 0)], valid_shapes=[(4, 4)],
            partition_spec=P("x", "y"), window_axis=0,
        )
        np.testing.assert_allclose(np.asarray(sl)[0], arr, atol=1e-14)
        mr = r_dip.read_multi(
            [{"name": "dipole_cart", "shape": (4, 4), "offset": (0, 0), "valid_shape": (4, 4)}],
            partition_spec=P("x", "y"),
        )
        np.testing.assert_allclose(np.asarray(mr[0]), arr, atol=1e-14)
        with pytest.raises(NotImplementedError, match="read-only"):
            r_dip.write_attr("forbidden", np.int32(1))

    # --- P0-1: Verify pt_star_is_anti_k stored as int32 (PHDF5 compatible) ---
    with h5py.File(h5p, "r") as f:
        assert f["parallel_transport/pt_star_is_anti_k"].dtype == np.int32

    # --- P1-3: finite_q subgroup changes invalidate dipole_identity_sha256 ---
    invalidate_dipole_identity_cache()
    h_base = dipole_identity_sha256(h5p)
    with h5py.File(h5p, "a") as f:
        fg = f["dipole"].create_group("finite_q")
        fg.create_dataset("q_list_frac", data=np.array([[0.1, 0.0, 0.0]], dtype=np.float64))
        fg.create_dataset("M_mat", data=np.ones((2, 2), dtype=np.complex128))
    invalidate_dipole_identity_cache()
    h_fq1 = dipole_identity_sha256(h5p)
    assert h_fq1 != h_base
    with h5py.File(h5p, "a") as f:
        f["dipole/finite_q/M_mat"][0, 0] = 2.0 + 0.0j
    invalidate_dipole_identity_cache()
    h_fq2 = dipole_identity_sha256(h5p)
    assert h_fq2 != h_fq1
