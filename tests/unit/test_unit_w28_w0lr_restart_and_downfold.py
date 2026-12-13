"""Wave 28 P=4 CPU unit tests for W0_lr persistence across restart=true runs and downfold transport.

Regression coverage for the live 80 Ry 8x8 MoS2 failure (Job 63109303 -> Job 63116905 ->
Job 63120328.1) where:
1. Stage 1 (write_restart_tensors=true, write_zeta_file=false) wrote isdf_tensors_*.h5
   without persisting W0_lr_bare, then timed out before W0_lr was flushed.
2. Stage 2 (restart=true, write_restart_tensors=true, write_zeta_file=false) had neither
   in-memory W0_lr_bare nor tmp/zeta_q.h5, so lr_channels.begin silently returned None and
   persist_w0_and_head wrote W0_qmunu + whead + head_wings without W0_lr.
3. Stage 3 (gw.downfold_cli) silently omitted W0_lr with zero warnings, and Stage 4
   (bse.bse_jax srlr) crashed with GATE srlr_downfold.

These tests verify:
- Fresh schema-v3 restart bundle writes persist W0_lr_bare beside V_qmunu in ONE SlabIO open
  even when write_zeta_file = false.
- Restarting in a fresh capture_scope (new process, no tmp/zeta_q.h5) restores W0_lr_bare
  via read_restart_state_from_h5 (and via lr_channels.begin fallback), produces bit-exact
  dressed W0_lr on both direct-streamed (w0_already_written=True) and slab-written paths,
  supports idempotent overwrite on repeated restarts, and supports cross-mesh restarts
  (P=4 -> P=1).
- Restarting from a legacy bundle lacking W0_lr_bare and tmp/zeta_q.h5 emits a structured
  warning (never silent) when write_restart_tensors=True.
- End-to-end: restart-persisted W0_lr is transported by gw.downfold_run.run_downfold and
  passes bse_densify._srlr_terms without tripping GATE srlr_downfold.
- Downfold explicitly refuses an invalid w0_lr_file lacking group W0_lr and warns when
  a 2D/3D parent bundle lacks W0_lr.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module", autouse=True)
def _xla_kconv_on_ffiless_cpu():
    """Use native FFI when built, else ``ffi.fft.xla_reference()`` on FFI-less CPU."""
    from ffi import fft as ffi_fft
    try:
        from ffi.loader import load_ffi
        load_ffi("cpu")
        has_host_ffi = True
    except Exception:
        has_host_ffi = False
    if has_host_ffi:
        yield
    else:
        with ffi_fft.xla_reference():
            yield


def _mesh(shape=(2, 2)) -> Mesh:
    devs = jax.devices()
    n = int(np.prod(shape))
    assert len(devs) >= n, f"Need >= {n} devices, got {len(devs)}"
    return Mesh(np.asarray(devs[:n]).reshape(shape), ("x", "y"))


def _fake_head_resolver():
    class _FakeHeadResolver:
        def at(self, omega):
            return NS(
                omega=complex(omega),
                vc0=complex(1.5, 0.0),
                wcoul0=complex(0.45 if abs(omega) == 0 else 0.85, 0.0),
                S_cart=np.eye(3, dtype=np.complex128) * 0.75,
                source="w28_unit",
                response_kind=None,
            )

    return _FakeHeadResolver()


@pytest.mark.parametrize("sys_dim", [2, 3])
@pytest.mark.parametrize("w0_already_written", [False, True])
def test_w28_w0lr_bare_persisted_and_restarted_without_zeta_file_p4(
    monkeypatch, tmp_path, sys_dim, w0_already_written,
):
    """Stage 1 writes W0_lr_bare into isdf_tensors_*.h5 (write_zeta_file=false);
    Stage 2 (restart=true in fresh capture_scope, no zeta_q.h5) restores W0_lr_bare,
    computes exact dressed W0_lr, and persists W0_lr beside W0_qmunu."""
    from common import collectives
    from common.collectives import device_put_process_local
    from file_io.commit_state import COMMIT_STATE
    from file_io.restart_bundle import (
        open_restart_bundle_v3_session,
        read_bare_lr_channels,
        read_lr_channels,
        read_restart_state_from_h5,
    )
    from file_io.tagged_arrays import BARE_LR_CHANNELS_GROUP, LR_CHANNELS_GROUP
    from gw import gw_output
    from gw import lr_channels as LC
    from gw import restart_q_storage as RQS
    from gw import w_isdf as WI
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.v_q_g_flat import compute_all_V_q_g_flat
    from lxkit import memory
    from runtime.padding import padded_mu_extent
    from tests.unit.test_unit_w23_gw_fixes import _SyntheticZetaG
    from tests.unit.test_unit_w24_host_staged_screening import _make_gn_ppm_config

    mesh = _mesh((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    monkeypatch.setattr(WI, "_w_solve_pref_scalar", lambda _m: 1.0)

    rng = np.random.default_rng(28010 + 10 * sys_dim + int(w0_already_written))
    kgrid = (2, 2, 1) if sys_dim == 2 else (2, 1, 1)
    fft_grid = (8, 8, 16)
    nq = int(np.prod(kgrid))
    q_frac = (
        np.stack(np.unravel_index(np.arange(nq), kgrid), 1)
        / np.asarray(kgrid, dtype=np.float64)
    )
    bvec = (
        np.diag([0.5, 0.5, 0.25]) if sys_dim == 2
        else np.diag([0.6, 0.6, 0.6])
    )
    cell_volume = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec)))
    n_rmu = 13  # non-multiple of P=4 to verify logical-vs-carrier padding across meshes
    carrier = int(padded_mu_extent(n_rmu, mesh))

    g_list = [(0, 0, 0)]
    for gx in range(-2, 3):
        for gy in range(-2, 3):
            for gz in range(-6, 7):
                if (gx, gy, gz) != (0, 0, 0):
                    g_list.append((gx, gy, gz))
    ng = len(g_list)
    gvec_one = np.asarray(g_list, dtype=np.int32).T
    gvec_np = np.broadcast_to(gvec_one[None], (nq, 3, ng)).copy()
    ngk_np = np.full((nq,), ng, dtype=np.int32)
    zeta_np = (rng.normal(size=(nq, n_rmu, ng)) + 1j * rng.normal(size=(nq, n_rmu, ng))) * 0.1

    run_dir = tmp_path / f"run_d{sys_dim}_direct{int(w0_already_written)}"
    tmp_dir = run_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tensors_h5 = tmp_dir / f"isdf_tensors_{n_rmu}.h5"
    assert not (tmp_dir / "zeta_q.h5").exists()

    # Build negative-definite static chi0 and exact Dyson W0 on logical block
    zeta_g = _SyntheticZetaG(zeta_np, gvec_np, ngk_np, mesh)
    face = NamedSharding(mesh, P(None, "x", "y"))

    # ---- Stage 1: fresh fit (write_zeta_file=false), persists V_q + W0_lr_bare, no W0_qmunu data ----
    with RQS.capture_scope():
        V_dev, g0_dev = compute_all_V_q_g_flat(
            zeta_g,
            kgrid=kgrid,
            fft_grid=fft_grid,
            bvec=bvec,
            cell_volume=cell_volume,
            mesh_xy=mesh,
            sys_dim=sys_dim,
            mc_average_vcoul_body=False,
            verbose=False,
        )
        bare_s1 = RQS.peek_bare_lr_channels()
        assert bare_s1 is not None

        V_np = np.asarray(V_dev)
        chi0_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        W0_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        eye_log = np.eye(n_rmu, dtype=np.complex128)
        for qi in range(nq):
            a = rng.normal(size=(n_rmu, n_rmu)) + 1j * rng.normal(size=(n_rmu, n_rmu))
            chi_l = -0.01 * (a @ a.conj().T + 0.1 * eye_log)
            chi0_np[qi, :n_rmu, :n_rmu] = chi_l
            v_l = V_np[qi, :n_rmu, :n_rmu]
            W0_np[qi, :n_rmu, :n_rmu] = np.linalg.solve(eye_log - v_l @ chi_l, v_l)
        chi0_dev = device_put_process_local(chi0_np, face)
        W0_dev = device_put_process_local(W0_np, face)

        # Reference W0_lr from Stage 1 in-memory bare channels
        meta = NS(
            sys_dim=sys_dim, kgrid=kgrid, fft_grid=fft_grid, n_rmu=n_rmu,
            nspin=1, nspinor=1, nk_tot=nq, cell_volume=cell_volume, mu_basis=None,
        )
        wedge_arg = ({"q_irr_frac": q_frac}, None)
        cfg_s1 = _make_gn_ppm_config(write_restart_tensors=True)
        cfg_s1.input_dir = str(run_dir)
        cfg_s1.restart = False
        cfg_s1.do_screened = True
        cfg_s1.head = NS(correction=NS(value="full"), mc_average_vcoul_body=False)

        st_ref = LC.begin(
            chi0_dev, config=cfg_s1, meta=meta, sym=None,
            centroid_indices=None, wedge=wedge_arg, mesh_xy=mesh,
        )
        assert st_ref is not None
        LC.finish(st_ref, W0_dev)
        ref_lr = RQS.take_lr_channels()
        assert ref_lr is not None

        # Write Stage 1 schema-v3 bundle with W0_qmunu placeholder only (init_W0=True)
        from gw.wavefunction_bundle import BandSlices
        psi_pad = np.ones((1, 4, 1, carrier), dtype=np.complex128) * 0.25
        psi_dev = device_put_process_local(psi_pad, NamedSharding(mesh, P(None, "x", None, "y")))
        enk_np = np.linspace(-1.0, 1.0, nq * 4, dtype=np.float64).reshape(nq, 4)
        enk_dev = device_put_process_local(enk_np, NamedSharding(mesh, P()))
        g0_1d = device_put_process_local(
            np.asarray(g0_dev)[0], NamedSharding(mesh, P("y")),
        )
        band_slices = BandSlices.from_band_edges(0, 0, 2, 4, 4, b4_logical=4)
        sess = open_restart_bundle_v3_session(
            str(tensors_h5),
            n_rmu_logical=n_rmu,
            V_qmunu=V_dev,
            G0_mu_nu=g0_1d,
            enk_full=enk_dev,
            psi_parent_y=psi_dev,
            parent_k_rows=np.array([0], dtype=np.int64),
            init_W0=True,
            mesh=mesh,
            kgrid=kgrid,
            band_slices=band_slices,
            bare_lr_channels=bare_s1,
        )
        sess.close()

    # Verify Stage 1 file carries W0_lr_bare at logical unpadded extent and NO W0_lr yet
    with h5py.File(tensors_h5, "r") as hf:
        assert int(hf[COMMIT_STATE][0]) == 1
        assert bool(hf["W0_qmunu"].attrs["W0_ready"]) is False
        assert LR_CHANNELS_GROUP not in hf
        assert BARE_LR_CHANNELS_GROUP in hf
        assert hf[f"{BARE_LR_CHANNELS_GROUP}/F"].shape == (nq, ref_lr["gvec"].shape[1], n_rmu)
        assert int(hf[BARE_LR_CHANNELS_GROUP].attrs["sys_dim"]) == sys_dim
        assert int(hf[BARE_LR_CHANNELS_GROUP].attrs["n_rmu_logical"]) == n_rmu

    # ---- Stage 2: brand-new process (empty capture_scope), restart=true, NO zeta_q.h5 ----
    assert not (tmp_dir / "zeta_q.h5").exists()
    with RQS.capture_scope():
        assert RQS.peek_bare_lr_channels() is None
        rs = read_restart_state_from_h5(str(tensors_h5), mesh)
        assert rs.bare_lr_channels is not None
        assert isinstance(rs.bare_lr_channels["F_spill"], collectives.HostSpill)
        assert rs.bare_lr_channels["n_rmu"] == n_rmu
        assert rs.bare_lr_channels["sys_dim"] == sys_dim

        # A. Standard _prepare_restart_isdf path: deposit rs.bare_lr_channels -> host-staged 1-q finish_from_fchiw
        RQS.deposit_bare_lr_channels(rs.bare_lr_channels)
        cfg_s2 = _make_gn_ppm_config(write_restart_tensors=True)
        cfg_s2.input_dir = str(run_dir)
        cfg_s2.restart = True
        cfg_s2.do_screened = True
        cfg_s2.compute_mode = ComputeMode.GN_PPM
        cfg_s2.head = NS(correction=NS(value="full"), mc_average_vcoul_body=False)

        st_s2 = LC.begin(
            chi0_dev, config=cfg_s2, meta=meta, sym=None,
            centroid_indices=None, wedge=wedge_arg, mesh_xy=mesh,
            tensors_filename=str(tensors_h5),
        )
        assert st_s2 is not None
        fchiw_slices = [LC.fchiw_slice(st_s2, q, W0_dev[q:q + 1], admit=(q == 0)) for q in range(nq)]
        LC.finish_from_fchiw(st_s2, fchiw_slices)

        # Simulate DirectW0SlabWriter when w0_already_written=True
        if w0_already_written:
            with gw_output.DirectW0SlabWriter(
                str(tensors_h5),
                src_shape=tuple(int(s) for s in W0_dev.shape),
                dtype=np.complex128,
                n_rmu_logical=n_rmu,
                mesh=mesh,
            ) as writer:
                for q in range(nq):
                    writer.submit(None, q, W0_dev[q:q + 1], delete=False)
                writer.flush(force=True)

        wings = dict(
            S_direct=np.eye(3, dtype=np.complex128) * 0.5,
            L=np.ones((3, carrier), dtype=np.complex128) * 0.1,
            R=np.ones((carrier, 3), dtype=np.complex128) * 0.2,
        )
        gw_output.persist_w0_and_head(
            W0_dev,
            tensors_filename=str(tensors_h5),
            head_resolver=_fake_head_resolver(),
            config=cfg_s2,
            meta=meta,
            mesh_xy=mesh,
            head_wings=wings,
            w0_already_written=w0_already_written,
            print_fn=lambda *a, **k: None,
        )

        # Verify W0_lr persisted on disk and matches Stage 1 reference < 1e-13!
        with h5py.File(tensors_h5, "r") as hf:
            assert int(hf[COMMIT_STATE][0]) == 1
            assert bool(hf["W0_qmunu"].attrs["W0_ready"]) is True
            assert LR_CHANNELS_GROUP in hf
            assert f"{LR_CHANNELS_GROUP}/Ft" in hf and f"{LR_CHANNELS_GROUP}/P" in hf
            assert hf[f"{LR_CHANNELS_GROUP}/Ft"].shape == (nq, ref_lr["gvec"].shape[1], n_rmu)
            assert str(hf[LR_CHANNELS_GROUP].attrs["screening_diagrams"]) == ScreeningDiagrams.W_RPA.value
            np.testing.assert_allclose(
                np.asarray(hf[f"{LR_CHANNELS_GROUP}/Ft"]),
                np.asarray(ref_lr["Ft"])[:, :, :n_rmu],
                rtol=1e-13, atol=1e-13,
            )
            np.testing.assert_allclose(
                np.asarray(hf[f"{LR_CHANNELS_GROUP}/P"]),
                np.asarray(ref_lr["P"]),
                rtol=1e-13, atol=1e-13,
            )

        # B. Direct lr_channels.begin fallback from tensors_filename when in-memory bare is empty
        #    AND idempotent overwrite of existing W0_lr on a repeated restart!
        RQS.clear_bare_lr_channels()
        assert RQS.peek_bare_lr_channels() is None
        st_s2b = LC.begin(
            chi0_dev, config=cfg_s2, meta=meta, sym=None,
            centroid_indices=None, wedge=wedge_arg, mesh_xy=mesh,
        )
        assert st_s2b is not None
        LC.finish(st_s2b, W0_dev)
        gw_output.persist_w0_and_head(
            W0_dev,
            tensors_filename=str(tensors_h5),
            head_resolver=_fake_head_resolver(),
            config=cfg_s2,
            meta=meta,
            mesh_xy=mesh,
            head_wings=wings,
            w0_already_written=w0_already_written,
            print_fn=lambda *a, **k: None,
        )
        lr_read = read_lr_channels(str(tensors_h5), mesh=mesh)
        assert lr_read is not None
        np.testing.assert_allclose(
            np.asarray(lr_read["Ft"])[:, :, :n_rmu],
            np.asarray(ref_lr["Ft"])[:, :, :n_rmu],
            rtol=1e-13, atol=1e-13,
        )

    # C. Cross-mesh restart check: written on P=4 (2,2, carrier=16), read back on P=2 (1,2, carrier=14)
    mesh2 = _mesh((1, 2))
    bare_p2 = read_bare_lr_channels(str(tensors_h5), mesh=mesh2)
    assert bare_p2 is not None
    assert bare_p2["mesh_shape"] == (1, 2)
    assert bare_p2["n_rmu"] == n_rmu
    assert bare_p2["F_spill"].shape == (nq, ref_lr["gvec"].shape[1], int(padded_mu_extent(n_rmu, mesh2)))
    assert bare_p2["F_spill"].shape[-1] != carrier  # 14 != 16 verifies cross-mesh repadding
    f_p2 = np.asarray(collectives.restore_from_host(bare_p2["F_spill"]))
    f_p4 = np.asarray(collectives.restore_from_host(rs.bare_lr_channels["F_spill"]))
    np.testing.assert_allclose(f_p2[:, :, :n_rmu], f_p4[:, :, :n_rmu], rtol=1e-14, atol=1e-14)


def test_w28_restart_legacy_bundle_missing_w0lr_bare_warns_loudly_p4(tmp_path, caplog):
    """When neither W0_lr_bare nor tmp/zeta_q.h5 exists on sys_dim in (2, 3),
    lr_channels.begin emits a structured warning (never silent) when write_restart_tensors=True."""
    from common.collectives import device_put_process_local
    from gw import lr_channels as LC
    from gw import restart_q_storage as RQS

    mesh = _mesh((2, 2))
    chi0_dev = device_put_process_local(
        np.zeros((2, 8, 8), dtype=np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    meta = NS(sys_dim=2, n_rmu=8, kgrid=(2, 1, 1), fft_grid=(4, 4, 4), mu_basis=None)
    wedge = ({"q_irr_frac": np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])}, None)

    with RQS.capture_scope():
        cfg_write = NS(
            input_dir=str(tmp_path),
            restart=True,
            write_restart_tensors=True,
            head=NS(mc_average_vcoul_body=False),
        )
        with caplog.at_level(logging.WARNING, logger="gw.lr_channels"):
            caplog.clear()
            got = LC.begin(
                chi0_dev, config=cfg_write, meta=meta, sym=None,
                centroid_indices=None, wedge=wedge, mesh_xy=mesh,
            )
        assert got is None
        assert any("W0_lr long-range channels skipped" in r.message for r in caplog.records)

        # No spurious warning when write_restart_tensors=False
        cfg_nowrite = NS(
            input_dir=str(tmp_path),
            restart=True,
            write_restart_tensors=False,
            head=NS(mc_average_vcoul_body=False),
        )
        with caplog.at_level(logging.WARNING, logger="gw.lr_channels"):
            caplog.clear()
            got2 = LC.begin(
                chi0_dev, config=cfg_nowrite, meta=meta, sym=None,
                centroid_indices=None, wedge=wedge, mesh_xy=mesh,
            )
        assert got2 is None
        assert not caplog.records


def test_w28_restart_persisted_w0lr_transported_by_downfold_and_passes_srlr_p4(
    monkeypatch, tmp_path, caplog,
):
    """End-to-end: restart-persisted W0_lr (without zeta_q.h5) is transported by
    gw.downfold_run.run_downfold onto N_mu_S and passes bse_densify._srlr_terms;
    downfold also warns on missing parent W0_lr and refuses invalid w0_lr_file."""
    from bse import bse_densify as BD
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local, spill_to_host
    from file_io.centroids import write_centroid_file
    from file_io.restart_bundle import read_lr_channels_meta, read_restart_state_from_h5
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import BARE_LR_CHANNELS_GROUP, LR_CHANNELS_GROUP
    from gw import gw_output, head_correction
    from gw import lr_channels as LC
    from gw import restart_q_storage as RQS
    from gw import w_isdf as WI
    from gw.downfold_config import DownfoldConfig
    from gw.downfold_run import run_downfold
    from gw.gw_config import ComputeMode
    from lxkit import memory
    from runtime.padding import padded_mu_extent
    from symmetry_maps import QirrOperator, read_tables
    from tests.unit.test_unit_w23_downfold_engine import (
        _FIXTURE_NA,
        _build_fixture_na_gw_parent,
        _make_orbit_closed_set,
    )
    from tests.unit.test_unit_w24_host_staged_screening import _make_gn_ppm_config
    from wfn_loader import WfnLoader

    mesh = _mesh((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)

    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        bvec = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
        cell_volume = float(wfn.cell_volume)
        kgrid = tuple(int(v) for v in wfn.kgrid)
        sym = wfn.symmetry()
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))

    # 1. Build a parent GW bundle WITHOUT W0_lr and WITHOUT tmp/zeta_q.h5
    parent = _build_fixture_na_gw_parent(
        mesh, tmp_path / "gw_restart_e2e", indices_L=idx_L,
        fit_window=(0, 8, 0, 8),
        include_w0_lr=False, include_head_wings=False,
        exact_g_sphere_v_and_chi0=True,
    )
    bundle_h5 = str(parent["bundle_h5"])
    assert read_lr_channels_meta(bundle_h5, mesh=mesh) is None
    assert not (Path(parent["parent_dir"]) / "tmp" / "zeta_q.h5").exists()

    cent_S_file = tmp_path / "centroids_small_w28.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="w28 small")

    # 2. Downfold on parent WITHOUT W0_lr:
    #    (a) explicit w0_lr_file lacking W0_lr group -> refuses with GATE downfold_w0_lr_file_missing_group
    empty_sidecar = tmp_path / "empty_w0_lr.h5"
    with h5py.File(empty_sidecar, "w"):
        pass
    df_bad_in = tmp_path / "df_bad_sidecar.in"
    df_bad_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {tmp_path / 'out_bad'}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        f"w0_lr_file = {empty_sidecar}\n"
        "band_range = 3:7\n"
    )
    with pytest.raises(ValueError, match="GATE downfold_w0_lr_file_missing_group"):
        run_downfold(DownfoldConfig.from_input_file(str(df_bad_in)), mesh)

    #    (b) parent lacking W0_lr on sys_dim=3 -> emits downfold_missing_w0_lr warning (not silent!)
    df_nolr_in = tmp_path / "df_no_lr.in"
    df_nolr_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {tmp_path / 'out_nolr'}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        "band_range = 3:7\n"
    )
    with caplog.at_level(logging.WARNING, logger="gw.downfold_run"):
        caplog.clear()
        res_nolr = run_downfold(DownfoldConfig.from_input_file(str(df_nolr_in)), mesh)
    assert res_nolr.wrote_w0_lr is False
    assert any("has no W0_lr group" in r.message for r in caplog.records)

    #    And BSE srlr on that bundle raises GATE srlr_downfold with the accurate fix hint
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        mu_S = int(idx_S.shape[0])
        with pytest.raises(ValueError, match="GATE srlr_downfold.*parent GW bundle carries W0_lr"):
            BD._srlr_terms(
                res_nolr.output_file, wfn, sym, NS(sys_dim=3), {},
                coarse_grid=kgrid, fine_grid=(4, 4, 4),
                n_rmu=mu_S, n_rmu_pad=int(padded_mu_extent(mu_S, mesh)),
                mesh_xy=mesh, input_file=str(parent["gw_in"]),
                centroid_frac=idx_S.astype(np.float64) / np.asarray(fft_grid, dtype=np.float64),
            )

    # 3. Now stamp W0_lr_bare into the parent bundle (as Stage 1 open_restart_bundle_v3_session does),
    #    using BGW-wrapped q_irr_frac (matching real gw_jax._resolve_ibz_q_list),
    #    simulate Stage 2 restart=true + write_restart_tensors=true persisting W0_lr,
    #    and verify downfold transports W0_lr and BSE srlr passes!
    from symmetry_maps import QIRR_TABLE_SUFFIX, bgw_integer_q_to_fractional
    q_bgw = np.asarray(bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, kgrid), dtype=np.float64)
    mu_L = int(idx_L.shape[0])
    mu_L_pad = int(padded_mu_extent(mu_L, mesh))
    lr_ref = parent["lr_ref"]
    n_q, n_L, _ = lr_ref["F_bare"].shape
    d_g = np.rint(np.asarray(lr_ref["q_frac"], dtype=np.float64) - q_bgw).astype(np.int32)
    gvec_bgw = np.asarray(lr_ref["gvec"], dtype=np.int32) + d_g[:, None, :]
    F_pad = np.zeros((n_q, n_L, mu_L_pad), dtype=np.complex128)
    F_pad[:, :, :mu_L] = lr_ref["F_bare"]
    F_dev = device_put_process_local(F_pad, NamedSharding(mesh, P(None, None, ("x", "y"))))
    with SlabIO(bundle_h5, mode="a", mesh=mesh) as io:
        io.write_attr(f"V_qmunu{QIRR_TABLE_SUFFIX}/q_irr_frac", q_bgw)
        io.write_attr(f"{BARE_LR_CHANNELS_GROUP}/q_frac", q_bgw)
        io.write_attr(f"{BARE_LR_CHANNELS_GROUP}/bvec", bvec)
        io.write_attr(f"{BARE_LR_CHANNELS_GROUP}/gvec", gvec_bgw)
        io.stamp_dataset_attrs(BARE_LR_CHANNELS_GROUP, {
            "sys_dim": 3, "n_z": 0, "cell_volume": cell_volume, "n_rmu_logical": mu_L,
        })
        io.create_dataset(f"{BARE_LR_CHANNELS_GROUP}/F", shape=(n_q, n_L, mu_L), dtype=np.complex128)
        io.write_slab(f"{BARE_LR_CHANNELS_GROUP}/F", F_dev)

    # Stage 2 restart: fresh capture_scope, no zeta_q.h5
    basis_L = PackedCentroidBasis.build(idx_L, sym, fft_grid, mesh)
    meta_L = NS(
        sys_dim=3, kgrid=kgrid, fft_grid=fft_grid, n_rmu=mu_L, n_rmu_padded=mu_L_pad,
        nspin=1, nspinor=1, nspinor_wfnfile=1, nk_tot=int(np.prod(kgrid)),
        cell_volume=cell_volume, mu_basis=basis_L,
    )
    monkeypatch.setattr(WI, "_w_solve_pref_scalar", lambda _m: float(lr_ref["pref"]))
    with h5py.File(bundle_h5, "r") as hf:
        tbl_v = read_tables(hf, "V_qmunu")

    chi0_pad = np.zeros((n_q, mu_L_pad, mu_L_pad), dtype=np.complex128)
    chi0_pad[:, :mu_L, :mu_L] = lr_ref["chi0"]
    chi0_p = basis_L.pack_operator(device_put_process_local(chi0_pad, NamedSharding(mesh, P(None, "x", "y"))))
    W0_pad = np.zeros((n_q, mu_L_pad, mu_L_pad), dtype=np.complex128)
    W0_pad[:, :mu_L, :mu_L] = parent["W0_q"]
    W0_p = basis_L.pack_operator(device_put_process_local(W0_pad, NamedSharding(mesh, P(None, "x", "y"))))
    W0_op = QirrOperator.from_tables(W0_p, tbl_v.padded(mu_L_pad))

    cfg_r = _make_gn_ppm_config(write_restart_tensors=True)
    cfg_r.input_dir = str(parent["parent_dir"])
    cfg_r.restart = True
    cfg_r.do_screened = True
    cfg_r.compute_mode = ComputeMode.COHSEX
    cfg_r.head = NS(correction=NS(value="full"), mc_average_vcoul_body=False)

    with RQS.capture_scope():
        rs = read_restart_state_from_h5(bundle_h5, mesh)
        assert rs.bare_lr_channels is not None
        RQS.deposit_bare_lr_channels(rs.bare_lr_channels)
        st = LC.begin(
            chi0_p, config=cfg_r, meta=meta_L, sym=sym,
            centroid_indices=idx_L,
            wedge=({"q_irr_frac": q_bgw}, None),
            mesh_xy=mesh, tensors_filename=bundle_h5,
        )
        assert st is not None
        LC.finish(st, W0_p)
        packed_perm, packed_L = basis_L.pack_tables(tbl_v.sym_perm, tbl_v.L_table)
        RQS.deposit_pre_unfold(
            "W0_qmunu", W0_p, n_rmu_logical=mu_L,
            q_irr_frac=q_bgw, irr_idx_q=tbl_v.irr_idx_q,
            sym_idx_q=tbl_v.sym_idx_q, sym_perm=packed_perm,
            L_table=packed_L, n_sym_spatial=tbl_v.n_sym_spatial,
            mu_basis=basis_L,
        )
        gw_output.persist_w0_and_head(
            W0_op,
            tensors_filename=bundle_h5,
            head_resolver=_fake_head_resolver(),
            config=cfg_r,
            meta=meta_L,
            mesh_xy=mesh,
            sym=sym,
            centroid_indices=idx_L,
            w0_already_written=True,
            print_fn=lambda *a, **k: None,
        )

    assert read_lr_channels_meta(bundle_h5, mesh=mesh) is not None

    # 4. Run downfold on the restart-updated parent -> W0_lr transported automatically!
    out_ok = tmp_path / "child_with_restart_w0lr"
    df_ok_in = tmp_path / "df_ok.in"
    df_ok_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_ok}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        "band_range = 3:7\n"
        "downfold_rcond = 1e-8\n"
    )
    res_ok = run_downfold(DownfoldConfig.from_input_file(str(df_ok_in)), mesh)
    assert res_ok.wrote_w0_lr is True
    meta_child = read_lr_channels_meta(res_ok.output_file, mesh=mesh)
    assert meta_child is not None
    assert meta_child["n_mu_logical"] == int(idx_S.shape[0])
    np.testing.assert_allclose(meta_child["P"], lr_ref["P"], rtol=1e-11, atol=1e-12)

    # 5. Verify BSE srlr gate PASSES on the downfolded bundle!
    monkeypatch.setattr(
        head_correction, "resolve_head_S_cart",
        lambda *a, **k: (-np.eye(3, dtype=np.float64), "test"),
    )
    monkeypatch.setattr(
        LC, "fit_model",
        lambda qc, local, Pf, **k: (
            {
                "cF": np.zeros((1, local.shape[1], local.shape[-1]), dtype=np.complex128),
                "r_mu": np.asarray(k["r_mu"], dtype=np.float64),
                "dim": 3,
                "deg": 0,
                "r_fit": float(k["r_fit"]),
            },
            {
                "n_fit": 3, "deg_F": 0, "relres_F": 0.0,
                "deg_P": 1, "deg_P_dir": (0, 0), "relres_P": 0.0,
                "S_fit": -np.eye(3, dtype=np.float64),
            },
        ),
    )
    monkeypatch.setattr(
        LC, "model_P",
        lambda model, qc: np.zeros((len(qc), n_L, n_L), dtype=np.complex128),
    )
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        mu_S = int(idx_S.shape[0])
        A_c, D_c, A_f, D_f = BD._srlr_terms(
            res_ok.output_file, wfn, sym, NS(sys_dim=3), {},
            coarse_grid=kgrid, fine_grid=(4, 4, 4),
            n_rmu=mu_S, n_rmu_pad=int(padded_mu_extent(mu_S, mesh)),
            mesh_xy=mesh, input_file=str(parent["gw_in"]),
            centroid_frac=idx_S.astype(np.float64) / np.asarray(fft_grid, dtype=np.float64),
        )
        assert A_c.shape[0] == int(np.prod(kgrid))
        assert A_f.shape[0] == 64
        assert D_c.shape == (int(np.prod(kgrid)), n_L, n_L)
        assert D_f.shape == (64, n_L, n_L)
