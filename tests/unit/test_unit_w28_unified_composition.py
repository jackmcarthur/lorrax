"""Wave 28 Unified Cross-Wave Composition Integration Tests (P=4).

Verifies that ALL four Wave 28 tracks compose simultaneously on P=4 (2x2 mesh)
under ``LORRAX_REDUCTION_GUARD=raise`` with exact numerical parity:
  1. ``1x psi_parent`` (``psi_mun=None``, ``derive_psi_mun=False``, ``pack_axis(consume=True)``,
     1x ``vacate_psi_faces_for_class2``) from ``ag/w28b-1x-psi-zstore``;
  2. ``DiskPoleSource`` / ``DiskPoleStore`` (0 B host poles, clean scratch unlink) from
     ``ag/w28b-host-poles``;
  3. Lazy ``DiskVStaticSource`` (0 B host V preload for both ``Sigma_x`` and screening),
     POSIX ``pread``/``pwrite`` direct-W0 + prefetch overlap, fast single-rank-0
     ``persist_w0_and_head`` (ZERO second ``SlabIO`` open), and decoupled ``mb=988`` LU
     workspace sizing from ``ag/w28c-dyson-io``;
  4. ``W0_lr_bare`` schema-v3 restart persistence and dressed ``W0_lr`` generation without
     ``tmp/zeta_q.h5`` from ``ag/w28-w0lr-restart-fix``.

Also verifies:
  - Cross-branch reconciliation fixes:
    * ``gw.mpa.sigma._run_subtile_2d_axis_batch`` with ``psi_mun=None`` + rotated Green faces
      (``_shared_proj=False``) + ``DiskPoleSource`` matches 2x reference.
    * POSIX prefetch ``disk_v.basis.pack_operator(..., consume=True)`` on identity
      ``PackedCentroidBasis`` (``is_identity=True``) never deletes its own output.
  - Unified ``MEMORY PLAN`` on Perlmutter ``256 GiB`` ``gpu_ss11`` for BOTH
    ``80 Ry 86,910 P=16`` (GPU <= 50.5 GB < 80%, Host <= 47.0 GB/rank = 188 GB/node < 74%)
    and ``80 Ry 60,000 P=16`` (GPU <= 60 GB, Host <= 47.0 GB/rank, ``min_square_p=9``).
"""
from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace as NS

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from tests.unit.test_unit_w24_host_staged_screening import (  # noqa: E402
    _build_symmetric_crystal_pair,
    _make_gn_ppm_config,
    _mesh4,
)


def _fake_head_resolver(s_cart: np.ndarray):
    class _HeadResolver:
        def at(self, omega):
            return NS(
                omega=complex(omega),
                vc0=complex(1.4, 0.0),
                wcoul0=complex(0.42 if abs(omega) == 0 else 0.88, 0.0),
                S_cart=s_cart if abs(omega) == 0 else None,
                source="w28_unified_test",
                response_kind=None,
            )

    return _HeadResolver()


def _extract_sigma_cube(obj) -> np.ndarray:
    if hasattr(obj, "matrices"):
        return np.stack([np.asarray(jax.device_get(m)) for m in obj.matrices], axis=0)
    return np.asarray(jax.device_get(obj))


def _make_bare_lr_payload(meta, V_q, mesh, rng) -> dict:
    """Build a valid canonical ``W0_lr_bare`` payload matching ``V_q``'s q-wedge."""
    from common.collectives import device_put_process_local, spill_to_host
    from vcoul import lr_channels as vcoul_lr_channels

    q_frac = np.ascontiguousarray(V_q.q_irr_frac, dtype=np.float64)
    bvec = np.diag([0.5, 0.5, 0.25]).astype(np.float64)
    n_z = 1
    ch = vcoul_lr_channels(q_frac, bvec=bvec, sys_dim=2, n_z=n_z)
    gvec = np.ascontiguousarray(ch.gvec, dtype=np.int32)
    nq = int(q_frac.shape[0])
    n_l = int(gvec.shape[1])
    n_rmu = int(meta.n_rmu)
    n_can = int(meta.mu_basis.n_canonical)
    f_arr = np.zeros((nq, n_l, n_can), dtype=np.complex128)
    f_arr[..., :n_rmu] = (
        rng.normal(size=(nq, n_l, n_rmu)) + 1j * rng.normal(size=(nq, n_l, n_rmu))
    ) * 0.002
    f_dev = device_put_process_local(f_arr, NamedSharding(mesh, P(None, None, ("x", "y"))))
    cell_volume = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec)))
    return {
        "F_spill": spill_to_host(f_dev),
        "q_frac": q_frac,
        "bvec": bvec,
        "cell_volume": cell_volume,
        "sys_dim": 2,
        "n_z": n_z,
        "gvec": gvec,
        "n_rmu": n_rmu,
        "device_ids": tuple(int(d.id) for d in np.asarray(mesh.devices).flat),
        "mesh_shape": (int(mesh.shape["x"]), int(mesh.shape["y"])),
    }


def test_w28_unified_1x_psi_disk_v_disk_poles_w0lr_fast_persist_p4(monkeypatch, tmp_path):
    """All four Wave 28 features composed simultaneously on P=4 with exact parity vs 2x RAM reference."""
    import contextlib

    from common import collectives
    from ffi import fft as F
    from file_io import slab_io
    from file_io.commit_state import COMMIT_STATE
    from file_io.restart_bundle import (
        is_disk_v_source,
        load_restart_state_from_h5,
        open_restart_bundle_v3_session,
        read_lr_channels,
    )
    from file_io.tagged_arrays import BARE_LR_CHANNELS_GROUP, LR_CHANNELS_GROUP
    from gw import cohsex_sigma, gw_init, gw_output, restart_q_storage
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid
    from gw.restart_q_storage import resolve_restart_q_storage_for_run
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        screening_requests_for,
    )
    from gw.wavefunction_bundle import (
        build_packed_parent_green_carrier,
        wavefunctions_face_from_restart,
    )
    from lxkit import memory as _lx_mem

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(_lx_mem, "room", lambda **kw: 4.0e9)
    monkeypatch.setenv("LORRAX_DISK_POLES", "1")

    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=28901)["ibz"]
    wfns_2x, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    assert not meta.mu_basis.is_identity, "Expected non-identity packed basis for IBZ crystal"
    meta.sys_dim = 2
    meta.cell_volume = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(np.diag([0.5, 0.5, 0.25]))))

    rng = np.random.default_rng(28902)
    run_dir = tmp_path / "unified_run"
    tmp_dir = run_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tensors_h5 = tmp_dir / f"isdf_tensors_{int(meta.n_rmu)}.h5"
    assert not (tmp_dir / "zeta_q.h5").exists()

    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.input_dir = str(run_dir)
    cfg.restart = True
    cfg.do_screened = True

    # ------------------------------------------------------------------
    # Stage 1: Write schema-v3 restart bundle with V_q (IBZ) + psi_parent_y + W0_lr_bare
    # ------------------------------------------------------------------
    bare_lr = _make_bare_lr_payload(meta, V_q, mesh, rng)
    psi_can = meta.mu_basis.unpack_axis(wfns_2x.green_parent.psi_nmu, 3, consume=False)
    res_q = resolve_restart_q_storage_for_run(
        cfg, sym=sym, centroid_indices=cidx, lattice=meta.mu_basis.lattice,
        print_fn=lambda *a, **k: None, context="w28 unified test",
    )
    with restart_q_storage.capture_scope():
        restart_q_storage.deposit_pre_unfold(
            "V_qmunu", V_q.values, n_rmu_logical=int(meta.n_rmu),
            q_irr_frac=V_q.q_irr_frac, irr_idx_q=V_q.irr_idx,
            sym_idx_q=V_q.sym_idx, sym_perm=V_q.sym_perm,
            L_table=V_q.L_table, n_sym_spatial=V_q.n_sym_spatial,
            mu_basis=meta.mu_basis,
        )
        cap_v = restart_q_storage.take_pre_unfold("V_qmunu")
    qirr_v = res_q.with_capture(cap_v)
    sess = open_restart_bundle_v3_session(
        str(tensors_h5),
        n_rmu_logical=int(meta.n_rmu),
        V_qmunu=V_q.values,
        enk_full=wfns_2x.enk,
        psi_parent_y=psi_can,
        parent_k_rows=wfns_2x.green_parent.plan.parent_full_rows,
        psi_layout=wfns_2x.layout,
        init_W0=True,
        mesh=mesh,
        kgrid=tuple(int(v) for v in meta.kgrid),
        band_slices=wfns_2x.slices,
        qirr=qirr_v,
        bare_lr_channels=bare_lr,
    )
    sess.close()

    with h5py.File(tensors_h5, "r") as hf:
        assert int(hf[COMMIT_STATE][0]) == 1
        assert BARE_LR_CHANNELS_GROUP in hf
        assert LR_CHANNELS_GROUP not in hf
        assert bool(hf["W0_qmunu"].attrs["W0_ready"]) is False

    # ------------------------------------------------------------------
    # Stage 2A: Reference 2x psi_parent + resident V_q + in-RAM poles + W0_lr
    # ------------------------------------------------------------------
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)
    omega_grid_ry = np.linspace(-0.2, 0.2, 5, dtype=np.float64)
    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns_2x, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        sig_x_ref = np.asarray(jax.device_get(
            cohsex_sigma.compute_sigma_x(wfns_2x, V_q, meta, mesh)
        ))

        V_ref_spill = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False),
        )
        plan_ref = ScreeningHostStagingPlan(
            mode="host_staged", dyson_tier=2,
            disk_backed_w0=False, disk_backed_v=False, disk_backed_poles=False,
            reason="w28_unified_ref",
            resident_peak_bytes=0.0, staged_peak_bytes=0.0,
            dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
        )
        with restart_q_storage.capture_scope():
            restart_q_storage.deposit_bare_lr_channels(bare_lr)
            W_ref = compute_screening_host_staged(
                wfns_2x, V_ref_spill, reqs, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=plan_ref, release_v=True, release_w0=False,
                tensors_filename=None, print_fn=lambda *a, **k: None,
            )
            lr_ref = restart_q_storage.take_lr_channels()
            assert lr_ref is not None
            lr_ref_ft = np.asarray(jax.device_get(lr_ref["Ft"]))[..., : int(meta.n_rmu)]
            lr_ref_P = np.asarray(lr_ref["P"])

        sig_c_ref = _extract_sigma_cube(compute_sigma_c_ppm_omega_grid(
            wfns_2x, W_ref["ppm_prefitted"], meta, mesh,
            ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
            ansatz="gn_ppm", screening_diagrams=cfg.screening.diagrams,
            omega_grid_ry=omega_grid_ry, consume_ppm=True,
            print_fn=lambda *a, **k: None,
        ).sigma_c_kij)

        # ------------------------------------------------------------------
        # Stage 2B: UNIFIED path — 1x psi_parent + lazy DiskVStaticSource +
        #   DiskPoleSource + POSIX direct-W0/prefetch + W0_lr_bare + fast persist_w0
        # ------------------------------------------------------------------
        with restart_q_storage.capture_scope():
            assert restart_q_storage.peek_bare_lr_channels() is None
            rs = load_restart_state_from_h5(
                str(tensors_h5), mesh,
                band_slices=wfns_2x.slices,
                n_rmu_logical=int(meta.n_rmu),
                retain_v_wedge=True,
                return_v_host_spill=False,
                lazy_disk_v=True,
                derive_psi_mun=False,
            )
            assert rs.psi_mun_parent is None, "1x psi_parent must omit psi_mun_parent"
            assert is_disk_v_source(rs.V_qmunu.values), "Expected lazy DiskVStaticSource"
            assert rs.bare_lr_channels is not None
            assert isinstance(rs.bare_lr_channels["F_spill"], collectives.HostSpill)
            restart_q_storage.deposit_bare_lr_channels(rs.bare_lr_channels)

            # Pack 1x psi_nmu with consume=True and bind packed basis to lazy DiskVStaticSource
            psi_nmu_pk = meta.mu_basis.pack_axis(rs.psi_nmu_parent, 3, consume=True)
            assert rs.psi_nmu_parent.is_deleted()
            wfns_1x = wavefunctions_face_from_restart(
                None, None, layout=rs.layout, enk_full=rs.enk_full,
                slices=wfns_2x.slices, mesh_xy=mesh,
            )
            carrier_1x = build_packed_parent_green_carrier(
                wfns_1x, psi_nmu_pk, None,
                plan=wfns_2x.green_parent.plan, mesh_xy=mesh,
            )
            wfns_1x = dataclasses.replace(wfns_1x, green_parent=carrier_1x)
            assert wfns_1x.green_parent.psi_mun is None

            q_tables = dict(
                q_irr_frac=V_q.q_irr_frac, irr_idx=V_q.irr_idx,
                sym_idx=V_q.sym_idx, sym_perm=V_q.sym_perm,
                L_table=V_q.L_table, n_sym_spatial=V_q.n_sym_spatial,
                full_rows=V_q.full_rows,
            )
            V_lazy_op = gw_init._coulomb_on_wedge(
                rs.V_qmunu.values, q_tables=q_tables, meta=meta, consume=True,
            )
            assert is_disk_v_source(V_lazy_op.values)

            # 1) Bare exchange Sigma_x with BOTH psi_mun=None AND lazy DiskVStaticSource
            sig_x_uni = np.asarray(jax.device_get(
                cohsex_sigma.compute_sigma_x(wfns_1x, V_lazy_op, meta, mesh)
            ))
            assert float(np.max(np.abs(sig_x_uni - sig_x_ref))) < 1e-12

            # 2) Screening with 1x psi + DiskVStaticSource + POSIX direct-W0/prefetch +
            #    DiskPoleSource + W0_lr_bare + forced 1x vacate_psi_faces_for_class2
            from gw import screening as screening_mod

            orig_vacate = screening_mod.vacate_psi_faces_for_class2
            vacated_events: list[tuple[str, bool]] = []

            @contextlib.contextmanager
            def _forced_vacate(*a, **kw):
                kw["_force"] = True
                with orig_vacate(*a, **kw) as did_vacate:
                    vacated_events.append((str(kw.get("stage_label", "")), bool(did_vacate)))
                    assert wfns_1x.green_parent.psi_nmu is None
                    assert wfns_1x.green_parent.psi_mun is None
                    yield did_vacate

            plan_uni = ScreeningHostStagingPlan(
                mode="host_staged", dyson_tier=2,
                disk_backed_w0=True, disk_backed_v=True, disk_backed_poles=True,
                reason="w28_unified_all",
                resident_peak_bytes=0.0, staged_peak_bytes=0.0,
                dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
            )
            monkeypatch.setattr(screening_mod, "vacate_psi_faces_for_class2", _forced_vacate)
            try:
                W_uni = compute_screening_host_staged(
                    wfns_1x, V_lazy_op, reqs, quad=quad, e_ref=e_ref, sym=sym,
                    centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                    host_plan=plan_uni, release_v=True, release_w0=False,
                    tensors_filename=str(tensors_h5),
                    run_dir=str(run_dir),
                    _force_posix_io=True,
                    print_fn=lambda *a, **k: None,
                )
            finally:
                monkeypatch.setattr(screening_mod, "vacate_psi_faces_for_class2", orig_vacate)
            assert len(vacated_events) >= 2 and all(did for _, did in vacated_events)
            assert wfns_1x.green_parent.psi_nmu is not None
            assert wfns_1x.green_parent.psi_mun is None
            assert W_uni.get("_w0_flushed_to_disk") is True
            assert W_uni.get("_w0_direct_streamed") is True
            assert W_uni.get("_v_disk_backed") is True
            ppm_uni = W_uni["ppm_prefitted"]
            assert ppm_uni.disk_pole_store is not None
            assert ppm_uni.B_q is None and ppm_uni.Omega_q is None
            scratch_poles_path = ppm_uni.disk_pole_store.path
            assert os.path.exists(scratch_poles_path)

            # 3) Fast rank-0 persist_w0_and_head with ZERO SlabIO opens (writes W0_lr + head + route)
            slab_opens: list = []
            orig_slab_init = slab_io.SlabIO.__init__

            def _spy_slab_open(self, *a, **kw):
                slab_opens.append((a, kw))
                return orig_slab_init(self, *a, **kw)

            s_cart = np.eye(3, dtype=np.complex128) * 0.65
            n_pk = int(meta.mu_basis.n_packed)
            wing_L_pk = rng.normal(size=(3, n_pk)) + 1j * rng.normal(size=(3, n_pk))
            wing_R_pk = rng.normal(size=(n_pk, 3)) + 1j * rng.normal(size=(n_pk, 3))

            monkeypatch.setattr(slab_io.SlabIO, "__init__", _spy_slab_open)
            try:
                persisted = gw_output.persist_w0_and_head(
                    W_uni["static"],
                    tensors_filename=str(tensors_h5),
                    head_resolver=_fake_head_resolver(s_cart),
                    config=cfg,
                    meta=meta,
                    mesh_xy=mesh,
                    sym=sym,
                    centroid_indices=cidx,
                    head_wings={"S_direct": s_cart, "L": wing_L_pk, "R": wing_R_pk},
                    w0_already_written=True,
                    stamp_route=True,
                    print_fn=lambda *a, **k: None,
                )
            finally:
                monkeypatch.setattr(slab_io.SlabIO, "__init__", orig_slab_init)

            assert persisted is True
            assert slab_opens == [], f"Expected ZERO SlabIO opens on fast persist_w0, got {slab_opens}"

            # Verify persisted HDF5 carries W0_qmunu + W0_lr + head + route with exact parity
            with h5py.File(tensors_h5, "r") as hf:
                assert int(hf[COMMIT_STATE][0]) == 1
                assert bool(hf["W0_qmunu"].attrs["W0_ready"]) is True
                assert str(hf.attrs["gw_compute_mode"]) == str(cfg.compute_mode.value)
                assert str(hf.attrs["gw_screening_diagrams"]) == str(cfg.screening.diagrams.value)
                assert LR_CHANNELS_GROUP in hf
                assert str(hf[LR_CHANNELS_GROUP].attrs["screening_diagrams"]) == str(cfg.screening.diagrams.value)
            lr_disk = read_lr_channels(str(tensors_h5), mesh=mesh)
            assert lr_disk is not None
            lr_disk_ft = np.asarray(jax.device_get(lr_disk["Ft"]))[..., : int(meta.n_rmu)]
            assert float(np.max(np.abs(lr_disk_ft - lr_ref_ft))) < 1e-12
            assert float(np.max(np.abs(np.asarray(lr_disk["P"]) - lr_ref_P))) < 1e-12

            # 4) Correlated Sigma_c via DiskPoleSource + 1x psi_parent (2D sub-tile axis + cleanup)
            from gw.mpa import sigma as mpa_sigma

            orig_choose = mpa_sigma.choose_sigma_pole_slabs
            subtile_plans: list = []

            def _force_2d_choose(*a, **kw):
                kw["_force_subtile_2d"] = (2, 2)
                pl = orig_choose(*a, **kw)
                subtile_plans.append(pl)
                return pl

            monkeypatch.setattr(mpa_sigma, "choose_sigma_pole_slabs", _force_2d_choose)
            try:
                sig_c_uni = _extract_sigma_cube(compute_sigma_c_ppm_omega_grid(
                    wfns_1x, ppm_uni, meta, mesh,
                    ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                    ansatz="gn_ppm", screening_diagrams=cfg.screening.diagrams,
                    omega_grid_ry=omega_grid_ry,
                    consume_ppm=True,
                    print_fn=lambda *a, **k: None,
                ).sigma_c_kij)
            finally:
                monkeypatch.setattr(mpa_sigma, "choose_sigma_pole_slabs", orig_choose)
            assert subtile_plans and subtile_plans[0] is not None and subtile_plans[0].is_2d_axis
            assert not os.path.exists(scratch_poles_path), "DiskPoleStore scratch must unlink after consume"
            assert float(np.max(np.abs(sig_c_uni - sig_c_ref))) < 1e-11


def test_w28_unified_reconciliation_rotated_1x_subtile_and_identity_disk_v_p4(monkeypatch, tmp_path):
    """Regression guard for cross-branch fixes:
    1. ``mpa.sigma._run_subtile_2d_axis_batch`` with ``psi_mun=None`` + rotated Green faces
       (``_shared_proj=False``) + ``DiskPoleSource`` matches 2x reference.
    2. POSIX ``DiskVStaticSource`` / ``_read_static_v_q`` with identity ``PackedCentroidBasis``
       (``is_identity=True``) preserves its returned array without use-after-delete.
    """
    from common import collectives
    from ffi import fft as F
    from file_io.restart_bundle import DiskVStaticSource
    from gw import cohsex_sigma, restart_q_storage
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        screening_requests_for,
    )
    from lxkit import memory as _lx_mem
    from tests.unit.test_unit_w25_host_ram_and_rocm import _write_v_qmunu_h5

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(_lx_mem, "room", lambda **kw: 4.0e9)
    monkeypatch.setenv("LORRAX_DISK_POLES", "1")

    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=28911)
    # Part A: Identity basis (nosym crystal) + POSIX DiskVStaticSource screening & Sigma_x
    fx_id = pair["nosym"]
    wfns_id, meta_id, sym_id, V_id, cidx_id = (
        fx_id["wfns"], fx_id["meta"], fx_id["sym"], fx_id["V_q"], fx_id["cidx"]
    )
    assert meta_id.mu_basis.is_identity, "Expected identity basis for nosym crystal"
    h5_id = tmp_path / "identity_disk_v.h5"
    _write_v_qmunu_h5(str(h5_id), V_id, meta_id, mesh, tag_ibz=False)
    n_can = int(meta_id.mu_basis.n_canonical)
    nq = int(V_id.values.shape[0])
    disk_v_id = DiskVStaticSource(
        path=str(h5_id), dataset_name="V_qmunu",
        shape=(nq, n_can, n_can), dtype=np.complex128,
        mesh_xy=mesh, mu_logical=int(meta_id.n_rmu), n_can=n_can,
        disk_rows=tuple(range(nq)), mu_basis=meta_id.mu_basis,
    )
    V_id_lazy = dataclasses.replace(V_id, values=disk_v_id)
    wfns_id_1x = dataclasses.replace(
        wfns_id, green_parent=dataclasses.replace(wfns_id.green_parent, psi_mun=None),
    )
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.do_screened = True
    cfg.restart = True
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)

    with F.xla_reference():
        sig_x_ref = np.asarray(jax.device_get(
            cohsex_sigma.compute_sigma_x(wfns_id, V_id, meta_id, mesh)
        ))
        sig_x_lazy = np.asarray(jax.device_get(
            cohsex_sigma.compute_sigma_x(wfns_id_1x, V_id_lazy, meta_id, mesh)
        ))
        assert float(np.max(np.abs(sig_x_lazy - sig_x_ref))) < 1e-12

        quad, e_ref = build_static_quadrature(
            wfns_id_1x, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        plan_id = ScreeningHostStagingPlan(
            mode="host_staged", dyson_tier=2,
            disk_backed_w0=True, disk_backed_v=True, disk_backed_poles=True,
            reason="w28_identity_posix",
            resident_peak_bytes=0.0, staged_peak_bytes=0.0,
            dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
        )
        with restart_q_storage.capture_scope():
            W_id = compute_screening_host_staged(
                wfns_id_1x, V_id_lazy, reqs, quad=quad, e_ref=e_ref, sym=sym_id,
                centroid_indices=cidx_id, config=cfg, meta=meta_id, mesh_xy=mesh,
                host_plan=plan_id, release_v=True, release_w0=False,
                tensors_filename=str(h5_id), run_dir=str(tmp_path),
                _force_posix_io=True, print_fn=lambda *a, **k: None,
            )
        assert W_id.get("_v_disk_backed") is True
        assert W_id["ppm_prefitted"].disk_pole_store is not None

        # Part B: Rotated Green faces (_shared_proj=False) with psi_mun=None + DiskPoleSource
        # Exercises mpa.sigma._run_subtile_2d_axis_batch explicit-proj 1x path!
        # Use IBZ fixture (has symmetry orbit cuts so 2D sub-tile (2, 2) triggers cleanly).
        fx_ibz = pair["ibz"]
        wfns_2x, meta_ibz, sym_ibz, V_ibz, cidx_ibz = (
            fx_ibz["wfns"], fx_ibz["meta"], fx_ibz["sym"], fx_ibz["V_q"], fx_ibz["cidx"]
        )
        quad_ibz, e_ref_ibz = build_static_quadrature(
            wfns_2x, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        V_ibz_sp = dataclasses.replace(
            V_ibz, values=collectives.spill_to_q_host(V_ibz.values, delete=False),
        )
        plan_poles = ScreeningHostStagingPlan(
            mode="host_staged", dyson_tier=2,
            disk_backed_w0=False, disk_backed_v=False, disk_backed_poles=True,
            reason="w28_rot_1x_poles",
            resident_peak_bytes=0.0, staged_peak_bytes=0.0,
            dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
        )
        with restart_q_storage.capture_scope():
            W_ibz = compute_screening_host_staged(
                wfns_2x, V_ibz_sp, reqs, quad=quad_ibz, e_ref=e_ref_ibz, sym=sym_ibz,
                centroid_indices=cidx_ibz, config=cfg, meta=meta_ibz, mesh_xy=mesh,
                host_plan=plan_poles, release_v=True, release_w0=True,
                run_dir=str(tmp_path), print_fn=lambda *a, **k: None,
            )
        ppm_ibz = W_ibz["ppm_prefitted"]
        assert ppm_ibz.disk_pole_store is not None

        # Distinct rotated green_left / green_right so _shared_proj is False
        g_left_rot = 0.9 * wfns_2x.green_parent.psi_mun
        g_right_rot = 1.1 * wfns_2x.green_parent.psi_nmu
        wfns_rot_2x = dataclasses.replace(
            wfns_2x,
            green_parent=dataclasses.replace(
                wfns_2x.green_parent, green_left=g_left_rot, green_right=g_right_rot,
            ),
        )
        wfns_rot_1x = dataclasses.replace(
            wfns_2x,
            green_parent=dataclasses.replace(
                wfns_2x.green_parent,
                psi_mun=None,
                green_left=0.9 * wfns_2x.green_parent.psi_nmu,
                green_right=g_right_rot,
            ),
        )
        omega_grid_ry = np.linspace(-0.2, 0.2, 3, dtype=np.float64)
        from gw.mpa import sigma as mpa_sigma

        orig_choose = mpa_sigma.choose_sigma_pole_slabs
        rot_plans: list = []

        def _force_2d_rot(*a, **kw):
            kw["_force_subtile_2d"] = (2, 2)
            pl = orig_choose(*a, **kw)
            rot_plans.append(pl)
            return pl

        monkeypatch.setattr(mpa_sigma, "choose_sigma_pole_slabs", _force_2d_rot)
        try:
            sig_rot_2x = _extract_sigma_cube(compute_sigma_c_ppm_omega_grid(
                wfns_rot_2x, ppm_ibz, meta_ibz, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=cfg.screening.diagrams,
                omega_grid_ry=omega_grid_ry, consume_ppm=False,
                print_fn=lambda *a, **k: None,
            ).sigma_c_kij)
            sig_rot_1x = _extract_sigma_cube(compute_sigma_c_ppm_omega_grid(
                wfns_rot_1x, ppm_ibz, meta_ibz, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=cfg.screening.diagrams,
                omega_grid_ry=omega_grid_ry, consume_ppm=True,
                print_fn=lambda *a, **k: None,
            ).sigma_c_kij)
        finally:
            monkeypatch.setattr(mpa_sigma, "choose_sigma_pole_slabs", orig_choose)
            if W_id["ppm_prefitted"].disk_pole_store is not None:
                W_id["ppm_prefitted"].disk_pole_store.release()
        assert len(rot_plans) == 2 and all(pl is not None and pl.is_2d_axis for pl in rot_plans)
        assert float(np.max(np.abs(sig_rot_1x - sig_rot_2x))) < 1e-11


def test_w28_unified_memory_plan_80ry_86k_and_60k_p16_gpu_ss11():
    """Unified MEMORY PLAN on 256 GiB gpu_ss11: 80 Ry 86.9k & 60k P=16 GPU+Host targets."""
    from common.memory_plan import build_gw_memory_plan
    from distrib_la._cusolvermp import lu_layout, lu_one_tile

    # Verify decoupled mb=988 LU sizing (no NVIDIA mb=1024 cliff) is active in unified tree.
    one_t = lu_one_tile(86912, 4, 4, room=16 << 30)
    side, mb, nb = lu_layout(86912, 4, 4, room=16 << 30, one_tile=one_t)
    assert not one_t and mb == nb == 988 and side // 4 == 21736

    # 1. 80 Ry 86,910 P=16 on 256 GiB gpu_ss11 (restart=True, linalg="distributed")
    common_80 = dict(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032,
        nspinor=1, mesh_shape=(4, 4), budget_bytes=63.4e9, ngkmax=45000,
        fft_grid=(120, 120, 120), kgrid=(3, 3, 1), compute_mode="gn_ppm",
        linalg="distributed", host_budget_bytes=None,
    )
    p86_restart = build_gw_memory_plan(**common_80, n_mu=86910, restart=True)
    F1_86 = 16.0 * 5.0 * 20032.0 * 86910.0 / 16.0
    QM_86 = 5.0 * (16.0 * (86910.0 ** 2) / 16.0)
    assert p86_restart.min_square_p == 16
    assert p86_restart.peak_bytes <= 50.5e9, f"86.9k GPU peak {p86_restart.peak_bytes/1e9:.2f} GB > 50.5 GB"
    assert p86_restart.peak_bytes / 63.4e9 < 0.80
    assert p86_restart.host_peak_bytes <= 47.0e9, f"86.9k Host peak {p86_restart.host_peak_bytes/1e9:.2f} GB > 47.0 GB"
    assert 4.0 * p86_restart.host_peak_bytes <= 188.0e9
    assert (4.0 * p86_restart.host_peak_bytes) / (256.0 * (1 << 30)) < 0.74
    assert "1*psi" in p86_restart.stages[0].bottleneck
    assert p86_restart.stages[0].peak_bytes == pytest.approx(F1_86, rel=1e-3)
    assert {"DiskPoleSource", "disk-V", "direct-W0"}.issubset(set(p86_restart.host_policies))
    assert p86_restart.stages[2].host_peak_bytes == pytest.approx(9.0e9 + QM_86, rel=1e-3)
    assert p86_restart.stages[3].host_peak_bytes == pytest.approx(9.0e9, rel=1e-3)

    # 2. 80 Ry 86,910 P=16 fresh: verify Stage 2 F-vacate charges FULL +F1 (not 0.5*F1) on Host!
    p86_fresh = build_gw_memory_plan(**common_80, n_mu=86910, restart=False)
    assert p86_fresh.peak_bytes <= 50.5e9
    assert "F vacated" in p86_fresh.stages[1].bottleneck
    # Stage 2 Host peak includes HOST_BASE (9 GB) + QM (37.77 GB) + psi_during_fac + full F1 (8.71 GB)
    assert p86_fresh.stages[1].host_peak_bytes >= 9.0e9 + QM_86 + F1_86 - 1e6

    # 3. 80 Ry 60,000 P=16 on 256 GiB gpu_ss11 (fresh and restart)
    F1_60 = 16.0 * 5.0 * 20032.0 * 60000.0 / 16.0
    for rst in (False, True):
        p60 = build_gw_memory_plan(**common_80, n_mu=60000, restart=rst)
        assert p60.min_square_p == 9
        assert p60.peak_bytes <= 60.0e9, f"60k (restart={rst}) GPU peak {p60.peak_bytes/1e9:.2f} GB > 60 GB"
        assert p60.host_peak_bytes <= 47.0e9, f"60k (restart={rst}) Host peak {p60.host_peak_bytes/1e9:.2f} GB > 47 GB"
        assert 4.0 * p60.host_peak_bytes <= 188.0e9
        assert "1*psi" in p60.stages[0].bottleneck
        assert p60.stages[0].peak_bytes == pytest.approx(F1_60, rel=1e-3)
