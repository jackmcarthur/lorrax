"""Wave 27G Builder 2 unit & parity tests on P=4 CPU (`LORRAX_REDUCTION_GUARD=raise`):

1. Eager `q=0` head-wing fold on GPU during 1-q host-staged screening:
   - Exact `< 1e-13` parity on `S_cart`, `vc0`, `wcoul0`, and metallic `static_kappa2`
     for both insulator (`fold_scale=None` and non-trivial `fold_scale`) and metal
     vs legacy `W0_gamma`/`W_probe_gamma` + `finalize_screening_head`.
   - Verifies `0 B` `_gamma_rows` retention and zero `slice_host_spill` /
     `fold_cartesian_head_wings_sharded` calls inside `finalize_screening_head`.
   - Verifies `_screening_host_bytes(..., eager_head_fold=True)` drops `-2*M` and
     the updated `dyson_t2` formula (`max(4*M + lu_t2, 4*M + 256 MiB)` static,
     `5*M + lu_t2` probe).
2. `should_vacate_psi_faces_for_class2` & `vacate_psi_faces_for_class2`:
   - Predicate guards (GPU, square mesh, `green_left_active=False`, `layout="face"`,
     `0.85 * budget` trigger, host RAM headroom `>= F/2`).
   - Live 4-device vacate: `psi_mun` deleted (0 B host), `psi_nmu` spilled via
     `spill_to_host(..., delete=True)`, both restored bit-identically (`0.0` max abs
     diff) with canonical specs, including on inner exception and via
     `Wavefunctions(green_parent=...)`.
3. `hl_ppm` P0-1: `screening_host_staging_plan`, `screening_host_staging_plan_for_run`,
   and `build_gw_memory_plan` price `n_q_eff = nk_full` (not `Q_ibz`).
4. `cohsex` P0-2: `compute_screening_model(COHSEX, _force_host_staged=True)` keeps
   `W_by_role["static"]` as `QirrOperator(values=QHostSpill)` with zero
   `restore_any_host_spill` calls, `< 1e-13` parity vs resident, and eager `q=0`
   head-wing fold support.
5. `QSGW` P0-3 + P1-3, `x_only` `restart=True` P1-6, and `gw_init` `host_passes` `n_r_passes=1`:
   - `_should_return_v_host_spill` / `_should_return_v_host_spill_restart` return `True`
     for `QPSolver.SELF_CONSISTENT` (`GN_PPM`/`HL_PPM`/`COHSEX`, not `MPA`).
   - `_should_return_v_host_spill_restart` for `X_ONLY` checks `qm_bytes + face_bytes > budget`.
   - `_solve_qp_stage` leaves `QHostSpill` `V_q` on host entering `run_sc_driver`.
   - `sc_iteration._evaluate_sc_map` handles `ComputeMode.COHSEX`, avoids stale deleted
     `V_q` reference, and calls `runtime.release_stage_caches()`.
6. `memory_plan` sync:
   - `80 Ry` `86,910` `P=16` (`budget = 63.4 GB`) fits cleanly UNDER `63.4 GB`
     (`min_square_p == 16`), with eager head fold (`-2*M` host), Stage 2 `eigh`
     `F` vacate (`-17.41 GB`), Stage 3 `W` Dyson `F` vacate gated by host headroom,
     and `QSGW` `v_host_staged` parity.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape((2, 2)), ("x", "y"))


def _make_cfg(
    mode,
    *,
    head_correction=None,
    qp_solver=None,
    omega_p: float = 1.0,
    write_restart_tensors: bool = False,
):
    from gw.gw_config import (
        DynamicSigmaConfig, HeadConfig, HeadCorrection, MPAConfig, PPMConfig,
        QPSolver, ScreeningDiagrams,
    )
    from gw.minimax_screening import MinimaxConfig

    hc = HeadCorrection.FULL if head_correction is None else head_correction
    solver = QPSolver.ONE_SHOT_DFT if qp_solver is None else qp_solver
    return NS(
        compute_mode=mode,
        qp_solver=solver,
        write_restart_tensors=bool(write_restart_tensors),
        sys_dim=3,
        do_G0=False,
        bispinor=False,
        bispinor_gw="bare_transverse",
        self_consistent=(solver is QPSolver.SELF_CONSISTENT),
        ppm=PPMConfig(
            model="gn",
            omega_p=float(omega_p),
            fallback_omega=1.0,
            head_omega_h_ry=None,
            invalid_mode="static_limit",
        ),
        sigma=DynamicSigmaConfig(
            omega_min_ev=-5.0,
            omega_max_ev=5.0,
            omega_step_ev=0.5,
            regularization_ev=0.4,
            window_edge_factor=1.5,
            sigma_at_dft_energies=True,
            quadrature_eps=1e-4,
        ),
        mpa=MPAConfig(
            n_poles=1,
            sampling_alpha=None,
            sampling_alpha_provenance="default",
            sampling_schedule="nested",
            pole_solver="loewner",
            varpi_near_ry=0.1,
            varpi_far_ry=1.0,
            metal_origin_shift_ry=None,
            pole_batch_size=4,
        ),
        minimax_config=MinimaxConfig(target_error=1e-5),
        screening=NS(
            diagrams=ScreeningDiagrams.W_RPA,
            source="compute",
            coarsen_extreme_tails=True,
        ),
        backend=NS(
            w_dyson_solver="local",
            distrib_la_batched_route="batch_reshard",
        ),
        head=HeadConfig(
            correction=hc,
            dense_file="",
            drude_gamma0_ev=0.0,
            drude_gamma_width_ev=1.0,
            wcoul0_source="s_tensor",
            wcoul0_eta=0.0,
            vhead=None,
            whead_0freq=None,
            whead_imfreq=None,
            mc_average_vcoul_body=False,
            bgw_metal_q0_treatment="exact",
            bgw_metal_q0_vector=(0.0, 0.0, 0.0),
            mc_average_placement="off",
            mc_average_placement_vcoul=None,
            head_minibz_average=False,
            bare_coulomb_cutoff=None,
            zeta_cutoff=None,
            use_bgw_vcoul=False,
            bgw_vcoul_file=None,
            bgw_vcoul_sym_wfn=None,
        ),
        debug=NS(
            gn_ppm_coarsen_extreme_tails=True,
            odd_sigma_zero_d_reference=False,
        ),
    )


def _build_small_crystal(
    mesh: Mesh,
    *,
    trs_allowed: bool = True,
    seed: int = 27001,
    nb_full: int = 6,
    nb_sig: int = 4,
    n_occ: int = 2,
):
    """Compact 4-device crystal fixture (`kgrid=(2,2,1)`, `fft_grid=(2,2,2)`, `mu=8`)."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import QirrOperator, SymMaps

    rng = np.random.default_rng(seed)
    kgrid = (2, 2, 1)
    fft_grid = (2, 2, 2)
    nk = int(np.prod(kgrid))
    logical_mu = int(np.prod(fft_grid))  # 8 centroids -> local_rows=4 on (2,2)
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)
    kfull = np.stack(np.unravel_index(np.arange(nk), kgrid), 1) / np.asarray(kgrid, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.int32)[None, :, :]
    bvec = np.diag([0.5, 0.5, 0.5])
    avec = np.diag([2.0 * np.pi / 0.5] * 3)

    wfn = NS(
        kpoints=kfull,
        kgrid=kgrid,
        fft_grid=fft_grid,
        nspin=1,
        nspinor=1,
        n_sym=1,
        ntran=1,
        sym_matrices=eye3,
        translations=np.zeros((1, 3), dtype=np.float64),
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        bvec=bvec,
        blat=1.0,
        avec=avec,
        alat=1.0,
        celvol=float(abs(np.linalg.det(avec))),
        cell_volume=float(abs(np.linalg.det(avec))),
        bdot=bvec @ bvec.T,
        adot=avec @ avec.T,
        nbands=nb_full,
        nk=nk,
        nkpts=nk,
        trs_holds=bool(trs_allowed),
    )
    sym = SymMaps(wfn)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=1,
        parent_k_frac=kfull, layout=basis.layout,
    )

    psi_can = (
        rng.normal(size=(nk, nb_full, 1, logical_mu))
        + 1j * rng.normal(size=(nk, nb_full, 1, logical_mu))
    ) / np.sqrt(logical_mu * nb_full)
    if trs_allowed:
        psi_can = psi_can.real.astype(np.complex128)
    psi_pk = basis.pack_host(psi_can, axis=3)

    base_e = np.concatenate([
        np.linspace(-0.85, -0.35, n_occ),
        np.linspace(0.35, 1.25, nb_full - n_occ),
    ])
    e_full = np.stack([
        base_e + 0.05 * np.cos(2.0 * np.pi * kfull[ik, 0]) + 0.03 * np.cos(2.0 * np.pi * kfull[ik, 1])
        for ik in range(nk)
    ], axis=0)
    f_full = np.zeros_like(e_full)
    f_full[:, :n_occ] = 1.0

    nmu = device_put_process_local(psi_pk, NamedSharding(mesh, P(None, "x", None, "y")))
    mun = device_put_process_local(
        psi_pk.transpose(0, 2, 3, 1), NamedSharding(mesh, P(None, None, "x", "y"))
    )
    enk_dev = device_put_process_local(e_full, NamedSharding(mesh, P()))
    occ_dev = device_put_process_local(f_full, NamedSharding(mesh, P()))
    parent = ParentGreenCarrier(nmu, mun, enk_dev, occ_dev, plan)
    slices = BandSlices.from_band_edges(0, 0, n_occ, nb_sig, nb_full, b4_logical=nb_full)
    wfns = Wavefunctions(enk_dev, occ_dev, slices, green_parent=parent)

    V_list = []
    for _ in range(nk):
        A = rng.normal(size=(logical_mu, logical_mu)) + (
            0.0 if trs_allowed else 1j * rng.normal(size=(logical_mu, logical_mu))
        )
        V_q = (A @ A.conj().T) / float(logical_mu) + 0.35 * np.eye(logical_mu)
        V_list.append(0.15 * V_q.astype(np.complex128))
    V_host = np.stack(V_list, axis=0)
    V_dev = device_put_process_local(V_host, NamedSharding(mesh, P(None, "x", "y")))
    V_op = QirrOperator.whole_zone(V_dev)

    meta = NS(
        kgrid=kgrid,
        nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
        nk_tot=nk,
        nb_sigma=nb_sig,
        b_id_0=0,
        b_id_1=0,
        b_id_2=n_occ,
        b_id_3=nb_sig,
        b_id_4=nb_full,
        b_id_4_sigma_user=nb_full,
        nelec=n_occ,
        nspin=1,
        nspinor=1,
        nspinor_wfnfile=1,
        mu_basis=basis,
        mu_active_mask=np.asarray(basis.active_mask, dtype=bool),
        n_rmu=logical_mu,
        n_rmu_padded=logical_mu,
        cell_volume=float(wfn.celvol),
        bvec=np.asarray(wfn.bvec, dtype=np.float64),
        fft_grid=fft_grid,
    )
    return NS(
        wfn=wfn, sym=sym, basis=basis, plan=plan, cidx=cidx,
        wfns=wfns, parent=parent, V_op=V_op, V_host=V_host,
        meta=meta, e_full=e_full, f_full=f_full, psi_pk=psi_pk,
    )


def _assemble_spill(spill, mesh: Mesh) -> np.ndarray:
    from common import collectives
    arr = collectives.restore_any_host_spill(spill, consume=False)
    try:
        return np.asarray(jax.device_get(arr))
    finally:
        if isinstance(arr, jax.Array) and not arr.is_deleted():
            arr.delete()


# ---------------------------------------------------------------------------
# 1. Eager q=0 head-wing fold (insulator, fold_scale, metal) + formula sync
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["insulator", "insulator_scaled", "metal"])
def test_w27g_1_eager_q0_head_wing_fold_parity_and_zero_gamma_retention(
    monkeypatch, variant: str
):
    from common import collectives
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from gw import head_correction as hc_mod
    from gw.gw_config import ComputeMode, HeadCorrection
    from gw.minimax_screening import build_static_quadrature
    from gw.qsgw_head import IterationHeadResponse
    from gw.sc_iteration import finalize_screening_head
    from gw.screening import (
        ScreeningRequest,
        _screening_host_bytes,
        compute_screening_host_staged,
        screening_host_staging_plan,
    )

    mesh = _mesh2x2()
    fx = _build_small_crystal(mesh, trs_allowed=True, seed=27101)
    mu = int(fx.meta.n_rmu)
    rng = np.random.default_rng(27109)

    z_static = 0.0j
    z_probe = 1.0j
    omegas = (z_static, z_probe)
    requests = [
        ScreeningRequest(omega_ry=z_static, role="static"),
        ScreeningRequest(omega_ry=z_probe, role="probe"),
    ]

    S_rows = []
    for k in range(2):
        A = rng.normal(size=(3, 3))
        S_rows.append(-(A @ A.T + (2.0 + k) * np.eye(3)).astype(np.complex128))
    S_direct = device_put_process_local(np.stack(S_rows, axis=0), NamedSharding(mesh, P()))
    Y_host = (rng.normal(size=(2, 3, mu)) + 0.1j * rng.normal(size=(2, 3, mu))) * 0.2
    Z_host = np.swapaxes(Y_host.conj(), -1, -2)
    Y_x = device_put_process_local(Y_host, NamedSharding(mesh, P(None, None, "x")))
    Z_y = device_put_process_local(Z_host, NamedSharding(mesh, P(None, "y", None)))

    fold_scale = None
    static_kappa2 = None
    static_Y_x = None
    static_Z_y = None
    if variant == "insulator_scaled":
        M_sc = np.stack([
            np.diag([1.15, 1.05, 0.95]).astype(np.complex128),
            np.diag([1.10, 1.02, 0.98]).astype(np.complex128),
        ], axis=0)
        fold_scale = device_put_process_local(M_sc, NamedSharding(mesh, P()))
    elif variant == "metal":
        static_kappa2 = 0.42
        sy = rng.normal(size=(mu,)).astype(np.complex128) * 0.15
        static_Y_x = device_put_process_local(sy, NamedSharding(mesh, P("x")))
        static_Z_y = device_put_process_local(sy.conj(), NamedSharding(mesh, P("y")))

    head_resp = IterationHeadResponse(
        omegas=omegas,
        S_direct=S_direct,
        Y_x=Y_x,
        Z_y=Z_y,
        static_kappa2_bohr2=static_kappa2,
        static_Y_x=static_Y_x,
        static_Z_y=static_Z_y,
        sigma_energies_ry=fx.e_full,
        sigma_occupations=fx.f_full,
        efermi_ry=0.0,
        fold_scale=fold_scale,
    )

    cfg = _make_cfg(ComputeMode.GN_PPM, head_correction=HeadCorrection.FULL, omega_p=1.0)
    quad, e_ref = build_static_quadrature(fx.wfns, cfg.minimax_config, print_fn=lambda *a, **k: None)
    host_plan = screening_host_staging_plan(
        n_mu=mu, n_q=fx.meta.nk_tot, ranks=4, F_bytes=1e6, budget_bytes=1e9,
        platform="CPU", mode=ComputeMode.GN_PPM, trs_allowed=True,
        persist_w0=False, persist_v=False, eager_head_fold=True,
        _force_host_staged=True,
    )

    with F.xla_reference():
        # 1) Legacy path: iteration_head_response=None retains _gamma_rows and folds in finalize_screening_head.
        res_legacy = compute_screening_host_staged(
            fx.wfns, fx.V_op, requests,
            quad=quad, e_ref=e_ref, sym=fx.sym, centroid_indices=fx.cidx,
            config=cfg, meta=fx.meta, mesh_xy=mesh, host_plan=host_plan,
            release_v=False, release_w0=True, iteration_head_response=None,
            print_fn=lambda *a, **k: None,
        )
        assert "static" in res_legacy["_gamma_rows"]
        assert "probe" in res_legacy["_gamma_rows"]
        assert "_folded_head_terms" not in res_legacy
        head_legacy = finalize_screening_head(
            head_resp, res_legacy,
            config=cfg, wfn=fx.wfn, meta=fx.meta, mesh_xy=mesh,
            requests=requests, mode=ComputeMode.GN_PPM,
        )

        # 2) Eager fold path: folds q=0 on GPU inside 1-q screening, retains 0 B in _gamma_rows.
        res_eager = compute_screening_host_staged(
            fx.wfns, fx.V_op, requests,
            quad=quad, e_ref=e_ref, sym=fx.sym, centroid_indices=fx.cidx,
            config=cfg, meta=fx.meta, mesh_xy=mesh, host_plan=host_plan,
            release_v=False, release_w0=True, iteration_head_response=head_resp,
            print_fn=lambda *a, **k: None,
        )
        assert res_eager["_gamma_rows"] == {}
        folded = res_eager["_folded_head_terms"]
        assert set(folded.keys()) == {"static", "probe"}
        for role in ("static", "probe"):
            assert folded[role]["S_effective"].shape == (3, 3)
            assert folded[role]["S_effective"].nbytes == 144

        # Spy on slice_host_spill & fold_cartesian_head_wings_sharded during finalize_screening_head:
        # neither may be called when _folded_head_terms is present!
        def _forbid(*a, **kw):
            raise AssertionError("finalize_screening_head must not H2D-stage or re-fold when prefolded")

        monkeypatch.setattr(collectives, "slice_host_spill", _forbid)
        monkeypatch.setattr(hc_mod, "fold_cartesian_head_wings_sharded", _forbid)
        head_eager = finalize_screening_head(
            head_resp, res_eager,
            config=cfg, wfn=fx.wfn, meta=fx.meta, mesh_xy=mesh,
            requests=requests, mode=ComputeMode.GN_PPM,
        )

    assert len(head_eager.samples) == len(head_legacy.samples) == 2
    if variant == "metal":
        assert folded["static"]["static_kappa2"] is not None
    for s_e, s_l in zip(head_eager.samples, head_legacy.samples):
        if s_l.S_cart is None:
            assert s_e.S_cart is None
        else:
            np.testing.assert_allclose(s_e.S_cart, s_l.S_cart, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(s_e.vc0, s_l.vc0, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(s_e.wcoul0, s_l.wcoul0, rtol=1e-13, atol=1e-13)
        assert s_e.source == s_l.source

    for res in (res_legacy, res_eager):
        for g in res.get("_gamma_rows", {}).values():
            collectives.release_host_spill(g)
        for p in res.get("ppm_poles", {}).values():
            collectives.release_host_spill(p)

    # 3) Verify _screening_host_bytes & fixed dyson_t2 formula (no stale 7*M).
    M = 16.0 * (86910.0 ** 2) / 16.0
    QM = 5.0 * M
    F = 17.41e9
    lu_t2 = 2.15e9
    ctx = 3.6e9
    h_eager = _screening_host_bytes(
        QM, is_ppm=True, trs_allowed=True, disk_backed_v=True, disk_backed_w0=True,
        m_bytes=M, eager_head_fold=True,
    )
    h_legacy = _screening_host_bytes(
        QM, is_ppm=True, trs_allowed=True, disk_backed_v=True, disk_backed_w0=True,
        m_bytes=M, eager_head_fold=False,
    )
    assert h_legacy - h_eager == pytest.approx(2.0 * M)
    assert h_eager == pytest.approx(1.5625 * QM)

    plan_ppm = screening_host_staging_plan(
        n_mu=86910, n_q=5, ranks=16, F_bytes=F, budget_bytes=63.4e9,
        platform="CUDA", mode=ComputeMode.GN_PPM, trs_allowed=True,
        persist_w0=True, persist_v=True, contexts_bytes=ctx,
        lu_ws_res_bytes=lu_t2, lu_ws_t2_bytes=lu_t2,
        host_budget_bytes=51.2e9, eager_head_fold=True,
    )
    assert plan_ppm.dyson_t2_bytes == pytest.approx(5.0 * M + lu_t2 + F + ctx)
    # Wave 28B: 1.5625*QM = 59.01 GB > 51.2 GB auto-engages disk_backed_poles -> 1.0*QM!
    assert plan_ppm.disk_backed_poles is True
    assert plan_ppm.host_bytes == pytest.approx(1.0 * QM)
    plan_ppm_ram = screening_host_staging_plan(
        n_mu=86910, n_q=5, ranks=16, F_bytes=F, budget_bytes=63.4e9,
        platform="CUDA", mode=ComputeMode.GN_PPM, trs_allowed=True,
        persist_w0=True, persist_v=True, contexts_bytes=ctx,
        lu_ws_res_bytes=lu_t2, lu_ws_t2_bytes=lu_t2,
        host_budget_bytes=51.2e9, eager_head_fold=True, _force_disk_poles=False,
    )
    assert plan_ppm_ram.disk_backed_poles is False
    assert plan_ppm_ram.host_bytes == pytest.approx(1.5625 * QM)

    plan_static = screening_host_staging_plan(
        n_mu=86910, n_q=5, ranks=16, F_bytes=F, budget_bytes=63.4e9,
        platform="CUDA", mode=ComputeMode.COHSEX, trs_allowed=True,
        persist_w0=True, persist_v=True, contexts_bytes=ctx,
        lu_ws_res_bytes=lu_t2, lu_ws_t2_bytes=lu_t2,
        host_budget_bytes=51.2e9, eager_head_fold=True,
    )
    expected_static_t2 = max(4.0 * M + lu_t2, 4.0 * M + min(2.0 * M, float(256 << 20))) + F + ctx
    assert plan_static.dyson_t2_bytes == pytest.approx(expected_static_t2)


# ---------------------------------------------------------------------------
# 2. Class II F vacate predicate, bit-exact parity, and exception safety
# ---------------------------------------------------------------------------


def test_w27g_2_vacate_psi_faces_for_class2_predicate_parity_and_exception(monkeypatch):
    from common import collectives
    from gw.screening import (
        should_vacate_psi_faces_for_class2,
        vacate_psi_faces_for_class2,
    )

    # Predicate checks.
    base = dict(
        f_bytes=17.4e9, estimated_peak_with_f=60.0e9, budget_bytes=63.4e9,
        platform="CUDA", mesh_shape=(4, 4), host_avail_bytes=51.2e9,
        pending_host_growth_bytes=37.8e9,
    )
    assert should_vacate_psi_faces_for_class2(**base) is True
    assert should_vacate_psi_faces_for_class2(**dict(base, platform="CPU")) is False
    assert should_vacate_psi_faces_for_class2(**dict(base, mesh_shape=(4, 1))) is False
    assert should_vacate_psi_faces_for_class2(**dict(base, green_left_active=True)) is False
    assert should_vacate_psi_faces_for_class2(**dict(base, layout="axis")) is False
    assert should_vacate_psi_faces_for_class2(**dict(base, estimated_peak_with_f=50.0e9)) is False
    # Tight host headroom: 51.2 - 44.0 = 7.2 < F/2 (8.7) -> False!
    assert should_vacate_psi_faces_for_class2(**dict(base, pending_host_growth_bytes=44.0e9)) is False

    # Live 4-device vacate + bit-exact restore via Wavefunctions(green_parent=carrier).
    mesh = _mesh2x2()
    fx = _build_small_crystal(mesh, trs_allowed=False, seed=27202)
    carrier = fx.parent
    orig_nmu_host = np.asarray(jax.device_get(carrier.psi_nmu)).copy()
    orig_mun_host = np.asarray(jax.device_get(carrier.psi_mun)).copy()
    orig_mun_arr = carrier.psi_mun

    spill_calls = []
    orig_spill = collectives.spill_to_host

    def _spy_spill(arr, *, delete=True):
        spill_calls.append(dict(shape=arr.shape, delete=bool(delete)))
        return orig_spill(arr, delete=delete)

    monkeypatch.setattr(collectives, "spill_to_host", _spy_spill)

    with vacate_psi_faces_for_class2(
        fx.wfns, mesh, estimated_peak_with_f=100.0e9, _force=True, stage_label="test_ok",
    ) as vacated:
        assert vacated is True
        assert carrier.psi_mun is None
        assert carrier.psi_nmu is None
        assert orig_mun_arr.is_deleted() is True
        assert len(spill_calls) == 1
        assert spill_calls[0]["delete"] is True
        assert spill_calls[0]["shape"] == orig_nmu_host.shape

    assert carrier.psi_nmu is not None and not carrier.psi_nmu.is_deleted()
    assert carrier.psi_mun is not None and not carrier.psi_mun.is_deleted()
    assert carrier.psi_nmu.sharding.spec == P(None, "x", None, "y")
    assert carrier.psi_mun.sharding.spec == P(None, None, "x", "y")
    assert np.max(np.abs(np.asarray(jax.device_get(carrier.psi_nmu)) - orig_nmu_host)) == 0.0
    assert np.max(np.abs(np.asarray(jax.device_get(carrier.psi_mun)) - orig_mun_host)) == 0.0

    # Exception safety: restore BOTH faces bit-identically even when inner body raises.
    with pytest.raises(RuntimeError, match="synthetic_class2_failure"):
        with vacate_psi_faces_for_class2(
            carrier, mesh, estimated_peak_with_f=100.0e9, _force=True, stage_label="test_err",
        ) as vacated:
            assert vacated is True
            assert carrier.psi_mun is None
            assert carrier.psi_nmu is None
            raise RuntimeError("synthetic_class2_failure")

    assert carrier.psi_nmu is not None and not carrier.psi_nmu.is_deleted()
    assert carrier.psi_mun is not None and not carrier.psi_mun.is_deleted()
    assert np.max(np.abs(np.asarray(jax.device_get(carrier.psi_nmu)) - orig_nmu_host)) == 0.0
    assert np.max(np.abs(np.asarray(jax.device_get(carrier.psi_mun)) - orig_mun_host)) == 0.0


# ---------------------------------------------------------------------------
# 3. hl_ppm P0-1: prices nk_full (not Q_ibz)
# ---------------------------------------------------------------------------


def test_w27g_3_hl_ppm_prices_nk_full_not_q_ibz():
    from common.memory_plan import build_gw_memory_plan
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan, screening_host_staging_plan_for_run

    # Pure plan helper: n_q=5 IBZ, nk_full=64 -> HL_PPM must price 64*M, not 5*M!
    M = 16.0 * (10000.0 ** 2) / 4.0
    p_hl = screening_host_staging_plan(
        n_mu=10000, n_q=5, nk_full=64, ranks=4, F_bytes=1.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.HL_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True, eager_head_fold=True,
    )
    p_gn = screening_host_staging_plan(
        n_mu=10000, n_q=5, nk_full=64, ranks=4, F_bytes=1.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True, eager_head_fold=True,
    )
    assert p_hl.resident_peak_bytes > 8.0 * p_gn.resident_peak_bytes
    assert p_hl.mode == "host_staged"
    assert p_gn.mode == "resident"
    assert p_hl.host_bytes >= 64.0 * M

    # screening_host_staging_plan_for_run picks max(n_q_v, meta.nk_tot) for HL_PPM.
    mesh = _mesh2x2()
    meta_stub = NS(
        nk_tot=64, n_rmu=10000, n_rmu_padded=10000,
        b_id_0=0, b_id_4=400, nb_sigma=200, nspinor=1,
    )
    sym_stub = NS(
        q_irr_full_idx=np.arange(5, dtype=np.int32),
        parent_k_domain="ibz", nk_red=5, trs_allowed=True,
    )
    cfg_hl = _make_cfg(ComputeMode.HL_PPM)
    p_run_hl = screening_host_staging_plan_for_run(
        ComputeMode.HL_PPM, cfg_hl, meta_stub, mesh, sym=sym_stub,
        budget_bytes=63.4e9, _force_host_staged=True,
    )
    assert p_run_hl.host_bytes >= 64.0 * M

    # build_gw_memory_plan: HL_PPM vs GN_PPM with nk=64, nq_irr=10.
    mp_kw = dict(
        nk=64, n_parent=10, nq_irr=10, nb_sigma=200, nb_chi=400, n_mu=10000,
        nspinor=1, mesh_shape=(2, 2), budget_bytes=63.4e9, ngkmax=8000,
        fft_grid=(40, 40, 40), kgrid=(4, 4, 4),
    )
    mp_hl = build_gw_memory_plan(**mp_kw, compute_mode="hl_ppm")
    mp_gn = build_gw_memory_plan(**mp_kw, compute_mode="gn_ppm")
    assert mp_hl.host_peak_bytes > 3.0 * mp_gn.host_peak_bytes
    assert mp_hl.stages[3].peak_bytes > 2.5 * mp_gn.stages[3].peak_bytes


# ---------------------------------------------------------------------------
# 4. cohsex P0-2: keeps W0 in QHostSpill (0 restore_any_host_spill calls)
# ---------------------------------------------------------------------------


def test_w27g_4_cohsex_keeps_w0_in_qhostspill_no_restore_and_eager_head_fold(monkeypatch):
    from common import collectives
    from common.collectives import QHostSpill, device_put_process_local
    from ffi import fft as F
    from gw.gw_config import ComputeMode, HeadCorrection
    from gw.minimax_screening import build_static_quadrature
    from gw.qsgw_head import IterationHeadResponse
    from gw.sc_iteration import finalize_screening_head
    from gw.screening import ScreeningRequest, compute_screening_model
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    fx = _build_small_crystal(mesh, trs_allowed=True, seed=27404)
    mu = int(fx.meta.n_rmu)
    rng = np.random.default_rng(27409)
    cfg = _make_cfg(ComputeMode.COHSEX, head_correction=HeadCorrection.FULL)
    quad, e_ref = build_static_quadrature(fx.wfns, cfg.minimax_config, print_fn=lambda *a, **k: None)
    reqs = [ScreeningRequest(omega_ry=0.0j, role="static")]

    A = rng.normal(size=(3, 3))
    S_direct = device_put_process_local(
        (-(A @ A.T + 2.0 * np.eye(3))).astype(np.complex128)[None, :, :],
        NamedSharding(mesh, P()),
    )
    Y_host = (rng.normal(size=(1, 3, mu)) + 0.1j * rng.normal(size=(1, 3, mu))) * 0.2
    Z_host = np.swapaxes(Y_host.conj(), -1, -2)
    head_resp = IterationHeadResponse(
        omegas=(0.0j,),
        S_direct=S_direct,
        Y_x=device_put_process_local(Y_host, NamedSharding(mesh, P(None, None, "x"))),
        Z_y=device_put_process_local(Z_host, NamedSharding(mesh, P(None, "y", None))),
        static_kappa2_bohr2=None,
        static_Y_x=None,
        static_Z_y=None,
        sigma_energies_ry=fx.e_full,
        sigma_occupations=fx.f_full,
        efermi_ry=0.0,
    )

    with F.xla_reference():
        # Resident COHSEX reference.
        res_ref = compute_screening_model(
            ComputeMode.COHSEX, fx.wfns, fx.V_op,
            quad=quad, e_ref=e_ref, sym=fx.sym, centroid_indices=fx.cidx,
            config=cfg, meta=fx.meta, mesh_xy=mesh,
            run_dir="/tmp", label="cohsex_ref", material_class="insulator",
            print_fn=lambda *a, **k: None,
            iteration_head_response=head_resp, _force_host_staged=False,
        )
        W0_ref = np.asarray(jax.device_get(res_ref["static"].values))
        head_ref = finalize_screening_head(
            head_resp, res_ref,
            config=cfg, wfn=fx.wfn, meta=fx.meta, mesh_xy=mesh,
            requests=reqs, mode=ComputeMode.COHSEX,
        )

        # Host-staged COHSEX: forbid restore_any_host_spill!
        restore_calls = []
        orig_restore = collectives.restore_any_host_spill

        def _spy_restore(*a, **kw):
            restore_calls.append((a, kw))
            return orig_restore(*a, **kw)

        monkeypatch.setattr(collectives, "restore_any_host_spill", _spy_restore)
        res_hs = compute_screening_model(
            ComputeMode.COHSEX, fx.wfns, fx.V_op,
            quad=quad, e_ref=e_ref, sym=fx.sym, centroid_indices=fx.cidx,
            config=cfg, meta=fx.meta, mesh_xy=mesh,
            run_dir="/tmp", label="cohsex_hs", material_class="insulator",
            print_fn=lambda *a, **k: None,
            iteration_head_response=head_resp, _force_host_staged=True,
        )
        assert restore_calls == [], f"COHSEX host_staged restored W0 onto GPU! calls={len(restore_calls)}"
        assert isinstance(res_hs["static"], QirrOperator)
        assert isinstance(res_hs["static"].values, QHostSpill)
        assert res_hs.get("_gamma_rows", {}) == {}
        assert "static" in res_hs["_folded_head_terms"]

        head_hs = finalize_screening_head(
            head_resp, res_hs,
            config=cfg, wfn=fx.wfn, meta=fx.meta, mesh_xy=mesh,
            requests=reqs, mode=ComputeMode.COHSEX,
        )
    np.testing.assert_allclose(head_hs.samples[0].S_cart, head_ref.samples[0].S_cart, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(head_hs.samples[0].wcoul0, head_ref.samples[0].wcoul0, rtol=1e-13, atol=1e-13)

    monkeypatch.setattr(collectives, "restore_any_host_spill", orig_restore)
    W0_hs = _assemble_spill(res_hs["static"].values, mesh)
    np.testing.assert_allclose(W0_hs, W0_ref, rtol=1e-13, atol=1e-13)
    collectives.release_host_spill(res_hs["static"].values)


# ---------------------------------------------------------------------------
# 5. QSGW P0-3 + P1-3, x_only restart=True P1-6, and host_passes n_r_passes=1
# ---------------------------------------------------------------------------


def test_w27g_5_qsgw_v_host_spill_x_only_restart_and_sc_cleanup(monkeypatch):
    from common import gpu_utils
    from gw import gw_init, gw_jax, sc_iteration, screening
    from gw.gw_config import ComputeMode, QPSolver

    fake_gpu_dev = NS(platform="gpu")
    fake_mesh = NS(local_devices=[fake_gpu_dev], size=16, shape={"x": 4, "y": 4})
    meta_big = NS(
        nk_tot=9, n_rmu=86910, n_rmu_padded=86910,
        b_id_0=0, b_id_4=20032, nb_sigma=1216, nspinor=1,
    )
    sym_big = NS(
        q_irr_full_idx=np.arange(5, dtype=np.int32),
        parent_k_domain="ibz", nk_red=5, trs_allowed=True,
    )

    monkeypatch.setattr(
        screening,
        "screening_host_staging_plan_for_run",
        lambda *a, **kw: NS(mode="host_staged"),
    )

    zeta_stub = NS(store=NS(Q=5), contract_v=lambda *a, **k: None, L_q=None)
    for mode in (ComputeMode.GN_PPM, ComputeMode.HL_PPM, ComputeMode.COHSEX):
        cfg_sc = _make_cfg(mode, qp_solver=QPSolver.SELF_CONSISTENT)
        assert gw_init._should_return_v_host_spill(
            cfg_sc, meta_big, fake_mesh, None, sym_big, zeta_stub
        ) is True
        assert gw_init._should_return_v_host_spill_restart(
            cfg_sc, meta_big, fake_mesh, sym_big
        ) is True

    cfg_mpa = _make_cfg(ComputeMode.MPA, qp_solver=QPSolver.SELF_CONSISTENT)
    assert gw_init._should_return_v_host_spill(
        cfg_mpa, meta_big, fake_mesh, None, sym_big, zeta_stub
    ) is False
    assert gw_init._should_return_v_host_spill_restart(
        cfg_mpa, meta_big, fake_mesh, sym_big
    ) is False

    # x_only restart=True P1-6: qm_bytes + face_bytes > budget triggers host spill
    # even when qm_bytes <= 0.75 * budget!
    # M = 16 * 86910^2 / 16 = 7.553 GB -> QM(5) = 37.77 GB; F = 17.41 GB -> QM + F = 55.18 GB.
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 52.0e9)
    cfg_x = _make_cfg(ComputeMode.X_ONLY, qp_solver=QPSolver.SELF_CONSISTENT)
    assert gw_init._should_return_v_host_spill_restart(
        cfg_x, meta_big, fake_mesh, sym_big
    ) is True
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 60.0e9)
    assert gw_init._should_return_v_host_spill_restart(
        cfg_x, meta_big, fake_mesh, sym_big
    ) is False

    # Verify _solve_qp_stage leaves QHostSpill V_q on host entering run_sc_driver.
    src_solve = inspect.getsource(gw_jax._solve_qp_stage)
    assert "ComputeMode.COHSEX" in src_solve
    assert "ComputeMode.X_ONLY" in src_solve
    assert "_sc_supports_v_host" in src_solve

    # Verify sc_iteration.gw_iteration_map includes COHSEX, updates inputs.V_q, and releases stage caches.
    src_sc = inspect.getsource(sc_iteration.gw_iteration_map)
    assert "ComputeMode.COHSEX" in src_sc
    assert 'object.__setattr__(inputs, "V_q", _cached_v_host)' in src_sc
    assert "release_stage_caches()" in src_sc

    # Verify gw_init._prepare_fresh_parent_faces supports host_passes with n_r_passes == 1.
    src_init = inspect.getsource(gw_init._prepare_fresh_parent_faces)
    assert "('host_passes', 'device_passes')" in src_init


# ---------------------------------------------------------------------------
# 6. memory_plan 80 Ry 86,910 P=16 under 63.4 GB + Class II F vacate + QSGW
# ---------------------------------------------------------------------------


def test_w27g_6_memory_plan_80ry_p16_fits_under_63_4gb_and_mode_sync():
    from common.memory_plan import build_gw_memory_plan

    base80 = dict(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910,
        nspinor=1, mesh_shape=(4, 4), budget_bytes=63.4e9, ngkmax=45000,
        fft_grid=(120, 120, 120), kgrid=(3, 3, 1), compute_mode="gn_ppm",
    )
    M = 16.0 * (86910.0 ** 2) / 16.0
    QM = 5.0 * M
    F1 = 16.0 * 5.0 * 20032.0 * 86910.0 / 16.0  # Wave 28B: 1x psi_parent (psi_mun removed)

    # Default Perlmutter (host_budget_bytes=None): ALL 5 stages fit UNDER 53 GB (linalg="auto"
    # includes +3.6 GB ctx1_pending -> 52.22 GB; linalg="distributed" -> 49.97 GB <= 50.5 GB), min_square_p=16!
    plan = build_gw_memory_plan(**base80, host_budget_bytes=None)
    assert plan.peak_bytes < 53.0e9, f"80 Ry P=16 peak {plan.peak_bytes/1e9:.2f} GB >= 53.0 GB"
    plan_dist = build_gw_memory_plan(**base80, linalg="distributed", host_budget_bytes=None)
    assert plan_dist.peak_bytes < 50.5e9, f"80 Ry P=16 dist peak {plan_dist.peak_bytes/1e9:.2f} GB >= 50.5 GB"
    assert plan.min_square_p == 16
    assert "F vacated" in plan.stages[1].bottleneck
    # Wave 28B DiskPoleSource auto-engages (59.01 GB > 42.20 GB host_share), dropping
    # Stage 3 Screening from 68.01 GB to 46.77 GB and Stage 4 Sigma from 68.01 GB to 9.00 GB!
    assert "DiskPoleSource" in plan.host_policies
    assert plan.stages[2].host_peak_bytes == pytest.approx(9.0e9 + QM, rel=1e-3)
    assert plan.stages[3].host_peak_bytes == pytest.approx(9.0e9, rel=1e-3)
    # On restart=True (Stage 2 GW), overall Host peak is <= 47 GB/rank (188 GB/node)!
    plan_restart = build_gw_memory_plan(**base80, restart=True, host_budget_bytes=None)
    assert plan_restart.host_peak_bytes == pytest.approx(9.0e9 + QM, rel=1e-3)
    assert plan_restart.host_peak_bytes < 47.0e9

    # With 1x psi_parent, Dyson T2 is already 52.22 GB (<= 0.85 * 63.4 GB) so no F-vacate is needed
    # at 63.4 GB.  At a tighter GPU budget (56.0 GB -> 0.85*56 = 47.6 GB) with wide host budget
    # (68 GB where 68 - 59.01 = 8.99 >= F1 = 8.70 GB), Stage 3 W Dyson STILL vacates 1x F cleanly!
    base80_tight_gpu = dict(base80, budget_bytes=56.0e9)
    plan_wide_host = build_gw_memory_plan(**base80_tight_gpu, host_budget_bytes=68.0e9)
    dyson_route_wide = [r for r in plan_wide_host.routes if "sample_dyson" in r.op][0]
    assert "F vacated" in dyson_route_wide.reason
    assert plan_wide_host.stages[2].peak_bytes < plan.stages[2].peak_bytes - 5.0e9

    # Tight host budget suppresses dyson_vacate_f so host RAM is not oversubscribed
    # (with DiskPoleSource, dyson_host_live = QM = 37.77 GB, so 42.0 GB < 37.77 + 8.71 = 46.48 GB).
    plan_tight_host = build_gw_memory_plan(**base80_tight_gpu, host_budget_bytes=42.0e9)
    dyson_route_tight = [r for r in plan_tight_host.routes if "sample_dyson" in r.op][0]
    assert "F vacated" not in dyson_route_tight.reason

    # QSGW parity: Stage 1 keeps V(q) host-staged (GPU = 1x F1, not QM + F), while
    # host_peak_bytes accounts for retained V_host (+QM) alongside Screening chi0 (2*QM).
    plan_qsgw = build_gw_memory_plan(**base80, self_consistent=True, host_budget_bytes=None)
    assert plan_qsgw.stages[0].peak_bytes == pytest.approx(F1, rel=1e-3)
    assert "V(q) host-staged" in plan_qsgw.stages[0].bottleneck
    assert plan_qsgw.host_peak_bytes == pytest.approx(9.0e9 + 2.0 * QM, rel=1e-3)
    assert plan_qsgw.host_peak_bytes > plan.host_peak_bytes + 0.5 * QM
    assert plan_qsgw.peak_bytes < 53.0e9
    assert plan_qsgw.min_square_p == 16


# ---------------------------------------------------------------------------
# 7. fit_zeta_to_h5 wraps factor_c_q (eigh) with vacate_psi_faces_for_class2
# ---------------------------------------------------------------------------


def test_w27g_7_factor_c_q_triggers_vacate_psi_faces_and_restores_carrier(
    monkeypatch, tmp_path
):
    """fit_zeta_to_h5 vacates idle psi faces across charge factor_c_q (eigh) when
    eigh peak + F > 0.85 * budget on GPU, and restores both faces bit-identically
    into psi_faces_carrier (and stays resident when budget is ample or bispinor)."""
    from types import SimpleNamespace as _NS
    import distrib_la
    from common import collectives, coulomb_sphere, gpu_utils
    from gw import gw_init, isdf_fitting, screening
    from vcoul import CoulombGeometry

    mesh = _mesh2x2()
    fx = _build_small_crystal(mesh, trs_allowed=True, seed=27707)
    mu = int(fx.meta.n_rmu)
    nq = int(fx.meta.nk_tot)
    face = NamedSharding(mesh, P(None, "x", "y"))

    orig_nmu_np = np.asarray(jax.device_get(fx.parent.psi_nmu)).copy()
    orig_mun_np = np.asarray(jax.device_get(fx.parent.psi_mun)).copy()

    # Patch lightweight stubs around fit_zeta_to_h5 so we exercise the real
    # vacate_psi_faces_for_class2 + should_vacate_psi_faces_for_class2 path
    # around factor_c_q on a simulated GPU mesh without needing GPU hardware.
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(
        distrib_la, "gemm_plan",
        lambda *_a, **_k: _NS(describe=lambda: "stub gemm"),
    )
    monkeypatch.setattr(
        CoulombGeometry, "from_wfn",
        lambda _w: _NS(bvec=np.asarray(fx.wfn.bvec, dtype=np.float64)),
    )
    monkeypatch.setattr(
        coulomb_sphere, "compute_per_q_bare_coulomb_components",
        lambda **_k: dict(
            sphere_idx_padded=np.zeros((nq, 1), np.int32),
            gvec_components_padded=np.zeros((nq, 3, 1), np.int32),
            ngk_per_q=np.ones(nq, np.int32),
            ngkmax=1,
        ),
    )
    monkeypatch.setattr(
        gpu_utils, "host_bytes_per_process", lambda fraction=0.85: 64.0e9
    )
    monkeypatch.setattr(isdf_fitting, "zeta_factor_resident", lambda a, b, *_a, **_k: (a, b))
    monkeypatch.setattr(
        isdf_fitting, "_fit_mubatch",
        lambda **_k: ({0: _NS(pending_file=None)}, 1, 1),
    )

    # Pre-staged C_q QHostSpill (b_host_staged=True): verify pending_host_growth_bytes == 0.0.
    def _make_c_spill():
        c_dev = collectives.device_put_process_local(
            np.broadcast_to(np.eye(mu, dtype=np.complex128), (nq, mu, mu)).copy(),
            face,
        )
        return collectives.spill_to_q_host(c_dev, delete=True)

    monkeypatch.setattr(isdf_fitting, "c_q_from_psi_sm", lambda **_k: _make_c_spill())

    vacate_calls = []
    orig_vacate = screening.vacate_psi_faces_for_class2

    def _spy_vacate(carrier_or_wfns, mesh_xy, **kw):
        vacate_calls.append(dict(carrier=carrier_or_wfns, **kw))
        return orig_vacate(carrier_or_wfns, mesh_xy, **kw)

    monkeypatch.setattr(screening, "vacate_psi_faces_for_class2", _spy_vacate)

    spill_calls = []
    orig_spill = collectives.spill_to_host

    def _spy_spill(arr, *, delete=True):
        spill_calls.append(dict(shape=tuple(arr.shape), delete=bool(delete)))
        return orig_spill(arr, delete=delete)

    monkeypatch.setattr(collectives, "spill_to_host", _spy_spill)

    seen_in_factor = []

    def _run_case(*, budget_bytes: float, bispinor: bool, pass_carrier: bool = True):
        vacate_calls.clear()
        spill_calls.clear()
        seen_in_factor.clear()
        nmu_dev = collectives.device_put_process_local(
            orig_nmu_np.copy(), NamedSharding(mesh, P(None, "x", None, "y"))
        )
        mun_dev = collectives.device_put_process_local(
            orig_mun_np.copy(), NamedSharding(mesh, P(None, None, "x", "y"))
        )
        carrier = _NS(psi_nmu=nmu_dev, psi_mun=mun_dev, layout="face")

        def _spy_factor(c_in, *_a, **_k):
            seen_in_factor.append(dict(
                carrier_nmu_none=(carrier.psi_nmu is None),
                carrier_mun_none=(carrier.psi_mun is None),
                orig_mun_deleted=mun_dev.is_deleted(),
                n_spill_calls=len(spill_calls),
            ))
            return c_in

        monkeypatch.setattr(isdf_fitting, "factor_c_q", _spy_factor)
        meta_stub = _NS(
            **{
                **vars(fx.meta),
                "n_rtot": int(np.prod(fx.meta.fft_grid)),
                "sys_dim": 3,
                "mu_solve_extent": mu,
            }
        )
        wfn_stub = _NS(**{**vars(fx.wfn), "_filename": str(tmp_path / "WFN.h5")})
        mb_plan = _NS(b_host_staged=True, budget_bytes=float(budget_bytes))
        isdf_fitting.fit_zeta_to_h5(
            wfn=wfn_stub,
            sym=fx.sym,
            meta=meta_stub,
            centroid_indices=fx.cidx,
            mesh_xy=mesh,
            output_files={0: str(tmp_path / "zeta.h5")},
            bispinor=bispinor,
            write_ibz_only=False,
            zeta_cutoff_ry=1.0,
            k_unfold_plan=fx.plan,
            psi_nmu_parent=carrier.psi_nmu,
            psi_mun_parent=carrier.psi_mun,
            psi_faces_carrier=(carrier if pass_carrier else None),
            mubatch_plan=mb_plan,
            write_zeta_file=False,
            print_fn=lambda *a, **k: None,
        )
        return carrier

    # 1. Tight budget (< eigh_peak + F): MUST vacate psi_mun (deleted) & psi_nmu (spilled)
    #    during factor_c_q and restore BOTH bit-identically into carrier on exit!
    carrier_tight = _run_case(budget_bytes=1024.0, bispinor=False)
    assert len(vacate_calls) == 1
    assert vacate_calls[0]["stage_label"] == "zeta_fit.cholesky (eigh)"
    assert vacate_calls[0]["pending_host_growth_bytes"] == 0.0
    assert vacate_calls[0]["estimated_peak_with_f"] > 0.85 * 1024.0
    assert seen_in_factor == [dict(
        carrier_nmu_none=True,
        carrier_mun_none=True,
        orig_mun_deleted=True,
        n_spill_calls=1,
    )]
    assert spill_calls == [dict(shape=orig_nmu_np.shape, delete=True)]
    assert carrier_tight.psi_nmu is not None and not carrier_tight.psi_nmu.is_deleted()
    assert carrier_tight.psi_mun is not None and not carrier_tight.psi_mun.is_deleted()
    assert carrier_tight.psi_nmu.sharding.spec == P(None, "x", None, "y")
    assert carrier_tight.psi_mun.sharding.spec == P(None, None, "x", "y")
    assert np.max(np.abs(np.asarray(jax.device_get(carrier_tight.psi_nmu)) - orig_nmu_np)) == 0.0
    assert np.max(np.abs(np.asarray(jax.device_get(carrier_tight.psi_mun)) - orig_mun_np)) == 0.0

    # 2. Ample budget (>> eigh_peak + F): faces stay resident during factor_c_q.
    carrier_ample = _run_case(budget_bytes=64.0e9, bispinor=False)
    assert seen_in_factor == [dict(
        carrier_nmu_none=False,
        carrier_mun_none=False,
        orig_mun_deleted=False,
        n_spill_calls=0,
    )]
    assert not carrier_ample.psi_nmu.is_deleted()

    # 3. Bispinor run: never vacates charge faces during factor_c_q.
    carrier_bisp = _run_case(budget_bytes=1024.0, bispinor=True)
    assert vacate_calls[0]["carrier"] is None
    assert seen_in_factor == [dict(
        carrier_nmu_none=False,
        carrier_mun_none=False,
        orig_mun_deleted=False,
        n_spill_calls=0,
    )]
    assert not carrier_bisp.psi_nmu.is_deleted()

    # 4. No mutable return carrier (psi_faces_carrier=None): NEVER delete/spill caller's arrays!
    carrier_none = _run_case(budget_bytes=1024.0, bispinor=False, pass_carrier=False)
    assert vacate_calls[0]["carrier"] is None
    assert seen_in_factor == [dict(
        carrier_nmu_none=False,
        carrier_mun_none=False,
        orig_mun_deleted=False,
        n_spill_calls=0,
    )]
    assert spill_calls == []
    assert not carrier_none.psi_nmu.is_deleted()
    assert not carrier_none.psi_mun.is_deleted()
    assert np.max(np.abs(np.asarray(jax.device_get(carrier_none.psi_nmu)) - orig_nmu_np)) == 0.0
    assert np.max(np.abs(np.asarray(jax.device_get(carrier_none.psi_mun)) - orig_mun_np)) == 0.0

    # 5. Verify gw_init._prepare_fitted_zeta plumbs mutable carrier back to _parent_green_faces.
    src_prep = inspect.getsource(gw_init._prepare_fitted_zeta)
    assert "psi_faces_carrier=_faces_carrier" in src_prep
    assert "_parent_green_faces[0] = _faces_carrier.psi_nmu" in src_prep
    assert "_parent_green_faces[1] = _faces_carrier.psi_mun" in src_prep


def test_w27g_8_memory_plan_never_invokes_lxkit_memory_room(monkeypatch):
    """Analytical build_gw_memory_plan (with include_hartree=True) NEVER calls live
    lxkit.memory.room() / MPI _agree(), across ample, tight (zero-room), and 0 budgets."""
    from common.memory_plan import build_gw_memory_plan
    from lxkit import memory

    def _forbid_room(*_a, **_kw):
        raise AssertionError("build_gw_memory_plan must NEVER call live lxkit.memory.room()")

    monkeypatch.setattr(memory, "room", _forbid_room)

    base = dict(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=128, nb_chi=512, n_mu=8000,
        nspinor=1, mesh_shape=(2, 2), ngkmax=4000,
        fft_grid=(64, 64, 64), kgrid=(3, 3, 1),
        compute_mode="gn_ppm", include_hartree=True,
    )
    # 1) Ample budget, 2) tight budget where budget - hartree_res <= 0 (room_bytes=0.0),
    # 3) unconfigured budget_bytes=0.0 (uses 4 * TILE_BYTES analytically).
    p_ample = build_gw_memory_plan(**base, budget_bytes=63.4e9)
    p_tight = build_gw_memory_plan(**base, budget_bytes=1.0e6)
    p_zero = build_gw_memory_plan(**base, budget_bytes=0.0)
    assert p_ample.peak_bytes > 0.0
    assert p_tight.peak_bytes > 0.0
    assert p_zero.peak_bytes > 0.0
    # Tight budget clamps Hartree density_band_chunk strictly <= ample budget's chunk.
    assert p_tight.stages[-2].peak_bytes <= p_ample.stages[-2].peak_bytes


def test_w27g_9_head_wing_mu_block_respects_tight_room():
    """head_wing_mu_block preserves TILE_BYTES at >= 5 GiB room and tightens at <= 3.2 GB / 0 B."""
    from gw.qsgw_head import _HEAD_WING_MU_MIN, head_wing_mu_block

    kw = dict(mu_local=5640, nk=9, ns=1, nb_full=1264, n_ends=2)
    b_ample = head_wing_mu_block(**kw, room_bytes=60.0e9)
    b_tight = head_wing_mu_block(**kw, room_bytes=1.5e9)
    b_zero = head_wing_mu_block(**kw, room_bytes=0.0)
    assert b_ample > b_tight
    assert b_zero == _HEAD_WING_MU_MIN
    assert b_tight >= _HEAD_WING_MU_MIN


