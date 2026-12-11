"""Wave 27C unit, parity, and scaling test suite on P=4 CPU:

1. ``conj_b=True`` zero-spike operand placement & parity (`G` and antiunitary `Gt`,
   `ns=1, 2`, active & full `band_range`), plus `green_operand_program`,
   `gather_col_slab_program`, `gather_row_slab_program`, and `sigma_pass_bytes`.
2. PJRT-safe `<= 512 MiB` 2D `QHostSpill` streaming (`stream_q_host_subtile_4d` &
   `write_q_host_subtile`), bit-exact round-trip across padded `(rlo, rhi, clo, chi)`
   spans, and strict chunk-size enforcement.
3. 2D `(mu_b, nu_c)` sub-tile `"axis"` `Sigma_c` (`2x2`, `3x2`, `2x1`) vs `1x1`
   resident `"axis"` (`< 1e-13` parity) across TRS, broken-TRS (`B_odd`),
   `band_brackets` (`band_extrapolation`), `QHostSpill` (`host_staged=True`),
   `OnShellRequest` + cross-slab amortized `DeviceOmegaAccumulator.finish()`,
   and `clear_w_loads()`.
4. 2D `(mu_b, nu_c)` sub-tile `"axis"` `chi0` (`2x2`, `3x2`) vs `1x1` resident
   `"axis"` (`< 1e-13` parity) for BOTH resident `acc0` and direct `QHostSpill`
   streaming (`return_host_spill=True`), across TRS (`compute_chi0`) and
   broken-TRS (`compute_chi0_imag_ordered`), IBZ `selected_q` and full BZ.
5. Planner scaling across production regimes (`50 Ry Run B`, `80 Ry P=16/36`,
   `80 Ry weak scaling P=64/256`, `Frontier CrI3 ROCm`) + clean `"face"` fallback
   when `col_cuts == ()` + hard CPU guard.
6. Terse kernel-layout receipts (`ISDF`, `chi0`, `Sigma_c`, `screening route`) and
   expanded 3-line `setup` timing (`runtime bring-up`, `pre-main & imports`,
   `input & deck setup`) in default `GWProductionReport.timings()`.
"""
from __future__ import annotations

import dataclasses
import io
import math
from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _make_crystal_wfn_stub(
    kfrac: np.ndarray,
    *,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    sym_matrices: np.ndarray,
    trs_holds: bool,
    nbands: int = 8,
):
    nk = int(kfrac.shape[0])
    n_sym = int(sym_matrices.shape[0])
    bvec = np.diag([0.5, 0.5, 0.5])
    avec = np.diag([2.0 * np.pi / 0.5] * 3)
    return NS(
        kpoints=np.asarray(kfrac, dtype=np.float64),
        kgrid=tuple(int(v) for v in kgrid),
        fft_grid=tuple(int(v) for v in fft_grid),
        nspin=1,
        nspinor=1,
        n_sym=n_sym,
        ntran=n_sym,
        sym_matrices=np.asarray(sym_matrices, dtype=np.int32),
        translations=np.zeros((n_sym, 3), dtype=np.float64),
        sym_translations=np.zeros((n_sym, 3), dtype=np.float64),
        bvec=bvec,
        blat=1.0,
        avec=avec,
        alat=1.0,
        celvol=float(abs(np.linalg.det(avec))),
        bdot=bvec @ bvec.T,
        adot=avec @ avec.T,
        nbands=int(nbands),
        nk=nk,
        nkpts=nk,
        trs_holds=bool(trs_holds),
    )


def _build_ibz_crystal_fixture(
    mesh: Mesh,
    *,
    trs_allowed: bool,
    seed: int = 27001,
    nb_full: int = 8,
    nb_sig: int = 4,
    n_occ: int = 3,
):
    """Build a P=4 (2x2) IBZ crystal fixture with 12 centroids (local_rows=local_cols=6).

    ``kgrid = (3, 3, 1)``, ``fft_grid = (2, 3, 2)``, mirror ``M_y = diag(1, -1, 1)``.
    Orbit cuts on the 6 local rows/cols allow exact 2x2, 3x2, and 2x1 sub-tile partitions.
    """
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.v_q_g_flat import q_wedge
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import QirrOperator, SymMaps, q_negation_index

    rng = np.random.default_rng(seed)
    kgrid = (3, 3, 1)
    fft_grid = (2, 3, 2)
    nk = int(np.prod(kgrid))
    logical_mu = int(np.prod(fft_grid))  # 12 centroids -> local=6 on (2, 2)
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)

    eye3 = np.eye(3, dtype=np.int32)
    my3 = np.diag([1, -1, 1]).astype(np.int32)
    sym_mats = np.stack([eye3, my3], axis=0)

    if trs_allowed:
        k_irr_frac = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 1.0 / 3.0, 0.0],
            [1.0 / 3.0, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
        ], dtype=np.float64)
    else:
        k_irr_frac = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 1.0 / 3.0, 0.0],
            [1.0 / 3.0, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            [2.0 / 3.0, 0.0, 0.0],
            [2.0 / 3.0, 1.0 / 3.0, 0.0],
        ], dtype=np.float64)
    n_k_irr = int(k_irr_frac.shape[0])

    wfn = _make_crystal_wfn_stub(
        k_irr_frac, kgrid=kgrid, fft_grid=fft_grid, sym_matrices=sym_mats,
        trs_holds=trs_allowed, nbands=nb_full,
    )
    sym = SymMaps(wfn)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=1,
        parent_k_frac=k_irr_frac, layout=basis.layout,
    )

    perm_my = np.zeros(logical_mu, dtype=np.int64)
    L_my_can = np.zeros((logical_mu, 3), dtype=np.float64)
    for idx_c in range(logical_mu):
        rx, ry, rz = cidx[idx_c]
        perm_my[idx_c] = np.ravel_multi_index((rx, (-ry) % 3, rz), fft_grid)
        L_my_can[idx_c, 1] = 0.0 if ry == 0 else -1.0

    psi_parent_can = (
        rng.normal(size=(n_k_irr, nb_full, 1, logical_mu))
        + 1j * rng.normal(size=(n_k_irr, nb_full, 1, logical_mu))
    ) / np.sqrt(logical_mu * nb_full)
    for ip in range(n_k_irr):
        kf = k_irr_frac[ip]
        if abs((2.0 * kf[1]) - round(2.0 * kf[1])) < 1e-10:
            psi_parent_can[ip] = 0.5 * (psi_parent_can[ip] + psi_parent_can[ip][:, :, perm_my])
        if trs_allowed and np.allclose(2.0 * kf, np.rint(2.0 * kf), atol=1e-10):
            psi_parent_can[ip] = psi_parent_can[ip].real.astype(np.complex128)
        elif trs_allowed and abs((2.0 * kf[0]) - round(2.0 * kf[0])) < 1e-10:
            ph_my = np.exp(2j * np.pi * (L_my_can @ kf))
            psi_parent_can[ip] = 0.5 * (
                psi_parent_can[ip]
                + np.conj(psi_parent_can[ip][:, :, perm_my] * ph_my[None, None, :])
            )

    base_e = np.concatenate([
        np.linspace(-0.85, -0.25, n_occ),
        np.linspace(0.30, 1.35, nb_full - n_occ),
    ])
    e_parent = np.zeros((n_k_irr, nb_full), dtype=np.float64)
    for ip in range(n_k_irr):
        kf = k_irr_frac[ip]
        if trs_allowed:
            shift = 0.08 * np.cos(2.0 * np.pi * kf[0]) + 0.05 * np.cos(2.0 * np.pi * kf[1])
        else:
            shift = (
                0.12 * np.sin(2.0 * np.pi * kf[0])
                + 0.06 * np.cos(2.0 * np.pi * kf[0])
                + 0.04 * np.cos(2.0 * np.pi * kf[1])
            )
        e_parent[ip] = base_e + shift * np.linspace(0.6, 1.4, nb_full)

    e_full = e_parent[np.asarray(plan.irr_idx, dtype=np.int64)]
    occ_parent = np.zeros_like(e_parent)
    occ_parent[:, :n_occ] = 1.0
    occ_full = occ_parent[np.asarray(plan.irr_idx, dtype=np.int64)]

    n_pk = int(basis.n_packed)
    psi_parent_pk = basis.pack_host(psi_parent_can, axis=3)  # (n_par, nb, 1, n_pk)
    psi_mun_np = np.transpose(psi_parent_pk, (0, 2, 3, 1))    # (n_par, 1, n_pk, nb)
    psi_nmu_np = psi_parent_pk                                # (n_par, nb, 1, n_pk)
    psi_mun_dev = device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_nmu_dev = device_put_process_local(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))
    enk_par_dev = device_put_process_local(e_parent, NamedSharding(mesh, P()))
    occ_par_dev = device_put_process_local(occ_parent, NamedSharding(mesh, P()))
    enk_full_dev = device_put_process_local(e_full, NamedSharding(mesh, P()))
    occ_full_dev = device_put_process_local(occ_full, NamedSharding(mesh, P()))
    carrier = ParentGreenCarrier(psi_nmu_dev, psi_mun_dev, enk_par_dev, occ_par_dev, plan)
    b2 = max(1, min(n_occ, nb_sig))
    slices = BandSlices.from_band_edges(0, 0, b2, nb_sig, nb_full, b4_logical=nb_full)
    wfns = Wavefunctions(enk_full_dev, occ_full_dev, slices, green_parent=carrier)
    meta = NS(
        kgrid=kgrid,
        nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
        fft_grid=fft_grid,
        nk_tot=nk,
        n_rmu=logical_mu,
        n_mu_packed=n_pk,
        mu_basis=basis,
        mu_active_mask=np.asarray(basis.active_mask, dtype=bool),
        nb_sigma=nb_sig,
        b_id_4_sigma_user=nb_full,
        nelec=n_occ,
        nspin=1,
        nspinor=1,
        nspinor_wfnfile=1,
        cell_volume=float(wfn.celvol),
        bvec=np.asarray(wfn.bvec, dtype=np.float64),
    )

    # Symmetric positive-definite, crystal-covariant bare Coulomb V_q on the q wedge
    wedge_ibz = q_wedge(sym=sym, centroid_indices=cidx, meta=meta, context="test V_q")
    assert wedge_ibz is not None
    tables_q, policy_q = wedge_ibz
    nq_ibz = int(tables_q["q_irr_frac"].shape[0])
    V_wedge_np = np.zeros((nq_ibz, n_pk, n_pk), dtype=np.complex128)
    for iq in range(nq_ibz):
        a = (rng.normal(size=(logical_mu, logical_mu))
             + 1j * rng.normal(size=(logical_mu, logical_mu))) * 0.22
        v_log = a @ a.conj().T + 0.65 * np.eye(logical_mu, dtype=np.complex128)
        qf = tables_q["q_irr_frac"][iq]
        if abs((2.0 * qf[1]) - round(2.0 * qf[1])) < 1e-10:
            v_log = 0.5 * (v_log + v_log[np.ix_(perm_my, perm_my)])
        if trs_allowed and abs((2.0 * qf[0]) - round(2.0 * qf[0])) < 1e-10:
            ph_q = np.exp(2j * np.pi * (L_my_can @ qf))
            v_tmy = np.conj(
                v_log[np.ix_(perm_my, perm_my)] * ph_q[:, None] * np.conj(ph_q)[None, :]
            )
            v_log = 0.5 * (v_log + v_tmy)
        V_wedge_np[iq] = basis.pack_host(basis.pack_host(v_log, axis=0), axis=1)
    face = NamedSharding(mesh, P(None, "x", "y"))
    V_wedge_dev = device_put_process_local(V_wedge_np, face)
    V_wedge_dev, _ = policy_q.project_fixed_q(V_wedge_dev, sym.q_irr_full_idx, donate=True)
    V_wedge_np = np.asarray(V_wedge_dev)
    V_wedge_np = 0.5 * (V_wedge_np + np.swapaxes(V_wedge_np, -1, -2).conj())
    V_op_tmp = QirrOperator(values=device_put_process_local(V_wedge_np, face), **tables_q)
    V_full_pk = np.asarray(V_op_tmp.unfold(mesh))
    q_neg = np.asarray(q_negation_index(kgrid), dtype=np.int64)
    V_full_pk = 0.5 * (V_full_pk + np.conj(V_full_pk[q_neg]))
    V_full_pk = 0.5 * (V_full_pk + np.swapaxes(V_full_pk, -1, -2).conj())
    V_wedge_final = device_put_process_local(
        V_full_pk[np.asarray(tables_q["full_rows"], dtype=np.int64)], face
    )
    V_wedge_final, _ = policy_q.project_fixed_q(V_wedge_final, sym.q_irr_full_idx, donate=True)
    V_q = QirrOperator(values=V_wedge_final, **tables_q)
    return dict(wfns=wfns, meta=meta, sym=sym, V_q=V_q, cidx=cidx, plan=plan, basis=basis)


def _make_gn_ppm_config():
    from gw.gw_config import (
        ComputeMode, DynamicSigmaConfig, HeadCorrection, MPAConfig,
        PPMConfig, ScreeningDiagrams,
    )
    from gw.minimax_screening import MinimaxConfig

    ppm_cfg = PPMConfig(
        model="gn",
        omega_p=1.25,
        fallback_omega=2.0,
        head_omega_h_ry=None,
        invalid_mode="static_limit",
    )
    sigma_cfg = DynamicSigmaConfig(
        omega_min_ev=-5.0,
        omega_max_ev=5.0,
        omega_step_ev=0.5,
        regularization_ev=0.4,
        window_edge_factor=1.5,
        sigma_at_dft_energies=True,
        quadrature_eps=1e-4,
    )
    mpa_cfg = MPAConfig(
        n_poles=1,
        sampling_alpha=None,
        sampling_alpha_provenance="default",
        sampling_schedule="nested",
        pole_solver="loewner",
        varpi_near_ry=0.1,
        varpi_far_ry=1.0,
        metal_origin_shift_ry=None,
        pole_batch_size=4,
    )
    return NS(
        compute_mode=ComputeMode.GN_PPM,
        write_restart_tensors=False,
        sys_dim=3,
        do_G0=False,
        bispinor=False,
        bispinor_gw="bare_transverse",
        self_consistent=False,
        ppm=ppm_cfg,
        sigma=sigma_cfg,
        mpa=mpa_cfg,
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
        head=NS(correction=HeadCorrection.OFF),
        debug=NS(
            gn_ppm_coarsen_extreme_tails=True,
            odd_sigma_zero_d_reference=False,
        ),
    )


def _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, *, trs_allowed: bool):
    from gw.ppm_sigma import fit_ppm
    from symmetry_maps import QirrOperator, q_negation_index

    W0_op = QirrOperator.of(W_res["static"])
    Wp_op = QirrOperator.of(W_res["probe"])
    V_op = QirrOperator.of(V_q)
    on_wedge = not W0_op.is_whole_zone()
    if on_wedge:
        W0_val = W0_op.values
        Wp_val = Wp_op.values
        V_val = V_op.restrict(W0_op).values
        q_star = W0_op.star_sizes()
        q_partner = W0_op.minus_q_partner(meta.kgrid, mesh)
        q_neg = None
        q_wedge_arg = dataclasses.replace(W0_op, values=None, load=None)
    else:
        W0_val = W0_op.unfold(mesh)
        Wp_val = Wp_op.unfold(mesh)
        V_val = V_op.unfold(mesh)
        q_star = None
        q_partner = None
        q_neg = q_negation_index(meta.kgrid)
        q_wedge_arg = None
    return fit_ppm(
        W0_val, Wp_val, V_val,
        probe_omega=1j * float(cfg.ppm.omega_p),
        mesh_xy=mesh,
        fallback_omega=float(cfg.ppm.fallback_omega),
        n_mu_logical=int(meta.n_rmu),
        mu_active_mask=meta.mu_active_mask,
        q_neg_index=q_neg,
        coarsen_extreme_tails=bool(cfg.screening.coarsen_extreme_tails),
        ordered_orientations=(not bool(trs_allowed)),
        q_star=q_star,
        q_partner=q_partner,
        q_wedge=q_wedge_arg,
        print_fn=lambda *a, **k: None,
    )


# ---------------------------------------------------------------------------
# Test 1: conj_b=True parity + zero-spike placement + 2D slab gathers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("use_band_range", [False, True])
def test_w27c_1_conj_b_parity_and_placement_p4(ns, use_band_range):
    from common.collectives import device_put_process_local
    from distrib_la import gemm_plan
    from gw.greens_function_kernel import build_G_parents, green_right_operand
    from gw.ppm_tau_kernel import sigma_pass_bytes
    from gw.subtile_stream import (
        GREEN_ROWS_SPEC,
        gather_col_slab_program,
        gather_row_slab_program,
        green_operand_program,
    )

    mesh = _mesh4((2, 2))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    rng = np.random.default_rng(27100 + 10 * ns + int(use_band_range))
    n_par = 4
    nb = 8
    n_mu = 12  # local_rows = local_cols = 6
    nb_proj = 4

    # Construct raw face operands: left (n_par, ns, n_mu, nb), right (n_par, nb, ns, n_mu)
    psi_mun_np = (
        rng.normal(size=(n_par, ns, n_mu, nb))
        + 1j * rng.normal(size=(n_par, ns, n_mu, nb))
    )
    psi_nmu_np = np.transpose(psi_mun_np, (0, 3, 1, 2)).copy()
    psi_mun = device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_nmu = device_put_process_local(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))

    # A) green_operand_program("axis", conj_on_load=True vs False)
    place_preconj = green_operand_program(mesh, "axis", conj_on_load=False)
    place_conjb = green_operand_program(mesh, "axis", conj_on_load=True)
    left_pre, right_pre = place_preconj(psi_mun, psi_nmu)
    left_cb, right_cb = place_conjb(psi_mun, psi_nmu)

    ref_left = np.transpose(psi_mun_np, (0, 2, 1, 3))  # (n_par, n_mu, ns, nb)
    ref_right_unconj = np.swapaxes(psi_nmu_np, 2, 3).reshape(n_par, nb, n_mu * ns)
    ref_right_conj = np.conj(ref_right_unconj)

    assert float(np.max(np.abs(np.asarray(left_pre) - ref_left))) == 0.0
    assert float(np.max(np.abs(np.asarray(left_cb) - ref_left))) == 0.0
    assert float(np.max(np.abs(np.asarray(right_pre) - ref_right_conj))) == 0.0
    assert float(np.max(np.abs(np.asarray(right_cb) - ref_right_unconj))) == 0.0
    assert float(np.max(np.abs(np.asarray(green_right_operand(psi_nmu)) - ref_right_conj))) == 0.0

    # B) build_G_parents(..., conj_right=True) vs pre-conjugated right for G AND antiunitary Gt
    # Plan stub with antiunitary children on parents {1, 2, 3} (parent 0 is Gamma, purely spatial)
    k_plan = NS(
        mesh_xy=mesh,
        n_parent=n_par,
        n_full=6,
        n_sym_spatial=2,
        sym_idx=np.array([0, 1, 2, 3, 2, 0], dtype=np.int32),
        irr_idx=np.array([0, 1, 1, 2, 3, 0], dtype=np.int32),
    )
    g_plan = gemm_plan(
        mesh, m=n_mu * ns, k=nb, n=n_mu * ns, nq=n_par,
        dtype=jnp.complex128, layout="axis", enable_active_range=True, warmup=False,
    )
    # psi_xn for build_G_parents has shape (n_par, ns, n_mu, nb) at P(None, None, 'x', None)
    psi_xn_axis = jax.lax.with_sharding_constraint(
        jnp.transpose(left_cb, (0, 2, 1, 3)),
        NamedSharding(mesh, P(None, None, "x", None)),
    )
    phases_cplx = device_put_process_local(
        rng.normal(size=(n_par, nb)) + 1j * rng.normal(size=(n_par, nb)),
        NamedSharding(mesh, P()),
    )
    band_range = (
        (jnp.array([1, 0, 2, 1], dtype=jnp.int32), jnp.array([6, 5, 8, 7], dtype=jnp.int32))
        if use_band_range else None
    )

    pg_ref = build_G_parents(
        psi_xn_axis, None, phases=phases_cplx, layout="axis", gemm=g_plan,
        k_unfold_plan=k_plan, real_weights=False, band_range=band_range,
        right=right_pre, conj_right=False,
    )
    pg_cb = build_G_parents(
        psi_xn_axis, None, phases=phases_cplx, layout="axis", gemm=g_plan,
        k_unfold_plan=k_plan, real_weights=False, band_range=band_range,
        right=right_cb, conj_right=True,
    )
    err_G = float(np.max(np.abs(np.asarray(pg_cb.G) - np.asarray(pg_ref.G))))
    err_Gt = float(np.max(np.abs(np.asarray(pg_cb.transpose) - np.asarray(pg_ref.transpose))))
    assert err_G < 1e-14, f"conj_b=True G parity failed (ns={ns}, br={use_band_range}): {err_G:.3e}"
    assert err_Gt < 1e-14, f"conj_b=True Gt parity failed (ns={ns}, br={use_band_range}): {err_Gt:.3e}"

    # Also verify real weights (conj_partner=True)
    phases_real = device_put_process_local(
        rng.normal(size=(n_par, nb)), NamedSharding(mesh, P()),
    )
    pg_r_ref = build_G_parents(
        psi_xn_axis, None, phases=phases_real, layout="axis", gemm=g_plan,
        k_unfold_plan=k_plan, real_weights=True, band_range=band_range,
        right=right_pre, conj_right=False,
    )
    pg_r_cb = build_G_parents(
        psi_xn_axis, None, phases=phases_real, layout="axis", gemm=g_plan,
        k_unfold_plan=k_plan, real_weights=True, band_range=band_range,
        right=right_cb, conj_right=True,
    )
    err_Gr = float(np.max(np.abs(np.asarray(pg_r_cb.G) - np.asarray(pg_r_ref.G))))
    assert err_Gr < 1e-14, f"conj_b=True real-weight G parity failed: {err_Gr:.3e}"
    assert pg_r_cb.conj_partner is True and pg_r_cb.transpose is None

    # C) gather_col_slab_program & gather_row_slab_program exactness + masking + compile count == 1
    S_mu, S_nu = 3, 3
    col_fn_derived = gather_col_slab_program(
        mesh, S_nu, ns, has_proj=True, conj_on_load=True, proj_nb=nb_proj, input_layout="face",
    )
    row_fn_derived = gather_row_slab_program(
        mesh, S_mu, ns, has_proj=True, proj_nb=nb_proj, input_layout="face",
    )
    col_fn_noproj = gather_col_slab_program(
        mesh, S_nu, ns, has_proj=False, conj_on_load=True, input_layout="face",
    )
    row_fn_noproj = gather_row_slab_program(
        mesh, S_mu, ns, has_proj=False, input_layout="face",
    )
    local_mu = n_mu // px
    local_nu = n_mu // py
    for cs, clo, chi in [(0, 0, 3), (2, 1, 3), (3, 0, 2)]:
        psi_rc, proj_rc = col_fn_derived(psi_nmu, np.int32(cs), np.int32(clo), np.int32(chi))
        psi_rc_np = col_fn_noproj(psi_nmu, np.int32(cs))
        assert float(np.max(np.abs(np.asarray(psi_rc) - np.asarray(psi_rc_np)))) == 0.0
        # Build reference per Y shard
        ref_r_shards = []
        ref_pr_shards = []
        for iy in range(py):
            sl = psi_nmu_np[:, :, :, iy * local_nu + cs : iy * local_nu + cs + S_nu]
            ref_r_shards.append(np.swapaxes(sl, 2, 3).reshape(n_par, nb, S_nu * ns))
            pr = np.transpose(sl[:, :nb_proj, :, :], (0, 2, 3, 1)).copy()
            mask = (np.arange(S_nu) >= clo) & (np.arange(S_nu) < chi)
            pr[:, :, ~mask, :] = 0.0
            ref_pr_shards.append(pr)
        assert float(np.max(np.abs(np.asarray(psi_rc) - np.concatenate(ref_r_shards, axis=2)))) == 0.0
        assert float(np.max(np.abs(np.asarray(proj_rc) - np.concatenate(ref_pr_shards, axis=2)))) == 0.0

    for rs in (0, 2, 3):
        psi_lb, proj_lb = row_fn_derived(psi_mun, np.int32(rs))
        psi_lb_np = row_fn_noproj(psi_mun, np.int32(rs))
        assert float(np.max(np.abs(np.asarray(psi_lb) - np.asarray(psi_lb_np)))) == 0.0
        assert psi_lb.sharding.is_equivalent_to(NamedSharding(mesh, GREEN_ROWS_SPEC), psi_lb.ndim)
        ref_l_shards = []
        ref_pl_shards = []
        for ix in range(px):
            sl = psi_mun_np[:, :, ix * local_mu + rs : ix * local_mu + rs + S_mu, :]
            ref_l_shards.append(np.transpose(sl, (0, 2, 1, 3)))
            ref_pl_shards.append(np.transpose(sl[:, :, :, :nb_proj], (0, 3, 1, 2)))
        assert float(np.max(np.abs(np.asarray(psi_lb) - np.concatenate(ref_l_shards, axis=1)))) == 0.0
        assert float(np.max(np.abs(np.asarray(proj_lb) - np.concatenate(ref_pl_shards, axis=3)))) == 0.0

    assert col_fn_derived._cache_size() == 1
    assert row_fn_derived._cache_size() == 1

    # D) sigma_pass_bytes conj_on_load=True reduces axis operand bytes by exactly 1*psi_1 (nb*nu)
    kw = dict(
        nk=27, n_parent=10, n_w=10, nb=2000, nb_sig=400, n_rmu=4000,
        ns=ns, px=4, py=4, partner=1, static=False, R=100, passes=10,
        sum_layout="axis", stores_rows_in_kernel=True, fused_w=True,
        scratch=lambda _rows: 0,
    )
    p_pre = sigma_pass_bytes(**kw, conj_on_load=False)
    p_cb = sigma_pass_bytes(**kw, conj_on_load=True)
    expected_delta = 16 * 10 * ns * 2000 * (4000 // 4)
    assert p_pre["new"] - p_cb["new"] == expected_delta


# ---------------------------------------------------------------------------
# Test 2: PJRT-safe <= 512 MiB 2D QHostSpill streaming & chunk cap enforcement
# ---------------------------------------------------------------------------


def test_w27c_2_q_host_subtile_streaming_and_chunk_cap_p4(monkeypatch):
    from common import collectives

    mesh = _mesh4((2, 2))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))

    nq = 5
    local_mu, local_nu = 7, 6
    n_mu, n_nu = px * local_mu, py * local_nu
    rng = np.random.default_rng(27201)
    full_ref = (
        rng.normal(size=(nq, n_mu, n_nu)) + 1j * rng.normal(size=(nq, n_mu, n_nu))
    ).astype(np.complex128)

    # Pre-allocated writable QHostSpill
    spill = collectives.allocate_q_host_spill(
        (nq, n_mu, n_nu), np.complex128, sh_3d, preallocate=True,
    )
    for q in range(nq):
        assert spill.q_shards[q] is not None
        for buf in spill.q_shards[q].values():
            assert buf.flags.writeable and buf.flags.c_contiguous

    # Partition into overlapping padded sub-tiles with non-zero (rlo, rhi, clo, chi) spans
    S_mu, S_nu = 4, 4
    row_tiles = [(0, 0, 4), (3, 1, 4)]  # live [0, 4) and [4, 7)
    col_tiles = [(0, 0, 3), (2, 1, 4)]  # live [0, 3) and [3, 6)

    # Enforce strict chunk cap (128 bytes << single 1-q subtile 192 B) and spy on H2D & D2H
    cap_bytes = 128
    monkeypatch.setattr(collectives, "_H2D_CHUNK_BYTES", cap_bytes)

    d2h_bytes: list[int] = []
    h2d_bytes: list[int] = []
    orig_slice = collectives._dynamic_slice_subtile_3d
    orig_put = collectives.put_local_device_shards

    def _spy_slice(*args, **kwargs):
        out = orig_slice(*args, **kwargs)
        d2h_bytes.append(int(out.nbytes))
        return out

    def _spy_put(global_shape, sharding, local_pairs):
        for _dev, arr in local_pairs:
            h2d_bytes.append(int(np.asarray(arr).nbytes))
        return orig_put(global_shape, sharding, local_pairs)

    monkeypatch.setattr(collectives, "_dynamic_slice_subtile_3d", _spy_slice)
    monkeypatch.setattr(collectives, "put_local_device_shards", _spy_put)

    # Write all (b, c) sub-tiles into spill (with poison sentinels in dead halo!)
    for rs, rlo, rhi in row_tiles:
        for cs, clo, chi in col_tiles:
            sub_np = np.full((nq, px * S_mu, py * S_nu), 999.0 - 777.0j, dtype=np.complex128)
            for ix in range(px):
                for iy in range(py):
                    sub_np[
                        :,
                        ix * S_mu + rlo : ix * S_mu + rhi,
                        iy * S_nu + clo : iy * S_nu + chi,
                    ] = full_ref[
                        :,
                        ix * local_mu + rs + rlo : ix * local_mu + rs + rhi,
                        iy * local_nu + cs + clo : iy * local_nu + cs + chi,
                    ]
            sub_dev = collectives.device_put_process_local(sub_np, sh_3d)
            collectives.write_q_host_subtile(
                spill, sub_dev, rs, rlo, rhi, cs, clo, chi, delete=True,
            )

    assert len(d2h_bytes) > 4, f"expected multi-strip D2H chunking, got {len(d2h_bytes)} calls"
    # Note: _spy_slice captures per-device shard bytes; total host-side transfer across devices
    # per strip is <= cap_bytes (or 1-q minimum strip).
    assert max(d2h_bytes) <= cap_bytes, f"D2H strip exceeded cap {cap_bytes}: max={max(d2h_bytes)}"

    # Full restored host buffer must match full_ref bit-for-bit!
    reconstructed = np.asarray(collectives.restore_q_host_spill(spill, consume=False))
    assert float(np.max(np.abs(reconstructed - full_ref))) == 0.0

    # Now stream every (b, c) sub-tile back to 4D device arrays with consume=False then consume=True
    h2d_bytes.clear()
    tiles_all = [(rs, cs) for rs, _, _ in row_tiles for cs, _, _ in col_tiles]
    for idx_t, (rs, cs) in enumerate(tiles_all):
        is_last = idx_t == len(tiles_all) - 1
        arr_4d = collectives.stream_q_host_subtile_4d(
            spill, rs, S_mu, cs, S_nu, sh_4d, consume=is_last,
        )
        assert arr_4d.shape == (1, nq, px * S_mu, py * S_nu)
        got = np.asarray(arr_4d)[0]
        exp = np.empty_like(got)
        for ix in range(px):
            for iy in range(py):
                exp[:, ix * S_mu : (ix + 1) * S_mu, iy * S_nu : (iy + 1) * S_nu] = full_ref[
                    :,
                    ix * local_mu + rs : ix * local_mu + rs + S_mu,
                    iy * local_nu + cs : iy * local_nu + cs + S_nu,
                ]
        assert float(np.max(np.abs(got - exp))) == 0.0
        arr_4d.delete()

    assert len(h2d_bytes) > len(tiles_all), "expected multi-strip H2D streaming under cap"
    assert max(h2d_bytes) <= cap_bytes, f"H2D strip exceeded cap {cap_bytes}: max={max(h2d_bytes)}"
    # After consume=True on final tile, all q slots must be released
    assert all(slot is None for slot in spill.q_shards)


# ---------------------------------------------------------------------------
# Test 3: 2D (mu_b, nu_c) Sub-Tile "axis" Sigma_c parity + amortized finish
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trs_allowed", [True, False])
def test_w27c_3_sigma_2d_subtile_axis_parity_and_amortized_finish_p4(monkeypatch, trs_allowed):
    from common import collectives
    from common.units import RYD_TO_EV
    from ffi import fft as F
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.minimax_screening import build_static_quadrature
    from gw.mpa import sigma as _sigma_mod
    from gw.mpa.sigma import (
        MemoryPoleSource,
        branches_for_omega_grid,
        clear_w_loads,
        compute_sigma_c_mpa_omega_grid,
    )
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    from gw.ppm_sigma import fit_ppm, on_shell_request, ppm_fermi_frame
    from gw.screening import compute_screening_model
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    fx = _build_ibz_crystal_fixture(mesh, trs_allowed=trs_allowed, seed=27300 + int(trs_allowed))
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    k_plan = wfns.green_parent.plan
    cfg = _make_gn_ppm_config()

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        W_res = compute_screening_model(
            ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
            run_dir="/tmp", label="w27c_sig", material_class="insulator",
            _force_host_staged=False, print_fn=lambda *a, **k: None,
        )
        ppm_res = _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, trs_allowed=trs_allowed)

        # Build clean live-masked pole fields directly (mirrors ppm_sigma)
        enk_full = jnp.asarray(wfns.enk, dtype=jnp.float64)
        occ_full = jnp.asarray(wfns.occ, dtype=jnp.float64)
        efermi_ry = float(jax.device_get(ppm_fermi_frame(enk_full, occ_full)))
        E_cond = jnp.maximum(enk_full - efermi_ry, 0.0)
        H_val = jnp.maximum(efermi_ry - enk_full, 0.0)
        cond_mask = occ_full <= 0.5
        val_mask = occ_full > 0.5

        Om_abs = jnp.maximum(jnp.real(ppm_res.Omega_q), 0.0).astype(jnp.float64)
        valid = jnp.asarray(ppm_res.valid_mask_q, dtype=bool)
        live = (Om_abs > 1e-14) & valid
        Om_live = jnp.where(live, Om_abs, 0.0)
        B_live = jnp.where(live, jnp.asarray(ppm_res.B_q, dtype=jnp.complex128), 0.0)
        D_live = (
            None if ppm_res.B_odd_q is None
            else jnp.where(live, jnp.asarray(ppm_res.B_odd_q, dtype=jnp.complex128), 0.0)
        )
        if not trs_allowed:
            assert D_live is not None
            assert float(jax.device_get(jnp.max(jnp.abs(D_live)))) > 1e-8

        def _make_pole_source(host_staged: bool):
            prov = {"source": "test_w27c", "trs_allowed": bool(trs_allowed)}
            if host_staged:
                return MemoryPoleSource(
                    collectives.spill_to_q_host(Om_live, delete=False),
                    collectives.spill_to_q_host(B_live, delete=False),
                    None if D_live is None else collectives.spill_to_q_host(D_live, delete=False),
                    consume=False, n_mu_logical=int(meta.n_rmu), mesh_xy=mesh,
                    q_wedge=ppm_res.q_wedge, already_packed=True,
                    active_mask=meta.mu_basis.active_mask, provenance=prov, host_staged=True,
                )
            return MemoryPoleSource(
                Om_live[None], B_live[None], None if D_live is None else D_live[None],
                consume=False, n_mu_logical=int(meta.n_rmu), mesh_xy=mesh,
                q_wedge=ppm_res.q_wedge, already_packed=True,
                active_mask=meta.mu_basis.active_mask, provenance=prov, host_staged=False,
            )

        # A) omega_grid_ry + band_brackets (6, 8) + resident & QHostSpill across 2x2, 3x2, 2x1
        omega_grid_ry = np.array([-0.4, 0.0, 0.5], dtype=np.float64)
        br_grid = branches_for_omega_grid(
            omega_grid_ry, E_cond=E_cond, H_val=H_val, cond_mask=cond_mask, val_mask=val_mask,
        )
        band_brackets = ((0, 6), (6, 8))
        band_counts = (6, 8)

        ref_grid = compute_sigma_c_mpa_omega_grid(
            wfns, _make_pole_source(False), meta, mesh,
            efermi_ry=efermi_ry, omega_grid_ry=omega_grid_ry, sigma_branches=br_grid,
            regularization_width_ry=0.5 / RYD_TO_EV, quadrature_eps=1e-6,
            omega_grid_step_ry=0.5 / RYD_TO_EV,
            band_brackets=band_brackets, band_counts=band_counts,
            analytic_line=False, odd_reference=False, consume_source=False,
            _force_pole_slabs=1, print_fn=lambda *a, **k: None,
        )
        ref_pts = [np.asarray(ref_grid.sigma_c_kij.point(i)) for i in range(len(band_counts))]

        for grid_2d in ((2, 2), (3, 2), (2, 1)):
            for hs in (False, True):
                got = compute_sigma_c_mpa_omega_grid(
                    wfns, _make_pole_source(hs), meta, mesh,
                    efermi_ry=efermi_ry, omega_grid_ry=omega_grid_ry, sigma_branches=br_grid,
                    regularization_width_ry=0.5 / RYD_TO_EV, quadrature_eps=1e-6,
            omega_grid_step_ry=0.5 / RYD_TO_EV,
                    band_brackets=band_brackets, band_counts=band_counts,
                    analytic_line=False, odd_reference=False, consume_source=False,
                    _force_subtile_2d=grid_2d, print_fn=lambda *a, **k: None,
                )
                for i_pt, nb_c in enumerate(band_counts):
                    err = float(np.max(np.abs(np.asarray(got.sigma_c_kij.point(i_pt)) - ref_pts[i_pt])))
                    assert err < 1e-13, (
                        f"Sigma 2D {grid_2d} hs={hs} trs={trs_allowed} nb={nb_c} parity failed: {err:.3e}"
                    )

        # B) OnShellRequest + defer_finish=True + cross-slab amortized DeviceOmegaAccumulator.finish()
        e_dft_ev = np.asarray(wfns.enk[:, :meta.nb_sigma], dtype=np.float64) * RYD_TO_EV
        e_eval_ev = e_dft_ev + 0.07
        ef_ev = efermi_ry * RYD_TO_EV
        req = on_shell_request(
            e_eval_rel_ev=e_eval_ev - ef_ev,
            e_dft_rel_ev=e_dft_ev - ef_ev,
            omega_range_ev=np.array([-5.0, 5.0], dtype=np.float64),
            out_of_grid="static",
            irr_idx=k_plan.irr_idx,
            n_parent=k_plan.n_parent,
        )
        br_os = branches_for_omega_grid(
            req.frequencies_ry, E_cond=E_cond, H_val=H_val, cond_mask=cond_mask, val_mask=val_mask,
        )

        ref_os = compute_sigma_c_mpa_omega_grid(
            wfns, _make_pole_source(False), meta, mesh,
            efermi_ry=efermi_ry, request=req, sigma_branches=br_os,
            regularization_width_ry=0.5 / RYD_TO_EV, quadrature_eps=1e-6,
            omega_grid_step_ry=0.5 / RYD_TO_EV,
            band_brackets=band_brackets, band_counts=band_counts,
            analytic_line=False, odd_reference=False, consume_source=False,
            _force_pole_slabs=1, print_fn=lambda *a, **k: None,
        )
        ref_os_pts = [ref_os.sigma_c_kij.point(i) for i in range(len(band_counts))]

        # Spy on DeviceOmegaAccumulator instances to verify amortized slab finish (<= 2 collectives)
        seen_accs: list[DeviceOmegaAccumulator] = []
        orig_begin = DeviceOmegaAccumulator.begin_slab_accumulation

        def _spy_begin(self, *args, **kwargs):
            ok = orig_begin(self, *args, **kwargs)
            seen_accs.append(self)
            return ok

        monkeypatch.setattr(DeviceOmegaAccumulator, "begin_slab_accumulation", _spy_begin)

        for grid_2d in ((2, 2), (3, 2)):
            seen_accs.clear()
            got_os = compute_sigma_c_mpa_omega_grid(
                wfns, _make_pole_source(True), meta, mesh,
                efermi_ry=efermi_ry, request=req, sigma_branches=br_os,
                regularization_width_ry=0.5 / RYD_TO_EV, quadrature_eps=1e-6,
            omega_grid_step_ry=0.5 / RYD_TO_EV,
                band_brackets=band_brackets, band_counts=band_counts,
                analytic_line=False, odd_reference=False, consume_source=False,
                _force_subtile_2d=grid_2d, print_fn=lambda *a, **k: None,
            )
            assert len(seen_accs) >= 1
            for acc in seen_accs:
                assert acc.slab_finish_collectives <= 2, (
                    f"expected <= 2 amortized finish collectives, got {acc.slab_finish_collectives}"
                )
            for i_pt, nb_c in enumerate(band_counts):
                pt_g = got_os.sigma_c_kij.point(i_pt)
                pt_r = ref_os_pts[i_pt]
                err_pair = float(np.max(np.abs(np.asarray(pt_g.pair) - np.asarray(pt_r.pair))))
                err_slots = float(np.max(np.abs(np.asarray(pt_g.slots) - np.asarray(pt_r.slots))))
                assert err_pair < 1e-13, f"OnShell {grid_2d} pair err (trs={trs_allowed}, nb={nb_c}): {err_pair:.3e}"
                assert err_slots < 1e-13, f"OnShell {grid_2d} slots err (trs={trs_allowed}, nb={nb_c}): {err_slots:.3e}"

        # C) clear_w_loads() releases _W_LOADS (already cleared in finally, test explicit populate+clear)
        assert len(_sigma_mod._W_LOADS) == 0
        _sigma_mod._W_LOADS[("dummy",)] = "sentinel"
        clear_w_loads()
        assert len(_sigma_mod._W_LOADS) == 0


# ---------------------------------------------------------------------------
# Test 4: 2D (mu_b, nu_c) Sub-Tile "axis" chi0 parity (resident & QHostSpill)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trs_allowed", [True, False])
def test_w27c_4_chi0_2d_subtile_axis_parity_p4(monkeypatch, trs_allowed):
    from common import collectives
    from ffi import fft as F
    from gw.minimax_screening import build_imag_probe_response_rule, build_static_quadrature
    from gw.w_isdf import (
        compute_chi0,
        compute_chi0_imag_ordered,
        precompile_chi0,
        precompile_chi0_imag_ordered,
    )
    from lxkit import memory
    from symmetry_maps import q_negation_index

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    fx = _build_ibz_crystal_fixture(mesh, trs_allowed=trs_allowed, seed=27400 + int(trs_allowed))
    wfns, meta, sym = fx["wfns"], fx["meta"], fx["sym"]
    cfg = _make_gn_ppm_config()

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        q_ibz = tuple(int(v) for v in np.asarray(sym.q_irr_full_idx, dtype=np.int64))
        q_neg = np.asarray(q_negation_index(meta.kgrid), dtype=np.int64)

        if trs_allowed:
            # Test BOTH full-BZ (selected_q=None) and IBZ (selected_q=q_ibz)
            for sel_q in (None, q_ibz):
                ref = compute_chi0(
                    wfns, quad, meta, mesh,
                    energy_reference=e_ref, selected_q=sel_q, _force_chi_subtile_2d=None,
                )
                ref_np = np.asarray(ref)

                # Precompile check with return_host_spill=True
                if sel_q is not None:
                    precompile_chi0(
                        wfns, quad, meta, mesh,
                        energy_reference=e_ref, selected_q=sel_q,
                        return_host_spill=True, _force_chi_subtile_2d=(2, 2),
                    )

                for grid_2d in ((2, 2), (3, 2)):
                    # Resident acc0
                    got_res = compute_chi0(
                        wfns, quad, meta, mesh,
                        energy_reference=e_ref, selected_q=sel_q,
                        return_host_spill=False, _force_chi_subtile_2d=grid_2d,
                    )
                    assert isinstance(got_res, jax.Array)
                    err_r = float(np.max(np.abs(np.asarray(got_res) - ref_np)))
                    assert err_r < 1e-13, f"chi0 2D {grid_2d} resident sel={sel_q is not None}: {err_r:.3e}"

                    # Direct QHostSpill streaming (zero GPU acc0!)
                    got_hs = compute_chi0(
                        wfns, quad, meta, mesh,
                        energy_reference=e_ref, selected_q=sel_q,
                        return_host_spill=True, _force_chi_subtile_2d=grid_2d,
                    )
                    assert collectives.is_host_spill(got_hs)
                    got_hs_np = np.asarray(collectives.restore_q_host_spill(got_hs, consume=True))
                    err_h = float(np.max(np.abs(got_hs_np - ref_np)))
                    assert err_h < 1e-13, f"chi0 2D {grid_2d} host_spill sel={sel_q is not None}: {err_h:.3e}"
        else:
            quad_probe = build_imag_probe_response_rule(
                quad, float(cfg.ppm.omega_p), cfg.minimax_config,
                with_odd_kernel=True, print_fn=None,
            )
            for sel_q in (None, q_ibz):
                ref = compute_chi0_imag_ordered(
                    wfns, quad_probe, meta, mesh,
                    q_neg_index=q_neg, energy_reference=e_ref,
                    selected_q=sel_q, _force_chi_subtile_2d=None,
                )
                ref_np = np.asarray(ref)

                if sel_q is not None:
                    precompile_chi0_imag_ordered(
                        wfns, quad_probe, meta, mesh,
                        q_neg_index=q_neg, energy_reference=e_ref,
                        selected_q=sel_q, return_host_spill=True,
                        _force_chi_subtile_2d=(2, 2),
                    )

                for grid_2d in ((2, 2), (3, 2)):
                    got_res = compute_chi0_imag_ordered(
                        wfns, quad_probe, meta, mesh,
                        q_neg_index=q_neg, energy_reference=e_ref,
                        selected_q=sel_q, return_host_spill=False,
                        _force_chi_subtile_2d=grid_2d,
                    )
                    assert isinstance(got_res, jax.Array)
                    err_r = float(np.max(np.abs(np.asarray(got_res) - ref_np)))
                    assert err_r < 1e-13, f"chi0_ordered 2D {grid_2d} resident sel={sel_q is not None}: {err_r:.3e}"

                    got_hs = compute_chi0_imag_ordered(
                        wfns, quad_probe, meta, mesh,
                        q_neg_index=q_neg, energy_reference=e_ref,
                        selected_q=sel_q, return_host_spill=True,
                        _force_chi_subtile_2d=grid_2d,
                    )
                    assert collectives.is_host_spill(got_hs)
                    got_hs_np = np.asarray(collectives.restore_q_host_spill(got_hs, consume=True))
                    err_h = float(np.max(np.abs(got_hs_np - ref_np)))
                    assert err_h < 1e-13, f"chi0_ordered 2D {grid_2d} host_spill sel={sel_q is not None}: {err_h:.3e}"


# ---------------------------------------------------------------------------
# Test 5: Planner scaling tests across all production regimes + face fallback
# ---------------------------------------------------------------------------


def _make_scaling_planner_stubs(
    *,
    px: int,
    py: int,
    n_rmu: int,
    ns: int,
    n_parent: int,
    n_q_pole: int,
    nk: int,
    orbit_size: int = 8,
    indivisible_cols: bool = False,
):
    """Lightweight analytical stubs for production-scale planner verification.

    Builds exact orbit-block `lsrc`/`rsrc` tables of size `(1, n_rmu*ns)` so
    `orbit_cuts` produces real orbit boundaries spaced by `orbit_size` without
    allocating multi-GB dense k-tables.
    """
    local_rows = n_rmu // px
    local_cols = n_rmu // py
    assert local_rows * px == n_rmu and local_cols * py == n_rmu

    def _make_src(p_axis: int, local_n: int, spin_n: int, single_orbit: bool) -> np.ndarray:
        out = np.empty((2, p_axis * local_n * spin_n), dtype=np.int32)
        for r in range(p_axis):
            base = r * local_n * spin_n
            idx = np.arange(local_n * spin_n, dtype=np.int32)
            out[0, base : base + local_n * spin_n] = idx
            if single_orbit:
                # Cyclic shift by 1 centroid connects the entire local shard into 1 orbit!
                shift = spin_n
                out[1, base : base + local_n * spin_n] = (idx + shift) % (local_n * spin_n)
            else:
                # Reverse within each orbit_size-centroid block -> exact cuts at multiples of orbit_size!
                blk = np.arange(local_n, dtype=np.int32)
                perm_c = blk.copy()
                for s0 in range(0, local_n, orbit_size):
                    s1 = min(local_n, s0 + orbit_size)
                    perm_c[s0:s1] = perm_c[s0:s1][::-1]
                src = (perm_c[:, None] * spin_n + np.arange(spin_n, dtype=np.int32)[None, :]).reshape(-1)
                out[1, base : base + local_n * spin_n] = src
        return out

    g_tables = NS(
        lsrc=_make_src(px, local_rows, ns, single_orbit=False),
        rsrc=_make_src(py, local_cols, ns, single_orbit=indivisible_cols),
    )
    w_tables = NS(
        lsrc=_make_src(px, local_rows, 1, single_orbit=False),
        rsrc=_make_src(py, local_cols, 1, single_orbit=indivisible_cols),
        n_parent=n_q_pole,
    )
    k_unfold_plan = NS(
        n_parent=n_parent,
        n_full=nk,
        n_sym_spatial=2,
        sym_idx=np.array([0, 2], dtype=np.int32),
        unfold_load_tables=lambda: g_tables,
    )

    @dataclasses.dataclass
    class _QWedgeStub:
        values: object = None
        load: object = None
        trs_rule: str = "pair_transpose"

        def load_tables(self, _mesh):
            return w_tables

    mesh_stub = NS(shape={"x": px, "y": py}, size=px * py)
    return mesh_stub, k_unfold_plan, _QWedgeStub()


def test_w27c_5_planner_scaling_and_face_fallback(monkeypatch):
    import distrib_la
    from common import fft_helpers
    from ffi import fft as ffi_fft
    from gw.mpa.sigma import choose_sigma_pole_slabs
    from gw.ppm_tau_kernel import SigmaSubTile2DPlan
    from gw.w_isdf import ChiSubTile2DPlan, choose_chi_subtile_2d

    # Mock platform & kconv backend helpers for analytical GPU scaling tests
    active_plat = {"p": "CUDA"}
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: active_plat["p"])
    monkeypatch.setattr(
        fft_helpers, "kconv_backend",
        lambda _m, _kg: "mathdx" if active_plat["p"] == "CUDA" else "rocm",
    )
    monkeypatch.setattr(
        ffi_fft, "rocm_kbox_target",
        lambda _m, _kg, _op, _ns: ("gfx90a" if active_plat["p"] == "ROCM" else None),
    )

    # Production scaling cases (real 80 Ry 4x4x4 k-grid has n_parent=10, n_q=10):
    # (name, platform, px, py, n_rmu, nb, nb_sig, ns, kgrid, n_parent, n_q_pole, budget_gb)
    cases = [
        ("50 Ry Run B (20 GB, P=16)", "CUDA", 4, 4, 45100, 5057, 600, 1, (3, 3, 3), 10, 10, 20.0),
        ("80 Ry P=16 (63.4 GB, 73k mu, 20k b)", "CUDA", 4, 4, 73000, 20000, 800, 1, (4, 4, 4), 10, 10, 63.4),
        ("80 Ry P=36 (63.4 GB, 73k mu, 20k b)", "CUDA", 6, 6, 73008, 20000, 800, 1, (4, 4, 4), 10, 10, 63.4),
        ("80 Ry weak P=64 (63.4 GB, 146k mu, 40k b)", "CUDA", 8, 8, 146000, 40000, 1600, 1, (4, 4, 4), 10, 10, 63.4),
        ("80 Ry weak P=256 (63.4 GB, 292k mu, 80k b)", "CUDA", 16, 16, 292000, 80000, 3200, 1, (4, 4, 4), 10, 10, 63.4),
        ("Frontier CrI3 P=4 (9 GB, 14.4k mu, 3009 b, ns=2)", "ROCM", 2, 2, 14400, 3009, 300, 2, (3, 3, 1), 6, 6, 9.0),
        ("Frontier CrI3 P=16 (9 GB, 14.4k mu, 3009 b, ns=2)", "ROCM", 4, 4, 14400, 3009, 300, 2, (6, 6, 1), 19, 19, 9.0),
    ]

    for name, plat, px, py, n_rmu, nb, nb_sig, ns, kgrid, n_par, n_q, budget_gb in cases:
        active_plat["p"] = plat
        nk = int(np.prod(kgrid))
        budget_b = budget_gb * 1e9
        ranks = px * py
        F_bytes = 2.0 * 16.0 * n_par * nb * ns * n_rmu / ranks
        mesh_s, k_plan_s, q_wedge_s = _make_scaling_planner_stubs(
            px=px, py=py, n_rmu=n_rmu, ns=ns, n_parent=n_par, n_q_pole=n_q, nk=nk,
            orbit_size=max(1, min(16, (n_rmu // px) // 32)),
        )
        face_shape = (n_par, nb, n_rmu, ns)

        sig_plan = choose_sigma_pole_slabs(
            k_unfold_plan=k_plan_s,
            q_wedge=q_wedge_s,
            mesh_xy=mesh_s,
            kgrid=kgrid,
            face_shape=face_shape,
            face_band_extent=nb_sig,
            n_q_pole=n_q,
            n_p_batch=1,
            has_odd=(plat == "ROCM"),
            omega_is_complex=False,
            F_bytes=F_bytes,
            budget_bytes=budget_b,
            poles_on_host=True,
        )
        assert isinstance(sig_plan, SigmaSubTile2DPlan), f"Sigma {name} failed to return plan"
        assert sig_plan.is_2d_axis, f"Sigma {name} fell back to face instead of 2D axis! plan={sig_plan}"
        assert 1 <= sig_plan.n_col_slabs <= sig_plan.n_row_slabs, (
            f"Sigma {name} violated N_nu <= N_mu: {sig_plan.n_row_slabs}x{sig_plan.n_col_slabs}"
        )

        chi_plan = choose_chi_subtile_2d(
            mesh_xy=mesh_s,
            kgrid=kgrid,
            k_unfold_plan=k_plan_s,
            face_shape=face_shape,
            n_out=1,
            n_q_out=n_q,
            complex_contour=False,
            real_times=True,
            out_host_spill=True,
            budget_bytes=budget_b,
            F_bytes=F_bytes,
        )
        assert isinstance(chi_plan, ChiSubTile2DPlan), (
            f"chi0 {name} failed to select 2D sub-tile axis! got={chi_plan}"
        )
        assert 1 <= chi_plan.n_col_slabs <= chi_plan.n_row_slabs, (
            f"chi0 {name} violated N_nu <= N_mu: {chi_plan.n_row_slabs}x{chi_plan.n_col_slabs}"
        )

    # Clean fallback to "face" when col_cuts == () (indivisible column orbit) and psi_1 exceeds room!
    active_plat["p"] = "CUDA"
    px, py, n_rmu, nb, nb_sig, ns, n_par, n_q = 4, 4, 73000, 20000, 800, 1, 4, 4
    F_b = 2.0 * 16.0 * n_par * nb * ns * n_rmu / (px * py)
    mesh_fb, k_plan_fb, q_wedge_fb = _make_scaling_planner_stubs(
        px=px, py=py, n_rmu=n_rmu, ns=ns, n_parent=n_par, n_q_pole=n_q, nk=8,
        orbit_size=16, indivisible_cols=True,
    )
    # Give tight room so full psi_right (23.36 GB) cannot fit at N_nu=1!
    tight_budget = F_b + 12.0e9
    sig_fb = choose_sigma_pole_slabs(
        k_unfold_plan=k_plan_fb, q_wedge=q_wedge_fb, mesh_xy=mesh_fb, kgrid=(2, 2, 2),
        face_shape=(n_par, nb, n_rmu, ns), face_band_extent=nb_sig,
        n_q_pole=n_q, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=F_b, budget_bytes=tight_budget, poles_on_host=True,
    )
    assert sig_fb is None or (not sig_fb.is_2d_axis and sig_fb.sum_layout == "face"), (
        f"Expected clean fallback to face when col_cuts == (), got {sig_fb}"
    )

    chi_fb = choose_chi_subtile_2d(
        mesh_xy=mesh_fb, kgrid=(2, 2, 2), k_unfold_plan=k_plan_fb,
        face_shape=(n_par, nb, n_rmu, ns), n_out=1, n_q_out=n_q,
        complex_contour=False, real_times=True, out_host_spill=True,
        budget_bytes=tight_budget, F_bytes=F_b,
    )
    assert chi_fb is None, f"Expected chi0 fallback to None (face) when col_cuts == (), got {chi_fb}"

    # Hard CPU guard: returns None without _force_*
    active_plat["p"] = "CPU"
    assert choose_sigma_pole_slabs(
        k_unfold_plan=k_plan_fb, q_wedge=q_wedge_fb, mesh_xy=mesh_fb, kgrid=(2, 2, 2),
        face_shape=(n_par, nb, n_rmu, ns), face_band_extent=nb_sig,
        n_q_pole=n_q, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=F_b, budget_bytes=tight_budget, poles_on_host=True,
    ) is None
    assert choose_chi_subtile_2d(
        mesh_xy=mesh_fb, kgrid=(2, 2, 2), k_unfold_plan=k_plan_fb,
        face_shape=(n_par, nb, n_rmu, ns), n_out=1, n_q_out=n_q,
        complex_contour=False, real_times=True, out_host_spill=True,
        budget_bytes=tight_budget, F_bytes=F_b,
    ) is None


# ---------------------------------------------------------------------------
# Test 6: Terse kernel-layout receipts & expanded 3-line setup timing
# ---------------------------------------------------------------------------


def test_w27c_6_layout_receipts_and_setup_timing(tmp_path, monkeypatch):
    from gw.gw_jax import _format_isdf_layout_receipt
    from gw.production_report import GWProductionReport
    from lxkit import memory

    # A) ISDF layout receipt formatting across tiers
    fake_isdf = NS(V_qmunu=NS(values=np.zeros((2, 4, 4))))
    r_t1 = _format_isdf_layout_receipt(fake_isdf, [{"name": "zeta_fit.tier1"}])
    assert "Tier-1 resident" in r_t1 and "V_q resident" in r_t1
    r_t2 = _format_isdf_layout_receipt(
        fake_isdf, [{"name": "zeta_fit.mubatch.host_stage0"}, {"name": "cplus.1q_eigh"}, {"name": "v_q.1q"}],
    )
    assert "Tier-2 host-psi(G)" in r_t2 and "eigh 1-q host" in r_t2 and "V_q 1-q host" in r_t2
    r_t3 = _format_isdf_layout_receipt(fake_isdf, [{"name": "zeta_fit.tier3"}])
    assert "Tier-3 host-passes" in r_t3

    # B) Expanded 3-line setup timing in default (non-verbose) GWProductionReport.timings()
    def _rec(name, path, inclusive, peak_self=1e9):
        return {
            "name": name, "path": path, "depth": len(path) - 1, "count": 1,
            "inclusive": float(inclusive), "exclusive": float(inclusive),
            "peak": peak_self, "peak_self": peak_self,
            "peak_ranks": [peak_self, peak_self],
            "peak_self_ranks": [peak_self, peak_self],
            "host": 2e9, "host_rise": 0, "host_ranks": [2e9, 2e9], "host_rise_ranks": None,
        }

    recs = [
        _rec("gw_jax.runtime_stack.mesh", ("gw_jax.runtime_stack.mesh",), 1.50),
        _rec("gw_jax.imports", ("gw_jax.imports",), 1.20),
        _rec("gw_jax.startup", ("gw_jax.startup",), 0.80),
        _rec("gw_jax.sigma", ("gw_jax.sigma",), 6.50, 8e9),
    ]
    out = tmp_path / "gwjax_w27c_setup.out"
    monkeypatch.setattr(memory, "run", lambda: {"budget": 60e9})
    rep = GWProductionReport(str(out), runtime=NS(process_index=0, facts={}), debug=False, stdout=lambda *a: None)
    rep.timings(recs, wall=10.00)
    rep.close()
    txt = out.read_text()
    assert "runtime bring-up" in txt, f"missing 'runtime bring-up' in default timings:\n{txt}"
    assert "pre-main & imports" in txt, f"missing 'pre-main & imports' in default timings:\n{txt}"
    assert "input & deck setup" in txt, f"missing 'input & deck setup' in default timings:\n{txt}"


# ---------------------------------------------------------------------------
# Test 7: Wave 27C polish regression checks (MF-3, MF-4, MF-9a, SF-1, SF-2, SF-5)
# ---------------------------------------------------------------------------


def test_w27c_7_polish_regressions_proj_logical_min_area_memory_plan_and_guards(monkeypatch):
    import distrib_la
    from common import fft_helpers, memory_plan as mp
    from common.collectives import device_put_process_local
    from ffi import fft as ffi_fft
    from gw import stage_inventory as inv
    from gw.mpa.sigma import _SpilledPole4DSubtileSource, choose_sigma_pole_slabs
    from gw.subtile_stream import gather_col_slab_program, gather_row_slab_program
    from gw.w_isdf import choose_chi_subtile_2d

    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(27701)

    # MF-3: proj_logical < proj_nb explicitly zero-pads tail bands [proj_logical:proj_nb]
    n_par, nb_tot, n_mu, ns = 2, 8, 8, 1
    proj_logical, proj_carrier = 3, 4
    psi_mun_np = rng.normal(size=(n_par, ns, n_mu, nb_tot)) + 1j * rng.normal(size=(n_par, ns, n_mu, nb_tot))
    psi_nmu_np = np.transpose(psi_mun_np, (0, 3, 1, 2)).copy()
    psi_mun = device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_nmu = device_put_process_local(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))

    col_fn = gather_col_slab_program(
        mesh, 2, ns, has_proj=True, conj_on_load=True,
        proj_nb=proj_carrier, proj_logical=proj_logical, input_layout="face",
    )
    row_fn = gather_row_slab_program(
        mesh, 2, ns, has_proj=True,
        proj_nb=proj_carrier, proj_logical=proj_logical, input_layout="face",
    )
    _, proj_c = col_fn(psi_nmu, np.int32(0), np.int32(0), np.int32(2))
    _, proj_r = row_fn(psi_mun, np.int32(0))
    assert np.all(np.asarray(proj_c)[:, :, :, proj_logical:] == 0.0)
    assert np.all(np.asarray(proj_r)[:, proj_logical:, :, :] == 0.0)
    assert float(np.max(np.abs(np.asarray(proj_c)[:, :, :, :proj_logical]))) > 0.0
    assert float(np.max(np.abs(np.asarray(proj_r)[:, :proj_logical, :, :]))) > 0.0

    # SF-5: non-square mesh refused for face_mun / face_nmu projection sharding
    mesh_rect = _mesh4((4, 1))
    with pytest.raises(ValueError, match="square mesh"):
        gather_col_slab_program(mesh_rect, 2, 1, has_proj=True, proj_nb=None, proj_sharding_kind="face_mun")
    with pytest.raises(ValueError, match="square mesh"):
        gather_row_slab_program(mesh_rect, 2, 1, has_proj=True, proj_nb=None, proj_sharding_kind="face_nmu")

    # MF-4: _SpilledPole4DSubtileSource spills 4D poles with delete=True and reads bit-exact subtiles
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    om_np = rng.uniform(0.5, 2.0, size=(2, 3, 4, 4))
    b_np = rng.normal(size=(2, 3, 4, 4)) + 1j * rng.normal(size=(2, 3, 4, 4))
    om_d = device_put_process_local(om_np, sh4)
    b_d = device_put_process_local(b_np, sh4)
    src = _SpilledPole4DSubtileSource(om_d, b_d, None, mesh, delete=True)
    assert om_d.is_deleted() and b_d.is_deleted()
    try:
        om_sub, b_sub, d_sub = src.read_subtile_2d(0, 1, 1, 1, include_odd=True, consume=True)
        assert d_sub is None
        assert om_sub.shape == (2, 3, 2, 2) and b_sub.shape == (2, 3, 2, 2)
        for ix in range(2):
            for iy in range(2):
                np.testing.assert_array_equal(
                    np.asarray(om_sub)[:, :, ix:ix + 1, iy:iy + 1],
                    om_np[:, :, 2 * ix:2 * ix + 1, 2 * iy + 1:2 * iy + 2],
                )
                np.testing.assert_array_equal(
                    np.asarray(b_sub)[:, :, ix:ix + 1, iy:iy + 1],
                    b_np[:, :, 2 * ix:2 * ix + 1, 2 * iy + 1:2 * iy + 2],
                )
        om_sub.delete()
        b_sub.delete()
    finally:
        src.release()

    # SF-1: REAL 80 Ry MoS2 8x8 3x3x1 P=16 picks exact optimal min-area 2x2 R=192 in Sigma & chi0
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(fft_helpers, "kconv_backend", lambda _m, _kg: "mathdx")
    monkeypatch.setattr(ffi_fft, "rocm_kbox_target", lambda _m, _kg, _op, _ns: None)
    px, py, n_rmu, nb, nb_sig, ns_80, n_par_80, n_q_80 = 4, 4, 73000, 20000, 800, 1, 5, 5
    F_80 = 2.0 * 16.0 * n_par_80 * nb * ns_80 * n_rmu / (px * py)
    m80, kp80, qw80 = _make_scaling_planner_stubs(
        px=px, py=py, n_rmu=n_rmu, ns=ns_80, n_parent=n_par_80, n_q_pole=n_q_80, nk=9,
        orbit_size=max(1, min(16, (n_rmu // px) // 32)),
    )
    sp80 = choose_sigma_pole_slabs(
        k_unfold_plan=kp80, q_wedge=qw80, mesh_xy=m80, kgrid=(3, 3, 1),
        face_shape=(n_par_80, nb, n_rmu, ns_80), face_band_extent=nb_sig,
        n_q_pole=n_q_80, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=F_80, budget_bytes=63.4e9, poles_on_host=True,
    )
    cp80 = choose_chi_subtile_2d(
        mesh_xy=m80, kgrid=(3, 3, 1), k_unfold_plan=kp80,
        face_shape=(n_par_80, nb, n_rmu, ns_80), n_out=1, n_q_out=n_q_80,
        complex_contour=False, real_times=True, out_host_spill=True,
        budget_bytes=63.4e9, F_bytes=F_80,
    )
    assert (sp80.n_row_slabs, sp80.n_col_slabs, sp80.R) == (2, 2, 192)
    assert (cp80.n_row_slabs, cp80.n_col_slabs, cp80.R) == (2, 2, 192)

    # SF-2: MEMORY PLAN models 2D sub-tile "axis" as O(1) with 0.0 B parity vs stage_inventory
    deck80 = inv.Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20000, nb_qp=800, ng=400000, ng_zeta=180000,
        fft=(180, 180, 72), nmu=73000, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    chi_cpu = inv.chi0_route(deck80, 16, budget=80.0e9, mesh_shape=(4, 4), v_on_host=False, platform="CPU")
    assert "subtile_2d" not in chi_cpu
    chi_res_gpu = inv.chi0_route(deck80, 16, budget=80.0e9, mesh_shape=(4, 4), v_on_host=False, platform="CUDA")
    assert chi_res_gpu["layout"] == "axis" and chi_res_gpu.get("subtile_2d") is not None
    chi_host_gpu = inv.chi0_route(deck80, 16, budget=63.4e9, mesh_shape=(4, 4), v_on_host=True, platform="CUDA")
    assert chi_host_gpu["layout"] == "axis" and chi_host_gpu.get("subtile_2d") == (2, 2)
    prices80 = inv.stage_prices(
        deck80, 16, budget=63.4e9, platform="CUDA", mesh_shape=(4, 4), linalg="distributed",
    )
    plan80 = mp.build_gw_memory_plan(
        nk=deck80.nk, n_parent=deck80.n_parent, nq_irr=deck80.nq,
        nb_sigma=deck80.nb_qp, nb_chi=deck80.nb, n_mu=deck80.nmu, nspinor=deck80.ns,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=79.5e9, total_bytes=80.0e9,
        linalg="distributed", backend="CUDA", ngkmax=deck80.ng, ng_zeta=deck80.ng_zeta,
        compute_mode=deck80.compute_mode, sys_dim=deck80.sys_dim,
        fft_grid=deck80.fft, kgrid=deck80.kgrid, trs_allowed=deck80.trs,
        persist_w0=deck80.persist_w0, write_zeta_file=deck80.write_zeta_file,
    )
    by_s = {s.name: s for s in plan80.stages}
    assert by_s["3. Screening chi0 & W"].scaling == "O(1)"
    assert by_s["4. Self-energy Sigma"].scaling == "O(1)"
    assert by_s["4. Self-energy Sigma"].peak_bytes == max(
        prices80["GN-PPM fit"][0][1].bytes(),
        prices80["Sigma tau sweep"][0][1].bytes(),
    )
