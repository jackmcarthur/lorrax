"""Wave 28B unit tests: permanent 1x psi_parent removal, bounded slab-gather
temp, 1-batch host-staged async ZStore.write_batch overlap, and 80 Ry P=16
MEMORY PLAN headroom (< 80% of 63.43 GB, zero near-budget warnings).
"""

from __future__ import annotations

import threading
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(shape: tuple[int, int]) -> Mesh:
    n = int(shape[0]) * int(shape[1])
    devs = jax.devices()
    if len(devs) < n:
        pytest.skip(f"need {n} JAX devices for mesh {shape}, got {len(devs)}")
    return Mesh(np.array(devs[:n]).reshape(shape), ("x", "y"))


def _make_k_unfold_plan(mesh: Mesh, n_par: int, n_full: int = 6):
    """Minimal k-unfold plan stub with spatial + antiunitary rows."""
    return NS(
        mesh_xy=mesh,
        n_parent=n_par,
        n_full=n_full,
        n_sym_spatial=2,
        sym_idx=np.array([0, 1, 2, 3, 2, 0][:n_full], dtype=np.int32),
        irr_idx=np.array([i % n_par for i in range(n_full)], dtype=np.int32),
    )


def _build_crystal_fixture(mesh: Mesh, *, ns: int = 1, seed: int = 28101,
                           nb_full: int = 8, nb_sig: int = 4, n_occ: int = 3):
    """Build a real IBZ crystal fixture (kgrid=3x3x1, fft=2x3x2, 12 centroids, M_y + TRS)
    returning both 2x (psi_nmu + psi_mun) and 1x (psi_nmu only, psi_mun=None) Wavefunctions.
    """
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.v_q_g_flat import q_wedge
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import QirrOperator, SymMaps

    rng = np.random.default_rng(seed)
    kgrid = (3, 3, 1)
    fft_grid = (2, 3, 2)
    nk = int(np.prod(kgrid))
    logical_mu = int(np.prod(fft_grid))  # 12 centroids -> local=12 on (1,1), 6 on (2,2)
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)

    eye3 = np.eye(3, dtype=np.int32)
    my3 = np.diag([1, -1, 1]).astype(np.int32)
    sym_mats = np.stack([eye3, my3], axis=0)
    k_irr_frac = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.0 / 3.0, 0.0],
        [1.0 / 3.0, 0.0, 0.0],
        [1.0 / 3.0, 1.0 / 3.0, 0.0],
    ], dtype=np.float64)
    n_k_irr = int(k_irr_frac.shape[0])

    bvec = np.diag([0.5, 0.5, 0.5])
    avec = np.diag([2.0 * np.pi / 0.5] * 3)
    wfn = NS(
        kpoints=k_irr_frac, kgrid=kgrid, fft_grid=fft_grid, nspin=1, nspinor=int(ns),
        n_sym=2, ntran=2, sym_matrices=sym_mats,
        translations=np.zeros((2, 3), dtype=np.float64),
        sym_translations=np.zeros((2, 3), dtype=np.float64),
        bvec=bvec, blat=1.0, avec=avec, alat=1.0, celvol=float(abs(np.linalg.det(avec))),
        bdot=bvec @ bvec.T, adot=avec @ avec.T, nbands=nb_full, nk=n_k_irr, nkpts=n_k_irr,
        trs_holds=True,
    )
    sym = SymMaps(wfn)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=ns, parent_k_frac=k_irr_frac, layout=basis.layout,
    )

    perm_my = np.zeros(logical_mu, dtype=np.int64)
    L_my_can = np.zeros((logical_mu, 3), dtype=np.float64)
    for idx_c in range(logical_mu):
        rx, ry, rz = cidx[idx_c]
        perm_my[idx_c] = np.ravel_multi_index((rx, (-ry) % 3, rz), fft_grid)
        L_my_can[idx_c, 1] = 0.0 if ry == 0 else -1.0

    psi_parent_can = (
        rng.normal(size=(n_k_irr, nb_full, ns, logical_mu))
        + 1j * rng.normal(size=(n_k_irr, nb_full, ns, logical_mu))
    ) / np.sqrt(logical_mu * nb_full * ns)
    if ns == 1:
        for ip in range(n_k_irr):
            kf = k_irr_frac[ip]
            if abs((2.0 * kf[1]) - round(2.0 * kf[1])) < 1e-10:
                psi_parent_can[ip] = 0.5 * (psi_parent_can[ip] + psi_parent_can[ip][:, :, perm_my])
            if np.allclose(2.0 * kf, np.rint(2.0 * kf), atol=1e-10):
                psi_parent_can[ip] = psi_parent_can[ip].real.astype(np.complex128)
            elif abs((2.0 * kf[0]) - round(2.0 * kf[0])) < 1e-10:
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
        shift = 0.08 * np.cos(2.0 * np.pi * kf[0]) + 0.05 * np.cos(2.0 * np.pi * kf[1])
        e_parent[ip] = base_e + shift * np.linspace(0.6, 1.4, nb_full)
    e_full = e_parent[np.asarray(plan.irr_idx, dtype=np.int64)]
    occ_parent = np.zeros_like(e_parent)
    occ_parent[:, :n_occ] = 1.0
    occ_full = occ_parent[np.asarray(plan.irr_idx, dtype=np.int64)]

    n_pk = int(basis.n_packed)
    psi_nmu_np = basis.pack_host(psi_parent_can, axis=3)
    psi_mun_np = np.transpose(psi_nmu_np, (0, 2, 3, 1)).copy()
    psi_mun_dev = device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_nmu_dev = device_put_process_local(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))
    enk_par_dev = device_put_process_local(e_parent, NamedSharding(mesh, P()))
    occ_par_dev = device_put_process_local(occ_parent, NamedSharding(mesh, P()))
    enk_full_dev = device_put_process_local(e_full, NamedSharding(mesh, P()))
    occ_full_dev = device_put_process_local(occ_full, NamedSharding(mesh, P()))

    carrier_2x = ParentGreenCarrier(psi_nmu_dev, psi_mun_dev, enk_par_dev, occ_par_dev, plan)
    carrier_1x = ParentGreenCarrier(psi_nmu_dev, None, enk_par_dev, occ_par_dev, plan)
    b2 = max(1, min(n_occ, nb_sig))
    slices = BandSlices.from_band_edges(0, 0, b2, nb_sig, nb_full, b4_logical=nb_full)
    wfns_2x = Wavefunctions(enk_full_dev, occ_full_dev, slices, green_parent=carrier_2x)
    wfns_1x = Wavefunctions(enk_full_dev, occ_full_dev, slices, green_parent=carrier_1x)
    meta = NS(
        kgrid=kgrid, nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2], fft_grid=fft_grid,
        nk_tot=nk, n_rmu=logical_mu, n_mu_packed=n_pk, mu_basis=basis,
        mu_active_mask=np.asarray(basis.active_mask, dtype=bool),
        nb_sigma=nb_sig, b_id_4_sigma_user=nb_full, nelec=n_occ,
        nspin=1, nspinor=ns, nspinor_wfnfile=ns,
        cell_volume=float(wfn.celvol), bvec=np.asarray(wfn.bvec, dtype=np.float64),
    )

    wedge_ibz = q_wedge(sym=sym, centroid_indices=cidx, meta=meta, context="test V_q")
    tables_q, policy_q = wedge_ibz
    nq_ibz = int(tables_q["q_irr_frac"].shape[0])
    V_wedge_np = np.zeros((nq_ibz, n_pk, n_pk), dtype=np.complex128)
    for iq in range(nq_ibz):
        a = (rng.normal(size=(logical_mu, logical_mu))
             + 1j * rng.normal(size=(logical_mu, logical_mu))) * 0.22
        v_log = a @ a.conj().T + 0.65 * np.eye(logical_mu, dtype=np.complex128)
        V_wedge_np[iq] = basis.pack_host(basis.pack_host(v_log, axis=0), axis=1)
    face = NamedSharding(mesh, P(None, "x", "y"))
    V_wedge_dev = device_put_process_local(V_wedge_np, face)
    V_wedge_dev, _ = policy_q.project_fixed_q(V_wedge_dev, sym.q_irr_full_idx, donate=True)
    V_wedge_np = 0.5 * (np.asarray(V_wedge_dev) + np.swapaxes(np.asarray(V_wedge_dev), -1, -2).conj())
    V_q = QirrOperator(values=device_put_process_local(V_wedge_np, face), **tables_q)

    return NS(
        sym=sym, basis=basis, plan=plan, cidx=cidx, meta=meta, V_q=V_q,
        tables_q=tables_q, wfns_2x=wfns_2x, wfns_1x=wfns_1x,
        psi_mun_dev=psi_mun_dev, psi_nmu_dev=psi_nmu_dev,
        psi_mun_np=psi_mun_np, psi_nmu_np=psi_nmu_np,
        e_full=e_full, occ_full=occ_full, kgrid=kgrid,
    )


# ---------------------------------------------------------------------------
# 1. 4D panel_matmul, slab gathers (1x psi_nmu + bounded temp), green_operand
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("ns", [1, 2])
def test_w28b_1_panel_matmul_4d_and_subtile_gather_1x_parity(mesh_shape, ns):
    from common.collectives import device_put_process_local
    from distrib_la._panel_matmul import panel_matmul
    from gw.subtile_stream import (
        GREEN_ROWS_SPEC,
        gather_col_slab_program,
        gather_row_slab_program,
        green_operand_program,
        nmu_to_mun_face,
        window_mun_rows_from_nmu,
    )

    mesh = _mesh(mesh_shape)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    rng = np.random.default_rng(28100 + 31 * px + 7 * ns)
    n_par = 3
    nb = 8
    n_mu = 12  # divisible by px, py in {1, 2}; local_rows = local_cols in {12, 6}
    nb_proj = 4
    proj_logical = 3

    psi_mun_np = rng.normal(size=(n_par, ns, n_mu, nb)) + 1j * rng.normal(size=(n_par, ns, n_mu, nb))
    psi_nmu_np = np.transpose(psi_mun_np, (0, 3, 1, 2)).copy()
    psi_mun = device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_nmu = device_put_process_local(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))

    # A) nmu_to_mun_face & window_mun_rows_from_nmu bit-exact parity
    mun_from_nmu = nmu_to_mun_face(psi_nmu, mesh)
    assert float(np.max(np.abs(np.asarray(mun_from_nmu) - psi_mun_np))) == 0.0
    local_mu = n_mu // px
    for rs, R in [(0, 3), (2, 4), (local_mu - 2, 2)]:
        win_nmu = window_mun_rows_from_nmu(psi_nmu, mesh, rs, R)
        ref_shards = [
            psi_mun_np[:, :, ix * local_mu + rs : ix * local_mu + rs + R, :]
            for ix in range(px)
        ]
        assert float(np.max(np.abs(np.asarray(win_nmu) - np.concatenate(ref_shards, axis=2)))) == 0.0

    # B) 4D panel_matmul on face psi_nmu P(None,'x',None,'y') vs 3D psi_mun reference
    a3_np = np.transpose(psi_mun_np, (0, 2, 1, 3)).reshape(n_par, n_mu * ns, nb)
    b3_np = np.swapaxes(psi_nmu_np, 2, 3).reshape(n_par, nb, n_mu * ns)
    a3 = device_put_process_local(a3_np, NamedSharding(mesh, P(None, "x", "y")))
    b3 = device_put_process_local(b3_np, NamedSharding(mesh, P(None, "x", "y")))
    w_np = rng.normal(size=(n_par, nb)) + 1j * rng.normal(size=(n_par, nb))
    w_d = device_put_process_local(w_np, NamedSharding(mesh, P()))
    bounds = (
        device_put_process_local(np.array([1, 0, 2], dtype=np.int32), NamedSharding(mesh, P())),
        device_put_process_local(np.array([6, 8, 7], dtype=np.int32), NamedSharding(mesh, P())),
    )
    for conj_b in (False, True):
        for partner in (False, True):
            out_ref = panel_matmul(
                a3, b3, mesh=mesh, panel_bytes=1024, bounds=bounds,
                weights=w_d, partner=partner, conj_b=conj_b,
            )
            out_4d = panel_matmul(
                psi_nmu, b3, mesh=mesh, panel_bytes=1024, bounds=bounds,
                weights=w_d, partner=partner, conj_b=conj_b,
            )
            if partner:
                assert float(np.max(np.abs(np.asarray(out_4d[0]) - np.asarray(out_ref[0])))) < 1e-13
                assert float(np.max(np.abs(np.asarray(out_4d[1]) - np.asarray(out_ref[1])))) < 1e-13
            else:
                assert float(np.max(np.abs(np.asarray(out_4d) - np.asarray(out_ref)))) < 1e-13

    # C) gather_row_slab_program (1x psi_nmu vs 2x psi_mun) AND chunked gather (with remainder!)
    # Non-uniform slab width S=5 with tiny temp_cap_bytes forces chunk=2 -> 2 full chunks + rem=1!
    for S in (3, 5):
        for cap_b in (None, 64):
            row_der = gather_row_slab_program(
                mesh, S, ns, has_proj=True, proj_nb=nb_proj, proj_logical=proj_logical,
                input_layout="face", temp_cap_bytes=cap_b,
            )
            row_np = gather_row_slab_program(
                mesh, S, ns, has_proj=False, input_layout="face", temp_cap_bytes=cap_b,
            )
            row_exp_mun = gather_row_slab_program(
                mesh, S, ns, has_proj=True, proj_nb=None, input_layout="face",
                proj_sharding_kind="xr", temp_cap_bytes=cap_b,
            )
            row_exp_nmu = gather_row_slab_program(
                mesh, S, ns, has_proj=True, proj_nb=None, input_layout="face",
                proj_sharding_kind="face_nmu", temp_cap_bytes=cap_b,
            )
            col_der_ref = gather_col_slab_program(
                mesh, S, ns, has_proj=True, conj_on_load=True,
                proj_nb=nb_proj, proj_logical=proj_logical, input_layout="face",
            )
            col_der_chk = gather_col_slab_program(
                mesh, S, ns, has_proj=True, conj_on_load=True,
                proj_nb=nb_proj, proj_logical=proj_logical, input_layout="face",
                temp_cap_bytes=cap_b,
            )
            col_preconj_ref = gather_col_slab_program(
                mesh, S, ns, has_proj=False, conj_on_load=False, input_layout="face",
            )
            col_preconj_chk = gather_col_slab_program(
                mesh, S, ns, has_proj=False, conj_on_load=False, input_layout="face",
                temp_cap_bytes=cap_b,
            )
            proj_xr = device_put_process_local(
                np.transpose(psi_mun_np[:, :, :, :nb_proj], (0, 3, 1, 2)).copy(),
                NamedSharding(mesh, P(None, "y", None, "x")),
            )
            proj_nmu = device_put_process_local(
                psi_nmu_np[:, :nb_proj, :, :].copy(),
                NamedSharding(mesh, P(None, "x", None, "y")),
            )
            for s0 in (0, local_mu - S):
                l_mun, p_mun = row_der(psi_mun, np.int32(s0))
                l_nmu, p_nmu = row_der(psi_nmu, np.int32(s0))
                l_noproj = row_np(psi_nmu, np.int32(s0))
                assert l_nmu.sharding.is_equivalent_to(NamedSharding(mesh, GREEN_ROWS_SPEC), 4)
                assert float(np.max(np.abs(np.asarray(l_nmu) - np.asarray(l_mun)))) == 0.0
                assert float(np.max(np.abs(np.asarray(p_nmu) - np.asarray(p_mun)))) == 0.0
                assert float(np.max(np.abs(np.asarray(l_noproj) - np.asarray(l_mun)))) == 0.0

                le_mun, pe_mun = row_exp_mun(psi_mun, proj_xr, np.int32(s0))
                le_nmu, pe_nmu = row_exp_nmu(psi_nmu, proj_nmu, np.int32(s0))
                assert float(np.max(np.abs(np.asarray(le_nmu) - np.asarray(le_mun)))) == 0.0
                assert float(np.max(np.abs(np.asarray(pe_nmu) - np.asarray(pe_mun)))) == 0.0

                cr_ref, pr_ref = col_der_ref(psi_nmu, np.int32(s0), np.int32(1), np.int32(S - 1))
                cr_chk, pr_chk = col_der_chk(psi_nmu, np.int32(s0), np.int32(1), np.int32(S - 1))
                assert float(np.max(np.abs(np.asarray(cr_chk) - np.asarray(cr_ref)))) == 0.0
                assert float(np.max(np.abs(np.asarray(pr_chk) - np.asarray(pr_ref)))) == 0.0

                cc_ref = col_preconj_ref(psi_nmu, np.int32(s0))
                cc_chk = col_preconj_chk(psi_nmu, np.int32(s0))
                assert float(np.max(np.abs(np.asarray(cc_chk) - np.asarray(cc_ref)))) == 0.0

            # Compile count == 1 per input kind (1 for psi_mun + 1 for psi_nmu on row_der; 1 on row_np)
            assert row_np._cache_size() == 1
            assert col_der_chk._cache_size() == 1

    # D) green_operand_program (axis & face, 1x vs 2x, with 1x projection faces)
    proj_mun_d = device_put_process_local(
        psi_mun_np[:, :, :, :nb_proj].copy(),
        NamedSharding(mesh, P(None, None, "x", "y")),
    )
    proj_nmu_d = device_put_process_local(
        psi_nmu_np[:, :nb_proj, :, :].copy(),
        NamedSharding(mesh, P(None, "x", None, "y")),
    )
    for conj_on_load in (False, True):
        prog_ax = green_operand_program(mesh, "axis", conj_on_load=conj_on_load)
        l2, r2, pl2, pr2 = prog_ax(
            psi_mun, psi_nmu,
            jnp.transpose(proj_mun_d, (0, 3, 1, 2)),
            jnp.transpose(proj_nmu_d, (0, 2, 3, 1)),
        )
        l1, r1, pl1, pr1 = prog_ax(psi_nmu, psi_nmu, proj_nmu_d, None)
        assert float(np.max(np.abs(np.asarray(l1) - np.asarray(l2)))) == 0.0
        assert float(np.max(np.abs(np.asarray(r1) - np.asarray(r2)))) == 0.0
        assert float(np.max(np.abs(np.asarray(pl1) - np.asarray(pl2)))) == 0.0
        assert float(np.max(np.abs(np.asarray(pr1) - np.asarray(pr2)))) == 0.0

    prog_mat = green_operand_program(mesh, "face", materialize_left_face=True)
    (left_mat,) = prog_mat(psi_nmu, psi_nmu)
    assert float(np.max(np.abs(np.asarray(left_mat) - psi_mun_np))) == 0.0


def test_w28b_1b_chunked_slab_gather_bounds_xla_temp_bytes_p4():
    """Verify chunked col_gather / row_gather slashes XLA all-gather layout temp
    from >= 1.00x output down to <= 0.35x output on a 2x2 mesh."""
    from gw.subtile_stream import gather_col_slab_program, gather_row_slab_program

    mesh = _mesh((2, 2))
    n_par, nb, n_mu, ns = 5, 64, 32, 1
    S = 16
    psi_nmu_abs = jax.ShapeDtypeStruct(
        (n_par, nb, ns, n_mu), jnp.complex128,
        sharding=NamedSharding(mesh, P(None, "x", None, "y")),
    )
    idx_abs = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(mesh, P()))

    col_unc = gather_col_slab_program(
        mesh, S, ns, has_proj=False, conj_on_load=True, temp_cap_bytes=(1 << 30),
    ).lower(psi_nmu_abs, idx_abs).compile().memory_analysis()
    col_chk = gather_col_slab_program(
        mesh, S, ns, has_proj=False, conj_on_load=True, temp_cap_bytes=4096,
    ).lower(psi_nmu_abs, idx_abs).compile().memory_analysis()

    row_unc = gather_row_slab_program(
        mesh, S, ns, has_proj=False, temp_cap_bytes=(1 << 30),
    ).lower(psi_nmu_abs, idx_abs).compile().memory_analysis()
    row_chk = gather_row_slab_program(
        mesh, S, ns, has_proj=False, temp_cap_bytes=4096,
    ).lower(psi_nmu_abs, idx_abs).compile().memory_analysis()

    assert col_chk.temp_size_in_bytes < 0.25 * col_chk.output_size_in_bytes
    assert col_chk.temp_size_in_bytes < 0.50 * col_unc.temp_size_in_bytes
    assert row_chk.temp_size_in_bytes < 0.30 * row_chk.output_size_in_bytes
    assert row_chk.temp_size_in_bytes < 0.35 * row_unc.temp_size_in_bytes


# ---------------------------------------------------------------------------
# 2. build_G_parents, isdf.c_q_from_psi_sm, qsgw_head, rotate, vacate, pack_axis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("ns", [1, 2])
def test_w28b_2_greens_isdf_head_rotate_vacate_1x_parity(mesh_shape, ns):
    from common.collectives import device_put_process_local
    from gw.greens_function_kernel import build_G_parents
    from gw.qsgw_head import (
        head_wings_sharded,
        static_intraband_body_sharded,
        static_metal_head_blocks_sharded,
    )
    from gw.screening import should_vacate_psi_faces_for_class2, vacate_psi_faces_for_class2
    from gw.wavefunction_bundle import (
        BandSlices,
        Wavefunctions,
        rotate_wavefunctions,
    )
    from isdf.core import c_q_from_psi_sm

    mesh = _mesh(mesh_shape)
    px = int(mesh.shape["x"])
    fx = _build_crystal_fixture(mesh, ns=ns, seed=28200 + 19 * px + 5 * ns, nb_full=8, nb_sig=4, n_occ=3)
    n_par = int(fx.plan.n_parent)
    nb = 8
    nb_act = 4
    nk_tot = int(fx.meta.nk_tot)
    psi_mun, psi_nmu = fx.psi_mun_dev, fx.psi_nmu_dev
    rng = np.random.default_rng(28250 + 19 * px + 5 * ns)

    # A) build_G_parents (face layout, left_is_nmu=True vs canonical psi_mun)
    from distrib_la import gemm_plan
    n_pk = int(fx.basis.n_packed)
    g_plan = gemm_plan(
        mesh, m=n_pk * ns, k=nb, n=n_pk * ns, nq=n_par,
        dtype=jnp.complex128, layout="face", enable_active_range=True, warmup=False,
    )
    phases = device_put_process_local(
        rng.normal(size=(n_par, nb)) + 1j * rng.normal(size=(n_par, nb)),
        NamedSharding(mesh, P()),
    )
    k_stub = _make_k_unfold_plan(mesh, n_par)
    for real_w in (False, True):
        ph = jnp.real(phases) if real_w else phases
        pg_2x = build_G_parents(
            psi_mun, psi_nmu, phases=ph, layout="face", gemm=g_plan,
            k_unfold_plan=k_stub, real_weights=real_w, left_is_nmu=False,
        )
        pg_1x = build_G_parents(
            psi_nmu, psi_nmu, phases=ph, layout="face", gemm=g_plan,
            k_unfold_plan=k_stub, real_weights=real_w, left_is_nmu=True,
        )
        assert float(np.max(np.abs(np.asarray(pg_1x.G) - np.asarray(pg_2x.G)))) < 1e-13
        if not real_w:
            assert float(np.max(np.abs(np.asarray(pg_1x.transpose) - np.asarray(pg_2x.transpose)))) < 1e-13

    # B) isdf.core.c_q_from_psi_sm: 1x (psi_mun_parent=None) vs 2x
    from ffi import fft as F_fft
    with F_fft.xla_reference():
        C_2x = c_q_from_psi_sm(
            psi_mun, psi_nmu, k_unfold_plan=fx.plan, kgrid=fx.kgrid, mesh_xy=mesh,
        )
        C_1x = c_q_from_psi_sm(
            None, psi_nmu, k_unfold_plan=fx.plan, kgrid=fx.kgrid, mesh_xy=mesh,
        )
    assert float(np.max(np.abs(np.asarray(C_1x) - np.asarray(C_2x)))) < 1e-13

    # C) qsgw_head: full-BZ Wavefunctions (1x psi_mun=None vs 2x)
    n_pk = int(fx.basis.n_packed)
    psi_fk_mun_np = rng.normal(size=(nk_tot, ns, n_pk, nb)) + 1j * rng.normal(size=(nk_tot, ns, n_pk, nb))
    psi_fk_nmu_np = np.transpose(psi_fk_mun_np, (0, 3, 1, 2)).copy()
    psi_fk_mun = device_put_process_local(psi_fk_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_fk_nmu = device_put_process_local(psi_fk_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))
    enk_d = fx.wfns_2x.enk
    occ_d = fx.wfns_2x.occ
    sl_fk = BandSlices.from_band_edges(0, 0, 3, nb_act, nb, b4_logical=nb)
    w_fk_2x = Wavefunctions(enk_d, occ_d, sl_fk, psi_nmu=psi_fk_nmu, psi_mun=psi_fk_mun)
    w_fk_1x = Wavefunctions(enk_d, occ_d, sl_fk, psi_nmu=psi_fk_nmu, psi_mun=None)

    vel_np = rng.normal(size=(3, nk_tot, nb, nb)) + 1j * rng.normal(size=(3, nk_tot, nb, nb))
    vel_np = 0.5 * (vel_np + np.conj(np.swapaxes(vel_np, -1, -2)))
    vel_d = device_put_process_local(vel_np, NamedSharding(mesh, P()))
    omegas = jnp.asarray([0.0 + 0.0j, 0.0 + 0.5j], dtype=jnp.complex128)

    hw_2x = head_wings_sharded(
        vel_d, w_fk_2x, enk_d, occ_d, omegas,
        mesh=mesh, nb_logical=nb, nk_tot=nk_tot, nspin=1, nspinor=ns,
    )
    hw_1x = head_wings_sharded(
        vel_d, w_fk_1x, enk_d, occ_d, omegas,
        mesh=mesh, nb_logical=nb, nk_tot=nk_tot, nspin=1, nspinor=ns,
    )
    for a, b in zip(hw_1x, hw_2x):
        assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < 1e-13

    surf_w = device_put_process_local(rng.uniform(0.0, 1.0, size=(nk_tot, nb)), NamedSharding(mesh, P()))
    mh_2x = static_metal_head_blocks_sharded(
        w_fk_2x, surf_w, mesh=mesh, nb_logical=nb, nk_tot=nk_tot, nspin=1, nspinor=ns,
    )
    mh_1x = static_metal_head_blocks_sharded(
        w_fk_1x, surf_w, mesh=mesh, nb_logical=nb, nk_tot=nk_tot, nspin=1, nspinor=ns,
    )
    for a, b in zip(mh_1x, mh_2x):
        assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < 1e-13

    ib_2x = static_intraband_body_sharded(
        w_fk_2x, surf_w, mesh=mesh, nb_logical=nb, nk_tot=nk_tot, nspin=1, nspinor=ns,
    )
    ib_1x = static_intraband_body_sharded(
        w_fk_1x, surf_w, mesh=mesh, nb_logical=nb, nk_tot=nk_tot, nspin=1, nspinor=ns,
    )
    assert float(np.max(np.abs(np.asarray(ib_1x) - np.asarray(ib_2x)))) < 1e-13

    # D) rotate_wavefunctions preserves 1x storage (psi_mun is None) and matches 2x
    U_list = []
    for _ in range(nk_tot):
        q, _ = np.linalg.qr(rng.normal(size=(nb_act, nb_act)) + 1j * rng.normal(size=(nb_act, nb_act)))
        U_list.append(q)
    U_d = device_put_process_local(np.stack(U_list, axis=0), NamedSharding(mesh, P()))
    enk_new = device_put_process_local(fx.e_full[:, :nb_act] + 0.1, NamedSharding(mesh, P()))
    rot_2x = rotate_wavefunctions(
        fx.wfns_2x, U_d, enk_active_new=enk_new, efermi=0.0, mesh_xy=mesh, active_slice=slice(0, nb_act),
    )
    rot_1x = rotate_wavefunctions(
        fx.wfns_1x, U_d, enk_active_new=enk_new, efermi=0.0, mesh_xy=mesh, active_slice=slice(0, nb_act),
    )
    assert rot_1x.psi_mun is None
    assert rot_1x.green_parent is not None and rot_1x.green_parent.psi_mun is None
    assert float(np.max(np.abs(np.asarray(rot_1x.green_parent.psi_nmu) - np.asarray(rot_2x.green_parent.psi_nmu)))) < 1e-13

    # E) vacate_psi_faces_for_class2 on 1x carrier (normal exit + exception restore)
    assert should_vacate_psi_faces_for_class2(
        f_bytes=8.7e9, estimated_peak_with_f=55.0e9, budget_bytes=63.4e9,
        platform="CUDA", mesh_shape=(4, 4), host_avail_bytes=68.0e9,
        pending_host_growth_bytes=59.0e9, has_psi_mun=False,
    ) is True
    assert should_vacate_psi_faces_for_class2(
        f_bytes=8.7e9, estimated_peak_with_f=55.0e9, budget_bytes=63.4e9,
        platform="CUDA", mesh_shape=(4, 4), host_avail_bytes=67.0e9,
        pending_host_growth_bytes=59.0e9, has_psi_mun=False,
    ) is False

    orig_nmu_ref = np.asarray(fx.wfns_1x.green_parent.psi_nmu).copy()
    with vacate_psi_faces_for_class2(
        fx.wfns_1x, mesh, estimated_peak_with_f=100.0, budget_bytes=10.0, _force=True,
    ) as vacated:
        assert vacated is True
        assert fx.wfns_1x.green_parent.psi_nmu is None
        assert fx.wfns_1x.green_parent.psi_mun is None
    assert fx.wfns_1x.green_parent.psi_mun is None
    assert float(np.max(np.abs(np.asarray(fx.wfns_1x.green_parent.psi_nmu) - orig_nmu_ref))) == 0.0

    with pytest.raises(RuntimeError, match="inner failure"):
        with vacate_psi_faces_for_class2(
            fx.wfns_1x, mesh, estimated_peak_with_f=100.0, budget_bytes=10.0, _force=True,
        ):
            assert fx.wfns_1x.green_parent.psi_nmu is None
            raise RuntimeError("inner failure")
    assert fx.wfns_1x.green_parent.psi_mun is None
    assert float(np.max(np.abs(np.asarray(fx.wfns_1x.green_parent.psi_nmu) - orig_nmu_ref))) == 0.0

    # F) PackedCentroidBasis.pack_axis(..., consume=True) parity + input buffer donation
    src_keep = device_put_process_local(fx.psi_nmu_np.copy(), NamedSharding(mesh, P(None, "x", None, "y")))
    src_drop = device_put_process_local(fx.psi_nmu_np.copy(), NamedSharding(mesh, P(None, "x", None, "y")))
    out_keep = fx.basis.pack_axis(src_keep, axis=3, consume=False)
    out_drop = fx.basis.pack_axis(src_drop, axis=3, consume=True)
    assert float(np.max(np.abs(np.asarray(out_drop) - np.asarray(out_keep)))) == 0.0
    assert not src_keep.is_deleted()
    assert src_drop.is_deleted()


# ---------------------------------------------------------------------------
# 3. End-to-end chi0, Sigma_x, Sigma_c parity (1x psi_mun=None vs 2x) on P=1,4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("ns", [1, 2])
def test_w28b_3_chi0_sigma_x_sigma_c_1x_vs_2x_parity(mesh_shape, ns):
    from common.collectives import (
        device_put_process_local,
        release_host_spill,
        restore_q_host_spill,
        spill_to_q_host,
    )
    from ffi import fft as F_fft
    RYD_TO_EV = 13.605693122994
    from gw.cohsex_sigma import compute_sigma_x
    from gw.minimax_screening import MinimaxNodes
    from gw.mpa.sigma import MemoryPoleSource, compute_sigma_c_mpa_omega_grid
    from gw.ppm_sigma import _rotate_faces
    from gw.ppm_windows import branches_for_omega_grid
    from gw.w_isdf import compute_chi0
    from symmetry_maps import QirrOperator

    mesh = _mesh(mesh_shape)
    px = int(mesh.shape["x"])
    fx = _build_crystal_fixture(mesh, ns=ns, seed=28300 + 23 * px + 11 * ns, nb_full=8, nb_sig=4, n_occ=3)
    efermi = 0.0

    with F_fft.xla_reference():
        # A) chi0: both 2D sub-tile "axis" (non-uniform 3x2!) AND resident
        quad = NS(
            tau=np.array([0.25, 0.85, 1.7], dtype=np.float64),
            alpha=np.array([0.4, 0.35, 0.25], dtype=np.float64),
        )
        chi_2x_sub = compute_chi0(
            fx.wfns_2x, quad, fx.meta, mesh, energy_reference=efermi,
            return_host_spill=True, _force_chi_subtile_2d=(3, 2),
        )
        chi_1x_sub = compute_chi0(
            fx.wfns_1x, quad, fx.meta, mesh, energy_reference=efermi,
            return_host_spill=True, _force_chi_subtile_2d=(3, 2),
        )
        try:
            a = np.asarray(restore_q_host_spill(chi_1x_sub, consume=False))
            b = np.asarray(restore_q_host_spill(chi_2x_sub, consume=False))
            assert float(np.max(np.abs(a - b))) < 1e-12
        finally:
            release_host_spill(chi_2x_sub)
            release_host_spill(chi_1x_sub)

        chi_2x_res = compute_chi0(fx.wfns_2x, quad, fx.meta, mesh, energy_reference=efermi)
        chi_1x_res = compute_chi0(fx.wfns_1x, quad, fx.meta, mesh, energy_reference=efermi)
        assert float(np.max(np.abs(np.asarray(chi_1x_res) - np.asarray(chi_2x_res)))) < 1e-12

        # B) Sigma_x: both resident AND 2D sub-tile host-spill (3x2!)
        sx_2x = compute_sigma_x(fx.wfns_2x, fx.V_q, fx.meta, mesh)
        sx_1x = compute_sigma_x(fx.wfns_1x, fx.V_q, fx.meta, mesh)
        assert float(np.max(np.abs(np.asarray(sx_1x) - np.asarray(sx_2x)))) < 1e-12

        V_spill = spill_to_q_host(fx.V_q.values, delete=False)
        try:
            V_op_host = QirrOperator(values=V_spill, **fx.tables_q)
            sx_2x_h = compute_sigma_x(fx.wfns_2x, V_op_host, fx.meta, mesh, _force_subtile_2d=(3, 2))
            sx_1x_h = compute_sigma_x(fx.wfns_1x, V_op_host, fx.meta, mesh, _force_subtile_2d=(3, 2))
            assert float(np.max(np.abs(np.asarray(sx_1x_h) - np.asarray(sx_2x_h)))) < 1e-12
        finally:
            release_host_spill(V_spill)

        # C) Sigma_c GN-PPM (2D sub-tile 3x2 + resident 1-slab)
        rng = np.random.default_rng(28350 + 23 * px + 11 * ns)
        nq_w = int(fx.V_q.values.shape[0])
        n_pk = int(fx.basis.n_packed)
        om_np = rng.uniform(0.5, 1.5, size=(nq_w, n_pk, n_pk))
        om_np = 0.5 * (om_np + np.swapaxes(om_np, -1, -2))
        b_np = (rng.normal(size=(nq_w, n_pk, n_pk)) + 1j * rng.normal(size=(nq_w, n_pk, n_pk))) * 0.1
        b_np = 0.5 * (b_np + np.conj(np.swapaxes(b_np, -1, -2)))
        sh3 = NamedSharding(mesh, P(None, "x", "y"))
        om_d = device_put_process_local(om_np, sh3)
        b_d = device_put_process_local(b_np, sh3)
        q_wedge_op = QirrOperator(values=None, **fx.tables_q)

        enk_f = jnp.asarray(fx.wfns_2x.enk, dtype=jnp.float64)
        occ_f = jnp.asarray(fx.wfns_2x.occ, dtype=jnp.float64)
        E_cond = jnp.maximum(enk_f - efermi, 0.0)
        H_val = jnp.maximum(efermi - enk_f, 0.0)
        omega_grid_ry = np.array([-0.4, 0.0, 0.5], dtype=np.float64)
        br_grid = branches_for_omega_grid(
            omega_grid_ry, E_cond=E_cond, H_val=H_val,
            cond_mask=(occ_f <= 0.5), val_mask=(occ_f > 0.5),
        )
        prov = {"source": "test_w28b", "trs_allowed": True}
        for force_2d in ((3, 2), None):
            if force_2d is not None:
                src_2x = MemoryPoleSource(
                    spill_to_q_host(om_d, delete=False), spill_to_q_host(b_d, delete=False), None,
                    consume=False, n_mu_logical=int(fx.meta.n_rmu), mesh_xy=mesh,
                    q_wedge=q_wedge_op, already_packed=True,
                    active_mask=fx.meta.mu_basis.active_mask, provenance=prov, host_staged=True,
                )
                src_1x = MemoryPoleSource(
                    spill_to_q_host(om_d, delete=False), spill_to_q_host(b_d, delete=False), None,
                    consume=False, n_mu_logical=int(fx.meta.n_rmu), mesh_xy=mesh,
                    q_wedge=q_wedge_op, already_packed=True,
                    active_mask=fx.meta.mu_basis.active_mask, provenance=prov, host_staged=True,
                )
            else:
                src_2x = MemoryPoleSource(
                    om_d[None], b_d[None], None,
                    consume=False, n_mu_logical=int(fx.meta.n_rmu), mesh_xy=mesh,
                    q_wedge=q_wedge_op, already_packed=True,
                    active_mask=fx.meta.mu_basis.active_mask, provenance=prov, host_staged=False,
                )
                src_1x = MemoryPoleSource(
                    om_d[None], b_d[None], None,
                    consume=False, n_mu_logical=int(fx.meta.n_rmu), mesh_xy=mesh,
                    q_wedge=q_wedge_op, already_packed=True,
                    active_mask=fx.meta.mu_basis.active_mask, provenance=prov, host_staged=False,
                )
            kw_s = dict(
                efermi_ry=efermi, omega_grid_ry=omega_grid_ry, sigma_branches=br_grid,
                regularization_width_ry=0.5 / RYD_TO_EV, quadrature_eps=1e-5,
                omega_grid_step_ry=0.5 / RYD_TO_EV,
                analytic_line=False, odd_reference=False, consume_source=False,
                print_fn=lambda *a, **k: None,
            )
            if force_2d is not None:
                kw_s["_force_subtile_2d"] = force_2d
            else:
                kw_s["_force_pole_slabs"] = 1
            res_2x = compute_sigma_c_mpa_omega_grid(fx.wfns_2x, src_2x, fx.meta, mesh, **kw_s)
            res_1x = compute_sigma_c_mpa_omega_grid(fx.wfns_1x, src_1x, fx.meta, mesh, **kw_s)
            err = float(np.max(np.abs(np.asarray(res_1x.sigma_c_kij) - np.asarray(res_2x.sigma_c_kij))))
            assert err < 1e-12, f"Sigma_c 1x vs 2x err={err:.3e} (force_2d={force_2d}, ns={ns}, mesh={mesh_shape})"

    # D) ppm_sigma._rotate_faces (1x psi_mun=None vs 2x reference)
    n_par = int(fx.psi_nmu_dev.shape[0])
    nb_f = int(fx.psi_nmu_dev.shape[1])
    u_rot = np.stack([
        np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
        for _ in range(n_par)
    ], axis=0)
    keep_v = np.ones((nb_f,), dtype=np.float64)
    rot2_nmu, rot2_mun = _rotate_faces(fx.psi_nmu_dev, fx.psi_mun_dev, u_rot, 0, keep_v)
    rot1_nmu, rot1_mun = _rotate_faces(fx.psi_nmu_dev, None, u_rot, 0, keep_v)
    assert rot1_mun is None and rot2_mun is not None
    assert float(np.max(np.abs(np.asarray(rot1_nmu) - np.asarray(rot2_nmu)))) < 1e-13


# ---------------------------------------------------------------------------
# 4. Bounded 1-batch async ZStore.write_batch parity, buffer cap, error safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("placement", ["host", "disk"])
def test_w28b_4_zstore_bounded_async_write_parity_and_safety(tmp_path, mesh_shape, placement):
    from common.collectives import device_put_process_local
    from file_io import slab_io as slab_io_mod
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh(mesh_shape)
    if placement == "disk" and mesh_shape == (1, 1):
        avail = slab_io_mod.probe_availability(mesh)
        if not avail[0]:
            pytest.skip(f"1x1 non-emulated disk SlabIO requires native FFI lib: {avail}")
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ranks = px * py
    q_axis = padded_axis(3, max(1, ranks), name="q")
    g_axis = padded_axis(16, max(1, ranks), name="G")
    n_mu = 8
    b = 4  # 2 batches
    n_batches = n_mu // b
    row_sh = NamedSharding(mesh, P(None, ("x", "y"), None))

    rng = np.random.default_rng(28400 + 13 * ranks + (1 if placement == "disk" else 0))
    batches_np = [
        rng.normal(size=(q_axis.logical, b, g_axis.carrier))
        + 1j * rng.normal(size=(q_axis.logical, b, g_axis.carrier))
        for _ in range(n_batches)
    ]

    # A) Bit-exact parity: async_write=True (with tiny stage cap forcing chunked streaming!)
    #    vs async_write=False, across multi-batch write + accumulate=True + both read layouts.
    # Force stage cap smaller than a single batch AND smaller than a single G-tile!
    tiny_cap = 256  # 256 B (< 1 G-tile!) -> exercises bounded chunked streaming!
    sync_path = str(tmp_path / f"sync_{ranks}_{placement}.h5")
    async_path = str(tmp_path / f"async_{ranks}_{placement}.h5")

    s_sync = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_mu, g_axis=g_axis, b=b,
        placement=placement, scratch_path=sync_path, async_write=False,
    )
    s_async = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_mu, g_axis=g_axis, b=b,
        placement=placement, scratch_path=async_path, async_write=True,
        async_stage_bytes=tiny_cap,
    )
    try:
        assert s_async.async_write_enabled is True
        assert s_async.async_stage_bytes == tiny_cap
        # Hard ceiling clamp check (1 GiB requested -> clamped <= 512 MiB)
        s_clamped = ZStore(
            mesh=mesh, q_axis=q_axis, mu_pad=n_mu, g_axis=g_axis, b=b,
            placement="host", async_write=True, async_stage_bytes=(1 << 30),
        )
        try:
            assert s_clamped.async_stage_bytes <= (512 << 20)
        finally:
            s_clamped.close()

        # Pass 1: initial write with consume_rows=True on async store
        for beta, arr_np in enumerate(batches_np):
            d_sync = device_put_process_local(arr_np, row_sh)
            d_async = device_put_process_local(arr_np, row_sh)
            s_sync.write_batch(beta, d_sync, accumulate=False)
            s_async.write_batch(beta, d_async, accumulate=False, consume_rows=True)
            # Bounded stage buffer invariant holds after EVERY batch!
            assert s_async.stage_buffer_bytes <= tiny_cap
            assert s_async.stage_buffer_bytes <= (512 << 20)
            s_async.sync()
            assert d_async.is_deleted()

        # Pass 2: accumulate=True
        for beta, arr_np in enumerate(batches_np):
            d_sync = device_put_process_local(0.5 * arr_np, row_sh)
            d_async = device_put_process_local(0.5 * arr_np, row_sh)
            s_sync.write_batch(beta, d_sync, accumulate=True)
            s_async.write_batch(beta, d_async, accumulate=True, consume_rows=True)
            assert s_async.stage_buffer_bytes <= tiny_cap

        # Verify bit-exact read_tile in both "q" and "face" layouts
        for lay in ("q", "face"):
            s_sync._read_layout = lay
            s_async._read_layout = lay
            for t in range(s_sync.n_Gt):
                t_sync = np.asarray(s_sync.read_tile(t))
                t_async = np.asarray(s_async.read_tile(t))
                np.testing.assert_array_equal(t_async, t_sync)
    finally:
        s_sync.close()
        s_async.close()

    # B) Exception propagation & zero-deadlock safety on background write failure
    err_path = str(tmp_path / f"err_{ranks}_{placement}.h5")
    s_err = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_mu, g_axis=g_axis, b=b,
        placement=placement, scratch_path=err_path, async_write=True,
        async_stage_bytes=(1 << 20),  # large enough to hit single-buffer async path
    )
    threads_before = threading.active_count()
    try:
        # First batch succeeds
        s_err.write_batch(0, device_put_process_local(batches_np[0], row_sh), consume_rows=True)
        s_err.sync()
        # Inject failure into background writer commit
        def _boom(*_a, **_kw):
            raise OSError(f"injected {placement} async write failure")

        if placement == "host":
            class _BoomHost(dict):
                def __getitem__(self, _k):
                    raise OSError("injected host async write failure")
            s_err._host = _BoomHost()
        else:
            s_err._commit_serial_disk_shard = _boom
            if hasattr(s_err, "_io") and s_err._io is not None:
                s_err._io.write_slab = _boom
            if getattr(s_err, "_zspill", None) is not None:
                s_err._zspill.put_batch_strip_async = _boom

        raised = False
        try:
            s_err.write_batch(1, device_put_process_local(batches_np[1], row_sh), consume_rows=True)
            s_err.sync()
        except OSError as exc:
            assert "injected" in str(exc)
            raised = True
        assert raised, "Background write OSError must propagate cleanly"
        assert s_err._pending_future is None
    finally:
        # close() must NOT deadlock or re-raise after the error was surfaced
        s_err.close()
    assert s_err._writer_exec is None
    assert threading.active_count() <= threads_before + 1


# ---------------------------------------------------------------------------
# 5. MEMORY PLAN 80 Ry 86,910 P=16 GPU HBM check (1x psi_parent, <= 50.2 GB)
# ---------------------------------------------------------------------------


def test_w28b_5_memory_plan_80ry_86910_p16_1x_psi_no_spikes():
    from common.memory_plan import (
        build_gw_memory_plan,
        memory_plan_lines,
        memory_plan_warning,
    )
    from gw.stage_inventory import Deck, chi0_route, stage_prices

    budget = 63.43e9
    F1_exact = 16.0 * 5.0 * 20032.0 * 86912.0 / 16.0  # 8.705 GB/GPU (exact 1x psi_parent)

    for restart in (False, True):
        plan = build_gw_memory_plan(
            nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910,
            nspinor=1, mesh_shape=(4, 4), budget_bytes=budget, limit_bytes=75.0e9,
            total_bytes=85.0e9, linalg="distributed", backend="CUDA",
            ngkmax=724454, ng_zeta=180000, fft_grid=(180, 180, 72),
            kgrid=(3, 3, 1), compute_mode="gn_ppm", trs_allowed=True,
            sys_dim=2, persist_w0=True, include_hartree=True,
            write_zeta_file=False, restart=restart,
        )
        by = {s.name: s for s in plan.stages}
        # Exact -8.71 GB drop on Stage 1 resident floor (17.41 -> 8.71 GB)
        assert by["1. Resident psi & V(q)"].peak_bytes == pytest.approx(F1_exact, rel=1e-3)
        assert "1*psi(" in by["1. Resident psi & V(q)"].bottleneck
        # EVERY stage <= 50.2 GB (< 80% of 63.43 GB, +13.2 GB headroom), ZERO near-budget warnings!
        assert plan.peak_bytes <= 50.2e9, (
            f"80 Ry 86.9k P=16 (restart={restart}) peak {plan.peak_bytes/1e9:.2f} GB > 50.2 GB"
        )
        assert plan.peak_bytes / budget < 0.80
        assert memory_plan_warning(plan) is None
        assert plan.min_square_p <= 16
        rendered = "\n".join(memory_plan_lines(plan))
        assert "1*psi(" in rendered

    deck = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20032, nb_qp=1216, ng=724454, ng_zeta=180000,
        fft=(180, 180, 72), nmu=86910, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    chi = chi0_route(deck, 16, budget=budget, mesh_shape=(4, 4), v_on_host=True, platform="CUDA")
    assert chi["subtile_2d"] == (3, 2)
    assert float(chi["residents"] + chi["xla"]) <= 46.0e9
    prices = stage_prices(deck, 16, mesh_shape=(4, 4), platform="CUDA", budget=budget, linalg="distributed")
    assert dict(prices["W"])["distributed"].bytes() <= 49.0e9
    assert dict(prices["Sigma tau sweep"])["only"].bytes() <= 50.2e9

    # Non-square mesh and bispinor (ns=4) MUST keep 2x psi_parent automatically!
    plan_rect = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910,
        nspinor=1, mesh_shape=(8, 2), budget_bytes=budget, linalg="distributed",
        backend="CUDA", ngkmax=724454, fft_grid=(180, 180, 72), kgrid=(3, 3, 1),
        compute_mode="gn_ppm",
    )
    assert "2*psi(" in plan_rect.stages[0].bottleneck
    assert plan_rect.stages[0].peak_bytes == pytest.approx(2.0 * F1_exact, rel=1e-3)

    plan_bisp = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=64, nb_chi=256, n_mu=1024,
        nspinor=4, mesh_shape=(2, 2), budget_bytes=budget, linalg="distributed",
        backend="CUDA", ngkmax=10000, fft_grid=(32, 32, 32), kgrid=(3, 3, 1),
        compute_mode="gn_ppm",
    )
    assert "2*psi(" in plan_bisp.stages[0].bottleneck
