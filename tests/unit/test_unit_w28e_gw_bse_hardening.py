"""Wave 28E Builder 2 regression suite: GW, ISDF, BSE, Bandstructure, common, symmetry_maps, minimax hardening."""
from __future__ import annotations

import inspect
import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh2x2() -> Mesh:
    devs = jax.devices()[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 host XLA devices")
    return Mesh(np.array(devs).reshape(2, 2), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ).astype(np.complex128)


# ===========================================================================
# 1. vq_interp prepare_coarse q_chunk_work (80 Ry & 200k OOM fix)
# ===========================================================================


def test_w28e_1_vq_interp_q_chunk_work_80ry_and_200k():
    from bse.vq_interp import _prepare_coarse_q_chunk_work

    # 80 Ry production baseline: n_mu=86912, gpad=724500, ndev=16, 64 GiB room.
    # Old broken formula returned max(16, 0) = 16 -> ~700 GB/rank OOM!
    q_80ry = _prepare_coarse_q_chunk_work(
        q_chunk=48, nq_work=5, n_mu=86912, gpad=724500, ndev=16, room_bytes=64 << 30
    )
    assert q_80ry == 1, f"80 Ry q_chunk_work must be 1, got {q_80ry}"

    # 200k production baseline: n_mu=200000, gpad=1500000, ndev=64, 64 GiB room.
    # Old broken formula returned max(64, 0) = 64 -> ~850 GB/rank OOM!
    q_200k = _prepare_coarse_q_chunk_work(
        q_chunk=48, nq_work=5, n_mu=200000, gpad=1500000, ndev=64, room_bytes=64 << 30
    )
    assert q_200k == 1, f"200k q_chunk_work must be 1, got {q_200k}"

    # RoomExhausted sentinel or 0 room safely floors at 1.
    assert _prepare_coarse_q_chunk_work(48, 5, 1024, 4096, 4, object()) == 1
    assert _prepare_coarse_q_chunk_work(48, 5, 1024, 4096, 4, 0.0) == 1

    # Small problem fits all nq_work within 0.5 * room_bytes.
    q_small = _prepare_coarse_q_chunk_work(
        q_chunk=48, nq_work=5, n_mu=32, gpad=128, ndev=4, room_bytes=1 << 30
    )
    assert q_small == 5


# ===========================================================================
# 2. All four 1x1 axis headroom pre-gates & select_subtile_2d_grid verify_cap
# ===========================================================================


def test_w28e_2_1x1_axis_headroom_pre_gates_and_verify_cap():
    from common.memory_plan import build_gw_memory_plan
    from gw import stage_inventory as inv
    from gw.subtile_stream import select_subtile_2d_grid

    # A) select_subtile_2d_grid caps verify_cap at min(room, ht), NOT ht / safety.
    # Construct a case where (2, 1) passes need_bytes_fn <= ht (est=80),
    # fails verify_need_fn <= ht (act=85, which would have passed ht/0.9=88.9!),
    # while (3, 1) passes both (est=70, act=72 <= ht=80).
    def _need_est(sm, sn):
        return 80.0 if sm > 4 else 70.0

    def _build(nr, nc):
        return SimpleNamespace(nr=nr, nc=nc)

    def _verify(cand):
        return 85.0 if (cand.nr, cand.nc) == (2, 1) else 72.0

    chosen = select_subtile_2d_grid(
        local_rows=12,
        local_cols=12,
        need_bytes_fn=_need_est,
        room_bytes=100.0,
        safety=0.90,
        headroom_target_bytes=80.0,
        build_fn=_build,
        verify_need_fn=_verify,
    )
    assert chosen is not None
    assert (chosen.nr, chosen.nc) == (3, 1), f"expected (3, 1), got {(chosen.nr, chosen.nc)}"

    # B) stage_inventory.chi0_route gates 1x1 axis against 0.84 * budget:
    # Choose budget so 1x1 axis lands at ~92% of budget (inside (84%, 100%]).
    deck = inv.Deck(
        nk=9, nq=5, n_parent=5, nmu=16384, nb=4096, nb_qp=256, ns=1,
        ng=100000, ng_zeta=64000, fft=(96, 96, 48), kgrid=(3, 3, 1), trs=True,
    )
    # First measure exact 1x1 axis total under a huge budget.
    big = inv.chi0_route(deck, 16, budget=200e9, platform="CUDA", mesh_shape=(4, 4), v_on_host=True)
    assert big["layout"] == "axis" and "subtile_2d" not in big
    tot_1x1 = float(big["residents"]) + float(big["xla"])
    # Now set budget so tot_1x1 == 0.92 * budget (strictly <= budget, > 0.84 * budget).
    cliff_budget = tot_1x1 / 0.92
    gated = inv.chi0_route(
        deck, 16, budget=cliff_budget, platform="CUDA", mesh_shape=(4, 4), v_on_host=True
    )
    assert gated["layout"] == "axis"
    assert "subtile_2d" in gated, (
        f"1x1 axis at 92% of budget must trigger 2D sub-tiles, got {gated}"
    )
    assert float(gated["residents"]) + float(gated["xla"]) <= 0.85 * cliff_budget

    # C) memory_plan._select_tau_sweep gates 1x1 axis against 0.84 * budget for GN-PPM.
    plan_big = build_gw_memory_plan(
        nk=9, nq_irr=5, nb_sigma=256, nb_chi=2048, n_mu=16384, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=200e9, limit_bytes=200e9, total_bytes=200e9,
        backend="CUDA", linalg="distributed", ngkmax=100000, ng_zeta=64000,
        compute_mode="gn_ppm", n_parent=5, fft_grid=(96, 96, 48), kgrid=(3, 3, 1),
    )
    sig_big = next(s for s in plan_big.stages if "Self-energy" in s.name)
    # Place budget so 1x1 Sigma peak lands at ~92% of budget.
    # Find the exact tau_sweep peak from a budget just above sig_big.
    sig_cliff_budget = float(sig_big.peak_bytes) / 0.92
    plan_cliff = build_gw_memory_plan(
        nk=9, nq_irr=5, nb_sigma=256, nb_chi=2048, n_mu=16384, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=sig_cliff_budget, limit_bytes=sig_cliff_budget,
        total_bytes=sig_cliff_budget, backend="CUDA", linalg="distributed",
        ngkmax=100000, ng_zeta=64000, compute_mode="gn_ppm", n_parent=5,
        fft_grid=(96, 96, 48), kgrid=(3, 3, 1),
    )
    sig_cliff = next(s for s in plan_cliff.stages if "Self-energy" in s.name)
    assert sig_cliff.peak_bytes <= 0.86 * sig_cliff_budget or "sub-tiles" in sig_cliff.bottleneck


# ===========================================================================
# 3. Aliased .delete() UAD guards, CPU HostSpill copy, collectives cleanup
# ===========================================================================


def test_w28e_3_maps_non_identity_sym0_and_collectives_hardening():
    from common import collectives
    from symmetry_maps import unfold_isdf_operator

    mesh = _mesh2x2()
    rng = np.random.default_rng(2803)
    n_mu = 8
    V_np = _rand_c128(rng, (1, n_mu, n_mu))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    V_dev = jax.device_put(V_np, sh)

    # Case A: sym_idx=[0] with NON-IDENTITY sym_perm[0] must NOT short-circuit to V_dev!
    perm0 = np.array([[1, 0, 3, 2, 5, 4, 7, 6]], dtype=np.int32)
    L_zero = np.zeros((1, n_mu, 3), dtype=np.int32)
    q_frac = np.array([[0.25, 0.0, 0.0]], dtype=np.float64)
    out_perm = unfold_isdf_operator(
        V_dev,
        irr_idx=np.array([0], dtype=np.int32),
        sym_idx=np.array([0], dtype=np.int32),
        sym_perm=perm0,
        L_table=L_zero,
        q_irr_frac=q_frac,
        mesh_xy=mesh,
        n_sym_spatial=1,
    )
    assert out_perm is not V_dev
    want_perm = V_np[:, perm0[0], :][:, :, perm0[0]]
    np.testing.assert_allclose(np.asarray(out_perm), want_perm, rtol=1e-13, atol=1e-13)

    # Case B: sym_idx=[0] with identity perm[0] but NONZERO L_table[0] must NOT short-circuit!
    id_perm = np.arange(n_mu, dtype=np.int32)[None, :]
    L_nz = np.zeros((1, n_mu, 3), dtype=np.int32)
    L_nz[0, :, 0] = np.arange(n_mu, dtype=np.int32) % 3
    out_L = unfold_isdf_operator(
        V_dev,
        irr_idx=np.array([0], dtype=np.int32),
        sym_idx=np.array([0], dtype=np.int32),
        sym_perm=id_perm,
        L_table=L_nz,
        q_irr_frac=q_frac,
        mesh_xy=mesh,
        n_sym_spatial=1,
    )
    assert out_L is not V_dev
    qL = np.einsum("i,mi->m", q_frac[0], L_nz[0].astype(np.float64))
    phase = np.exp(2j * np.pi * (qL[:, None] - qL[None, :]))
    np.testing.assert_allclose(np.asarray(out_L), V_np * phase[None, :, :], rtol=1e-13, atol=1e-13)

    # Dead un-leased _get_reusable_stage_buf removed.
    assert not hasattr(collectives, "_get_reusable_stage_buf")

    # CPU restore_from_host(consume=False) copies shards so deleting restored does NOT UAD spill.
    arr_cpu = jax.device_put(_rand_c128(rng, (2, 8, 8)), sh)
    spill = collectives.spill_to_host(arr_cpu, delete=False)
    restored = collectives.restore_from_host(spill, consume=False)
    restored.delete()
    restored2 = collectives.restore_from_host(spill, consume=False)
    np.testing.assert_array_equal(np.asarray(restored2), np.asarray(arr_cpu))
    restored2.delete()

    # ensure_q_host_spill repacks HostSpill -> QHostSpill via _parallel_copy_2d bit-exactly.
    qsp = collectives.ensure_q_host_spill(spill, consume=False)
    np.testing.assert_array_equal(
        np.asarray(collectives.restore_q_host_spill(qsp, consume=True)),
        np.asarray(arr_cpu),
    )

    # orbital.grid_moments exposes explicit consume: bool = False default.
    from bandstructure import orbital
    sig = inspect.signature(orbital.grid_moments)
    assert "consume" in sig.parameters
    assert sig.parameters["consume"].default is False


# ===========================================================================
# 4. cohsex_sigma chunked ordered_psum_scatter + gw_init Hartree pre-mask
# ===========================================================================


def test_w28e_4_cohsex_slice_green_faces_chunked_ordered_psum_scatter(monkeypatch):
    from gw import cohsex_sigma as cs

    mesh = _mesh2x2()
    rng = np.random.default_rng(2804)
    nk, nb_full, nb_sum, ns, n_mu = 3, 12, 10, 2, 8
    g_nmu_np = _rand_c128(rng, (nk, nb_full, ns, n_mu))
    g_mun_np = _rand_c128(rng, (nk, ns, n_mu, nb_full))
    nmu_sh = NamedSharding(mesh, P(None, "x", None, "y"))
    mun_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    g_nmu = jax.device_put(g_nmu_np, nmu_sh)
    g_mun = jax.device_put(g_mun_np, mun_sh)

    # Force multi-chunk + remainder (dst_x = 5 with d_chunk = 2 -> n_full=2, rem=1!).
    monkeypatch.setattr(cs, "_SLICE_BAND_TEMP_CAP_BYTES", 2 * 2 * ns * (n_mu // 2) * 16 * 2)
    cs._slice_green_faces_program.cache_clear()
    try:
        out_1x = cs._slice_green_faces_program(mesh, nb_full, nb_sum, "face", single_face=True)(g_nmu)
        np.testing.assert_allclose(np.asarray(out_1x), g_nmu_np[:, :nb_sum], rtol=1e-14, atol=1e-14)

        out_mun, out_nmu = cs._slice_green_faces_program(mesh, nb_full, nb_sum, "face", single_face=False)(
            g_mun, g_nmu
        )
        np.testing.assert_allclose(np.asarray(out_mun), g_mun_np[:, :, :, :nb_sum], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(out_nmu), g_nmu_np[:, :nb_sum], rtol=1e-14, atol=1e-14)
    finally:
        cs._slice_green_faces_program.cache_clear()


def test_w28e_5_gw_init_hartree_kernel_premask_and_donate():
    from gw import gw_init

    mesh = _mesh2x2()
    rng = np.random.default_rng(2805)
    nk, nb_total, nb_hartree, nb_pad, ns, ngk_c, ngk_in = 3, 12, 7, 8, 2, 16, 13
    psi_np = _rand_c128(rng, (nk, nb_total, ns, ngk_c))
    g_sh = NamedSharding(mesh, P(None, None, None, ("x", "y")))

    # Non-donating (nb_total > nb_pad)
    psi_d = jax.device_put(psi_np, g_sh)
    out = np.asarray(gw_init._gslot_to_band_hartree_kernel(mesh, nb_hartree, nb_pad, ngk_in)(psi_d))
    want = np.zeros((nk, nb_pad, ns, ngk_in), dtype=np.complex128)
    want[:, :nb_hartree, :, :] = psi_np[:, :nb_hartree, :, :ngk_in]
    np.testing.assert_allclose(out, want, rtol=1e-14, atol=1e-14)

    # Donating exact Hartree buffer (as in _make_hartree_retain_callback)
    g_buf = jax.device_put(psi_np[:, :nb_pad], g_sh)
    out_don = np.asarray(
        gw_init._gslot_to_band_hartree_kernel(mesh, nb_hartree, nb_pad, ngk_in, donate=True)(g_buf)
    )
    np.testing.assert_allclose(out_don, want, rtol=1e-14, atol=1e-14)


# ===========================================================================
# 6. subtile_stream chunked gathers + psi_G_store + bse_davidson_helpers
# ===========================================================================


def test_w28e_6_subtile_stream_psi_g_store_and_bse_diag_chunked_parity(monkeypatch):
    from bse import bse_davidson_helpers as bdh
    from common import psi_G_store as pgs
    from gw import subtile_stream as ss

    mesh = _mesh2x2()
    rng = np.random.default_rng(2806)
    assert ss._SLAB_GATHER_TEMP_CAP_BYTES == 512 << 20

    # A) subtile_stream chunked gathers (tiny cap forces multi-chunk + remainder) vs large cap
    nk, nb, ns, n_mu = 2, 8, 2, 10
    psi_nmu_np = _rand_c128(rng, (nk, nb, ns, n_mu))
    psi_mun_np = _rand_c128(rng, (nk, ns, n_mu, nb))
    proj_xr_np = _rand_c128(rng, (nk, nb, ns, n_mu))
    proj_yn_np = _rand_c128(rng, (nk, ns, n_mu, nb))

    nmu_sh = NamedSharding(mesh, P(None, "x", None, "y"))
    mun_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    xr_sh = NamedSharding(mesh, P(None, "y", None, "x"))
    yn_sh = NamedSharding(mesh, P(None, None, "y", "x"))

    psi_nmu = jax.device_put(psi_nmu_np, nmu_sh)
    psi_mun = jax.device_put(psi_mun_np, mun_sh)
    proj_xr = jax.device_put(proj_xr_np, xr_sh)
    proj_yn = jax.device_put(proj_yn_np, yn_sh)

    S = 5  # local mu = 5; tiny cap forces chunk=2 -> 2 full + rem=1
    tiny_cap = 2 * nb * ns * 16
    big_cap = 1 << 30
    cs = jax.device_put(np.int32(0), NamedSharding(mesh, P()))
    clo = jax.device_put(np.int32(0), NamedSharding(mesh, P()))
    chi = jax.device_put(np.int32(S), NamedSharding(mesh, P()))

    col_big = ss.gather_col_slab_program(
        mesh, S, ns, has_proj=True, proj_nb=None, proj_sharding_kind="yn", temp_cap_bytes=big_cap
    )(psi_nmu, proj_yn, cs, clo, chi)
    col_tiny = ss.gather_col_slab_program(
        mesh, S, ns, has_proj=True, proj_nb=None, proj_sharding_kind="yn", temp_cap_bytes=tiny_cap
    )(psi_nmu, proj_yn, cs, clo, chi)
    for a, b in zip(col_big, col_tiny):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    for kind, p_arr in (("xr", proj_xr), ("face_nmu", psi_nmu)):
        row_big = ss.gather_row_slab_program(
            mesh, S, ns, has_proj=True, proj_nb=None, proj_sharding_kind=kind, temp_cap_bytes=big_cap
        )(psi_mun, p_arr, cs)
        row_tiny = ss.gather_row_slab_program(
            mesh, S, ns, has_proj=True, proj_nb=None, proj_sharding_kind=kind, temp_cap_bytes=tiny_cap
        )(psi_mun, p_arr, cs)
        for a, b in zip(row_big, row_tiny):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # _green_operand_program_impl + band_complete + projection_complete under tiny cap
    monkeypatch.setattr(ss, "_SLAB_GATHER_TEMP_CAP_BYTES", tiny_cap)
    ss._band_complete_left_nmu_program.cache_clear()
    ss._projection_complete_1x_program.cache_clear()
    ss._green_operand_program_impl.cache_clear()
    try:
        rows_bc, _ = ss.band_complete(None, psi_nmu, mesh, input_layout="face")
        np.testing.assert_allclose(
            np.asarray(rows_bc), psi_nmu_np.transpose(0, 2, 3, 1), rtol=1e-14, atol=1e-14
        )
        pl_pc, pr_pc = ss.projection_complete(psi_nmu, None, mesh, input_layout="face")
        np.testing.assert_allclose(np.asarray(pl_pc), psi_nmu_np, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            np.asarray(pr_pc), psi_nmu_np.transpose(0, 2, 3, 1), rtol=1e-14, atol=1e-14
        )
        g_l, g_r = ss.green_operand_program(mesh, "axis", conj_on_load=True)(psi_nmu, psi_nmu)
        np.testing.assert_allclose(
            np.asarray(g_l), psi_nmu_np.transpose(0, 3, 2, 1), rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            np.asarray(g_r),
            psi_nmu_np.swapaxes(2, 3).reshape(nk, nb, ns * n_mu),
            rtol=1e-14, atol=1e-14,
        )
    finally:
        ss._band_complete_left_nmu_program.cache_clear()
        ss._projection_complete_1x_program.cache_clear()
        ss._green_operand_program_impl.cache_clear()

    # B) psi_G_store._gslot_faces_kernel k-streamed parity (1x and 2x)
    ay_np = _rand_c128(rng, (3, 8, 2, 12))
    ax_np = _rand_c128(rng, (3, 8, 2, 12))
    ay_sh = NamedSharding(mesh, pgs.PSI_NMU_ACC_SPEC)
    ax_sh = NamedSharding(mesh, pgs.PSI_MUNT_ACC_SPEC)
    fy_1x = pgs._gslot_faces_kernel(mesh, single_face=True)(jax.device_put(ay_np, ay_sh))
    np.testing.assert_allclose(np.asarray(fy_1x), ay_np, rtol=1e-14, atol=1e-14)
    fy_2x, fx_2x = pgs._gslot_faces_kernel(mesh, single_face=False)(
        jax.device_put(ay_np, ay_sh), jax.device_put(ax_np, ax_sh)
    )
    np.testing.assert_allclose(np.asarray(fy_2x), ay_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(fx_2x), ax_np.transpose(0, 3, 1, 2), rtol=1e-14, atol=1e-14)

    # C) bse_davidson_helpers._exchange_diagonal_face_factorized k-chunked parity
    nk_b, nc_b, nv_b, ns_b, nmu_b = 5, 4, 4, 2, 8
    pc_np = _rand_c128(rng, (nk_b, nc_b, ns_b, nmu_b))
    pv_np = _rand_c128(rng, (nk_b, nv_b, ns_b, nmu_b))
    V_q0_np = _rand_c128(rng, (nmu_b, nmu_b))
    M_ref = np.einsum("kcsm,kvsm->kcvm", np.conj(pc_np), pv_np)
    diag_ref = np.einsum("kcvm,mn,kcvn->cvk", M_ref, V_q0_np, np.conj(M_ref))

    pc_d = jax.device_put(pc_np, NamedSharding(mesh, P(None, "x", None, "y")))
    pv_d = jax.device_put(pv_np, NamedSharding(mesh, P(None, "y", None, "x")))
    V_d = jax.device_put(V_q0_np, NamedSharding(mesh, P("x", "y")))

    # Tiny tile cap forces k_blk < nk_b (multi-chunk k scan + remainder!).
    monkeypatch.setattr(bdh, "_EXACT_DIAG_TILE_BYTES", 1024)
    diag_got = np.asarray(bdh._exchange_diagonal_face_factorized(pc_d, pv_d, V_d, mesh))
    np.testing.assert_allclose(diag_got, diag_ref, rtol=1e-12, atol=1e-12)


# ===========================================================================
# 7. Host NumPy bombs (gw_init, minimax_screening, mpa/sigma, sanity, isdf_fitting)
# ===========================================================================


def test_w28e_7_host_numpy_bombs_and_guards(monkeypatch):
    from common import collectives, gpu_utils, sanity
    from gw import gw_init, minimax_screening as ms
    from gw.mpa.sigma import MemoryPoleSource

    mesh = _mesh2x2()
    rng = np.random.default_rng(2807)
    sh = NamedSharding(mesh, P(None, "x", "y"))

    # A) _host_spill_whole_zone_reciprocity chunked strip parity
    kgrid = (2, 2, 1)
    nq = 4
    V_np = _rand_c128(rng, (nq, 8, 8))
    V_spill = collectives.spill_to_q_host(jax.device_put(V_np, sh), delete=True)
    dev_got, scale_got = gw_init._host_spill_whole_zone_reciprocity(V_spill, kgrid)

    from symmetry_maps import q_negation_index
    neg = np.asarray(q_negation_index(kgrid), dtype=np.int64)
    dev_ref = 0.0
    scale_ref = float(np.max(np.abs(V_np)))
    for q in range(nq):
        qn = int(neg[q])
        if q == qn:
            dev_ref = max(dev_ref, float(np.max(2.0 * np.abs(V_np[q].imag))))
        elif q < qn:
            dev_ref = max(dev_ref, float(np.max(np.abs(V_np[q] - np.conj(V_np[qn])))))
    assert abs(dev_got - dev_ref) <= 1e-14
    assert abs(scale_got - scale_ref) <= 1e-14

    # B) check_zstore_host_ram delegates to host_bytes_per_process(1.0)
    called = []
    monkeypatch.setattr(
        gpu_utils, "host_bytes_per_process", lambda frac=0.9: (called.append(frac) or 10e9)
    )
    warned, msg = gw_init.check_zstore_host_ram(9.0e9)
    assert called == [1.0]
    assert warned is True and msg is not None

    # C) _gn_ppm_fit_kernel_ordered zeroes anti outside mode_mask on GPU + MemoryPoleSource
    n_log, n_pad = 6, 8
    Wc0_np = _rand_c128(rng, (2, n_pad, n_pad))
    Wc0_np = 0.5 * (Wc0_np + np.conj(np.swapaxes(Wc0_np, -1, -2)))
    Wcp_np = _rand_c128(rng, (2, n_pad, n_pad))
    Wc0_d = jax.device_put(Wc0_np, sh)
    Wcp_d = jax.device_put(Wcp_np, sh)
    o, b, g, _, _, _, _, _, anti = ms._gn_ppm_fit_kernel_ordered(
        Wc0_d, Wcp_d, 0.5j, 1.0, n_log, None, mesh
    )
    anti_np = np.asarray(anti)
    assert np.all(anti_np[:, n_log:, :] == 0.0)
    assert np.all(anti_np[:, :, n_log:] == 0.0)

    # MemoryPoleSource host_staged=True zeroes pad cleanly in threaded chunk pass (both consume=False/True)
    om_sp = collectives.spill_to_q_host(jnp.where(o > 0, o, 0.0), delete=False)
    b_sp = collectives.spill_to_q_host(b, delete=False)
    # Poison pad slot in om_sp to prove MemoryPoleSource threaded mask zeroes it!
    for dev, arr in om_sp.q_shards[0].items():
        arr_w = np.array(arr, copy=True)
        arr_w[:, -1:, :] = 123.0
        om_sp.q_shards[0][dev] = arr_w
    src_copy = MemoryPoleSource(
        om_sp, b_sp, n_mu_logical=n_log, mesh_xy=mesh, provenance={"test": True},
        consume=False, host_staged=True,
    )
    om_out = np.asarray(collectives.restore_q_host_spill(src_copy.Omega, consume=False))
    assert np.all(om_out[:, n_log:, :] == 0.0)
    assert np.all(om_out[:, :, n_log:] == 0.0)

    # D) minimax_screening _HOST_POOL has atexit shutdown
    assert callable(ms._shutdown_host_cpu_pool)

    # E) sanity chunked NumPy fallbacks produce exact parity
    big_np = _rand_c128(rng, (4, 8, 8))
    big_np[0, 0, 0] = np.nan
    big_np[1, 1, 1] = np.inf
    n_bad, n_nan, m_abs, sz = sanity._finite_stats(big_np)
    assert (n_bad, n_nan, sz) == (2, 1, big_np.size)
    assert m_abs > 0.0


# ===========================================================================
# 8. Chunk caps (fh_interp, bse_stack_matvec, ppm_accumulators, qsgw_head, ws_images)
#    & uniform_rule exception draining
# ===========================================================================


def test_w28e_8_chunk_caps_and_uniform_rule_thread_safety(monkeypatch):
    from bandstructure import fh_interp
    from bse import bse_stack_matvec as bsm
    from gw import ppm_accumulators as pa
    from minimax import uniform_rule as ur

    # A) fh_interp._summa_panel_bytes
    assert fh_interp._summa_panel_bytes(64 << 30) == (1 << 30)
    assert fh_interp._summa_panel_bytes(2 << 30) == (256 << 20)
    assert fh_interp._summa_panel_bytes(256 << 20) == (64 << 20)
    assert fh_interp._summa_panel_bytes(0) == (64 << 20)
    assert fh_interp._summa_panel_bytes(object()) == (64 << 20)

    # B) bse_stack_matvec._factorized_v_tile_bytes
    assert bsm._factorized_v_tile_bytes(64 << 30) == (1 << 30)
    assert bsm._factorized_v_tile_bytes(10 << 30) == (512 << 20)
    monkeypatch.setattr(bsm, "_FACTORIZED_V_TILE_BYTES", 4096)
    assert bsm._factorized_v_tile_bytes(64 << 30) == 4096
    monkeypatch.undo()

    # C) ppm_accumulators._slab_local_acc_cap_bytes
    assert pa._slab_local_acc_cap_bytes(64 << 30) == (4 << 30)
    assert pa._slab_local_acc_cap_bytes(10 << 30) == (1 << 30)
    assert pa._slab_local_acc_cap_bytes(2 << 30) == (512 << 20)
    assert pa._slab_local_acc_cap_bytes(object()) == (512 << 20)

    # D) qsgw_head 2048 panel cap & ws_images 64 MiB cap (lowered from 256 MiB in W31E)
    from common import ws_images
    from gw import qsgw_head
    assert "min(2048, int(TILE_BYTES) // per_band)" in inspect.getsource(qsgw_head)
    ws_src = inspect.getsource(ws_images.pair_ws_code_fourier)
    assert "64 << 20" in ws_src and "int(TILE_BYTES) // 8" in ws_src

    # E) minimax.uniform_rule._map_rows drains ALL sibling threads before re-raising!
    assert isinstance(ur._ROW_POOL_LOCK, type(threading.Lock()))
    assert callable(ur._shutdown_row_pool)
    sibling_finished = threading.Event()
    sibling_mutated_after_raise = [False]
    raised_flag = [False]
    monkeypatch.setattr(ur, "_ROW_BLOCK_ENTRIES", 4)

    def _block(lo: int, hi: int):
        if lo == 0:
            raise ValueError("boom in block 0")
        time.sleep(0.05)
        if raised_flag[0]:
            sibling_mutated_after_raise[0] = True
        sibling_finished.set()
        return lo

    with pytest.raises(ValueError, match="boom in block 0"):
        ur._map_rows(_block, rows=16, cols=1)
    raised_flag[0] = True
    # Because _map_rows waited for all sibling futures in `except BaseException:`,
    # every sibling MUST already have finished before the exception escaped!
    assert sibling_finished.is_set()
    assert not sibling_mutated_after_raise[0]


# ===========================================================================
# 9. Agreed FS checks (rank0_read_payload) & isdf_fitting host-pass + ExitStack
# ===========================================================================


def test_w28e_9_agreed_fs_checks_and_isdf_fitting_hardening():
    from bandstructure import fh_interp
    from bse import bse_densify, bse_loading, exciton_bands
    from gw import epsmat_export, gw_init, gw_jax, isdf_fitting

    # Verify agreed FS checks route through rank0_read_payload across owned modules.
    for fn in (
        gw_init._check_zeta_h5_matches_basis,
        gw_init._zeta_reuse_ok,
        gw_init._vcoul_transverse_inputs,
        gw_init._flush_zeta_files_if_disk,
        gw_init._should_use_lazy_disk_v_restart,
        gw_init._prepare_restart_isdf,
        gw_jax._prepare_isdf_carriers,
        fh_interp.streaming_galerkin_solve,
        fh_interp.resolve_qp_hamiltonian_state,
        epsmat_export._run_epsmat_projection,
        bse_loading.load_bse_data_from_restart_sharded,
        exciton_bands.require_zeta_for_interp,
    ):
        src = inspect.getsource(fn)
        assert "rank0_read_payload" in src, f"{fn.__qualname__} missing rank0_read_payload"

    src_dens = inspect.getsource(bse_densify)
    assert "bse_densify.restart.isfile" in src_dens

    # Verify isdf_fitting host-pass path uses GPU conj, _parallel_copy_2d, np.empty, ExitStack, expected_bytes.
    src_isdf = inspect.getsource(isdf_fitting)
    assert "expected_bytes=_zeta_expected_bytes" in src_isdf
    assert "ExitStack" in src_isdf
    assert "_parallel_copy_2d" in src_isdf
    assert "np.conjugate" not in inspect.getsource(isdf_fitting.stream_parent_psi_and_zstores)

