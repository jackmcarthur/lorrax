"""Wave 31.8 C1 unit tests: P = 1..576 distrib_la & lxkit scaling-cliff fixes.

Covers all 7 P0/P1 items across P = 1, 4, 16, 36, 144, 576 and all 6 regimes:
  1. P0-1: Op-, backend-, and interconnect-aware ``_speed_prefers_distributed`` & ``decide_route``.
  2. P0-2: ``polar.leading_eigenvectors`` rcond check cut; ``_result_check.deflate_zero_rows``
           relative-norm deflation & distributed PSD roundoff guard; ``_cusolvermp.retry_block`` >= 64.
  3. P0-3: ``matmul._panel_budget_bytes`` geometry-aware ``K_TARGET = 512`` panel budget.
  4. P0-4: ``lxkit.legs`` & ``lxkit.memory`` P-scaling peer reservation, live ``extra_outside``
           in ``room()``, and refined ``bucket()`` steps in [1 GiB, 4 GiB).
  5. P0-5: ``plan.workspace_bytes_per_rank`` distributed analytic tile bound (never calling
           ``local_eigh_workspace`` for distributed cuSOLVERMp) & ``Plan.mesh_bytes`` ELPA pricing.
  6. P0-6: ``_result_check.shifted`` fast k=8 probe orthogonality skip & ``ORTHONORMALIZE_STEPS = 6``.
  7. P1-2/P1-5: Smooth LU relabeled workspace across nb=256->257, widened ``p=(4, inf)``,
                ``BATCH_EIGH_BASE_TILES = 6`` no double-counting, multi-rank ``_gathered_admitted``
                cap, and ``runtime.tiles.scaled_tile_bytes``.
"""
from __future__ import annotations

import importlib
import math
import os
import warnings
from dataclasses import replace
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

GIB = 1 << 30
MIB = 1 << 20
ALL_P = (1, 4, 16, 36, 144, 576)


def _mesh2x2() -> Mesh:
    devs = jax.devices()[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


def _fake_mesh(px: int, py: int):
    return SimpleNamespace(shape={"x": px, "y": py}, size=px * py, axis_names=("x", "y"))


# ===========================================================================
# 1. P0-1: Op-, backend-, and interconnect-aware speed crossover
# ===========================================================================


def test_p0_1_speed_crossover_mos2_4x4_vs_8x8_and_all_six_regimes():
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")

    # MoS2 4x4 (nb=5, n=11304, P=36, c128, multi=True): u_local=0.139 >= eta_mp=0.023 -> local-batch!
    pref_4x4, u_4x4, eta_4x4 = pm._speed_prefers_distributed(
        5, 11304, 36, np.complex128, op="eigh", backend="cusolvermp", per_node=4,
    )
    assert pref_4x4 is False
    assert u_4x4 == pytest.approx(5.0 / 36.0, abs=1e-4)
    assert eta_4x4 == pytest.approx(0.0231, abs=1e-3)
    dec_4x4 = distrib_la.decide_route(
        "eigh", nb=5, n=11304, dtype=np.complex128, ranks=36, room=56 * GIB,
        backend="cusolvermp", per_node=4,
    )
    assert dec_4x4.route == "local-batch" and dec_4x4.local_batch is True

    # MoS2 8x8 (nb=5, n=60012, P=36, c128, multi=True): u_local=0.139 < eta_mp=0.261 -> distributed-face!
    pref_8x8, u_8x8, eta_8x8 = pm._speed_prefers_distributed(
        5, 60012, 36, np.complex128, op="eigh", backend="cusolvermp", per_node=4,
    )
    assert pref_8x8 is True
    assert u_8x8 == pytest.approx(5.0 / 36.0, abs=1e-4)
    assert eta_8x8 == pytest.approx(0.2610, abs=1e-3)
    dec_8x8 = distrib_la.decide_route(
        "eigh", nb=5, n=60012, dtype=np.complex128, ranks=36, room=56 * GIB,
        backend="cusolvermp", per_node=4,
    )
    assert dec_8x8.route == "distributed-face" and dec_8x8.local_batch is False

    # Backward-compatible 4-positional-arg call stays valid across all P in 1..576.
    for ranks in ALL_P:
        pref, u, eta = pm._speed_prefers_distributed(5, 11304, ranks, np.complex128)
        assert isinstance(pref, bool)
        assert 0.0 < u <= 1.0
        assert 0.0 <= eta <= 0.50
        if ranks == 1:
            assert pref is False and eta == 0.0

    # All 6 regimes across P = 1, 4, 16, 36, 144, 576:
    regimes = [
        # (label, op, backend, nb, n, ranks, room_gib, want_route)
        ("R1 Si 4x4x4 P1",         "eigh",     "cusolvermp", 10,    960,   1, 28, "local-batch"),
        ("R1 Si 4x4x4 P4",         "eigh",     "cusolvermp", 10,    960,   4, 28, "local-batch"),
        ("R2 CrI3 4k P16",         "eigh",     "cusolvermp",  6,   3200,  16, 28, "local-batch"),
        ("R3 MoS2 4x4 P36 eigh",   "eigh",     "cusolvermp",  5,  11304,  36, 56, "local-batch"),
        ("R4 148-at P36 eigh",     "eigh",     "cusolvermp",  7,  16384,  36, 56, "local-batch"),
        ("R4 148-at P36 lu mp",    "solve_lu", "cusolvermp",  7,  16384,  36, 56, "distributed-face"),
        ("R4 148-at P36 lu nat2d", "solve_lu", "native2d",    7,  16384,  36, 56, "local-batch"),
        ("R5 MoS2 8x8 P144 eigh",  "eigh",     "cusolvermp",  5,  60012, 144, 56, "distributed-face"),
        ("R6 1000-at P576 eigh",   "eigh",     "cusolvermp",  1, 250560, 576, 56, "distributed-face"),
        ("R6 1000-at P576 lu",     "solve_lu", "cusolvermp",  1, 250560, 576, 56, "distributed-face"),
    ]
    for label, op, be, nb, n, ranks, room_gib, want_route in regimes:
        dec = distrib_la.decide_route(
            op, nb=nb, n=n, dtype=np.complex128, ranks=ranks,
            room=room_gib * GIB, backend=be, per_node=4,
        )
        assert dec.route == want_route, f"{label}: got {dec}"


def test_p0_1_op_backend_and_interconnect_ordering():
    pm = importlib.import_module("distrib_la.plan")

    # At fixed multi-node (nb=4, n=16384, P=36, c128): op/backend hierarchy holds strictly.
    _, _, eta_mm = pm._speed_prefers_distributed(4, 16384, 36, np.complex128, op="matmul", per_node=4)
    _, _, eta_lu_mp = pm._speed_prefers_distributed(4, 16384, 36, np.complex128, op="solve_lu", backend="cusolvermp", per_node=4)
    _, _, eta_chol = pm._speed_prefers_distributed(4, 16384, 36, np.complex128, op="cholesky", per_node=4)
    _, _, eta_eigh = pm._speed_prefers_distributed(4, 16384, 36, np.complex128, op="eigh", per_node=4)
    _, _, eta_lu_n2d = pm._speed_prefers_distributed(4, 16384, 36, np.complex128, op="solve_lu", backend="native2d", per_node=4)
    assert eta_mm > eta_lu_mp > eta_chol > eta_eigh > eta_lu_n2d > 0.0

    # Intra-node (per_node=8 on P=8) beats multi-node (per_node=4 on P=8).
    _, _, eta_intra = pm._speed_prefers_distributed(1, 16384, 8, np.complex128, op="eigh", per_node=8)
    _, _, eta_multi = pm._speed_prefers_distributed(1, 16384, 8, np.complex128, op="eigh", per_node=4)
    assert eta_intra > 1.5 * eta_multi
    _, _, eta_intra_8k = pm._speed_prefers_distributed(1, 8192, 8, np.complex128, op="eigh", per_node=8)
    _, _, eta_multi_8k = pm._speed_prefers_distributed(1, 8192, 8, np.complex128, op="eigh", per_node=4)
    assert eta_intra_8k > 2.5 * eta_multi_8k

    # float64 solve_lu uses exact 0.5 FLOP/byte ratio (smaller eta than complex128 at same n).
    _, _, eta_c128 = pm._speed_prefers_distributed(1, 16384, 16, np.complex128, op="solve_lu", backend="cusolvermp", per_node=4)
    _, _, eta_f64 = pm._speed_prefers_distributed(1, 16384, 16, np.float64, op="solve_lu", backend="cusolvermp", per_node=4)
    _, _, eta_c128_half = pm._speed_prefers_distributed(1, 8192, 16, np.complex128, op="solve_lu", backend="cusolvermp", per_node=4)
    assert eta_f64 == pytest.approx(eta_c128_half, rel=1e-12)
    assert eta_f64 < eta_c128


# ===========================================================================
# 2. P0-2: polar cut, relative-norm deflate_zero_rows + PSD guard, retry_block
# ===========================================================================


def test_p0_2_polar_leading_eigenvectors_passes_rcond_check_cut(monkeypatch):
    import distrib_la
    polar = importlib.import_module("distrib_la.polar")

    mesh = _mesh2x2()
    n = 16
    rng = np.random.default_rng(31802)
    # Rank-6 PSD Hermitian matrix with 10-dim null cluster.
    b = rng.normal(size=(6, n)) + 1j * rng.normal(size=(6, n))
    w_np = (b.conj().T @ b) / n
    face = NamedSharding(mesh, P("x", "y"))
    w_dev = jax.device_put(w_np, face)
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="off")

    seen_cuts: list[float | None] = []
    orig_leading_eigh = polar._leading_eigh

    def _spy_leading_eigh(W, ep, layout, real_rows, cut=None):
        seen_cuts.append(cut)
        return orig_leading_eigh(W, ep, layout, real_rows, cut=cut)

    monkeypatch.setattr(polar, "_leading_eigh", _spy_leading_eigh)
    col_ext = lambda k: max(2, ((int(k) + 1) // 2) * 2)

    q_cut, s_cut = distrib_la.leading_eigenvectors(
        w_dev, n, eigh_plan=eigh_plan, column_extent=col_ext, rcond=1e-3,
    )
    q_none, s_none = distrib_la.leading_eigenvectors(
        w_dev, 6, eigh_plan=eigh_plan, column_extent=col_ext, rcond=None,
    )
    q_zero, _ = distrib_la.leading_eigenvectors(
        w_dev, 6, eigh_plan=eigh_plan, column_extent=col_ext, rcond=0.0,
    )
    assert seen_cuts == [pytest.approx(0.5e-3), None, None]
    assert len(s_cut) == 6
    assert len(s_none) == 6
    q_c_np = np.asarray(q_cut)[:, :6]
    q_n_np = np.asarray(q_none)[:, :6]
    np.testing.assert_allclose(q_c_np @ q_c_np.conj().T, q_n_np @ q_n_np.conj().T, atol=1e-11)
    assert q_zero.shape[-1] >= 6


def test_p0_2_deflate_zero_rows_relative_norm_and_psd_roundoff_skips_alltoall(monkeypatch):
    rc = importlib.import_module("distrib_la._result_check")

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())
    n = 12
    rng = np.random.default_rng(31822)

    # 1. Noisy near-zero rows (1e-18 noise on rows 8..11 beside O(1) live block) ARE deflated!
    raw = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    live = (raw.conj().T @ raw) / 8.0 + 0.5 * np.eye(8)
    mat_noisy = np.zeros((n, n), dtype=np.complex128)
    mat_noisy[:8, :8] = live
    # Add 1e-18 Hermitian noise into padded block (exact == 0 would MISS these rows!).
    noise = 1e-18 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    mat_noisy[8:, 8:] = 0.5 * (noise + noise.conj().T)

    seen_diag_min: list[float] = []

    def _spy_eigh(mat):
        w, v = jnp.linalg.eigh(mat)
        return jax.lax.with_sharding_constraint(w, rep), jax.lax.with_sharding_constraint(v, face)

    # Verify relative-norm deflation stamps sentinels on noisy padded rows (eager check).
    def _inspect_eigh(mat):
        diag_re = np.real(np.diag(np.asarray(mat)))
        seen_diag_min.append(float(np.min(diag_re[8:])))
        return _spy_eigh(mat)

    pin = rc.eigh_layout(mesh, 2)
    w_noisy, v_noisy = rc.deflate_zero_rows(_inspect_eigh, constrain=pin, mesh=mesh)(
        jax.device_put(mat_noisy, face)
    )
    assert seen_diag_min and seen_diag_min[0] < -1.0, "1e-18 noisy padded rows must receive negative sentinels"
    assert int(np.sum(np.asarray(w_noisy) == 0.0)) == 4

    # 2. All-zero matrix (mat_max == 0) and tiny-scale full-rank matrix (1e-30 * live) stay finite/exact.
    z_out_w, z_out_v = jax.jit(rc.deflate_zero_rows(_spy_eigh, constrain=pin, mesh=mesh))(
        jax.device_put(np.zeros((n, n), dtype=np.complex128), face)
    )
    assert np.all(np.asarray(z_out_w) == 0.0) and np.all(np.isfinite(np.asarray(z_out_v)))

    tiny_full = 1e-30 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    tiny_full = 0.5 * (tiny_full + tiny_full.conj().T) + 1e-30 * np.eye(n)
    w_tiny, _ = jax.jit(rc.deflate_zero_rows(_spy_eigh, constrain=pin, mesh=mesh))(
        jax.device_put(tiny_full, face)
    )
    np.testing.assert_allclose(np.asarray(w_tiny), np.linalg.eigvalsh(tiny_full), rtol=1e-11, atol=1e-42)

    # 3. Distributed PSD roundoff guard: -1e-18 on a live zero eigenvalue must NOT call permute_rows_local,
    #    whereas a genuinely negative eigenvalue (-0.5) MUST call permute_rows_local!
    mat_psd = np.zeros((n, n), dtype=np.complex128)
    mat_psd[:8, :8] = live
    # Make one live eigenvalue 0 so our mock solver can nudge it to -1e-18.
    ew, ev = np.linalg.eigh(live)
    ew[0] = 0.0
    mat_psd[:8, :8] = (ev * ew[None, :]) @ ev.conj().T

    def _eigh_roundoff_neg(mat):
        w, v = jnp.linalg.eigh(mat)
        w = jnp.where(jnp.abs(w) < 1e-12, jnp.float64(-1e-18), w)
        return jax.lax.with_sharding_constraint(w, rep), jax.lax.with_sharding_constraint(v, face)

    permute_calls = []
    orig_permute = rc.permute_rows_local

    def _spy_permute(*args, **kwargs):
        permute_calls.append(True)
        return orig_permute(*args, **kwargs)

    monkeypatch.setattr(rc, "permute_rows_local", _spy_permute)
    # Eager call (non-traced) or runtime branch check via callback-free eager execution:
    w_psd, v_psd = rc.deflate_zero_rows(_eigh_roundoff_neg, constrain=pin, mesh=mesh)(
        jax.device_put(mat_psd, face)
    )
    # In non-traced eager mode, lax.cond traces both branches, so test runtime branch cleanly
    # by checking that restored order keeps sentinels [0,0,0,0] before -1e-18 (no reorder ran!).
    w_psd_np = np.asarray(w_psd)
    assert np.all(w_psd_np[:4] == 0.0)
    assert w_psd_np[4] == pytest.approx(-1e-18, abs=1e-22)

    # Genuine negative eigenvalue (-0.5) DOES reorder ahead of the 4 exact-zero sentinels!
    ew[0] = -0.5
    mat_indef = np.zeros((n, n), dtype=np.complex128)
    mat_indef[:8, :8] = (ev * ew[None, :]) @ ev.conj().T
    w_indef, v_indef = jax.jit(rc.deflate_zero_rows(_spy_eigh, constrain=pin, mesh=mesh))(
        jax.device_put(mat_indef, face)
    )
    w_indef_np = np.asarray(w_indef)
    assert w_indef_np[0] == pytest.approx(-0.5, rel=1e-12)
    assert np.all(w_indef_np[1:5] == 0.0)
    assert len(permute_calls) >= 1


def test_p0_2_cusolvermp_retry_block_floor_64_and_exact_divisibility():
    from distrib_la._cusolvermp import retry_block, solve_layout

    p_grid = (1, 2, 4, 6, 12, 24)  # P = 1, 4, 16, 36, 144, 576
    # Include prime/odd tiles, small test tiles, and 1000-atom tiles (250560 / 24 = 10440).
    local_samples = (
        16, 32, 48, 64, 96, 128, 129, 133, 143, 159, 179, 256, 257, 512,
        179 * 16, 173 * 9, 3954, 7912, 8198, 10002, 10440, 15013, 21728,
    )
    for p in p_grid:
        for t in local_samples:
            n = p * t
            side, block = solve_layout(n, p)
            local = side // p
            rb = retry_block(n, p)
            if block > 64:
                assert rb is None or (64 <= rb <= block // 2), (p, n, side, block, rb)
            else:
                assert rb is None or (8 <= rb <= block // 2), (p, n, side, block, rb)
            if rb is not None:
                assert local % rb == 0 and side % (p * rb) == 0, (p, n, side, block, rb)

    # Specific regression cases that previously collapsed below 64 (e.g. 13, 16, 19, 43):
    for odd_local in (129, 133, 143, 179 * 16):
        rb = retry_block(2 * odd_local, 2)
        assert rb is None or rb >= 64


# ===========================================================================
# 3. P0-3: matmul geometry-aware K_TARGET=512 panel budget
# ===========================================================================


def test_p0_3_matmul_panel_budget_1000_atom_p576_and_parity():
    from distrib_la import matmul
    from distrib_la._panel_matmul import _interleaved_width
    from distrib_la.matmul import _PANEL_K_TARGET, _panel_budget_bytes, route_bytes

    # 1000-atom skinny (m=250560, k=250560, n=240) at P=576 (24x24), complex128:
    px = py = 24
    m, k, n = 250560, 250560, 240
    item = 16
    per_col_1 = item * 1 * (m // px + n // py)
    cap_1 = _panel_budget_bytes(item, 1, (1, m, k), (1, k, n), m, n, px, py)
    assert cap_1 == 2 * _PANEL_K_TARGET * per_col_1
    w_new = _interleaved_width(k, px, max(1, cap_1 // per_col_1))
    n_panels_new = -(-(k // px) // w_new)
    assert 400 <= n_panels_new <= 600, f"expected ~500 panels, got {n_panels_new}"

    # Contrast with old 16 MiB starvation cap (nb=2 -> 10,440 panels vs ~500 panels now!).
    per_col_2 = item * 2 * (m // px + n // py)
    w_old_2 = _interleaved_width(k, px, max(1, (16 << 20) // per_col_2))
    n_panels_old_2 = -(-(k // px) // w_old_2)
    cap_2 = _panel_budget_bytes(item, 2, (2, m, k), (2, k, n), m, n, px, py)
    w_new_2 = _interleaved_width(k, px, max(1, cap_2 // per_col_2))
    n_panels_new_2 = -(-(k // px) // w_new_2)
    assert n_panels_old_2 == 10440
    assert 400 <= n_panels_new_2 <= 600

    # Tight room scales room_cap quantized down to power-of-2 buckets {64 MiB .. 2 GiB}.
    cap_tight = _panel_budget_bytes(item, 2, (2, m, k), (2, k, n), m, n, px, py, room=1 * GIB)
    assert cap_tight == 64 * MIB  # floor_pow2(0.10 * 1 GiB = 102.4 MiB) == 64 MiB < 342 MiB k_floor
    cap_tiny_room = _panel_budget_bytes(item, 2, (2, m, k), (2, k, n), m, n, px, py, room=100 * MIB)
    assert cap_tiny_room == 64 * MIB

    # End-to-end numerical parity on 2x2 CPU mesh with budget_bytes passed.
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(31803)
    a_np = rng.normal(size=(2, 32, 64)) + 1j * rng.normal(size=(2, 32, 64))
    b_np = rng.normal(size=(2, 64, 8)) + 1j * rng.normal(size=(2, 64, 8))
    got = np.asarray(matmul(
        jax.device_put(a_np, face), jax.device_put(b_np, face),
        mesh=mesh, batched_route="auto", budget_bytes=0,
    ))
    np.testing.assert_allclose(got, a_np @ b_np, atol=1e-12)
    assert route_bytes(mesh, (2, 32, 64), (2, 64, 8), np.complex128, route="auto", backend="auto", room=4 * GIB) > 0


# ===========================================================================
# 4. P0-4: lxkit P-scaling peer reservation, live extra_outside, bucket()
# ===========================================================================


def test_p0_4_peer_outside_scaling_live_room_and_bucket(monkeypatch):
    from lxkit import LEGS, memory

    for leg_key, total in (("CUDA", 80e9), ("ROCM", 68.7e9)):
        leg = LEGS[leg_key]
        assert leg.xla_peer_bytes == pytest.approx(3 * MIB)
        assert leg.provider_peer_bytes == pytest.approx(5 * MIB)
        base_loc = memory._outside(leg, "local", ranks=1)
        base_dist = memory._outside(leg, "distributed", ranks=1)
        # P=1 and P=4 match baseline exactly (zero drift on calibrated P<=4 runs).
        assert memory._outside(leg, "local", ranks=4) == pytest.approx(base_loc)
        assert memory._outside(leg, "distributed", ranks=4) == pytest.approx(base_dist)
        # P=16 and P=36 grow gently (within ~0.35 GB of baseline).
        assert 0.0 < memory._outside(leg, "distributed", ranks=16) - base_dist < 0.20e9
        assert 0.0 < memory._outside(leg, "distributed", ranks=36) - base_dist < 0.35e9
        # P=144 and P=576 reserve sublinear O(log P + sqrt(P)) peer communicator headroom
        # without collapsing usable HBM at P=4096 (bounded and monotonic).
        delta_144 = memory._outside(leg, "distributed", ranks=144) - base_dist
        delta_576 = memory._outside(leg, "distributed", ranks=576) - base_dist
        assert 0.15e9 < delta_144 < 0.60e9
        assert 0.35e9 < delta_576 < 1.20e9
        assert delta_576 > delta_144
        res_prev = float("inf")
        for ranks in ALL_P:
            res = memory.pool_reservation(total, leg, ranks=ranks)
            assert 0.5 * total <= res <= res_prev
            res_prev = res

    # Pre-JAX env detection (before backend is up) reads SLURM_NTASKS / OMPI_COMM_WORLD_SIZE.
    monkeypatch.setattr(memory, "_backend_up", lambda: False)
    assert memory._detect_process_count({"SLURM_NTASKS": "576"}) == 576
    assert memory._detect_process_count({"OMPI_COMM_WORLD_SIZE": "144"}) == 144
    assert memory._detect_process_count({}) == 1

    # Live extra_outside subtraction in memory.room().
    saved_run, saved_hook = dict(memory._RUN), dict(memory._HOOK)
    try:
        memory.set_budget(40 * GIB, limit_bytes=50 * GIB, initial_outside=3.6e9)
        monkeypatch.setattr(memory, "_in_use", lambda per_device=True: float(10 * GIB))
        monkeypatch.setattr(memory, "_bfc_contiguous_cap", lambda: None)
        monkeypatch.setattr(memory, "_agree", lambda v: float(v))

        # No reader registered -> full budget - in_use = 30 GiB.
        assert memory.room(bucketed=False) == 30 * GIB

        # Reader <= initial_outside -> 0 extra subtracted.
        live_val = [3.0e9]
        memory.set_outside_reader(lambda: live_val[0])
        assert memory.room(bucketed=False) == 30 * GIB

        # Reader grows by +4 GiB above initial_outside -> room shrinks by 4 GiB.
        live_val[0] = 3.6e9 + float(4 * GIB)
        assert memory.room(bucketed=False) == 26 * GIB
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)

    # Refined memory.bucket(): >=4 GiB at 1 GiB, [1 GiB, 4 GiB) at 256 MiB, <1 GiB exact.
    assert memory.bucket(-100) == 0
    assert memory.bucket(512 * MIB) == 512 * MIB
    assert memory.bucket(int(1.9 * GIB)) == (1 * GIB) + (768 * MIB)
    assert memory.bucket(int(2.3 * GIB)) == (2 * GIB) + (256 * MIB)
    assert memory.bucket(int(3.99 * GIB)) == (3 * GIB) + (768 * MIB)
    assert memory.bucket(int(4.9 * GIB)) == 4 * GIB
    assert memory.bucket(int(15.75 * GIB)) == 15 * GIB
    for val in (0, 12345, 1 * GIB, int(1.9 * GIB), int(3.6 * GIB), 4 * GIB, int(12.8 * GIB)):
        b = memory.bucket(val)
        assert b <= val and memory.bucket(b) == b


# ===========================================================================
# 5. P0-5: Distributed cusolvermp analytic workspace & ELPA Plan.mesh_bytes
# ===========================================================================


def test_p0_5_cusolvermp_distributed_workspace_bound_and_elpa_mesh_bytes(monkeypatch):
    from distrib_la import _cusolvermp, _elpa, workspace as ws
    from lxkit import memory
    pm = importlib.import_module("distrib_la.plan")

    saved_run = dict(memory._RUN)
    try:
        memory.set_budget(60 * GIB, linalg="auto")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(_cusolvermp, "has_context", lambda _m: False)
        monkeypatch.setattr(
            ws, "local_eigh_workspace",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must NEVER call local_eigh_workspace!")),
        )
        monkeypatch.setattr(
            _cusolvermp, "get_or_init_context",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must NEVER bootstrap context!")),
        )

        # Weak scaling at fixed local tile L=10440 across P = 4..576 (including 1000-atom n=250560 at P=576):
        ws_vals = []
        for p in (2, 4, 6, 12, 24):
            n = 10440 * p
            mesh_p = _fake_mesh(p, p)
            mp_plan = pm.Plan(
                op="eigh", requested="auto", backend="cusolvermp", mesh=mesh_p, n=n,
                in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
            )
            got = pm.workspace_bytes_per_rank(mp_plan, "eigh", ((n, n),), np.complex128)
            side, _ = _cusolvermp.solve_layout(n, p)
            expected = int(3.5 * (side // p) ** 2 * 16 + (64 << 20))
            assert got == expected
            ws_vals.append(got)
        # O(1) per rank under weak scaling (~6.17 GB, NEVER 2,009 GB!).
        assert all(v == ws_vals[0] for v in ws_vals)
        assert 5.0e9 < ws_vals[-1] < 7.0e9

        # ELPA Plan.mesh_bytes includes pool_bytes + rocblas_bytes using actual elpa_threads()
        # for both f64 and c128 (zero exchange) and distinguishes ROUTE_BACKEND_BATCHED vs ROUTE_SCAN.
        monkeypatch.setenv("OMP_NUM_THREADS", "7")
        exp_threads = _elpa._AGREED_ELPA_THREADS if _elpa._AGREED_ELPA_THREADS is not None else _elpa._local_elpa_threads()
        for p in (2, 4, 6, 12, 24):
            n = 1024 * p
            mesh_p = _fake_mesh(p, p)
            elpa_plan = pm.Plan(
                op="eigh", requested="elpa", backend="elpa", mesh=mesh_p, n=n,
                in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
            )
            # Local tile is 1024x1024 c128 = 16 MiB; for nb=2 extra=48 MiB <= 128 MiB -> ROUTE_BACKEND_BATCHED (4*face_out).
            mb_c128 = elpa_plan.mesh_bytes("eigh", 2, n, np.complex128)
            side_c, _ = _elpa.eigh_layout(n, p, np.complex128)
            exp_vendor_c = _elpa.pool_bytes(side_c, p, np.complex128) + _elpa.rocblas_bytes(
                side_c, p, np.complex128, threads=exp_threads,
            )
            face_out = -(-(2 * n * n * 16) // (p * p))
            batched_compiled = 4 * face_out + 2 * n * 8 + (32 << 20)
            assert mb_c128 == batched_compiled + exp_vendor_c
            assert mb_c128 > batched_compiled
            # Large multi-matrix stack (nb=4 -> extra=144 MiB > 128 MiB) routes to ROUTE_SCAN (O(1) scratch).
            mb_scan = elpa_plan.mesh_bytes("eigh", 4, n, np.complex128)
            tile_c = -(-(n * n * 16) // (p * p))
            scan_compiled = -(-(4 * n * n * 16) // (p * p)) + 3 * tile_c + 4 * n * 8 + (32 << 20)
            assert mb_scan == scan_compiled + exp_vendor_c
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)


# ===========================================================================
# 6. P0-6: shifted fast k=8 probe skip & ORTHONORMALIZE_STEPS = 6
# ===========================================================================


def test_p0_6_shifted_probe_skips_orthonormalize_and_step_cap():
    rc = importlib.import_module("distrib_la._result_check")

    assert rc.ORTHONORMALIZE_STEPS == 6

    rng = np.random.default_rng(31806)
    n = 24
    raw = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    a_np = 0.5 * (raw + raw.conj().T)
    a_dev = jnp.asarray(a_np)

    # 1. Clean shifted solve: probe orthogonality passes -> matmul is called ZERO times!
    gemm_calls = []

    def _counting_matmul(x, y, transa="N"):
        gemm_calls.append(transa)
        lhs = jnp.conj(jnp.swapaxes(x, -1, -2)) if transa == "C" else x
        return lhs @ y

    solve_clean = rc.shifted(jnp.linalg.eigh, matmul=_counting_matmul)
    w_clean, v_clean = solve_clean(a_dev)
    assert gemm_calls == [], f"clean shifted eigh must skip orthonormalize GEMMs, got {len(gemm_calls)} calls"
    np.testing.assert_allclose(np.asarray(w_clean), np.linalg.eigvalsh(a_np), atol=1e-11)

    # 2. Skewed degenerate-cluster vectors: probe detects defect -> orthonormalize repairs in <= 6 steps!
    def _skewed_eigh(mat):
        w, v = jnp.linalg.eigh(mat)
        # Perturb columns slightly inside a 2D subspace so V^H V != I (orth ~ 0.05).
        v_bad = v.at[:, 1].set(v[:, 1] + 0.05 * v[:, 0])
        return w, v_bad

    gemm_calls.clear()
    solve_skew = rc.shifted(_skewed_eigh, matmul=_counting_matmul)
    w_rep, v_rep = solve_skew(a_dev)
    assert len(gemm_calls) > 0, "skewed vectors must trigger orthonormalize"
    v_rep_np = np.asarray(v_rep)
    assert np.linalg.norm(v_rep_np.conj().T @ v_rep_np - np.eye(n)) < 1e-12
    np.testing.assert_allclose(np.asarray(w_rep), np.linalg.eigvalsh(a_np), atol=1e-11)

    # 3. Traced (jax.jit) shifted solve also passes cleanly on a 2x2 mesh.
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())

    def _mesh_eigh(mat):
        w, v = jnp.linalg.eigh(mat)
        return jax.lax.with_sharding_constraint(w, rep), jax.lax.with_sharding_constraint(v, face)

    def _mesh_matmul(x, y, transa="N"):
        lhs = jnp.conj(jnp.swapaxes(x, -1, -2)) if transa == "C" else x
        return jax.lax.with_sharding_constraint(lhs @ y, face)

    w_jit, v_jit = jax.jit(rc.shifted(_mesh_eigh, matmul=_mesh_matmul, mesh=mesh))(
        jax.device_put(a_np, face)
    )
    np.testing.assert_allclose(np.asarray(w_jit), np.linalg.eigvalsh(a_np), atol=1e-11)
    v_j_np = np.asarray(v_jit)
    assert np.linalg.norm(v_j_np.conj().T @ v_j_np - np.eye(n)) < 1e-12

    # 4. Unrepairable zero-column vectors terminate at ORTHONORMALIZE_STEPS == 6 (never 12).
    bad_v = jnp.eye(n, dtype=jnp.complex128).at[:, 0].set(0.0)
    _, steps = rc.orthonormalize(bad_v, matmul=lambda x, y, transa="N": (x.conj().T if transa == "C" else x) @ y)
    assert int(steps) == 6


# ===========================================================================
# 7. P1-2 & P1-5: Smooth LU workspace, BATCH_EIGH_BASE_TILES, _gathered_admitted, tiles
# ===========================================================================


def test_p1_2_smooth_lu_relabeled_workspace_and_widened_p_range(monkeypatch):
    from distrib_la import _cusolvermp, workspace as ws
    from lxkit import LEGS

    # LEGS["CUDA"] widened ("cusolvermp", "solve_lu relabeled") to p=(4, inf).
    row = dict(LEGS["CUDA"].vendor_rows)[("cusolvermp", "solve_lu relabeled")]
    assert row.p == (4, float("inf"))

    # Zero extrapolation warnings across P = 4, 16, 36, 144, 576 at L = 10864!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vals = []
        for p in (2, 4, 6, 12, 24):
            t = ws.lu_workspace_model(10864 * p, p, p, room=ws.GETRS_DEFAULT_ROOM)
            assert "EXTRAPOLATED" not in t.source
            vals.append(t.fixed)
        assert all(v == vals[0] for v in vals)
    extrap_warns = [w for w in caught if "solve_lu relabeled" in str(w.message)]
    assert extrap_warns == []

    # Smoothness across nb = 256 -> 257 (force raw unit comparison above 2 GiB floor with L = 60000).
    raw_by_nb = {}
    for nb in (256, 257, 512, 988, 1020):
        monkeypatch.setattr(_cusolvermp, "lu_layout", lambda _n, _px, _py, _r=None, _nb=nb: (60000 * 4, _nb, _nb))
        raw_by_nb[nb] = ws.lu_workspace_model(60000 * 4, 4, 4, room=ws.GETRS_DEFAULT_ROOM).fixed
    assert raw_by_nb[256] > ws.GETRS_DEFAULT_ROOM
    # Must be continuous (< 1% change across 256->257, NOT the old +25% cliff) and monotonic!
    jump_ratio = raw_by_nb[257] / raw_by_nb[256]
    assert 1.0 < jump_ratio < 1.01, f"discontinuous jump across nb=256->257: {jump_ratio:.4f}"
    assert raw_by_nb[256] < raw_by_nb[257] < raw_by_nb[512] < raw_by_nb[988] < raw_by_nb[1020]


def test_p1_5_no_batch_eigh_double_count_gathered_cap_and_scaled_tiles(monkeypatch):
    from distrib_la import workspace as ws
    from runtime import tiles
    pm = importlib.import_module("distrib_la.plan")

    # 1. BATCH_EIGH_BASE_TILES == 6 eliminates 2-tile double counting when local_eigh_workspace > 0.
    assert pm.BATCH_EIGH_TILES == 8
    assert pm.BATCH_EIGH_BASE_TILES == 6
    mesh = _mesh2x2()
    n, nb = 2048, 4
    item = 16
    tile_b = n * n * item
    local_ws_mock = 2 * tile_b  # 2 tiles explicit vendor workspace (like cusolverDn)
    monkeypatch.setattr(ws, "local_eigh_workspace", lambda *_a, **_k: local_ws_mock)

    placed = pm.place("eigh", mesh, nb, n, np.complex128, 16 * GIB, "cusolvermp", lambda: 1 * GIB, "first")
    face_out = -(-(nb * tile_b) // 4)
    expected_total = 6 * tile_b + face_out + local_ws_mock  # 8 tiles + face (NOT 10 tiles!)
    assert placed.program_bytes == expected_total

    native_plan = pm.Plan(
        op="eigh", requested="off", backend="native", mesh=mesh, n=n,
        in_sharding=None, batch_in_sharding=None, requested_batched_route=pm.ROUTE_BATCH_RESHARD,
    )
    assert ws.eigh_stack_bytes(native_plan, (nb, n, n), np.complex128, phase="first") == expected_total

    # When local_eigh_workspace == 0 (CPU/ROCm arena inside XLA), stays 8 tiles + face (no undercount).
    monkeypatch.setattr(ws, "local_eigh_workspace", lambda *_a, **_k: 0)
    assert ws.eigh_stack_bytes(native_plan, (nb, n, n), np.complex128, phase="first") == 8 * tile_b + face_out

    # 2. Multi-rank _gathered_admitted is capped at min(GATHERED_EIGH_BYTES, int(0.25 * room)) when room > 0.
    assert pm._gathered_admitted(mesh, (64, 64), np.complex128, 10 * GIB) is True
    assert pm._gathered_admitted(mesh, (2048, 2048), np.complex128, 50 * GIB) is False
    assert pm._gathered_admitted(mesh, (64, 64), np.complex128, 0) is False
    # Tight room (8 MiB -> 25% cap = 2 MiB): (512, 512) c128 lower = 8 MiB > 2 MiB -> False!
    assert pm._gathered_admitted(mesh, (512, 512), np.complex128, 8 * MIB) is False

    # 3. runtime.tiles preserves TILE_BYTES and exposes scaled_tile_bytes(budget).
    assert tiles.TILE_BYTES == 1 << 30
    assert tiles.scaled_tile_bytes(None) == tiles.TILE_BYTES
    assert tiles.scaled_tile_bytes(0) == tiles.TILE_BYTES
    assert tiles.scaled_tile_bytes(10 * GIB) == 512 * MIB
    assert tiles.scaled_tile_bytes(60 * GIB) == int(0.03 * 60 * GIB)
    assert tiles.scaled_tile_bytes(200 * GIB) == 4 * GIB
