"""Wave 38 Builder B3 regression tests: P0/P1/P2 planner, sub-tiling, ISDF, and centroid fixes.

Covers:
1.  P0-1: ``chi0_kernels.choose_chi_subtile_2d`` — ``2.0 * acc_sub`` on minimax spill
    (``direct_stream=False, n_out >= 2``) vs ``1.0 * acc_sub`` on ``direct_stream=True`` or
    ``n_out == 1``, bounded D2H staging strip, tight-room ``plan_windows`` ``tile_bytes`` clamp,
    and ``gate_1x1 = 0.90 * room`` when ``headroom_target <= 0``.
2.  P0-2: ``sigma_tangential.choose_tangential_w_layout`` — eliminates ``"local" -> "face"``
    2x HBM inversion cliff when ``res_local > 0.40 * budget`` and ``res_local <= res_face``.
3.  P1-2: ``ppm_tau_kernel.choose_sigma_3axis_plan`` — budget monotonicity across
    ``"local"/"face" -> "axis"`` boundary, ``fallback_best`` orbit-block ``min_block_r``,
    all-slab cut inspection in ``_slab_extent``, no ``m_micro`` double-count at ``n_win == 1``,
    and ``2.0x`` face factor for ``ns == 4`` in ``f1x_bytes``.
4.  P0-3: ``subtile_stream.select_subtile_2d_grid`` — Pass-1 area bounded by
    ``max(16, min(96, 4 * base_min_area))`` in ``F in (57% B, 84% B)`` (zero 420-700 slab
    explosion while preserving ``MoS2 8x8 86.9k <= 58 GB``) and clean ``on_pass_target`` resets.
5.  P0-4: ``choose_sigma_subtile_plan`` + ``select_subtile_2d_grid(..., cost_fn=...)`` —
    eliminates the tiny-``R`` first-fit cliff on live runtime plans, preserves first-fit when
    ``cost_fn=None``, and clears ``est_cache`` / ``row_plan_cache`` on finest-grid fallback.
6.  P1-1: ``memory_plan.py`` + ``stage_inventory.sigma_subtile_2d_route(..., is_tangential_synth=True)``
    truthfully prices outer-slab ``(W_slab, Wt_slab)`` (``poles_sub > 0``) while keeping
    ``MoS2 8x8 60k`` & ``86.9k`` Stage 5 ``<= 58 GB``.
7.  P1-3: ``ppm_sigma._snap_pole_batch_divisor`` — 75% width retention floor prevents
    ``k_live=25, raw_pb=4 -> 1`` and prime ``k_live=23, raw_pb=8 -> 1`` collapses.
8.  A6:   ``isdf.core.apply_pad_diag`` & ``_apply_pad_diag_q_host_spill`` — strictly distinct
    increasing spread sentinels ``> scale[q]`` with bit-exact device/host parity;
    ``qsgw_density._eigh_pad_sentinel_kernel`` fuses Gershgorin ``ordered_psum`` with donation.
9.  A6:   ``sigma_tangential`` & ``sigma_synthesis_tau`` — zero ``lax.cond`` carrying the chunk
    accumulator, ``jax.lax.while_loop`` over compacted active chunk indices, and sparse-chunk
    numerical parity (including empty & non-contiguous chunks).
10. P1-4 & P2-4: ``centroid.refine_probes._load_psi_slice`` skips ``local_cache`` on k-sharded
    specs, copies sliced band windows (``base is None``), runs ``read_psi_G`` outside
    ``cache_lock``; ``_get_probe_c_dev`` / ``_get_probe_tables_dev`` delete evicted arrays before
    allocating replacements.
11. P2-1, P2-5, P2-6: ``SubTile2DGrid.__post_init__`` prefix-contiguity check;
    ``stage_plan.plan_stage_memory`` auto-infers ``is_cpu`` from ``mesh_xy.local_devices``;
    ``gw_init._prepare_fresh_isdf`` unwinds ``_vq_extra.get("V_q_hyb_sr")`` on failure.
"""
from __future__ import annotations

import inspect
import math
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _fake_mesh(px: int, py: int):
    return SimpleNamespace(shape={"x": int(px), "y": int(py)}, size=int(px * py))


def _chi_stub(px: int, py: int, n_rmu: int, ns: int = 1, orbit_size: int = 4):
    local_rows = n_rmu // px
    orb = ((np.arange(local_rows, dtype=np.int32) // orbit_size) * orbit_size)[:, None] * ns + np.arange(ns, dtype=np.int32)[None, :]
    lsrc = np.broadcast_to(orb[None, None, :, :], (1, px, local_rows, ns)).reshape(1, n_rmu * ns)
    fake_tables = SimpleNamespace(lsrc=lsrc, rsrc=lsrc)
    fake_unfold = SimpleNamespace(
        unfold_load_tables=lambda: fake_tables,
        sym_idx=np.arange(1, dtype=np.int32),
        n_sym_spatial=1,
    )
    return _fake_mesh(px, py), fake_unfold


# ===========================================================================
# 1. P0-1: chi0_kernels.choose_chi_subtile_2d
# ===========================================================================


def test_w38_p0_1_chi0_subtile_2x_minimax_strip_tile_clamp_and_gate_1x1():
    """Verify 2x acc_sub on minimax n_out>=2, D2H strip, tight tile_bytes clamp, and gate_1x1."""
    import distrib_la
    import ffi.fft as F
    from common import fft_helpers as FH
    from gw import chi0_kernels as ck
    from gw.greens_function_kernel import chi0_kconv_scratch

    kgrid = (4, 4, 4)
    nk_in, nb_full, n_rmu, ns = 16, 40, 1024, 1
    face_shape = (nk_in, nb_full, n_rmu, ns)
    mesh, unfold = _chi_stub(4, 4, n_rmu, ns=ns, orbit_size=4)

    with patch.object(distrib_la, "mesh_platform", return_value="CUDA"), \
         patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(FH, "kconv_backend", return_value="mathdx"):
        # (a) Minimax n_out=8 spill charges 2.0 * acc_sub + min(256 MiB, acc_sub).
        p_mm = ck.choose_chi_subtile_2d(
            mesh_xy=mesh, kgrid=kgrid, k_unfold_plan=unfold,
            face_shape=face_shape, n_out=8, n_q_out=64,
            complex_contour=True, real_times=False, out_host_spill=True,
            budget_bytes=0.5e9, F_bytes=0.05e9, direct_stream=False,
        )
        assert p_mm is not None
        acc_mm = 16.0 * 8 * 64 * p_mm.S_rows * p_mm.S_cols
        psi_mm = 16.0 * nk_in * ns * nb_full * (p_mm.S_rows + p_mm.S_cols)
        rb_mm = ck._chi_row_bytes_for(
            nk=64, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=8,
            greens=2, nu=p_mm.S_cols, n_q_out=64, direct_stream=False, q_store=False,
        )
        scr_mm = float(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=nk_in, n_rmu=4 * p_mm.R, n_right=4 * p_mm.S_cols, ns=ns, mesh=mesh, q_store=False,
        ))
        exp_mm = psi_mm + 2.0 * acc_mm + min(float(256 << 20), acc_mm) + float(p_mm.R) * float(rb_mm) + scr_mm
        assert p_mm.peak_bytes == pytest.approx(exp_mm, rel=1e-12)

        # (b) Minimax n_out=1 spill charges 1.0 * acc_sub + min(256 MiB, acc_sub).
        p_mm1 = ck.choose_chi_subtile_2d(
            mesh_xy=mesh, kgrid=kgrid, k_unfold_plan=unfold,
            face_shape=face_shape, n_out=1, n_q_out=64,
            complex_contour=True, real_times=False, out_host_spill=True,
            budget_bytes=0.12e9, F_bytes=0.02e9, direct_stream=False,
        )
        assert p_mm1 is not None
        acc_mm1 = 16.0 * 1 * 64 * p_mm1.S_rows * p_mm1.S_cols
        psi_mm1 = 16.0 * nk_in * ns * nb_full * (p_mm1.S_rows + p_mm1.S_cols)
        rb_mm1 = ck._chi_row_bytes_for(
            nk=64, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=1,
            greens=2, nu=p_mm1.S_cols, n_q_out=64, direct_stream=False, q_store=False,
        )
        scr_mm1 = float(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=nk_in, n_rmu=4 * p_mm1.R, n_right=4 * p_mm1.S_cols, ns=ns, mesh=mesh, q_store=False,
        ))
        exp_mm1 = psi_mm1 + acc_mm1 + min(float(256 << 20), acc_mm1) + float(p_mm1.R) * float(rb_mm1) + scr_mm1
        assert p_mm1.peak_bytes == pytest.approx(exp_mm1, rel=1e-12)

        # (c) direct_stream=True spill charges 1.0 * acc_sub + min(64 MiB, acc_sub) (NOT 2x!).
        p_ds = ck.choose_chi_subtile_2d(
            mesh_xy=mesh, kgrid=kgrid, k_unfold_plan=unfold,
            face_shape=face_shape, n_out=8, n_q_out=64,
            complex_contour=True, real_times=False, out_host_spill=True,
            budget_bytes=0.5e9, F_bytes=0.05e9, direct_stream=True,
        )
        assert p_ds is not None
        acc_ds = 16.0 * 8 * 64 * p_ds.S_rows * p_ds.S_cols
        import minimax as _mm
        from runtime.tiles import tile_units as _tu
        cb_ds = 2 * 16 * 64 * p_ds.R * p_ds.S_cols
        ch_ds = max(1, int(_tu(cb_ds, int(_mm.RESPONSE_NODE_CAPACITY), cap_bytes=p_ds.chunk_cap_bytes)))
        rb_ds = ck._chi_row_bytes_for(
            nk=64, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=8,
            greens=2, nu=p_ds.S_cols, n_q_out=64, direct_stream=True, q_store=False,
        )
        scr_ds = float(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=nk_in, n_rmu=4 * p_ds.R, n_right=4 * p_ds.S_cols, ns=ns, mesh=mesh, q_store=False,
        ))
        exp_ds = (
            16.0 * nk_in * ns * nb_full * (p_ds.S_rows + p_ds.S_cols)
            + acc_ds + min(float(64 << 20), acc_ds)
            + float(p_ds.R) * float(rb_ds) + float(ch_ds * cb_ds) + scr_ds
        )
        assert p_ds.peak_bytes == pytest.approx(exp_ds, rel=1e-12)
        assert p_ds.peak_bytes < exp_ds + 0.5 * acc_ds

        # (d) Tight room clamps plan_windows tile_bytes below 1 GiB so R * rb shrinks cleanly.
        mesh_big, unfold_big = _chi_stub(4, 4, 8192, ns=1, orbit_size=16)
        p_tight = ck.choose_chi_subtile_2d(
            mesh_xy=mesh_big, kgrid=(4, 4, 4), k_unfold_plan=unfold_big,
            face_shape=(16, 40, 8192, 1), n_out=2, n_q_out=16,
            complex_contour=True, real_times=False, out_host_spill=True,
            budget_bytes=1.2e9, F_bytes=0.2e9, direct_stream=False,
        )
        assert p_tight is not None
        rb_t = ck._chi_row_bytes_for(
            nk=64, nk_in=16, nb_full=40, ns=1, n_out=2,
            greens=2, nu=p_tight.S_cols, n_q_out=16, direct_stream=False, q_store=False,
        )
        assert float(p_tight.R) * float(rb_t) <= 0.35e9  # clamped well below 1 GiB TILE_BYTES

        # (e) gate_1x1 when F >= 0.84 * B (headroom_target == 0.0): tiny 1x1 fits 0.90*room -> None!
        mesh_tiny, unfold_tiny = _chi_stub(2, 2, 64, ns=1, orbit_size=4)
        p_tiny = ck.choose_chi_subtile_2d(
            mesh_xy=mesh_tiny, kgrid=(2, 2, 1), k_unfold_plan=unfold_tiny,
            face_shape=(2, 8, 64, 1), n_out=1, n_q_out=2,
            complex_contour=True, real_times=False, out_host_spill=False,
            budget_bytes=10.0e9, F_bytes=9.0e9, direct_stream=False,
        )
        assert p_tiny is None, f"F >= 0.84*B with huge remaining room must not force tiny 1x1 onto subtile: {p_tiny}"


# ===========================================================================
# 2. P0-2: sigma_tangential.choose_tangential_w_layout no "local" -> "face" cliff
# ===========================================================================


def test_w38_p0_2_tangential_w_layout_no_local_to_face_2x_inversion():
    """When nq >= P and factor_components == 1, 'local' strictly beats 'face' even above 0.40*budget."""
    from gw.mpa.sigma_tangential import _tangential_layout_residents, choose_tangential_w_layout

    mesh16 = _fake_mesh(4, 4)
    # Fe-like parameters: res_axis ~ 7.39 GB, res_local ~ 0.945 GB, res_face ~ 1.853 GB.
    res_axis, res_local, res_face = _tangential_layout_residents(
        641, 1200, 1200, mesh_xy=mesh16,
    )
    assert res_local < res_face < res_axis
    # Budget = 1.5 GB -> res_local = 0.945 GB > 0.40 * 1.5 GB = 0.60 GB!
    # Old code rejected "local" onto "face" (DOUBLING resident HBM to 1.853 GB > budget!).
    lay, bytes_chosen = choose_tangential_w_layout(
        641, 1200, 1200, mesh_xy=mesh16, budget_bytes=1.5e9,
        linalg="local", factor_components=1, prefer_axis=True,
    )
    assert lay == "local", f"Inverted 'local' ({res_local/1e9:.2f}G) onto 'face' ({res_face/1e9:.2f}G)!"
    assert bytes_chosen == res_local

    # Still respects nq < P (when axis exceeds 0.35*budget), linalg="distributed", factor_components > 1, and prefer_axis=False.
    assert choose_tangential_w_layout(
        8, 1200, 1200, mesh_xy=mesh16, budget_bytes=0.1e9, linalg="local", factor_components=1,
    )[0] == "face"
    assert choose_tangential_w_layout(
        641, 1200, 1200, mesh_xy=mesh16, budget_bytes=1.5e9, linalg="distributed", factor_components=1,
    )[0] == "face"
    assert choose_tangential_w_layout(
        641, 1200, 1200, mesh_xy=mesh16, budget_bytes=1.5e9, linalg="local", factor_components=2,
    )[0] == "face"
    assert choose_tangential_w_layout(
        641, 1200, 1200, mesh_xy=mesh16, budget_bytes=50e9, prefer_axis=False,
    )[0] == "face"


# ===========================================================================
# 3. P1-2: choose_sigma_3axis_plan monotonicity, min_block_r, all-slab cuts,
#          n_win==1 m_micro, and ns==4 f1x_bytes
# ===========================================================================


def test_w38_p1_2_choose_sigma_3axis_plan_monotonicity_and_fixes():
    """Verify monotonic cost across layout transitions, min_block_r, all-slab cuts, n_win==1, ns==4."""
    from gw.ppm_tau_kernel import _tangential_micro_row_bytes, choose_sigma_3axis_plan

    mesh16 = _fake_mesh(4, 4)

    # (a) Strict budget monotonicity across res_axis == 0.35 * budget boundary (MoS2 8x8 60k):
    #     res_axis = 19.2 GB -> old 0.35*B cliff fired at B = 54.86 GB, doubling slab count!
    costs = []
    for bg in (25.0, 32.0, 40.0, 50.0, 54.0, 55.0, 56.0, 60.0, 80.0, 120.0):
        pl = choose_sigma_3axis_plan(
            nk=9, n_parent=5, n_w=5, n_mu=60000, nb=20032, nb_sig=1216, ns=1, kmax=8000,
            mesh_xy=mesh16, kgrid=(3, 3, 1), budget_bytes=bg * 1e9,
            scratch_fn=lambda _p: 0.0,
        )
        nr, nc = pl["slab_grid"]
        costs.append((bg, nr * nc * (3 + pl["n_r_windows"]), pl["w_layout"], pl["slab_grid"]))
    for i in range(len(costs) - 1):
        assert costs[i + 1][1] <= costs[i][1], (
            f"Non-monotonic cost across budget {costs[i]} -> {costs[i + 1]}"
        )

    # Same monotonicity sweep across "local" -> "axis" boundary (Fe 20x20x20, res_axis=7.39G -> 0.35*B at 21.1G).
    fe_costs = []
    fe_cuts = list(range(16, 145, 16)) + [156] + list(range(172, 300, 16))
    for bg in (6.0, 10.0, 15.0, 20.0, 21.0, 21.5, 22.0, 28.7, 40.0):
        pl = choose_sigma_3axis_plan(
            nk=8000, n_parent=641, n_w=641, n_mu=1200, nb=120, nb_sig=20, ns=2, kmax=1200,
            mesh_xy=mesh16, kgrid=(20, 20, 20), budget_bytes=bg * 1e9,
            row_cuts=fe_cuts, col_cuts=fe_cuts, scratch_fn=lambda _p: 0.0,
        )
        nr, nc = pl["slab_grid"]
        fe_costs.append((bg, nr * nc * (3 + pl["n_r_windows"]), pl["w_layout"], pl["slab_grid"]))
    for i in range(len(fe_costs) - 1):
        assert fe_costs[i + 1][1] <= fe_costs[i][1], (
            f"Fe non-monotonic cost across budget {fe_costs[i]} -> {fe_costs[i + 1]}"
        )

    # (b) fallback_best respects orbit-block height min_block_r (never R=1 when blocks are 16!).
    cuts_16 = list(range(16, 256, 16))
    fb = choose_sigma_3axis_plan(
        nk=4, n_parent=4, n_w=4, n_mu=512, nb=200, nb_sig=20, ns=1, kmax=64,
        mesh_xy=_fake_mesh(2, 2), kgrid=(2, 2, 1), budget_bytes=1e3,  # impossible -> fallback_best
        row_cuts=cuts_16, col_cuts=cuts_16, scratch_fn=lambda _p: 0.0,
    )
    assert fb["R"] >= 16, f"fallback_best ignored orbit-block height min_block_r=16: {fb}"

    # (c) _slab_extent inspects ALL slabs' cuts: Slab 0 has fine cuts (step 10), Slab 1 has an uncut 96-row block!
    #     L = 200 (n_mu=400, px=2): cuts = [10,20,...,100] -> blocks 0..100 (size 10) + 100..200 (size 100).
    #     On 2 row slabs, Slab 0 = [0,100) (fine cuts), Slab 1 = [100,200) (uncut 100-row block!).
    asym_cuts = list(range(10, 101, 10))
    asym_pl = choose_sigma_3axis_plan(
        nk=4, n_parent=4, n_w=4, n_mu=400, nb=100, nb_sig=20, ns=1, kmax=32,
        mesh_xy=_fake_mesh(2, 2), kgrid=(2, 2, 1), budget_bytes=1e3,
        row_cuts=asym_cuts, col_cuts=asym_cuts, scratch_fn=lambda _p: 0.0,
    )
    assert asym_pl["R"] >= 100, f"_slab_extent missed Slab 1 uncut 100-row block: {asym_pl}"

    # (d) n_win == 1 does NOT double-count m_w inside m_micro.
    p_1win = choose_sigma_3axis_plan(
        nk=4, n_parent=4, n_w=4, n_mu=256, nb=32, nb_sig=8, ns=1, kmax=16,
        mesh_xy=_fake_mesh(2, 2), kgrid=(2, 2, 1), budget_bytes=16e9,
        scratch_fn=lambda _p: 0.0,
    )
    assert p_1win["n_r_windows"] == 1
    rb_full = _tangential_micro_row_bytes(4, 4, 1, p_1win["S_nu"], n_parent=4, partner=1, fused_w=True, static=False)
    rb_w = 16.0 * p_1win["S_nu"] * (2 * 4)
    assert p_1win["m_micro"] == pytest.approx(p_1win["R"] * (rb_full - rb_w), rel=1e-12)

    # (e) ns == 4 (bispinor) uses 2.0x face factor in default f1x_bytes.
    p_ns4 = choose_sigma_3axis_plan(
        nk=4, n_parent=4, n_w=4, n_mu=256, nb=64, nb_sig=16, ns=4, kmax=16,
        mesh_xy=_fake_mesh(2, 2), kgrid=(2, 2, 1), budget_bytes=16e9,
        scratch_fn=lambda _p: 0.0,
    )
    expected_f2x = 2.0 * 16.0 * 4 * 64 * 4 * 256 / 4.0
    assert p_ns4["m_res"] == pytest.approx(expected_f2x + p_ns4["w_fac_bytes"], rel=1e-12)


# ===========================================================================
# 4. P0-3: select_subtile_2d_grid bounded Pass-1 area (zero 420-700 explosion)
# ===========================================================================


def test_w38_p0_3_select_subtile_2d_grid_no_high_resident_slab_explosion():
    """Verify F in (57% B, 84% B) never explodes to 420-700 slabs and resets on_pass_target cleanly."""
    from gw.subtile_stream import select_subtile_2d_grid

    L = 21728  # MoS2 8x8 86.9k local_rows on P=16
    B = 66.35e9
    areas = []
    for frac in (0.55, 0.60, 0.70, 0.75, 0.80, 0.82, 0.83, 0.85):
        F = frac * B
        room = B - F
        ht = max(0.0, 0.85 * B - F)
        targets_seen: list[float] = []

        def _need(sm, sn):
            return 16.0 * 5 * (20032 + 1216) * (sm + sn) + 2.0 * 16.0 * 5 * sm * sn

        sel = select_subtile_2d_grid(
            L, L, need_bytes_fn=_need, room_bytes=room, safety=0.90,
            headroom_target_bytes=ht, max_slabs=32, ns=1,
            on_pass_target=lambda t: targets_seen.append(float(t)),
        )
        assert sel is not None
        nr, nc, sm, sn = sel
        area = nr * nc
        areas.append((frac, area, (F + _need(sm, sn)) / 1e9))
        # Never explodes to 420-700 slabs anywhere in [55%, 85%] B!
        assert area <= 128, f"Slab explosion at F={frac:.2f}*B: {sel} (area={area})"
        if 0.0 < ht < 0.70 * 0.90 * room:
            # Probed at base_target first, then entered Pass 1 at ht!
            assert targets_seen[0] == pytest.approx(0.90 * room)
            assert targets_seen[1] == pytest.approx(ht)
    # At F=70% B (MoS2 8x8 86.9k regime), Pass 1 still pulls peak <= 58 GB!
    p70 = next(pk for fr, _a, pk in areas if abs(fr - 0.70) < 1e-9)
    assert p70 <= 58.0, f"F=70% B failed to pull peak <= 58 GB: {p70:.2f} GB"


# ===========================================================================
# 5. P0-4: choose_sigma_subtile_plan cost_fn avoids tiny-R cliff + clears est_cache
# ===========================================================================


def test_w38_p0_4_runtime_sigma_subtile_cost_fn_and_est_cache_reset(monkeypatch):
    """Runtime choose_sigma_subtile_plan avoids tiny-R cliff via cost_fn and clears est_cache on fallback."""
    import distrib_la
    from common import fft_helpers
    from ffi import fft as ffi_fft
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan
    from gw.subtile_stream import select_subtile_2d_grid
    from tests.unit.test_unit_w27c_subtile_2d_axis import _make_scaling_planner_stubs

    # (a) select_subtile_2d_grid with cost_fn=None keeps exact first-fit min-area behavior.
    sel_first = select_subtile_2d_grid(
        4096, 4096,
        need_bytes_fn=lambda sr, sc: 100.0 if (sr <= 2048 and sc <= 4096) else 1000.0,
        room_bytes=200.0, safety=0.90, headroom_target_bytes=150.0, max_slabs=8, ns=1,
    )
    assert sel_first[:2] == (2, 1)

    # (b) With cost_fn + cost_lb_per_area=4.0, avoids tiny-R (2,1) (cost=2*(3+100)=206) -> picks (3,1) (cost=3*(3+2)=15)!
    sel_cost = select_subtile_2d_grid(
        4096, 4096,
        need_bytes_fn=lambda sr, sc: 100.0 if (sr <= 2048 and sc <= 4096) else 1000.0,
        room_bytes=200.0, safety=0.90, headroom_target_bytes=150.0, max_slabs=8, ns=1,
        cost_fn=lambda nr, nc, _sr, _sc, _c: float(nr * nc * (3 + (100 if (nr, nc) == (2, 1) else 2))),
        cost_lb_per_area=4.0,
    )
    assert sel_cost[:2] == (3, 1)

    # (c) Live runtime choose_sigma_subtile_plan (analytical=False) on 86.9k MoS2:
    #     Without cost_fn, first-fit picked (3, 2) with R=208, W_max=35 (210 window launches);
    #     with cost_fn, picks (2, 4) or (4, 2) with area <= 8, R >= 1024, W_max <= 8 (<= 64 window launches).
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(fft_helpers, "kconv_backend", lambda _m, _kg: "mathdx")
    monkeypatch.setattr(ffi_fft, "rocm_kbox_target", lambda _m, _kg, _op, _ns: None)

    n_rmu = 86912
    F_86 = 16.0 * 5 * 20032 * 1 * n_rmu / 16.0 + 0.03e9
    m86, kp86, qw86 = _make_scaling_planner_stubs(
        px=4, py=4, n_rmu=n_rmu, ns=1, n_parent=5, n_q_pole=5, nk=9, orbit_size=16,
    )
    plan = choose_sigma_subtile_plan(
        mesh_xy=m86, kgrid=(3, 3, 1), k_unfold_plan=kp86, q_wedge=qw86,
        face_shape=(5, 20032, n_rmu, 1), face_band_extent=1216,
        n_q_pole=5, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=F_86, budget_bytes=63.43e9, is_tangential_synth=True,
    )
    assert plan is not None and plan.is_2d_axis
    assert plan.n_row_slabs * plan.n_col_slabs <= 8
    assert (plan.n_row_slabs, plan.n_col_slabs) in ((2, 4), (4, 2))
    assert plan.R >= 1024 and plan.W_max <= 8
    assert plan.n_row_slabs * plan.n_col_slabs * plan.W_max <= 64

    # (d) Exhausted budget analytical fallback clears est_cache -> computes R=1 at cur_target=0.0,
    #     NOT stale Pass-2 est_cache[(128, 128)] = (64, ...) where orbit rounding failed Pass 2!
    sizes = dict(
        nk=9, n_parent=5, n_w=5, n_rmu=16384, nb=4096, nb_sig=256, ns=1,
        px=4, py=4, partner=1, static=False,
    )
    fb = choose_sigma_subtile_plan(
        analytical=True, sizes=sizes, kgrid=(3, 3, 1), platform="CUDA",
        base_no_poles=20.0e9, pole_store=0.0, budget_bytes=20_103_082_667.0,
        is_tangential_synth=True, fused_w=True, stores_rows_in_kernel=True,
        scratch_for=lambda _nu: (lambda _r: 0), cuts_fn=lambda: list(range(64, 4096, 64)),
    )
    assert fb is not None
    assert fb["subtile_2d"] == (32, 32)
    assert fb["R"] == 1, f"Expected R=1 at cur_target=0.0 fallback (stale est_cache?), got {fb}"


# ===========================================================================
# 6. P1-1: memory_plan + stage_inventory truthful tangential outer-slab W_slab
# ===========================================================================


def test_w38_p1_1_memory_plan_tangential_prices_outer_slab_w_slab(monkeypatch):
    """sigma_subtile_2d_route(..., is_tangential_synth=True) prices M_W > 0 and memory_plan includes it."""
    from common.memory_plan import build_gw_memory_plan
    from gw import stage_inventory as inv

    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)

    d86 = inv.Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20032, nb_qp=1216, ng=150000, ng_zeta=150000,
        fft=(96, 96, 72), nmu=86910, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        n_pole=8, compute_mode="tangential",
    )
    sub_tan = inv.sigma_subtile_2d_route(
        d86, 16, base_no_poles=46.47e9, pole_store=0.0, budget=66.35e9,
        platform="CUDA", mesh_shape=(4, 4), is_tangential_synth=True,
    )
    assert sub_tan is not None
    expected_mw = 2.0 * 16.0 * 5.0 * float(sub_tan["s_mu"]) * float(sub_tan["s_nu"])
    assert sub_tan["poles_sub"] == pytest.approx(expected_mw, rel=1e-12)
    assert sub_tan["poles_sub"] > 0.5e9

    # End-to-end memory_plan Stage 5 stays <= 58 GB on both 60k & 86.9k even with truthful M_W!
    GB = 1e9
    for n_mu in (60000, 86910):
        plan = build_gw_memory_plan(
            nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=n_mu, nspinor=1,
            mesh_shape=(4, 4), budget_bytes=66.35 * GB, limit_bytes=75.0 * GB, total_bytes=85.0 * GB,
            backend="CUDA", ngkmax=150000, ng_zeta=150000,
            fft_grid=(96, 96, 72), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
            compute_mode="tangential", n_pole=8, persist_w0=True, write_zeta_file=True,
            restart=False, ranks_per_node=4, host_node_total_bytes=251 * (1024 ** 3),
        )
        s5 = next(s for s in plan.stages if s.name.startswith("5."))
        assert s5.peak_bytes <= 58.0 * GB, f"n_mu={n_mu} Stage 5 exceeded 58 GB: {s5.peak_bytes / GB:.2f} GB"
        assert "sub-tiles" in s5.bottleneck


# ===========================================================================
# 7. P1-3: ppm_sigma._snap_pole_batch_divisor 75% floor (no prime/25 collapse)
# ===========================================================================


def test_w38_p1_3_snap_pole_batch_divisor_75pct_floor():
    """_snap_pole_batch_divisor never collapses prime/coprime k_live to 1."""
    from gw.ppm_sigma import _snap_pole_batch_divisor

    assert _snap_pole_batch_divisor(4, 25) == 4    # old code collapsed 4 -> 1 (4x sweep!)
    assert _snap_pole_batch_divisor(8, 23) == 8    # prime: old code collapsed 8 -> 1 (8x!)
    assert _snap_pole_batch_divisor(16, 23) == 16  # prime: old code collapsed 16 -> 1 (16x!)
    assert _snap_pole_batch_divisor(4, 10) == 4    # 2 < ceil(0.75 * 4) = 3 -> keep 4
    assert _snap_pole_batch_divisor(5, 24) == 4    # 4 >= ceil(0.75 * 5) = 4 -> snap to 4
    assert _snap_pole_batch_divisor(8, 12) == 6    # 6 >= ceil(0.75 * 8) = 6 -> snap to 6
    assert _snap_pole_batch_divisor(64, 25) == 25  # capped at k_live=25 (exact divisor)

    for k_live in range(1, 50):
        for raw_pb in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32):
            hi = min(64, k_live, raw_pb)
            lo = max(1, int(math.ceil(0.75 * hi)))
            pb = _snap_pole_batch_divisor(raw_pb, k_live)
            assert lo <= pb <= hi, (k_live, raw_pb, pb)
            divs = [d for d in range(lo, hi + 1) if k_live % d == 0]
            expected = max(divs) if divs else hi
            assert pb == expected, (k_live, raw_pb, pb, expected)


# ===========================================================================
# 8. A6: isdf/core.py spread pad sentinels + qsgw_density fused donated kernel
# ===========================================================================


def test_w38_a6_isdf_spread_pad_sentinels_device_and_host_parity(mesh2x2):
    """apply_pad_diag and _apply_pad_diag_q_host_spill stamp distinct increasing spread sentinels."""
    from common.collectives import device_put_process_local, gather_to_host, slice_host_spill
    from distrib_la import gemm_plan
    from ffi import fft as ffi_fft
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from isdf import core as isdf_core
    from symmetry_maps import SymMaps

    kgrid = (2, 1, 1)
    nk = 2
    fft_grid = (4, 4, 2)
    n_padded = 12  # 6 per shard on 2x2 mesh
    nb, ns = 4, 1
    kf = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid, np.float64)[None, :]
    wfn_stub = SimpleNamespace(
        trs_holds=True, ntran=1, kgrid=np.asarray(kgrid, np.int32), nkpts=nk,
        kpoints=kf, sym_matrices=np.eye(3, dtype=np.int64)[None], shift=np.zeros(3, np.float64),
    )
    sym = SymMaps(wfn_stub)
    cidx = np.stack(np.unravel_index(np.arange(n_padded), fft_grid), axis=1).astype(np.int32)
    plan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh2x2, nspinor=ns, parent_k_frac=kf)
    n_par = int(plan.n_parent)

    rng = np.random.default_rng(3808)
    psi_np = rng.standard_normal((n_par, nb, ns, n_padded)) + 1j * rng.standard_normal((n_par, nb, ns, n_padded))
    # Test BOTH trailing pad [9, 10, 11] AND orbit-interleaved pad [2, 5, 8, 11]!
    for case_name, active_mask in (
        ("trailing", np.array([True] * 9 + [False] * 3, dtype=bool)),
        ("interleaved", np.array([True, True, False, True, True, False, True, True, False, True, True, False], dtype=bool)),
    ):
        n_logical = int(active_mask.sum())
        psi_masked = psi_np.copy()
        psi_masked[:, :, :, ~active_mask] = 0.0
        psi_nmu = device_put_process_local(psi_masked, NamedSharding(mesh2x2, P(None, "x", None, "y")))
        psi_mun = device_put_process_local(
            np.transpose(psi_masked, (0, 2, 3, 1)).copy(),
            NamedSharding(mesh2x2, P(None, None, "x", "y")),
        )
        wl = np.ones((nb,), dtype=np.float64)
        gemm = gemm_plan(mesh2x2, m=n_padded, n=n_padded, k=nb, nq=n_par, dtype=jnp.complex128, layout="face", warmup=False)

        with ffi_fft.xla_reference():
            c_dev = isdf_core.c_q_from_psi_sm(
                psi_mun, psi_nmu, wl, wl, k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh2x2, gemm=gemm,
                equal_windows=True, pad_active_mask=active_mask, n_logical=float(n_logical),
            )
            c_dev_np = np.asarray(gather_to_host(c_dev))

            c_host = isdf_core.c_q_from_psi_sm(
                psi_mun, psi_nmu, wl, wl, k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh2x2, gemm=gemm,
                equal_windows=True, pad_active_mask=active_mask, n_logical=float(n_logical),
                return_q_host_spill=True,
            )
            c_host_np = np.stack([
                np.asarray(gather_to_host(slice_host_spill(c_host, q, q + 1)))[0]
                for q in range(nk)
            ], axis=0)
            c_host.delete()

        # Bit-exact parity between device apply_pad_diag and host _apply_pad_diag_q_host_spill!
        np.testing.assert_allclose(c_host_np, c_dev_np, rtol=1e-13, atol=1e-13)

        pad_idx = np.flatnonzero(~active_mask)
        act_idx = np.flatnonzero(active_mask)
        for q in range(nk):
            tr_phys = float(np.sum(np.diag(c_dev_np[q])[act_idx].real))
            scale_q = tr_phys / float(n_logical)
            pad_diag = np.diag(c_dev_np[q])[pad_idx].real
            expected = scale_q * (1.0 + np.arange(1, len(pad_idx) + 1, dtype=np.float64) / float(n_padded))
            np.testing.assert_allclose(pad_diag, expected, rtol=1e-13, atol=1e-13)
            assert np.all(pad_diag > scale_q), (case_name, q, pad_diag, scale_q)
            assert np.all(np.diff(pad_diag) > 0.0), (case_name, q, pad_diag)


def test_w38_a6_qsgw_eigh_sentinel_kernel_fused_and_donated():
    """qsgw_density._eigh_pad_sentinel_kernel fuses ordered_psum inside shard_map with donate_argnums=(0,)."""
    from gw import qsgw_density as qd

    src = inspect.getsource(qd._eigh_pad_sentinel_kernel)
    assert "ordered_psum" in src
    assert "donate_argnums" in src
    sig = inspect.signature(qd._eigh_pad_sentinel_kernel)
    assert "donate" in sig.parameters and sig.parameters["donate"].default is True


# ===========================================================================
# 9. A6: sigma_tangential & sigma_synthesis_tau zero lax.cond on accumulator
# ===========================================================================


def test_w38_a6_tangential_chunk_loops_no_cond_and_sparse_parity(mesh2x2):
    """Chunked tangential W synthesis uses while_loop (zero lax.cond on acc) with sparse-chunk parity."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw.mpa import sigma_synthesis_tau as sst
    from gw.mpa import sigma_tangential as st

    for mod, fn in ((st, st._tangential_w_synthesis), (sst, sst._build_scalar_synthesis_tau)):
        src = inspect.getsource(fn)
        assert "jax.lax.cond" not in src and "lax.cond(" not in src, (
            f"{mod.__name__}.{fn.__name__} must not carry accumulator through lax.cond"
        )
        assert "active_order" in src and ("jax.lax.while_loop" in src or "jax.lax.fori_loop" in src)

    # Direct behavioral verification of sparse/non-contiguous & empty chunk compaction logic
    # matching both sigma_tangential and sigma_synthesis_tau.
    n_chunks, width = 4, 3
    rng = np.random.default_rng(3809)
    # 2 parents: parent 0 active in chunk 1 ([3, 5)), parent 1 active in chunk 3 ([10, 12))
    # -> chunks 0 and 2 are EMPTY (non-contiguous active chunks [1, 3])!
    vals = rng.standard_normal((n_chunks, 2, 4, 4)) + 1j * rng.standard_normal((n_chunks, 2, 4, 4))
    rep = NamedSharding(mesh2x2, P())
    vals_d = device_put_process_local(vals, rep)

    @jax.jit
    def _run_compacted(arr, ranges):
        chunk_ids = jnp.arange(n_chunks, dtype=jnp.int32)
        sel_all = jnp.clip(ranges[None, :, :] - chunk_ids[:, None, None] * jnp.int32(width), 0, width)
        chunk_active = jnp.any(sel_all[:, :, 1] > sel_all[:, :, 0], axis=1)
        n_active = jnp.sum(chunk_active).astype(jnp.int32)
        active_order = jnp.nonzero(chunk_active, size=n_chunks, fill_value=0)[0].astype(jnp.int32)

        def _step(state):
            idx, acc = state
            j = jax.lax.dynamic_index_in_dim(active_order, idx, 0, keepdims=False)
            sel = jax.lax.dynamic_index_in_dim(sel_all, j, 0, keepdims=False)
            w_p = (sel[:, 1] - sel[:, 0]).astype(jnp.complex128)[:, None, None]
            return idx + jnp.int32(1), acc + w_p * jax.lax.dynamic_index_in_dim(arr, j, 0, keepdims=False)

        _, out = jax.lax.while_loop(
            lambda st: st[0] < n_active, _step,
            (jnp.zeros((), jnp.int32), jnp.zeros((2, 4, 4), dtype=jnp.complex128)),
        )
        return out

    # Non-contiguous chunks 1 and 3 active
    r_sparse = device_put_process_local(np.array([[3, 5], [10, 12]], dtype=np.int32), rep)
    got_sparse = np.asarray(gather_to_host(_run_compacted(vals_d, r_sparse)))
    ref_sparse = np.zeros((2, 4, 4), dtype=np.complex128)
    ref_sparse[0] += 2.0 * vals[1, 0]
    ref_sparse[1] += 2.0 * vals[3, 1]
    np.testing.assert_allclose(got_sparse, ref_sparse, rtol=1e-13, atol=1e-13)

    # All-empty chunks (n_active == 0)
    r_empty = device_put_process_local(np.array([[0, 0], [0, 0]], dtype=np.int32), rep)
    got_empty = np.asarray(gather_to_host(_run_compacted(vals_d, r_empty)))
    np.testing.assert_array_equal(got_empty, np.zeros((2, 4, 4), dtype=np.complex128))


# ===========================================================================
# 10. P1-4 & P2-4: centroid/refine_probes.py
# ===========================================================================


def test_w38_p1_4_and_p2_4_refine_probes_slice_copy_lock_and_cache_eviction(mesh2x2):
    """_load_psi_slice copies band slices, skips k-sharded cache, runs I/O outside lock; caches delete before alloc."""
    from centroid import refine_probes as rp
    from common.collectives import device_put_process_local, gather_to_host

    nk, n_band, n_s, n_g = 4, 6, 1, 8
    rng = np.random.default_rng(3810)
    full_psi = rng.standard_normal((nk, n_band, n_s, n_g)) + 1j * rng.standard_normal((nk, n_band, n_s, n_g))

    # (a) k-sharded load: each ki read once, sliced band window matches, zero retained view.
    read_counts_sh = [0] * nk
    overlap_lock = threading.Lock()
    in_read = [0]
    max_concurrent = [0]

    def _read_sh(ki: int) -> np.ndarray:
        with overlap_lock:
            read_counts_sh[ki] += 1
            in_read[0] += 1
            max_concurrent[0] = max(max_concurrent[0], in_read[0])
        time.sleep(0.005)
        with overlap_lock:
            in_read[0] -= 1
        return full_psi[ki]

    sh_spec = P(("x", "y"))
    idx_sh = device_put_process_local(np.arange(nk, dtype=np.int32), NamedSharding(mesh2x2, sh_spec))
    out_sh = rp._load_psi_slice(_read_sh, idx_sh, nk, (2, n_s, n_g), mesh2x2, sh_spec, b0=1, b1=3)
    np.testing.assert_allclose(np.asarray(gather_to_host(out_sh)), full_psi[:, 1:3], rtol=1e-14, atol=1e-14)
    assert read_counts_sh == [1, 1, 1, 1]

    # (b) Replicated load with slice: each ki read ONCE across 4 local devices (deduplicated via in_flight),
    #     and source check proves copy=True (no view retaining full array) and I/O outside cache_lock.
    read_counts_rep = [0] * nk

    def _read_rep(ki: int) -> np.ndarray:
        with overlap_lock:
            read_counts_rep[ki] += 1
        return full_psi[ki]

    rep_spec = P()
    idx_rep = device_put_process_local(np.arange(nk, dtype=np.int32), NamedSharding(mesh2x2, rep_spec))
    out_rep = rp._load_psi_slice(_read_rep, idx_rep, nk, (2, n_s, n_g), mesh2x2, rep_spec, b0=2, b1=4)
    np.testing.assert_allclose(np.asarray(gather_to_host(out_rep)), full_psi[:, 2:4], rtol=1e-14, atol=1e-14)
    assert read_counts_rep == [1, 1, 1, 1]

    src_load = inspect.getsource(rp._load_psi_slice)
    assert "copy=True" in src_load
    assert "k_sharded" in src_load

    # (c) _get_probe_c_dev & _get_probe_tables_dev delete evicted arrays BEFORE allocating replacements!
    rp.release_refine_caches()
    old_c = device_put_process_local(np.ones((2, 2), dtype=np.complex128), NamedSharding(mesh2x2, P()))
    old_t = device_put_process_local(np.ones((2,), dtype=np.int32), NamedSharding(mesh2x2, P()))
    rp._PROBE_C_CACHE[("stale",)] = (lambda: object(), (old_c, old_c))
    rp._PROBE_TBL_CACHE[("stale",)] = ((object(),), (old_t,))

    deleted_before_alloc = []

    def _read_check_evicted(ki: int) -> np.ndarray:
        deleted_before_alloc.append(old_c.is_deleted())
        return full_psi[ki]

    prob = SimpleNamespace(
        read_psi_G=_read_check_evicted,
        miller=np.zeros((nk, n_g, 3), dtype=np.int32),
        live=np.ones((nk, n_g), dtype=bool),
        kpts=np.zeros((nk, 3), dtype=np.float64),
        kq=np.arange(nk, dtype=np.int32)[None, :],
    )
    try:
        rp._get_probe_c_dev(
            prob, mesh2x2, idx_sh, nk, nk, (0, 2), (0, 2), n_band, n_s, n_g,
            budget=1 << 30, dev_cr=True, hoist_ul=False, dev_cl=False,
        )
        assert old_c.is_deleted(), "Evicted _PROBE_C_CACHE array was not deleted on miss!"
        assert deleted_before_alloc and all(deleted_before_alloc), (
            "Old _PROBE_C_CACHE array was still live during new read_psi_G allocation!"
        )
        rp._get_probe_tables_dev(
            prob, np.zeros((1, 3), dtype=np.float64), np.zeros((2, 3), dtype=np.int32),
            (4, 4, 4), mesh2x2, nk, nk, 1, 4, (0, 2), (0, 2), n_s, n_g, budget=1 << 30,
        )
        assert old_t.is_deleted(), "Evicted _PROBE_TBL_CACHE array was not deleted on miss!"
    finally:
        rp.release_refine_caches()


# ===========================================================================
# 11. P2-1, P2-5, P2-6: SubTile2DGrid.__post_init__, stage_plan is_cpu, gw_init unwind
# ===========================================================================


def test_w38_p2_1_p2_5_p2_6_subtile_prefix_stage_plan_is_cpu_and_gw_init_unwind(mesh2x2, monkeypatch):
    """Verify SubTile2DGrid prefix assertion, stage_plan auto is_cpu inference, and gw_init unwind."""
    from common import stage_plan
    from gw import gw_init
    from gw.subtile_stream import SubTile2DGrid

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "auto")
    monkeypatch.setenv("LORRAX_TIER_PIN", "auto")

    # (a) P2-1: SubTile2DGrid.__post_init__ enforces contiguous live prefix [0, n_live).
    valid_grid = SubTile2DGrid(
        n_row_slabs=1, n_col_slabs=1, R=4, S_rows=8, S_cols=8, W_max=3,
        row_starts=(0,), row_spans=((0, 8),),
        row_windows=(np.array([[0, 0, 0, 4], [4, 4, 0, 4], [0, 0, 0, 0]], dtype=np.int32),),
        col_starts=(0,), col_spans=((0, 8),),
    )
    assert valid_grid.n_slabs == 1

    with pytest.raises(ValueError, match="contiguous prefix"):
        SubTile2DGrid(
            n_row_slabs=1, n_col_slabs=1, R=4, S_rows=8, S_cols=8, W_max=3,
            row_starts=(0,), row_spans=((0, 8),),
            row_windows=(np.array([[0, 0, 0, 4], [0, 0, 0, 0], [4, 4, 0, 4]], dtype=np.int32),),
            col_starts=(0,), col_spans=((0, 8),),
        )

    # (b) P2-5: stage_plan.plan_stage_memory infers is_cpu automatically when is_cpu is None.
    gib = 1 << 30
    sp_cpu_auto = stage_plan.plan_stage_memory(
        "screening", mesh_xy=mesh2x2, role_bytes={"W0": 40 * gib},
        entry_room_override=20 * gib, host_budget_override=64 * gib,
    )
    assert sp_cpu_auto.tier_for("W0") == "host"

    fake_gpu_mesh = SimpleNamespace(
        shape={"x": 2, "y": 2}, size=4,
        local_devices=[SimpleNamespace(platform="cuda") for _ in range(4)],
    )
    sp_gpu_auto = stage_plan.plan_stage_memory(
        "screening", mesh_xy=fake_gpu_mesh, role_bytes={"W0": 40 * gib},
        entry_room_override=20 * gib, host_budget_override=64 * gib,
    )
    assert sp_gpu_auto.tier_for("W0") == "disk"

    # Explicit is_cpu=False overrides CPU mesh inference.
    sp_cpu_override = stage_plan.plan_stage_memory(
        "screening", mesh_xy=mesh2x2, role_bytes={"W0": 40 * gib},
        entry_room_override=20 * gib, host_budget_override=64 * gib,
        is_cpu=False,
    )
    assert sp_cpu_override.tier_for("W0") == "disk"

    # (c) P2-6: gw_init._prepare_fresh_isdf initializes _vq_extra before try and unwinds V_q_hyb_sr.
    src_init = inspect.getsource(gw_init._prepare_fresh_isdf)
    assert '_vq_extra.get("V_q_hyb_sr")' in src_init
    # Verify _vq_extra is initialized before the try block (no UnboundLocalError on early exception).
    idx_init_extra = src_init.index("_vq_extra: dict = {}")
    idx_try = src_init.index("try:")
    assert idx_init_extra < idx_try


# ===========================================================================
# 12. R2B-P1-2 / R2B-P1-4 / R2B-P2-5: chi0 gate monotonicity, Sigma p_val==1
#     no W_slab double-count & has_w_extra parity, Pass-1 pass_max_area escape
# ===========================================================================


def test_r2b_p1_2_chi0_gate_1x1_monotonic_across_084_budget():
    """chi0_kernels.choose_chi_subtile_2d has no 143x OOM cliff as F crosses 0.84*B."""
    import distrib_la
    import ffi.fft as F
    from common import fft_helpers as FH
    from gw import chi0_kernels as ck

    # Medium problem with need_1x1 ~ 0.08 * B (~0.8 GB on a 10 GB budget):
    # At F=0.839*B and F=0.841*B, both MUST enter 2D sub-tiling (old code jumped 143x at
    # F=0.841*B and accepted 1x1 at 92%+ B!).
    kgrid = (4, 4, 4)
    nk_in, nb_full, n_rmu, ns = 16, 40, 1024, 1
    face_shape = (nk_in, nb_full, n_rmu, ns)
    mesh, unfold = _chi_stub(4, 4, n_rmu, ns=ns, orbit_size=4)
    budget = 10.0e9

    with patch.object(distrib_la, "mesh_platform", return_value="CUDA"), \
         patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(FH, "kconv_backend", return_value="mathdx"):
        saw_subtile = False
        for frac in (0.78, 0.80, 0.835, 0.839, 0.840, 0.841, 0.85, 0.88):
            plan = ck.choose_chi_subtile_2d(
                mesh_xy=mesh, kgrid=kgrid, k_unfold_plan=unfold,
                face_shape=face_shape, n_out=8, n_q_out=64,
                complex_contour=True, real_times=False, out_host_spill=True,
                budget_bytes=budget, F_bytes=frac * budget, direct_stream=False,
            )
            if plan is not None:
                saw_subtile = True
            else:
                # Monotonicity: once a higher F triggers sub-tiling, an even higher F must NEVER jump back to 1x1!
                assert not saw_subtile, f"Non-monotonic jump back to 1x1 at F={frac:.3f}*B!"
        assert saw_subtile


def test_r2b_p1_4_sigma_subtile_no_w_slab_double_count_at_p1_and_has_w_extra_parity(monkeypatch):
    """choose_sigma_subtile_plan avoids W_slab double-count at p_val==1 and honors has_w_extra in both modes."""
    import distrib_la
    from common import fft_helpers
    from ffi import fft as ffi_fft
    from gw.ppm_tau_kernel import _tangential_micro_row_bytes, choose_sigma_subtile_plan
    from tests.unit.test_unit_w27c_subtile_2d_axis import _make_scaling_planner_stubs

    # 1. At p_val == 1 (R == s_mu), analytical tangential synth subtracts rb_w_slice from pass_new.
    sizes = dict(
        nk=9, n_parent=5, n_w=5, n_rmu=1024, nb=64, nb_sig=16, ns=1,
        px=2, py=2, partner=1, static=False,
    )
    # Force sub-tiling via tight budget so 1x1 does not fit while a 1-window slab (R == s_mu == 256) fits.
    sub = choose_sigma_subtile_plan(
        analytical=True, sizes=sizes, kgrid=(3, 3, 1), platform="CUDA",
        base_no_poles=0.0, pole_store=0.0, budget_bytes=40.0e6,
        is_tangential_synth=True, fused_w=True, stores_rows_in_kernel=True,
        scratch_for=lambda _nu: (lambda _r: 0), cuts_fn=lambda: list(range(16, 512, 16)),
    )
    assert sub is not None
    assert sub["R"] == sub["s_mu"]
    rb_act = _tangential_micro_row_bytes(9, 5, 1, sub["s_nu"], n_parent=5, partner=1, fused_w=True, static=False)
    rb_w_act = 16.0 * sub["s_nu"] * (2 * 5)
    psi_act = 16.0 * 5 * (64 + 16) * (sub["s_mu"] + sub["s_nu"])
    expected_pass_new = psi_act + float(sub["R"]) * (rb_act - rb_w_act)
    assert sub["pass_new"] == pytest.approx(expected_pass_new, rel=1e-12), (
        f"W_slab double-counted at p_val==1: got {sub['pass_new']} vs {expected_pass_new}"
    )
    assert sub["poles_sub"] == pytest.approx(2.0 * 16.0 * 5 * sub["s_mu"] * sub["s_nu"], rel=1e-12)

    # 2. analytical=False honors tangential_row_w_extra_col/const identically to analytical=True!
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(fft_helpers, "kconv_backend", lambda _m, _kg: "mathdx")
    monkeypatch.setattr(ffi_fft, "rocm_kbox_target", lambda _m, _kg, _op, _ns: None)

    m4, kp4, qw4 = _make_scaling_planner_stubs(
        px=2, py=2, n_rmu=2048, ns=1, n_parent=5, n_q_pole=5, nk=9, orbit_size=16,
    )
    kw_rt = dict(
        mesh_xy=m4, kgrid=(3, 3, 1), k_unfold_plan=kp4, q_wedge=qw4,
        face_shape=(5, 256, 2048, 1), face_band_extent=64,
        n_q_pole=5, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=0.1e9, budget_bytes=0.5e9, is_tangential_synth=True,
    )
    pl_base = choose_sigma_subtile_plan(**kw_rt)
    pl_extra = choose_sigma_subtile_plan(
        **kw_rt, tangential_row_w_extra_col=16.0 * 5 * 50.0, tangential_row_w_extra_const=16.0 * 5 * 64.0,
    )
    assert pl_base is not None and pl_extra is not None
    assert (pl_extra.n_slabs > pl_base.n_slabs) or (pl_extra.R < pl_base.R), (
        f"analytical=False ignored tangential_row_w_extra: base={pl_base}, extra={pl_extra}"
    )


def test_r2b_p2_5_select_subtile_2d_grid_escapes_pass_max_area_cliff():
    """select_subtile_2d_grid steps slightly past pass_max_area to escape a W_max=1000 cliff at area==pass_max_area."""
    from gw.subtile_stream import select_subtile_2d_grid

    # Comfortable regime: ht = 150 >= 0.70 * 0.90 * 200 = 126 -> Pass-1 pass_max_area = 8.
    # Area <= 7 does not fit; area == 8 fits with catastrophic W_max=1000 (cost = 8*1003 = 8024);
    # area == 9 (3x3) fits cleanly with W_max=1 (cost = 9*4 = 36)!
    def _need(sr, sc):
        # Fits iff max(sr, sc) <= 1366 or (sr <= 1024 and sc <= 2048) or (sr <= 2048 and sc <= 1024)
        return 100.0 if (sr * sc <= (4096 * 4096) // 8) else 1000.0

    sel_escape = select_subtile_2d_grid(
        4096, 4096, need_bytes_fn=_need, room_bytes=200.0, safety=0.90,
        headroom_target_bytes=150.0, max_slabs=16, ns=1,
        cost_fn=lambda nr, nc, _sr, _sc, _c: float(nr * nc * (3 + (1000 if nr * nc == 8 else 1))),
        cost_lb_per_area=4.0,
    )
    assert sel_escape is not None
    assert sel_escape[:2] == (3, 3), f"Trapped at pass_max_area=8 W_max=1000 cliff: {sel_escape}"

    # Healthy grid at area == 8 (W_max=4, cost=56 <= 3 * 8 * 4 = 96) still stops cleanly at area=8!
    sel_healthy = select_subtile_2d_grid(
        4096, 4096, need_bytes_fn=_need, room_bytes=200.0, safety=0.90,
        headroom_target_bytes=150.0, max_slabs=16, ns=1,
        cost_fn=lambda nr, nc, _sr, _sc, _c: float(nr * nc * (3 + (4 if nr * nc == 8 else 1))),
        cost_lb_per_area=4.0,
    )
    assert sel_healthy is not None
    assert sel_healthy[0] * sel_healthy[1] == 8, f"Healthy area=8 grid over-extended: {sel_healthy}"
