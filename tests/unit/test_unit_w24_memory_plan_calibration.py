"""Wave 24D GPU & CPU MEMORY PLAN and stage_inventory calibration tests:
- Live Wave 23 16-GPU 8x8 MoS2 anchor (45,120 sites, 5,057 bands, L=1,216).
- 80 Ry 20k-band 8x8 MoS2 on 16xA100-80GB at BOTH 60k (L=960) and 73k (L=1,216)
  (TRS and broken-TRS K-slab host poles), verifying min_square_p == 16 and zero phantom F inflation.
- Perlmutter Milan CPU (P=36, 104 GB/rank) 20k/73k verifying CPU RAM accounting,
  CPU ZStore inclusion, zero GPU/card labels, and <= 92 column formatting.
"""
from __future__ import annotations

import runtime  # noqa: F401


def test_w24d_live_wave23_anchor_and_20k_80ry_p16_feasibility():
    from common import memory_plan as mp
    from common.report_blocks import WIDTH

    # 1. Wave 23 live 16-GPU anchor: measured ISDF=38.82 GB, W=44.55 GB, Sigma=35.16 GB.
    anchor = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=5057, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.36e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=151000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(128, 128, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    by = {s.name: s for s in anchor.stages}
    assert 34e9 <= by["2. ISDF zeta & V(q)"].peak_bytes <= 42e9
    assert 32e9 <= by["4. Self-energy Sigma"].peak_bytes <= 38e9

    # 2. 80 Ry 20k-band 60k (L=960) on 16xA100-80GB (63.4 GB budget): fits P=16!
    p60 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=960, nb_chi=20032, n_mu=59648, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert p60.min_square_p == 16
    assert p60.peak_bytes <= 63.4e9
    by60 = {s.name: s for s in p60.stages}
    assert by60["4. Self-energy Sigma"].peak_bytes < 45e9
    assert "host" in by60["3. Screening chi0 & W"].bottleneck

    # 3. 80 Ry 20k-band 73k (L=1216 higher protected window) on 16xA100-80GB: fits P=16!
    p73 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=73216, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert p73.min_square_p == 16
    assert p73.peak_bytes <= 63.4e9
    by73 = {s.name: s for s in p73.stages}
    assert by73["4. Self-energy Sigma"].peak_bytes < 62e9
    assert by73["3. Screening chi0 & W"].peak_bytes < 50e9
    for verbose in (False, True):
        lines = mp.memory_plan_lines(p73, verbose=verbose)
        assert all(len(ln) <= WIDTH for ln in lines)

    # 4. Broken-TRS 73k on 16xA100-80GB: auto K-slab host poles keeps Sigma < 63.4 GB!
    p73_notrs = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=73216, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=False,
        persist_w0=True, write_zeta_file=False,
    )
    assert p73_notrs.min_square_p == 16
    assert p73_notrs.peak_bytes <= 63.4e9
    by73_nt = {s.name: s for s in p73_notrs.stages}
    assert "slab host poles" in by73_nt["4. Self-energy Sigma"].bottleneck


def test_w24d_cpu_memory_plan_labels_and_unified_ram():
    from common import memory_plan as mp
    from common.report_blocks import WIDTH

    plan_cpu = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=73216, nspinor=1,
        mesh_shape=(6, 6), budget_bytes=104e9, limit_bytes=128e9, total_bytes=128e9,
        linalg="distributed", backend="CPU", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert plan_cpu.host_peak_bytes is None
    assert plan_cpu.peak_bytes <= 104e9
    lines = mp.memory_plan_lines(plan_cpu, verbose=True)
    text = "\n".join(lines)
    assert all(len(ln) <= WIDTH for ln in lines)
    assert "minimum ranks" in text
    assert "minimum GPUs" not in text
    assert "card " not in text
    assert "host peak est." not in text

    # Over-budget CPU plan warning must say "ranks", never "GPUs".
    plan_small_cpu = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=73216, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=104e9, limit_bytes=128e9, total_bytes=128e9,
        linalg="distributed", backend="CPU", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    warn = mp.memory_plan_warning(plan_small_cpu)
    assert warn is not None
    assert "ranks" in (warn.fix or "")
    assert "GPU" not in (warn.fix or "")


def test_w24e_audit3_memory_plan_and_stage_inventory_parity():
    """Aud3 #6-#11, #13-#14: broken-TRS 3.5*QM, CPU device_passes, Tier 1/2 lu_ws, ROCm scratch."""
    from common import memory_plan as mp
    from gw.stage_inventory import Deck, stage_prices

    # Aud3 #6 & #9: broken-TRS 3.5*QM matches between memory_plan and stage_inventory (and no +3.6 GB ctx1 bias).
    d_btrs = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20000, nb_qp=1216, ng=200000,
        fft=(160, 160, 128), nmu=59648, kgrid=(3, 3, 1), trs=False, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    inv_btrs = stage_prices(d_btrs, 16, mesh_shape=(4, 4), platform="CUDA", budget=63.4e9)
    plan_btrs = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20000, n_mu=59648, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=73.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=False,
        persist_w0=True, write_zeta_file=False,
    )
    sig_inv_b = min(p.bytes() for _, p in inv_btrs["Sigma tau sweep"])
    plan_sig = next(s for s in plan_btrs.stages if s.name == "4. Self-energy Sigma")
    assert abs(sig_inv_b - plan_sig.peak_bytes) / 1e9 < 1.0
    # stage_prices prices pre-ctx1 (local_budget = 66.35 GB, contexts = ctx1+ctx2 = 5.6 GB),
    # while build_gw_memory_plan(linalg="distributed") uses post-ctx1 budget (63.4 GB, ctx2 = 2.0 GB).
    # Their W numbers must match to the exact byte after accounting for ctx1 = 3.6 GB!
    w_inv_b = next(p.bytes() for name, p in inv_btrs["W"] if "dist" in name)
    plan_w = next(s for s in plan_btrs.stages if s.name == "3. Screening chi0 & W")
    assert abs((w_inv_b - 3.6e9) - plan_w.peak_bytes) < 1.0

    # Aud3 #7 & #14: CPU device_passes accounts for psi_dev > 0 and prints "node share".
    plan_cpu = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20000, n_mu=73216, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=45.0e9, limit_bytes=55.0e9, total_bytes=55.0e9,
        linalg="distributed", backend="CPU", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    txt_cpu = "\n".join(mp.memory_plan_lines(plan_cpu, verbose=True))
    assert "node share" in txt_cpu and "pool " not in txt_cpu
    isdf_cpu = next(s for s in plan_cpu.stages if s.name == "2. ISDF zeta & V(q)")
    assert "host" not in isdf_cpu.bottleneck.lower()

    # Aud3 #8: Tier-0 lu_ws failure must NOT preempt host-staged distributed Dyson.
    plan_t12 = mp.build_gw_memory_plan(
        nk=16, n_parent=16, nq_irr=16, nb_sigma=256, nb_chi=4000, n_mu=32000, nspinor=1,
        mesh_shape=(2, 4), budget_bytes=63.4e9, limit_bytes=73.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=120000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(64, 64, 48), kgrid=(4, 4, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    w_t12 = next(s for s in plan_t12.stages if s.name == "3. Screening chi0 & W")
    assert "host" in w_t12.bottleneck.lower() and "local-batch" not in w_t12.bottleneck.lower()
    assert w_t12.peak_bytes < 63.4e9

    # Aud3 #11: ROCm / CPU Sigma must not include CUDA cuFFTDx scratch.
    d_bigk = Deck(
        nk=3072, n_parent=512, nq=512, ns=1, nb=200, nb_qp=40, ng=10000,
        fft=(32, 32, 32), nmu=4096, kgrid=(16, 16, 12), trs=True, sys_dim=3,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    inv_rocm = stage_prices(d_bigk, 4, mesh_shape=(2, 2), platform="ROCM")
    inv_cpu = stage_prices(d_bigk, 4, mesh_shape=(2, 2), platform="CPU")
    assert min(p.bytes() for _, p in inv_rocm["Sigma tau sweep"]) == min(
        p.bytes() for _, p in inv_cpu["Sigma tau sweep"])


def test_w24h_1q_gtile_b_host_staged_promotion_and_host_peak():
    """Wave 24H: Tier-1 fast-path invariance (n4_res & 8x8 45k), B_host promotion
    (n4_tight & 8x8 73k), 1-q g_tile sizing (_b_bh 4/px term), n_pc=1 streaming,
    and host peak accounting (b_host_bytes + PsiG + QM during charge_factor)."""
    from types import SimpleNamespace
    from common import memory_plan as mp
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.stage_inventory import Deck, host_bytes, vq_1q_route

    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)

    # 1. Comfortable Tier-1 resident decks stay 100% legacy (b_host_staged=False, legacy g_tile).
    meta_45k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=45120, n_rmu_padded=45120, fft_grid=(128, 128, 128))
    f_45k = 2.0 * 16.0 * 5 * 5072 * 1 * 45120 / 16.0
    for bgb in (63.4, 66.4):
        p_res = plan_zeta_route_g(
            meta=meta_45k, mesh_xy=mesh16, n_q_selected=5, ngkmax=151000,
            psi_ngkmax=151000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
            budget_gb=bgb, psi_face_bytes=f_45k, n_parent=5, orbit_width=4,
            factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
        )
        assert p_res.source == "resident"
        assert p_res.b_host_staged is False
        assert p_res.b_host_bytes == 0.0
        assert p_res.g_tile == 1968  # exact legacy g_tile
        assert "C factor" in p_res.breakdown

    # 2. n4_tight (tight budget where vq_will_1q triggers): promotes cleanly to b_host_staged=True
    #    on resident ψ(G) with wider balanced 1-q g_tile.
    p_tight = plan_zeta_route_g(
        meta=meta_45k, mesh_xy=mesh16, n_q_selected=5, ngkmax=151000,
        psi_ngkmax=151000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
        budget_gb=22.0, psi_face_bytes=f_45k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_tight.source == "resident"
    assert p_tight.b_host_staged is True
    assert p_tight.b_host_bytes > 10e9
    assert "C factor" not in p_tight.breakdown
    assert p_tight.g_tile > 1968  # 1-q g_tile widens dramatically over legacy!

    # 3. 8x8 73k (20k bands, P=16, 63.4 GB): B_host frees 26.8 GB HBM so ψ(G) promotes
    #    from Tier-2 'host' to Tier-1 'resident', 1-q g_tile widens ~5x (1216 -> 6064),
    #    and host peak accounts for PsiG + QM (~46.8 GB) during charge_factor.
    meta_73k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=73216, n_rmu_padded=73216, fft_grid=(160, 160, 128))
    f_73k = 2.0 * 16.0 * 5 * 20032 * 1 * 73216 / 16.0
    p_73k = plan_zeta_route_g(
        meta=meta_73k, mesh_xy=mesh16, n_q_selected=5, ngkmax=200000,
        psi_ngkmax=200000, fit_nb=20032, fit_nb_left=1216, n_col=2500, n_s=110,
        budget_gb=63.4, psi_face_bytes=f_73k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_73k.source == "resident"
    assert p_73k.b_host_staged is True
    assert 26e9 <= p_73k.b_host_bytes <= 27.5e9
    assert p_73k.psi_host_bytes == 0.0
    assert "C factor" not in p_73k.breakdown
    assert p_73k.g_tile >= 6000  # 33 G-tiles instead of 165!
    assert p_73k.hwm_bytes < 50e9

    # force_source='host' MUST NOT promote to 'resident' and MUST choose contiguous n_pc=1!
    p_73k_fh = plan_zeta_route_g(
        meta=meta_73k, mesh_xy=mesh16, n_q_selected=5, ngkmax=200000,
        psi_ngkmax=200000, fit_nb=20032, fit_nb_left=1216, n_col=2500, n_s=110,
        budget_gb=63.4, psi_face_bytes=f_73k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
        force_source="host",
    )
    assert p_73k_fh.source == "host"
    assert p_73k_fh.p_chunk(p_73k_fh.b) == 1

    # 4. stage_inventory & memory_plan calibration: vq_1q_route uses 4/px term & triggers on b_host_staged,
    #    host_peak includes PsiG + QM during charge_factor, and labels stay <= 92 cols.
    d_73k = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20032, nb_qp=1216, ng=200000,
        fft=(160, 160, 128), nmu=73216, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    vq_peak, vq_1q = vq_1q_route(d_73k, 16, budget=63.4e9, platform="CUDA")
    assert vq_1q is True
    assert vq_peak < 63.4e9
    hb_73k = host_bytes(d_73k, 16, budget=63.4e9, platform="CUDA")
    assert hb_73k > 45e9  # includes PsiG + QM (~46.8 GB) + HOST_BASE

    plan_73k = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=73216, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert plan_73k.host_peak_bytes is not None and plan_73k.host_peak_bytes >= 46e9
    assert plan_73k.min_square_p == 16
    assert plan_73k.peak_bytes <= 63.4e9


def test_w24h_audit_ha_t3_bhost_will1q_rect_mesh_and_host_peak():
    """Audit H-A regressions:
    - HIGH-1: Tier-3 host_passes + b_host_staged reserves max(psi_host+staging, c_fac) for ZStore.
    - HIGH-3: will_1q_v requires can_spill_b and does not widen on force_source='resident'.
    - MEDIUM-2: host_bytes and memory_plan include z_store_host + QM during 1-q V(q) and cct_spill.
    - LOW-3: rectangular mesh_xy.shape['x'] flows through plan_zeta_route_g, vq_1q_route, memory_plan.
    """
    from types import SimpleNamespace
    from common import memory_plan as mp
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.stage_inventory import Deck, HOST_BASE, host_bytes, vq_1q_route

    mesh_sq = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    mesh_rect = SimpleNamespace(shape={"x": 2, "y": 8}, size=16)

    # HIGH-1: Tier-3 host_passes with b_host_staged=True and large c_fac_bytes + ZStore.
    # c_fac_bytes = 5 * 73216^2 * 16 / 16 = 26.80 GB; host_budget = 40 GB;
    # psi_bytes = 5 * 20032 * 2 * 250000 = 50.08 GB > 0.85 * 40 GB -> Tier-3 host_passes!
    # ZStore ~ 5 * 73216 * 100000 * 16 / 16 = 36.6 GB -> exceeds (40 - 26.8) = 13.2 GB -> disk!
    meta_t3 = SimpleNamespace(
        nk_tot=9, nspinor=2, n_rmu=73216, n_rmu_padded=73216, fft_grid=(160, 160, 128))
    p_t3_bh = plan_zeta_route_g(
        meta=meta_t3, mesh_xy=mesh_sq, n_q_selected=5, ngkmax=100000,
        psi_ngkmax=250000, fit_nb=20032, fit_nb_left=1216, n_col=2500, n_s=110,
        budget_gb=63.4, psi_face_bytes=12.0e9, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=40.0e9, backend="CUDA",
    )
    c_fac_73k = 5.0 * (73216.0 ** 2) * 16.0 / 16.0
    assert p_t3_bh.source == "host_passes"
    assert p_t3_bh.b_host_staged is True
    assert p_t3_bh.host_budget_bytes <= (40.0e9 - c_fac_73k) + 1.0
    assert p_t3_bh.placement == "disk"

    # HIGH-3: force_source='resident' and tiny host_budget (can_spill_b=False) must NOT widen g_tile.
    meta_45k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=45120, n_rmu_padded=45120, fft_grid=(128, 128, 128))
    f_45k = 2.0 * 16.0 * 5 * 5072 * 1 * 45120 / 16.0
    p_force_res = plan_zeta_route_g(
        meta=meta_45k, mesh_xy=mesh_sq, n_q_selected=5, ngkmax=151000,
        psi_ngkmax=151000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
        budget_gb=22.0, psi_face_bytes=f_45k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
        force_source="resident",
    )
    assert p_force_res.b_host_staged is False
    assert p_force_res.g_tile == 1008  # exact legacy g_tile at budget_gb=22.0 (0.20*22 GB cap)

    p_no_host_room = plan_zeta_route_g(
        meta=meta_45k, mesh_xy=mesh_sq, n_q_selected=5, ngkmax=151000,
        psi_ngkmax=151000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
        budget_gb=22.0, psi_face_bytes=f_45k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=1.0e9, backend="CUDA",
    )
    assert p_no_host_room.b_host_staged is False
    assert p_no_host_room.g_tile == 1008

    # LOW-3: rectangular (2, 8) mesh uses px=2 instead of isqrt(16)=4 for 1-q g_tile & vq_1q_route.
    p_sq = plan_zeta_route_g(
        meta=meta_45k, mesh_xy=mesh_sq, n_q_selected=5, ngkmax=151000,
        psi_ngkmax=151000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
        budget_gb=22.0, psi_face_bytes=f_45k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
    )
    p_rect = plan_zeta_route_g(
        meta=meta_45k, mesh_xy=mesh_rect, n_q_selected=5, ngkmax=151000,
        psi_ngkmax=151000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
        budget_gb=22.0, psi_face_bytes=f_45k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_rect.g_tile < p_sq.g_tile

    d_rect = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=5057, nb_qp=1216, ng=151000,
        fft=(128, 128, 128), nmu=45120, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    vq_sq, is_1q_sq = vq_1q_route(d_rect, 16, budget=22.0e9, platform="CUDA", mesh_shape=(4, 4))
    vq_rect, is_1q_rect = vq_1q_route(d_rect, 16, budget=22.0e9, platform="CUDA", mesh_shape=(2, 8))
    assert is_1q_sq and is_1q_rect
    assert vq_sq > 0 and vq_rect > 0

    # MEDIUM-2: host_bytes and memory_plan include z_store_host + QM during 1-q V(q).
    d_vq = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=2000, nb_qp=400, ng=40000,
        fft=(96, 96, 96), nmu=45120, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    # Budget 20 GB forces vq_1q_host=True while ZStore (~9 GB) + QM (~10.2 GB) live on host.
    hb_vq = host_bytes(d_vq, 16, budget=20.0e9, platform="CUDA", mesh_shape=(4, 4))
    plan_vq = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=400, nb_chi=2000, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=20.0e9, limit_bytes=25.0e9, total_bytes=30.0e9,
        linalg="distributed", backend="CUDA", ngkmax=40000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(96, 96, 96), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    qm_45k = 5.0 * (45120.0 ** 2) * 16.0 / 16.0
    z_vq_store = 5.0 * 45120.0 * 40000.0 * 16.0 / 16.0
    assert hb_vq >= HOST_BASE + qm_45k + z_vq_store - 1e8
    assert plan_vq.host_peak_bytes is not None
    assert plan_vq.host_peak_bytes >= qm_45k + z_vq_store - 1e8
