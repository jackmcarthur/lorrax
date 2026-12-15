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
    # Wave 28B 1x psi_parent removes -F1 (-1.14 GB) vs Wave 23 2x anchor (32.82 -> 31.68 GB).
    assert 30e9 <= by["4. Self-energy Sigma"].peak_bytes <= 37e9

    # 2. 80 Ry 20k-band 60k (L=960) on 16xA100-80GB (63.4 GB budget): fits P=16
    #    (and with Wave 28F CUDA donated 4*M eigh + 3*M+lu Dyson + QDiskSpill, fits down to P=4 at 56.93 GB!).
    p60 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=960, nb_chi=20032, n_mu=59648, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert p60.min_square_p == 4
    assert p60.peak_bytes <= 63.4e9
    by60 = {s.name: s for s in p60.stages}
    # Wave 27: 2D (3x1) sub-tile axis Sigma fits comfortably under 60 GB (55.15 GB)
    # with O(1) scaling instead of falling back to slow "face" layout.
    assert by60["4. Self-energy Sigma"].peak_bytes < 60e9
    assert "sub-tiles" in by60["4. Self-energy Sigma"].bottleneck
    assert by60["4. Self-energy Sigma"].scaling == "O(1)"
    assert "host" in by60["3. Screening chi0 & W"].bottleneck

    # 3. 80 Ry 20k-band 73k (L=1216 higher protected window) on 16xA100-80GB: fits down to P=9 with Wave 28F!
    p73 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=73216, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert p73.min_square_p == 9
    assert p73.peak_bytes <= 63.4e9
    by73 = {s.name: s for s in p73.stages}
    assert by73["4. Self-energy Sigma"].peak_bytes < 62e9
    # Wave 27G: 256 MiB panel_cap drops 1-q host Dyson T2 (5*M + lu_t2 + F) below
    # chi0 axis 2x2 sub-tiles (acc0 host) (~51.77 GB < 55 GB); verify T2 route in routes!
    assert by73["3. Screening chi0 & W"].peak_bytes < 55e9
    assert "host" in by73["3. Screening chi0 & W"].bottleneck
    assert any("T2" in r.reason for r in p73.routes if "dyson" in r.op)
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
    assert p73_notrs.min_square_p == 9
    assert p73_notrs.peak_bytes <= 63.4e9
    by73_nt = {s.name: s for s in p73_notrs.stages}
    # Wave 27: broken-TRS 73k upgrades from face K-slab fallback to 2D (3x2) sub-tile axis poles (57.25 GB).
    # Wave 28B: broken-TRS 73k (2.5625*QM = 68.7 GB > 42.2 GB host_share) auto-engages DiskPoleSource ("disk poles").
    assert "disk poles" in by73_nt["4. Self-energy Sigma"].bottleneck
    assert "sub-tiles" in by73_nt["4. Self-energy Sigma"].bottleneck
    assert by73_nt["4. Self-energy Sigma"].scaling == "O(1)"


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
    # stage_prices(linalg="auto") prices pre-ctx1 (contexts = ctx1+ctx2 including P=16 peer NCCL),
    # while linalg="distributed" uses post-ctx1 (ctx1_pending = 0.0 GB), matching
    # build_gw_memory_plan(linalg="distributed") to the exact byte (0.0 B)!
    from gw.stage_inventory import _platform_contexts
    ctx_p16 = sum(_platform_contexts("CUDA", ranks=16))
    chi_inv_b = min(p.bytes() for _, p in inv_btrs["chi0"])
    w_inv_b = next(p.bytes() for name, p in inv_btrs["W"] if "dist" in name)
    persist_inv_b = min(p.bytes() for _, p in inv_btrs["W persist"])
    plan_w = next(s for s in plan_btrs.stages if s.name == "3. Screening chi0 & W")
    assert abs(max(chi_inv_b, w_inv_b - ctx_p16, persist_inv_b) - plan_w.peak_bytes) < 1.0
    inv_btrs_dist = stage_prices(
        d_btrs, 16, mesh_shape=(4, 4), platform="CUDA", budget=63.4e9, linalg="distributed"
    )
    w_inv_dist = next(p.bytes() for name, p in inv_btrs_dist["W"] if "dist" in name)
    chi_inv_dist = min(p.bytes() for _, p in inv_btrs_dist["chi0"])
    persist_inv_dist = min(p.bytes() for _, p in inv_btrs_dist["W persist"])
    assert max(chi_inv_dist, w_inv_dist, persist_inv_dist) == plan_w.peak_bytes

    # Also verify exact W-dominated Tier-2 parity (nq=2 so 4M + F + lu_t2 > QM + F + window):
    d_t2w = Deck(
        nk=4, n_parent=2, nq=2, ns=1, nb=4000, nb_qp=400, ng=80000,
        fft=(96, 96, 96), nmu=45120, kgrid=(2, 2, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    inv_t2w = stage_prices(d_t2w, 16, mesh_shape=(4, 4), platform="CUDA", budget=14.5e9)
    inv_t2w_dist = stage_prices(
        d_t2w, 16, mesh_shape=(4, 4), platform="CUDA", budget=14.5e9, linalg="distributed"
    )
    plan_t2w = mp.build_gw_memory_plan(
        nk=4, n_parent=2, nq_irr=2, nb_sigma=400, nb_chi=4000, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=14.5e9, limit_bytes=18.0e9, total_bytes=20.0e9,
        linalg="distributed", backend="CUDA", ngkmax=80000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(96, 96, 96), kgrid=(2, 2, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    w_t2_inv = next(p.bytes() for name, p in inv_t2w["W"] if "dist" in name)
    w_t2_inv_dist = next(p.bytes() for name, p in inv_t2w_dist["W"] if "dist" in name)
    plan_w_t2 = next(s for s in plan_t2w.stages if s.name == "3. Screening chi0 & W")
    assert "T2" in plan_w_t2.bottleneck
    assert abs((w_t2_inv - ctx_p16) - plan_w_t2.peak_bytes) < 1.0
    assert w_t2_inv_dist == plan_w_t2.peak_bytes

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

    # Aud3 #11 / Wave 25B / Wave 27: ROCm & CPU Sigma must include zero CUDA cuFFTDx scratch;
    # on axis layout ROCm uses MFMA conj_on_load=True (saving 16*n_parent*ns*nb*(mu/py) = 3.355 GB
    # vs CPU's pre-conjugated right operand), so at budget=66.35 GB ROCm fits axis (64.44 GB)
    # while CPU falls back to face (57.73 GB). Verify exact face equality (zero CUDA scratch),
    # exact axis conj_on_load delta, and exact memory_plan <-> stage_inventory parity on ROCm.
    from gw.stage_inventory import _sigma_new
    d_bigk = Deck(
        nk=3072, n_parent=512, nq=512, ns=1, nb=200, nb_qp=40, ng=10000,
        fft=(32, 32, 32), nmu=4096, kgrid=(16, 16, 12), trs=True, sys_dim=3,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    assert _sigma_new(d_bigk, 4, static=False, sum_layout="face", platform="ROCM", mesh_shape=(2, 2)) == (
        _sigma_new(d_bigk, 4, static=False, sum_layout="face", platform="CPU", mesh_shape=(2, 2))
    )
    conj_b_saving = float(16 * d_bigk.n_parent * d_bigk.ns * d_bigk.nb * (d_bigk.nmu // 2))
    assert (
        _sigma_new(d_bigk, 4, static=False, sum_layout="axis", platform="CPU", mesh_shape=(2, 2))
        - _sigma_new(d_bigk, 4, static=False, sum_layout="axis", platform="ROCM", mesh_shape=(2, 2))
    ) == conj_b_saving
    inv_rocm = stage_prices(d_bigk, 4, budget=66.35e9, mesh_shape=(2, 2), platform="ROCM")
    plan_rocm = mp.build_gw_memory_plan(
        nk=3072, n_parent=512, nq_irr=512, nb_sigma=40, nb_chi=200, n_mu=4096, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=66.35e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="ROCM", ngkmax=10000, compute_mode="gn_ppm",
        sys_dim=3, fft_grid=(32, 32, 32), kgrid=(16, 16, 12), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    plan_sig_rocm = next(s for s in plan_rocm.stages if s.name == "4. Self-energy Sigma")
    assert min(p.bytes() for _, p in inv_rocm["Sigma tau sweep"]) == plan_sig_rocm.peak_bytes
    assert plan_sig_rocm.peak_bytes <= 66.35e9 and "axis" in plan_sig_rocm.bottleneck
    # Wave 28E: at 70 GB budget (0.84*70 = 58.8 GB), ROCm's 1x1 axis (62.77 GB) crosses
    # the 0.84 headroom gate and upgrades cleanly to 2D sub-tile axis (< 58.8 GB), while CPU
    # (no 2D sub-tile path) falls back to 1x1 axis (66.12 GB <= 70 GB).
    inv_rocm_70 = stage_prices(d_bigk, 4, budget=70.0e9, mesh_shape=(2, 2), platform="ROCM")
    inv_cpu_70 = stage_prices(d_bigk, 4, budget=70.0e9, mesh_shape=(2, 2), platform="CPU")
    assert min(p.bytes() for _, p in inv_rocm_70["Sigma tau sweep"]) <= 0.84 * 70.0e9
    assert min(p.bytes() for _, p in inv_cpu_70["Sigma tau sweep"]) <= 70.0e9
    # At 85 GB budget (0.84*85 = 71.4 GB > 66.12 GB) both ROCm and CPU stay in 1x1 axis
    # layout and differ by exactly conj_b_saving.
    inv_rocm_85 = stage_prices(d_bigk, 4, budget=85.0e9, mesh_shape=(2, 2), platform="ROCM")
    inv_cpu_85 = stage_prices(d_bigk, 4, budget=85.0e9, mesh_shape=(2, 2), platform="CPU")
    assert (
        min(p.bytes() for _, p in inv_cpu_85["Sigma tau sweep"])
        - min(p.bytes() for _, p in inv_rocm_85["Sigma tau sweep"])
    ) == conj_b_saving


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
        assert p_res.g_tile == 6040  # unified face per_g (3*Q/P + 4/px), py=4 balanced (25 tiles)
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
    assert p_tight.g_tile > 3248  # 1-q g_tile widens over multi-q face cap at 22 GB!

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
    # Wave 27G: disk-ZStore g_tile is capped by 256 MiB kReadRetainBudget (3648 <= 4096).
    assert 3000 <= p_73k.g_tile <= 4096
    assert max(73216, p_73k.n_batch * p_73k.b) * p_73k.g_tile * 16 / 16 <= (256 << 20)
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
    assert plan_73k.min_square_p == 9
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
    assert p_force_res.g_tile == 3084  # unified face per_g (3*Q/P + 4/px), py=4 balanced at 22 GB

    p_no_host_room = plan_zeta_route_g(
        meta=meta_45k, mesh_xy=mesh_sq, n_q_selected=5, ngkmax=151000,
        psi_ngkmax=151000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
        budget_gb=22.0, psi_face_bytes=f_45k, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=1.0e9, backend="CUDA",
    )
    assert p_no_host_room.b_host_staged is False
    assert p_no_host_room.g_tile == 3084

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
    assert plan_vq.host_peak_bytes >= HOST_BASE + qm_45k + z_vq_store - 1e8


def test_w24j_host_peak_calibration_ng_zeta_3qm_and_35qm_spill():
    """Verify host peak est. accuracy fixes:
    1. Includes HOST_BASE (9 GB) + 3*QM screening host RAM (no 20.36 GB underestimate on 8x8!).
    2. Separate ng_zeta (zeta_sphere_ngkmax / (zeta_cutoff/ecutwfc)^1.5) prevents false ZStore='disk'.
    3. PsiG spill check aligns with runtime's 3.5*QM (gw_init.should_spill_parent_psi_during_cct).
    4. Exact host_peak_bytes == stage_inventory.host_bytes parity.
    """
    from types import SimpleNamespace
    from common import memory_plan as mp
    from gw.production_report import GWProductionReport
    from gw.stage_inventory import Deck, HOST_BASE, host_bytes, zeta_plan

    # 1. 8x8 MoS2 (45k, 5k bands, P=16) under tight budget where host-staged screening runs:
    #    3*QM = 30.54 GB + HOST_BASE (9 GB) = 39.54 GB (NOT old 2*QM = 20.36 GB!).
    qm_8x8 = 5.0 * (45120.0 ** 2) * 16.0 / 16.0
    p_8x8 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=5057, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=32.0e9, limit_bytes=36.0e9, total_bytes=40.0e9,
        linalg="distributed", backend="CUDA", ngkmax=151000, ng_zeta=45000,
        compute_mode="gn_ppm", sys_dim=2, fft_grid=(128, 128, 128), kgrid=(3, 3, 1),
        trs_allowed=True, persist_w0=True, write_zeta_file=False,
    )
    d_8x8 = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=5057, nb_qp=1216, ng=151000, ng_zeta=45000,
        fft=(128, 128, 128), nmu=45120, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    assert p_8x8.host_peak_bytes is not None
    assert p_8x8.host_peak_bytes >= HOST_BASE + 3.0 * qm_8x8 - 1e7
    assert abs(p_8x8.host_peak_bytes - host_bytes(d_8x8, 16, budget=32.0e9, platform="CUDA")) < 1.0

    # 2. Separate ng_zeta prevents false ZStore='disk' when wfn.ngkmax is large (e.g. 80 Ry WFN, 20 Ry zeta):
    #    With ng=ng_zeta=300000: ZStore = 5 * 45120 * 300000 = 67.7 GB > 51.2 GB -> disk (0 GB host).
    #    With ng=300000, ng_zeta=40000: ZStore = 5 * 45120 * 40000 = 9.0 GB <= 51.2 GB -> host!
    d_wrong = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=2000, nb_qp=400, ng=300000,
        fft=(128, 128, 128), nmu=45120, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    d_right = Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=2000, nb_qp=400, ng=300000, ng_zeta=40000,
        fft=(128, 128, 128), nmu=45120, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    assert zeta_plan(d_wrong, 16, budget=63.4e9, platform="CUDA").placement == "disk"
    z_right = zeta_plan(d_right, 16, budget=63.4e9, platform="CUDA")
    assert z_right.placement == "host"
    assert z_right.store_bytes >= 9.0e9

    # 3. PsiG spill alignment with runtime 3.5*QM:
    #    Choose PsiG (~15 GB) + F (~9 GB) + 3.5*QM (~35.6 GB) = 59.6 GB > 0.75 * 66.36 GB = 49.77 GB,
    #    whereas old cct_core (F + QM + cct_ws ~ 23.5 GB) had PsiG + cct_core = 38.5 GB <= 49.77 GB!
    p_spill = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.36e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=151000, ng_zeta=30000,
        compute_mode="gn_ppm", sys_dim=2, fft_grid=(128, 128, 128), kgrid=(3, 3, 1),
        trs_allowed=True, persist_w0=True, write_zeta_file=False,
    )
    psi_g_20k = 16.0 * 5.0 * 20032.0 * 151000.0 / 16.0
    assert p_spill.host_peak_bytes is not None
    assert p_spill.host_peak_bytes >= HOST_BASE + psi_g_20k - 1e8

    # 4. GWProductionReport.memory_and_routing_plan forwards ng_zeta fallback (zeta_cutoff/ecutwfc)^1.5
    captured: dict = {}

    class _FakeReport(GWProductionReport):
        def memory_plan(self, plan):
            captured["plan"] = plan

    rep = _FakeReport.__new__(_FakeReport)
    rep.runtime = SimpleNamespace(facts={
        "backend": "gpu", "mesh_shape": (4, 4),
        "device_memory": {"budget": 63.4e9, "reservation": 73.0e9, "total": 85.0e9},
    })
    mesh_stub = SimpleNamespace(
        shape={"x": 4, "y": 4}, size=16,
        local_devices=[SimpleNamespace(platform="cuda")],
        devices=SimpleNamespace(flat=[SimpleNamespace(platform="cuda")]),
    )
    cfg_stub = SimpleNamespace(
        compute_mode=SimpleNamespace(value="gn_ppm"),
        backend=SimpleNamespace(linalg="distributed"),
        head=SimpleNamespace(zeta_cutoff=20.0),
        sc=SimpleNamespace(eigh="auto", force_distributed_eigh=False),
        sys_dim=2, bispinor=False, write_restart_tensors=True,
        write_zeta_file=False, restart=False, qp_solver=SimpleNamespace(value="one_shot_dft"),
    )
    meta_stub = SimpleNamespace(
        nk_tot=9, nk_red=5, n_rmu=45120, n_rmu_padded=45120, nspinor=1,
        b_id_4_chi_user=2000, fft_grid=(128, 128, 128), kgrid=(3, 3, 1), sys_dim=2,
    )
    bs_stub = SimpleNamespace(b0=0, b3=400, b4_logical=2000)
    sym_stub = SimpleNamespace(nk_red=5, q_irr_full_idx=[0, 1, 2, 3, 4], trs_allowed=True)
    wfn_stub = SimpleNamespace(
        ngkmax=300000, ecutwfc=80.0, fft_grid=(128, 128, 128), kgrid=(3, 3, 1),
    )
    # 300000 * (20/80)^1.5 = 37500 -> ZStore = 5 * 45120 * 37500 = 8.46 GB -> host (not disk!)
    rep.memory_and_routing_plan(
        config=cfg_stub, meta=meta_stub, band_slices=bs_stub,
        mesh_xy=mesh_stub, sym=sym_stub, wfn=wfn_stub,
    )
    plan_rep = captured["plan"]
    assert plan_rep.host_peak_bytes is not None
    assert plan_rep.host_peak_bytes >= HOST_BASE + 8.0e9


def test_w24k_sigma_k_slabs_clamp_and_stage_inventory_parity():
    """Wave 24K: negative/tiny avail_poles must clamp k_slabs to max_slabs = max(1, mu // px),
    never explode to 100730400-slab host p; require max_slabs >= 2; keep exact parity with stage_inventory.
    """
    import re
    from common import memory_plan as mp
    from common.report_blocks import WIDTH
    from gw.stage_inventory import Deck, stage_prices

    # 1. Negative avail_poles regression (budget=0.25 GB, mu=940, px=2, py=2, nq=19):
    #    Previously avail_poles = max(1.0, negative) yielded k_slabs = 100730400 (truncated label).
    d_tight = Deck(
        nk=36, n_parent=19, nq=19, ns=1, nb=1600, nb_qp=400, ng=40000,
        fft=(64, 64, 48), nmu=940, kgrid=(6, 6, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    inv_tight = stage_prices(d_tight, 4, mesh_shape=(2, 2), platform="CUDA", budget=0.25e9)
    plan_tight = mp.build_gw_memory_plan(
        nk=36, n_parent=19, nq_irr=19, nb_sigma=400, nb_chi=1600, n_mu=940, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=0.25e9, limit_bytes=0.30e9, total_bytes=0.35e9,
        linalg="distributed", backend="CUDA", ngkmax=40000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(64, 64, 48), kgrid=(6, 6, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    sig_plan = next(s for s in plan_tight.stages if s.name == "4. Self-energy Sigma")
    sig_inv = inv_tight["Sigma tau sweep"][0][1]
    m_plan = re.search(r"(\d+)-slab host poles", sig_plan.bottleneck)
    m_inv = re.search(r"(\d+)-slab host poles", sig_inv.xla.source)
    assert m_plan is not None and m_inv is not None
    k_plan = int(m_plan.group(1))
    k_inv = int(m_inv.group(1))
    assert k_plan == k_inv == 940 // 2
    assert k_plan <= 940 // 2
    assert len(sig_plan.bottleneck) <= 34
    assert abs(sig_plan.peak_bytes - sig_inv.bytes()) < 1.0
    for verbose in (False, True):
        lines = mp.memory_plan_lines(plan_tight, verbose=verbose)
        assert all(len(ln) <= WIDTH for ln in lines)

    # 2. max_slabs == 1 (mu=4, px=4, py=1 -> mu // px == 1) must NOT enter the slabbed branch;
    #    max_slabs == 2 (mu=4, px=2, py=2 -> mu // px == 2) clamps k_slabs to 2.
    d_one = Deck(
        nk=4, n_parent=2, nq=2, ns=1, nb=8, nb_qp=4, ng=64,
        fft=(8, 8, 8), nmu=4, kgrid=(2, 2, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=False, write_zeta_file=False,
    )
    inv_one = stage_prices(d_one, 4, mesh_shape=(4, 1), platform="CUDA", budget=100.0)
    plan_one = mp.build_gw_memory_plan(
        nk=4, n_parent=2, nq_irr=2, nb_sigma=4, nb_chi=8, n_mu=4, nspinor=1,
        mesh_shape=(4, 1), budget_bytes=100.0, limit_bytes=100.0, total_bytes=100.0,
        linalg="distributed", backend="CUDA", ngkmax=64, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(8, 8, 8), kgrid=(2, 2, 1), trs_allowed=True,
        persist_w0=False, write_zeta_file=False,
    )
    sig_one_plan = next(s for s in plan_one.stages if s.name == "4. Self-energy Sigma")
    sig_one_inv = inv_one["Sigma tau sweep"][0][1]
    assert "slab host poles" not in sig_one_plan.bottleneck
    assert "slab host poles" not in sig_one_inv.xla.source
    assert abs(sig_one_plan.peak_bytes - sig_one_inv.bytes()) < 1.0

    inv_two = stage_prices(d_one, 4, mesh_shape=(2, 2), platform="CUDA", budget=100.0)
    plan_two = mp.build_gw_memory_plan(
        nk=4, n_parent=2, nq_irr=2, nb_sigma=4, nb_chi=8, n_mu=4, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=100.0, limit_bytes=100.0, total_bytes=100.0,
        linalg="distributed", backend="CUDA", ngkmax=64, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(8, 8, 8), kgrid=(2, 2, 1), trs_allowed=True,
        persist_w0=False, write_zeta_file=False,
    )
    sig_two_plan = next(s for s in plan_two.stages if s.name == "4. Self-energy Sigma")
    sig_two_inv = inv_two["Sigma tau sweep"][0][1]
    assert "2-slab host poles" in sig_two_plan.bottleneck
    assert "2-slab host poles" in sig_two_inv.xla.source
    assert abs(sig_two_plan.peak_bytes - sig_two_inv.bytes()) < 1.0


