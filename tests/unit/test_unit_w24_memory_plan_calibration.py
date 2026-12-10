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
