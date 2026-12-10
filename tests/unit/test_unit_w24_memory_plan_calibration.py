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
