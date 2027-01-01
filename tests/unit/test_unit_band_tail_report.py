"""What the GW report says about the band tail: TIMING, PARAMETERS, Sigma rules, MEMORY PLAN."""
from __future__ import annotations

import logging
import re
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from common import report_blocks as blocks
from gw.gw_config import LorraxConfig
from gw.production_report import (
    GWProductionReport, memory_budget_table_lines, method_rows, parameter_rows, stored_w0_row,
)

S, G = "gw_jax.screening", "gw_jax.sigma"
RUNTIME = NS(process_index=0, facts={})


def _config(tmp_path, extra=""):
    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nnumber_bands = 30\nnval = 4\nncond = 4\n"
                    f"compute_mode = tangential\n{extra}")
    return LorraxConfig.from_input_file(
        str(deck), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None)


# ---------------------------------------------------------------------------
# TIMING
# ---------------------------------------------------------------------------

#: ``(path below the stage, seconds)`` of what the tail runs in each stage.  The nested
#: sections carry names that the table also counts for the W model and for Sigma.
TAIL_W = [("band_tail.orbitals", 5.0), ("band_tail.closure", 12.0),
          ("band_tail.closure/bank.dispatch.coulomb_sqrt", 2.0), ("band_tail.stored", 3.0),
          ("band_tail.stored/chi.exec", 1.0), ("band_tail.stored/spole.chi0", 1.0),
          ("band_tail.a_new_name", 2.0)]
TAIL_SIGMA = [("band_tail.common_poles", 6.0), ("band_tail.electron_stored", 4.0),
              ("band_tail.electron_stored/sigma.exchange", 3.0), ("band_tail.sigma", 5.0),
              ("band_tail.sigma/sigma.rule_plan", 1.0), ("band_tail.sigma/sigma.tau_sweep", 3.5),
              ("band_tail.sigma/sigma.tau_sweep/tau.synthesis_setup", 0.5)]
REST_W = [("spole.bank", 20.0), ("spole.bank/spole.chi0", 12.0), ("spole.constructor", 10.0),
          ("spole.screening_finalize", 4.0), ("gw_jax.persist_w0", 2.0)]
REST_SIGMA = [("sigma.exchange", 2.0), ("sigma.hartree", 1.0), ("sigma.rule_plan", 2.0),
              ("sigma.tau_sweep", 15.0)]


def _records(tail: bool):
    """The timing tree of a run, ``tail`` or not; both spend the same time on everything else."""
    def rec(path, seconds):
        return dict(name=path[-1], path=path, depth=len(path) - 1, count=1, inclusive=seconds,
                    exclusive=seconds, peak=2e9, peak_self=2e9, host=1e9)
    w, sigma = REST_W + TAIL_W * tail, REST_SIGMA + TAIL_SIGMA * tail
    top = lambda rows, other: other + sum(t for name, t in rows if "/" not in name)
    rows = [rec(("gw_jax.isdf",), 10.0), rec((S,), top(w, 1.0)), rec((G,), top(sigma, 3.0))]
    rows += [rec((S, *name.split("/")), t) for name, t in w]
    rows += [rec((G, *name.split("/")), t) for name, t in sigma]
    return rows


def _timing_table(tmp_path, records, verbose):
    out = tmp_path / "gw.out"
    report = GWProductionReport(str(out), runtime=RUNTIME, debug=verbose, stdout=lambda *_: None)
    wall = sum(r["inclusive"] for r in records if len(r["path"]) == 1)
    with patch("lxkit.memory.run", return_value={"budget": 60e9}):
        report.timings(records, wall=wall, config=NS(compute_mode=NS(value="tangential")))
    report.close()
    lines = out.read_text().splitlines()
    assert all(len(line) <= blocks.WIDTH for line in lines)
    row = re.compile(r"^(\s+)(\S.*?)\s{2,}(\d+\.\d\d)\s+(\d+\.\d\d)%")
    stage, table = None, {}
    for match in filter(None, map(row.match, lines)):
        if len(match[1]) == 2:
            stage = match[2]
        else:
            table[stage, match[2]] = float(match[3])
    return table, wall


@pytest.mark.parametrize("verbose", [False, True])
def test_the_tail_has_its_own_timing_rows(tmp_path, verbose):
    table, wall = _timing_table(tmp_path, _records(True), verbose)
    plain, _ = _timing_table(tmp_path, _records(False), verbose)
    tail = {key: t for key, t in table.items() if "band tail" in key[1]}
    assert tail == {
        ("Screening", "W band tail: orbitals"): 5.0, ("Screening", "W band tail: closure"): 12.0,
        ("Screening", "W band tail: stored"): 3.0, ("Screening", "W band tail: a new name"): 2.0,
        ("Self-energy", "Sigma_c band tail: common poles"): 6.0,
        ("Self-energy", "Sigma_c band tail: electron stored"): 4.0,
        ("Self-energy", "Sigma_c band tail: sigma"): 5.0}
    # No second is counted twice, and none of the tail's is booked under another name.
    assert sum(table.values()) == pytest.approx(wall, abs=0.02)
    assert {key: t for key, t in table.items() if key not in tail} == plain


# ---------------------------------------------------------------------------
# METHOD, PARAMETERS, stored W(0)
# ---------------------------------------------------------------------------

def test_method_and_parameters_name_the_tail(tmp_path):
    def read(extra):
        config = _config(tmp_path, extra)
        rows = {r.name: (r.value, r.source) for r in parameter_rows(config, compact=True)}
        return dict(method_rows(config)), rows, stored_w0_row(config)

    method, rows, w0 = read("")
    assert "tail" not in method["screening"] and "band tail" not in rows
    assert w0 is None
    assert rows["band_extrapolation"] == ("on", "default")

    method, rows, w0 = read("w_band_tail = true\n")
    assert method["screening"] == "RPA (tangential pole model + band tail)"
    assert w0 is not None and "band tail" in w0 and "W0_lr omitted" in w0
    assert method["stored W(0)"] == w0
    assert rows["band tail"] == ("W", "deck") and rows["band_extrapolation"] == ("on", "default")

    method, rows, w0 = read("w_band_tail = true\nsigma_band_tail = true\n")
    assert "sigma_band_tail" in method["screening"]
    assert rows["band tail"] == ("W and Sigma_c", "deck")
    assert rows["band_extrapolation"] == ("off (sigma_band_tail)", "deck")


# ---------------------------------------------------------------------------
# Sigma rules, coverage
# ---------------------------------------------------------------------------

def _geometry(name):
    window = dict(name=name, kind="crossing", box_ry=(-1.0, 1.0, 0.0, 0.0), eta_ry=0.02,
                  node_count=8, sup_error=1e-5, eps=1e-4, kappa_max=2.0, rule_source="built")
    return dict(eta_ry=0.02, n_windows=1, distinct_tau_count=8, planning_seconds=0.1,
                branches=[dict(windows=[window])])


def test_the_rules_of_the_common_poles_are_labelled(tmp_path):
    from gw import quadrature_log
    from gw.production_report import log_sigma_rules
    cards: list = []
    handler = logging.Handler()
    handler.emit = lambda record: cards.append(record.getMessage())
    logger = logging.getLogger("lorrax.card")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    quadrature_log.reset()
    try:
        main, side = _geometry("main"), _geometry("side")
        for geometry in (main, side):
            if geometry is side:
                with quadrature_log.side_sweep("band tail"):
                    quadrature_log.record_sigma_plan(geometry)
                    log_sigma_rules(geometry)
            else:
                quadrature_log.record_sigma_plan(geometry)
                log_sigma_rules(geometry)
        titles = [card.splitlines()[0] for card in cards]
        assert len(titles) == 2 and "(band tail)" in titles[1] and "(band tail)" not in titles[0]
        # The run's plan is still the main sweep's, and its table is not printed again.
        assert quadrature_log.sigma_plan() == (main, 1) and quadrature_log.shown("sigma")
        out = tmp_path / "gw.out"
        report = GWProductionReport(str(out), runtime=RUNTIME, debug=False, stdout=lambda *_: None)
        report.quadrature()
        report.close()
        assert "Sigma rules" not in out.read_text()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        quadrature_log.reset()


@pytest.mark.parametrize("extra, debug, said", [
    ("use_band_extrapolation = false\n", True, "off: Sigma_c is the band sum truncated"),
    ("w_band_tail = true\nsigma_band_tail = true\n", True, "closed by moments (sigma_band_tail)"),
    ("w_band_tail = true\nsigma_band_tail = true\n", False, "closed by moments (sigma_band_tail)"),
])
def test_the_coverage_record_does_not_call_a_closed_sum_truncated(tmp_path, extra, debug, said):
    config = _config(tmp_path, extra)
    out = tmp_path / "gw.out"
    report = GWProductionReport(str(out), runtime=RUNTIME, debug=debug, stdout=lambda *_: None)
    report.sigma_coverage(
        config=config, band_slices=NS(b0=0, b1=0, b2=2, b3=4), final=True,
        enk_dft_ry=np.linspace(-0.2, 0.2, 4)[None],
        sigma_result=NS(omega_grid_ev=np.linspace(-9.0, 9.0, 73), efermi_dft_ev=0.0,
                        omega_reference_provenance="midgap", sigma_c_on_shell=None,
                        omega_coverage=None, sigma_c_at_dft_diag_unextrap_ev=None))
    report.close()
    text = " ".join(out.read_text().split())
    assert f"band tail {said}" in text


# ---------------------------------------------------------------------------
# MEMORY PLAN & stage_inventory (HBM, Host RAM, Disk scratch for sets in 0, 1, 2)
# ---------------------------------------------------------------------------

def test_the_memory_plan_prices_the_tail():
    from common.memory_plan import build_gw_memory_plan, memory_plan_lines
    sizes = dict(nk=64, nq_irr=8, nb_sigma=16, nb_chi=77, n_mu=3057, nspinor=1, n_parent=8,
                 budget_bytes=31.47e9, ngkmax=1800, kgrid=(4, 4, 4), compute_mode="tangential")

    def plan(sets, side=2, fft=(48, 48, 48), **extra):
        return build_gw_memory_plan(**sizes, mesh_shape=(side, side), fft_grid=fft,
                                    band_tail_sets=sets, **extra)

    def tail_stage(p):
        return next(s for s in p.stages if s.name.startswith("Band tail"))

    names = [[s.name for s in plan(n).stages] for n in (0, 1, 2)]
    assert names[1] == names[0][:2] + ["Band tail of W"] + names[0][2:]
    assert names[2] == names[0][:2] + ["Band tail (W + Sigma_c)"] + names[0][2:]

    p0, p1, p2 = plan(0), plan(1), plan(2)
    s1, s2 = tail_stage(p1), tail_stage(p2)
    assert s1.scaling == "O(N_r/P)" and s2.scaling == "O(N_r/P)"
    assert s2.peak_bytes > s1.peak_bytes
    assert s1.host_peak_bytes is not None and s2.host_peak_bytes is not None
    assert s2.host_peak_bytes > s1.host_peak_bytes
    assert p2.host_peak_bytes >= p1.host_peak_bytes >= p0.host_peak_bytes
    assert p2.host_peak_bytes >= s2.host_peak_bytes
    assert any(line.strip().startswith("Band tail of W") for line in memory_plan_lines(p1))
    assert any(line.strip().startswith("Band tail (W +") for line in memory_plan_lines(p2))

    # Forward band_tail_sets through memory_budget_table_lines too.
    lines_bt, _ = memory_budget_table_lines(**sizes, mesh_shape=(2, 2), fft_grid=(48, 48, 48),
                                            band_tail_sets=2)
    assert any("Band tail (W +" in line for line in lines_bt)

    # Every dense, G-table, and atomic-sphere term shrinks as 1/P (with O(1) bounded slab/on_atoms tiles).
    # Above the Phase-1a/1b crossover (240^3 -> 320^3), Stage-1 atomic-basis HBM scales strictly as 1/P.
    large = (320, 320, 320)
    mid = (240, 240, 240)
    assert tail_stage(plan(2, side=4)).peak_bytes < tail_stage(plan(2, side=2)).peak_bytes
    delta_p4_s1 = tail_stage(plan(1, 2, large)).peak_bytes - tail_stage(plan(1, 2, mid)).peak_bytes
    delta_p16_s1 = tail_stage(plan(1, 4, large)).peak_bytes - tail_stage(plan(1, 4, mid)).peak_bytes
    assert delta_p16_s1 == pytest.approx(delta_p4_s1 / 4.0)
    delta_p4_s2 = tail_stage(plan(2, 2, large)).peak_bytes - tail_stage(plan(2, 2, mid)).peak_bytes
    delta_p16_s2 = tail_stage(plan(2, 4, large)).peak_bytes - tail_stage(plan(2, 4, mid)).peak_bytes
    assert delta_p16_s2 == pytest.approx(delta_p4_s2 / 4.0)

    # Tight host budget triggers rank-local disk scratch accounting & QDiskSpill policy.
    tight = plan(2, host_budget_bytes=1.0e9)
    assert tight.scratch_disk_bytes is not None and tight.scratch_disk_bytes > 0.0
    assert "QDiskSpill" in tight.host_policies
    assert tight.host_peak_stage is not None


def test_band_tail_plan_parity_with_runtime_and_concurrent_disk():
    import math
    from common.memory_plan import build_gw_memory_plan
    from gw import band_tail, band_tail_fields as btf
    from gw.stage_inventory import (
        BAND_TAIL_ACC_FIELDS,
        BAND_TAIL_BASES,
        BAND_TAIL_FFT_TILE_FRAC,
        BAND_TAIL_PARK_HOST_FRAC,
        BAND_TAIL_R_SUPER_CEIL,
        BAND_TAIL_R_SUPER_FLOOR,
        BAND_TAIL_SLAB_CEIL,
        BAND_TAIL_SLAB_FLOOR,
        BAND_TAIL_STORED_DEV_FRAC,
        BAND_TAIL_TABLES,
        BAND_TAIL_V_DEV_FRAC,
        Deck,
        band_tail_plan,
    )

    # 0. Shared constants stay locked between stage_inventory and runtime band_tail*.py.
    assert band_tail._FFT_TILE == BAND_TAIL_FFT_TILE_FRAC
    assert btf._R_SUPER_TILE_BYTES == BAND_TAIL_R_SUPER_FLOOR
    assert btf._R_SUPER_TILE_MAX_BYTES == BAND_TAIL_R_SUPER_CEIL
    assert BAND_TAIL_TABLES == 42
    assert BAND_TAIL_ACC_FIELDS == 101
    assert BAND_TAIL_SLAB_FLOOR == 256 << 20
    assert BAND_TAIL_SLAB_CEIL == 512 << 20
    assert BAND_TAIL_V_DEV_FRAC == 0.06
    assert BAND_TAIL_STORED_DEV_FRAC == 0.15
    assert BAND_TAIL_PARK_HOST_FRAC == 0.375

    # 1a. Multi-q TRIM (nq=4, kgrid=(2,2,2)): float64 parking (real_park=0.5), Hermitian-packed
    #     n_held = 1.5 (3 Hermitian faces halved; h_sub/h_inv recomputed from V_q), & 0.375 cap.
    d_trim_multi = Deck(
        nk=8, n_parent=4, nq=4, ns=1, nb=64, nb_qp=16, ng=2000,
        fft=(32, 32, 32), nmu=1000, kgrid=(2, 2, 2),
        compute_mode="tangential", band_tail_sets=1,
    )
    qm_m = 16.0 * 4 * 1000 * 1000 / 4.0  # 16 MB
    # real_park = 0.5, n_held = 1.5 => park_b = 0.75 * QM; v_scr_host = 1.0 * QM => 1.75 * QM.
    park_plus_v_m = 1.75 * qm_m
    est_host = band_tail_plan(
        d_trim_multi, 4, budget_bytes=200e6, resident_bytes=0.0,
        host_budget_bytes=(park_plus_v_m / 0.375) * 1.05,
    )
    est_disk = band_tail_plan(
        d_trim_multi, 4, budget_bytes=200e6, resident_bytes=0.0,
        host_budget_bytes=(park_plus_v_m / 0.375) * 0.95,
    )
    assert est_host["v_screen_tier"] == "host"
    assert est_host["n_held"] == pytest.approx(1.5)
    assert est_host["park_bytes"] == pytest.approx(0.75 * qm_m)
    assert est_host["park_to_disk"] is False
    assert est_disk["park_to_disk"] is True
    assert est_disk["screening_disk_bytes"] == pytest.approx(0.75 * qm_m * 4.0)

    # 1b. Single-q Gamma with sigma_band_tail (n_sets=2): n_held = 3.5 and the fields wait in host memory; where
    #     they do not fit, write_zeta_file=True makes them anew and write_zeta_file=False parks all on disk.
    d_gamma_s2 = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=64, nb_qp=16, ng=2000, ng_zeta=2000,
        fft=(32, 32, 32), nmu=2000, kgrid=(1, 1, 1),
        compute_mode="tangential", band_tail_sets=2, write_zeta_file=True,
    )
    d_gamma_s2_ephem = Deck(**{**d_gamma_s2.__dict__, "write_zeta_file": False})
    qm = 16.0 * 1 * 2000 * 2000 / 4.0  # 16 MB
    held_b, fields_b = 0.5 * 3.5 * qm, 0.5 * 16.0 * 2000.0 * 2000.0 / 4.0
    keep_b = 8.0 * 32**3 * float(BAND_TAIL_BASES) / 4.0             # the atoms' tables wait there too
    for deck, room, parked, to_disk in (
        (d_gamma_s2, 1.01, held_b + fields_b, False), (d_gamma_s2, 0.99, held_b, False),
        (d_gamma_s2_ephem, 1.01, held_b + fields_b, False), (d_gamma_s2_ephem, 0.99, held_b + fields_b, True),
    ):
        est = band_tail_plan(deck, 4, budget_bytes=32e9, resident_bytes=0.0,
                             host_budget_bytes=room * (held_b + fields_b + keep_b) / 0.375)
        assert est["n_held"] == pytest.approx(3.5)
        assert (est["park_bytes"], est["park_to_disk"]) == (pytest.approx(parked), to_disk)

    # 2. Sharded acc_G (101 * 8 * n_2zeta / P) and Stage-2 Phase 2a basis (FORCES_BASES * 8 * n_r / P)
    #    with low stores always parked off-GPU (waits=True, Lever L4-bt).
    from gw.stage_inventory import FORCES_BASES
    fft_big = (64, 64, 64)
    d_s2 = Deck(
        nk=8, n_parent=4, nq=4, ns=1, nb=64, nb_qp=16, ng=200000, ng_zeta=200000,
        fft=fft_big, nmu=1000, kgrid=(4, 4, 4),
        compute_mode="tangential", band_tail_sets=2,
    )
    est_dev_low = band_tail_plan(d_s2, 4, budget_bytes=32e9, resident_bytes=0.0)
    est_host_low = band_tail_plan(d_s2, 4, budget_bytes=100e6, resident_bytes=0.0)
    assert est_dev_low["low_dev_bytes"] == 0.0
    assert est_host_low["low_dev_bytes"] == 0.0
    assert est_dev_low["s2_hbm_bytes"] - est_host_low["s2_hbm_bytes"] == pytest.approx(
        est_dev_low["turned_bytes"] - est_host_low["turned_bytes"])
    # Use large FFT grids where Phase 2b (crystal_keep + acc_G, AFTER fields/turned are freed) dominates,
    # and a high-ng_zeta deck where Phase 2a (atoms_basis + acc_G + fields_1q + turned) dominates.
    d_s2_a = Deck(**{**d_s2.__dict__, "fft": (128, 128, 128), "ng_zeta": 500000})
    d_s2_b = Deck(**{**d_s2.__dict__, "fft": (128, 128, 256), "ng_zeta": 1000000})
    est_a = band_tail_plan(d_s2_a, 4, budget_bytes=100e6, resident_bytes=0.0)
    est_b = band_tail_plan(d_s2_b, 4, budget_bytes=100e6, resident_bytes=0.0)
    delta_nr = float(math.prod((128, 128, 256)) - math.prod((128, 128, 128)))
    # Phase 2b dominates on large FFT grids: fields_1q does NOT add onto crystal_keep (Lever L4-bt)!
    assert est_b["s2_hbm_bytes"] - est_a["s2_hbm_bytes"] == pytest.approx(
        8.0 * delta_nr * (float(BAND_TAIL_BASES) + float(BAND_TAIL_ACC_FIELDS)) / 4.0
    )
    # On smaller FFT grids with huge ng_zeta, Phase 2a dominates with FORCES_BASES + acc_G + fields_1q.
    d_s2_f1 = Deck(**{**d_s2.__dict__, "fft": (64, 64, 64), "ng_zeta": 2000000})
    d_s2_f2 = Deck(**{**d_s2.__dict__, "fft": (64, 64, 64), "ng_zeta": 3000000})
    est_f1 = band_tail_plan(d_s2_f1, 4, budget_bytes=100e6, resident_bytes=0.0)
    est_f2 = band_tail_plan(d_s2_f2, 4, budget_bytes=100e6, resident_bytes=0.0)
    assert est_f2["s2_hbm_bytes"] - est_f1["s2_hbm_bytes"] == pytest.approx(
        16.0 * 1000.0 * (3000000 - 2000000) / 4.0
    )
    assert FORCES_BASES < BAND_TAIL_BASES

    # 3. Stage 2 store tiering starts cum_h = park_host (when park_host stays in RAM,
    #    s2_host_bytes includes both park_host and the 3 residue stores).
    d_gamma = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=64, nb_qp=16, ng=2000,
        fft=(32, 32, 32), nmu=2000, kgrid=(1, 1, 1),
        compute_mode="tangential", band_tail_sets=1,
    )
    est_s2_h_g = band_tail_plan(d_gamma, 4, budget_bytes=32e9, resident_bytes=0.0, host_budget_bytes=20.0 * qm)
    assert est_s2_h_g["park_to_disk"] is False
    assert est_s2_h_g["s2_host_bytes"] == pytest.approx(3.75 * qm)   # 0.75*QM (f64 Herm-packed) + 3*QM
    est_s2_h_m = band_tail_plan(d_trim_multi, 4, budget_bytes=32e9, resident_bytes=0.0, host_budget_bytes=20.0 * qm_m)
    assert est_s2_h_m["park_to_disk"] is False
    assert est_s2_h_m["s2_host_bytes"] == pytest.approx(3.75 * qm_m)  # 0.75*QM (multi-q TRIM f64) + 3*QM

    # 4. Row-super-tile r_super_cap scales in [512 MiB, 4 GiB] via static_cap_bytes(0.08), bounded by
    #    tile_bytes where that is made smaller, matching band_tail_fields.moment_program.
    d_large_g = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=64, nb_qp=16, ng=200000, ng_zeta=200000,
        fft=(32, 32, 32), nmu=4000, kgrid=(4, 4, 4),
        compute_mode="tangential", band_tail_sets=2,
    )
    est_cap1 = band_tail_plan(d_large_g, 4, budget_bytes=64e9, resident_bytes=0.0)
    d_large_g2 = Deck(**{**d_large_g.__dict__, "ng_zeta": 400000})
    est_cap2 = band_tail_plan(d_large_g2, 4, budget_bytes=64e9, resident_bytes=0.0)
    # Untiled r_s would grow by 16*4000*200000*8/4 = 25.6 GB; it is capped at r_super_cap (4 GiB).
    # With streaming Potentials.make (Lever L3-bt), both field assembly and moment_program hold 1x fields_1q.
    d_large_g3 = Deck(**{**d_large_g.__dict__, "ng_zeta": 230000})
    est_cap3 = band_tail_plan(d_large_g3, 4, budget_bytes=64e9, resident_bytes=0.0)
    assert est_cap3["s1_hbm_bytes"] - est_cap1["s1_hbm_bytes"] == pytest.approx(16.0 * 4000.0 * 30000.0 / 4.0)
    d_large_g4 = Deck(**{**d_large_g.__dict__, "ng_zeta": 500000})
    est_cap4 = band_tail_plan(d_large_g4, 4, budget_bytes=64e9, resident_bytes=0.0)
    assert est_cap4["s1_hbm_bytes"] - est_cap2["s1_hbm_bytes"] == pytest.approx(16.0 * 4000.0 * 100000.0 / 4.0)
    assert est_cap1["r_super_cap_bytes"] == pytest.approx(float(4 << 30))
    est_small_b = band_tail_plan(d_large_g, 4, budget_bytes=8e9, resident_bytes=0.0)
    assert est_small_b["r_super_cap_bytes"] == pytest.approx(float(512 << 20))
    est_small_tile = band_tail_plan(d_large_g, 4, budget_bytes=64e9, resident_bytes=0.0, tile_bytes=float(256 << 20))
    assert est_small_tile["r_super_cap_bytes"] == pytest.approx(float(256 << 20))
    d_few_g = Deck(**{**d_large_g.__dict__, "ng_zeta": 50000})
    est_few, est_few_small = (band_tail_plan(d_few_g, 4, budget_bytes=b, resident_bytes=0.0) for b in (64e9, 8e9))
    assert est_few["s1_hbm_bytes"] - est_few_small["s1_hbm_bytes"] == pytest.approx(float((4 << 30) - (512 << 20)))

    # 5. Concurrent park_disk + v_scr_disk alongside screening disk scratch in memory_plan.
    common_kw = dict(
        nk=16, nq_irr=16, nb_sigma=16, nb_chi=128, n_mu=8000, nspinor=1, n_parent=16,
        budget_bytes=31.47e9, ngkmax=4000, fft_grid=(32, 32, 32), kgrid=(4, 4, 1),
        mesh_shape=(2, 2), compute_mode="tangential", host_budget_bytes=1.0e9,
    )
    p_no_tail = build_gw_memory_plan(**common_kw, band_tail_sets=0)
    p_tail = build_gw_memory_plan(**common_kw, band_tail_sets=1)
    assert p_no_tail.scratch_disk_bytes is not None and p_no_tail.scratch_disk_bytes > 0.0
    assert p_tail.scratch_disk_bytes is not None
    # park_disk (1.5 * QM_tot, Hermitian-packed 3 faces) + v_scr_disk (1 * QM_tot) stay on disk.
    qm_tot = 16.0 * 16 * 8000 * 8000  # 16.384 GB total across 4 ranks
    assert p_tail.scratch_disk_bytes >= p_no_tail.scratch_disk_bytes + 2.5 * qm_tot - 1.0

    # 6. stored GPU residency (< 15% of avail_hbm -> device, else host/disk) + memory_plan route visibility.
    stored_b = 4.0 * qm_m  # 64 MB
    est_stored_dev = band_tail_plan(
        d_trim_multi, 4, budget_bytes=1.0e9, resident_bytes=0.0, host_budget_bytes=1.0e9,
    )
    est_stored_host = band_tail_plan(
        d_trim_multi, 4, budget_bytes=350e6, resident_bytes=0.0, host_budget_bytes=1.0e9,
    )
    est_stored_disk = band_tail_plan(
        d_trim_multi, 4, budget_bytes=350e6, resident_bytes=0.0, host_budget_bytes=50e6,
    )
    assert est_stored_dev["v_screen_tier"] == "device"
    assert est_stored_host["v_screen_tier"] == "device"
    assert est_stored_dev["stored_tier"] == "device"
    assert est_stored_dev["stored_dev_bytes"] == pytest.approx(stored_b)
    assert est_stored_host["stored_tier"] == "host"
    assert est_stored_host["stored_dev_bytes"] == 0.0
    assert est_stored_disk["stored_tier"] == "disk"
    assert est_stored_disk["stored_dev_bytes"] == 0.0
    assert est_stored_dev["s1_hbm_bytes"] - est_stored_host["s1_hbm_bytes"] == pytest.approx(stored_b)
    bt_routes = [r for r in p_tail.routes if r.op == "band_tail"]
    assert len(bt_routes) == 1
    assert bt_routes[0].route in ("local-batch", "distributed-face")
    assert not any(r.op == "band_tail" for r in p_no_tail.routes)
