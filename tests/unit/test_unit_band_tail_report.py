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
from gw.production_report import GWProductionReport, method_rows, parameter_rows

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
# METHOD, PARAMETERS
# ---------------------------------------------------------------------------

def test_method_and_parameters_name_the_tail(tmp_path):
    def read(extra):
        config = _config(tmp_path, extra)
        rows = {r.name: (r.value, r.source) for r in parameter_rows(config, compact=True)}
        return dict(method_rows(config))["screening"], rows
    method, rows = read("")
    assert "tail" not in method and "band tail" not in rows
    assert rows["band_extrapolation"] == ("on", "default")
    method, rows = read("w_band_tail = true\n")
    assert method == "RPA (tangential pole model + band tail)"
    assert rows["band tail"] == ("W", "deck") and rows["band_extrapolation"] == ("on", "default")
    _, rows = read("w_band_tail = true\nsigma_band_tail = true\n")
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


@pytest.mark.parametrize("extra, said", [
    ("use_band_extrapolation = false\n", "off: Sigma_c is the band sum truncated"),
    ("w_band_tail = true\nsigma_band_tail = true\n", "closed by moments (sigma_band_tail)")])
def test_the_coverage_record_does_not_call_a_closed_sum_truncated(tmp_path, extra, said):
    config = _config(tmp_path, extra)
    out = tmp_path / "gw.out"
    report = GWProductionReport(str(out), runtime=RUNTIME, debug=True, stdout=lambda *_: None)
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
# MEMORY PLAN
# ---------------------------------------------------------------------------

def test_the_memory_plan_prices_the_tail():
    from common.memory_plan import build_gw_memory_plan, memory_plan_lines
    sizes = dict(nk=64, nq_irr=8, nb_sigma=16, nb_chi=77, n_mu=3057, nspinor=1, n_parent=8,
                 budget_bytes=31.47e9, ngkmax=1800, kgrid=(4, 4, 4), compute_mode="tangential")

    def plan(sets, side=2, fft=(48, 48, 48)):
        return build_gw_memory_plan(**sizes, mesh_shape=(side, side), fft_grid=fft,
                                    band_tail_sets=sets)

    def peak(p):
        return next(s.peak_bytes for s in p.stages if s.name == "Band tail of W")
    names = [[s.name for s in plan(n).stages] for n in (0, 1)]
    assert names[1] == names[0][:2] + ["Band tail of W"] + names[0][2:]
    assert peak(plan(2)) > peak(plan(1))
    assert any(line.strip().startswith("Band tail of W") for line in memory_plan_lines(plan(1)))
    # The dense part shrinks with the ranks; the orbital tables are whole on each of them.
    large = (240, 240, 240)
    assert peak(plan(2, side=4)) < peak(plan(2))
    assert peak(plan(2, 4, large)) - peak(plan(2, 4)) == pytest.approx(
        peak(plan(2, 2, large)) - peak(plan(2, 2)))
