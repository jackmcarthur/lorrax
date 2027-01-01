"""``band_tail_indicators.dat``: the file, and what the second stage of the band tail puts into it."""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from common.units import RYD_TO_EV
from file_io.sigma_output import write_band_tail_indicators
from gw import band_tail


def _read(path):
    rows, k = {}, -1
    for line in open(path):
        if line.startswith("k-point"):
            k += 1
        if line.startswith("n="):
            f = dict(x.split("=") for x in re.sub(r"=\s+", "=", line).split())
            n = int(f.pop("n"))
            rows[k, n] = {a: float(c) for a, c in f.items()}
    return rows


def test_indicator_file_has_one_row_per_state_and_only_the_columns_given(tmp_path):
    rng = np.random.default_rng(5)
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    energy, closure, spread, outside = (rng.standard_normal((2, 3)) for _ in range(4))
    path = tmp_path / "band_tail_indicators.dat"
    write_band_tail_indicators(str(path), kpts, energy, closure, spread, outside)
    rows = _read(path)
    assert sorted(rows) == [(k, n) for k in range(2) for n in range(3)]
    for (k, n), row in rows.items():
        assert set(row) == {"Eo", "sigC_omitted", "half_distance", "outside"}
        np.testing.assert_allclose(
            [row["Eo"], row["sigC_omitted"], row["half_distance"], row["outside"]],
            [energy[k, n], closure[k, n], spread[k, n], outside[k, n]], atol=5.1e-8)
    assert sum(line.startswith("# kcrys") for line in open(path)) == 2
    write_band_tail_indicators(str(path), kpts, energy, closure, None, outside)     # four moments: no second estimate
    assert all(set(row) == {"Eo", "sigC_omitted", "outside"} for row in _read(path).values())
    write_band_tail_indicators(str(path), kpts, energy, closure, spread, None)      # no outside term
    assert all(set(row) == {"Eo", "sigC_omitted", "half_distance"} for row in _read(path).values())


def test_report_takes_the_outside_term_out_of_the_closure_and_names_the_band_edges(tmp_path):
    """The run's band-diagonal term is closure plus outside term; the file's ``sigC_omitted`` is the closure alone, the
    mean of its two estimates ``sigC_omitted -+ half_distance``.  Full zone of four k points, a wedge of two."""
    rng = np.random.default_rng(7)
    energy = np.array([[-0.5, 0.10, 0.45, 0.9], [-0.4, 0.20, 0.60, 1.0]])[[0, 1, 1, 0]]      # Ry; full zone
    occupation = (np.arange(4) < 2)[None] * np.ones((4, 1))
    lower, upper, outside = (rng.standard_normal((2, 4))[[0, 1, 1, 0]] * 1.0e-3 for _ in range(3))
    used = 0.5 * (lower + upper) + outside                           # what the run adds to Sigma_c
    sym = SimpleNamespace(kirr_fullids=np.array([0, 1]), unfolded_kpts=np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]]))
    tail = SimpleNamespace(
        crystal=SimpleNamespace(levels=SimpleNamespace(energy=energy, occupation=occupation),
                                blocks=SimpleNamespace(wfn=None)),
        n_external=4, receipt={})
    path = tmp_path / band_tail.INDICATOR_FILE
    out = band_tail._report_indicators(
        tail, dict(spread=0.5 * (upper - lower), outside=outside), used, sym, str(path))
    rows = _read(path)
    for k in range(2):
        for n in range(4):
            row = rows[k, n]
            np.testing.assert_allclose(row["sigC_omitted"] - row["half_distance"], RYD_TO_EV * lower[k, n], atol=1.1e-7)
            np.testing.assert_allclose(row["sigC_omitted"] + row["half_distance"], RYD_TO_EV * upper[k, n], atol=1.1e-7)
            np.testing.assert_allclose(row["sigC_omitted"] + row["outside"], RYD_TO_EV * used[k, n], atol=1.1e-7)
            np.testing.assert_allclose(row["Eo"], RYD_TO_EV * energy[k, n], atol=5.1e-8)
    edges = tail.receipt["indicators"]
    assert (edges["valence edge"]["k"], edges["valence edge"]["band"]) == (1, 2)        # 0.20 Ry, the highest filled
    assert (edges["conduction edge"]["k"], edges["conduction edge"]["band"]) == (0, 3)  # 0.45 Ry, the lowest empty
    np.testing.assert_allclose(edges["valence edge"]["spread_mev"],
                               1000.0 * RYD_TO_EV * 0.5 * (upper - lower)[1, 1], atol=1.0e-3)
    np.testing.assert_allclose(out["outside_ev"], RYD_TO_EV * outside[:2], atol=1.0e-15)
    # Without the outside term the closure is the run's term itself, and the column is left out.
    band_tail._report_indicators(tail, dict(spread=0.5 * (upper - lower)), 0.5 * (lower + upper), sym, str(path))
    assert all(set(row) == {"Eo", "sigC_omitted", "half_distance"} for row in _read(path).values())
    assert "outside_mev" not in tail.receipt["indicators"]["valence edge"]


def test_deck_key_switches_the_indicators_off_and_is_on_by_default(tmp_path):
    """``band_tail_indicators`` is read under ``[gw]``, defaults to true with ``sigma_band_tail`` and takes no string."""
    import pytest
    from common.deck_toml import read_lorrax_input
    from gw.gw_config import LorraxConfig, band_tail_identity

    def deck(line: str):
        path = tmp_path / "tail.in"
        path.write_text(
            '[system]\ncoulomb_truncation = "none"\n[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
            'number_bands = 60\nnval = 4\nncond = 4\nw_band_tail = true\nsigma_band_tail = true\n'
            f'band_tail_outside = true\nband_tail_moments = 5\n{line}\n', encoding="utf-8")
        return str(path)

    on = LorraxConfig.from_input_file(deck(""), resolve_hardware=False, print_fn=lambda *a: None)
    off = LorraxConfig.from_input_file(deck("band_tail_indicators = false"), resolve_hardware=False, print_fn=lambda *a: None)
    assert on.sigma.band_tail_indicators is True and off.sigma.band_tail_indicators is False
    assert read_lorrax_input(deck("band_tail_indicators = false"))["band_tail_indicators"] is False
    assert band_tail_identity(on) == band_tail_identity(off)          # an output: no stored model depends on it
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        read_lorrax_input(deck('band_tail_indicators = "no"'))
