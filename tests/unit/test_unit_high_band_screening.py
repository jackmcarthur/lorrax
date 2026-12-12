"""Empty-band-free GN-PPM screening (``screening_high_band``): deck gates.

What would make these fail: a new key missing from ``_DEFAULTS`` (the deck
refuses it as unknown), a cross-key refusal that does not fire (the finite-band
W would be served under the completion's name), or a default that is not
``off`` (every existing deck would change).
"""
from __future__ import annotations

import pytest

from gw.gw_config import LorraxConfig


def _config(tmp_path, extra="", *, mode="gn_ppm"):
    path = tmp_path / "gw.in"
    path.write_text(f"[cohsex]\nsys_dim = 3\ncompute_mode = {mode}\n"
                    "number_bands = 30\nnval = 4\nncond = 4\n" + extra)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                       runtime_platform="cpu", print_fn=lambda *_a: None)


def test_high_band_keys_parse_default_off_and_refuse_by_name(tmp_path):
    base = _config(tmp_path)
    assert base.screening.high_band == "off" and base.sigma.high_band == "off"
    on = _config(tmp_path, "screening_high_band = Chebyshev\nhigh_band_tol = 1e-9\n"
                 "high_band_field_block = 16\nhigh_band_outer_max_iter = 7\n")
    assert on.screening.high_band == "chebyshev"
    assert on.screening.high_band_tol == 1e-9
    assert on.screening.high_band_field_block == 16
    assert on.screening.high_band_outer_max_iter == 7
    tail = _config(tmp_path, "screening_high_band = sternheimer\nsigma_high_band = zeta\n"
                   "use_band_extrapolation = false\n")
    assert tail.sigma.high_band == "zeta" and tail.screening.high_band == "sternheimer"

    refusals = {
        "screening_high_band = lanczos\n": "GATE screening_high_band_value",
        "screening_high_band = chebyshev\nsigma_high_band = gauss\n": "GATE sigma_high_band_value",
        "screening_high_band = chebyshev\nhigh_band_tol = 2\n": "GATE high_band_tol_range",
        "screening_high_band = chebyshev\nhigh_band_max_degree = 0\n":
            "GATE high_band_max_degree_range",
        "sigma_high_band = zeta\nuse_band_extrapolation = false\n":
            "GATE high_band_sigma_needs_screening",
        # The band-extrapolation default is ON for PPM: the tail must be turned
        # off explicitly, not silently double counted.
        "screening_high_band = chebyshev\nsigma_high_band = planewave\n":
            "GATE high_band_sigma_band_extrapolation",
        "screening_high_band = chebyshev\nscreening_diagrams = w_rpa_resolvent\n":
            "GATE high_band_diagrams",
        "screening_high_band = chebyshev\nqp_solver = self_consistent\n": "GATE high_band_sc",
        "screening_high_band = chebyshev\nocc_smearing_width_ry = 0.01\n": "GATE high_band_metal",
        "screening_high_band = chebyshev\nmc_average_placement = bgw\n":
            "GATE high_band_mc_average_placement",
    }
    for extra, gate in refusals.items():
        with pytest.raises(ValueError, match=gate):
            _config(tmp_path, extra)
    with pytest.raises(ValueError, match="GATE high_band_mode"):
        _config(tmp_path, "screening_high_band = chebyshev\n", mode="cohsex")
