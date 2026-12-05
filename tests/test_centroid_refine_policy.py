"""Host-side policy of the Coulomb refinement (no device): occupations and fractional translations.

``refine_stage.occupied_count`` takes an occupation within ``OCC_TOL`` (1e-6) of 0 or 1 as empty or filled, as GW's
insulator test does, and refuses smeared or k-dependent filling; ``refine_stage.exact_translations`` snaps a
translation the space-group finder accepted (within 1e-6 of a small fraction) to that fraction, because the point
lattice needs translations to a hundredth of a step (2e-8 at 484000 points).
"""
import numpy as np
import pytest

from centroid.refine_stage import OCC_TOL, exact_translations, occupied_count


def test_occupations_within_gw_tolerance_count_as_filled():
    occ = np.zeros((4, 8))
    occ[:, :3] = 1.0 - 3e-9                     # a smeared insulator's edge, insulating for GW
    occ[:, 3:] = 2e-10
    assert occupied_count(occ) == 3
    occ[1, 2] = 1.0 - 10 * OCC_TOL              # a partly filled band at one k: a metal
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        occupied_count(occ)


def test_translations_snapped_to_exact_fractions():
    tau = np.array([[0.5 + 5e-8, 1 / 3 + 3e-7, 0.123456], [0.25, 0.0, 0.75 - 2e-6]])
    got = exact_translations(tau)
    assert got[0, 0] == 0.5 and got[0, 1] == 1 / 3 and got[1, 0] == 0.25 and got[1, 1] == 0.0
    assert got[0, 2] == 0.123456 and got[1, 2] == 0.75 - 2e-6      # not a small fraction / too far: unchanged
    assert np.array_equal(exact_translations(got), got)
