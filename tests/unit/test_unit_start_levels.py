"""The deck key ``level_shift``: filled levels of the DFT start at another energy in G and W."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from common.units import RYD_TO_EV
from gw.start_levels import dft_energies, parse, shift_levels


def _wfn(energy_ev, n_filled):
    energy = np.asarray(energy_ev, float)[None] / RYD_TO_EV                     # (spin, k, band)
    occ = np.broadcast_to((np.arange(energy.shape[-1]) < n_filled) * 1.0, energy.shape)
    energy.flags.writeable = False
    return NS(energies=energy, occs=occ, vbm=float(energy[..., :n_filled].max()), cbm=float(energy[..., n_filled:].min()))


def test_blocks_of_filled_bands():
    np.testing.assert_allclose(parse("2-3: -2.0, 5:1", 5) * RYD_TO_EV, [0, -2, -2, 0, 1], atol=1e-12)
    for text in ("4-6: -1", "0-1: -1", "3-2: -1", "a: 1", "2-: 1", "2-3", "1: nan", "1: inf", "1: -inf"):
        with pytest.raises(ValueError, match="GATE level_shift"):
            parse(text, 5)


def test_a_filled_level_above_an_empty_one_moves_below_it():
    """Bands 3 and 4 are filled and lie above the empty band 5, as the closed shell of a defect can in PBE."""
    file = [[0.0, 1.0, 6.0, 6.1, 4.0, 6.3], [0.1, 0.9, 5.9, 6.0, 4.1, 6.4]]
    wfn = _wfn(file, 4)
    before = wfn.energies
    shift_levels(wfn, "3-4: -3.0")
    np.testing.assert_allclose(wfn.energies[0, 0] * RYD_TO_EV, [0.0, 1.0, 3.0, 3.1, 4.0, 6.3], atol=1e-12)
    assert wfn.file_energies is before                                           # what the fingerprint of the file needs
    assert wfn.vbm * RYD_TO_EV == pytest.approx(3.1) and wfn.efermi == pytest.approx(0.5 * (wfn.vbm + wfn.cbm))
    # The sums over the omitted bands get the DFT energies back, also with fewer or padded bands.
    np.testing.assert_allclose(dft_energies(wfn, wfn.energies[0]), before[0], atol=1e-14)
    np.testing.assert_allclose(dft_energies(wfn, wfn.energies[0][:, :3]), before[0][:, :3], atol=1e-14)
    padded = np.pad(wfn.energies[0], ((0, 0), (0, 2)), constant_values=9.0)
    np.testing.assert_allclose(dft_energies(wfn, padded), np.pad(before[0], ((0, 0), (0, 2)), constant_values=9.0), atol=1e-14)


def test_nothing_happens_without_the_key_and_refusals():
    wfn = _wfn([[0.0, 1.0, 1.0, 4.0]], 3)
    before = wfn.energies
    shift_levels(wfn, "")
    assert wfn.energies is before and not hasattr(wfn, "level_shift")
    np.testing.assert_array_equal(dft_energies(wfn, before[0]), before[0])
    with pytest.raises(ValueError, match="degenerate"):
        shift_levels(wfn, "3: -1.0")
    wfn.occs = np.array([[[1.0, 0.0, 1.0, 0.0]]])
    with pytest.raises(ValueError, match="insulator"):
        shift_levels(wfn, "1: -1.0")
