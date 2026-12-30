"""Filled levels of the DFT start that GW sees at another energy: the deck key ``level_shift``.

PBE can put a localized filled level so high that the start has hardly a gap, although its density and orbitals are
sound.  It can even lie above empty levels: then the WFN lists the filled bands first, and the energies in it do not
ascend.  ``level_shift`` leaves density and orbitals alone and moves the energies of blocks of filled bands in ``G`` and
``W``, as if the start had the additional operator ``sum_i |i> d_i <i|``.  ``H_QP = T + V_ion + V_H + Sigma`` does not
contain it.

The bands above the stored ones are all bands minus the stored ones.  There the stored bands are eigenstates of the DFT
Hamiltonian, and the shift is taken off again (:func:`dft_energies`).  Velocities are those of the DFT Hamiltonian, so
the dipoles ``v / (e_m - e_n)`` of the shifted levels come out too small.
"""
from __future__ import annotations

import numpy as np

from common.units import RYD_TO_EV

#: Levels closer than this (Ry) count as one.
_SAME_LEVEL = 1.0e-4


def parse(text: str, n_filled: int) -> np.ndarray:
    """``"540-541: -1.0, 542-543: -2.0"`` (bands from 1, eV) as Ry for every filled band."""
    out = np.zeros(int(n_filled))
    for part in filter(None, (p.strip() for p in str(text).split(","))):
        try:
            bands, value = part.split(":")
            lo, several, hi = bands.strip().partition("-")
            lo, hi, value = int(lo), int(hi if several else lo), float(value)
        except ValueError:
            lo, hi, value = 0, 0, 0.0
        if not (1 <= lo <= hi <= n_filled and np.isfinite(value)):
            raise ValueError(
                f"GATE level_shift: got: {part!r}; want: blocks 'first-last: eV' of filled bands, 1 to {n_filled}; why: "
                "the omitted bands are empty bands, and those keep their DFT energies; fix: for example "
                f"'{n_filled - 1}-{n_filled}: -2.0'.")
        out[lo - 1:hi] = value / RYD_TO_EV
    return out


def shift_levels(wfn, text: str) -> None:
    """Give the reader ``wfn`` the moved energies, and keep ``wfn.level_shift`` ``(bands,)`` in Ry and ``wfn.file_energies``."""
    if not str(text or "").strip():
        return
    energy, filled = np.array(wfn.energies, float), np.asarray(wfn.occs) > 0.5
    n = int(filled.any(axis=(0, 1)).sum())
    if not np.all(filled == (np.arange(energy.shape[-1]) < n)):
        raise ValueError("GATE level_shift: got: partly filled bands; want: an insulator; why: a level that crosses the "
                         "Fermi energy is not a filled one; fix: no level_shift.")
    shift = np.pad(parse(text, n), (0, energy.shape[-1] - n))
    moved, ends = energy + shift, np.flatnonzero(np.diff(shift[:n]) != 0.0)
    if ends.size and np.abs(np.diff(energy, axis=-1)[..., ends]).min() < _SAME_LEVEL:
        raise ValueError("GATE level_shift: got: blocks that cut a degenerate level; want: whole levels; why: the start "
                         "would lose its symmetry; fix: other blocks.")
    wfn.file_energies, wfn.energies, wfn.level_shift = wfn.energies, moved, shift
    wfn.vbm = float(moved[..., :n].max())
    wfn.efermi = 0.5 * (wfn.vbm + wfn.cbm)


def dft_energies(wfn, energy) -> np.ndarray:
    """``energy`` ``(n_k, n)`` of the lowest bands without the shift."""
    shift, energy = getattr(wfn, "level_shift", None), np.asarray(energy, float)
    if shift is None:
        return energy
    n = min(len(shift), energy.shape[1])
    return energy - np.pad(shift[:n], (0, energy.shape[1] - n))
