"""Quasiparticle states of the filled and of the empty bands, each kind for itself.

    python -m bse.qp_apart sigma_mnk.h5 sigma_apart.h5 --occupied 543

The BSE excites the determinant of the filled DFT bands, whose energy the RPA gives.  A GW run diagonalizes ``H_QP`` over
all bands of its window.  While the GW gap is large, the eigenstates keep to filled or to empty bands.  Next to a
crossing of the two they do not: a filled level 0.1 eV below an empty one with 0.03 eV between them mixes by 5 %, the
excitons belong to another determinant than the ground state, and their energies follow the mixing.  This tool writes a
copy of the file with the two diagonal blocks of ``H_QP`` diagonalized instead, for ``qp_rotations_file``.  The block
between them, which would mix the determinant with its own excitations, is kept in ``qp_rotations/between`` (Ry): the
forces need it (:func:`gw.forces.active.across_the_gap`).
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np

GROUP = "qp_rotations"


def apart(u: np.ndarray, energy: np.ndarray, filled: int) -> tuple:
    """``(u, energy, between)`` from ``<band|state>`` ``(n_k, n, n)``, the energies, and the number of filled bands."""
    h = (u * energy[:, None, :]) @ np.conj(np.swapaxes(u, 1, 2))
    h = 0.5 * (h + np.conj(np.swapaxes(h, 1, 2)))
    states, levels, between = np.zeros_like(h), np.zeros(energy.shape), h.copy()
    for kind in (slice(0, filled), slice(filled, h.shape[1])):
        levels[:, kind], states[:, kind, kind] = np.linalg.eigh(h[:, kind, kind])
        between[:, kind, kind] = 0.0
    return states, levels, between


def write(source: str, target: str, occupied: int) -> tuple:
    """Copy ``source`` to ``target`` with the states apart; the gap and the largest mixing of filled bands before it."""
    from file_io.commit_state import open_h5_settled
    from file_io.restart_bundle import read_qp_rotations_artifact
    made, staging = read_qp_rotations_artifact(source), f"{target}.part"
    u, energy, filled = made["U_mnk"], np.asarray(made["E_qp_nk_rydberg"], float), int(occupied) - int(made["band_range"][0])
    if not 0 < filled < u.shape[1]:
        raise ValueError(f"GATE qp_apart: got: {occupied} filled bands; want: the last one inside the window of {source}; "
                         "why: nothing is to be separated; fix: --occupied counts from band 1.")
    states, levels, between = apart(u, energy, filled)
    shutil.copyfile(source, staging)
    try:
        with open_h5_settled(staging, "a") as f:
            group = f[GROUP]
            if group["U_mnk"].shape != u.shape:
                raise ValueError(f"GATE qp_apart: got: {source} with irreducible k points only; want: every k point; why: the "
                                 "forces do not unfold the block between filled and empty bands; fix: nosym, noinv in the WFN.")
            group["U_mnk"][...], group["E_qp_nk_rydberg"][...], group["E_qp_nk_hartree"][...] = states, levels, 0.5 * levels
            if "between" in group:
                del group["between"]
            group["between"] = between
        os.replace(staging, target)
    except BaseException:
        if os.path.exists(staging):
            os.unlink(staging)
        raise
    return float(levels[:, filled:].min() - levels[:, :filled].max()), float((np.abs(u[:, :filled, filled:]) ** 2).sum(1).max())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", help="sigma_mnk.h5 of a GW run")
    parser.add_argument("target", help="the new file, for qp_rotations_file")
    parser.add_argument("--occupied", type=int, required=True, help="number of filled bands")
    args = parser.parse_args(argv)
    gap, mixed = write(args.source, args.target, args.occupied)
    print(f"{args.target}: gap {gap * 13.605693123:.3f} eV; before, an empty state had up to {mixed:.2%} of filled bands")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
