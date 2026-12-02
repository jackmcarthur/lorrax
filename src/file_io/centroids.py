"""Centroid-coordinate loading behind one format and symmetry entry point.

The text file contains fractional crystal coordinates.  This module owns the
one conversion from those coordinates to the integer FFT-grid rows consumed by
the ISDF kernels.  Orbit closure itself remains the responsibility of the
``symmetry_maps`` service: :func:`load_centroid_basis` calls its public
measurement and returns the resulting structured verdict without printing or
choosing an IBZ/full-BZ policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from symmetry_maps import CentroidClosureVerdict


@dataclass(frozen=True)
class LoadedCentroids:
    """One loaded ISDF centroid basis and its canonical closure verdict.

    ``centroids_frac`` records the coordinates as written;
    ``centroid_indices`` records the periodically wrapped integer FFT-grid
    points the physics actually consumes.  ``closure`` is a
    ``symmetry_maps.CentroidClosureVerdict`` measured on those consumed grid
    points.  Keeping the verdict structured lets each driver render it in its
    own report without putting presentation or q-grid policy in file I/O.
    """

    path: str
    centroids_frac: np.ndarray
    centroid_indices: np.ndarray
    n_rmu: int
    source_n_rmu: int
    closure: CentroidClosureVerdict

    @property
    def orbit_closed(self) -> bool:
        """Whether every spatial symmetry maps the loaded set onto itself."""
        return bool(self.closure.closed)


def _read_centroid_coordinates(centroids_file: str) -> np.ndarray:
    """Read and validate one fractional-coordinate table."""
    with open(centroids_file, "r", encoding="utf-8") as stream:
        if not any(line.strip() and not line.lstrip().startswith("#")
                   for line in stream):
            raise ValueError(f"Centroid file {centroids_file} is empty.")
    centroids_frac = np.loadtxt(centroids_file, ndmin=2)
    centroids_frac = np.asarray(centroids_frac, dtype=np.float64)
    if centroids_frac.ndim != 2 or centroids_frac.shape[1] != 3:
        raise ValueError(
            f"Centroid file {centroids_file} must contain three fractional "
            f"coordinates per row; got shape {centroids_frac.shape}.")
    if centroids_frac.shape[0] == 0:
        raise ValueError(f"Centroid file {centroids_file} is empty.")
    if not np.isfinite(centroids_frac).all():
        raise ValueError(
            f"Centroid file {centroids_file} contains a non-finite "
            "coordinate.")
    return centroids_frac



class CentroidWindowDropsOccupiedError(ValueError):
    """A centroid pair-density window misses occupied bands."""


# Written by ``centroid.production_output.format_centroid_header``.
_PAIR_WINDOWS = re.compile(
    r"pair-density windows\s+left=\((\d+),\s*(\d+)\),\s*"
    r"right=\((\d+),\s*(\d+)\)")


def assert_windows_keep_occupied(left, right, n_occ, *, where):
    """Refuse pair-density windows that drop an occupied band.

    Owner rule (PAIRS audit, 2026-09-26): the left leg is every occupied
    state plus the Σ conduction window and the right leg every band in the
    sums, so both start at band 0 and reach ``n_occ``.
    """
    (l0, l1), (r0, r1) = (tuple(int(v) for v in left),
                          tuple(int(v) for v in right))
    n_occ = int(n_occ)
    if l0 > 0 or r0 > 0 or l1 < n_occ or r1 < n_occ:
        raise CentroidWindowDropsOccupiedError(
            f"CentroidWindowDropsOccupiedError: {where}: pair-density "
            f"windows left=({l0}, {l1}), right=({r0}, {r1}) drop occupied "
            f"bands of [0, {n_occ}).  Both windows must start at band 0 and "
            f"reach nocc={n_occ}; pairs of the dropped bands are otherwise "
            "never selected for.")


def read_centroid_pair_windows(centroids_file: str):
    """``(left, right)`` from the table's provenance header, or ``None``."""
    with open(centroids_file, "r", encoding="utf-8") as stream:
        for line in stream:
            if not line.lstrip().startswith("#"):
                break
            match = _PAIR_WINDOWS.search(line)
            if match:
                v = tuple(int(g) for g in match.groups())
                return (v[0], v[1]), (v[2], v[3])
    return None


def check_centroid_pair_windows(centroids_file, n_occ, zeta_left,
                                zeta_right):
    """Check a table's selection windows against the ζ-fit legs.

    Refuses (:class:`CentroidWindowDropsOccupiedError`) when the windows drop
    an occupied band.  Returns a one-line warning when the table has no
    header, or when its windows stop short of the ζ legs without dropping an
    occupied band (the pre-2026-09-26 ``v_x_vc`` left leg ends at nocc,
    below the Σ conduction window).  Returns ``None`` when they cover them.
    Selection is a placement heuristic; the ζ fit itself trains on its own
    legs, which is why a short conduction window only warns.
    """
    windows = read_centroid_pair_windows(centroids_file)
    if windows is None:
        return (f"centroid file {centroids_file} has no 'pair-density "
                "windows' header, so its selection windows cannot be "
                "checked against the ζ fit.  Regenerate it with "
                "centroid.kmeans_cli -i <deck>.")
    left, right = windows
    assert_windows_keep_occupied(
        left, right, n_occ, where=f"centroid file {centroids_file}")
    gaps = [f"{name}=({lo}, {hi}) ends below the ζ {name} leg's top {top}"
            for name, (lo, hi), top in (("left", left, int(zeta_left[1])),
                                        ("right", right, int(zeta_right[1])))
            if hi < top]
    if not gaps:
        return None
    return (f"centroid file {centroids_file}: selection window "
            + "; ".join(gaps) + ".  The ζ fit still trains on "
            f"left={tuple(zeta_left)} x right={tuple(zeta_right)}; for best "
            "placement regenerate the centroids with "
            "centroid.kmeans_cli -i <deck>.")

def _centroid_grid_indices(
    centroids_frac: np.ndarray,
    fft_grid: tuple[int, int, int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(validated_grid, periodically_wrapped_integer_rows)``."""
    grid = np.asarray(fft_grid, dtype=np.int64)
    if grid.shape != (3,) or np.any(grid <= 0):
        raise ValueError(
            f"fft_grid must contain three positive extents; got "
            f"{grid.tolist()}.")
    indices = np.rint(centroids_frac * grid[None, :]).astype(np.int64)
    indices = np.mod(indices, grid[None, :])
    return grid, indices


def validate_centroid_selection(selection, n_parent: int) -> np.ndarray:
    """Validate one ordered parent-to-child centroid row selection."""
    idx = np.asarray(selection)
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise ValueError(
            "centroid selection must be a one-dimensional integer row list; "
            f"got shape={idx.shape}, dtype={idx.dtype}.")
    idx = idx.astype(np.int64, copy=False)
    if idx.size == 0:
        raise ValueError("centroid selection may not be empty.")
    if int(idx.min()) < 0 or int(idx.max()) >= int(n_parent):
        raise ValueError(
            "centroid selection escapes its parent table: "
            f"min/max={int(idx.min())}/{int(idx.max())}, parent rows="
            f"{int(n_parent)}.")
    if np.unique(idx).size != idx.size:
        raise ValueError(
            "centroid selection contains duplicate parent rows; the child "
            "basis must be a strict ordered subset.")
    return idx


def load_centroids(
    centroids_file: str,
    fft_grid: tuple[int, int, int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load centroid coordinates and convert them to periodic FFT-grid rows.

    This is the compatibility surface for consumers that do not hold a
    ``SymMaps`` yet.  Drivers that already constructed the canonical symmetry
    object should use :func:`load_centroid_basis` and retain its closure
    verdict.
    """
    centroids_frac = _read_centroid_coordinates(centroids_file)
    # The rows index the centroid lattice the file declares (header line
    # "centroid lattice: M1 M2 M3"), else the FFT box (common.centroid_lattice).
    from common.centroid_lattice import (
        centroid_lattice, note_box_table, read_lattice_header,
        set_centroid_lattice)
    declared = read_lattice_header(centroids_file)
    box = tuple(int(v) for v in np.asarray(fft_grid).reshape(3))
    if declared == box:
        declared = None                   # the FFT box named as the lattice declares nothing
    set_centroid_lattice(declared)
    note_box_table(fft_grid)
    lattice = centroid_lattice(fft_grid)
    if declared is None and tuple(lattice) != box and any(
            m % n for m, n in zip(lattice, box)):
        raise ValueError(
            f"GATE centroid_lattice_single: got: {centroids_file} with FFT-box points "
            f"(box {box}) in a run whose centroid lattice is {tuple(lattice)}; want: every "
            "centroid table of a run on one lattice, or a lattice that is a multiple of "
            "the FFT box; why: box points that are not lattice points would be moved to "
            "the nearest lattice point without notice; fix: select both tables with the "
            "same --centroid-lattice.")
    if declared is None and tuple(lattice) != box:
        # Box points read on a lattice that is a multiple of the box: through
        # the box cells, which is exact whatever the text precision.
        _grid, cells = _centroid_grid_indices(centroids_frac, box)
        centroid_indices = cells * (np.asarray(lattice, dtype=np.int64)
                                    // np.asarray(box, dtype=np.int64))[None, :]
    else:
        _grid, centroid_indices = _centroid_grid_indices(centroids_frac, lattice)
    if declared is not None:
        scaled = centroids_frac * np.asarray(lattice, dtype=np.float64)[None, :]
        residue = float(np.max(np.abs(scaled - np.rint(scaled))))
        if residue > 1.0e-3:
            raise ValueError(
                f"GATE centroid_lattice_rows: got: {centroids_file} declaring the centroid "
                f"lattice {tuple(lattice)} with a coordinate {residue:.3g} lattice steps "
                "away from a lattice point; want: coordinates that are multiples of 1/M "
                "(the selector writes 12 decimals); why: rounding such a coordinate picks "
                "a lattice point the file did not name; fix: regenerate the table, or "
                "remove the 'centroid lattice' header line if the points are FFT-box cells.")
    return centroids_frac, centroid_indices, int(centroids_frac.shape[0])


def load_centroid_basis(
    centroids_file: str,
    fft_grid: tuple[int, int, int] | np.ndarray,
    *,
    sym,
    selection=None,
) -> LoadedCentroids:
    """Load centroids and measure orbit closure with the canonical service.

    ``sym`` must be the run's existing ``symmetry_maps.SymMaps``.  This
    function never constructs a second symmetry table and never refuses only
    because a legacy centroid set is not closed: non-closure is a structured
    fact consumed by reporting and by the separate q-grid policy resolver.
    Malformed coordinate/grid inputs still raise at the loading boundary.
    """
    centroids_frac, centroid_indices, source_n_rmu = load_centroids(
        centroids_file, fft_grid)
    if selection is not None:
        selection = validate_centroid_selection(selection, source_n_rmu)
        centroids_frac = centroids_frac[selection]
        centroid_indices = centroid_indices[selection]
    n_rmu = int(centroid_indices.shape[0])
    from common.centroid_lattice import centroid_lattice
    grid = np.asarray(centroid_lattice(fft_grid), dtype=np.int64).reshape(3)

    # Import through the service's public API, never through an implementation
    # submodule.  Measure the grid rows the kernels consume rather than the
    # rounded text spellings, matching ``resolve_qgrid_symmetry`` exactly.
    from symmetry_maps import verify_centroid_orbit_closure

    sym_matrices = np.asarray(sym.sym_matrices)
    n_sym = int(sym_matrices.shape[0])
    translations = np.asarray(sym.translations)
    if translations.ndim != 2 or translations.shape[1] != 3 \
            or int(translations.shape[0]) < n_sym:
        raise ValueError(
            "load_centroid_basis: SymMaps translations and spatial symmetry "
            f"rows disagree: sym_matrices={sym_matrices.shape}, "
            f"translations={translations.shape}.")
    consumed_frac = (
        centroid_indices.astype(np.float64) / grid[None, :].astype(np.float64))
    # A quarter of a lattice step at most: the default 1e-5 is five steps of a
    # fine centroid lattice and could not tell a closed set from a shifted one.
    closure = verify_centroid_orbit_closure(
        consumed_frac,
        sym_matrices,
        tnp=translations[:n_sym],
        tol=min(1.0e-5, 0.25 / float(np.max(grid))),
    )
    return LoadedCentroids(
        path=os.path.abspath(centroids_file),
        centroids_frac=centroids_frac,
        centroid_indices=centroid_indices,
        n_rmu=n_rmu,
        source_n_rmu=source_n_rmu,
        closure=closure,
    )
