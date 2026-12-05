"""The centroid file behind one format, one reader, one writer.

A centroid is a point ``u = (n1/M1, n2/M2, n3/M3)`` in crystal coordinates: an
integer **row** ``n`` on a **lattice** ``M``.  The rows and their lattice
travel together (:class:`LoadedCentroids`); ``lattice == fft_grid`` is the
case of points on the wavefunction FFT box.  This module owns the file format
(:func:`read_centroid_header`, :func:`read_centroid_table`,
:func:`write_centroid_file`) and the one conversion between rows and
positions (:func:`rows_to_frac`, :func:`frac_to_rows`).

Two row spellings, told apart by the header:

* no ``centroid lattice`` line: fractional coordinates ``%.6f`` of points on
  the FFT box, rounded to its cells on reading;
* ``# centroid lattice: M1 M2 M3``: every row three exact rationals
  ``n1/M1 n2/M2 n3/M3``.  Lossless on any lattice, and a reader that expects
  fractional numbers fails on the first ``/`` rather than rounding the points
  onto box cells.

Orbit closure itself remains the responsibility of the ``symmetry_maps``
service: :func:`load_centroid_basis` calls its public measurement and returns
the resulting structured verdict without printing or choosing an IBZ/full-BZ
policy.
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

    ``centroid_indices`` ``(n_rmu, 3)`` int64 are the rows the physics
    consumes, on ``lattice`` ``(M1, M2, M3)``: centroid ``mu`` sits at
    ``centroid_indices[mu] / lattice`` in crystal coordinates.  They are
    FFT-box cells exactly when ``lattice`` equals the FFT grid, which is the
    case for every file without a ``centroid lattice`` header line.
    ``centroids_frac`` records the coordinates as written (``rows / lattice``
    for a lattice file).  ``closure`` is a
    ``symmetry_maps.CentroidClosureVerdict`` measured on the consumed points.
    Keeping the verdict structured lets each driver render it in its own
    report without putting presentation or q-grid policy in file I/O.
    """

    path: str
    centroids_frac: np.ndarray
    centroid_indices: np.ndarray
    lattice: tuple[int, int, int]
    n_rmu: int
    source_n_rmu: int
    closure: CentroidClosureVerdict

    @property
    def orbit_closed(self) -> bool:
        """Whether every spatial symmetry maps the loaded set onto itself."""
        return bool(self.closure.closed)


#: Largest lattice extent per axis: flat keys ``(n1 M2 + n2) M3 + n3`` stay
#: below 2**63 in the symmetry tables.
MAX_LATTICE_EXTENT = (1 << 21) - 1


def _lattice(lattice, name: str = "lattice") -> tuple[int, int, int]:
    """``lattice`` as three validated Python ints."""
    grid = np.asarray(lattice, dtype=np.int64)
    if grid.shape != (3,) or np.any(grid <= 0):
        raise ValueError(
            f"{name} must contain three positive extents; got "
            f"{grid.tolist()}.")
    return tuple(int(v) for v in grid)


def rows_to_frac(rows, lattice) -> np.ndarray:
    """Crystal coordinates ``u = n / M`` of lattice rows.

    ``rows`` ``(n, 3)`` integer, ``lattice`` ``(M1, M2, M3)``; returns
    ``(n, 3)`` float64 in ``[0, 1)``.  Cartesian positions are ``u @ avec``.
    """
    return (np.asarray(rows).astype(np.float64)
            / np.asarray(_lattice(lattice), dtype=np.float64)[None, :])


def frac_to_rows(frac, lattice) -> np.ndarray:
    """Nearest lattice rows ``n = rint(u M) mod M`` of crystal coordinates.

    ``frac`` ``(n, 3)`` float64, ``lattice`` ``(M1, M2, M3)``; returns
    ``(n, 3)`` int64 in ``[0, M)``.  Inverse of :func:`rows_to_frac` on rows.
    """
    grid = np.asarray(_lattice(lattice), dtype=np.int64)
    rows = np.rint(np.asarray(frac, dtype=np.float64) * grid[None, :])
    return np.mod(rows.astype(np.int64), grid[None, :])


def refuse_lattice_rows(lattice, fft_grid, who: str) -> None:
    """Refuse centroid rows off the FFT box in a consumer that reads box cells."""
    lattice, box = _lattice(lattice), _lattice(fft_grid, "fft_grid")
    if lattice != box:
        raise ValueError(
            f"GATE centroid_lattice_unported: got: {who} with centroid rows on "
            f"the lattice {lattice} (FFT box {box}); want: rows that are "
            "FFT-box cells (lattice == FFT box); why: this consumer turns "
            "rows into positions with the FFT box and would place every "
            "centroid wrongly; fix: give it a centroid file without a "
            "'centroid lattice' header line.")


def refuse_lattice_file(centroids_file: str, who: str) -> None:
    """Refuse a centroid file with a lattice line in a reader of box points."""
    lattice = read_centroid_header(centroids_file)[1]
    if lattice is not None:
        raise ValueError(
            f"GATE centroid_lattice_unported: got: {who} reading "
            f"{centroids_file}, whose rows lie on the lattice {lattice}; want: "
            "a file of FFT-box points; why: this reader takes the rows for "
            "fractional coordinates of box cells; fix: give it a centroid "
            "file without a 'centroid lattice' header line.")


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


_LATTICE_NAMED = re.compile(r"#\s*centroid\s+lattice", re.IGNORECASE)
_LATTICE_LINE = re.compile(r"#\s*centroid lattice:\s*(\d+)\s+(\d+)\s+(\d+)")
_LATTICE_ROW = re.compile(r"(\d+)/(\d+)\s+(\d+)/(\d+)\s+(\d+)/(\d+)")


def read_centroid_header(centroids_file: str):
    """Scan the comment header of a centroid file once.

    Returns ``(pair_windows, lattice)``: the selection windows
    ``((l0, l1), (r0, r1))`` or ``None``, and ``(M1, M2, M3)`` of the
    ``centroid lattice`` line or ``None`` for a file of FFT-box points.
    Refuses a line that names the centroid lattice without declaring it as
    ``# centroid lattice: M1 M2 M3``: left unread, the rows below it would be
    taken for FFT-box points.
    """
    windows = lattice = None
    with open(centroids_file, "r", encoding="utf-8") as stream:
        for line in stream:
            text = line.strip()
            if not text:
                continue
            if not text.startswith("#"):
                break
            match = _PAIR_WINDOWS.search(text)
            if match and windows is None:
                v = tuple(int(g) for g in match.groups())
                windows = (v[0], v[1]), (v[2], v[3])
            if not _LATTICE_NAMED.match(text):
                continue
            match = _LATTICE_LINE.fullmatch(text)
            extents = tuple(int(g) for g in match.groups()) if match else ()
            if lattice is not None or not match or not all(
                    1 <= m <= MAX_LATTICE_EXTENT for m in extents):
                raise ValueError(
                    f"GATE centroid_lattice_header: got: {centroids_file} with "
                    f"the header line {text!r}; want: one line '# centroid "
                    "lattice: M1 M2 M3' with three integers in [1, "
                    f"{MAX_LATTICE_EXTENT}]; why: a lattice line that is not "
                    "read would leave the rows to be taken for FFT-box points; "
                    "fix: regenerate the file with centroid.kmeans_cli.")
            lattice = extents
    return windows, lattice


def read_centroid_pair_windows(centroids_file: str):
    """``(left, right)`` from the table's provenance header, or ``None``."""
    return read_centroid_header(centroids_file)[0]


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


def _read_lattice_rows(centroids_file: str, lattice) -> np.ndarray:
    """Rows ``(n, 3)`` int64 of a lattice file: exact, in range, distinct."""
    with open(centroids_file, "r", encoding="utf-8") as stream:
        data = [line.strip() for line in stream
                if line.strip() and not line.lstrip().startswith("#")]
    if not data:
        raise ValueError(f"Centroid file {centroids_file} is empty.")
    grid = np.asarray(lattice, dtype=np.int64)
    matches = [_LATTICE_ROW.fullmatch(line) for line in data]
    bad = next((i for i, m in enumerate(matches) if m is None), None)
    if bad is None:
        table = np.array([m.groups() for m in matches], dtype=np.int64)
        rows, den = table[:, 0::2], table[:, 1::2]
        off = np.any((den != grid[None, :]) | (rows >= grid[None, :]), axis=1)
        bad = int(np.argmax(off)) if off.any() else None
    if bad is not None:
        raise ValueError(
            f"GATE centroid_lattice_rows: got: {centroids_file} declaring the "
            f"centroid lattice {tuple(lattice)} with the row {data[bad]!r}; "
            "want: every row as 'n1/M1 n2/M2 n3/M3' with the declared M and "
            "0 <= n < M; why: any other row names a point that is not on the "
            "declared lattice, and rounding it would move the centroid; fix: "
            "write the file with file_io.centroids.write_centroid_file.")
    _refuse_duplicate_rows(rows, centroids_file)
    return rows


def _refuse_duplicate_rows(rows: np.ndarray, where: str) -> None:
    unique, count = np.unique(rows, axis=0, return_counts=True)
    if unique.shape[0] != rows.shape[0]:
        raise ValueError(
            f"GATE centroid_rows_duplicate: got: {where} with the row "
            f"{unique[np.argmax(count)].tolist()} {int(count.max())} times; "
            "want: distinct centroid rows; why: two centroids at one point "
            "make the ISDF fit singular; fix: regenerate the centroid set.")


def read_centroid_table(
    centroids_file: str,
    fft_grid: tuple[int, int, int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]:
    """Read a centroid file as rows on its lattice.

    Returns ``(centroids_frac, rows, lattice, n_rmu)``: ``rows`` ``(n_rmu, 3)``
    int64 on ``lattice``; ``centroids_frac`` ``(n_rmu, 3)`` float64 as written
    (``rows / lattice`` for a lattice file).  A file without a
    ``centroid lattice`` line holds points of the FFT box: its coordinates are
    rounded to the cells of ``fft_grid`` and ``lattice`` is that grid.
    """
    box = _lattice(fft_grid, "fft_grid")
    lattice = read_centroid_header(centroids_file)[1]
    if lattice is None:
        centroids_frac = _read_centroid_coordinates(centroids_file)
        rows, lattice = frac_to_rows(centroids_frac, box), box
    else:
        rows = _read_lattice_rows(centroids_file, lattice)
        centroids_frac = rows_to_frac(rows, lattice)
    return centroids_frac, rows, lattice, int(rows.shape[0])


def write_centroid_file(path: str, rows, lattice, fft_grid, *,
                        header: str) -> None:
    """Write centroid rows; the one writer of the centroid file.

    ``rows`` ``(n, 3)`` integer on ``lattice``; ``header`` is the provenance
    text (``centroid.production_output.format_centroid_header``).  Rows on
    the FFT box (``lattice == fft_grid``) are written as fractional
    coordinates ``%.6f`` with no lattice line; any other lattice adds the
    header line ``centroid lattice: M1 M2 M3`` and writes exact rationals
    ``n/M``.  Call on one process.
    """
    lattice, box = _lattice(lattice), _lattice(fft_grid, "fft_grid")
    table = np.asarray(rows)
    grid = np.asarray(lattice, dtype=np.int64)
    if (table.ndim != 2 or table.shape[1] != 3 or table.shape[0] == 0
            or table.dtype.kind not in "iu"
            or np.any(table < 0) or np.any(table >= grid[None, :])):
        raise ValueError(
            f"write_centroid_file: rows must be (n, 3) integers in [0, M) on "
            f"the lattice {lattice}; got shape {table.shape}, dtype "
            f"{table.dtype}.")
    if lattice == box:
        np.savetxt(path, rows_to_frac(table, box), header=header,
                   fmt="%.6f", delimiter=" ", comments="# ")
        return
    if max(lattice) > MAX_LATTICE_EXTENT:
        raise ValueError(
            f"write_centroid_file: lattice extents must not exceed "
            f"{MAX_LATTICE_EXTENT}; got {lattice}.")
    _refuse_duplicate_rows(table, f"write_centroid_file({path})")
    paired = np.stack([table.astype(np.int64),
                       np.broadcast_to(grid, table.shape)], axis=-1)
    np.savetxt(path, paired.reshape(-1, 6), fmt="%d/%d %d/%d %d/%d",
               header=header + "\ncentroid lattice: %d %d %d" % lattice,
               comments="# ")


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
    """Load centroid coordinates as periodic FFT-grid rows (box files only).

    The surface of consumers that read rows as FFT-box cells and hold no
    ``SymMaps``: ``(centroids_frac, centroid_indices, n_rmu)``.  A file on
    another lattice is refused here (:func:`refuse_lattice_rows`); consumers
    that carry the lattice use :func:`read_centroid_table` or
    :func:`load_centroid_basis`.
    """
    centroids_frac, centroid_indices, lattice, n_rmu = read_centroid_table(
        centroids_file, fft_grid)
    refuse_lattice_rows(lattice, fft_grid, f"load_centroids({centroids_file})")
    return centroids_frac, centroid_indices, n_rmu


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
    centroids_frac, centroid_indices, lattice, source_n_rmu = (
        read_centroid_table(centroids_file, fft_grid))
    if selection is not None:
        selection = validate_centroid_selection(selection, source_n_rmu)
        centroids_frac = centroids_frac[selection]
        centroid_indices = centroid_indices[selection]
    n_rmu = int(centroid_indices.shape[0])

    # Import through the service's public API, never through an implementation
    # submodule.  Measure the rows the kernels consume rather than the
    # rounded text spellings, matching ``resolve_qgrid_symmetry`` exactly.
    from symmetry_maps import (
        CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure)

    sym_matrices = np.asarray(sym.sym_matrices)
    n_sym = int(sym_matrices.shape[0])
    translations = np.asarray(sym.translations)
    if translations.ndim != 2 or translations.shape[1] != 3 \
            or int(translations.shape[0]) < n_sym:
        raise ValueError(
            "load_centroid_basis: SymMaps translations and spatial symmetry "
            f"rows disagree: sym_matrices={sym_matrices.shape}, "
            f"translations={translations.shape}.")
    # The verdict must resolve one lattice step: a quarter of a step at most
    # (the service's default tolerance up to 25000 points per axis).
    closure = verify_centroid_orbit_closure(
        rows_to_frac(centroid_indices, lattice),
        sym_matrices,
        tnp=translations[:n_sym],
        tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(lattice))),
    )
    return LoadedCentroids(
        path=os.path.abspath(centroids_file),
        centroids_frac=centroids_frac,
        centroid_indices=centroid_indices,
        lattice=lattice,
        n_rmu=n_rmu,
        source_n_rmu=source_n_rmu,
        closure=closure,
    )
