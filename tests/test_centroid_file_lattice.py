"""The centroid file: rows on a lattice, one reader, one writer.

A file of FFT-box points keeps the bytes and the reading of the format before
the lattice line existed; a file on another lattice is exact and is refused,
by name, wherever its rows would be taken for box cells.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from file_io.centroids import (
    load_centroid_basis, load_centroids, read_centroid_header,
    read_centroid_table, refuse_lattice_file, refuse_lattice_rows,
    rows_to_frac, write_centroid_file)

BOX = (12, 10, 18)
FINE = (483840, 483840, 483840)
HEADER = ("LORRAX ISDF centroid coordinates (fractional crystal units)\n"
          "pair-density windows left=(0, 6), right=(0, 40)")


def _distinct_rows(lattice, n, seed):
    rng = np.random.default_rng(seed)
    flat = rng.choice(int(np.prod(lattice, dtype=np.int64)), size=n,
                      replace=False)
    return np.stack(np.unravel_index(flat, lattice), axis=1).astype(np.int64)


def test_box_file_keeps_bytes_and_reading(tmp_path):
    rows = _distinct_rows(BOX, 40, 1)
    old, new = str(tmp_path / "old.txt"), str(tmp_path / "new.txt")
    # The writer every box file was made with (centroid.kmeans_cli before the
    # lattice line), spelled out here as the reference.
    np.savetxt(old, rows / np.asarray(BOX, np.float64), header=HEADER,
               fmt="%.6f", delimiter=" ", comments="# ")
    write_centroid_file(new, rows, BOX, BOX, header=HEADER)
    assert open(new, "rb").read() == open(old, "rb").read()

    frac, got, lattice, n = read_centroid_table(old, BOX)
    assert lattice == BOX and n == 40 and np.array_equal(got, rows)
    assert np.array_equal(frac, np.loadtxt(old, ndmin=2))
    assert read_centroid_header(old) == (((0, 6), (0, 40)), None)
    box_frac, box_rows, box_n = load_centroids(old, BOX)
    assert np.array_equal(box_rows, rows) and box_n == 40
    assert np.array_equal(box_frac, frac)


def test_lattice_file_is_exact_and_refused_as_box_cells(tmp_path):
    from symmetry_maps import SymMaps
    rows = _distinct_rows(FINE, 60, 2)
    path = str(tmp_path / "fine.txt")
    write_centroid_file(path, rows, FINE, BOX, header=HEADER)
    frac, got, lattice, n = read_centroid_table(path, BOX)
    assert lattice == FINE and n == 60 and np.array_equal(got, rows)
    assert np.array_equal(frac, rows_to_frac(rows, FINE))
    assert read_centroid_header(path) == (((0, 6), (0, 40)), FINE)

    # A reader from before the lattice line fails on the first row; it does
    # not round the points onto box cells.
    with pytest.raises(ValueError):
        np.loadtxt(path, ndmin=2)
    for refuse in (lambda: load_centroids(path, BOX),
                   lambda: refuse_lattice_file(path, "a reader of box points")):
        with pytest.raises(ValueError, match="GATE centroid_lattice_unported"):
            refuse()
    refuse_lattice_rows(BOX, BOX, "a box consumer")

    # The same points written on two lattices are the same positions; a
    # lattice line that names the FFT box reads as box cells.
    cells = _distinct_rows(BOX, 30, 3)
    scale = np.asarray(FINE) // np.asarray(BOX)
    assert np.array_equal(np.asarray(BOX) * scale, FINE)
    assert np.array_equal(rows_to_frac(cells * scale, FINE),
                          rows_to_frac(cells, BOX))
    declared = str(tmp_path / "declared_box.txt")
    lines = ["# centroid lattice: %d %d %d" % BOX] + [
        "%d/%d %d/%d %d/%d" % (r[0], BOX[0], r[1], BOX[1], r[2], BOX[2])
        for r in cells]
    open(declared, "w").write("\n".join(lines) + "\n")
    assert np.array_equal(load_centroids(declared, BOX)[1], cells)

    # The bundle carries the lattice; closure is measured on it.
    nk = 4
    kpoints = np.zeros((nk, 3))
    kpoints[:, 0] = np.arange(nk) / nk
    sym = SymMaps(SimpleNamespace(
        trs_holds=False, ntran=1, kgrid=np.asarray((nk, 1, 1)), nkpts=nk,
        kpoints=kpoints, sym_matrices=np.eye(3, dtype=np.int64)[None],
        shift=np.zeros(3)))
    basis = load_centroid_basis(path, BOX, sym=sym)
    assert basis.lattice == FINE and basis.orbit_closed
    assert np.array_equal(basis.centroid_indices, rows)


@pytest.mark.parametrize("text, gate", [
    ("# centroid lattice: 24 20\n1/24 1/20 1/36\n", "centroid_lattice_header"),
    ("# centroid lattice: 24 20 0\n1/24 1/20 0/1\n", "centroid_lattice_header"),
    ("# Centroid lattice = 24 20 36\n1/24 1/20 1/36\n", "centroid_lattice_header"),
    ("# centroid lattice: 24 20 36\n# centroid lattice: 24 20 36\n"
     "1/24 1/20 1/36\n", "centroid_lattice_header"),
    ("# centroid lattice: 24 20 36\n1/24 1/20 1/18\n", "centroid_lattice_rows"),
    ("# centroid lattice: 24 20 36\n1/24 20/20 1/36\n", "centroid_lattice_rows"),
    # fractional rows under a lattice line (the prototype's spelling)
    ("# centroid lattice: 24 20 36\n0.041666666667 0.05 0.027777777778\n",
     "centroid_lattice_rows"),
    ("# centroid lattice: 24 20 36\n1/24 1/20 1/36\n5/24 0/20 7/36\n"
     "1/24 1/20 1/36\n", "centroid_rows_duplicate"),
])
def test_malformed_lattice_file_is_refused_by_name(tmp_path, text, gate):
    path = str(tmp_path / "bad.txt")
    open(path, "w").write(text)
    with pytest.raises(ValueError, match=f"GATE {gate}: got: .*want: .*why: .*fix: "):
        read_centroid_table(path, BOX)
    if gate == "centroid_rows_duplicate":
        with pytest.raises(ValueError, match="GATE centroid_rows_duplicate"):
            write_centroid_file(path, np.array([[1, 1, 1], [1, 1, 1]]),
                                (24, 20, 36), BOX, header=HEADER)
