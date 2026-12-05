"""The ISDF tensor file names the lattice its centroid rows index.

Rows on the FFT box are written as before (no attribute); rows on another
lattice record it, and every reader refuses a file whose lattice is not the
one it reads rows on.
"""
import hashlib

import h5py
import numpy as np
import pytest

from file_io.isdf_header import (
    IsdfHeader, off_box_lattice, require_centroid_rows, write_isdf_header)
from file_io.restart_bundle import read_isdf_header
from file_io.wfn_basis import centroid_table_md5
from zeta_loader import probe_zeta_file

BOX = (12, 10, 18)
FINE = (483840, 483840, 483840)


def test_header_records_an_off_box_lattice_and_readers_check_it(tmp_path):
    rng = np.random.default_rng(4)
    cells = rng.integers(0, BOX, size=(9, 3)).astype(np.int32)
    rows = rng.integers(0, 483840, size=(9, 3)).astype(np.int32)
    box, fine = str(tmp_path / "box.h5"), str(tmp_path / "fine.h5")
    assert off_box_lattice(BOX, BOX) is None and off_box_lattice(FINE, BOX) == FINE
    write_isdf_header(box, IsdfHeader.build(
        r_mu_fft_idx=cells, fft_grid=BOX, lattice=BOX, density='scalar',
        vertex_mu_L=0), mode='w')
    write_isdf_header(fine, IsdfHeader.build(
        r_mu_fft_idx=rows, fft_grid=BOX, lattice=FINE, density='scalar',
        vertex_mu_L=0), mode='w')

    # Box cells: the datasets of the format before the attribute, nothing more.
    with h5py.File(box, "r") as f:
        group = f["isdf_header/centroids"]
        assert not group.attrs.keys()
        assert np.array_equal(group["r_mu_fft_idx"][:], cells)
        assert np.array_equal(group["r_mu_crystal"][:],
                              cells.astype(np.float64) / np.asarray(BOX, np.float64))
    assert read_isdf_header(box).centroid_lattice is None
    assert probe_zeta_file(box).centroid_lattice is None

    with h5py.File(fine, "r") as f:
        attr = f["isdf_header/centroids"].attrs["centroid_lattice"]
        assert attr.dtype == np.int64 and tuple(attr) == FINE
    header = read_isdf_header(fine, centroid_lattice=FINE)
    assert header.centroid_lattice == FINE
    assert np.array_equal(header.r_mu_fft_idx, rows)
    assert np.array_equal(header.r_mu_crystal, rows / np.asarray(FINE, np.float64))
    assert probe_zeta_file(fine).centroid_lattice == FINE

    refusal = "GATE isdf_centroid_lattice: got: .*want: .*why: .*fix: "
    with pytest.raises(ValueError, match=refusal):
        read_isdf_header(fine)                       # a reader of box cells
    with pytest.raises(ValueError, match=refusal):
        read_isdf_header(box, centroid_lattice=FINE)
    with pytest.raises(ValueError, match=refusal):
        read_isdf_header(fine, centroid_lattice=(24, 20, 36))

    # The check of a header group against a run's rows: the set it was made
    # with passes; one row one step away, or the same integers read as box
    # cells, is refused.
    moved = rows.copy()
    moved[0, 2] += 1
    with h5py.File(fine, "r") as f:
        require_centroid_rows(f["isdf_header"], rows, FINE, BOX)
        for other, lattice in ((moved, FINE), (rows, BOX)):
            with pytest.raises(ValueError, match=refusal):
                require_centroid_rows(f["isdf_header"], other, lattice, BOX)
    with h5py.File(box, "r") as f:
        require_centroid_rows(f["isdf_header"], cells, BOX, BOX)


def test_centroid_digest_is_mains_on_the_box_and_names_any_other_lattice():
    """The restart and receipt stamp: on the box the MD5 of the int64 C-order
    rows (every stamp written before the lattice); on another lattice the same
    bytes followed by the three int64 extents."""
    rows = np.random.default_rng(5).integers(0, 10, size=(7, 3)).astype(np.int32)
    flat = np.ascontiguousarray(rows.astype(np.int64)).tobytes()
    assert centroid_table_md5(rows, BOX, BOX) == hashlib.md5(flat).hexdigest()
    off = centroid_table_md5(rows, FINE, BOX)
    assert off == hashlib.md5(flat + np.asarray(FINE, np.int64).tobytes()).hexdigest()
    # The same integers on two lattices are two point sets.
    assert len({centroid_table_md5(rows, BOX, BOX), off,
                centroid_table_md5(rows, (24, 20, 36), BOX)}) == 3
