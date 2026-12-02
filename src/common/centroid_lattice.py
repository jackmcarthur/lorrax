"""The lattice ISDF centroid rows are indices on (PROTOTYPE, branch claude/offgrid-centroids-20261201).

A centroid row ``(i, j, k)`` is the point ``u = (i/M1, j/M2, k/M3)`` of a *centroid lattice* ``(M1, M2, M3)``.
On ``main`` that lattice is the wavefunction FFT box.  Nothing in the ISDF needs it to be:

* psi at a centroid is a Fourier sum over the plane-wave sphere,
  ``psi_nk(u) = N_r^(-1/2) sum_G c_nk(G) exp(2 pi i (k+G).u)`` (``psi_G_store._gslot_face_kernel``, the route-G
  zeta kernel ``isdf.zeta_mubatch``), exact at any ``u``;
* the zeta fit is pointwise in r, and the FFT box enters only through the convolution of the two pair
  projectors, which is exact whenever the box holds the pair-density sphere;
* symmetry acts on the centroid rows through an integer permutation of THIS lattice and a lattice wrap
  (``symmetry_maps.centroid_source_map_and_wrap``).

Decoupling the two lets the centroid lattice be chosen for the crystal (mapped onto itself by every operation,
as fine as wanted) whatever FFT box the DFT code wrote.  The centroid file names its lattice in the header line
``# centroid lattice: M1 M2 M3``; a file without that line has its centroids on the FFT box, as before.

One process-wide value: set where a centroid table is read (``file_io.centroids.load_centroids``) or selected
(``centroid.kmeans_cli``), consulted wherever centroid rows are turned into positions.  A production form would
thread it as ``LoadedCentroids.lattice`` -> ``PackedCentroidBasis.lattice`` instead of holding it here.
"""
from __future__ import annotations

import re

import numpy as np

_LATTICE: tuple[int, int, int] | None = None
#: FFT box of a centroid table this process already read as box cells, or ``None``.
_BOX_TABLE: tuple[int, int, int] | None = None
_HEADER_NAME = re.compile(r"centroid\s+lattice", re.IGNORECASE)
_HEADER = re.compile(
    r"centroid\s+lattice\s*:\s*\(?\s*(\d+)[,\sx\u00d7]+(\d+)[,\sx\u00d7]+(\d+)", re.IGNORECASE)

#: Largest extent per axis: the cell count ``M1 M2 M3`` and the flat keys ``(i*M2 + j)*M3 + k`` stay below
#: 2**63 (the bound ``symmetry_maps.centroid_source_map_and_wrap`` enforces).  The int32 range of the phase
#: residue ``G_a r_a`` depends on the FFT box as well and is checked by :func:`check_residue_range`.
MAX_EXTENT = (1 << 21) - 1


def set_centroid_lattice(lattice) -> None:
    """Declare the centroid lattice of this process (``None``: the FFT box)."""
    global _LATTICE
    if lattice is None:
        new = None
    else:
        new = tuple(int(v) for v in np.asarray(lattice).reshape(3))
        if min(new) <= 0 or max(new) > MAX_EXTENT:
            raise ValueError(f"centroid lattice extents must lie in [1, {MAX_EXTENT}]; got {new}")
    if _LATTICE is not None and new is not None and new != _LATTICE:
        raise ValueError(
            f"GATE centroid_lattice_single: got: centroid lattices {_LATTICE} and {new} in one process; "
            "want: one lattice for every centroid table of a run (prototype limit); "
            "why: the lattice is one process-wide value here, so rows of the second table "
            "would be read on the first table's lattice; "
            "fix: select both centroid sets with the same --centroid-lattice.")
    if new is not None and _BOX_TABLE is not None and new != _BOX_TABLE:
        raise ValueError(
            f"GATE centroid_lattice_single: got: centroid lattice {new} declared (by a centroid file or "
            f"a zeta file header) after a centroid table was read as cells of the FFT box {_BOX_TABLE}; "
            "want: one lattice for every centroid table of a run (prototype limit); why: the earlier "
            "table's rows are box cells and would be read as rows of the lattice from here on; fix: "
            "select both centroid sets with the same --centroid-lattice, and use the zeta file with "
            "the centroid file it was fitted on.")
    if new is not None or _LATTICE is None:
        _LATTICE = new


def note_box_table(fft_grid) -> None:
    """Record that a centroid table was read as cells of ``fft_grid`` (no lattice declared)."""
    global _BOX_TABLE
    if _LATTICE is None:
        _BOX_TABLE = tuple(int(v) for v in np.asarray(fft_grid).reshape(3))


def centroid_lattice(fft_grid) -> tuple[int, int, int]:
    """The lattice centroid rows index: the declared one, else the FFT box."""
    if _LATTICE is not None:
        return _LATTICE
    return tuple(int(v) for v in np.asarray(fft_grid).reshape(3))


def off_fft_grid(fft_grid) -> bool:
    """Whether the centroid rows are NOT FFT-box cells (so a box gather cannot sample them)."""
    return centroid_lattice(fft_grid) != tuple(int(v) for v in np.asarray(fft_grid).reshape(3))


def refuse_unless_fft_box(fft_grid, who: str) -> None:
    """Refuse in a consumer that still reads centroid rows as FFT-box cells.

    The GW path (faces, zeta fit, symmetry tables) reads rows on the centroid
    lattice.  The consumers that call this have not been ported: with a
    centroid lattice declared they would place every centroid at
    ``row / fft_grid``, a silently wrong position.
    """
    if off_fft_grid(fft_grid):
        box = tuple(int(v) for v in np.asarray(fft_grid).reshape(3))
        raise ValueError(
            f"GATE centroid_lattice_unported: got: {who} with centroid rows on the "
            f"centroid lattice {centroid_lattice(fft_grid)} (FFT box {box}); want: "
            "centroid rows that are FFT-box cells; why: this consumer converts "
            "centroid rows to positions with the FFT box and would read every "
            "centroid at the wrong position; fix: give this driver a centroid file "
            "without a 'centroid lattice' header line.")


def declared_lattice():
    """The lattice a centroid file declared in this process, or ``None`` (FFT box)."""
    return _LATTICE


def check_residue_range(fft_grid, lattice, who: str) -> None:
    """Refuse when ``G_a r_a`` could leave int32 in the phase kernels
    (``common.fft_helpers.lattice_phase_tile``): ``|G_a| <= n_a / 2`` and
    ``r_a < M_a``, so the bound is ``(n_a // 2 + 1) M_a < 2**31``."""
    box = [int(v) for v in np.asarray(fft_grid).reshape(3)]
    lat = [int(v) for v in np.asarray(lattice).reshape(3)]
    if any((n // 2 + 1) * m >= 2 ** 31 for n, m in zip(box, lat)):
        raise ValueError(
            f"GATE centroid_lattice_int32: got: {who} with FFT box {tuple(box)} and centroid "
            f"lattice {tuple(lat)}; want: (n_a / 2 + 1) M_a < 2^31 on every axis; why: the "
            "phase residue G_a r_a mod M_a is formed in int32 and would wrap; fix: a "
            "coarser centroid lattice.")


def read_lattice_header(path: str):
    """``(M1, M2, M3)`` from a centroid file header, or ``None``."""
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            text = line.strip()
            if not text:
                continue
            if not text.startswith("#"):
                break
            hit = _HEADER.search(text)
            if hit:
                return tuple(int(v) for v in hit.groups())
            if _HEADER_NAME.search(text):
                raise ValueError(
                    f"GATE centroid_lattice_header: got: {path} with the header line {text!r}; "
                    "want: '# centroid lattice: M1 M2 M3' with three positive integers; why: a "
                    "lattice line that is not read would leave the points to be moved onto the "
                    "FFT box without notice; fix: write the three extents after the colon, "
                    "separated by spaces, commas or x.")
    return None
