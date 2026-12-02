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
_HEADER = re.compile(r"centroid lattice:\s*\(?\s*(\d+)[,\sx]+(\d+)[,\sx]+(\d+)")

#: Largest extent per axis: flat keys ``(i*M2 + j)*M3 + k`` stay below 2**63, and the face kernel forms
#: ``G_a * r_a`` in int32 for ``|G_a| < 2**10``.
MAX_EXTENT = 1 << 21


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
            "fix: select both centroid sets on the same lattice.")
    if new is not None or _LATTICE is None:
        _LATTICE = new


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


def read_lattice_header(path: str):
    """``(M1, M2, M3)`` from a centroid file header, or ``None``."""
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            if not line.lstrip().startswith("#"):
                break
            hit = _HEADER.search(line)
            if hit:
                return tuple(int(v) for v in hit.groups())
    return None
