"""``isdf_header`` — ζ-specific metadata group attached to ``zeta_q.h5``.

The header is intentionally small: only the irreducible content goes on
disk.  Everything that can be derived from the file's ``mf_header``
(crystal, k-grid, symmetry, FFT grid, ρ-cutoff) is **not** stored — the
reader rebuilds those tables on the fly via
:class:`symmetry_maps.SymMaps` and the
:mod:`symmetry_maps` orbit helpers.

What lives in ``isdf_header``
-----------------------------
- ``density`` (scalar str): the ISDF centroid weight that built this
  ζ — ``'scalar'`` (charge), ``'current'`` (Pauli current), or
  ``'unknown'`` for legacy files.  Matches the tag from
  :class:`centroid.centroid_io.CentroidFile`.
- ``vertex_mu_L`` (scalar int): the Lorentz vertex this ζ is for —
  ``0`` (charge γ̃⁰ = I) or ``1, 2, 3`` (transverse γ̃ⁱ = αⁱ).
- ``centroids/r_mu_fft_idx``  (n_rmu, 3) int32: FFT-grid indices of
  the centroid positions.  Primary representation — closure under
  the WFN symmetry group is checked against this table.
- ``centroids/r_mu_crystal``  (n_rmu, 3) float64: fractional coords
  (= ``r_mu_fft_idx / FFTgrid``).  Carried for human-readable
  inspection and for downstream callers that work in fractional
  coords; redundant with ``r_mu_fft_idx``.
- ``centroids`` attribute ``centroid_lattice`` (3,) int64, only when the
  rows index a lattice ``M`` other than the FFT box: the rows of
  ``r_mu_fft_idx`` are then rows on ``M`` and ``r_mu_crystal`` is
  ``r_mu_fft_idx / M``.  Every reader compares it with the lattice it
  reads rows on and refuses a difference (``GATE isdf_centroid_lattice``).
- ``zeta_is_done`` (scalar bool, dataset shape ()):  ``True`` once the
  whole ``zeta_q`` dataset has been written.  The writer initially
  writes ``False`` alongside ``mf_header`` / centroid tables, and
  flips it to ``True`` via :func:`mark_zeta_done` after the last
  chunk's H5Dwrite has drained.  Restart paths check this flag to
  decide whether to reuse the on-disk ζ or refit.  Legacy files that
  lack the field are treated as ``True`` (they pre-date the flag and
  were always written atomically at end-of-fit).
- ``zeta_layout`` (scalar str): ``'r_space'`` (legacy) or ``'G_flat'``.
  In G-flat mode the writer produces an extra metadata block —
  ``ngkmax``, ``ngk`` (per-q logical sphere size), ``gvec_components``
  (per-q Miller indices padded with the FFT-box pad sentinel —
  :func:`common.gvec_fft_box.fft_box_pad_sentinel`, the Miller index
  sitting in the Nyquist-corner cell ``(nx//2, ny//2, nz//2)``)
  and ``zeta_cutoff_ry``.  These mirror the WFN.h5 ``wfns``
  group layout with the ragged G-axis replaced by a fixed
  ``ngkmax``-padded axis.
- ``fit_provenance`` (scalar str, optional): JSON description of the
  INPUTS the fit consumed — band windows, cutoffs, solver knobs, source
  WFN identity. The deferred charge-V writer stamps provenance before
  its final :func:`mark_zeta_done`; an immediate writer may stamp after.
  ``zeta_is_done`` says "this file is
  complete"; ``fit_provenance`` says "…and here is what it is complete
  FOR".  Both are required for ``gw.gw_init`` to reuse a ζ instead of
  refitting; a legacy file missing either is refit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py as h5
import numpy as np

# Compatibility names only.  ``file_io.wfn_basis`` is the sole owner; these
# imports preserve the candidate branch's public spelling for downstream
# worktrees while keeping the receipt implementation out of the ζ header.
from .wfn_basis import (
    CENTROID_TABLE_FINGERPRINT_SCHEME,
    WavefunctionBasisReceipt,
    centroid_table_md5,
)
from .centroids import read_centroid_header, rows_to_frac
from .commit_state import open_h5_settled


_GROUP = 'isdf_header'


def read_zeta_storage_metadata(path: str | Path) -> dict:
    """Read only the grid, completion flag and ζ dataset geometry.

    Unlike the full header reader, this never reads centroid or G-vector
    tables, or ζ coefficients. It is suitable for a storage preflight before
    allocating wavefunction caches. Legacy completion/layout defaults match
    :class:`IsdfHeader`.
    """
    with open_h5_settled(str(path), 'r') as f:
        grid = np.asarray(f['mf_header/kpoints/kgrid'][()], dtype=np.int64)
        if grid.shape != (3,) or np.any(grid <= 0):
            raise ValueError(f"invalid ζ kgrid {grid.tolist()} in {path}")
        group = f[_GROUP]
        layout = group['zeta_layout'][()] if 'zeta_layout' in group else 'r_space'
        if isinstance(layout, bytes):
            layout = layout.decode('utf-8')
        dataset = {'G_flat': 'zeta_q_G', 'r_space': 'zeta_q'}.get(str(layout))
        if dataset is None:
            raise ValueError(f"unsupported ζ layout {layout!r} in {path}")
        shape = f[dataset].shape
        if len(shape) != 3 or any(n <= 0 for n in shape):
            raise ValueError(f"invalid {dataset} shape {shape} in {path}")
        return dict(kgrid=tuple(int(n) for n in grid), layout=str(layout),
                    n_q=int(shape[0]),
                    complete=(bool(group['zeta_is_done'][()])
                              if 'zeta_is_done' in group else True))


@dataclass(frozen=True)
class IsdfHeader:
    density: str                 # 'scalar' | 'current' | 'mu_L=<int>' | 'unknown'
    vertex_mu_L: int             # 0 (charge) | 1, 2, 3 (transverse)
    r_mu_fft_idx: np.ndarray     # (n_rmu, 3) int32
    r_mu_crystal: np.ndarray     # (n_rmu, 3) float64
    zeta_is_done: bool = True    # ``False`` between writer header-write and the
                                 # final ``mark_zeta_done`` call.  Defaulted
                                 # ``True`` for in-memory construction so
                                 # synthetic test headers don't need to set it.
    zeta_layout: str = 'r_space'  # 'r_space' | 'G_flat'.
                                 # 'r_space' (legacy default): on-disk dataset
                                 # is ``zeta_q`` shape (n_q_disk, n_rtot, n_rmu).
                                 # NO READER SINCE 2026-08-07 — the consumer's
                                 # forward FFT + sphere gather was deleted with
                                 # the zeta_loader extraction (no writer here
                                 # emits it).  ``ZetaLoader`` still reads the
                                 # HEADER of such a file; its ζ block refuses.
                                 # 'G_flat' (Phase C of zeta migration): on-disk
                                 # dataset is ``zeta_q_G`` shape (n_q_disk,
                                 # n_rmu, ngkmax), already FFT'd + sphere-
                                 # gathered by the writer with the per-q
                                 # ``|q+G|² ≤ zeta_cutoff_ry`` sphere
                                 # padded to a uniform ``ngkmax`` (WFN.h5
                                 # ``wfns`` layout, non-ragged).  Pad slots
                                 # carry zero coeffs and sentinel components.
                                 # Legacy files that lack this field default
                                 # to 'r_space'.

    # G-flat metadata (None when ``zeta_layout == 'r_space'``).
    gvec_components: np.ndarray | None = None
                                 # (n_q_disk, 3, ngkmax) int32 — per-q Miller
                                 # indices in the ``wfns/gvecs`` style.  Pad
                                 # slots carry the FFT-box pad sentinel,
                                 # ``common.gvec_fft_box.fft_box_pad_sentinel``
                                 # (``(-nx/2, -ny/2, -nz/2)`` on EVEN extents;
                                 # ``+(n-1)/2`` on odd ones — MEASURED on the
                                 # production 36x36x135 MoS2 ζ, whose sentinel
                                 # is ``(-18, -18, +67)``.  Read it off
                                 # ``fftfreq``; do not write ``-n//2``).
    ngk_per_q: np.ndarray | None = None
                                 # (n_q_disk,) int32 — per-q logical sphere
                                 # size.  ``zeta_q_G[q, :, ngk[q]:]`` is zero
                                 # by construction.
    zeta_cutoff_ry: float | None = None
                                 # Bare Coulomb cutoff used to build the per-q
                                 # sphere.  Stashed so a consumer that wants
                                 # to verify or rebuild the sphere can do so
                                 # without trusting the components table.

    fit_provenance: str | None = None
                                 # JSON blob describing the INPUTS this ζ was
                                 # fit from (band windows, cutoffs, solver
                                 # knobs, source WFN identity, ...). Written
                                 # when the payload is complete; consumed by
                                 # ``gw.gw_init``'s ζ-reuse check, which
                                 # refits unless this matches the current run
                                 # EXACTLY.  ``None`` on legacy files => no
                                 # reuse (refit), which is the safe direction.
    centroid_lattice: tuple | None = None
                                 # ``(M1, M2, M3)`` when the rows of
                                 # ``r_mu_fft_idx`` index a lattice other than
                                 # the FFT box (``centroids`` attribute
                                 # ``centroid_lattice``); ``None`` for FFT-box
                                 # cells, the reading of every file without
                                 # the attribute.

    @property
    def n_rmu(self) -> int:
        return int(self.r_mu_fft_idx.shape[0])

    @property
    def ngkmax(self) -> int | None:
        if self.gvec_components is None:
            return None
        return int(self.gvec_components.shape[-1])

    @classmethod
    def build(
        cls,
        *,
        r_mu_fft_idx: np.ndarray,
        fft_grid: np.ndarray | tuple[int, int, int],
        density: str,
        vertex_mu_L: int,
        zeta_is_done: bool = False,
        zeta_layout: str = 'r_space',
        gvec_components: np.ndarray | None = None,
        ngk_per_q: np.ndarray | None = None,
        zeta_cutoff_ry: float | None = None,
        fit_provenance: str | None = None,
        lattice: tuple[int, int, int] | None = None,
    ) -> 'IsdfHeader':
        """Build a header from centroid rows.

        The rows of ``r_mu_fft_idx`` index ``lattice`` ``(M1, M2, M3)``, the
        FFT grid when ``lattice`` is ``None``; ``r_mu_crystal`` is derived as
        ``r_mu_fft_idx / lattice``, and a lattice other than ``fft_grid`` is
        recorded as ``centroid_lattice``.
        ``zeta_is_done`` defaults ``False`` for the writer path — the
        writer flips it to ``True`` via :func:`mark_zeta_done` after
        the final chunk is on disk.  ``zeta_layout`` defaults to
        ``'r_space'`` (the legacy on-disk format); the
        ``accumulate_rchunk_to_gflat`` writer path sets it to
        ``'G_flat'``.  In G-flat mode, ``gvec_components`` /
        ``ngk_per_q`` / ``zeta_cutoff_ry`` are required.
        """
        if zeta_layout not in ('r_space', 'G_flat'):
            raise ValueError(
                f"zeta_layout must be 'r_space' or 'G_flat'; got "
                f"{zeta_layout!r}")
        idx = np.asarray(r_mu_fft_idx, dtype=np.int32)
        if idx.ndim != 2 or idx.shape[1] != 3:
            raise ValueError(
                f"r_mu_fft_idx must be (n_rmu, 3); got {idx.shape}")
        centroid_lattice = (None if lattice is None
                            else off_box_lattice(lattice, fft_grid))
        crystal = rows_to_frac(
            idx, np.asarray(centroid_lattice or fft_grid).reshape(3))

        # G-flat metadata coercion / validation.
        gv = None
        nk = None
        cutoff = None
        if zeta_layout == 'G_flat':
            if gvec_components is None or ngk_per_q is None \
                    or zeta_cutoff_ry is None:
                raise ValueError(
                    "zeta_layout='G_flat' requires gvec_components, "
                    "ngk_per_q, and zeta_cutoff_ry.")
            gv = np.asarray(gvec_components, dtype=np.int32)
            nk = np.asarray(ngk_per_q, dtype=np.int32)
            cutoff = float(zeta_cutoff_ry)
            if gv.ndim != 3 or gv.shape[1] != 3:
                raise ValueError(
                    f"gvec_components must be (n_q, 3, ngkmax); got "
                    f"{gv.shape}")
            if nk.shape != (gv.shape[0],):
                raise ValueError(
                    f"ngk_per_q must be (n_q,)={gv.shape[0]}; got "
                    f"{nk.shape}")
            if int(nk.max()) > int(gv.shape[-1]):
                raise ValueError(
                    f"max(ngk_per_q)={int(nk.max())} > ngkmax="
                    f"{int(gv.shape[-1])}.")

        return cls(
            density=str(density),
            vertex_mu_L=int(vertex_mu_L),
            r_mu_fft_idx=idx,
            r_mu_crystal=crystal,
            zeta_is_done=bool(zeta_is_done),
            zeta_layout=str(zeta_layout),
            gvec_components=gv,
            ngk_per_q=nk,
            zeta_cutoff_ry=cutoff,
            fit_provenance=(None if fit_provenance is None
                            else str(fit_provenance)),
            centroid_lattice=centroid_lattice,
        )


def off_box_lattice(lattice, fft_grid) -> tuple | None:
    """``lattice`` as three ints, or ``None`` when it is the FFT grid.

    The header's spelling of the lattice centroid rows index: only a lattice
    other than the FFT box is recorded, so files of box cells keep their bytes.
    """
    lattice = tuple(int(v) for v in np.asarray(lattice).reshape(3))
    box = tuple(int(v) for v in np.asarray(fft_grid).reshape(3))
    return None if lattice == box else lattice


def table_lattice(centroids_file, fft_grid) -> tuple | None:
    """The :func:`off_box_lattice` spelling of a centroid file's lattice.

    What a reader of the tensor file fitted on ``centroids_file`` passes as
    its ``centroid_lattice`` when it needs no rows itself: ``None`` for a
    table of FFT-box cells (no lattice line, or a line naming the box).
    """
    lattice = read_centroid_header(centroids_file)[1]
    return None if lattice is None else off_box_lattice(lattice, fft_grid)


def refuse_isdf_lattice(recorded, expected, where) -> None:
    """Refuse centroid rows recorded on another lattice than the reader's.

    ``recorded`` / ``expected``: :func:`off_box_lattice` spellings (``None``
    for FFT-box cells) of the file's lattice and of the lattice the reader
    turns rows into positions with.
    """
    name = lambda m: "the FFT box" if m is None else f"the lattice {tuple(m)}"
    recorded = None if recorded is None else tuple(int(v) for v in recorded)
    expected = None if expected is None else tuple(int(v) for v in expected)
    if recorded != expected:
        raise ValueError(
            f"GATE isdf_centroid_lattice: got: {where} with centroid rows on "
            f"{name(recorded)}; want: rows on {name(expected)}; why: this "
            "reader turns the rows into positions on its own lattice and "
            "would place every centroid wrongly; fix: use the tensor file "
            "fitted with this run's centroid file, or refit.")


def require_centroid_rows(group, rows, lattice, fft_grid) -> None:
    """Refuse a header group that was not made with these centroid rows.

    ``group``: an open header group holding ``centroids``
    (:func:`write_centroid_coordinates`); ``rows`` (n_mu, 3) integers on
    ``lattice`` ``(M1, M2, M3)``.  The file's lattice and its rows must both
    be the run's: the same integers on another lattice are other points.
    """
    centroids = group['centroids']
    where = f"{group.file.filename}:{group.name}"
    refuse_isdf_lattice(centroids.attrs.get('centroid_lattice'),
                        off_box_lattice(lattice, fft_grid), where)
    got = np.asarray(centroids['r_mu_fft_idx'][:], dtype=np.int64)
    want = np.asarray(rows, dtype=np.int64)
    if got.shape != want.shape or not np.array_equal(got, want):
        raise ValueError(
            f"GATE isdf_centroid_lattice: got: {where} with {got.shape[0]} "
            f"centroid rows that are not this run's {want.shape[0]} rows on "
            f"the lattice {tuple(int(v) for v in lattice)}; want: the same "
            "rows in the same order; why: the tensors are indexed by "
            "centroid, so another set makes every element a different "
            "quantity; fix: use the tensor file fitted with this run's "
            "centroid file, or refit.")


# ---------------------------------------------------------------------------
# Attribute binder (drop-in isdf_header surface for reader objects)
# ---------------------------------------------------------------------------

def bind_isdf_attrs(obj: object, isdf: IsdfHeader) -> None:
    """Mirror the :class:`IsdfHeader` surface onto ``obj`` as attributes.

    Both zeta readers expose the same isdf attribute surface so callers
    can treat them interchangeably.  This is not a straight field copy:
    it applies the readers' scalar coercions (``int``/``bool``/``str``)
    and renames the ``ngkmax`` property to ``ngkmax_zeta`` (to avoid
    colliding with the WFN's own ``ngkmax``).  ``n_rmu`` and
    ``ngkmax_zeta`` come from int-returning properties, so the coercions
    are idempotent — this binder is value-identical to both readers'
    former inline blocks.
    """
    obj.density = isdf.density
    obj.vertex_mu_L = isdf.vertex_mu_L
    obj.r_mu_fft_idx = isdf.r_mu_fft_idx
    obj.r_mu_crystal = isdf.r_mu_crystal
    obj.n_rmu = int(isdf.n_rmu)
    obj.zeta_is_done = bool(isdf.zeta_is_done)
    obj.zeta_layout = str(isdf.zeta_layout)   # 'r_space' | 'G_flat'
    # G-flat metadata surface (None for r-space files).
    obj.gvec_components = isdf.gvec_components
    obj.ngk_per_q = isdf.ngk_per_q
    obj.zeta_cutoff_ry = isdf.zeta_cutoff_ry
    obj.fit_provenance = isdf.fit_provenance
    obj.ngkmax_zeta = isdf.ngkmax   # WFN.h5-style padded G-axis size


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------









# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def write_centroid_coordinates(group, r_mu_fft_idx, r_mu_crystal,
                               centroid_lattice):
    """Write the shared spatial-coordinate table below an HDF5 header group.

    Both arrays have shape (n_mu, 3): integer rows and fractional crystal
    coordinates ``rows / lattice``.  ``centroid_lattice`` is the
    :func:`off_box_lattice` spelling of the lattice the rows index: ``None``
    for FFT-box cells (nothing more is written), else ``(M1, M2, M3)``,
    recorded as the int64 attribute ``centroids.attrs['centroid_lattice']``
    that every reader checks.  Only small host metadata enters this routine.
    """
    c = group.create_group('centroids')
    c.create_dataset('r_mu_fft_idx', data=r_mu_fft_idx)
    c.create_dataset('r_mu_crystal', data=r_mu_crystal)
    if centroid_lattice is not None:
        c.attrs['centroid_lattice'] = np.asarray(centroid_lattice, dtype=np.int64)


def write_isdf_header(
    path: str | Path,
    header: IsdfHeader,
    *,
    mode: str = 'a',
) -> None:
    """Write ``isdf_header`` into ``path``.

    Refuses to overwrite an existing ``isdf_header`` group — the
    caller should delete it explicitly first if a rewrite is needed.
    """
    with open_h5_settled(str(path), mode) as f:
        if _GROUP in f:
            raise ValueError(
                f"write_isdf_header: {path} already has an "
                f"'{_GROUP}' group; refusing to overwrite.")
        g = f.create_group(_GROUP)
        g.create_dataset('density', data=np.bytes_(header.density))
        g.create_dataset('vertex_mu_L', data=np.int32(header.vertex_mu_L))
        g.create_dataset('zeta_is_done', data=np.bool_(header.zeta_is_done))
        g.create_dataset('zeta_layout', data=np.bytes_(header.zeta_layout))
        write_centroid_coordinates(g, header.r_mu_fft_idx, header.r_mu_crystal,
                                   header.centroid_lattice)
        # G-flat metadata — only written when present.
        if header.gvec_components is not None:
            g.create_dataset('gvec_components', data=header.gvec_components)
        if header.ngk_per_q is not None:
            g.create_dataset('ngk', data=header.ngk_per_q)
        if header.zeta_cutoff_ry is not None:
            g.create_dataset(
                'zeta_cutoff_ry',
                data=np.float64(header.zeta_cutoff_ry))
        if header.fit_provenance is not None:
            g.create_dataset('fit_provenance',
                             data=np.bytes_(header.fit_provenance))


def mark_zeta_done(path: str | Path) -> None:
    """Flip ``isdf_header/zeta_is_done`` to ``True`` (idempotent).

    Called by the writer after the final ζ chunk has drained to disk
    so future readers / restart paths can trust the file is complete.
    Idempotent: a missing dataset is created; an existing one is
    overwritten in place.
    """
    with open_h5_settled(str(path), 'a') as f:
        if _GROUP not in f:
            raise ValueError(
                f"mark_zeta_done: {path} has no '{_GROUP}' group")
        g = f[_GROUP]
        if 'zeta_is_done' in g:
            g['zeta_is_done'][...] = np.bool_(True)
        else:
            g.create_dataset('zeta_is_done', data=np.bool_(True))


def stamp_fit_provenance(path: str | Path, provenance: str) -> None:
    """Write ``isdf_header/fit_provenance`` (idempotent, overwrite in place).

    An immediate ζ writer calls this after :func:`mark_zeta_done`; a
    deferred charge-V writer calls it in the collective completion
    transaction before the final done marker. A failed deferred stamp
    therefore leaves the file incomplete. Reuse requires both fields, so
    either ordering refuses an interrupted or unauthenticated artifact.

    ``provenance`` is a JSON string; see ``gw.gw_init._zeta_fit_provenance``
    for the schema and ``_zeta_reuse_ok`` for the comparison.
    """
    with open_h5_settled(str(path), 'a') as f:
        if _GROUP not in f:
            raise ValueError(
                f"stamp_fit_provenance: {path} has no '{_GROUP}' group")
        g = f[_GROUP]
        if 'fit_provenance' in g:
            del g['fit_provenance']
        g.create_dataset('fit_provenance', data=np.bytes_(str(provenance)))


__all__ = [
    'CENTROID_TABLE_FINGERPRINT_SCHEME',
    'centroid_table_md5',
    'IsdfHeader',
    'WavefunctionBasisReceipt',
    'bind_isdf_attrs',
    'read_zeta_storage_metadata',
    'write_isdf_header',
    'mark_zeta_done',
    'stamp_fit_provenance',
]
