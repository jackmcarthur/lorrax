"""
file_io/wfn_writer.py — the BGW ``WFN.h5`` format: header tables and the NSCF writer.

:func:`wfn_header_tables` is the one definition of every ``mf_header/*``
dataset a LORRAX-written ``WFN.h5`` carries.  Two writers consume it:

* :class:`WFNWriter` — host-side, streaming (header first, one k at a time),
  for the NSCF producer ``psp.run_nscf``::

       writer = WFNWriter("WFN.h5", crystal, kpoints, weights, kgrid, nbands,
                          gvecs_per_k, nosym=True)
       for ik in range(nk):
           writer.write_k(ik, evals, evecs)
       writer.close()

* :func:`file_io.qp_wfn.write_qp_wfn_h5` — the collective QP ``WFN_qp.h5``
  writer: every rank writes its own G-slab through ``file_io.slab_io``.

Layout (BGW ``Common/wfn_io_hdf5.F90``): ``wfns/coeffs`` is
``(nbands, nspinor, ngktot, 2)`` float64 (re, im), the k-points
concatenated along the G axis at offsets ``cumsum(ngk)``; ``wfns/gvecs`` is
``(ngktot, 3)`` int32 on the same axis.
"""
from __future__ import annotations

import os
import numpy as np
import h5py
from common.collectives import _reserve_staging_path, _unlink_if_present
from .commit_state import prestripe_new_file


# ---------------------------------------------------------------------------
# G-space generation (QE convention)
# ---------------------------------------------------------------------------

def _build_gspace_components(crystal):
    """Charge-density G-vectors in QE convention.

    Range [-(N-1)//2, (N-1)//2] per axis (symmetric QE ``recvec_subs.f90::ggen``
    bounds — excludes the asymmetric even-grid Nyquist plane), filtered by
    |G|² ≤ ecutrho, sorted by (round(|G|²×1e8), g1, g2, g3).
    """
    ni = (int(crystal.fft_grid[0]) - 1) // 2
    nj = (int(crystal.fft_grid[1]) - 1) // 2
    nk = (int(crystal.fft_grid[2]) - 1) // 2
    gx = np.arange(-ni, ni + 1, dtype=np.int32)
    gy = np.arange(-nj, nj + 1, dtype=np.int32)
    gz = np.arange(-nk, nk + 1, dtype=np.int32)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    G_all = np.stack([Gx.ravel(), Gy.ravel(), Gz.ravel()], axis=-1).astype(np.int32)
    bdot = np.asarray(crystal.bdot, dtype=float)
    G2 = np.einsum("gi,ij,gj->g", G_all.astype(float), bdot, G_all.astype(float))
    mask = G2 <= float(crystal.ecutrho)
    G_f, G2_f = G_all[mask], G2[mask]
    G2_int = np.round(G2_f * 1e8).astype(np.int64)
    order = np.lexsort((G_f[:, 2], G_f[:, 1], G_f[:, 0], G2_int))
    return G_f[order]


def compute_ifmin_ifmax_from_occ(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute BGW 1-based ``(ifmin, ifmax)`` ``(nspin, nk)`` int32 from ``occ > 0`` support."""
    occ_arr = np.asarray(occ, dtype=np.float64)
    if occ_arr.ndim != 3:
        raise ValueError(
            f"compute_ifmin_ifmax_from_occ: expected 3D (nspin, nk, nbands), got {occ_arr.shape}."
        )
    nspin, nk, _nb = occ_arr.shape
    ifmin = np.ones((nspin, nk), dtype=np.int32)
    ifmax = np.zeros((nspin, nk), dtype=np.int32)
    for ispin in range(nspin):
        for ik in range(nk):
            nz = np.flatnonzero(occ_arr[ispin, ik] > 0.0)
            if nz.size > 0:
                ifmin[ispin, ik] = int(nz[0]) + 1
                ifmax[ispin, ik] = int(nz[-1]) + 1
            else:
                ifmin[ispin, ik] = 1
                ifmax[ispin, ik] = 0
    return ifmin, ifmax


# ---------------------------------------------------------------------------
# Header tables — the one definition both writers publish
# ---------------------------------------------------------------------------

def wfn_header_tables(
    crystal,
    *,
    kpoints: np.ndarray,
    weights: np.ndarray,
    kgrid: tuple[int, int, int],
    nbands: int,
    ngk: np.ndarray,
    occupations: np.ndarray | None = None,
    nosym: bool = False,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, object]:
    """Every ``mf_header/*`` dataset of a BGW ``WFN.h5``, by path, in creation order.

    Values are exactly what ``h5py.create_dataset(name, data=value)`` is
    handed, so a host writer and the SlabIO deferred-metadata writer land the
    same dtype and shape.  ``mf_header/kpoints/el`` is zero; the caller fills
    ``el[0]`` (only spin channel 0 is emitted).

    ``occupations``: optional ``(nk, nbands)`` or ``(nspin, nk, nbands)``
    table, stored verbatim with ``ifmin``/``ifmax`` recomputed from ``occ > 0``.
    When ``occupations`` is ``None`` and ``crystal`` carries matching source
    ``occs`` (and ``ifmin``/``ifmax``), they are preserved verbatim so metallic
    or partially occupied states are never clobbered.  Only when ``crystal``
    has no matching ``occs`` (e.g. a fresh QE ``CrystalData`` NSCF build) does
    this fall back to the index-step table from the nominal electron count.
    """
    nk = int(kpoints.shape[0])
    nspin, nspinor = int(crystal.nspin), int(crystal.nspinor)
    if nspin != 1:
        raise ValueError(
            f"GATE qp_wfn_nspin: wfn_header_tables supports only nspin=1 "
            f"(spin-unpolarized or two-component SOC), got nspin={nspin}."
        )
    ngk = np.asarray(ngk, dtype=np.int32)
    el = np.zeros((nspin, nk, nbands), dtype=np.float64)
    occ = np.zeros((nspin, nk, nbands), dtype=np.float64)
    n_occ = int(round(float(
        getattr(crystal, "num_electrons", crystal.nelec))
        * nspin * nspinor / 2.0))
    preserved_source_occ = False
    if occupations is None:
        src_occs = getattr(crystal, "occs", None)
        if src_occs is not None:
            src_arr = np.asarray(src_occs, dtype=np.float64)
            if src_arr.shape == (nk, nbands) and nspin == 1:
                src_arr = src_arr[None, ...]
            if src_arr.shape == (nspin, nk, nbands) and np.all(np.isfinite(src_arr)):
                occ[...] = src_arr
                preserved_source_occ = True
        if not preserved_source_occ:
            occ[0, :, :n_occ] = 1.0
    else:
        given = np.asarray(occupations, dtype=np.float64)
        if given.shape == (nk, nbands) and nspin == 1:
            given = given[None, ...]
        expected = (nspin, nk, nbands)
        if given.shape != expected:
            raise ValueError(
                f"WFN header occupations have shape {given.shape}, "
                f"expected {expected}.")
        if not np.all(np.isfinite(given)):
            raise ValueError("WFN header occupations must be finite.")
        occ[...] = given

    ifmin = ifmax = None
    if preserved_source_occ:
        src_ifmin = getattr(crystal, "ifmin", None)
        src_ifmax = getattr(crystal, "ifmax", None)
        if src_ifmin is not None and src_ifmax is not None:
            imn = np.asarray(src_ifmin, dtype=np.int32)
            imx = np.asarray(src_ifmax, dtype=np.int32)
            if imn.shape == (nspin, nk) and imx.shape == (nspin, nk):
                ifmin, ifmax = imn.copy(), imx.copy()
    if ifmin is None or ifmax is None:
        ifmin, ifmax = compute_ifmin_ifmax_from_occ(occ)

    t: dict[str, object] = {}
    t["mf_header/versionnumber"] = np.int32(1)
    t["mf_header/flavor"] = np.int32(2)

    kp = "mf_header/kpoints/"
    t[kp + "nspin"] = np.int32(nspin)
    t[kp + "nspinor"] = np.int32(nspinor)
    t[kp + "nrk"] = np.int32(nk)
    t[kp + "mnband"] = np.int32(nbands)
    t[kp + "ngkmax"] = np.int32(int(ngk.max()) if ngk.size else 0)
    t[kp + "ecutwfc"] = float(crystal.ecutwfc)
    t[kp + "kgrid"] = np.array(kgrid, dtype=np.int32)
    t[kp + "shift"] = np.array(shift, dtype=np.float64)
    t[kp + "ngk"] = ngk
    t[kp + "w"] = weights.astype(np.float64)
    t[kp + "rk"] = kpoints.astype(np.float64)
    t[kp + "el"] = el
    t[kp + "occ"] = occ
    t[kp + "ifmin"] = ifmin.astype(np.int32)
    t[kp + "ifmax"] = ifmax.astype(np.int32)

    gspace_components = _build_gspace_components(crystal)
    gs = "mf_header/gspace/"
    t[gs + "ng"] = np.int32(gspace_components.shape[0])
    t[gs + "ecutrho"] = float(crystal.ecutrho)
    t[gs + "FFTgrid"] = np.array(crystal.fft_grid, dtype=np.int32)
    t[gs + "components"] = gspace_components

    sy = "mf_header/symmetry/"
    if nosym:
        mtrx = np.zeros((48, 3, 3), dtype=np.int32)
        mtrx[0] = np.eye(3, dtype=np.int32)
        t[sy + "ntran"] = np.int32(1)
        t[sy + "cell_symmetry"] = np.int32(0)
        t[sy + "mtrx"] = mtrx
        t[sy + "tnp"] = np.zeros((48, 3), dtype=np.float64)
    else:
        t[sy + "ntran"] = np.int32(crystal.ntran)
        t[sy + "cell_symmetry"] = np.int32(getattr(crystal, "cell_symmetry", 0))
        t[sy + "mtrx"] = np.asarray(crystal.sym_matrices, dtype=np.int32)
        t[sy + "tnp"] = np.asarray(crystal.translations, dtype=np.float64)

    apos = crystal.atom_crys @ crystal.avec
    adot = crystal.avec @ crystal.avec.T * crystal.alat ** 2
    recvol = (2.0 * np.pi) ** 3 / crystal.cell_volume
    cr = "mf_header/crystal/"
    t[cr + "celvol"] = float(crystal.cell_volume)
    t[cr + "recvol"] = float(recvol)
    t[cr + "alat"] = float(crystal.alat)
    t[cr + "blat"] = float(crystal.blat)
    t[cr + "nat"] = np.int32(crystal.nat)
    t[cr + "avec"] = crystal.avec.astype(np.float64)
    t[cr + "bvec"] = crystal.bvec.astype(np.float64)
    t[cr + "adot"] = adot.astype(np.float64)
    t[cr + "bdot"] = crystal.bdot.astype(np.float64)
    t[cr + "atyp"] = crystal.atom_types.astype(np.int32)
    t[cr + "apos"] = apos.astype(np.float64)
    return t


# ---------------------------------------------------------------------------
# Streaming writer
# ---------------------------------------------------------------------------

class WFNWriter:
    """Streaming WFN.h5 writer: header first, coefficients per k-point.

    Parameters
    ----------
    path : output file path
    crystal : CrystalData
    kpoints : (nk, 3) crystal coordinates
    weights : (nk,)
    kgrid : (nkx, nky, nkz)
    nbands : number of bands
    gvecs_per_k : list of (ngk_i, 3) int arrays
    occupations : optional ``(nk, nbands)`` or ``(nspin, nk, nbands)`` table
        Stored verbatim.  When absent, retain the historical index-step
        occupations derived from the nominal electron count.
    nosym : write identity-only symmetries (QE nosym convention)
    shift : MP grid shift
    """

    def __init__(
        self,
        path: str,
        crystal,
        kpoints: np.ndarray,
        weights: np.ndarray,
        kgrid: tuple[int, int, int],
        nbands: int,
        gvecs_per_k: list[np.ndarray],
        *,
        occupations: np.ndarray | None = None,
        nosym: bool = False,
        shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        self.path = path
        self.nk = kpoints.shape[0]
        self.nbands = nbands
        self.ngk = np.array([g.shape[0] for g in gvecs_per_k], dtype=np.int32)
        self.ngktot = int(self.ngk.sum())

        # Cumulative offsets for each k-point's slice in the coeffs array
        self._offsets = np.zeros(self.nk + 1, dtype=np.int64)
        np.cumsum(self.ngk, out=self._offsets[1:])

        tables = wfn_header_tables(
            crystal, kpoints=kpoints, weights=weights, kgrid=kgrid,
            nbands=nbands, ngk=self.ngk, occupations=occupations,
            nosym=nosym, shift=shift)
        # Eigenvalues are filled per k and landed at close().
        self._el = tables["mf_header/kpoints/el"]

        self.path = os.fspath(path)
        self._tmp_path = _reserve_staging_path(self.path)
        self._f = None
        try:
            prestripe_new_file(
                self._tmp_path, expected_bytes=int(nbands) * int(crystal.nspinor) * self.ngktot * 16)
            self._f = h5py.File(self._tmp_path, "w")
            for name, value in tables.items():
                self._f.create_dataset(name, data=value)
            gvecs_cat = np.concatenate(gvecs_per_k, axis=0).astype(np.int32)
            self._f.create_dataset("wfns/gvecs", data=gvecs_cat)
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
            space = h5py.h5s.create_simple((nbands, crystal.nspinor, self.ngktot, 2))
            dtype_id = h5py.h5t.py_create(np.dtype("<f8"), logical=True)
            did = h5py.h5d.create(
                self._f["wfns"].id, b"coeffs", dtype_id, space, dcpl=dcpl,
            )
            did.close()
        except BaseException:
            self.close(commit=False)
            raise

    def write_k(self, ik: int, eigenvalues: np.ndarray,
                coeffs: np.ndarray | None = None):
        """Write one k-point's eigenvalues and (optionally) coefficients.

        Parameters
        ----------
        ik : k-point index
        eigenvalues : (nbands,) float64 — in Ry
        coeffs : (nbands, nspinor, ngk_ik) complex128, or None
        """
        self._el[0, ik] = eigenvalues

        if coeffs is not None:
            off = int(self._offsets[ik])
            ng_k = int(self.ngk[ik])
            ds = self._f["wfns/coeffs"]
            c_arr = np.ascontiguousarray(coeffs, dtype=np.complex128)
            ri_view = c_arr.view(np.float64).reshape(*c_arr.shape, 2)
            ds[:, :, off:off + ng_k, :] = ri_view

    def close(self, *, commit: bool = True):
        """Finalize: write eigenvalues/occupations, close staging file, and atomically replace."""
        f, self._f = self._f, None
        tmp, self._tmp_path = self._tmp_path, None
        if f is None:
            if tmp is not None:
                _unlink_if_present(tmp)
            return
        try:
            if commit:
                f["mf_header/kpoints/el"][...] = self._el
                f.flush()
            f.close()
            f = None
            if commit and tmp is not None:
                os.replace(tmp, self.path)
                tmp = None
        finally:
            if f is not None:
                f.close()
            if tmp is not None:
                _unlink_if_present(tmp)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(commit=(exc is None))
