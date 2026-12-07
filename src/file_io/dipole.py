"""``dipole.h5``: the q→0 velocity matrix, its band energies, finite-q SOS.

Layout (``psp.get_dipole_mtxels`` writes it, the GW head and BSE absorption
read it):

* ``dipole_cart`` — ``(3, nk, nb, nb)`` complex128, ⟨mk|v̂_α|nk⟩ in Ry
  units on the full BZ: the band velocity ``v = i[H, r] = p + i[V_NL, r]``
  (``p`` alone when the root attribute ``skip_vnl`` is set).
* ``band_energies`` — ``(nk, nb)`` float64, the WFN mean-field eigenvalue of
  each band at each full-BZ k (Ry): the star parent's row, which is the
  energy ψ(Sk) carries.
* ``finite_q/`` — optional finite-q SOS block (``rho_cvkq``, ``v_cvkq``,
  ``kminq_idx``, ``iq_list``, and for bispinors ``alpha_cvkq`` and
  ``ward_residual_cvkq``).
* root attributes — ``nbands``, ``nk``, ``skip_vnl``, ``note``, ``basis``
  (``"dft"`` or ``"qp"``: whose states the band indices label; absent reads
  ``"dft"``), ``format_version`` (:data:`DIPOLE_FORMAT_VERSION`),
  ``band_min``/``band_max`` (the absolute band range ``[0, nb)`` the band axis
  holds; ``nbands`` is the WFN's band count, not the stored one; readers gate
  their window with :func:`require_dipole_bands`) and the ``prov_*``
  provenance stamp (``psp.get_dipole_mtxels.dipole_provenance``).

FORMAT VERSION.  Version 2 (2026-10-20) is the first format whose velocity
can only be ``i[H, r]``.  Every reader calls :func:`require_dipole_format`
first, so a file without the stamp (version 1, which may hold the retired
``p - i[V_NL, r]`` assembly) refuses by name instead of being read.

ΔE IS DERIVED ON READ.  ``ΔE[k, m, n] = E_m(k) − E_n(k)`` carries no
information beyond ``band_energies`` and was 14 % of every file.
:func:`delta_e` and :func:`delta_e_cv` rebuild it with the expression the
writer used to store, so the result is bit-identical.  A file written before
2026-09-25 stores ``deltaE`` and no ``band_energies``; the readers take the
stored table then.

The velocity is written through :mod:`file_io.slab_io` from its shards: no
rank gathers ``(nk, 3, nb, nb)``.  The finite-q arrays arrive replicated on
the host and land in SlabIO's rank-0 metadata reopen, exactly as the serial
writer wrote them.
"""
from __future__ import annotations

import functools

import numpy as np
from .commit_state import open_h5_settled

DIPOLE_DATASET = "dipole_cart"
BAND_ENERGIES_DATASET = "band_energies"
#: Stored ΔE in files written before 2026-09-25; read, never written.
LEGACY_DELTA_E_DATASET = "deltaE"
FINITE_Q_GROUP = "finite_q"
#: Root attribute: the one-particle basis the band indices label.
DIPOLE_BASIS_ATTR = "basis"
#: Root attribute and value of the current layout; absent reads 1.
DIPOLE_FORMAT_ATTR = "format_version"
DIPOLE_FORMAT_VERSION = 2
#: Root attributes: the absolute 0-based band range ``[band_min, band_max)``
#: the stored band axis holds.  Every writer stores from band 0; a file
#: written before the stamp holds ``[0, nb_stored)``.
DIPOLE_BAND_MIN_ATTR = "band_min"
DIPOLE_BAND_MAX_ATTR = "band_max"
#: Per-dataset attr naming the k-set ``dipole_cart`` is stored on (absent => ``"full_bz"``).
K_STORAGE_ATTR = "k_storage"
K_STORAGE_IBZ = "ibz"
K_STORAGE_FULL = "full_bz"
DIPOLE_IRR_IDX_DATASET = "irr_idx_k"
DIPOLE_SYM_IDX_DATASET = "sym_idx_k"
DIPOLE_STAR_ROWS_DATASET = "star_rows"
DIPOLE_POLAR_ACTIONS_DATASET = "polar_time_odd_actions"
DIPOLE_N_SYM_SPATIAL_ATTR = "n_sym_spatial"

__all__ = [
    "BAND_ENERGIES_DATASET",
    "DIPOLE_BAND_MAX_ATTR",
    "DIPOLE_BAND_MIN_ATTR",
    "DIPOLE_BASIS_ATTR",
    "DIPOLE_DATASET",
    "DIPOLE_FORMAT_ATTR",
    "DIPOLE_FORMAT_VERSION",
    "DIPOLE_IRR_IDX_DATASET",
    "DIPOLE_N_SYM_SPATIAL_ATTR",
    "DIPOLE_POLAR_ACTIONS_DATASET",
    "DIPOLE_STAR_ROWS_DATASET",
    "DIPOLE_SYM_IDX_DATASET",
    "FINITE_Q_GROUP",
    "K_STORAGE_ATTR",
    "K_STORAGE_FULL",
    "K_STORAGE_IBZ",
    "LEGACY_DELTA_E_DATASET",
    "DipoleSlabWriter",
    "band_energies_on_full_bz",
    "require_dipole_bands",
    "require_dipole_basis",
    "require_dipole_format",
    "require_dipole_k_grid",
    "velocity_stamp",
    "wfn_psi_basis",
    "delta_e",
    "delta_e_block",
    "delta_e_cv",
    "delta_e_from_energies_sharded",
    "delta_e_sharded",
    "read_band_energies",
    "read_dipole_velocity",
    "energy_extent",
    "finite_q_payload",
    "write_dipole",
]


def band_energies_on_full_bz(wfn, sym, nb: int) -> np.ndarray:
    """``(nk_full, nb)`` WFN eigenvalues, each full-BZ k at its star parent.

    ``sym.irr_idx_k`` must address every full-BZ k.  A table that does not
    refuses by name (``GATE dipole_energy_star_map``); it used to fall back
    to the k's own index, which silently pairs a k with another k's
    energies.
    """
    energies = np.asarray(wfn.energies, dtype=np.float64)
    energies = energies[0] if energies.ndim == 3 else energies
    nk = int(sym.nk_tot)
    parent = np.asarray(sym.irr_idx_k)
    if (energies.ndim != 2 or parent.shape != (nk,)
            or parent.size == 0 or int(parent.min()) < 0
            or int(parent.max()) >= energies.shape[0]
            or energies.shape[1] < int(nb)):
        raise ValueError(
            "GATE dipole_energy_star_map: got irr_idx_k shape "
            f"{parent.shape} over WFN energies {energies.shape}; want one "
            f"parent row per full-BZ k (nk={nk}) inside the WFN's "
            f"{energies.shape[0] if energies.ndim == 2 else '?'} rows and "
            f">= {int(nb)} bands; why: a missing parent pairs a k with "
            "another k's energies; fix: rebuild the symmetry tables from "
            "this WFN (WfnLoader.symmetry()).")
    return np.ascontiguousarray(energies[parent, :int(nb)])


def finite_q_payload(*, rho_cvkq, v_cvkq, kminq_idx, iq_list, n_occ, v_lo,
                     c_hi, alpha_cvkq=None, ward_residual_cvkq=None) -> dict:
    """The ``finite_q/`` group for :func:`write_dipole`: datasets and attrs."""
    datasets = {
        "rho_cvkq": (rho_cvkq, None),
        "v_cvkq": (v_cvkq, None),
        "kminq_idx": (kminq_idx, None),
        "iq_list": (np.asarray(iq_list, dtype=np.int32), None),
    }
    attrs = {
        "n_occ": int(n_occ), "v_lo": int(v_lo), "c_hi": int(c_hi),
        "note": (
            "rho_cvkq[c, v, k, q] = <u_{c, k-q}|u_{v, k}>_cell; "
            "v_cvkq[a, c, v, k, q] = symmetric (v_R + v_L)/2 of "
            "<u_{c, k-q}|v^a|u_{v, k}>_cell  (kinetic + VNL); "
            "kminq_idx[k, q] = canonical k-q index in unfolded_kpts."),
    }
    if alpha_cvkq is not None:
        from common.bispinor_init import (
            ALPHA_FS, DIRAC_ALPHA_VERTEX_PROVENANCE,
            KINETIC_BALANCE_LIFT_PROVENANCE, NO_PAIR_DIRAC_CURRENT_MODEL)
        datasets["alpha_cvkq"] = (alpha_cvkq, {
            "operator": "<u_{c,k-q}|alpha_i=gamma^0 gamma^i|u_{v,k}>_cell",
            "units": "dimensionless",
            "normalization": (
                "same unrenormalized kinetic-balance four-spinors as rho_cvkq"),
        })
        datasets["ward_residual_cvkq"] = (ward_residual_cvkq, {
            "units": "rydberg",
            "formula": ("(E_c(k-q)-E_v(k))_Ry*rho_cvkq + "
                        "q_cart_bohr^-1 dot (2*alpha_cvkq/alpha_fs)"),
            "energy_source": "WFN mean-field eigenvalues",
        })
        attrs.update({
            "selected_current_model": NO_PAIR_DIRAC_CURRENT_MODEL,
            "selected_current_lift": KINETIC_BALANCE_LIFT_PROVENANCE,
            "selected_current_operator": DIRAC_ALPHA_VERTEX_PROVENANCE,
            "selected_current_gauge_completion": "none_diagnostic_only",
            "alpha_fs": float(ALPHA_FS),
        })
    return {"datasets": datasets, "attrs": attrs}


def wfn_psi_basis(wfn_path) -> str:
    """``"qp"`` when ``wfn_path`` carries the QP-WFN stamp, else ``"dft"``."""
    from .restart_bundle import read_qp_wfn_stamp
    return "qp" if read_qp_wfn_stamp(wfn_path) is not None else "dft"


def require_dipole_basis(attrs, *, dipole_path, wfn_path) -> None:
    """Refuse a dipole whose band basis is not the basis of ``wfn_path``'s ψ.

    ``gw.qsgw_head.write_qsgw_dipole`` stamps ``basis = "qp"`` (U^H v U
    between the SC map's QP states); ``psp.get_dipole_mtxels`` stamps the
    basis of the WFN it read.  A file with no stamp reads ``"dft"``.
    Contracting one basis's velocities with the other's exciton amplitudes
    keeps every shape and is silently wrong absorption.
    """
    from pathlib import Path
    if wfn_path is None or not Path(wfn_path).is_file():
        raise ValueError(
            f"GATE dipole_basis: {dipole_path!s} needs the physical operator's "
            f"existing WFN reference path, got {wfn_path!r}")
    got = attrs.get(DIPOLE_BASIS_ATTR, "dft")
    got = got.decode() if isinstance(got, bytes) else str(got)
    want = wfn_psi_basis(wfn_path)
    if got != want:
        raise ValueError(
            f"GATE dipole_basis: {dipole_path!s} holds velocities between "
            f"{got!r}-basis states, but the wavefunctions ({wfn_path!s}) are "
            f"{want!r}-basis states.  Build the dipole from the WFN the BSE "
            f"runs on (python -m psp.get_dipole_mtxels -i <deck>); "
            f"dipole_qsgw.h5 pairs only with a QP WFN.")


def prov_ne(got, expected) -> bool:
    """True when a ``prov_*`` attribute differs from the run's value.

    A string compares as text (an HDF5 ``bytes`` attribute decoded); any
    other value as an integer (bools and band counts).  The one comparator of
    the dipole stamps (``file_io.restart_bundle``).
    """
    if isinstance(expected, str):
        got = got.decode() if isinstance(got, bytes) else str(got)
        return got != expected
    return int(np.asarray(got)) != int(expected)


def require_dipole_format(attrs, *, dipole_path) -> None:
    """Refuse a ``dipole.h5`` written before :data:`DIPOLE_FORMAT_VERSION`.

    ``attrs`` are the file's root attributes (an h5py ``AttributeManager`` or
    a dict).  A version-1 file (no stamp) predates the one-operator velocity
    and cannot say which assembly built it.
    """
    raw = attrs.get(DIPOLE_FORMAT_ATTR, 1)
    got = int(np.asarray(raw).reshape(-1)[0])
    if got != DIPOLE_FORMAT_VERSION:
        raise ValueError(
            f"GATE dipole_format_version: {dipole_path!s} has dipole format "
            f"version {got}; want {DIPOLE_FORMAT_VERSION}; why: files before "
            f"version {DIPOLE_FORMAT_VERSION} may hold a velocity other than "
            f"i[H, r] and carry no stamp that says which; fix: regenerate "
            f"dipole.h5 (python -m psp.get_dipole_mtxels -i <deck>).")


def require_dipole_bands(attrs, nb_stored: int, band_lo: int, band_hi: int, *,
                         dipole_path, where: str) -> None:
    """Refuse a dipole whose stored bands do not cover ``[band_lo, band_hi)``.

    ``attrs`` are the file's root attributes (``{}`` when the caller holds
    only the array), ``nb_stored`` the stored band axis, and the range is in
    absolute 0-based band indices.  The stored range is ``[band_min,
    band_max)`` (:data:`DIPOLE_BAND_MIN_ATTR`), ``[0, nb_stored)`` when
    unstamped.  Readers index the stored axis as absolute bands, so a file
    that does not start at band 0, or whose stamp disagrees with its axis,
    refuses too.  A short file used to slice to a shorter window silently.
    """
    lo = int(np.asarray(attrs.get(DIPOLE_BAND_MIN_ATTR, 0)).reshape(-1)[0])
    hi = int(np.asarray(attrs.get(DIPOLE_BAND_MAX_ATTR, lo + int(nb_stored))).reshape(-1)[0])
    if lo != 0 or hi - lo != int(nb_stored) or not 0 <= band_lo < band_hi <= hi:
        raise ValueError(
            f"GATE dipole_band_window: {dipole_path!s} stores bands "
            f"[{lo},{hi}) ({int(nb_stored)} on its axis); want [0, n) covering "
            f"the {where} [{int(band_lo)},{int(band_hi)}); why: the band axis "
            f"is read as absolute bands from 0, and a file short of the window "
            f"slices to fewer bands than the window holds; fix: regenerate it "
            f"with python -m psp.get_dipole_mtxels and nval/ncond/number_bands "
            f"reaching band {int(band_hi)}.")


def require_dipole_k_grid(attrs, nk: int, *, dipole_path) -> None:
    """Refuse a dipole whose full-BZ k list is not the BSE bundle's.

    ``dipole_cart`` is contracted against the transition index ``(c, v, k)``,
    so the file's k list must be the bundle's, in the bundle's order.  A
    coarse file sliced onto a ``kgrid_fine`` bundle used to crash after the
    eigensolve; a ``kgrid_fine`` bundle carries its own dipoles
    (``bse.bse_densify.densified_dipoles``) and never slices a file.
    """
    got = int(attrs.get("nk", -1))
    if got != int(nk):
        raise ValueError(
            f"GATE dipole_k_grid: {dipole_path!s} holds nk={got} k-points; "
            f"want the BSE bundle's nk={int(nk)}; why: the dipole is "
            f"contracted against the transition index (c, v, k), so the two "
            f"k lists must be one list in one order; fix: the dipole.h5 of "
            f"the deck's WFN (python -m psp.get_dipole_mtxels -i <deck>).")


def require_dipole_wfn_fingerprint(attrs, *, dipole_path, wfn_path, want) -> None:
    """Refuse a velocity stamped for another WFN than the one it is contracted with.

    ``want`` is ``common.parallel_transport.wfn_fingerprint`` of ``wfn_path``
    (the caller holds the loader).  Shapes cannot tell: another NSCF, cutoff
    or structure on the same k grid has the same ``(nk, nb)``.  A file with
    no ``prov_wfn_sha256`` stamp refuses too.
    """
    got = attrs.get("prov_wfn_sha256")
    got = got.decode() if isinstance(got, bytes) else got
    if got != want:
        raise ValueError(
            f"GATE velocity_wfn_fingerprint: {dipole_path!s} is stamped for WFN "
            f"{got!r}, not {wfn_path!s} ({want!r}); why: the velocity is "
            f"contracted against this WFN's states, and another WFN's file with "
            f"the same k list passes every shape check; fix: the dipole.h5 built "
            f"from this WFN, or the SC run's dipole_qsgw.h5 beside its WFN_qp.h5")


def velocity_stamp(path, *, wfn, wfn_path) -> tuple[str, str, np.ndarray]:
    """``(velocity label, basis, band_energies)`` of a velocity of ``wfn``'s states.

    Refuses another basis (:func:`require_dipole_basis`) or another WFN's
    ``prov_wfn_sha256``.  A ``psp.get_dipole_mtxels`` file has no
    ``velocity`` attribute: it is the DFT ``p + i[V_NL, r]``.
    """
    import h5py
    from common.parallel_transport import wfn_fingerprint

    def text(value):
        return value.decode() if isinstance(value, bytes) else value

    with open_h5_settled(str(path), "r") as h5:
        attrs = dict(h5.attrs)
        energies = np.asarray(h5[BAND_ENERGIES_DATASET][()], dtype=np.float64)
    require_dipole_format(attrs, dipole_path=path)
    require_dipole_basis(attrs, dipole_path=path, wfn_path=wfn_path)
    require_dipole_wfn_fingerprint(attrs, dipole_path=path, wfn_path=wfn_path,
                                   want=wfn_fingerprint(wfn))
    label = text(attrs.get("velocity", "p + i[V_NL, r] (DFT velocity)"))
    return str(label), str(text(attrs.get(DIPOLE_BASIS_ATTR, "dft"))), energies


@functools.lru_cache(maxsize=None)
def _moveaxis_1_0(mesh):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _move(v):
        return jnp.moveaxis(v, 1, 0)

    return jax.jit(
        _move, out_shardings=NamedSharding(mesh, P(None, None, "x", "y")))


def _dipole_ibz_tables(sym):
    """Build self-contained star-wedge unfold tables for ``k_storage='ibz'``."""
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps

    irr, sidx, nss = symmetry_maps.star_tables_of(sym)
    star = symmetry_maps.KStarMap(irr, sidx, nss)
    rot = np.asarray(
        sym.cartesian_action(sidx, axial=False, time_odd=True), dtype=np.float64)
    ref = star.rows[star.take]
    rot_rel = np.einsum("kij,klj->kil", rot, rot[ref])
    return {
        "n_orbits": int(star.nk_irr),
        "nk_full": int(star.nk_full),
        "n_sym_spatial": int(nss),
        "irr_take": np.asarray(star.take, dtype=np.int32),
        "sym_idx_k": np.asarray(sidx, dtype=np.int32),
        "star_rows": np.asarray(star.rows, dtype=np.int32),
        "polar_actions": np.ascontiguousarray(rot_rel, dtype=np.float64),
    }


def write_dipole(path, velocity_kmajor, band_energies, *, mesh, attrs,
                 finite_q=None, nb_rows: int | None = None,
                 k_storage: str = K_STORAGE_FULL, sym=None) -> None:
    """Write ``dipole.h5`` through SlabIO.  COLLECTIVE over ``mesh``.

    ``velocity_kmajor`` is ``(nk_store, 3, nb_pad, nb_pad)``: the sweep's sharded
    output (band axes on ``('x','y')``) or a replicated host array, where
    ``nk_store`` is ``nk_full`` when ``k_storage="full_bz"`` (default, full
    compatibility with ``file_io.restart_bundle``) or ``n_orbits`` (rows at
    ``KStarMap.rows``) when ``k_storage="ibz"`` with ``sym`` supplied.  The
    logical ``nb`` comes from ``band_energies``, ``(nk_full, nb)``; pad rows past
    it are dropped by SlabIO.  When ``nb_rows`` is given (``1 <= nb_rows <= nb``),
    only the leading ``nb_rows`` band rows are written to ``dipole_cart``.
    ``attrs`` are the root attributes.
    ``finite_q`` is ``None`` or ``{"datasets": {name: (array, attrs)},
    "attrs": {...}}``, all replicated host values.
    """
    energies = np.asarray(band_energies, dtype=np.float64)
    nk, nb = (int(n) for n in energies.shape)
    nrows = nb if nb_rows is None else int(nb_rows)
    if not 1 <= nrows <= nb:
        raise ValueError(f"nb_rows={nrows} must lie in [1, {nb}]")
    if k_storage not in (K_STORAGE_FULL, K_STORAGE_IBZ):
        raise ValueError(
            f"write_dipole: k_storage must be {K_STORAGE_FULL!r} or "
            f"{K_STORAGE_IBZ!r}; got {k_storage!r}")
    with DipoleSlabWriter(path, nk=nk, nb=nb, mesh=mesh, nb_rows=nrows,
                          k_storage=k_storage, sym=sym) as writer:
        nk_store = writer.nk_stored
        if (len(velocity_kmajor.shape) != 4
                or tuple(velocity_kmajor.shape[:2]) != (nk_store, 3)
                or velocity_kmajor.shape[-2] < nrows
                or velocity_kmajor.shape[-1] < nb):
            raise ValueError(
                f"velocity must be (nk_store={nk_store}, 3, >= {nrows}, >= {nb}); got "
                f"{tuple(velocity_kmajor.shape)}")
        writer.write_k_slab(velocity_kmajor, k_offset=0)
        writer.finalize(energies, attrs=attrs, finite_q=finite_q)


class DipoleSlabWriter:
    """Collective k-streaming SlabIO writer for ``dipole.h5``.

    Produces the exact same HDF5 layout, dataset shapes, and root attributes as
    :func:`write_dipole`, while letting the producer stream one IBZ k-tile (and
    its unfolded star) at a time so full-BZ ``(nk, 3, nb, nb)`` never has to
    reside in device HBM simultaneously.  Supports ``k_storage="full_bz"``
    (default) and star-wedge ``k_storage="ibz"``.
    """

    def __init__(self, path, *, nk: int, nb: int, mesh,
                 nb_rows: int | None = None,
                 k_storage: str = K_STORAGE_FULL, sym=None):
        from .slab_io import SlabIO

        if k_storage not in (K_STORAGE_FULL, K_STORAGE_IBZ):
            raise ValueError(
                f"DipoleSlabWriter: k_storage must be {K_STORAGE_FULL!r} or "
                f"{K_STORAGE_IBZ!r}; got {k_storage!r}")
        self.path = str(path)
        self.nk = int(nk)
        self.nb = int(nb)
        self.nb_rows = self.nb if nb_rows is None else int(nb_rows)
        if not 1 <= self.nb_rows <= self.nb:
            raise ValueError(
                f"DipoleSlabWriter: nb_rows={self.nb_rows} must lie in [1, {self.nb}]")
        self.k_storage = str(k_storage)
        self._ibz_tables = None
        if self.k_storage == K_STORAGE_IBZ:
            if sym is None:
                raise ValueError(
                    "DipoleSlabWriter: k_storage='ibz' requires sym=SymMaps")
            self._ibz_tables = _dipole_ibz_tables(sym)
            if self._ibz_tables["nk_full"] != self.nk:
                raise ValueError(
                    f"DipoleSlabWriter: sym.nk_tot={self._ibz_tables['nk_full']} "
                    f"!= nk={self.nk}")
            self.nk_stored = int(self._ibz_tables["n_orbits"])
            ds_attrs = {
                K_STORAGE_ATTR: K_STORAGE_IBZ,
                DIPOLE_N_SYM_SPATIAL_ATTR: int(self._ibz_tables["n_sym_spatial"]),
            }
        else:
            self.nk_stored = self.nk
            ds_attrs = None
        self.mesh = mesh
        self._io = SlabIO(self.path, mode="w", mesh=mesh)
        self._io.create_dataset(
            DIPOLE_DATASET, shape=(3, self.nk_stored, self.nb_rows, self.nb),
            dtype=np.complex128, attrs=ds_attrs)
        self._finalized = False

    def __enter__(self) -> "DipoleSlabWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def write_k_slab(self, velocity_kmajor, *, k_offset: int,
                     sync: bool = False) -> None:
        """Write a contiguous k-slab ``(nk_slab, 3, >=nb_rows, >=nb)`` at ``k_offset``."""
        import jax

        k0 = int(k_offset)
        if len(velocity_kmajor.shape) != 4 or int(velocity_kmajor.shape[1]) != 3:
            raise ValueError(
                f"DipoleSlabWriter.write_k_slab: expected (nk_slab, 3, nr, nc); "
                f"got {tuple(velocity_kmajor.shape)}")
        nk_slab = int(velocity_kmajor.shape[0])
        if nk_slab == 0:
            return
        if k0 < 0 or k0 + nk_slab > self.nk_stored:
            raise ValueError(
                f"DipoleSlabWriter.write_k_slab: slice [{k0}, {k0 + nk_slab}) "
                f"out of bounds for nk_stored={self.nk_stored}")
        if isinstance(velocity_kmajor, jax.Array):
            velocity = _moveaxis_1_0(self.mesh)(velocity_kmajor)
        else:
            velocity = np.ascontiguousarray(np.moveaxis(
                np.asarray(velocity_kmajor, dtype=np.complex128), 1, 0))
        self._io.write_slab(DIPOLE_DATASET, velocity, offset=(0, k0, 0, 0))
        if sync:
            self._io.sync_writes()

    def finalize(self, band_energies, *, attrs, finite_q=None) -> None:
        """Stamp ``band_energies``, optional ``finite_q``, and root provenance attributes."""
        energies = np.asarray(band_energies, dtype=np.float64)
        if energies.shape != (self.nk, self.nb):
            raise ValueError(
                f"DipoleSlabWriter.finalize: band_energies must be "
                f"({self.nk}, {self.nb}); got {energies.shape}")
        self._io.write_attr(BAND_ENERGIES_DATASET, energies)
        if self._ibz_tables is not None:
            self._io.write_attr(DIPOLE_IRR_IDX_DATASET, self._ibz_tables["irr_take"])
            self._io.write_attr(DIPOLE_SYM_IDX_DATASET, self._ibz_tables["sym_idx_k"])
            self._io.write_attr(DIPOLE_STAR_ROWS_DATASET, self._ibz_tables["star_rows"])
            self._io.write_attr(
                DIPOLE_POLAR_ACTIONS_DATASET, self._ibz_tables["polar_actions"])
        if finite_q is not None:
            for name, (value, ds_attrs) in finite_q["datasets"].items():
                self._io.write_attr(f"{FINITE_Q_GROUP}/{name}", value)
                if ds_attrs:
                    self._io.stamp_dataset_attrs(f"{FINITE_Q_GROUP}/{name}",
                                                 ds_attrs)
            self._io.stamp_dataset_attrs(FINITE_Q_GROUP, dict(finite_q["attrs"]))
        root_attrs = {
            **dict(attrs),
            DIPOLE_FORMAT_ATTR: DIPOLE_FORMAT_VERSION,
            DIPOLE_BAND_MIN_ATTR: 0,
            DIPOLE_BAND_MAX_ATTR: self.nb,
        }
        if self.k_storage == K_STORAGE_IBZ:
            root_attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
            root_attrs[DIPOLE_N_SYM_SPATIAL_ATTR] = int(
                self._ibz_tables["n_sym_spatial"])
        if self.nb_rows != self.nb:
            root_attrs["dipole_band_rows"] = int(self.nb_rows)
        self._io.stamp_dataset_attrs("/", root_attrs)
        self._finalized = True

    def close(self) -> None:
        if self._io is not None:
            self._io.close()
            self._io = None


def _decode_attr_str(val, default: str) -> str:
    if val is None:
        return default
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def read_dipole_velocity(
    path,
    *,
    mesh,
    sym=None,
    band_rows: tuple[int, int] | None = None,
    band_cols: tuple[int, int] | None = None,
    band_shape: tuple[int, int] | None = None,
    rows=None,
):
    """Read ``dipole_cart`` at ``P(None, None, 'x', 'y')``, unfolding ``k_storage='ibz'`` on read.

    Supports both legacy/full-BZ ``dipole.h5`` files (absent or
    ``k_storage="full_bz"``) and star-wedge ``k_storage="ibz"`` files.  When
    ``k_storage="ibz"``, reads only the ``n_orbits`` stored rows via SlabIO and
    unfolds polar time-odd through :func:`symmetry_maps.unfold_vector` (when
    ``sym`` is given) or the self-contained star tables stored in the file.
    Returns ``(velocity (3, n_k_out, rp, cp), attrs)``.
    """
    from jax.sharding import PartitionSpec as P
    from runtime.padding import padded_axis
    from .commit_state import rank0_read_payload
    from .slab_io import SlabIO

    def _meta():
        with open_h5_settled(str(path), "r") as f:
            at = dict(f.attrs)
            require_dipole_format(at, dipole_path=path)
            ds = f[DIPOLE_DATASET]
            sh = tuple(int(s) for s in ds.shape)
            if len(sh) != 4 or sh[0] != 3:
                raise ValueError(
                    f"{path}: {DIPOLE_DATASET} must have shape (3, nk, nr, nc); got {sh}")
            k_store = _decode_attr_str(
                ds.attrs.get(K_STORAGE_ATTR, at.get(K_STORAGE_ATTR)),
                K_STORAGE_FULL)
            nk_stored, nr_file, nc_file = sh[1], sh[2], sh[3]
            nk_full = int(at.get("nk", nk_stored))
            ibz_meta = None
            if k_store == K_STORAGE_IBZ:
                nss = int(ds.attrs.get(
                    DIPOLE_N_SYM_SPATIAL_ATTR,
                    at.get(DIPOLE_N_SYM_SPATIAL_ATTR, 1)))
                ibz_meta = (
                    np.asarray(f[DIPOLE_IRR_IDX_DATASET][:], dtype=np.int32),
                    np.asarray(f[DIPOLE_SYM_IDX_DATASET][:], dtype=np.int32),
                    np.asarray(f[DIPOLE_STAR_ROWS_DATASET][:], dtype=np.int32),
                    np.asarray(f[DIPOLE_POLAR_ACTIONS_DATASET][:], dtype=np.float64),
                    nss,
                )
            return at, k_store, nk_stored, nk_full, nr_file, nc_file, ibz_meta

    attrs, k_store, nk_stored, nk_full, nr_file, nc_file, ibz_meta = rank0_read_payload(
        str(path), stage="dipole.read_dipole_velocity/meta", read=_meta, mesh=mesh)
    r0, r1 = (0, nr_file) if band_rows is None else (int(band_rows[0]), int(band_rows[1]))
    c0, c1 = (0, nc_file) if band_cols is None else (int(band_cols[0]), int(band_cols[1]))
    require_dipole_bands(attrs, nr_file, r0, r1, dipole_path=path, where="dipole row window")
    require_dipole_bands(attrs, nc_file, c0, c1, dipole_path=path, where="dipole col window")
    nr, nc = r1 - r0, c1 - c0
    spec = P(None, None, "x", "y")
    if band_shape is None:
        rp = int(padded_axis(nr, mesh, name="dipole velocity rows", spec=spec, axis=2).carrier)
        cp = int(padded_axis(nc, mesh, name="dipole velocity cols", spec=spec, axis=3).carrier)
    else:
        rp, cp = int(band_shape[0]), int(band_shape[1])

    with SlabIO(str(path), mode="r", mesh=mesh) as io:
        stored = io.read_slab(
            DIPOLE_DATASET,
            shape=(3, nk_stored, rp, cp),
            offset=(0, 0, r0, c0),
            valid_shape=(3, nk_stored, nr, nc),
            dtype=np.complex128,
            partition_spec=spec,
        )

    if k_store != K_STORAGE_IBZ:
        if rows is not None:
            sel = np.asarray(rows, dtype=np.int64).reshape(-1)
            stored = stored[:, sel]
        return stored, attrs

    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps

    v_kmajor = _moveaxis_1_0(mesh)(stored)                      # (n_orbits, 3, rp, cp)
    if sym is not None:
        v_full_k = symmetry_maps.unfold_vector(
            sym, v_kmajor, wedge="star", axial=False, time_odd=True,
            component_axis=-3, rows=rows)
    else:
        irr_take, sidx, star_rows, polar_actions, nss = ibz_meta
        trs_all = (sidx >= nss)
        ref = star_rows[irr_take]
        trs_rel = trs_all ^ trs_all[ref]
        if rows is not None:
            sel = np.asarray(rows, dtype=np.int64).reshape(-1)
            take_sel = irr_take[sel]
            trs_sel = trs_rel[sel]
            rot_sel = polar_actions[sel]
        else:
            take_sel = irr_take
            trs_sel = trs_rel
            rot_sel = polar_actions
        v_full_k = symmetry_maps.apply_band_matrix_symmetry(
            v_kmajor[take_sel],
            antiunitary=trs_sel,
            component_mix=rot_sel,
            component_axis=-3,
        )
    velocity = _moveaxis_1_0(mesh)(v_full_k)                    # (3, n_out, rp, cp)
    return velocity, attrs


def energy_extent(h5) -> tuple[int, ...] | None:
    """``(nk, nb)`` of the ΔE a file describes, from whichever table it has."""
    if BAND_ENERGIES_DATASET in h5:
        return tuple(int(n) for n in h5[BAND_ENERGIES_DATASET].shape)
    if LEGACY_DELTA_E_DATASET in h5:
        shape = tuple(int(n) for n in h5[LEGACY_DELTA_E_DATASET].shape)
        return shape[:1] + shape[-1:] if len(shape) == 3 else shape
    return None


def _whole_float64(h5, name) -> np.ndarray | None:
    """Host read of one small table on this process; ``None`` if absent.

    ``band_energies`` is ``(nk, nb)``.  A legacy ``deltaE`` is
    ``(nk, nb, nb)``, the same serial read ``load_dipole_h5`` always did.
    """
    if name not in h5:
        return None
    return np.asarray(h5[name][:], dtype=np.float64)


def _band_energies(h5) -> np.ndarray | None:
    return _whole_float64(h5, BAND_ENERGIES_DATASET)


def read_band_energies(path) -> np.ndarray:
    """``(nk, nb)`` float64 ``band_energies`` of a current-format ``dipole.h5`` (Ry).

    The full-BZ eigenvalues the producer wrote beside ``dipole_cart``; a
    file without the table (written before 2026-09-25) or of an older format
    refuses.
    """
    import h5py
    with open_h5_settled(str(path), "r") as h5:
        require_dipole_format(h5.attrs, dipole_path=path)
        energies = _band_energies(h5)
    if energies is None:
        raise KeyError(f"{path!s} has no {BAND_ENERGIES_DATASET!r} table; "
                       "regenerate it with python -m psp.get_dipole_mtxels")
    return energies


def delta_e_block(
    h5,
    *,
    row_slice: slice | tuple[int, int] | None = None,
    col_slice: slice | tuple[int, int] | None = None,
) -> np.ndarray:
    """``(nk, nr, nc)`` float64 ``E_m(k) − E_n(k)`` for a selected band block.

    When ``band_energies`` is stored (all current ``dipole.h5`` files), computes
    the block on the fly from the ``(nk, nb)`` table without materializing the
    full ``(nk, nb, nb)`` cube.  For legacy files storing ``deltaE``, slices
    only the requested block from HDF5.
    """
    r_sl = slice(*row_slice) if isinstance(row_slice, tuple) else (
        slice(None) if row_slice is None else row_slice)
    c_sl = slice(*col_slice) if isinstance(col_slice, tuple) else (
        slice(None) if col_slice is None else col_slice)
    energies = _band_energies(h5)
    if energies is not None:
        return energies[:, r_sl, None] - energies[:, None, c_sl]
    if LEGACY_DELTA_E_DATASET in h5:
        return np.asarray(h5[LEGACY_DELTA_E_DATASET][:, r_sl, c_sl], dtype=np.float64)
    raise KeyError(
        f"{getattr(h5, 'filename', 'dipole.h5')} has neither "
        f"{BAND_ENERGIES_DATASET!r} nor {LEGACY_DELTA_E_DATASET!r}; it is "
        "not a psp.get_dipole_mtxels artifact")


def delta_e(
    h5,
    *,
    row_slice: slice | tuple[int, int] | None = None,
    col_slice: slice | tuple[int, int] | None = None,
) -> np.ndarray:
    """``(nk, nr, nc)`` float64 ``E_m(k) − E_n(k)`` of an open ``dipole.h5``.

    With default ``row_slice=None, col_slice=None``, returns the full
    ``(nk, nb, nb)`` table (small files and tests).  Pass slices to avoid
    materializing the full square.
    """
    return delta_e_block(h5, row_slice=row_slice, col_slice=col_slice)


def delta_e_cv(h5, *, nv: int, nc: int) -> np.ndarray | None:
    """``(nk, nc, nv)`` ``E_c − E_v`` for ``c = nv..nv+nc``, ``v < nv``.

    ``None`` for a legacy file, whose stored table the caller reads
    through SlabIO instead.
    """
    energies = _band_energies(h5)
    if energies is None:
        return None
    return (energies[:, nv:nv + nc, None] - energies[:, None, :nv])


@functools.lru_cache(maxsize=16)
def _delta_e_sharded_kernel(mesh, nr: int, nc: int, rp: int, cp: int):
    """Compiled ``shard_map`` builder for ``E_m - E_n`` at ``P(None, 'x', 'y')``."""
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    tr = rp // px
    tc = cp // py

    def _build(er, ec):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        r_idx = ix * tr + jnp.arange(tr, dtype=jnp.int32)
        c_idx = iy * tc + jnp.arange(tc, dtype=jnp.int32)
        r_valid = r_idx < nr
        c_valid = c_idx < nc
        r_safe = jnp.minimum(r_idx, max(nr - 1, 0))
        c_safe = jnp.minimum(c_idx, max(nc - 1, 0))
        de = er[:, r_safe, None] - ec[:, None, c_safe]
        valid = r_valid[None, :, None] & c_valid[None, None, :]
        return jnp.where(valid, de, jnp.inf)

    return jax.jit(shard_map(
        _build,
        mesh=mesh,
        in_specs=(P(), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    ))


def delta_e_from_energies_sharded(
    energies,
    *,
    mesh,
    band_rows: tuple[int, int] | None = None,
    band_cols: tuple[int, int] | None = None,
    band_shape: tuple[int, int] | None = None,
):
    """Build 2D-sharded ``(nk, rp, cp)`` ``E_m − E_n`` at ``P(None, 'x', 'y')``.

    Computes differences lazily per shard directly from the ``(nk, nb)`` band
    energies table so neither host nor device ever allocates a replicated
    ``(nk, nb, nb)`` matrix.  Carrier-padded entries beyond ``(nr, nc)`` carry
    ``+inf`` (matching ``file_io.restart_bundle.load_dipole_h5``).
    """
    from common.collectives import replicate_to_mesh
    from jax.sharding import PartitionSpec as P
    from runtime.padding import padded_axis

    e_np = np.asarray(energies, dtype=np.float64)
    if e_np.ndim != 2:
        raise ValueError(f"energies must be 2D (nk, nb), got shape {e_np.shape}")
    nk, nb = int(e_np.shape[0]), int(e_np.shape[1])
    r0, r1 = (0, nb) if band_rows is None else (int(band_rows[0]), int(band_rows[1]))
    c0, c1 = (0, nb) if band_cols is None else (int(band_cols[0]), int(band_cols[1]))
    nr, nc = r1 - r0, c1 - c0
    spec = P(None, "x", "y")
    if band_shape is None:
        rp = int(padded_axis(nr, mesh, name="dipole deltaE rows", spec=spec, axis=1).carrier)
        cp = int(padded_axis(nc, mesh, name="dipole deltaE cols", spec=spec, axis=2).carrier)
    else:
        rp, cp = int(band_shape[0]), int(band_shape[1])
        if rp < nr or cp < nc or rp % int(mesh.shape["x"]) or cp % int(mesh.shape["y"]):
            raise ValueError(
                "band_shape must cover the selected window and tile mesh ('x', 'y')")
    er = replicate_to_mesh(np.ascontiguousarray(e_np[:, r0:r1]), mesh)
    ec = replicate_to_mesh(np.ascontiguousarray(e_np[:, c0:c1]), mesh)
    return _delta_e_sharded_kernel(mesh, nr, nc, rp, cp)(er, ec)


@functools.lru_cache(maxsize=16)
def _mask_legacy_delta_e_kernel(mesh, nr: int, nc: int, rp: int, cp: int):
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    tr, tc = rp // px, cp // py
    spec = P(None, "x", "y")

    def _mask_pad(d_loc):
        r_idx = jax.lax.axis_index("x") * tr + jnp.arange(tr, dtype=jnp.int32)
        c_idx = jax.lax.axis_index("y") * tc + jnp.arange(tc, dtype=jnp.int32)
        valid = (r_idx < nr)[None, :, None] & (c_idx < nc)[None, None, :]
        return jnp.where(valid, d_loc, jnp.inf)

    return jax.jit(shard_map(
        _mask_pad, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False,
    ))


def delta_e_sharded(
    path,
    *,
    mesh,
    band_rows: tuple[int, int] | None = None,
    band_cols: tuple[int, int] | None = None,
    band_shape: tuple[int, int] | None = None,
):
    """Read ``ΔE`` directly into ``P(None, 'x', 'y')`` without ``(nk, nb, nb)`` replication.

    Current-format files read only the ``(nk, nb)`` ``band_energies`` table and
    materialize ``E_m − E_n`` per shard via :func:`delta_e_from_energies_sharded`.
    Legacy files (storing ``deltaE``) read their 2D shard directly via SlabIO.
    """
    from .commit_state import rank0_read_payload
    from jax.sharding import PartitionSpec as P
    from runtime.padding import padded_axis
    from .slab_io import SlabIO

    def _meta():
        with open_h5_settled(str(path), "r") as h5:
            require_dipole_format(h5.attrs, dipole_path=path)
            if BAND_ENERGIES_DATASET in h5:
                return True, np.asarray(h5[BAND_ENERGIES_DATASET][:], dtype=np.float64), None
            if LEGACY_DELTA_E_DATASET in h5:
                sh = tuple(int(s) for s in h5[LEGACY_DELTA_E_DATASET].shape)
                return False, None, sh
            raise KeyError(
                f"{path!s} has neither {BAND_ENERGIES_DATASET!r} nor "
                f"{LEGACY_DELTA_E_DATASET!r}; it is not a psp.get_dipole_mtxels artifact")

    has_e, energies_np, legacy_shape = rank0_read_payload(
        str(path), stage="dipole.delta_e_sharded/meta", read=_meta, mesh=mesh)
    if has_e:
        return delta_e_from_energies_sharded(
            energies_np, mesh=mesh, band_rows=band_rows,
            band_cols=band_cols, band_shape=band_shape)
    nk, nb, _ = legacy_shape
    r0, r1 = (0, nb) if band_rows is None else (int(band_rows[0]), int(band_rows[1]))
    c0, c1 = (0, nb) if band_cols is None else (int(band_cols[0]), int(band_cols[1]))
    nr, nc = r1 - r0, c1 - c0
    spec = P(None, "x", "y")
    if band_shape is None:
        rp = int(padded_axis(nr, mesh, name="dipole deltaE rows", spec=spec, axis=1).carrier)
        cp = int(padded_axis(nc, mesh, name="dipole deltaE cols", spec=spec, axis=2).carrier)
    else:
        rp, cp = int(band_shape[0]), int(band_shape[1])
    with SlabIO(str(path), mode="r", mesh=mesh) as io:
        de = io.read_slab(
            LEGACY_DELTA_E_DATASET,
            shape=(nk, rp, cp),
            offset=(0, r0, c0),
            valid_shape=(nk, nr, nc),
            dtype=np.float64,
            partition_spec=spec,
        )
    if rp == nr and cp == nc:
        return de
    return _mask_legacy_delta_e_kernel(mesh, nr, nc, rp, cp)(de)
