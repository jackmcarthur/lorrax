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

from dataclasses import dataclass
import functools
import hashlib
import os
import stat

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
#: Optional root attribute on rectangular ``dipole_cart`` files: leading row count.
DIPOLE_BAND_ROWS_ATTR = "dipole_band_rows"
#: Dataset & group attribute declaring IBZ vs full-BZ k-axis storage.
#: Absent reads as :data:`DIPOLE_K_STORAGE_FULL` for 100% backward compatibility.
DIPOLE_K_STORAGE_ATTR = "k_storage"
DIPOLE_K_STORAGE_IBZ = "ibz"
DIPOLE_K_STORAGE_FULL = "full"
DIPOLE_K_STORAGE_VERSION_ATTR = "k_storage_version"
DIPOLE_K_STORAGE_VERSION = 1
#: Self-contained polar time-odd unfolding tables stored beside IBZ ``dipole_cart``.
STAR_IRR_IDX_DATASET = "star_irr_idx_k"
STAR_IS_ANTI_DATASET = "star_is_anti_k"
STAR_ROT_CART_DATASET = "star_rot_cart_k"
KPOINTS_IBZ_DATASET = "kpoints_ibz"
KPOINTS_FULL_DATASET = "kpoints"

__all__ = [
    "BAND_ENERGIES_DATASET",
    "DIPOLE_BAND_MAX_ATTR",
    "DIPOLE_BAND_MIN_ATTR",
    "DIPOLE_BAND_ROWS_ATTR",
    "DIPOLE_BASIS_ATTR",
    "DIPOLE_DATASET",
    "DIPOLE_FORMAT_ATTR",
    "DIPOLE_FORMAT_VERSION",
    "DIPOLE_K_STORAGE_ATTR",
    "DIPOLE_K_STORAGE_FULL",
    "DIPOLE_K_STORAGE_IBZ",
    "DIPOLE_K_STORAGE_VERSION",
    "DIPOLE_K_STORAGE_VERSION_ATTR",
    "FINITE_Q_GROUP",
    "KPOINTS_FULL_DATASET",
    "KPOINTS_IBZ_DATASET",
    "LEGACY_DELTA_E_DATASET",
    "STAR_IRR_IDX_DATASET",
    "STAR_IS_ANTI_DATASET",
    "STAR_ROT_CART_DATASET",
    "DipoleSlabWriter",
    "DipoleStarTables",
    "authenticate_dipole_h5",
    "band_energies_on_full_bz",
    "band_energies_on_ibz",
    "dipole_identity_sha256",
    "dipole_star_tables",
    "invalidate_dipole_identity_cache",
    "read_dipole_k_storage",
    "read_dipole_star_tables",
    "require_dipole_bands",
    "require_dipole_basis",
    "require_dipole_format",
    "require_dipole_k_grid",
    "take_dipole_k_sharded",
    "unfold_band_energies_np",
    "unfold_band_energies_sharded",
    "unfold_dipole_polar_np",
    "unfold_dipole_polar_sharded",
    "velocity_stamp",
    "wfn_psi_basis",
    "delta_e",
    "delta_e_block",
    "delta_e_cv",
    "delta_e_from_energies_sharded",
    "delta_e_sharded",
    "read_band_energies",
    "energy_extent",
    "finite_q_payload",
    "write_dipole",
]


@dataclass(frozen=True)
class DipoleStarTables:
    """Self-contained IBZ -> full-BZ polar time-odd unfolding tables for ``dipole_cart``.

    For each full-BZ k-point ``k`` in ``0..nk_full-1``:

    * ``p = irr_idx_k[k]`` indexes the stored star-wedge row in ``0..nk_ibz-1``.
    * ``is_anti_k[k]`` is True iff ``k`` is generated from parent ``p`` by an
      antiunitary operation ``g = Theta R_g`` (conjugating the Hermitian velocity
      matrix element, with no transpose needed even for rectangular ``nb_rows < nb``).
    * ``rot_cart_k[k]`` is the ``(3, 3)`` real forward polar time-odd Cartesian
      rotation matrix ``SymMaps.cartesian_action(sym_idx_k[k], axial=False, time_odd=True)``
      (which already incorporates the time-odd minus sign ``-R_fwd`` on antiunitary rows).
    """

    irr_idx_k: np.ndarray
    is_anti_k: np.ndarray
    rot_cart_k: np.ndarray
    kpoints_ibz: np.ndarray | None = None
    kpoints_full: np.ndarray | None = None

    @property
    def nk_full(self) -> int:
        return int(self.irr_idx_k.shape[0])

    @property
    def nk_ibz(self) -> int:
        if self.kpoints_ibz is not None:
            return int(self.kpoints_ibz.shape[0])
        return int(self.irr_idx_k.max()) + 1 if self.irr_idx_k.size else 0

    def validate(self, nk_ibz: int | None = None, *, dipole_path: str = "<dipole>") -> None:
        irr = np.asarray(self.irr_idx_k)
        anti = np.asarray(self.is_anti_k)
        rot = np.asarray(self.rot_cart_k)
        if irr.ndim != 1 or irr.size == 0 or not np.issubdtype(irr.dtype, np.integer):
            raise ValueError(
                f"GATE dipole_star_tables: {dipole_path!s} has invalid "
                f"{STAR_IRR_IDX_DATASET} shape={irr.shape} dtype={irr.dtype}")
        nk_full = int(irr.shape[0])
        if anti.shape != (nk_full,):
            raise ValueError(
                f"GATE dipole_star_tables: {dipole_path!s} {STAR_IS_ANTI_DATASET} "
                f"shape {anti.shape} != ({nk_full},)")
        if rot.shape != (nk_full, 3, 3) or not np.all(np.isfinite(rot)):
            raise ValueError(
                f"GATE dipole_star_tables: {dipole_path!s} {STAR_ROT_CART_DATASET} "
                f"must be finite ({nk_full}, 3, 3); got {rot.shape}")
        if int(irr.min()) < 0:
            raise ValueError(
                f"GATE dipole_star_tables: {dipole_path!s} {STAR_IRR_IDX_DATASET} "
                f"has negative index {int(irr.min())}")
        if nk_ibz is not None and int(irr.max()) >= int(nk_ibz):
            raise ValueError(
                f"GATE dipole_star_tables: {dipole_path!s} {STAR_IRR_IDX_DATASET} "
                f"reaches {int(irr.max())} >= stored nk_ibz={int(nk_ibz)}")
        if self.kpoints_ibz is not None:
            ki = np.asarray(self.kpoints_ibz)
            if ki.ndim != 2 or ki.shape[1] != 3 or (nk_ibz is not None and ki.shape[0] != int(nk_ibz)):
                raise ValueError(
                    f"GATE dipole_star_tables: {dipole_path!s} {KPOINTS_IBZ_DATASET} "
                    f"shape {ki.shape} inconsistent with nk_ibz={nk_ibz}")
        if self.kpoints_full is not None:
            kf = np.asarray(self.kpoints_full)
            if kf.shape != (nk_full, 3):
                raise ValueError(
                    f"GATE dipole_star_tables: {dipole_path!s} {KPOINTS_FULL_DATASET} "
                    f"shape {kf.shape} != ({nk_full}, 3)")


def dipole_star_tables(sym) -> DipoleStarTables:
    """Build self-contained star-wedge polar time-odd unfolding tables from ``SymMaps``."""
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps
    from .kin_ion import star_wedge_kpoints

    has_kpts = hasattr(sym, "unfolded_kpts") and hasattr(sym, "kirr_fullids")
    if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
        nk_full = int(sym.nk_tot)
        full_kpts = (
            np.asarray(sym.unfolded_kpts, dtype=np.float64).copy()
            if has_kpts else None
        )
        tables = DipoleStarTables(
            irr_idx_k=np.arange(nk_full, dtype=np.int32),
            is_anti_k=np.zeros(nk_full, dtype=np.bool_),
            rot_cart_k=np.broadcast_to(
                np.eye(3, dtype=np.float64)[None, :, :], (nk_full, 3, 3)
            ).copy(),
            kpoints_ibz=(full_kpts.copy() if full_kpts is not None else None),
            kpoints_full=full_kpts,
        )
        tables.validate(nk_full)
        return tables

    take, sidx, nss = symmetry_maps.star_wedge_tables(sym)
    irr_idx_k = np.asarray(take, dtype=np.int32)
    sidx_arr = np.asarray(sidx, dtype=np.int32)
    is_anti_k = np.asarray(sidx_arr >= int(nss), dtype=np.bool_)
    rot_cart_k = np.asarray(
        sym.cartesian_action(sidx_arr, axial=False, time_odd=True),
        dtype=np.float64,
    )
    if has_kpts:
        kpts_ibz, kpts_full = star_wedge_kpoints(sym)
        kpts_ibz = np.asarray(kpts_ibz, dtype=np.float64)
        kpts_full = np.asarray(kpts_full, dtype=np.float64)
        n_ibz = int(kpts_ibz.shape[0])
    else:
        kpts_ibz = kpts_full = None
        n_ibz = int(irr_idx_k.max()) + 1 if irr_idx_k.size else 0
    tables = DipoleStarTables(
        irr_idx_k=np.ascontiguousarray(irr_idx_k, dtype=np.int32),
        is_anti_k=np.ascontiguousarray(is_anti_k, dtype=np.bool_),
        rot_cart_k=np.ascontiguousarray(rot_cart_k, dtype=np.float64),
        kpoints_ibz=kpts_ibz,
        kpoints_full=kpts_full,
    )
    tables.validate(n_ibz)
    return tables


def read_dipole_k_storage(grp) -> str:
    """Return ``'ibz'`` or ``'full'`` from ``grp`` / ``grp['dipole_cart']`` attrs.

    Absent ``k_storage`` always reads as ``'full'`` (100% backward compatibility
    with existing full-BZ ``dipole.h5`` / ``onebody.h5`` files).
    """
    raw = None
    if DIPOLE_DATASET in grp and DIPOLE_K_STORAGE_ATTR in grp[DIPOLE_DATASET].attrs:
        raw = grp[DIPOLE_DATASET].attrs[DIPOLE_K_STORAGE_ATTR]
    elif DIPOLE_K_STORAGE_ATTR in grp.attrs:
        raw = grp.attrs[DIPOLE_K_STORAGE_ATTR]
    if raw is None:
        return DIPOLE_K_STORAGE_FULL
    val = _attr_str(raw, DIPOLE_K_STORAGE_FULL).strip().lower()
    if val not in (DIPOLE_K_STORAGE_IBZ, DIPOLE_K_STORAGE_FULL):
        raise ValueError(
            f"GATE dipole_k_storage: unsupported {DIPOLE_K_STORAGE_ATTR}={val!r}; "
            f"expected {DIPOLE_K_STORAGE_IBZ!r} or {DIPOLE_K_STORAGE_FULL!r}")
    return val


def read_dipole_star_tables(grp, *, dipole_path="<dipole>") -> DipoleStarTables | None:
    """Read self-contained IBZ unfolding tables from an open dipole HDF5 group.

    Returns ``None`` for full-BZ files (``k_storage != 'ibz'``).  Refuses loudly
    if ``k_storage == 'ibz'`` but the unfolding tables are missing or inconsistent.
    """
    k_storage = read_dipole_k_storage(grp)
    if k_storage != DIPOLE_K_STORAGE_IBZ:
        return None
    ver_raw = None
    if DIPOLE_DATASET in grp and DIPOLE_K_STORAGE_VERSION_ATTR in grp[DIPOLE_DATASET].attrs:
        ver_raw = grp[DIPOLE_DATASET].attrs[DIPOLE_K_STORAGE_VERSION_ATTR]
    elif DIPOLE_K_STORAGE_VERSION_ATTR in grp.attrs:
        ver_raw = grp.attrs[DIPOLE_K_STORAGE_VERSION_ATTR]
    if ver_raw is not None:
        ver = int(np.asarray(ver_raw).reshape(-1)[0])
        if ver != DIPOLE_K_STORAGE_VERSION:
            raise ValueError(
                f"GATE dipole_k_storage_version: {dipole_path!s} has "
                f"{DIPOLE_K_STORAGE_VERSION_ATTR}={ver}; want {DIPOLE_K_STORAGE_VERSION}")
    missing = [
        name for name in (STAR_IRR_IDX_DATASET, STAR_IS_ANTI_DATASET, STAR_ROT_CART_DATASET)
        if name not in grp
    ]
    if missing:
        raise ValueError(
            f"GATE dipole_star_tables: {dipole_path!s} declares k_storage='ibz' "
            f"but is missing required unfolding table(s): {missing}")
    irr = np.asarray(grp[STAR_IRR_IDX_DATASET][()], dtype=np.int32)
    anti = np.asarray(grp[STAR_IS_ANTI_DATASET][()], dtype=np.bool_)
    rot = np.asarray(grp[STAR_ROT_CART_DATASET][()], dtype=np.float64)
    k_ibz = (
        np.asarray(grp[KPOINTS_IBZ_DATASET][()], dtype=np.float64)
        if KPOINTS_IBZ_DATASET in grp else None
    )
    k_full = (
        np.asarray(grp[KPOINTS_FULL_DATASET][()], dtype=np.float64)
        if KPOINTS_FULL_DATASET in grp else None
    )
    nk_ibz = (
        int(grp[DIPOLE_DATASET].shape[1])
        if DIPOLE_DATASET in grp and len(grp[DIPOLE_DATASET].shape) == 4
        else (int(k_ibz.shape[0]) if k_ibz is not None else None)
    )
    tables = DipoleStarTables(
        irr_idx_k=irr,
        is_anti_k=anti,
        rot_cart_k=rot,
        kpoints_ibz=k_ibz,
        kpoints_full=k_full,
    )
    tables.validate(nk_ibz, dipole_path=str(dipole_path))
    if "nk" in grp.attrs:
        attr_nk = int(np.asarray(grp.attrs["nk"]).reshape(-1)[0])
        if attr_nk != tables.nk_full:
            raise ValueError(
                f"GATE dipole_star_tables: {dipole_path!s} attr nk={attr_nk} "
                f"disagrees with {STAR_IRR_IDX_DATASET} length {tables.nk_full}")
    return tables


def unfold_band_energies_np(
    energies_ibz,
    star: DipoleStarTables,
    *,
    rows=None,
) -> np.ndarray:
    """Unfold scalar time-even ``band_energies`` ``(nk_ibz, nb)`` -> ``(nk_out, nb)``."""
    e = np.asarray(energies_ibz, dtype=np.float64)
    take = (
        np.asarray(star.irr_idx_k, dtype=np.int64)
        if rows is None
        else np.asarray(star.irr_idx_k, dtype=np.int64)[np.asarray(rows, dtype=np.int64)]
    )
    return np.ascontiguousarray(e[take])


def unfold_dipole_polar_np(
    v_ibz,
    star: DipoleStarTables,
    *,
    rows=None,
    component_axis: int = 0,
) -> np.ndarray:
    """Unfold polar time-odd velocity matrix elements on host NumPy.

    Supports ``component_axis=0`` (HDF5 layout ``(3, nk_ibz, nb_rows, nb)`` ->
    ``(3, nk_out, nb_rows, nb)``) and ``component_axis=1`` (k-major layout
    ``(nk_ibz, 3, nb_rows, nb)`` -> ``(nk_out, 3, nb_rows, nb)``).  Works
    identically for square and rectangular ``nb_rows <= nb``, scalar, SOC
    (``nspinor=2``), bispinor, and magnetic broken-TRS systems.
    """
    arr = np.asarray(v_ibz, dtype=np.complex128)
    if arr.ndim != 4:
        raise ValueError(f"unfold_dipole_polar_np: expected 4D velocity, got shape {arr.shape}")
    sel = slice(None) if rows is None else np.asarray(rows, dtype=np.int64)
    take = np.asarray(star.irr_idx_k, dtype=np.int64)[sel]
    anti = np.asarray(star.is_anti_k, dtype=np.bool_)[sel]
    rot = np.asarray(star.rot_cart_k, dtype=np.float64)[sel]
    if component_axis == 0:
        if arr.shape[0] != 3:
            raise ValueError(f"expected component axis 0 of length 3, got {arr.shape}")
        v_sel = arr[:, take, :, :]
        if np.any(anti):
            v_sel = np.where(anti[None, :, None, None], np.conj(v_sel), v_sel)
        if np.allclose(rot, np.eye(3, dtype=np.float64)[None], rtol=0.0, atol=1.0e-15):
            return np.ascontiguousarray(v_sel)
        return np.ascontiguousarray(np.einsum("kab,bkmn->akmn", rot, v_sel))
    if component_axis == 1:
        if arr.shape[1] != 3:
            raise ValueError(f"expected component axis 1 of length 3, got {arr.shape}")
        v_sel = arr[take, :, :, :]
        if np.any(anti):
            v_sel = np.where(anti[:, None, None, None], np.conj(v_sel), v_sel)
        if np.allclose(rot, np.eye(3, dtype=np.float64)[None], rtol=0.0, atol=1.0e-15):
            return np.ascontiguousarray(v_sel)
        return np.ascontiguousarray(np.einsum("kab,kbmn->kamn", rot, v_sel))
    raise ValueError(f"component_axis must be 0 or 1, got {component_axis!r}")


@functools.lru_cache(maxsize=16)
def _take_dipole_k_sharded_kernel(mesh):
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    def _local(v_loc, take_loc):
        return jnp.take(v_loc, take_loc, axis=1)

    return jax.jit(shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P()),
        out_specs=P(None, None, "x", "y"),
        check_vma=False,
    ))


def take_dipole_k_sharded(v_src, *, irr_idx, mesh):
    """Gather k-axis rows of 2D-sharded ``(3, nk_src, rp, cp)`` at ``P(None, None, 'x', 'y')``."""
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P

    take_np = np.ascontiguousarray(np.asarray(irr_idx, dtype=np.int32).reshape(-1))
    if int(v_src.shape[1]) == int(take_np.size) and np.array_equal(
        take_np, np.arange(take_np.size, dtype=np.int32)
    ):
        return v_src
    rep = NamedSharding(mesh, P())
    take_dev = device_put_process_local(take_np, rep)
    return _take_dipole_k_sharded_kernel(mesh)(v_src, take_dev)


@functools.lru_cache(maxsize=16)
def _unfold_dipole_polar_sharded_kernel(mesh):
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    def _local(v_loc, take_loc, anti_loc, rot_loc):
        v_sel = jnp.take(v_loc, take_loc, axis=1)
        v_sel = jnp.where(anti_loc[None, :, None, None], jnp.conj(v_sel), v_sel)
        return jnp.einsum("kab,bkmn->akmn", rot_loc, v_sel)

    return jax.jit(shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(), P(), P()),
        out_specs=P(None, None, "x", "y"),
        check_vma=False,
    ))


def unfold_dipole_polar_sharded(
    v_ibz,
    *,
    irr_idx,
    is_anti,
    rot_cart,
    mesh,
):
    """Unfold 2D-sharded ``(3, nk_src, rp, cp)`` at ``P(None, None, 'x', 'y')`` with zero collectives.

    Preserves exact sharding, complex128 dtype, rectangular band shapes, and
    zero-valued carrier padding.  Short-circuits identity maps and pure
    permutations without redundant Cartesian GEMMs.
    """
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P

    take_np = np.ascontiguousarray(np.asarray(irr_idx, dtype=np.int32).reshape(-1))
    anti_np = np.ascontiguousarray(np.asarray(is_anti, dtype=np.bool_).reshape(-1))
    rot_np = np.ascontiguousarray(np.asarray(rot_cart, dtype=np.float64))
    n_out = int(take_np.size)
    if anti_np.shape != (n_out,) or rot_np.shape != (n_out, 3, 3):
        raise ValueError(
            f"unfold_dipole_polar_sharded: table shape mismatch "
            f"irr_idx={take_np.shape}, is_anti={anti_np.shape}, rot_cart={rot_np.shape}")
    is_identity_rot = (
        not np.any(anti_np)
        and np.allclose(rot_np, np.eye(3, dtype=np.float64)[None], rtol=0.0, atol=1.0e-15)
    )
    if is_identity_rot:
        return take_dipole_k_sharded(v_ibz, irr_idx=take_np, mesh=mesh)
    rep = NamedSharding(mesh, P())
    take_dev = device_put_process_local(take_np, rep)
    anti_dev = device_put_process_local(anti_np, rep)
    rot_dev = device_put_process_local(rot_np, rep)
    return _unfold_dipole_polar_sharded_kernel(mesh)(v_ibz, take_dev, anti_dev, rot_dev)


@functools.lru_cache(maxsize=16)
def _unfold_band_energies_1d_kernel(mesh, axis_name: str):
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    spec = P(None, axis_name)

    def _local(e_loc, take_loc):
        return jnp.take(e_loc, take_loc, axis=0)

    return jax.jit(shard_map(
        _local,
        mesh=mesh,
        in_specs=(spec, P()),
        out_specs=spec,
        check_vma=False,
    ))


def unfold_band_energies_sharded(e_ibz, *, irr_idx, mesh, axis_name: str):
    """Unfold 1D-band-sharded ``(nk_ibz, b_pad)`` at ``P(None, axis_name)`` -> ``(nk_full, b_pad)``."""
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P

    take_np = np.ascontiguousarray(np.asarray(irr_idx, dtype=np.int32).reshape(-1))
    if int(e_ibz.shape[0]) == int(take_np.size) and np.array_equal(
        take_np, np.arange(take_np.size, dtype=np.int32)
    ):
        return e_ibz
    rep = NamedSharding(mesh, P())
    take_dev = device_put_process_local(take_np, rep)
    return _unfold_band_energies_1d_kernel(mesh, str(axis_name))(e_ibz, take_dev)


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


def band_energies_on_ibz(wfn, sym, nb: int) -> np.ndarray:
    """``(nk_ibz, nb)`` WFN eigenvalues on the star wedge (``KStarMap.labels`` order).

    Unfolding with ``star.irr_idx_k`` reproduces :func:`band_energies_on_full_bz`
    bit-for-bit, including decks whose file wedge contains redundant orbit rows.
    """
    full = band_energies_on_full_bz(wfn, sym, nb)
    if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
        return full
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps
    irr, sidx, nss = symmetry_maps.star_tables_of(sym)
    star = symmetry_maps.KStarMap(irr, sidx, nss)
    return np.ascontiguousarray(full[star.rows])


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


def velocity_stamp(path, *, wfn, wfn_path, mesh=None) -> tuple[str, str, np.ndarray]:
    """``(velocity label, basis, band_energies)`` of a velocity of ``wfn``'s states.

    Refuses another basis (:func:`require_dipole_basis`) or another WFN's
    ``prov_wfn_sha256``.  A ``psp.get_dipole_mtxels`` file has no
    ``velocity`` attribute: it is the DFT ``p + i[V_NL, r]``.
    Uses rank-0 read + broadcast when ``mesh`` is provided or multi-process.
    """
    from common.parallel_transport import wfn_fingerprint
    from .commit_state import rank0_read_payload
    from .onebody import open_onebody_group

    def text(value):
        return value.decode() if isinstance(value, bytes) else value

    def _read():
        with open_h5_settled(str(path), "r") as h5:
            grp, _ = open_onebody_group(h5, "dipole")
            attrs_l = dict(grp.attrs)
            en_l = np.asarray(grp[BAND_ENERGIES_DATASET][()], dtype=np.float64)
            star_l = read_dipole_star_tables(grp, dipole_path=path)
            if star_l is not None:
                en_l = unfold_band_energies_np(en_l, star_l)
        want_fp_l = wfn_fingerprint(wfn)
        return attrs_l, en_l, want_fp_l

    attrs, energies, want_fp = rank0_read_payload(
        str(path), stage="dipole.velocity_stamp", read=_read, mesh=mesh,
    )
    require_dipole_format(attrs, dipole_path=path)
    require_dipole_basis(attrs, dipole_path=path, wfn_path=wfn_path)
    require_dipole_wfn_fingerprint(attrs, dipole_path=path, wfn_path=wfn_path,
                                   want=want_fp)
    label = text(attrs.get("velocity", "p + i[V_NL, r] (DFT velocity)"))
    return str(label), str(text(attrs.get(DIPOLE_BASIS_ATTR, "dft"))), energies


_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_DIPOLE_IDENTITY_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_DIPOLE_IDENTITY_CACHE_MAX = 128


def invalidate_dipole_identity_cache(path=None) -> None:
    """Clear stat-cached O(1) HDF5 dipole identity digests."""
    if path is None:
        _DIPOLE_IDENTITY_CACHE.clear()
        return
    raw = os.fspath(path)
    targets = {raw, os.path.abspath(raw)}
    try:
        targets.add(os.path.realpath(raw))
    except OSError:
        pass
    for k in [k for k in _DIPOLE_IDENTITY_CACHE if k[0] in targets]:
        _DIPOLE_IDENTITY_CACHE.pop(k, None)


def _hash_attr_value(h, key: str, val) -> None:
    h.update(f"A:{key}=".encode("utf-8"))
    if val is None:
        h.update(b"<None>\0")
        return
    if isinstance(val, (bytes, np.bytes_)):
        h.update(b"b:")
        h.update(bytes(val))
        h.update(b"\0")
        return
    if isinstance(val, (bool, np.bool_)):
        h.update(b"bool:1\0" if bool(val) else b"bool:0\0")
        return
    if isinstance(val, (int, np.integer)):
        h.update(f"int:{int(val)}\0".encode("ascii"))
        return
    if isinstance(val, (float, np.floating)):
        h.update(f"flt:{float(val):.17g}\0".encode("ascii"))
        return
    if isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val)
        h.update(f"nd:{tuple(int(s) for s in arr.shape)}:{arr.dtype.str}:".encode("ascii"))
        if arr.dtype.kind in ("S", "U", "O"):
            h.update(repr(arr.tolist()).encode("utf-8"))
        elif arr.size <= 4096:
            h.update(arr.tobytes())
        else:
            flat = arr.reshape(-1)
            idx = np.linspace(0, flat.size - 1, 64, dtype=np.int64)
            h.update(np.ascontiguousarray(flat[idx]).tobytes())
        h.update(b"\0")
        return
    h.update(f"str:{val!s}\0".encode("utf-8"))


def _dipole_group_identity_sha256(grp) -> str:
    """Compute an O(1), copy-deterministic 64-hex SHA-256 of an open dipole HDF5 group.

    Hashes all group attributes (provenance, WFN fingerprint, operator stamps,
    format version, band/k extents), dataset shapes/dtypes/attrs, small tables
    (``band_energies``, star tables — bounded-sampled if large), and tiny fixed
    endpoint-inclusive corner slices of ``dipole_cart`` (< 4 KiB read regardless
    of file size).  Never reads the multi-GB payload and never depends on file
    path, inode, mtime, or unrelated ``onebody.h5`` groups.
    """
    import h5py

    h = hashlib.sha256()
    h.update(b"lorrax.dipole_identity/v1\0")
    small_names = frozenset({
        BAND_ENERGIES_DATASET,
        STAR_IRR_IDX_DATASET,
        STAR_IS_ANTI_DATASET,
        STAR_ROT_CART_DATASET,
        KPOINTS_IBZ_DATASET,
        KPOINTS_FULL_DATASET,
    })

    def _walk_group(node, prefix: str) -> None:
        for ak in sorted(str(x) for x in node.attrs.keys()):
            _hash_attr_value(h, f"{prefix}{ak}", node.attrs[ak])
        for name in sorted(str(x) for x in node.keys()):
            obj = node[name]
            qname = f"{prefix}{name}"
            if isinstance(obj, h5py.Group):
                h.update(f"G:{qname}\0".encode("utf-8"))
                _walk_group(obj, f"{qname}/")
                continue
            if not isinstance(obj, h5py.Dataset):
                continue
            sh = tuple(int(s) for s in obj.shape)
            h.update(f"D:{qname}:{sh}:{obj.dtype.str}\0".encode("utf-8"))
            for ak in sorted(str(x) for x in obj.attrs.keys()):
                _hash_attr_value(h, f"{qname}.{ak}", obj.attrs[ak])
            if obj.size == 0:
                continue
            if name in small_names:
                if obj.size <= 32768:
                    arr = np.ascontiguousarray(obj[()])
                    h.update(b"S:")
                    h.update(arr.tobytes())
                elif obj.ndim == 1:
                    idx = np.unique(np.linspace(0, sh[0] - 1, min(64, sh[0]), dtype=np.int64))
                    h.update(b"S1:")
                    h.update(np.ascontiguousarray(obj[idx]).tobytes())
                else:
                    r_idx = np.unique(np.linspace(0, sh[0] - 1, min(32, sh[0]), dtype=np.int64))
                    c_end = min(32, sh[1])
                    h.update(b"S2:")
                    for ri in r_idx:
                        h.update(np.ascontiguousarray(obj[int(ri), :c_end]).tobytes())
                        if sh[1] > c_end:
                            h.update(np.ascontiguousarray(obj[int(ri), -min(8, sh[1]):]).tobytes())
            elif name == DIPOLE_DATASET and obj.ndim == 4:
                _, nk_d, nr_d, nc_d = sh
                k_idx = sorted({0, nk_d // 2, nk_d - 1})
                r_end = min(4, nr_d)
                c_end = min(4, nc_d)
                h.update(b"C4:")
                for ki in k_idx:
                    h.update(np.ascontiguousarray(obj[:, ki, :r_end, :c_end]).tobytes())
                    if nr_d > r_end or nc_d > c_end:
                        r_tail = min(2, nr_d)
                        c_tail = min(2, nc_d)
                        h.update(np.ascontiguousarray(obj[:, ki, -r_tail:, -c_tail:]).tobytes())
            elif prefix and obj.size <= 4096:
                # Subgroup metadata datasets (e.g., finite_q/q_list_frac, q_norms)
                h.update(b"SG:")
                h.update(np.ascontiguousarray(obj[()]).tobytes())
            elif prefix and obj.ndim >= 2:
                # Tiny corner sample of large subgroup payload datasets (e.g., finite_q/M_*)
                sl = tuple(slice(0, min(2, int(s))) for s in sh)
                h.update(b"SC:")
                h.update(np.ascontiguousarray(obj[sl]).tobytes())

    _walk_group(grp, "")
    return h.hexdigest()


def dipole_identity_sha256(path, *, mesh=None, collective: bool = False) -> str:
    """O(1) deterministic SHA-256 identity of a ``dipole.h5`` / ``onebody.h5`` artifact.

    Never scans multi-GB HDF5 files byte-by-byte.  Reads only ``/dipole`` (or
    root) metadata + tiny bounded corner samples (< 4 KiB) with an in-process
    stat-validated cache.  Wraps in :func:`rank0_read_payload` when ``mesh`` is
    provided or ``collective=True`` so only rank 0 touches Lustre MDS.
    Falls back to :func:`file_io.tagged_arrays.file_content_sha256` only for
    non-HDF5 files.
    """
    if path is None:
        return ""
    raw = str(path).strip()
    if not raw:
        return ""

    def _compute() -> str:
        try:
            resolved = os.path.realpath(raw)
            st = os.stat(resolved)
        except OSError:
            return f"missing:{raw}"
        if not stat.S_ISREG(st.st_mode):
            return f"missing:{raw}"
        skey = (
            resolved,
            int(st.st_ino),
            int(st.st_size),
            int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))),
            int(getattr(st, "st_ctime_ns", int(st.st_ctime * 1e9))),
        )
        hit = _DIPOLE_IDENTITY_CACHE.get(skey)
        if hit is not None:
            return hit
        is_h5 = False
        try:
            with open(resolved, "rb") as fh:
                is_h5 = fh.read(8) == _HDF5_MAGIC
        except OSError:
            return f"missing:{raw}"
        if is_h5:
            from .onebody import open_onebody_group
            with open_h5_settled(resolved, "r") as h5:
                grp, _ = open_onebody_group(h5, "dipole")
                digest = _dipole_group_identity_sha256(grp)
        else:
            from .tagged_arrays import file_content_sha256
            digest = file_content_sha256(resolved)
        if len(_DIPOLE_IDENTITY_CACHE) >= _DIPOLE_IDENTITY_CACHE_MAX:
            _DIPOLE_IDENTITY_CACHE.pop(next(iter(_DIPOLE_IDENTITY_CACHE)))
        _DIPOLE_IDENTITY_CACHE[skey] = digest
        return digest

    if collective or mesh is not None:
        from .commit_state import rank0_read_payload
        return str(rank0_read_payload(
            raw, stage="dipole.identity_sha256", read=_compute, mesh=mesh,
        ))
    return _compute()


def _attr_str(val, default: str = "") -> str:
    if val is None:
        return default
    if isinstance(val, (bytes, np.bytes_)):
        return bytes(val).decode("utf-8", "replace")
    return str(val)


def _attr_bool(val, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, (bytes, np.bytes_, str)):
        s = _attr_str(val).strip().lower()
        return s in ("1", "true", "yes", "on")
    return bool(int(np.asarray(val).reshape(-1)[0]))


def _hubbard_is_active(val) -> bool:
    if val is None:
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return bool(int(val))
    s = _attr_str(val).strip().lower()
    return s not in ("", "none", "false", "0", "no", "off")


def authenticate_dipole_h5(
    dipole_path,
    *,
    wfn=None,
    wfn_path=None,
    wfn_sha256: str | None = None,
    nk: int | None = None,
    nb_needed: int | None = None,
    band_window: tuple[int, int] | None = None,
    require_basis: bool = False,
    expected_skip_vnl: bool | None = None,
    expected_vnl_mode: str | None = None,
    expected_hubbard: bool | str | None = None,
    expected_bispinor: bool | None = None,
    expected_nspinor: int | None = None,
    require_vnl: bool = False,
    mesh=None,
    where: str = "dipole consumer",
    gate_name: str = "dipole_provenance",
) -> dict:
    """Single mandatory authentication entry point for ``dipole.h5`` across GW & BSE.

    Unifies the 4 previously divergent dipole validation paths (``qsgw_head``,
    ``head_correction``, ``absorption_common``/``bse_densify``, ``exciton_bands``):
    always validates format v2, WFN fingerprint (never skipped under
    ``LORRAX_SANITY=0``), full-BZ ``nk``, band window coverage, and operator
    stamps (``skip_vnl``, ``vnl_mode``, ``hubbard``, ``bispinor``, ``nspinor``).
    Uses rank-0 read + broadcast when ``mesh`` is provided.
    """
    from .commit_state import rank0_read_payload
    from .onebody import open_onebody_group

    def _read_meta():
        with open_h5_settled(str(dipole_path), "r") as h5:
            grp, grp_name = open_onebody_group(h5, "dipole")
            attrs = dict(grp.attrs)
            shape = (
                tuple(int(s) for s in grp[DIPOLE_DATASET].shape)
                if DIPOLE_DATASET in grp else ()
            )
            k_storage = read_dipole_k_storage(grp)
            star = read_dipole_star_tables(grp, dipole_path=dipole_path)
            nk_logical = (
                int(star.nk_full)
                if star is not None
                else int(attrs.get("nk", shape[1] if len(shape) == 4 else -1))
            )
            nrk = (
                int(shape[1]) if len(shape) == 4
                else (int(star.nk_ibz) if star is not None else nk_logical)
            )
            dip_sha = _dipole_group_identity_sha256(grp)
        return attrs, shape, grp_name, k_storage, nk_logical, nrk, dip_sha

    attrs, shape, grp_name, k_storage, nk_logical, nrk, dipole_sha256 = rank0_read_payload(
        str(dipole_path), stage="dipole.authenticate", read=_read_meta, mesh=mesh,
    )
    if nk_logical >= 0:
        attrs.setdefault("nk", int(nk_logical))
    require_dipole_format(attrs, dipole_path=dipole_path)

    eff_wfn_path = wfn_path or (getattr(wfn, "_filename", None) if wfn is not None else None)
    if require_basis and eff_wfn_path is not None:
        require_dipole_basis(attrs, dipole_path=dipole_path, wfn_path=eff_wfn_path)

    want_sha = wfn_sha256
    if want_sha is None and wfn is not None:
        from common.parallel_transport import wfn_fingerprint_collective
        want_sha = wfn_fingerprint_collective(wfn, mesh=mesh)
    if want_sha is not None:
        require_dipole_wfn_fingerprint(
            attrs, dipole_path=dipole_path,
            wfn_path=eff_wfn_path or "<WFN>", want=str(want_sha),
        )

    if nk is not None:
        require_dipole_k_grid(attrs, nk=int(nk), dipole_path=dipole_path)

    nb_rows = int(shape[2]) if len(shape) == 4 else int(attrs.get("nbands", 0))
    nb_cols = int(shape[3]) if len(shape) == 4 else int(attrs.get("nbands", 0))
    if band_window is not None:
        require_dipole_bands(
            attrs, nb_cols, int(band_window[0]), int(band_window[1]),
            dipole_path=dipole_path, where=where,
        )
    elif nb_needed is not None and int(nb_needed) > 0:
        require_dipole_bands(
            attrs, nb_cols, 0, int(nb_needed),
            dipole_path=dipole_path, where=where,
        )

    mismatches: list[str] = []
    skip_vnl_file = _attr_bool(attrs.get("skip_vnl", attrs.get("prov_skip_vnl", 0)), False)
    if require_vnl and skip_vnl_file:
        mismatches.append("skip_vnl=True (missing i[V_NL, r] nonlocal commutator)")
    if expected_skip_vnl is not None and skip_vnl_file != bool(expected_skip_vnl):
        mismatches.append(f"skip_vnl: file={skip_vnl_file} vs expected={bool(expected_skip_vnl)}")
    vnl_mode_file = _attr_str(attrs.get("prov_vnl_mode", attrs.get("vnl_mode", "")))
    if expected_vnl_mode is not None and vnl_mode_file and vnl_mode_file != str(expected_vnl_mode):
        mismatches.append(f"vnl_mode: file={vnl_mode_file!r} vs expected={str(expected_vnl_mode)!r}")
    hubbard_raw = attrs.get("prov_hubbard", attrs.get("hubbard_u_included", None))
    if expected_hubbard is not None:
        if isinstance(expected_hubbard, (bool, np.bool_)):
            if hubbard_raw is not None:
                hub_file = _hubbard_is_active(hubbard_raw)
                if hub_file != bool(expected_hubbard):
                    mismatches.append(f"hubbard: file={hub_file} vs expected={bool(expected_hubbard)}")
        else:
            want_hub = _attr_str(expected_hubbard, "none").strip() or "none"
            if "prov_hubbard" in attrs:
                got_hub = _attr_str(attrs["prov_hubbard"], "none").strip() or "none"
                if got_hub != want_hub:
                    mismatches.append(f"hubbard: file={got_hub!r} vs expected={want_hub!r}")
            elif "hubbard_u_included" in attrs:
                hub_file = _hubbard_is_active(attrs["hubbard_u_included"])
                want_active = _hubbard_is_active(want_hub)
                if hub_file != want_active:
                    mismatches.append(f"hubbard: file={hub_file} vs expected={want_active}")
            elif _hubbard_is_active(want_hub):
                mismatches.append(f"hubbard: file='none' vs expected={want_hub!r}")
    bispinor_raw = attrs.get("prov_bispinor", attrs.get("bispinor", None))
    if expected_bispinor is not None and bispinor_raw is not None:
        bisp_file = _attr_bool(bispinor_raw, False)
        if bisp_file != bool(expected_bispinor):
            mismatches.append(f"bispinor: file={bisp_file} vs expected={bool(expected_bispinor)}")
    nspinor_raw = attrs.get("prov_nspinor", attrs.get("nspinor", None))
    if expected_nspinor is not None and nspinor_raw is not None:
        ns_file = int(np.asarray(nspinor_raw).reshape(-1)[0])
        if ns_file != int(expected_nspinor):
            mismatches.append(f"nspinor: file={ns_file} vs expected={int(expected_nspinor)}")

    if mismatches:
        raise ValueError(
            f"GATE {gate_name}: dipole operator provenance mismatch for {dipole_path!s} "
            f"({where}): " + "; ".join(mismatches)
        )

    op_sig = (
        f"skip_vnl={int(skip_vnl_file)};vnl_mode={vnl_mode_file};"
        f"basis={_attr_str(attrs.get(DIPOLE_BASIS_ATTR, 'dft'))};"
        f"bispinor={'' if bispinor_raw is None else int(_attr_bool(bispinor_raw))};"
        f"hubbard={'' if hubbard_raw is None else int(_hubbard_is_active(hubbard_raw))}"
    )
    return {
        "attrs": attrs,
        "shape": shape,
        "nk": int(nk_logical),
        "nrk": int(nrk),
        "k_storage": str(k_storage),
        "nb_rows": nb_rows,
        "nb_cols": nb_cols,
        "skip_vnl": skip_vnl_file,
        "vnl_mode": vnl_mode_file,
        "basis": _attr_str(attrs.get(DIPOLE_BASIS_ATTR, "dft")),
        "wfn_sha256": _attr_str(attrs.get("prov_wfn_sha256", "")),
        "operator_sig": op_sig,
        "dipole_sha256": dipole_sha256,
        "group": grp_name,
    }


@functools.lru_cache(maxsize=None)
def _moveaxis_1_0(mesh):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _move(v):
        return jnp.moveaxis(v, 1, 0)

    return jax.jit(
        _move, out_shardings=NamedSharding(mesh, P(None, None, "x", "y")))


def write_dipole(path, velocity_kmajor, band_energies, *, mesh, attrs,
                 finite_q=None, nb_rows: int | None = None,
                 io=None, group: str = "",
                 star: DipoleStarTables | None = None) -> None:
    """Write ``dipole.h5`` (or ``onebody.h5:/dipole``) through SlabIO.  COLLECTIVE over ``mesh``.

    ``velocity_kmajor`` is ``(nk_stored, 3, nb_pad, nb_pad)``: the sweep's sharded
    output (band axes on ``('x','y')``) or a replicated host array.  The
    logical ``nb`` comes from ``band_energies``, ``(nk_stored, nb)``; pad rows past
    it are dropped by SlabIO.  When ``star`` (:class:`DipoleStarTables`) is
    supplied, stores the symmetry-reduced IBZ slab (``k_storage = "ibz"``)
    alongside its self-contained polar time-odd unfolding tables; when ``star``
    is ``None``, writes the full-BZ layout unchanged.
    When ``nb_rows`` is given (``1 <= nb_rows <= nb``),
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
    if (len(velocity_kmajor.shape) != 4
            or tuple(velocity_kmajor.shape[:2]) != (nk, 3)
            or velocity_kmajor.shape[-2] < nrows
            or velocity_kmajor.shape[-1] < nb):
        raise ValueError(
            f"velocity must be (nk={nk}, 3, >= {nrows}, >= {nb}); got "
            f"{tuple(velocity_kmajor.shape)}")
    with DipoleSlabWriter(path, nk=nk, nb=nb, mesh=mesh, nb_rows=nrows,
                          io=io, group=group, star=star) as writer:
        writer.write_k_slab(velocity_kmajor, k_offset=0)
        writer.finalize(energies, attrs=attrs, finite_q=finite_q)


class DipoleSlabWriter:
    """Collective k-streaming SlabIO writer for ``dipole.h5`` or ``onebody.h5:/dipole``.

    Produces the exact same HDF5 layout, dataset shapes, and root attributes as
    :func:`write_dipole`, while letting the producer stream one IBZ k-tile at a
    time so the full ``(nk, 3, nb, nb)`` slab never has to reside in device HBM
    simultaneously.  When ``star`` (:class:`DipoleStarTables`) is passed, writes
    ``k_storage = "ibz"`` with ``dipole_cart`` shaped ``(3, nk_ibz, nb_rows, nb)``,
    ``band_energies`` shaped ``(nk_ibz, nb)``, and the self-contained polar
    unfolding tables inside the group.
    """

    def __init__(self, path, *, nk: int, nb: int, mesh,
                 nb_rows: int | None = None, io=None, group: str = "",
                 star: DipoleStarTables | None = None):
        from .slab_io import SlabIO

        self.path = str(path)
        self.nk = int(nk)
        self.nb = int(nb)
        self.nb_rows = self.nb if nb_rows is None else int(nb_rows)
        if not 1 <= self.nb_rows <= self.nb:
            raise ValueError(
                f"DipoleSlabWriter: nb_rows={self.nb_rows} must lie in [1, {self.nb}]")
        self.star = star
        if self.star is not None:
            self.star.validate(self.nk, dipole_path=self.path)
        self.mesh = mesh
        self._group = str(group or "").strip("/")
        self._owns_io = io is None
        if io is not None:
            self._io = io.scoped(self._group) if self._group else io
        else:
            expected_bytes = 3 * self.nk * self.nb_rows * self.nb * 16
            self._io = SlabIO(
                self.path, mode="w", mesh=mesh,
                expected_bytes=expected_bytes, group=self._group,
            )
        ds_attrs = None
        if self.star is not None:
            ds_attrs = {
                DIPOLE_K_STORAGE_ATTR: DIPOLE_K_STORAGE_IBZ,
                DIPOLE_K_STORAGE_VERSION_ATTR: int(DIPOLE_K_STORAGE_VERSION),
                "nk": int(self.star.nk_full),
                "nrk": int(self.nk),
                "nk_ibz": int(self.nk),
            }
        try:
            self._io.create_dataset(
                DIPOLE_DATASET, shape=(3, self.nk, self.nb_rows, self.nb),
                dtype=np.complex128, attrs=ds_attrs)
        except BaseException as exc:
            if self._owns_io:
                self._io._context_error = exc
                if getattr(self._io, "_backend", None) is not None:
                    self._io._backend._context_error = exc
                self.close()
            raise
        self._finalized = False

    def __enter__(self) -> "DipoleSlabWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._owns_io:
            if self._io is not None:
                self._io._context_error = exc
                if getattr(self._io, "_backend", None) is not None:
                    self._io._backend._context_error = exc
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
        if k0 < 0 or k0 + nk_slab > self.nk:
            raise ValueError(
                f"DipoleSlabWriter.write_k_slab: slice [{k0}, {k0 + nk_slab}) "
                f"out of bounds for nk={self.nk}")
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
        if self.star is not None:
            self._io.stamp_dataset_attrs(
                BAND_ENERGIES_DATASET, {DIPOLE_K_STORAGE_ATTR: DIPOLE_K_STORAGE_IBZ},
            )
            self._io.write_attr(
                STAR_IRR_IDX_DATASET,
                np.ascontiguousarray(self.star.irr_idx_k, dtype=np.int32),
            )
            self._io.write_attr(
                STAR_IS_ANTI_DATASET,
                np.ascontiguousarray(self.star.is_anti_k, dtype=np.bool_),
            )
            self._io.write_attr(
                STAR_ROT_CART_DATASET,
                np.ascontiguousarray(self.star.rot_cart_k, dtype=np.float64),
            )
            if self.star.kpoints_ibz is not None:
                self._io.write_attr(
                    KPOINTS_IBZ_DATASET,
                    np.ascontiguousarray(self.star.kpoints_ibz, dtype=np.float64),
                )
            if self.star.kpoints_full is not None:
                self._io.write_attr(
                    KPOINTS_FULL_DATASET,
                    np.ascontiguousarray(self.star.kpoints_full, dtype=np.float64),
                )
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
        if self.star is not None:
            root_attrs.update({
                DIPOLE_K_STORAGE_ATTR: DIPOLE_K_STORAGE_IBZ,
                DIPOLE_K_STORAGE_VERSION_ATTR: int(DIPOLE_K_STORAGE_VERSION),
                "nk": int(self.star.nk_full),
                "nrk": int(self.nk),
                "nk_ibz": int(self.nk),
            })
        if self.nb_rows != self.nb:
            root_attrs[DIPOLE_BAND_ROWS_ATTR] = int(self.nb_rows)
        self._io.stamp_dataset_attrs("/", root_attrs)
        self._finalized = True

    def close(self) -> None:
        if self._io is not None:
            io, self._io = self._io, None
            if self._owns_io:
                io.close()
        from .onebody import invalidate_onebody_cache
        invalidate_onebody_cache(self.path)


def energy_extent(h5) -> tuple[int, ...] | None:
    """``(nk, nb)`` of the ΔE a file describes, from whichever table it has."""
    from .onebody import open_onebody_group
    grp, _ = open_onebody_group(h5, "dipole")
    if BAND_ENERGIES_DATASET in grp:
        return tuple(int(n) for n in grp[BAND_ENERGIES_DATASET].shape)
    if LEGACY_DELTA_E_DATASET in grp:
        shape = tuple(int(n) for n in grp[LEGACY_DELTA_E_DATASET].shape)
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
    from .onebody import open_onebody_group
    grp, _ = open_onebody_group(h5, "dipole")
    energies = _whole_float64(grp, BAND_ENERGIES_DATASET)
    if energies is None:
        return None
    star = read_dipole_star_tables(grp, dipole_path=getattr(h5, "filename", "dipole.h5"))
    return unfold_band_energies_np(energies, star) if star is not None else energies


def read_band_energies(path) -> np.ndarray:
    """``(nk_full, nb)`` float64 ``band_energies`` of a current-format ``dipole.h5`` or ``onebody.h5`` (Ry).

    Returns full-BZ eigenvalues, transparently unfolding IBZ-stored
    ``band_energies`` via the file's star tables.  A file without the table
    (written before 2026-09-25) or of an older format refuses.
    """
    from .onebody import open_onebody_group
    with open_h5_settled(str(path), "r") as h5:
        grp, _ = open_onebody_group(h5, "dipole")
        require_dipole_format(grp.attrs, dipole_path=path)
        energies = _whole_float64(grp, BAND_ENERGIES_DATASET)
        if energies is not None:
            star = read_dipole_star_tables(grp, dipole_path=path)
            if star is not None:
                energies = unfold_band_energies_np(energies, star)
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
    """``(nk_full, nr, nc)`` float64 ``E_m(k) − E_n(k)`` for a selected band block.

    When ``band_energies`` is stored (all current ``dipole.h5`` files), computes
    the block on the fly from the ``(nk, nb)`` table (unfolding IBZ-stored
    energies transparently) without materializing the full ``(nk, nb, nb)``
    cube.  For legacy files storing ``deltaE``, slices only the requested block
    from HDF5.
    """
    from .onebody import open_onebody_group
    grp, _ = open_onebody_group(h5, "dipole")
    r_sl = slice(*row_slice) if isinstance(row_slice, tuple) else (
        slice(None) if row_slice is None else row_slice)
    c_sl = slice(*col_slice) if isinstance(col_slice, tuple) else (
        slice(None) if col_slice is None else col_slice)
    energies = _whole_float64(grp, BAND_ENERGIES_DATASET)
    if energies is not None:
        star = read_dipole_star_tables(grp, dipole_path=getattr(h5, "filename", "dipole.h5"))
        if star is not None:
            energies = unfold_band_energies_np(energies, star)
        return energies[:, r_sl, None] - energies[:, None, c_sl]
    if LEGACY_DELTA_E_DATASET in grp:
        return np.asarray(grp[LEGACY_DELTA_E_DATASET][:, r_sl, c_sl], dtype=np.float64)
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
    from .onebody import open_onebody_group
    from jax.sharding import PartitionSpec as P
    from runtime.padding import padded_axis
    from .slab_io import SlabIO

    def _meta():
        with open_h5_settled(str(path), "r") as h5:
            grp, grp_name = open_onebody_group(h5, "dipole")
            require_dipole_format(grp.attrs, dipole_path=path)
            if BAND_ENERGIES_DATASET in grp:
                en = np.asarray(grp[BAND_ENERGIES_DATASET][:], dtype=np.float64)
                star = read_dipole_star_tables(grp, dipole_path=path)
                if star is not None:
                    en = unfold_band_energies_np(en, star)
                return True, en, None, grp_name
            if LEGACY_DELTA_E_DATASET in grp:
                sh = tuple(int(s) for s in grp[LEGACY_DELTA_E_DATASET].shape)
                return False, None, sh, grp_name
            raise KeyError(
                f"{path!s} has neither {BAND_ENERGIES_DATASET!r} nor "
                f"{LEGACY_DELTA_E_DATASET!r}; it is not a psp.get_dipole_mtxels artifact")

    has_e, energies_np, legacy_shape, grp_name = rank0_read_payload(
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
    with SlabIO(str(path), mode="r", mesh=mesh, group=grp_name) as io:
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
