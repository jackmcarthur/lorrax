"""The direct (Hartree) field of the occupied states, as band matrices.

    ρ(r) [, J(r)]  = Σ_k w_k f_spin Σ_n f_nk |ψ_nk(r)|² [, ψ† α ψ]
                     (``gw.qsgw_density.rho_from_wfns``; J is projected onto
                     the crystal symmetry once, there)
    V_H = v * ρ,  V_T = transverse field of J      (replicated FFT solves)
    ⟨mk|V_H [+ α·A]|nk⟩                             (one star-wedge k-scan,
                     ``common.mtxel_sweep``; full BZ by the star broadcast
                     of ``file_io.kin_ion``)

:func:`direct_field_matrices` is called live by the GW Hamiltonian
(``gw.sigma_dispatch``) and by ``psp.get_DFT_mtxels``; ``gw.kin_ion_io``
re-exports it as ``compute_hartree_matrix``.  The SC rebuild
(``gw.sc_iteration.rebuild_hartree_dft_basis``) is a second copy of this
chain and moves here in ARCH wave 3.
"""
from __future__ import annotations

from functools import lru_cache, partial
import os
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

import common.timing as timing
from common.log import get_logger
from jax.sharding import PartitionSpec as P

log = get_logger(__name__)

from common.collectives import process_rank_world, resolve_mesh
from file_io.kin_ion import broadcast_star_wedge

__all__ = [
    "ExactHartreeMatrices",
    "can_retain_occupied_psi_G",
    "clear_retained_psi_G",
    "deck_ionic_potential",
    "density_for_core_xc",
    "direct_field_matrices",
    "hartree_k_chunk_size",
    "hartree_potential_from_rho",
    "k_sub_spec",
    "peek_retained_occupied_psi_G",
    "retain_occupied_psi_G",
    "star_wedge_kspec",
    "trim_retained_psi_G",
    "wedge_density_occupations",
]


# Single-slot bounded host-spill cache so a fresh GW WFN.h5 pass can hand the
# occupied+QP [0, b3) band-sharded sphere directly to Hartree without a 3rd
# WFN.h5 read.  At most one entry is ever held; consuming or replacing evicts
# the prior entry immediately.
_RETAINED_OCCUPIED_PSI_G: dict = {}


def _wfn_path_str(wfn) -> str:
    for attr in ("path", "filename", "_filename"):
        val = getattr(wfn, attr, None)
        if val:
            return str(val)
    return ""


def _wfn_cache_key(wfn) -> tuple:
    return (
        id(wfn), _wfn_path_str(wfn),
        int(wfn.nbands), int(wfn.ngkmax), int(wfn.nspinor),
    )


def can_retain_occupied_psi_G(*, nk: int, nb: int, ns: int, ngkmax: int,
                              mesh) -> bool:
    """True when retaining the ``[0, nb)`` sphere on host fits byte-driven room.

    Agreed across every process in one collective so all ranks take the same
    retain/skip decision.  Zero hardcoded tile sizes: bounded against both
    process host RAM share and device room.
    """
    from common.gpu_utils import host_bytes_per_process
    from common.wfn_layout import band_sphere_spec
    from lxkit import memory
    from runtime.aot_memory import agreed_chunks
    from runtime.padding import padded_axis, spec_divisor

    if int(nk) <= 0 or int(nb) <= 0 or int(ns) <= 0 or int(ngkmax) <= 0:
        return False
    p_band = int(spec_divisor(mesh, band_sphere_spec(), axis=1))
    nb_pad = int(padded_axis(int(nb), p_band, name="Hartree retained bands").carrier)
    per_rank_bytes = int(nk) * nb_pad * int(ns) * int(ngkmax) * 16 // max(1, p_band)
    host_share = int(host_bytes_per_process())
    try:
        dev_room = int(memory.room(bucketed=False))
    except Exception:
        dev_room = host_share
    min_host, min_dev = agreed_chunks(host_share, dev_room)
    limit = min(max(0, min_host // 16), max(0, min_dev // 8))
    return per_rank_bytes <= limit


def clear_retained_psi_G() -> None:
    """Release any retained occupied-band ``psi_G`` host spill."""
    _RETAINED_OCCUPIED_PSI_G.clear()


def retain_occupied_psi_G(*, wfn, k_domain: str, nb_logical: int,
                          bispinor: bool, bispinor_lift: str | None,
                          mesh, psi_G) -> None:
    """Spill a band-sharded ``[0, nb_logical)`` sphere to host for Hartree reuse."""
    from common.collectives import spill_to_host
    _RETAINED_OCCUPIED_PSI_G.clear()
    _RETAINED_OCCUPIED_PSI_G["entry"] = {
        "wfn_key": _wfn_cache_key(wfn),
        "k_domain": str(k_domain),
        "nb_logical": int(nb_logical),
        "bispinor": bool(bispinor),
        "bispinor_lift": bispinor_lift,
        "mesh_shape": tuple((ax, int(mesh.shape[ax])) for ax in mesh.axis_names),
        "mesh_size": int(mesh.devices.size),
        "spill": spill_to_host(psi_G),
    }


@partial(jax.jit, static_argnames=("nb_load", "nb_pad", "mesh"))
def trim_retained_psi_G(psi_G, k_rows, *, nb_load: int, nb_pad: int, mesh):
    """Slice ``(nk, nb_in, ns, ngkmax)`` retained ``psi_G`` to ``k_rows`` and ``[0, nb_load)`` padded to ``nb_pad``."""
    from jax.sharding import NamedSharding
    from common.wfn_layout import band_sphere_spec

    out = psi_G if k_rows is None else jnp.take(psi_G, k_rows, axis=0)
    out = out[:, :nb_pad, :, :]
    mask = (jnp.arange(nb_pad) < nb_load)[None, :, None, None]
    out = jnp.where(mask, out, jnp.zeros((), dtype=out.dtype))
    return jax.lax.with_sharding_constraint(
        out, NamedSharding(mesh, band_sphere_spec()))


_trim_retained_psi_G = trim_retained_psi_G


def _consume_retained_psi_G(*, wfn, k_spec, nb_load: int, bispinor: bool,
                            bispinor_lift: str | None, mesh,
                            consume: bool = True):
    """Retrieve a matching host-spilled ``[0, nb)`` sphere if retained, else ``None``.

    When ``consume=True`` (default), clears the retained slot and frees the host
    spill on restore.  When ``consume=False``, restores a fresh device copy while
    keeping ``_RETAINED_OCCUPIED_PSI_G`` alive for a downstream consumer.
    """
    entry = _RETAINED_OCCUPIED_PSI_G.get("entry")
    if entry is None:
        return None
    mesh_shape = tuple((ax, int(mesh.shape[ax])) for ax in mesh.axis_names)
    if (entry["wfn_key"] != _wfn_cache_key(wfn)
            or entry["bispinor"] != bool(bispinor)
            or entry["bispinor_lift"] != bispinor_lift
            or entry["mesh_shape"] != mesh_shape
            or entry["mesh_size"] != int(mesh.devices.size)
            or entry["nb_logical"] < int(nb_load)):
        return None
    k_domain = entry["k_domain"]
    k_rows = None
    if k_spec == k_domain:
        pass
    elif k_domain == "ibz" and getattr(k_spec, "rows", None) is not None:
        k_rows = np.asarray(k_spec.rows, dtype=np.int32)
    else:
        return None

    from common.collectives import device_put_process_local, restore_from_host
    from common.wfn_layout import band_sphere_spec
    from jax.sharding import NamedSharding
    from runtime.padding import padded_axis, spec_divisor

    if consume:
        _RETAINED_OCCUPIED_PSI_G.clear()
    psi_G = restore_from_host(entry["spill"], consume=bool(consume))
    p_band = int(spec_divisor(mesh, band_sphere_spec(), axis=1))
    nb_pad = int(padded_axis(int(nb_load), p_band, name="WfnLoader.band").carrier)
    if k_rows is None and int(psi_G.shape[1]) == nb_pad and entry["nb_logical"] == int(nb_load):
        return psi_G
    k_rows_dev = (
        None if k_rows is None
        else device_put_process_local(k_rows, NamedSharding(mesh, P())))
    return trim_retained_psi_G(
        psi_G, k_rows_dev, nb_load=int(nb_load), nb_pad=nb_pad, mesh=mesh)


def peek_retained_occupied_psi_G(
    wfn_path=None,
    *,
    min_nb: int | None = None,
    k_spec=None,
    n_k: int | None = None,
    mesh=None,
    nspinor: int | None = None,
    ngkmax: int | None = None,
    expected_spec=None,
):
    """Non-destructively peek at the host-retained occupied ``psi_G`` sphere.

    Returns ``(psi_G, nb, k_spec)`` or ``None`` WITHOUT clearing or mutating
    ``_RETAINED_OCCUPIED_PSI_G``, allowing a Stage 2 consumer (e.g.
    ``gw.band_tail_orbitals``) to reuse Stage 1's already-loaded ``psi_G``
    with zero extra ``WFN.h5`` disk reads while leaving the spill intact for
    Stage 3 Hartree's :func:`_consume_retained_psi_G`.

    Optional metadata filters (``min_nb``, ``k_spec``, ``n_k``, ``mesh``,
    ``nspinor``, ``ngkmax``, ``expected_spec``) are checked against the host
    spill header *before* any H2D restore so mismatches incur zero transfers.
    """
    entry = _RETAINED_OCCUPIED_PSI_G.get("entry")
    if entry is None or entry.get("spill") is None:
        return None
    if wfn_path is not None:
        wkey = entry.get("wfn_key", ())
        have = str(wkey[1]) if len(wkey) > 1 else ""
        if isinstance(wfn_path, (str, os.PathLike)):
            want = os.fspath(wfn_path)
            if not have or (have != want and os.path.abspath(have) != os.path.abspath(want)):
                return None
        elif (hasattr(wfn_path, "nbands")
              and hasattr(wfn_path, "ngkmax")
              and hasattr(wfn_path, "nspinor")):
            if wkey != _wfn_cache_key(wfn_path):
                return None
        else:
            want = _wfn_path_str(wfn_path)
            if not want or not have or (have != want and os.path.abspath(have) != os.path.abspath(want)):
                return None

    nb_logical = int(entry["nb_logical"])
    k_dom = str(entry["k_domain"])
    spill = entry["spill"]
    sp_shape = getattr(spill, "shape", None)
    sp_sharding = getattr(spill, "sharding", None)

    if min_nb is not None and nb_logical < int(min_nb):
        return None
    if sp_shape is not None and len(sp_shape) == 4:
        if nspinor is not None and int(sp_shape[2]) != int(nspinor):
            return None
        if ngkmax is not None and int(sp_shape[3]) != int(ngkmax):
            return None
        if k_spec is not None:
            nk_ret = int(sp_shape[0])
            if k_spec == k_dom:
                if n_k is not None and nk_ret != int(n_k):
                    return None
            elif k_dom == "ibz" and getattr(k_spec, "rows", None) is not None:
                cand = np.asarray(k_spec.rows, dtype=np.int32)
                if (n_k is not None and int(cand.size) != int(n_k)) or (
                    int(cand.size) > 0 and (int(cand.min()) < 0 or int(cand.max()) >= nk_ret)
                ):
                    return None
            elif not (
                k_dom == "ibz" and k_spec == "full_bz" and nk_ret == 1
                and (n_k is None or int(n_k) == 1)
            ):
                return None
    if mesh is not None and getattr(sp_sharding, "mesh", None) != mesh:
        return None
    if expected_spec is not None and getattr(sp_sharding, "spec", None) != expected_spec:
        return None

    from common.collectives import restore_from_host

    psi_G = restore_from_host(spill, consume=False)
    return psi_G, nb_logical, k_dom


_RHO_SYM_WARN = 1.0e-4


def _hartree_potential_and_sums(rho_r, bdot, bvec, *, mesh=None, blat, truncation_2d):
    """Delegate ``(V_H(r), Σρ, Σρ·V_H)`` to :func:`psp.dft_scalars._hartree_potential_and_sums`."""
    del mesh
    from psp.dft_scalars import _hartree_potential_and_sums as _dft_hartree_potential_and_sums
    return _dft_hartree_potential_and_sums(
        rho_r, bdot, bvec, blat=blat, truncation_2d=truncation_2d)


def _symmetrize_density_if_needed(rho_r, wfn, *, print_fn=None):
    from psp.dft_scalars import symmetrize_valence_density
    return symmetrize_valence_density(
        rho_r, wfn, warn_tol=_RHO_SYM_WARN, print_fn=print_fn)


_LAST_HARTREE_STATS: dict | None = None


def take_last_hartree_stats() -> dict | None:
    """Return and clear the most recent ``hartree_potential_from_rho`` summary."""
    global _LAST_HARTREE_STATS
    stats = _LAST_HARTREE_STATS
    _LAST_HARTREE_STATS = None
    return stats


def hartree_potential_from_rho(
    rho_r: jnp.ndarray,
    wfn,
    *,
    truncation_2d: bool,
    expected_electrons: float | None = None,
    charge_tol: float = 1.0e-3,
    already_symmetrized: bool = False,
    mesh=None,
    print_fn=None,
) -> jnp.ndarray:
    """``ρ(r) → V_H(r)`` (Ry) directly via ``psp.dft_operators`` without importing UPF/XML.

    Skips redundant density symmetrization when the caller's ``rho_from_wfns``
    scan already projected ``rho_r`` onto the space group, and fetches the
    charge and Hartree-energy reductions in one host transfer.
    """
    global _LAST_HARTREE_STATS
    say = print_fn if print_fn is not None else log.debug
    mesh = resolve_mesh(mesh)
    if not already_symmetrized:
        rho_r = _symmetrize_density_if_needed(rho_r, wfn, print_fn=say)
    volume = float(wfn.cell_volume)
    ngrid = int(np.prod(rho_r.shape))
    V_H_r, rho_sum, rho_v_sum = _hartree_potential_and_sums(
        rho_r, jnp.asarray(wfn.bdot, dtype=jnp.float64),
        jnp.asarray(wfn.bvec, dtype=jnp.float64),
        mesh=mesh, blat=float(wfn.blat), truncation_2d=bool(truncation_2d))
    rho_sum_f, rho_v_sum_f = (float(v) for v in jax.device_get((rho_sum, rho_v_sum)))
    charge = rho_sum_f * volume / ngrid
    rel = None
    if expected_electrons is not None:
        rel = abs(charge - expected_electrons) / max(1.0, abs(expected_electrons))
        say(
            f"    rho normalisation: ∫ρ d³r = {charge:.6f} e "
            f"(expected {expected_electrons:.6f}, rel err {rel:.2e})"
        )
        if rel > charge_tol:
            raise ValueError(
                f"Valence density normalisation is off: ∫ρ d³r = {charge:.6f} "
                f"but {expected_electrons:.6f} electrons were expected "
                f"(rel err {rel:.2e} > {charge_tol:.1e}).  V_H is a ~500 eV "
                "term in H0 — refusing to fold in a mis-normalised density."
            )
    else:
        say(f"    rho normalisation: ∫ρ d³r = {charge:.6f} e")
    say(
        f"    Hartree Coulomb: {'2D slab-truncated (Ismail-Beigi)' if truncation_2d else '3D periodic'}"
    )
    hartree_energy = 0.5 * rho_v_sum_f * volume / ngrid
    say(f"    Hartree energy (½∫ρV_H) = {hartree_energy:.6f} Ry")
    _LAST_HARTREE_STATS = {
        "charge": float(charge),
        "expected_electrons": (None if expected_electrons is None else float(expected_electrons)),
        "rel_err": rel,
        "hartree_energy_ry": float(hartree_energy),
        "truncation_2d": bool(truncation_2d),
    }
    return V_H_r


def wedge_density_occupations(wfn, sym, k_spec, nb_carrier: int,
                                band_stop: int):
    """``(occ, kweights)`` for the density on the sweep's own k rows.

    ``occ`` is ``(n_k, nb_carrier)``: the canonical physical occupations
    (unit below ``band_stop`` for an exact insulator) and exact zeros above.
    On the star wedge each row weighs its star's share of the full zone,
    ``|star| / nk_full`` -- the same partition ``star_wedge_rows`` hands the
    matrix sweep -- and the density scan's star average then makes the
    weighted wedge sum the crystal's density.  A full-BZ k-set is uniform.
    """
    stop = int(band_stop)
    if k_spec == "full_bz":
        nk = int(sym.nk_tot)
        weights = np.full(nk, 1.0 / nk)
        occ_rows = wfn.physical_density_occupations(
            k="full_bz", unit_as_none=True)
    else:
        from symmetry_maps import star_wedge_rows
        rows, irr_idx_wedge = star_wedge_rows(sym)
        nk = int(rows.size)
        counts = np.bincount(np.asarray(irr_idx_wedge, dtype=np.int64),
                             minlength=nk).astype(np.float64)
        weights = counts / counts.sum()
        occ_rows = wfn.physical_density_occupations(
            k="file", unit_as_none=True)
        if occ_rows is not None:
            occ_rows = np.asarray(occ_rows)[np.asarray(rows)]
    occ = np.zeros((nk, int(nb_carrier)), dtype=np.float64)
    occ[:, :stop] = 1.0 if occ_rows is None else np.asarray(
        occ_rows, dtype=np.float64)[:, :stop]
    return occ, weights


def star_wedge_kspec(wfn, sym):
    """``(k_spec, kvecs, n_k)`` for a matrix-element sweep over the wedge.

    The loader k-spec that selects one WFN row per symmetry orbit, that
    row order's k-vectors, and the trip count.  Returned as ``"ibz"``
    unchanged when the WFN's k-set already IS the star wedge, so every
    deck cut at a true IBZ takes byte-for-byte the path it always took —
    same loader cache key, same read, same scan.
    """
    from symmetry_maps import star_wedge_rows
    from wfn_loader import IBZRows

    if sym.parent_k_domain == "full_bz":
        return "full_bz", wfn.kvecs(k="full_bz"), int(sym.nk_tot)
    rows, _ = star_wedge_rows(sym)
    kpts = np.asarray(wfn.kpoints, dtype=np.float64)
    n_red = int(wfn.nkpts)
    if int(rows.size) == n_red and np.array_equal(rows, np.arange(n_red)):
        return "ibz", kpts, n_red
    return (IBZRows(tuple(int(r) for r in rows)),
            kpts[rows], int(rows.size))


# It is mesh-aware from 1×1 up to a production mesh.
#
# The plumbing itself — mesh, work partition, psum, gather, the pipelined
# per-k sweep — is ``common.collectives``; nothing here reaches under it.
#
# COMMUNICATION CONTRACT (this is the whole design, in four lines):
#
#   ψ                 ONE G-sphere load on the star wedge, band-sharded and
#                     resident (≈19 MB/rank at b600/P=64); it serves both
#                     the density and the matrix elements.
#   ρ(r)              the SC loop's density scan
#                     (``gw.qsgw_density.rho_from_wfns``): each rank sums
#                     its own bands, ONE reduction of the nx·ny·nz field,
#                     then the star average.  The one-shot and the SC
#                     Hartree have one density builder.
#   V_H(r) = Poisson  **REPLICATED BY DESIGN** — zero collectives; see the
#                     step-2 comment inside ``direct_field_matrices``.
#   ⟨mk|V_H|nk⟩       ONE k-tile scan (``common.mtxel_sweep``): k is a
#                     trip count; per tile ψ and V_H ψ are all-to-all'd to
#                     a G-split layout and the slab partial is
#                     reduce-scattered; the output stays sharded
#                     ``P(None,'x','y')`` and is gathered only at the
#                     boundary, by name.


class ExactHartreeMatrices(NamedTuple):
    """Exact charge/current direct matrices from one occupied-WFN sweep."""

    charge: object
    transverse: object
    current_g0_l2: float
    current_l2: float
    current_g0_relative: float
    current_symmetry_relative_movement: float
    current_symmetry_relative_residual: float
    current_symmetry_rotation_table_closure_defect: float
    current_symmetry_floating_point_residual_bound: float
    current_symmetry_relative_residual_tolerance: float
    current_symmetry_rows: int
    current_symmetry_antiunitary_rows: int
    tt_metric_sign: float


def k_sub_spec(k_spec, k0: int, k1: int):
    """Slice a star-wedge ``k_spec`` to rows ``[k0, k1)`` for ``WfnLoader.load``."""
    from wfn_loader import IBZRows
    if isinstance(k_spec, IBZRows):
        return IBZRows(tuple(int(r) for r in k_spec.rows[k0:k1]))
    if isinstance(k_spec, str):
        if k_spec == "ibz":
            return IBZRows(tuple(range(k0, k1)))
        if k_spec == "full_bz":
            return list(range(k0, k1))
        raise ValueError(f"unknown Hartree k_spec {k_spec!r}")
    return [int(r) for r in k_spec[k0:k1]]


_k_sub_spec = k_sub_spec


def density_for_core_xc(wfn, sym, meta, *, mesh) -> jax.Array:
    """``rho_val(r)`` (e/bohr^3) for :func:`psp.scf_potential.ionic_potential` (deck key ``nlcc``).

    The density of :func:`direct_field_matrices` from the WFN's own occupations, one star-wedge k at a
    time, bands shared out over the mesh.
    """
    from common.host_spill import safe_delete
    from common.sphere_fft import SphereBoxPlan
    from common.wfn_layout import band_sphere_spec
    from gw.qsgw_density import rho_from_wfns
    from symmetry_maps import symmetrize_scalar_fft_field
    k_spec, _, n_k = star_wedge_kspec(wfn, sym)
    grid = tuple(int(n) for n in meta.fft_grid)
    if int(n_k) <= 0:
        return jnp.zeros(grid, dtype=jnp.float64)
    stop = int(wfn.physical_density_band_stop)
    occ, weights = wedge_density_occupations(wfn, sym, k_spec, stop, stop)
    index, rho = wfn.box_index(k=k_spec), None
    sphere = SphereBoxPlan.from_box_index(index, grid)
    try:
        for i in range(int(n_k)):
            psi = wfn.load(bands=(0, stop), k=k_sub_spec(k_spec, i, i + 1), sharding=band_sphere_spec())
            try:
                part = rho_from_wfns(
                    psi, occ[i:i + 1], weights[i:i + 1], mesh=mesh, box_index=index[i:i + 1],
                    fft_grid=grid, cell_volume=float(wfn.cell_volume),
                    spin_degeneracy=float(wfn.occupation_state_capacity), sphere_tx=sphere)
                if rho is None:
                    rho = part
                else:
                    prev = rho
                    rho = prev + part
                    safe_delete(prev, part)
                jax.block_until_ready(rho)
            finally:
                safe_delete(psi)
    finally:
        rel_fn = getattr(wfn, "release_read_staging", None)
        if callable(rel_fn):
            rel_fn()
    return symmetrize_scalar_fft_field(rho, sym)


def deck_ionic_potential(wfn, sym, meta, pseudos, params, *, truncation_2d: bool, mesh,
                         species_list=None) -> tuple:
    """``(V_loc(r), core_xc)`` of the one-body matrix of a deck.

    ``core_xc`` says what the potential holds of the xc of the core charge (deck key ``nlcc``,
    :func:`psp.scf_potential.core_xc_state`) and goes with the matrix into its file.
    """
    from file_io.kin_ion import CORE_XC_INCLUDED
    from gw.gw_config import _DECK_NAMED_KEYS
    from psp.scf_potential import core_xc_state, ionic_potential
    core_xc = core_xc_state(wfn, pseudos, nlcc=bool(params["nlcc"]), named="nlcc" in params[_DECK_NAMED_KEYS],
                            mesh=mesh)
    rho = density_for_core_xc(wfn, sym, meta, mesh=mesh) if core_xc == CORE_XC_INCLUDED else None
    potential = ionic_potential(wfn, pseudos, tuple(int(n) for n in meta.fft_grid), truncation_2d=truncation_2d,
                                species_list=species_list, rho_val=rho)
    return jnp.asarray(potential, dtype=jnp.float64), core_xc


def hartree_k_chunk_size(*, nk_irr: int, nb_load: int, ns: int,
                         ngkmax: int, mesh,
                         agreed_room: int | None) -> int:
    """Number of star-wedge k-points held resident at once in :func:`direct_field_matrices`.

    Streams 1 k-point at a time whenever the full ``nk_irr`` sphere exceeds
    ``0.25 * agreed_room`` so Hartree stays O(1) in ``nk_irr`` on dense k-grids
    and tight-budget runs while compiling a single ``nk = 1`` executable.
    """
    nk_w = int(nk_irr)
    if nk_w <= 1 or agreed_room is None:
        return max(1, nk_w)
    from common.wfn_layout import band_sphere_spec
    from runtime.padding import padded_axis, spec_divisor
    p_band = max(1, int(spec_divisor(mesh, band_sphere_spec(), axis=1)))
    nb_pad = int(padded_axis(int(nb_load), p_band, name="WfnLoader.band").carrier)
    full_sphere_bytes = (
        nk_w * (nb_pad // p_band) * int(ns) * int(ngkmax) * 16
    )
    if full_sphere_bytes > int(0.25 * max(0, int(agreed_room))):
        return 1
    return nk_w


_hartree_k_chunk_size = hartree_k_chunk_size


@lru_cache(maxsize=8)
def _slice_spinor_program(mesh, charge_ns: int):
    """Slice the leading ``charge_ns`` spinor components while preserving ``band_sphere_spec``."""
    from jax.sharding import NamedSharding
    from common.wfn_layout import band_sphere_spec
    sh = NamedSharding(mesh, band_sphere_spec())

    @partial(jax.jit, out_shardings=sh)
    def _slice(psi_):
        return jax.lax.with_sharding_constraint(psi_[:, :, :charge_ns, :], sh)

    return _slice


@lru_cache(maxsize=16)
def _zeros_k_blocks_program(mesh, nk_irr: int, nb_pad: int):
    """Allocate sharded ``(nk_irr, nb_pad, nb_pad)`` wedge output blocks on ``P(None,'x','y')``."""
    from jax.sharding import NamedSharding
    sh = NamedSharding(mesh, P(None, "x", "y"))

    @partial(jax.jit, out_shardings=sh)
    def _zeros():
        return jnp.zeros((nk_irr, nb_pad, nb_pad), dtype=jnp.complex128)

    return _zeros


@lru_cache(maxsize=8)
def _put_k_block_program(mesh):
    """In-place donated update of one k-row into ``P(None,'x','y')`` wedge blocks."""
    from jax.sharding import NamedSharding
    sh = NamedSharding(mesh, P(None, "x", "y"))

    @partial(jax.jit, donate_argnums=(0,), out_shardings=sh)
    def _put(acc, blk, k_idx):
        return jax.lax.dynamic_update_slice_in_dim(acc, blk, k_idx, axis=0)

    return _put


def _book_density_price(*, nk_w: int, nb_load: int, ns: int, ngkmax: int,
                        charge_ns: int, with_transverse: bool, grid,
                        n_sym: int, ranks: int,
                        room_bytes: int | None = None) -> float:
    """Book the stage's sphere and density phase to the open section, BEFORE
    ψ is loaded, so the increment's entry reading is what precedes the stage
    (``lxkit.memory``).  Returns the density transient in bytes.

    Spread over P: the resident ψ(G) wedge sphere (1 k when streaming, else
    ``nk_irr``), band-padded to the mesh.  Replicated: the fields and the star
    pullback table.  Transient: one density band chunk's boxes
    (:func:`gw.qsgw_density.density_band_chunk`), bounded by the budget-capped tile.
    """
    from lxkit import memory
    from gw.qsgw_density import DENSITY_BOX_COPIES, density_band_chunk

    del charge_ns
    c128, n_grid = 16.0, float(np.prod(grid))
    p = max(1, int(ranks))
    rank_bands = -(-int(nb_load) // p)
    sphere = float(nk_w * rank_bands * p * ngkmax) * c128
    n_fields = 4 if with_transverse else 1
    fields = 3.0 * n_fields * n_grid * 8.0 + float(n_sym) * 48.0
    density = (DENSITY_BOX_COPIES * ns * n_grid * c128 * density_band_chunk(
        n_loc=rank_bands, k_tile=1, ns=ns, n_grid=int(n_grid),
        room_bytes=room_bytes))
    memory.book(memory.Price(
        operands=memory.Term(fields, sphere * ns,
                             "psi(G) wedge sphere + fields + star pullback"),
        xla=memory.Term(density, 0.0, "density band-chunk boxes"),
        ranks=p, label="Sigma Hartree density", increment=True))
    return density


def _book_sweep_price(geom, operator, *, nk_full: int, nb: int,
                      n_blocks: int, density_bytes: float, ranks: int,
                      nk_wedge: int | None = None,
                      room_bytes: int | None = None):
    """Book the matrix sweep's part: its output blocks (spread over P) and
    the part of its transient beyond the density phase's, so the stage's
    transient is the larger of the two
    (:func:`common.mtxel_sweep.sweep_transient_bytes`)."""
    from lxkit import memory
    from common.mtxel_sweep import sweep_transient_bytes

    nk_w = geom.nk if nk_wedge is None else int(nk_wedge)
    blocks = (n_blocks * (nk_w * float(geom.nb) ** 2
                          + nk_full * float(nb) ** 2) * 16.0)
    sweep = sweep_transient_bytes(geom, operator, room_bytes=room_bytes)
    memory.book(memory.Price(
        operands=memory.Term(0.0, blocks, "V_H wedge + full-BZ blocks"),
        xla=memory.Term(max(0.0, sweep - density_bytes), 0.0,
                        "sweep k step + band-chunk boxes"),
        ranks=max(1, int(ranks)), label="Sigma Hartree matrix sweep",
        increment=True))


def direct_field_matrices(wfn, sym, meta, *, truncation_2d: bool,
                          nb: int, mesh=None,
                          include_transverse: bool = False,
                          transverse_truncation_2d: bool | None = None,
                          transverse_hartree: bool = True,
                          print_fn=None,
                          return_sharded: bool = False,
                          psi_G=None,
                          clear_retained: bool = True):
    """The exact FFT-grid ⟨mk|V_H|nk⟩ for all k — **(nk, nb, nb) Ry**.

    Single distributed source for the live GW Hamiltonian and density-SC
    rebuild.

    Distribution: ONE resident ψ(G) sphere on the star wedge, band-sharded
    over every process, serves both halves.  ρ is the SC loop's own density
    scan (:func:`gw.qsgw_density.rho_from_wfns`: the wedge-weighted sum,
    star-averaged by the FFT-grid pullback, one reduction) — one density
    builder for the one-shot and the self-consistent Hartree; the Poisson
    solve is replicated; ⟨mk|V_H|nk⟩ is ONE k-scan over the same sphere
    (``common.mtxel_sweep``).  ``mesh`` is the collectives' device mesh —
    pass the run's own (the driver does) or leave it None and one is
    derived, 1×1 on a single device.

    Needs no pseudopotentials: ρ comes from ψ, V_H from the Poisson
    solve, and the matrix element from the same normalisation chain
    (``psp.get_DFT_mtxels.local_potential_scalars``) V_loc takes — the
    two plans call it, so they agree by construction and differ only in
    the reassociation the sharding forces on the G sum.
    ``truncation_2d`` MUST match the DFT ionic operator's QE convention;
    mixing it with V_loc's is a large systematic error inside a ~500 eV
    cancellation. The beyond-DFT transverse field uses
    ``transverse_truncation_2d`` (the GW boundary); None retains the shared
    convention for standalone diagnostic callers.  ``transverse_hartree``
    (the deck key ``bispinor_transverse_hartree``) False makes the field an
    exact zero (``psp.dft_operators.transverse_potential_from_current``).

    Carrier (docs/theory/bispinor-gw.md#carrier): on a bispinor ``meta``
    (``nspinor = 4``) ψ is loaded once on the current carrier, the raw
    kinetic-balance lift ``[ψ_L; (α/2)σ·p ψ_L]``; the charge density and
    ``⟨m|V_H|n⟩`` take its leading Pauli block ``ψ_L`` (two-component
    charge), the Dirac current and ``⟨m|α·A|n⟩`` take all four components.
    The charge part therefore equals the two-spinor V_H to round-off.  There
    is no carrier argument: the bispinor path has one carrier.

    By default returns the full-BZ matrix as a host ``numpy`` array replicated
    on every rank for diagnostic callers. Live GW consumers pass
    ``return_sharded=True`` and retain ``P(None,'x','y')`` through the
    full-BZ star broadcast. The SC rebuild calls
    :func:`common.mtxel_sweep.sweep_matrix_elements` directly because it
    already owns the real-space potential and its DFT-basis contraction.
    """
    from psp.dft_operators import padded_gvectors

    mesh = resolve_mesh(mesh)
    _, world = process_rank_world()
    nocc = int(wfn.nelec)
    exact_unit_occupations = bool(wfn.occupations_are_exact_integer)
    density_band_stop = int(wfn.physical_density_band_stop)
    nk = int(sym.nk_tot)
    with_transverse = bool(include_transverse)
    from common.four_current_model import resolve_four_current_representation
    bispinor = int(meta.nspinor) == 4
    representation = resolve_four_current_representation(bispinor, None)
    # The charge is the Pauli block psi_L of the current carrier.
    charge_ns = int(wfn.nspinor) if bispinor else int(meta.nspinor)
    if bispinor and charge_ns != 2:
        raise ValueError(
            "the bispinor direct field needs a two-component Pauli WFN; "
            f"WFN.nspinor={charge_ns}")
    if with_transverse and int(meta.nspinor) != 4:
        raise ValueError(
            "transverse direct Hartree requires the canonical four-component "
            f"kinetic-balance carrier; meta.nspinor={int(meta.nspinor)}")
    if exact_unit_occupations and nocc > nb:
        raise ValueError(
            f"V_H needs the {nocc} occupied bands but only {nb} were requested")

    # ---- 1. ρ(r): the SC density scan on the resident or 1-k streamed sphere ---
    # When the full star-wedge sphere fits within 0.25 * agreed_room, ONE ψ(G)
    # load serves both the density and the matrix sweep (step 3).  When it
    # exceeds 0.25 * agreed_room, we stream 1 star-wedge k-point at a time so
    # Hartree stays O(1) in nk_irr rather than O(nk_irr), deleting each ψ(G)_k
    # immediately after its density contribution / matrix-element evaluation.
    from common.wfn_layout import band_sphere_spec
    from gw.qsgw_density import rho_from_wfns
    k_spec, _, nk_irr = star_wedge_kspec(wfn, sym)
    nb_load = max(int(nb), density_band_stop)
    grid = tuple(int(s) for s in meta.fft_grid)
    gtab = padded_gvectors(wfn, k=k_spec)
    from lxkit import memory as _lx_mem
    agreed_room = _lx_mem.room_or_none(bucketed=False)
    # Scalar charge-only Hartree on a bispinor meta only ever reads the leading
    # Pauli charge block (charge_ns=2): avoid loading or holding dead small
    # components alongside psi_charge.
    load_bispinor = bool(bispinor and with_transverse)
    load_lift = representation.current_lift if load_bispinor else None
    load_ns = int(meta.nspinor) if load_bispinor else charge_ns
    owns_psi = (psi_G is None)
    if psi_G is None:
        psi_G = _consume_retained_psi_G(
            wfn=wfn, k_spec=k_spec, nb_load=nb_load, bispinor=bispinor,
            bispinor_lift=representation.current_lift, mesh=mesh,
            consume=bool(clear_retained))
    k_chunk = (
        nk_irr if psi_G is not None else hartree_k_chunk_size(
            nk_irr=nk_irr, nb_load=nb_load, ns=load_ns,
            ngkmax=int(gtab.gvecs.shape[1]), mesh=mesh,
            agreed_room=agreed_room)
    )
    stream_1k = (psi_G is None and k_chunk < nk_irr)
    density_bytes = _book_density_price(
        nk_w=k_chunk, nb_load=nb_load,
        ns=(charge_ns if (psi_G is not None and owns_psi and not with_transverse)
            else (int(psi_G.shape[2]) if psi_G is not None else load_ns)),
        ngkmax=int(gtab.gvecs.shape[1]), charge_ns=charge_ns,
        with_transverse=with_transverse, grid=grid,
        n_sym=len(sym.active_symmetry_rows), ranks=int(mesh.devices.size),
        room_bytes=agreed_room)
    if psi_G is not None:
        if owns_psi and not with_transverse and int(psi_G.shape[2]) != charge_ns:
            psi_trimmed = _slice_spinor_program(mesh, charge_ns)(psi_G)
            jax.block_until_ready(psi_trimmed)
            if isinstance(psi_G, jax.Array) and not psi_G.is_deleted():
                psi_G.delete()
            psi_G = psi_trimmed
        log.debug(
            f"  V_H: reusing retained [0, {nb_load}) band-sharded ψ(G) sphere "
            "(0 extra WFN.h5 reads)")
    elif not stream_1k:
        psi_G = wfn.load(
            bands=(0, nb_load), k=k_spec, sharding=band_sphere_spec(),
            bispinor=load_bispinor,
            bispinor_lift=load_lift)
        if hasattr(wfn, "release_read_staging"):
            wfn.release_read_staging()
    else:
        log.debug(
            f"  V_H: streaming 1-k ψ(G) across {nk_irr} star-wedge k-points "
            f"(nb={nb_load}, ns={load_ns}, room={agreed_room} B)")
    # Any unmatched retained occupied sphere (e.g., different nb/k_spec or
    # caller-supplied psi_G) has no later consumer unless the caller explicitly
    # requested clear_retained=False to keep the host spill alive downstream.
    if clear_retained:
        clear_retained_psi_G()
    box_index = (wfn.box_index_dev(k=k_spec, mesh=mesh)
                 if hasattr(wfn, "box_index_dev") else wfn.box_index(k=k_spec))
    density_label = ("occupied bands" if exact_unit_occupations else
                     "WFN bands with canonical fractional occupations")
    log.debug(f"\nBuilding valence density from {density_band_stop} "
              f"{density_label} (P={world}, {nk_irr} star-wedge k of {nk})...")
    f_spin = float(wfn.occupation_state_capacity)
    occ, kweights = wedge_density_occupations(
        wfn, sym, k_spec, nb_load, density_band_stop)
    # The Dirac current is projected onto the crystal symmetry ONCE, inside
    # the density scan; its receipt (movement of the raw field, residual of
    # the projected one) is the one reported below.
    projections = []
    rho_symmetrized = sym is not None
    with timing.section("vh_rho"):
        if not stream_1k:
            rho_r = rho_from_wfns(
                psi_G, occ, kweights, mesh=mesh, box_index=box_index,
                fft_grid=grid, cell_volume=float(wfn.cell_volume),
                spin_degeneracy=f_spin,
                include_dirac_current=with_transverse,
                charge_nspinor=(charge_ns if int(psi_G.shape[2]) != charge_ns else None),
                sym=sym,
                projection_receipt_fn=projections.append,
                room_bytes=agreed_room)
        else:
            from common.sphere_fft import SphereBoxPlan
            sphere_tx_rho = SphereBoxPlan.from_box_index(box_index, grid)
            rho_r = None
            for k_idx in range(nk_irr):
                k_sub = k_sub_spec(k_spec, k_idx, k_idx + 1)
                psi_k = wfn.load(
                    bands=(0, nb_load), k=k_sub, sharding=band_sphere_spec(),
                    bispinor=load_bispinor, bispinor_lift=load_lift)
                if hasattr(wfn, "release_read_staging"):
                    wfn.release_read_staging()
                try:
                    rho_k = rho_from_wfns(
                        psi_k, occ[k_idx:k_idx + 1], kweights[k_idx:k_idx + 1],
                        mesh=mesh, box_index=box_index[k_idx:k_idx + 1],
                        fft_grid=grid, cell_volume=float(wfn.cell_volume),
                        spin_degeneracy=f_spin,
                        include_dirac_current=with_transverse,
                        charge_nspinor=(charge_ns if load_bispinor else None),
                        sym=None, sym_perm=None,
                        sphere_tx=sphere_tx_rho,
                        room_bytes=agreed_room)
                    rho_r = rho_k if rho_r is None else (rho_r + rho_k)
                    jax.block_until_ready(rho_r)
                finally:
                    if isinstance(psi_k, jax.Array) and not psi_k.is_deleted():
                        psi_k.delete()
                    del psi_k
            if sym is not None:
                from symmetry_maps import symmetrize_scalar_fft_field
                if with_transverse:
                    rho_r = rho_r.at[0].set(symmetrize_scalar_fft_field(rho_r[0], sym))
                else:
                    rho_r = symmetrize_scalar_fft_field(rho_r, sym)
            if with_transverse and sym is not None:
                from symmetry_maps import project_polar_fft_field
                projected = project_polar_fft_field(rho_r[1:], sym)
                rho_r = rho_r.at[1:].set(projected.field)
                projections.append(projected)
        if not (isinstance(rho_r, jax.Array) and rho_r.dtype == jnp.float64):
            rho_r = jnp.asarray(rho_r, dtype=jnp.float64)

    if with_transverse:
        fields = rho_r
        rho_r = fields[0]
        current_r = fields[1:]
        ngrid = int(np.prod(current_r.shape[-3:]))
        current_g0 = jnp.sum(current_r, axis=(-3, -2, -1)) / np.sqrt(ngrid)
        current_g0_l2, current_l2 = (float(v) for v in jax.device_get((
            jnp.linalg.norm(current_g0), jnp.linalg.norm(current_r))))
        current_g0_relative = current_g0_l2 / max(
            current_l2, np.finfo(np.float64).tiny)
        log.debug(
            "    Dirac-current G=0 diagnostic (J=j/c; gauged V_NL current "
            "is absent): "
            f"||J0||={current_g0_l2:.6e}, ||J||={current_l2:.6e}, "
            f"ratio={current_g0_relative:.6e}; periodic TT sets G=0 to zero")
        if len(projections) != 1:
            raise RuntimeError(
                "direct_field_matrices: the density scan projected the Dirac "
                f"current {len(projections)} times; want exactly one "
                "(gw.qsgw_density.rho_from_wfns with sym)")
        current_projection = projections[0]
        log.debug(
            "    Dirac-current symmetry projection: "
            f"rows={current_projection.n_symmetry_rows} "
            f"(antiunitary={current_projection.n_antiunitary_rows}), "
            f"movement={current_projection.relative_movement:.6e}, "
            f"residual={current_projection.relative_residual:.6e} <= "
            f"{current_projection.relative_residual_tolerance:.6e} "
            f"(delta_R="
            f"{current_projection.rotation_table_closure_defect:.6e} + "
            f"floating="
            f"{current_projection.floating_point_residual_bound:.6e}); "
            "alpha.A matrix remains on the authenticated star wedge")
        from vcoul import COULOMB_GAUGE_TT_SIGN
        from psp.dft_operators import transverse_potential_from_current
        tt_metric_sign = float(COULOMB_GAUGE_TT_SIGN)
        with timing.section("vh_transverse_field"):
            V_T_r = jnp.asarray(transverse_potential_from_current(
                current_r,
                jnp.asarray(wfn.bdot, dtype=jnp.float64),
                jnp.asarray(wfn.bvec, dtype=jnp.float64),
                float(wfn.blat), bool(truncation_2d if transverse_truncation_2d is None
                                      else transverse_truncation_2d),
                tt_metric_sign=tt_metric_sign,
                transverse_hartree=bool(transverse_hartree)), dtype=jnp.float64)
        del fields, current_r, current_g0
    else:
        V_T_r = None
        current_g0_l2 = current_l2 = current_g0_relative = 0.0
        current_projection = None

    # ---- 2. Poisson: REPLICATED BY DESIGN ------------------------------
    # Two 3-D FFTs on a 1.4 MB array: 3.1e7 flop against the sweep's
    # 1.2e12, i.e. 3e-5 of the work.  Sharding it would replace a free
    # duplicated computation with an all-to-all (a distributed 3-D FFT
    # is two transposes) and buy back 1.4 MB of memory per rank.  Every
    # rank therefore solves the same Poisson equation from the same
    # replicated ρ and gets bit-identical V_H(r) — which is also what
    # makes the k-partitioned matrix-element sweep below trivially
    # rank-invariant.  Revisit only above N_r ≈ 1e8.
    expected_electrons = (f_spin * float(nocc) if exact_unit_occupations
                          else float(wfn.num_electrons))
    V_H_r = hartree_potential_from_rho(
        rho_r, wfn,
        truncation_2d=bool(truncation_2d),
        expected_electrons=expected_electrons,
        already_symmetrized=rho_symmetrized,
        mesh=mesh,
        print_fn=print_fn,
    )
    if not (isinstance(V_H_r, jax.Array) and V_H_r.dtype == jnp.float64):
        V_H_r = jnp.asarray(V_H_r, dtype=jnp.float64)
    del rho_r

    # ---- 3. ⟨mk|V_H|nk⟩: ONE k-scan over the STAR WEDGE ----
    #
    # THE k-SET IS THE STAR WEDGE, and the full-BZ table is the star
    # broadcast of it (docs/architecture/symmetry_register.md §8, including
    # the conjugation the time-reversed rows need).
    # V_H is a local scalar potential, so it commutes with the space group
    # and with time reversal like any other term here.
    #
    # ρ ABOVE IS UNTOUCHED and stays a full-BZ sum: it is a sum over the
    # zone, not a per-k operator, and rebuilding it from the IBZ with
    # weights is a different (unsymmetrised) quadrature.  V_H is then a
    # local scalar potential on the FFT grid like V_loc, so it takes the
    # same symmetry argument as the kin+ion sweep and no other.
    #
    # ``tests/multi_device/mtxel_callsite_gate.py`` check 5 compares this
    # function against a full-BZ per-k local plan at 1e-12 relative and is
    # the one gate in the tree that would notice if it did not.
    #
    # Replaces the k-partitioned ``gather_k_blocks`` sweep.  That sweep
    # built each k's FULL-BAND FFT box on one rank (1.77 GB at b600
    # bispinor) and could not use more than ``nk`` ranks at all — each
    # rank took a whole k, so its wall was one full-band k however large
    # P was.  ``sweep_matrix_elements`` scans k tiles with every rank
    # holding a G slab of every band, so ``nk`` is a trip count and never a
    # parallel axis (its module docstring owns the plan and its costs).
    #
    # Fixed-shape G (owner decision D10, 2026-07-30): ``padded_gvectors``
    # hands over the loader's OWN ``(nk, ngkmax, 3)`` table, so the scan
    # body lowers ONCE for the whole k range.  The pad columns are made
    # inert by ``g_mask`` — mandatory, not tidy: pad rows hold ``(0,0,0)``,
    # a valid box index that ALIASES physical Γ, so a forgotten mask is
    # silently wrong inside H₀'s ~500 eV cancellation rather than loud.
    #
    # ψ arrives on the G-SPHERE, band-sharded, resident for all k: 1.2 GB
    # globally at b600 but ≈19 MB/rank at P=64, against the 1.77 GB ONE
    # box the route above materialised per k.  ``band_sphere_spec`` is the
    # single definition of that layout, shared with the loader, so no
    # reshard is inserted between the read and the scan.
    from common.mtxel_sweep import (
        SweepGeometry,
        blocks_to_host,
        four_current_potential_operator,
        local_potential_operator,
        sweep_matrix_elements,
    )
    matrix_label = ("⟨mk|V_H|nk⟩ + <m|sum_i alpha_i A_i|n>"
                    if with_transverse else "⟨mk|V_H|nk⟩")
    if not stream_1k:
        # The four-current operator takes its charge block by charge_nspinor
        # from psi_G itself; scalar Hartree already owns a charge_ns sphere
        # (unless a caller explicitly supplied a 4-spinor psi_G), so we never
        # hold a duplicate psi_charge beside an owned 4-spinor psi_G.
        if with_transverse or charge_ns == int(psi_G.shape[2]):
            matrix_psi = psi_G
            donate_matrix_psi = owns_psi
        else:
            matrix_psi = _slice_spinor_program(mesh, charge_ns)(psi_G)
            donate_matrix_psi = True
        geom_matrix = SweepGeometry(
            mesh=mesh, fft_grid=meta.fft_grid,
            ngkmax=int(matrix_psi.shape[3]), nb=nb_load,
            ns=int(matrix_psi.shape[2]),
            nk=nk_irr, cell_volume=float(wfn.cell_volume))
        log.debug(f"\n{matrix_label}: one k-scan over {nk_irr} STAR-WEDGE "
                 f"k-points (broadcast to {nk} full-BZ k), "
                 f"{geom_matrix.nb} bands sharded over P={world}; "
                 f"charge nspinor={charge_ns}...")
        matrix_operator = (
            four_current_potential_operator(
                geom_matrix, V_H_r, V_T_r, charge_nspinor=charge_ns)
            if with_transverse else
            local_potential_operator(geom_matrix, V_H_r)
        )
        _book_sweep_price(
            geom_matrix, matrix_operator, nk_full=nk, nb=nb,
            n_blocks=2 if with_transverse else 1, density_bytes=density_bytes,
            ranks=int(mesh.devices.size), room_bytes=agreed_room)
        with timing.section("vh_matrix"):
            H_matrix = sweep_matrix_elements(
                matrix_psi, operator=matrix_operator, geom=geom_matrix,
                gvecs=gtab.gvecs, gmask=gtab.mask,
                box_index=box_index, kvecs=gtab.kvecs,
                donate_psi=donate_matrix_psi,
                room_bytes=agreed_room)
            if donate_matrix_psi and isinstance(matrix_psi, jax.Array) and not matrix_psi.is_deleted():
                matrix_psi.delete()
            if owns_psi and isinstance(psi_G, jax.Array) and not psi_G.is_deleted():
                psi_G.delete()
            del matrix_psi, psi_G
            if with_transverse:
                H_vh, H_vt = H_matrix[:, 0], H_matrix[:, 1]
            else:
                H_vh = H_matrix
            del H_matrix
            # Live GW keeps the matrix at P(None,'x','y') and star-broadcasts on
            # device. Diagnostic callers explicitly request the host boundary.
            if return_sharded:
                H_charge = broadcast_star_wedge(H_vh[:, :nb, :nb], sym)
            else:
                H_charge = broadcast_star_wedge(
                    blocks_to_host(H_vh, nb=nb, owner_only=False), sym)
        del H_vh
        if not with_transverse:
            return H_charge

        with timing.section("vh_transverse_matrix_boundary"):
            if return_sharded:
                H_transverse = broadcast_star_wedge(
                    H_vt[:, :nb, :nb], sym)
            else:
                H_transverse = broadcast_star_wedge(
                    blocks_to_host(H_vt, nb=nb, owner_only=False), sym)
        del H_vt, V_T_r
    else:
        from jax.sharding import NamedSharding
        from common.collectives import device_put_process_local_cached
        from common.sphere_fft import SphereBoxPlan

        geom_k = SweepGeometry(
            mesh=mesh, fft_grid=meta.fft_grid,
            ngkmax=int(gtab.gvecs.shape[1]), nb=nb_load,
            ns=load_ns, nk=1, cell_volume=float(wfn.cell_volume))
        log.debug(f"\n{matrix_label}: 1-k streamed scan over {nk_irr} STAR-WEDGE "
                 f"k-points (broadcast to {nk} full-BZ k), "
                 f"{geom_k.nb} bands sharded over P={world}; "
                 f"charge nspinor={charge_ns}...")
        matrix_operator = (
            four_current_potential_operator(
                geom_k, V_H_r, V_T_r, charge_nspinor=charge_ns)
            if with_transverse else
            local_potential_operator(geom_k, V_H_r)
        )
        _book_sweep_price(
            geom_k, matrix_operator, nk_full=nk, nb=nb,
            n_blocks=2 if with_transverse else 1, density_bytes=density_bytes,
            ranks=int(mesh.devices.size), nk_wedge=nk_irr,
            room_bytes=agreed_room)
        sphere_tx_sweep = SphereBoxPlan.union(
            SphereBoxPlan.from_box_index(box_index, grid),
            SphereBoxPlan.from_gvecs_3d(gtab.gvecs, grid, mask=gtab.mask),
        )
        rep_sh = NamedSharding(mesh, P())
        with timing.section("vh_matrix"):
            if return_sharded:
                H_vh = _zeros_k_blocks_program(mesh, nk_irr, geom_k.nb)()
                H_vt = (_zeros_k_blocks_program(mesh, nk_irr, geom_k.nb)()
                        if with_transverse else None)
                put_k = _put_k_block_program(mesh)
            else:
                H_vh_host = np.empty((nk_irr, int(nb), int(nb)), dtype=np.complex128)
                H_vt_host = (np.empty((nk_irr, int(nb), int(nb)), dtype=np.complex128)
                             if with_transverse else None)
            for k_idx in range(nk_irr):
                k_sub = k_sub_spec(k_spec, k_idx, k_idx + 1)
                psi_k = wfn.load(
                    bands=(0, nb_load), k=k_sub, sharding=band_sphere_spec(),
                    bispinor=load_bispinor, bispinor_lift=load_lift)
                if hasattr(wfn, "release_read_staging"):
                    wfn.release_read_staging()
                try:
                    H_k = sweep_matrix_elements(
                        psi_k, operator=matrix_operator, geom=geom_k,
                        gvecs=gtab.gvecs[k_idx:k_idx + 1],
                        gmask=gtab.mask[k_idx:k_idx + 1],
                        box_index=box_index[k_idx:k_idx + 1],
                        kvecs=gtab.kvecs[k_idx:k_idx + 1],
                        donate_psi=True,
                        sphere_tx=sphere_tx_sweep,
                        room_bytes=agreed_room)
                finally:
                    if isinstance(psi_k, jax.Array) and not psi_k.is_deleted():
                        psi_k.delete()
                    del psi_k
                if with_transverse:
                    H_vh_k, H_vt_k = H_k[:, 0], H_k[:, 1]
                else:
                    H_vh_k, H_vt_k = H_k, None
                if return_sharded:
                    k_dev = device_put_process_local_cached(np.int32(k_idx), rep_sh)
                    H_vh = put_k(H_vh, H_vh_k, k_dev)
                    jax.block_until_ready(H_vh)
                    if with_transverse:
                        H_vt = put_k(H_vt, H_vt_k, k_dev)
                        jax.block_until_ready(H_vt)
                else:
                    H_vh_host[k_idx:k_idx + 1] = blocks_to_host(
                        H_vh_k, nb=nb, owner_only=False)
                    if with_transverse:
                        H_vt_host[k_idx:k_idx + 1] = blocks_to_host(
                            H_vt_k, nb=nb, owner_only=False)
                for _arr in (H_vh_k, H_vt_k, H_k):
                    if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                        _arr.delete()
                del H_vh_k, H_vt_k, H_k
            if return_sharded:
                H_charge = broadcast_star_wedge(H_vh[:, :nb, :nb], sym)
                del H_vh
            else:
                H_charge = broadcast_star_wedge(H_vh_host, sym)
                del H_vh_host
        if not with_transverse:
            return H_charge

        with timing.section("vh_transverse_matrix_boundary"):
            if return_sharded:
                H_transverse = broadcast_star_wedge(H_vt[:, :nb, :nb], sym)
                del H_vt
            else:
                H_transverse = broadcast_star_wedge(H_vt_host, sym)
                del H_vt_host
        del V_T_r
    return ExactHartreeMatrices(
        charge=H_charge,
        transverse=H_transverse,
        current_g0_l2=current_g0_l2,
        current_l2=current_l2,
        current_g0_relative=current_g0_relative,
        current_symmetry_relative_movement=(
            current_projection.relative_movement),
        current_symmetry_relative_residual=(
            current_projection.relative_residual),
        current_symmetry_rotation_table_closure_defect=(
            current_projection.rotation_table_closure_defect),
        current_symmetry_floating_point_residual_bound=(
            current_projection.floating_point_residual_bound),
        current_symmetry_relative_residual_tolerance=(
            current_projection.relative_residual_tolerance),
        current_symmetry_rows=current_projection.n_symmetry_rows,
        current_symmetry_antiunitary_rows=(
            current_projection.n_antiunitary_rows),
        tt_metric_sign=tt_metric_sign,
    )
