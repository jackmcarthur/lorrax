"""The BSE band window: which bands are in it, and how its axes are padded.

AUTHORITY RULE — the window a run SOLVED is the window everything downstream
names.  A caller asks for ``n_val``/``n_cond``; this module turns that request
into a real band range, and every number that leaves it is post-clamp and
post-guard.  ``resolve_n_occ`` settles where the gap is; the band-degeneracy
guard keeps a window boundary from cutting a degenerate multiplet — under the
default ``band_degeneracy = strict`` it REFUSES such a window, and only the
explicit ``snap`` opt-in widens the request outward
(:mod:`common.band_degeneracy`); and ``apply_eqp_and_reslice_bands`` re-asks
both questions on the quasiparticle spectrum when ``eqp_corrections`` moved the
energies.  Nothing else in the BSE is allowed to re-derive a window from an
array's shape: the shapes carry the mesh PAD, not the bands.

That is the second half of what lives here.  The band axes are rounded up to a
mesh multiple, and the pad is not inert — ``H_BSE``'s diagonal is a difference
of band energies, so a zero pad would place spurious transitions BELOW the
absorption onset.  The signed ``PAD_EPS_GUARD_RY`` sentinel, the padding
helper that writes it, and the masks and counts that name the physical block
are all here, together, because they are one convention and drifting them
apart is how the pad becomes visible in a spectrum.

``write_eigenvectors_stream`` is here for the same reason: the window it
declares in ``eigenvectors.h5`` is the resolved one, and the file's ``nv``/
``nc`` header fields have to name real bands that ``dipole.h5`` can be sliced
with.  The writer trims the mesh pad off by COUNT and refuses a declared
window narrower than the one that was solved.
"""
from __future__ import annotations

import os
from functools import lru_cache
from file_io.restart_bundle import apply_eqp_corrections
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from common.band_degeneracy import (DEFAULT_MODE, DEGENERACY_TOL_RY,
                                    check_band_window)
from common.units import RYD_TO_EV
from common.log import get_logger, message

log = get_logger(__name__)
_LOGGER = log     # the module logger, where a ``log`` parameter shadows it


def _log0(*a, **k):
    """Log a line at INFO.

    The band-window guard emits a four-line block through this sink.  The
    logging handlers know the rank (the main log is rank 0's, every rank keeps
    its own rank log), so there is no rank test here.  ``band_degeneracy``
    itself stays pure-numpy and jax-free, which is why the sink is injected
    here rather than living in the guard.
    """
    log.info(" ".join(str(part) for part in a))


# ═══════════════════════════════════════════════════════════════════════
#  The band-pad sentinel — why the ε pad is NOT zero
# ═══════════════════════════════════════════════════════════════════════
# A zero pad is inert for operators LINEAR or BILINEAR in the padded axis
# and a WRONG NUMBER for a diagonalisation.  Both cases are live on the
# BSE (c, v) band axes and they need DIFFERENT fills:
#
#   ψ pad rows -> EXACT ZERO.  Every kernel term (V and W) is bilinear in
#     ψ, so a zero-ψ pad band contributes exactly nothing and, critically,
#     couples the pad block to the physical block with EXACTLY zero
#     off-diagonal.  The pad block decouples; that is what makes the
#     sentinel below safe.
#
#   ε pad entries -> ±PAD_EPS_GUARD_RY.  ``H_BSE``'s diagonal is
#     ΔE(c,v,k) = ε_c(k,c) − ε_v(k,v) (``bse_ring_comm._apply_D_term``,
#     and the same construction in the (deleted) bse_serial / bse_simple /
#     w_omega_chain / bse_preconditioner).  With a ZERO ε pad the pad
#     transitions acquire diagonal energies
#         (c_pad, v_pad) -> 0 − 0        = 0
#         (c_pad, v_real)-> 0 − ε_v      = |ε_v|
#         (c_real, v_pad)-> ε_c − 0      = ε_c
#     and, because ΔE_physical = ε_c − ε_v = ε_c + |ε_v| is LARGER than
#     either of the mixed terms, every one of those spurious transitions
#     sits BELOW the true absorption onset.  An eigensolver asked for the
#     lowest excitons returns them.  Signing the pad ±guard puts every pad
#     transition at ΔE ≳ PAD_EPS_GUARD_RY instead, decoupled and outside
#     any physical window, so the padded modes are dropped BY COUNT
#     (n_cond_pad·n_val_pad − n_cond·n_val per k) and never by value.
#
# FINITE, and that is the constraint on the value.  These pad energies are
# KEPT: they are stored in the bundle as ``data['eps_c']``/``['eps_v']``,
# handed to every driver, and ``bse_preconditioner`` builds exactly a
# resolvent out of them, 1/(ΔE − λ + ε_shift).  So an absurd value is not
# free here the way it is on a pad that never leaves the function writing
# it (``psp/dft_operators.py`` uses 1e10 on ``T_diag``, an argsort basis
# for a selection); ``common/wfn_transforms.get_enk_bandrange`` pads band
# energies that DO flow downstream and gives this same reason for its
# finite ``max(real ε) + 1 Ry``.
#
# 1e3 Ry ≈ 13.6 keV is seven orders above the widest QP window this code
# will ever see and keeps a float32 leg's ΔE well inside single
# precision.  ``exciton_bands`` asserts the ε_v pad is below
# ``-0.5 * PAD_EPS_GUARD_RY``, i.e. that the loader signed it at all.
PAD_EPS_GUARD_RY = 1.0e3


def pad_zone_mask_np(n_cond, n_val, n_cond_pad, n_val_pad, nk, dtype=np.float64):
    """``(1, nc_pad, nv_pad, nk)`` 1.0 on physical transitions, 0.0 on pad.

    Host diagnostic mask, derived BY COUNT from the logical/padded
    extents the loader puts in the bundle — never by thresholding an
    energy. Production seeds use rectangular support counts or apply
    :func:`restrict_to_physical_transitions` inside their device program,
    so this full host array is not retained beside the Krylov space.

    Vectors built from ψ (dipoles, ``w_omega_chain``'s seed block) already
    have exact zeros there by the bilinearity above and need no mask.
    """
    mask = np.zeros((1, int(n_cond_pad), int(n_val_pad), int(nk)), dtype=dtype)
    mask[:, :int(n_cond), :int(n_val), :] = 1.0
    return mask


def pad_zone_mask(data, dtype=None):
    """:func:`pad_zone_mask_np` read off a loader bundle, as a jax array."""
    nk = int(data["nkx"]) * int(data["nky"]) * int(data["nkz"])
    if dtype is None:
        dtype = data["eps_c"].dtype
    return restrict_to_physical_transitions(
        jnp.ones((1, int(data["n_cond_pad"]), int(data["n_val_pad"]), nk), dtype=dtype),
        int(data["n_cond"]), int(data["n_val"]))


def restrict_to_physical_transitions(x, n_cond, n_val):
    """Zero mesh padding in ``(..., nc_pad, nv_pad, nk)`` by band counts.

    Apply inside the seed program: the two band predicates broadcast over
    k and all leading axes, without a host transition mask.
    """
    nc, nv = x.shape[-3:-1]
    if (any(not isinstance(n, (int, np.integer)) or isinstance(n, bool)
            for n in (n_cond, n_val)) or
            not (0 <= n_cond <= nc and 0 <= n_val <= nv)):
        raise ValueError('physical transition counts must be within padded band extents')
    physical = ((jnp.arange(nc)[:, None, None] < n_cond)
                & (jnp.arange(nv)[None, :, None] < n_val))
    return jnp.where(physical, x, jnp.zeros((), x.dtype))


def n_pad_transitions(data) -> int:
    """How many pair-basis entries are pad — the COUNT to drop by."""
    nk = int(data["nkx"]) * int(data["nky"]) * int(data["nkz"])
    return nk * (int(data["n_cond_pad"]) * int(data["n_val_pad"])
                 - int(data["n_cond"]) * int(data["n_val"]))


def _generate_kpts_grid(nkx: int, nky: int, nkz: int, shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Monkhorst-Pack style k-point grid in crystal coords [0, 1), C-order.

    Returns ``(nk, 3)``: the BSE's k-row order, k = (i + dk)/N with ``shift``
    kgrid.x's dk (``kgrid_fine_shift``; 0 for a Γ-centred grid).  Consumers:
    ``write_eigenvectors_stream`` and the QP-rotation frame check
    (``bse_qp_rotation.load_qp_rotation``).
    """
    dx, dy, dz = (float(s) for s in shift)
    kpts = []
    for ix in range(nkx):
        for iy in range(nky):
            for iz in range(nkz):
                kx = (ix + dx) / nkx
                ky = (iy + dy) / nky
                kz = (iz + dz) / nkz if nkz > 0 else 0.0
                kpts.append([kx, ky, kz])
    return np.array(kpts, dtype=np.float64)


#: mf_header/kpoints datasets indexed by k (``wfn.h5.spec``): they have no values
#: on a kgrid_fine grid, which no WFN describes.
_PER_K_BAND_DATA = ("ngk", "ifmin", "ifmax", "el", "occ")


def _copy_mf_header(f, wfn_path: str, fine_grid=None) -> None:
    """``mf_header`` of ``wfn_path`` into the open file ``f``, as BerkeleyGW's
    ``write_hdf5_mf_header`` puts WFN_fi's there.  ``fine_grid`` =
    ``(kpts (nk, 3), kgrid, shift)`` replaces the k-point list (``nrk``, ``rk``,
    ``w``, ``kgrid``, ``shift``) and drops :data:`_PER_K_BAND_DATA`."""
    from file_io.commit_state import open_h5_settled
    with open_h5_settled(wfn_path, "r") as src:
        src.copy(src["mf_header"], f, "mf_header")
    if fine_grid is None:
        return
    kpts, kgrid, shift = fine_grid
    kp = f["mf_header/kpoints"]
    for name in _PER_K_BAND_DATA + ("nrk", "rk", "w", "kgrid", "shift"):
        if name in kp:
            del kp[name]
    kp.create_dataset("nrk", data=np.int32(len(kpts)))
    kp.create_dataset("rk", data=np.asarray(kpts, np.float64))
    kp.create_dataset("w", data=np.full(len(kpts), 1.0 / len(kpts)))
    kp.create_dataset("kgrid", data=np.asarray(kgrid, np.int32))
    kp.create_dataset("shift", data=np.asarray(shift, np.float64))


def write_eigenvectors_stream(*args, **kwargs):
    """Canonical BGW ``eigenvectors.h5`` writer (unified in ``bse.bse_io``)."""
    from .bse_io import write_eigenvectors_stream as _impl
    return _impl(*args, **kwargs)




@lru_cache(maxsize=32)
def _deck_section_cached(path: str, mtime_ns: int, size: int) -> dict:
    import configparser
    from common.deck_toml import flatten_gw_bse_toml, is_toml_deck, load_toml_deck
    from gw.gw_config import _locate_input_blocks, _read_input_section
    with open(path) as fh:
        lines = fh.readlines()
    if is_toml_deck(path, "".join(lines)):
        section, _ = flatten_gw_bse_toml(load_toml_deck(path), path=path)
        return {key: str(section[key]) for key in section}
    start, end, kp_idx, kp_end = _locate_input_blocks(lines)
    if start is None:
        return {}
    try:
        section, _ = _read_input_section(end, kp_end, kp_idx, lines, start, path)
        return {key: section[key] for key in section}
    except configparser.Error as exc:
        raise ValueError(f"{path}: {exc}") from None


def deck_raw_values(input_file: str) -> dict:
    """The input file's ``key -> raw value string``, read as the GW side reads it.

    The section ``gw.gw_config.read_lorrax_input`` reads (``[cohsex]``, else the
    first), with its line rules: ``key = value``, ``key: value`` and BerkeleyGW's
    ``key value``, ``#`` inline comments, keys lower-cased; a repeated key is a
    refusal.  No typing or validation of the whole deck, so it is cheap and
    callable before the full parse; cached on the file's path, mtime and size.
    """
    st = os.stat(input_file)
    return _deck_section_cached(os.path.abspath(input_file), st.st_mtime_ns, st.st_size)


def _parse_wfn_path(input_file: str) -> str:
    """``wfn_file`` of the input file (:func:`deck_raw_values`), resolved against
    the file's directory; ``WFN.h5`` beside it when the key is absent."""

    input_dir = os.path.dirname(os.path.abspath(input_file))
    wfn_file = deck_raw_values(input_file).get("wfn_file", "WFN.h5").strip()
    if not os.path.isabs(wfn_file):
        wfn_file = os.path.join(input_dir, wfn_file)
    return wfn_file


def refuse_eqp_on_a_qp_wfn(input_file: str, eqp_file: str) -> None:
    """A QP WFN already carries its eigenvalues.  A second ladder is a defect.

    ``write_qp_wfn_h5`` produces a WFN.h5 whose ψ and E are a MATCHED PAIR:
    the rotated orbitals carry the QP eigenvalues that produced the rotation.
    ``eqp_corrections`` supplies a diagonal ladder written against **DFT band labels**,
    so applying it on top of a QP WFN discards the canonical eigenvalues and
    relabels the rotated orbitals with the mean-field ordering.  Every array
    keeps the right shape, so nothing downstream notices.

    Measured on the MoS2 run-82 parent smoke, JID 57269074 step ``.128``:
    ``00_lorrax_gw/exciton_parent_smoke.in:9`` selects ``WFN_qp.h5`` and the
    wrapper passes ``eqp_corrections = eqp1.dat``.  The existing shape guard in
    ``exciton_bands`` sees this ONLY when a ``kgrid_fine`` densification has
    already moved ψ to a different k axis; without densification the two
    tables are the same size and the overwrite is invisible.

    ASKED OF THE FILE, NOT OF ITS NAME.  The discriminator is the stamp
    ``file_io.qp_wfn`` writes, not the string ``_qp`` in a path — a filename
    is not a fact about contents, and this repo has paid for that reading
    before.  ``read_qp_wfn_stamp`` returning ``None`` means UNVERIFIABLE (a
    ``pw2bgw`` WFN, or one written before the stamp existed) and licenses
    nothing, so it does NOT refuse: an absence is a claim about what was
    searched.  Only a positive identification refuses.
    """
    from file_io.qp_wfn import refuse_conflicting_qp_state_sources
    wfn_path = _parse_wfn_path(input_file)
    refuse_conflicting_qp_state_sources(
        wfn_path=wfn_path, eqp_file=eqp_file)



class BseWindowOutsideZetaTrainingError(ValueError):
    """The BSE band window reaches bands whose pair densities ζ never fit."""


def assert_bse_window_in_zeta_training(header, band_lo, band_hi):
    """Refuse a BSE window ``[band_lo, band_hi)`` outside the ζ training set.

    The BSE reads every pair of its window: v×c for the exchange, v×v' and
    c×c' for the direct term.  The stored V and W represent a pair only if
    both bands lie in the intersection of the ζ-fit legs, L ∩ R.  The
    restart stamps the legs as ``zeta_fit_windows = (L0, L1, R0, R1)``;
    a bundle written before 2026-09-26 has no stamp and used
    L = (b0, b3), R = (b1, b4), so L ∩ R = [b1, b3) from ``band_window``.
    """
    stamp = header.get("zeta_fit_windows")
    if stamp is not None:
        l0, l1, r0, r1 = (int(v) for v in np.asarray(stamp).reshape(-1))
        source = f"the ζ-fit legs left=({l0}, {l1}), right=({r0}, {r1})"
    else:
        if header.get("band_window") is None:
            return
        b0, b1, b2, b3, b4 = (
            int(v) for v in np.asarray(header["band_window"]).reshape(-1))
        l0, l1, r0, r1 = b0, b3, b1, b4
        source = (f"the legacy ζ-fit legs left=({b0}, {b3}), "
                  f"right=({b1}, {b4}) (bundle predates the zeta_fit_windows "
                  f"stamp)")
    lo, hi = max(l0, r0), min(l1, r1)
    if int(band_lo) < lo or int(band_hi) > hi:
        raise BseWindowOutsideZetaTrainingError(
            f"BseWindowOutsideZetaTrainingError: the BSE band window "
            f"[{int(band_lo)}, {int(band_hi)}) leaves [{lo}, {hi}), the "
            f"bands on both legs of {source}.  Its v×v' or c×c' pair "
            f"densities were never fitted.  Narrow the BSE window, or rerun "
            f"the GW with nval/ncond covering it.")

def refuse_metallic_bse_wfn(
    wfn,
    *,
    where: str = "BSE",
    allow_metallic: bool = False,
) -> None:
    """Fail closed when a BSE or downfold consumer receives a metallic WFN.

    Stub/mock ``wfn`` objects that omit both ``occupations_are_exact_integer``
    and ``occs`` pass untouched so minimal unit-test stubs keep working.
    """
    if allow_metallic or wfn is None:
        return
    occ_int = getattr(wfn, "occupations_are_exact_integer", None)
    is_metal = False
    if occ_int is False:
        is_metal = True
    elif occ_int is None:
        occs = getattr(wfn, "occs", None)
        if occs is not None:
            from gw.gw_config import infer_material_class
            ifmax = getattr(wfn, "ifmax", None)
            is_metal = (infer_material_class(occs, ifmax=ifmax) == "metal")
    if is_metal:
        raise ValueError(
            f"GATE bse_metal_unsupported: {where} received a metallic WFN "
            "(fractional or k-varying integer occupations); want an insulating "
            "WFN with exact integer occupations across all k-points; "
            "why: integer-band BSE/downfold windows and insulating midgap E_F "
            "are invalid on metals."
        )


def resolve_n_occ(
    enk_full: np.ndarray,
    *,
    n_occ: Optional[int] = None,
    input_file: Optional[str] = None,
    fermi_energy: Optional[float] = None,
    wfn=None,
    mesh=None,
) -> int:
    """Determine n_occ (count of occupied bands) for BSE band slicing.

    Resolution order:

      1. **Explicit ``n_occ``** — caller knows; return as-is.
      2. **WFN.h5 ``ifmax``** via ``input_file`` (cohsex.in's ``wfn_file``
         entry). Reads ``mf_header/kpoints/ifmax`` directly — authoritative.
      3. **``mean_enk < fermi_energy``** if ``fermi_energy`` is explicitly
         passed (Ry). Caller's responsibility to pass a sane reference.

    Raises ``ValueError`` if none of the above resolves — there is
    deliberately no zero-argument auto-detect.  Guessing from the spectrum
    alone (``mean_enk < 0``, or the largest gap) is silently wrong wherever
    the pseudopotential reference puts the valence above zero, which is most
    QE setups including Si: it returns only the deepest semicore states.

    Parameters
    ----------
    enk_full : (nk, nb) ndarray (Ry) — DFT eigenvalues per k. Used only
        when ``fermi_energy`` is given as a hint.
    n_occ : int, optional — explicit bypass.
    input_file : str, optional — cohsex.in / nscf.in path. Its
        ``wfn_file`` entry is followed to a WFN.h5 to read ``ifmax``.
    fermi_energy : float, optional (Ry) — explicit Fermi-level hint.
    """
    if wfn is not None:
        refuse_metallic_bse_wfn(wfn, where="resolve_n_occ")
    elif n_occ is not None and input_file is not None:
        from file_io.commit_state import agreed_path_exists
        if agreed_path_exists(input_file, is_file=True, mesh=mesh):
            wfn_path = _parse_wfn_path(input_file)
            if agreed_path_exists(wfn_path, is_file=True, mesh=mesh):
                from ffi import _services
                _services.ensure_on_path()
                from wfn_loader import WfnLoader
                with WfnLoader(wfn_path, mesh=mesh) as w:
                    refuse_metallic_bse_wfn(w, where="resolve_n_occ")
    if n_occ is not None:
        return int(n_occ)
    if wfn is not None:
        return int(wfn.nelec)

    if input_file is not None:
        from ffi import _services
        _services.ensure_on_path()
        from file_io.commit_state import agreed_path_exists
        from wfn_loader import WfnLoader
        wfn_path = _parse_wfn_path(input_file)
        if agreed_path_exists(wfn_path, mesh=mesh):
            with WfnLoader(wfn_path, mesh=mesh) as w:
                refuse_metallic_bse_wfn(w, where="resolve_n_occ")
                return int(w.nelec)
        log.warning(f"  [resolve_n_occ] WFN.h5 not found at {wfn_path}; "
                    "trying fermi_energy hint next.",
                    extra=message(
                        id="resolve_n_occ_wfn_missing",
                        found=("WFN.h5", f"not found at {wfn_path}"),
                        needs="the occupied-band count from WFN.h5",
                        fix="set n_occ, or point wfn_file at an existing WFN.h5"))

    if fermi_energy is not None:
        mean_enk = np.asarray(np.mean(enk_full, axis=0))
        nb = mean_enk.size
        n_occ_hint = int(np.sum(mean_enk < fermi_energy))
        if 1 <= n_occ_hint <= nb - 1:
            return n_occ_hint

    raise ValueError(
        "Could not determine n_occ. Pass `n_occ=` explicitly, or "
        "`input_file=` pointing to a cohsex.in / nscf.in whose `wfn_file` "
        "resolves to a valid WFN.h5 (where `mf_header/kpoints/ifmax` "
        "gives the count of occupied bands authoritatively)."
    )




def apply_eqp_and_reslice_bands(
    restart_file: str,
    eqp_file: str,
    input_file: str,
    n_val: int,
    n_cond: int,
    n_occ: Optional[int],
    grid_x: int,
    grid_y: int,
    degeneracy_mode: str = DEFAULT_MODE,
    degeneracy_tol_ry: float = DEGENERACY_TOL_RY,
    *,
    enk_qp: Optional[np.ndarray] = None,
    wfn=None,
    mesh_xy=None,
) -> tuple[jax.Array, jax.Array, int]:
    """Apply BGW ``eqp1.dat`` corrections and re-slice the BSE band window.

    Reads ``enk_full`` from ``restart_file``, applies the eqp corrections, then
    RE-resolves n_occ on the CORRECTED energies (QP shifts can move the gap)
    before slicing ``n_val``/``n_cond`` bands around the new n_occ.  The
    valence/conduction energy axes are padded to multiples of (grid_y, grid_x)
    to match the loader's psi band axes.

    ``n_val``/``n_cond`` must be the loader-CLAMPED counts (``data['n_val']`` /
    ``data['n_cond']``), not raw CLI requests, or the slice can run out of
    bounds.  Single-sourced by the sharded eqp_corrections paths (bse_jax._preview_lanczos,
    absorption_haydock).

    Returns ``(eps_v_padded, eps_c_padded, n_occ_eff)``.
    """
    if enk_qp is None:
        from file_io.restart_bundle import read_metadata
        enk_full_np = read_metadata(restart_file)["energies"]
        enk_full_np = apply_eqp_corrections(
            enk_full_np, eqp_file, input_file=input_file,
            state_artifact_path=restart_file)
    else:
        enk_full_np = np.asarray(enk_qp)
    n_occ_eff = resolve_n_occ(enk_full_np, n_occ=n_occ, input_file=input_file, wfn=wfn)
    # Degeneracy guard, REPORT-ONLY here by construction.  The loader already
    # snapped the window on the DFT spectrum and ψ has been read at those
    # shapes; this function only re-derives ENERGIES, so widening now would
    # desynchronise eps from psi.  What is new at this seam is that the QP
    # shifts can open or close a near-degeneracy the DFT spectrum did not
    # have, and that is worth a warning even though it cannot be repaired
    # without re-reading ψ with a wider window.
    check_band_window(
        enk_full_np, n_occ_eff - n_val, n_occ_eff + n_cond,
        tol_ry=degeneracy_tol_ry, mode=degeneracy_mode,
        where="apply_eqp_and_reslice_bands (QP-corrected spectrum; re-run "
              "with a wider number_val_bands_fine/number_cond_bands_fine to repair)", log=_log0)
    val_idx = np.arange(n_occ_eff - n_val, n_occ_eff)
    cond_idx = np.arange(n_occ_eff, n_occ_eff + n_cond)
    eps_v_np = np.asarray(enk_full_np[:, val_idx], dtype=np.float64)
    eps_c_np = np.asarray(enk_full_np[:, cond_idx], dtype=np.float64)
    # Signed sentinel, as at the loader seam — this REPLACES data['eps_*'],
    # so a zero pad here would re-open the wrong-number path after eqp_corrections.
    pad_v = (-int(eps_v_np.shape[1])) % max(1, int(grid_y))
    pad_c = (-int(eps_c_np.shape[1])) % max(1, int(grid_x))
    if pad_v:
        eps_v_np = np.pad(eps_v_np, ((0, 0), (0, pad_v)), constant_values=-PAD_EPS_GUARD_RY)
    if pad_c:
        eps_c_np = np.pad(eps_c_np, ((0, 0), (0, pad_c)), constant_values=PAD_EPS_GUARD_RY)
    if mesh_xy is not None:
        from common.collectives import device_put_process_local
        from jax.sharding import NamedSharding, PartitionSpec as P
        rep = NamedSharding(mesh_xy, P())
        eps_v = device_put_process_local(np.ascontiguousarray(eps_v_np), rep)
        eps_c = device_put_process_local(np.ascontiguousarray(eps_c_np), rep)
    else:
        eps_v = jnp.asarray(eps_v_np)
        eps_c = jnp.asarray(eps_c_np)
    return eps_v, eps_c, n_occ_eff


def apply_eqp_to_bse_window(data, restart_file: str, eqp_file: str,
                            input_file: str, *, mesh_shape,
                            mesh_xy=None,
                            degeneracy_mode: str = DEFAULT_MODE,
                            degeneracy_tol_ry: float = DEGENERACY_TOL_RY,
                            log=_log0):
    """Put a loaded BSE window on quasiparticle energies; return ``E^QP``.

    Both legs of the pair basis move together, or ``D_Q = ε_c(k+Q) − ε_v(k)``
    mixes QP conduction with DFT valence. On the native grid this re-slices the stored leg,
    ``data["eps_v"]``/``data["eps_c"]``, on the corrected spectrum
    (:func:`apply_eqp_and_reslice_bands`, which re-resolves ``n_occ`` so a
    QP gap change cannot mis-slice), and returns the full-band
    ``(nk, nb)`` QP table for the caller's interpolated leg.  ``eqp_file``
    is the irreducible wedge or a full-zone file; ``apply_eqp_corrections``
    places it on the full BZ and refuses star-asymmetric QP shifts. A
    ``densified`` bundle already has matched fine-grid QP energies from the
    loader's htransform; keep those intact and return the coarse QP table
    only for the caller's separate shifted-leg htransform.

    Refuses (before touching ``data``) an eqp ladder on a QP WFN, whose ψ
    and E are already a matched pair (:func:`refuse_eqp_on_a_qp_wfn`), and
    energies rebuilt on a different k grid without the loader's densified
    bundle contract.
    """
    from file_io.restart_bundle import read_metadata
    refuse_eqp_on_a_qp_wfn(input_file, eqp_file)
    enk_dft = read_metadata(restart_file)["energies"]
    n_occ_in = resolve_n_occ(enk_dft, input_file=input_file)
    enk_qp = apply_eqp_corrections(
        enk_dft, eqp_file, input_file, state_artifact_path=restart_file)
    if mesh_xy is None:
        for _k in ("eps_v", "eps_c", "psi_c_X"):
            _sh = getattr(data.get(_k), "sharding", None)
            if getattr(_sh, "mesh", None) is not None:
                mesh_xy = _sh.mesh
                break
    if not data.get("densified", False):
        data["eps_v"], data["eps_c"], n_occ_qp = apply_eqp_and_reslice_bands(
            restart_file, eqp_file, input_file, int(data["n_val"]),
            int(data["n_cond"]), n_occ_in, int(mesh_shape[0]), int(mesh_shape[1]),
            degeneracy_mode=degeneracy_mode, degeneracy_tol_ry=degeneracy_tol_ry,
            enk_qp=enk_qp, mesh_xy=mesh_xy)
    if int(data["eps_c"].shape[0]) != int(data["psi_c_X"].shape[0]):
        raise ValueError(
            "eqp_corrections rebuilt energies on the native restart "
            f"grid ({int(data['eps_c'].shape[0])} k) after kgrid_fine "
            "had already densified the BSE wavefunctions to "
            f"{int(data['psi_c_X'].shape[0])} k.  This would mix coarse "
            "energies with fine-grid psi.  If wfn_file is WFN_qp.h5, "
            "remove eqp_corrections: that file already carries the canonical QP "
            "eigenvalues paired with its rotated wavefunctions.  A "
            "mean-field WFN plus diagonal eqp corrections needs the eqp "
            "ladder applied inside the htransform densification, not "
            "patched onto its output here.")
    if data.get("densified", False):
        n_occ_qp = resolve_n_occ(enk_qp, input_file=input_file)
    shift_ev = (enk_qp - enk_dft) * RYD_TO_EV
    log(f"  [eqp] {os.path.basename(eqp_file)}: n_occ={n_occ_qp}, "
        f"QP shifts min/max = {shift_ev.min():+.4f} / {shift_ev.max():+.4f} eV; "
        f"BSE runs on QUASIPARTICLE energies")
    return enk_qp


def require_valence_pad_guard(data) -> None:
    """Refuse a loaded window whose valence pad is not at the signed guard.

    The loader and :func:`apply_eqp_and_reslice_bands` write
    ``-PAD_EPS_GUARD_RY`` on the valence pad bands; a zero pad makes
    ``ΔE = ε_c − 0`` a spurious transition below every physical one.
    """
    n_val, nv_pad = int(data["n_val"]), int(data["n_val_pad"])
    if nv_pad <= n_val:
        return
    from common.collectives import gather_to_host
    eps_v_h = np.asarray(gather_to_host(data["eps_v"]))
    worst = float(np.max(eps_v_h[:, n_val:].real))
    if worst > -0.5 * PAD_EPS_GUARD_RY:
        raise ValueError(
            f"loader returned an unguarded valence pad — "
            f"max eps_v over the {nv_pad - n_val} pad bands is {worst:.3e} "
            f"Ry, expected <= {-0.5 * PAD_EPS_GUARD_RY:.3e}. A zero pad "
            f"here makes DeltaE = eps_c - 0 a spurious transition BELOW "
            f"every physical one. See bse_window.PAD_EPS_GUARD_RY.")
