"""Structured GW restart state machine, requested-output reconciliation, and startup checklist.

Replaces scattered per-stage restart file probes with ONE rank-0 metadata pass
(``rank0_read_payload`` + ``open_h5_settled``) that inspects:

  1. Preprocessing artifacts (``WFN.h5``, ``interp_points[_current].dat``,
     ``onebody.h5`` component groups or legacy standalone operator files).
  2. ISDF interaction tensors (``tmp/interactions.h5`` / legacy
     ``tmp/isdf_tensors_*.h5``), bare/screened V & W0 readiness, long-range
     channels, and 4c ``tmp/v_bispinor.h5``.
  3. Explicitly requested outputs (``write_zeta_file``, ``write_poles``,
     ``write_wfn_h5``, ``write_qsgw_datasets``, ``write_restart_tensors``) so
     ``restart = true`` NEVER silently skips generating a missing requested file
     (in particular ``restart = true``, ``write_zeta = true``, ``x_only``
     cleanly backfills ``tmp/zeta.h5`` without touching ``W0_qmunu``).
  4. Resumable checkpoints (QSGW ``tmp/sc_seed/sc_checkpoint.h5`` with legacy
     ``sc_seed/`` read fallback, tangential bank resume under
     ``tmp/screening/`` with legacy ``tmp/mpa/`` read fallback, one-shot Sigma
     checkpoint, and CD chunk checkpoint).
"""
from __future__ import annotations

from dataclasses import dataclass
import enum
import json
import os
from typing import Any

from common.report_blocks import heading, table_lines


class RestartMode(str, enum.Enum):
    """Canonical restart policy parsed from ``[gw] restart`` / ``[cohsex] restart``."""

    OFF = "off"
    ON = "on"
    AUTO = "auto"
    DO_PREPROCESSING = "do_preprocessing"


class DiskStatus(str, enum.Enum):
    DONE = "done"
    MISSING = "missing"
    PARTIAL = "partial"
    STALE = "stale/mismatch"
    NOT_NEEDED = "n/a"


class PlannedAction(str, enum.Enum):
    REUSE = "reuse"
    BUILT = "built"
    RESUME = "resume"
    WILL_RUN = "will run"
    BACKFILL = "will backfill"
    REBUILD = "will rebuild"
    SKIP = "skip"


@dataclass(frozen=True)
class ArtifactCheck:
    key: str
    label: str
    path: str | None
    disk_status: DiskStatus
    detail: str
    action: PlannedAction
    required: bool = True
    mismatch_reason: str | None = None


@dataclass(frozen=True)
class PreprocessingPlan:
    checks: tuple[ArtifactCheck, ...]
    need_interp_points_charge: bool
    need_interp_points_current: bool
    need_onebody_groups: tuple[str, ...]
    resolved_interp_points_charge: str | None
    resolved_interp_points_current: str | None
    resolved_onebody_path: str | None
    existing_onebody_groups: tuple[str, ...] = ()
    required_onebody_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class RestartPlan:
    mode: RestartMode
    do_preprocessing: bool
    checks: tuple[ArtifactCheck, ...]
    reuse_isdf_tensors: bool
    need_backfill_zeta_channels: tuple[int, ...]
    need_append_w0: bool
    reuse_tangential_model: str | None
    need_export_poles: bool
    resume_sigma_checkpoint: str | None
    resume_sc_checkpoint: tuple[str, int] | None
    resume_cd_checkpoint: tuple[str, str, int] | None
    need_write_wfn_qp: bool
    need_write_qsgw_datasets: bool
    fatal_errors: tuple[str, ...]


def parse_restart_mode(raw: Any) -> tuple[RestartMode, bool]:
    """Parse ``restart`` value into ``(RestartMode, do_preprocessing)``.

    Accepts booleans and case-insensitive strings:
      * ``false / no / off / 0 / fresh`` -> ``(OFF, False)``
      * ``true / yes / on / 1 / resume`` -> ``(ON, False)``
      * ``auto``                         -> ``(AUTO, False)``
      * ``do_preprocessing``             -> ``(DO_PREPROCESSING, True)``
    """
    if isinstance(raw, RestartMode):
        return raw, raw is RestartMode.DO_PREPROCESSING
    if isinstance(raw, bool):
        return (RestartMode.ON if raw else RestartMode.OFF), False
    tok = str(raw).strip().lower()
    if tok in ("", "false", "no", "off", "0", "fresh"):
        return RestartMode.OFF, False
    if tok in ("true", "yes", "on", "1", "resume"):
        return RestartMode.ON, False
    if tok == "auto":
        return RestartMode.AUTO, False
    if tok in ("do_preprocessing", "preprocess", "preprocessing"):
        return RestartMode.DO_PREPROCESSING, True
    raise ValueError(
        f"GATE restart_invalid_value: invalid restart = {raw!r}; "
        "want false, true, 'auto', or 'do_preprocessing'."
    )


def resolve_screening_dir(
    tmp_dir: str | os.PathLike,
    *,
    for_write: bool = False,
    mesh=None,
) -> str:
    """Return ``<tmp_dir>/screening`` (canonical 1.0) or legacy ``<tmp_dir>/mpa`` on resume."""
    base = os.fspath(tmp_dir)
    canon = os.path.join(base, "screening")
    if for_write:
        return canon
    legacy = os.path.join(base, "mpa")

    def _pick() -> tuple[str, bool]:
        try:
            if os.path.isdir(canon) and os.listdir(canon):
                return canon, False
        except OSError:
            pass
        try:
            if os.path.isdir(legacy) and os.listdir(legacy):
                return legacy, True
        except OSError:
            pass
        return canon, False

    if mesh is not None:
        from file_io.commit_state import rank0_read_payload
        chosen, is_legacy = rank0_read_payload(
            base, stage="gw.resolve_screening_dir", read=_pick, mesh=mesh,
        )
    else:
        chosen, is_legacy = _pick()
    if is_legacy:
        from file_io.paths import _note_legacy_file
        _note_legacy_file("tmp/mpa", "tmp/screening")
    return str(chosen)


def resolve_sc_seed_dir(
    run_dir: str | os.PathLike,
    *,
    for_write: bool = False,
    mesh=None,
) -> str:
    """Return ``<run_dir>/tmp/sc_seed`` (canonical 1.0) or legacy ``<run_dir>/sc_seed`` on resume."""
    base = os.fspath(run_dir)
    canon = os.path.join(base, "tmp", "sc_seed")
    if for_write:
        return canon
    legacy = os.path.join(base, "sc_seed")

    def _has_seed(d: str) -> bool:
        if not os.path.isdir(d):
            return False
        from file_io.paths import resolve_qp_rotations_path
        if os.path.isfile(os.path.join(d, "sc_checkpoint.h5")):
            return True
        if os.path.isfile(resolve_qp_rotations_path(d)):
            return True
        try:
            return bool(os.listdir(d))
        except OSError:
            return False

    def _pick() -> tuple[str, bool]:
        if _has_seed(canon):
            return canon, False
        if _has_seed(legacy):
            return legacy, True
        return canon, False

    if mesh is not None:
        from file_io.commit_state import rank0_read_payload
        chosen, is_legacy = rank0_read_payload(
            base, stage="gw.resolve_sc_seed_dir", read=_pick, mesh=mesh,
        )
    else:
        chosen, is_legacy = _pick()
    if is_legacy:
        from file_io.paths import _note_legacy_file
        _note_legacy_file("sc_seed", "tmp/sc_seed")
    return str(chosen)


def _short_path(path: str | None, base_dir: str) -> str:
    if not path:
        return "-"
    try:
        rel = os.path.relpath(path, base_dir)
        if not rel.startswith(".."):
            return rel
    except ValueError:
        pass
    return os.path.basename(path)


def _decode_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", "replace")
    return "" if val is None else str(val)


def _is_committed(h5) -> bool:
    from file_io.commit_state import COMMIT_STATE
    if COMMIT_STATE not in h5:
        return True
    try:
        return bool(int(h5[COMMIT_STATE][0]) == 1)
    except Exception:
        return False


def _probe_h5_group_fp(h5, grp) -> str:
    for src in (grp.attrs, h5.attrs):
        for k in ("prov_wfn_sha256", "wfn_fingerprint"):
            val = _decode_str(src.get(k, "")).strip()
            if val:
                return val
    return ""


def _probe_onebody_component_on_rank0(
    run_dir: str,
    explicit_path: str | None,
    *,
    component: str,
    legacy_name: str,
    wfn_fp: str | None,
    min_bands: int | None,
    strict_explicit: bool = False,
    dipole_want: dict[str, Any] | None = None,
    open_handles: dict[str, Any] | None = None,
) -> tuple[str | None, DiskStatus, str, str | None]:
    """Inspect one onebody component (preferring ``onebody.h5`` then legacy standalone file)."""
    from contextlib import nullcontext
    import h5py
    from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
    from file_io.paths import ONEBODY_FILENAME, resolve_input_path

    candidates: list[tuple[str, bool]] = []
    if explicit_path:
        exp_abs = resolve_input_path(run_dir, str(explicit_path))
        if strict_explicit or os.path.basename(exp_abs) != legacy_name or os.path.isfile(exp_abs):
            candidates.append((exp_abs, strict_explicit or os.path.basename(exp_abs) == ONEBODY_FILENAME))
    if not strict_explicit:
        ob_path = os.path.join(run_dir, ONEBODY_FILENAME)
        if all(p != ob_path for p, _ in candidates) and os.path.isfile(ob_path):
            candidates.append((ob_path, True))
        leg_path = os.path.join(run_dir, legacy_name)
        if all(p != leg_path for p, _ in candidates) and os.path.isfile(leg_path):
            candidates.append((leg_path, False))

    for path, _is_ob in candidates:
        if not os.path.isfile(path):
            continue
        try:
            real_p = os.path.realpath(path)
            if open_handles is not None:
                if real_p not in open_handles:
                    open_handles[real_p] = open_h5_settled(path, "r", settle_s=GUARD_SETTLE_S)
                cm = nullcontext(open_handles[real_p])
            else:
                cm = open_h5_settled(path, "r", settle_s=GUARD_SETTLE_S)
            with cm as h5:
                if not _is_committed(h5):
                    return path, DiskStatus.PARTIAL, "uncommitted write", "lorrax_io_committed != 1"
                is_grouped = component in h5 and isinstance(h5[component], h5py.Group)
                grp = h5[component] if is_grouped else h5
                if component == "kin_ion":
                    if "kin_ion" not in grp or not isinstance(grp["kin_ion"], h5py.Dataset):
                        if is_grouped:
                            return path, DiskStatus.PARTIAL, "missing kin_ion dataset", "missing kin_ion dataset"
                        continue
                    ds = grp["kin_ion"]
                    nb = int(ds.attrs.get("nb", ds.shape[-1]))
                    nk_s = int(ds.shape[0])
                    fp = _decode_str(ds.attrs.get("prov_wfn_sha256", ds.attrs.get("wfn_fingerprint", ""))).strip()
                    if not fp:
                        fp = _probe_h5_group_fp(h5, grp)
                    if wfn_fp and fp and fp != wfn_fp:
                        return path, DiskStatus.STALE, f"bands [1:{nb}] (WFN mismatch)", "WFN fingerprint mismatch"
                    if min_bands is not None and nb < int(min_bands):
                        return path, DiskStatus.STALE, f"bands [1:{nb}] < {int(min_bands)}", f"only {nb} bands (< {min_bands})"
                    tag = f"{os.path.basename(path)}:/kin_ion" if is_grouped else os.path.basename(path)
                    return path, DiskStatus.DONE, f"{nk_s} k, bands [1:{nb}] ({tag})", None

                if component == "dipole":
                    if "dipole_cart" not in grp:
                        if is_grouped:
                            return path, DiskStatus.PARTIAL, "missing dipole_cart", "missing dipole_cart"
                        continue
                    ds = grp["dipole_cart"]
                    nb = int(ds.shape[-1])
                    nk_s = int(ds.shape[1]) if ds.ndim >= 4 else 0
                    k_mode = _decode_str(
                        ds.attrs.get("k_storage", grp.attrs.get("k_storage", ""))
                    ).strip().lower()
                    fp = _probe_h5_group_fp(h5, grp)
                    if wfn_fp and fp and fp != wfn_fp:
                        return path, DiskStatus.STALE, f"bands [1:{nb}] (WFN mismatch)", "WFN fingerprint mismatch"
                    if min_bands is not None and nb < int(min_bands):
                        return path, DiskStatus.STALE, f"bands [1:{nb}] < {int(min_bands)}", f"only {nb} bands (< {min_bands})"
                    if dipole_want:
                        from file_io.dipole import prov_ne as _prov_ne
                        for k_want, v_want in dipole_want.items():
                            if v_want is None or k_want not in grp.attrs:
                                continue
                            v_got = grp.attrs[k_want]
                            if _prov_ne(v_got, v_want):
                                return (
                                    path,
                                    DiskStatus.STALE,
                                    f"bands [1:{nb}] ({k_want}={v_got} != {v_want})",
                                    f"{k_want} mismatch ({v_got} != {v_want})",
                                )
                    k_lbl = f"{nk_s} IBZ k" if k_mode == "ibz" else f"{nk_s} k"
                    return path, DiskStatus.DONE, f"{k_lbl}, bands [1:{nb}]", None

                if component == "parallel_transport":
                    has_vel_ref = bool(
                        int(grp["velocity_dft_from_dipole"][()])
                        if "velocity_dft_from_dipole" in grp
                        else grp.attrs.get("velocity_dft_from_dipole", 0)
                    )
                    has_pt = has_vel_ref or any(
                        k in grp for k in ("links_ibz", "velocity_dft_cart", "links", "velocity_dft")
                    )
                    if not has_pt:
                        continue
                    comp_val = grp["complete"][()] if "complete" in grp else grp.attrs.get("complete", 1)
                    conn_val = (
                        grp["connection_complete"][()]
                        if "connection_complete" in grp
                        else grp.attrs.get("connection_complete", 1)
                    )
                    if not bool(int(comp_val)) or not bool(int(conn_val)):
                        return path, DiskStatus.PARTIAL, "incomplete Berry links", "parallel_transport complete=0"
                    b1 = grp["band_stop"][()] if "band_stop" in grp else grp.attrs.get("band_stop", None)
                    nb = int(b1) if b1 is not None else None
                    if min_bands is not None and nb is not None and nb < int(min_bands):
                        return path, DiskStatus.STALE, f"bands [1:{nb}] < {int(min_bands)}", f"only {nb} bands"
                    det = f"bands [1:{nb}]" if nb else "complete"
                    return path, DiskStatus.DONE, det, None

                if component == "hall":
                    if "sigma_H_cart" not in grp:
                        if is_grouped:
                            return path, DiskStatus.PARTIAL, "missing sigma_H_cart", "missing sigma_H_cart"
                        continue
                    comp_val = grp["complete"][()] if "complete" in grp else grp.attrs.get("complete", 1)
                    if not bool(int(comp_val)):
                        return path, DiskStatus.PARTIAL, "incomplete Hall artifact", "hall complete=0"
                    return path, DiskStatus.DONE, "sigma_H_cart ready", None
        except Exception as exc:
            return path, DiskStatus.STALE, f"unreadable ({type(exc).__name__})", str(exc)

    return None, DiskStatus.MISSING, "not found", None


def probe_preprocessing_state(
    config,
    *,
    wfn,
    sym,
    mesh_xy=None,
    material_class: str | None = None,
) -> PreprocessingPlan:
    """Rank-0-broadcast probe of preprocessing artifacts before Stage 1.

    Inspects ``WFN.h5``, ``interp_points[_current].dat`` (or legacy
    ``centroids_frac_*.txt``), and ``onebody.h5`` component groups (or legacy
    ``kin_ion.h5``, ``dipole.h5``, ``parallel_transport.h5``, ``static_gauge_hall.h5``).
    """
    from file_io.commit_state import rank0_read_payload
    from file_io.onebody import resolve_onebody_path
    from file_io.paths import (
        INTERP_POINTS_CURRENT_FILENAME,
        INTERP_POINTS_FILENAME,
        ONEBODY_FILENAME,
        resolve_input_path,
        resolve_interp_points_path,
    )

    run_dir = str(getattr(config, "input_dir", ".") or ".")
    wfn_path = str(getattr(config.paths, "wfn_file", os.path.join(run_dir, "WFN.h5")))
    raw_ob = str(getattr(config.paths, "onebody_file", "") or "").strip()
    explicit_ob = resolve_input_path(run_dir, raw_ob) if raw_ob else None
    bispinor = bool(getattr(config, "bispinor", False))

    cmode = getattr(config, "compute_mode", None)
    if hasattr(cmode, "needs_screening"):
        needs_scr = bool(cmode.needs_screening)
    else:
        cmode_val = str(getattr(cmode, "value", cmode or "tangential")).strip().lower()
        needs_scr = cmode_val != "x_only"

    head_cfg = getattr(config, "head", None)
    scr_cfg = getattr(config, "screening", None)
    raw_hc = (
        getattr(head_cfg, "correction", getattr(head_cfg, "head_correction", "full"))
        if head_cfg is not None else "full"
    )
    head_on = needs_scr and str(getattr(raw_hc, "value", raw_hc)).strip().lower() != "off"
    head_overridden = (
        head_cfg is not None
        and getattr(head_cfg, "vhead", None) is not None
        and getattr(head_cfg, "whead_0freq", None) is not None
    )
    wcoul0_src = str(getattr(head_cfg, "wcoul0_source", "s_tensor") or "s_tensor").strip().lower()
    scr_src = str(getattr(scr_cfg, "source", "compute") or "compute").strip().lower()
    need_dipole = bool(
        head_on and not head_overridden and wcoul0_src == "s_tensor" and scr_src != "bgw_epsmat"
    )

    is_qsgw = str(
        getattr(getattr(config, "qp_solver", None), "value", getattr(config, "qp_solver", ""))
    ).strip().lower() == "self_consistent"
    raw_hu = getattr(getattr(config, "sc", None), "head_update", "auto")
    head_update = str(getattr(raw_hu, "value", raw_hu) or "auto").strip().lower()
    raw_keys = {str(k).strip().lower() for k in (getattr(config, "raw_input_keys", ()) or ())}
    # Before _apply_input_envelope promotes an unnamed QSGW sc_head_update='off'
    # to 'parallel_transport' (gw_config.py:2790), treat unnamed 'off' as needing PT
    # on multi-k grids, while honoring explicit head_update = 'off'/'dft_velocity'/'none'.
    hu_explicit = ("sc_head_update" in raw_keys) or (head_update not in ("off", "auto"))
    is_hybrid = False
    try:
        from file_io.hybrid_metadata import resolve_wfn_hybrid_metadata
        is_hybrid = bool(
            resolve_wfn_hybrid_metadata(wfn, mesh=mesh_xy, warn=False).is_hybrid
        )
    except (ImportError, OSError, AttributeError, ValueError) as exc:
        import logging
        logging.getLogger(__name__).debug(
            "  [restart_state] hybrid metadata probe skipped: %s", exc,
        )
        is_hybrid = False
    nk_full_hint = int(getattr(sym, "nk_tot", 2) or 2)
    need_pt = bool(
        need_dipole
        and nk_full_hint > 1
        and (
            (
                is_qsgw
                and (
                    head_update not in ("dft_velocity", "off", "none")
                    or (head_update == "off" and not hu_explicit)
                )
            )
            or is_hybrid
        )
    )

    exact_int_occ = bool(getattr(wfn, "occupations_are_exact_integer", True))
    if material_class is not None:
        mat_cls = str(material_class).strip().lower()
    elif not exact_int_occ:
        mat_cls = "metal"
    elif getattr(wfn, "occs", None) is not None:
        try:
            from .gw_config import infer_material_class
            mat_cls = infer_material_class(wfn.occs, ifmax=getattr(wfn, "ifmax", None))
        except Exception:
            mat_cls = "insulator"
    else:
        mat_cls = "insulator"
    nspin_ok = int(getattr(wfn, "nspin", 1) or 1) == 1
    has_hubbard_cfg = bool(
        str(getattr(config, "hubbard_input", "") or "").strip()
        or str(getattr(config, "hubbard_occupations", "") or "").strip()
        or str(getattr(config.paths, "hubbard_input", "") or "").strip()
        or str(getattr(config.paths, "hubbard_occupations", "") or "").strip()
        or getattr(wfn, "lda_plus_u", False)
        or getattr(wfn, "has_hubbard", False)
    )

    nb_kin = min(int(wfn.nbands), int(wfn.nelec) + int(getattr(config, "ncond", 0) or 0))
    nb_cfg = getattr(config, "nband", getattr(config, "number_bands", nb_kin))
    nb_head = min(int(wfn.nbands), max(nb_kin, int(nb_cfg or nb_kin)))
    wfn_fp = None
    try:
        from common.parallel_transport import wfn_fingerprint_collective
        if mesh_xy is not None:
            wfn_fp = wfn_fingerprint_collective(wfn, mesh=mesh_xy)
    except Exception:
        wfn_fp = None

    def _probe_r0() -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        kgrid_t = tuple(int(v) for v in list(wfn.kgrid)[:3])
        nk_ibz = int(getattr(sym, "nk_red", getattr(sym, "nk_ibz", 0)))
        checks.append(dict(
            key="wfn", label="Wavefunctions", path=wfn_path,
            disk_status=DiskStatus.DONE.value,
            detail=f"{kgrid_t[0]}x{kgrid_t[1]}x{kgrid_t[2]} ({nk_ibz} IBZ), {int(wfn.nbands)} bands",
            action=PlannedAction.REUSE.value, required=True, mismatch_reason=None,
        ))

        # Charge interpolation points
        c_exp = getattr(config.paths, "centroids_file", None)
        c_path = resolve_interp_points_path(run_dir, c_exp, current=False)
        need_c = not os.path.isfile(c_path)
        if not need_c:
            try:
                with open(c_path, encoding="utf-8", errors="replace") as fh:
                    n_rows = sum(1 for ln in fh if ln.strip() and not ln.lstrip().startswith("#"))
                if n_rows <= 0:
                    need_c = True
                    c_status, c_det, c_act = DiskStatus.STALE, "0 rows", PlannedAction.REBUILD
                else:
                    c_status, c_det, c_act = DiskStatus.DONE, f"{n_rows} points", PlannedAction.REUSE
            except OSError:
                need_c = True
                c_status, c_det, c_act = DiskStatus.STALE, "unreadable", PlannedAction.REBUILD
        else:
            c_status, c_det, c_act = DiskStatus.MISSING, "not found", PlannedAction.WILL_RUN
        checks.append(dict(
            key="interp_points", label="Interpolation points",
            path=(c_path if not need_c else os.path.join(run_dir, INTERP_POINTS_FILENAME)),
            disk_status=c_status.value, detail=c_det, action=c_act.value,
            required=True, mismatch_reason=None,
        ))

        # Current interpolation points (4c)
        need_cc = False
        cc_path: str | None = None
        if bispinor:
            cc_exp = getattr(config.paths, "centroids_file_current", None)
            cc_path = resolve_interp_points_path(run_dir, cc_exp, current=True)
            need_cc = not os.path.isfile(cc_path)
            if not need_cc:
                with open(cc_path, encoding="utf-8", errors="replace") as fh:
                    n_cc = sum(1 for ln in fh if ln.strip() and not ln.lstrip().startswith("#"))
                cc_status = DiskStatus.DONE if n_cc > 0 else DiskStatus.STALE
                need_cc = n_cc <= 0
                cc_det = f"{n_cc} points (4c)" if n_cc > 0 else "0 rows"
                cc_act = PlannedAction.REUSE if not need_cc else PlannedAction.REBUILD
            else:
                cc_status, cc_det, cc_act = DiskStatus.MISSING, "not found", PlannedAction.WILL_RUN
            checks.append(dict(
                key="interp_points_current", label="Current interp points",
                path=(cc_path if not need_cc else os.path.join(run_dir, INTERP_POINTS_CURRENT_FILENAME)),
                disk_status=cc_status.value, detail=cc_det, action=cc_act.value,
                required=True, mismatch_reason=None,
            ))

        has_hubbard = has_hubbard_cfg
        if bispinor and need_dipole and not has_hubbard:
            try:
                from psp.hubbard_ops import qe_dftu_declaration
                if qe_dftu_declaration(wfn):
                    has_hubbard = True
            except (ImportError, OSError, AttributeError, ValueError) as exc:
                import logging
                logging.getLogger(__name__).debug(
                    "  [restart_state] qe_dftu_declaration probe skipped: %s", exc,
                )
        need_hall = bool(
            bispinor and need_dipole and nspin_ok and exact_int_occ
            and mat_cls == "insulator" and not has_hubbard
        )

        # Expected dipole provenance stamps (matches check_dipole_provenance so
        # changing number_bands / nval / ncond / relativity triggers automatic
        # rebuild under do_preprocessing instead of crashing in GW head setup).
        _dip_want: dict[str, Any] = {}
        if need_dipole:
            try:
                from common.four_current_model import resolve_four_current_representation
                _fc_rep = resolve_four_current_representation(
                    bool(bispinor), getattr(config, "bispinor_gw", None)
                )
                _dip_bispinor = bool(_fc_rep.scalar_head_bispinor)
            except Exception:
                _dip_bispinor = None
            _dip_want = {
                "prov_nval": int(getattr(config, "nval", 0) or 0) or None,
                "prov_ncond": int(getattr(config, "ncond", 0) or 0) or None,
                "prov_nband": int(nb_cfg) if nb_cfg else None,
                "prov_bispinor": _dip_bispinor,
            }

        # One-body components (kin_ion, dipole, parallel_transport, optional hall).
        # Share a single settled HDF5 handle per distinct file path on rank 0
        # across resolve_onebody_path (via warm_onebody_cache_from_handle),
        # per-component inspection, and the extra-group scan so onebody.h5 is
        # opened at most ONCE per probe_preprocessing_state() call.
        need_ob: list[str] = []
        req_ob: list[str] = []
        existing_ob_ok: set[str] = set()
        stale_ob: set[str] = set()
        ob_resolved: str | None = explicit_ob
        default_ob_path = explicit_ob or os.path.join(run_dir, ONEBODY_FILENAME)
        open_handles: dict[str, Any] = {}
        try:
            from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
            from file_io.onebody import warm_onebody_cache_from_handle
            if os.path.isfile(default_ob_path):
                try:
                    _real_ob = os.path.realpath(default_ob_path)
                    _h5_ob = open_h5_settled(default_ob_path, "r", settle_s=GUARD_SETTLE_S)
                    open_handles[_real_ob] = _h5_ob
                    warm_onebody_cache_from_handle(default_ob_path, _h5_ob)
                except OSError:
                    pass
            for comp, label, exp_attr, leg_name, min_b, req in (
                ("kin_ion", "One-body: kin_ion", "kin_ion_file", "kin_ion.h5", nb_kin, True),
                ("dipole", "One-body: dipole", "dipole_file", "dipole.h5", nb_head, need_dipole),
                ("parallel_transport", "One-body: Berry links", "parallel_transport_file", "parallel_transport.h5", nb_kin, need_pt),
                ("hall", "One-body: static Hall", "static_gauge_hall_file", "static_gauge_hall.h5", nb_head, need_hall),
            ):
                if not req:
                    checks.append(dict(
                        key=f"onebody.{comp}", label=label, path=None,
                        disk_status=DiskStatus.NOT_NEEDED.value, detail="not required",
                        action=PlannedAction.SKIP.value, required=False, mismatch_reason=None,
                    ))
                    continue
                req_ob.append(comp)
                raw_comp_exp = getattr(config.paths, exp_attr, None) if exp_attr else None
                if raw_comp_exp and explicit_ob:
                    _raw_keys = getattr(config, "raw_input_keys", None)
                    if _raw_keys is not None:
                        _is_explicit_comp = exp_attr in _raw_keys
                    else:
                        _is_explicit_comp = (
                            os.path.normpath(str(raw_comp_exp))
                            != os.path.normpath(os.path.join(run_dir, leg_name))
                        )
                    comp_exp = raw_comp_exp if _is_explicit_comp else explicit_ob
                else:
                    comp_exp = raw_comp_exp or explicit_ob
                cand_p, _ = resolve_onebody_path(
                    run_dir, comp_exp, component=comp, legacy_name=leg_name, mesh=None,
                )
                found_p, st, det, bad = _probe_onebody_component_on_rank0(
                    run_dir, cand_p, component=comp, legacy_name=leg_name,
                    wfn_fp=wfn_fp, min_bands=min_b, strict_explicit=bool(explicit_ob),
                    dipole_want=(_dip_want if comp == "dipole" else None),
                    open_handles=open_handles,
                )
                if st is DiskStatus.DONE:
                    act = PlannedAction.REUSE
                    if found_p and (explicit_ob or os.path.basename(found_p) == ONEBODY_FILENAME):
                        ob_resolved = found_p
                        existing_ob_ok.add(comp)
                else:
                    need_ob.append(comp)
                    if st in (DiskStatus.STALE, DiskStatus.PARTIAL):
                        stale_ob.add(comp)
                    act = PlannedAction.WILL_RUN if st is DiskStatus.MISSING else PlannedAction.REBUILD
                checks.append(dict(
                    key=f"onebody.{comp}", label=label,
                    path=(found_p or default_ob_path),
                    disk_status=st.value, detail=det, action=act.value,
                    required=True, mismatch_reason=bad,
                ))

            # Also inspect onebody.h5 for any other valid committed groups (e.g. /hall or
            # optional groups already computed for the same WFN) so callers rebuilding or
            # upgrading onebody.h5 know the complete valid group set and never truncate them.
            ob_disk = default_ob_path
            if os.path.isfile(ob_disk):
                try:
                    import h5py
                    _real_disk = os.path.realpath(ob_disk)
                    if _real_disk not in open_handles:
                        open_handles[_real_disk] = open_h5_settled(
                            ob_disk, "r", settle_s=GUARD_SETTLE_S)
                    h5 = open_handles[_real_disk]
                    root_fp = _decode_str(
                        h5.attrs.get("wfn_fingerprint", h5.attrs.get("prov_wfn_sha256", ""))
                    ).strip()
                    fp_ok = (not wfn_fp) or (not root_fp) or (root_fp == wfn_fp)
                    if _is_committed(h5) and fp_ok:
                        for extra_c in ("kin_ion", "dipole", "parallel_transport", "hall"):
                            if extra_c in existing_ob_ok or extra_c in stale_ob or extra_c in need_ob:
                                continue
                            if extra_c not in h5 or not isinstance(h5[extra_c], h5py.Group):
                                continue
                            grp = h5[extra_c]
                            if extra_c == "kin_ion" and "kin_ion" in grp:
                                existing_ob_ok.add(extra_c)
                            elif extra_c == "dipole" and "dipole_cart" in grp:
                                existing_ob_ok.add(extra_c)
                            elif extra_c == "parallel_transport":
                                has_vel_ref = bool(
                                    int(grp["velocity_dft_from_dipole"][()])
                                    if "velocity_dft_from_dipole" in grp
                                    else grp.attrs.get("velocity_dft_from_dipole", 0)
                                )
                                has_pt = has_vel_ref or any(
                                    k in grp for k in ("links_ibz", "velocity_dft_cart", "links", "velocity_dft")
                                )
                                comp_val = grp["complete"][()] if "complete" in grp else grp.attrs.get("complete", 1)
                                conn_val = (
                                    grp["connection_complete"][()]
                                    if "connection_complete" in grp
                                    else grp.attrs.get("connection_complete", 1)
                                )
                                if has_pt and bool(int(comp_val)) and bool(int(conn_val)):
                                    existing_ob_ok.add(extra_c)
                            elif extra_c == "hall" and "sigma_H_cart" in grp:
                                existing_ob_ok.add(extra_c)
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    from common.log import get_logger
                    get_logger(__name__).debug(
                        "probe_preprocessing_state: skipping extra-group scan of %s (%s)",
                        ob_disk, exc,
                    )
        finally:
            for _h in open_handles.values():
                try:
                    _h.close()
                except (OSError, RuntimeError):
                    pass

        existing_ob = [
            c for c in ("kin_ion", "dipole", "parallel_transport", "hall")
            if c in existing_ob_ok
        ]

        return dict(
            checks=checks,
            need_c=need_c,
            need_cc=need_cc,
            need_ob=need_ob,
            existing_ob=existing_ob,
            req_ob=req_ob,
            c_path=None if need_c else c_path,
            cc_path=None if (not bispinor or need_cc) else cc_path,
            ob_path=ob_resolved,
        )

    raw = rank0_read_payload(run_dir, stage="gw.preprocess_probe", read=_probe_r0, mesh=mesh_xy)
    checks_t = tuple(
        ArtifactCheck(
            key=c["key"], label=c["label"], path=c["path"],
            disk_status=DiskStatus(c["disk_status"]), detail=c["detail"],
            action=PlannedAction(c["action"]), required=bool(c["required"]),
            mismatch_reason=c["mismatch_reason"],
        )
        for c in raw["checks"]
    )
    return PreprocessingPlan(
        checks=checks_t,
        need_interp_points_charge=bool(raw["need_c"]),
        need_interp_points_current=bool(raw["need_cc"]),
        need_onebody_groups=tuple(raw["need_ob"]),
        resolved_interp_points_charge=raw["c_path"],
        resolved_interp_points_current=raw["cc_path"],
        resolved_onebody_path=raw["ob_path"],
        existing_onebody_groups=tuple(raw["existing_ob"]),
        required_onebody_groups=tuple(raw["req_ob"]),
    )


def probe_restart_state(
    config,
    *,
    wfn,
    sym,
    meta,
    band_slices,
    centroid_basis,
    tensors_filename: str,
    tmp_dir: str,
    mesh_xy=None,
) -> RestartPlan:
    """Single rank-0-broadcast probe producing the complete :class:`RestartPlan`."""
    from file_io.commit_state import rank0_read_payload
    from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
    from file_io.paths import (
        INTERACTIONS_FILENAME,
        V_BISPINOR_FILENAME,
        resolve_interactions_path,
        resolve_qp_rotations_path,
        resolve_v_bispinor_path,
        resolve_zeta_path,
    )

    raw_restart = getattr(config, "restart_mode", None)
    if raw_restart is None:
        raw_restart = getattr(config, "restart", False)
    mode, mode_preproc = parse_restart_mode(raw_restart)
    do_preproc = bool(getattr(config, "do_preprocessing", False) or mode_preproc)

    run_dir = str(getattr(config, "input_dir", ".") or ".")
    n_rmu = int(getattr(meta, "n_rmu", 0) or 0)
    bispinor = bool(getattr(config, "bispinor", False))
    cmode = getattr(config, "compute_mode", None)
    cmode_val = str(getattr(cmode, "value", cmode or "tangential")).lower()
    needs_screening = cmode_val != "x_only"
    is_tangential = cmode_val == "tangential"
    is_cd = cmode_val == "cd"
    is_qsgw = str(getattr(getattr(config, "qp_solver", None), "value", getattr(config, "qp_solver", ""))).lower() == "self_consistent"

    write_tensors = bool(getattr(config, "write_restart_tensors", True))
    write_zeta = bool(getattr(config, "write_zeta_file", False))
    write_poles = bool(getattr(getattr(config, "debug", None), "write_poles", getattr(config, "write_poles", False)))
    write_wfn = bool(getattr(getattr(config, "debug", None), "write_wfn_h5", getattr(config, "write_wfn_h5", False)))
    write_qsgw = bool(getattr(getattr(config, "debug", None), "write_qsgw_datasets", getattr(config, "write_qsgw_datasets", False)))
    scr_cut = getattr(getattr(config, "head", None), "screened_coulomb_cutoff", None)
    bare_cut = getattr(getattr(config, "head", None), "bare_coulomb_cutoff", None) or float(getattr(wfn, "ecutwfc", 0.0) or 0.0)
    split_v_scr = scr_cut is not None and abs(float(scr_cut) - float(bare_cut)) > 1e-12
    sc_max_iter = int(getattr(getattr(config, "sc", None), "max_iter", 30) or 30)

    def _probe_r0() -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        fatal: list[str] = []
        want_reuse = mode in (RestartMode.ON, RestartMode.AUTO, RestartMode.DO_PREPROCESSING)
        strict_restart = mode is RestartMode.ON

        # 1. Interactions bundle (tmp/interactions.h5 or legacy tmp/isdf_tensors_<N>.h5)
        bundle_path = tensors_filename if os.path.isfile(tensors_filename) else resolve_interactions_path(tmp_dir, n_rmu=n_rmu)
        reuse_bundle = False
        need_append_w0 = False
        v_ready = False
        v_scr_ready = False
        w0_ready = False
        n_q_v = 0
        n_q_w0 = 0
        bundle_committed = False
        if os.path.isfile(bundle_path):
            try:
                with open_h5_settled(bundle_path, "r", settle_s=GUARD_SETTLE_S) as h5:
                    bundle_committed = _is_committed(h5)
                    if "V_qmunu" in h5:
                        v_ds = h5["V_qmunu"]
                        n_q_v = int(v_ds.shape[0])
                        v_ready = bool(v_ds.attrs.get("V_ready", True))
                    if "V_qmunu_scr" in h5:
                        v_scr_ready = (
                            bool(h5.attrs.get("V_scr_ready", False))
                            and bool(h5["V_qmunu_scr"].attrs.get("V_scr_ready", True))
                        )
                    if "W0_qmunu" in h5:
                        w_ds = h5["W0_qmunu"]
                        n_q_w0 = int(w_ds.shape[0])
                        w0_ready = bool(w_ds.attrs.get("W0_ready", False))
            except Exception as exc:
                bundle_committed = False
                if strict_restart:
                    fatal.append(f"unreadable restart bundle {bundle_path}: {exc}")

        if want_reuse:
            if bundle_committed and v_ready and (not split_v_scr or v_scr_ready):
                reuse_bundle = True
                v_status = DiskStatus.DONE
                v_action = PlannedAction.REUSE
                v_detail = f"V_q {n_q_v}/{n_q_v} q ready" + (", V_scr ready" if split_v_scr else "")
            elif os.path.isfile(bundle_path):
                v_status = DiskStatus.PARTIAL if not bundle_committed else DiskStatus.STALE
                v_action = PlannedAction.REBUILD
                v_detail = (
                    "uncommitted write" if not bundle_committed
                    else ("missing V_qmunu_scr for screened_coulomb_cutoff" if (split_v_scr and not v_scr_ready) else "V_ready=false")
                )
                if strict_restart:
                    fatal.append(f"{_short_path(bundle_path, run_dir)} cannot satisfy restart=true ({v_detail})")
            else:
                v_status = DiskStatus.MISSING
                v_action = PlannedAction.WILL_RUN
                v_detail = "not present"
                if strict_restart:
                    fatal.append(f"restart=true requested, but {INTERACTIONS_FILENAME} is absent in {tmp_dir}")
        else:
            v_status = DiskStatus.DONE if (bundle_committed and v_ready) else DiskStatus.MISSING
            v_action = PlannedAction.WILL_RUN if write_tensors else PlannedAction.SKIP
            v_detail = "fresh run (restart=false)"

        checks.append(dict(
            key="interactions.V_q", label="ISDF V_q & psi_parent",
            path=bundle_path, disk_status=v_status.value,
            detail=v_detail, action=v_action.value, required=True, mismatch_reason=None,
        ))

        if needs_screening:
            if reuse_bundle and w0_ready:
                w_st, w_act, w_det = DiskStatus.DONE, PlannedAction.REUSE, f"W0_q {n_q_w0}/{n_q_w0} q ready"
            elif reuse_bundle and not w0_ready:
                need_append_w0 = write_tensors
                w_st = DiskStatus.MISSING
                w_act = PlannedAction.WILL_RUN
                w_det = "W0_ready=false (will compute & append W0)" if write_tensors else "W0_ready=false (in memory)"
            else:
                w_st = DiskStatus.DONE if w0_ready else DiskStatus.MISSING
                w_act = PlannedAction.WILL_RUN
                w_det = "not present"
            checks.append(dict(
                key="interactions.W0_q", label="ISDF W0_q & W0_lr",
                path=bundle_path, disk_status=w_st.value, detail=w_det,
                action=w_act.value, required=True, mismatch_reason=None,
            ))

        # 2. Bispinor V file (4c)
        if bispinor:
            vbi_path = resolve_v_bispinor_path(tmp_dir)
            vbi_ok = False
            if os.path.isfile(vbi_path):
                try:
                    with open_h5_settled(vbi_path, "r", settle_s=GUARD_SETTLE_S) as h5:
                        vbi_ok = _is_committed(h5)
                except Exception:
                    vbi_ok = False
            if reuse_bundle and vbi_ok:
                vb_st, vb_act, vb_det = DiskStatus.DONE, PlannedAction.REUSE, "committed"
            elif strict_restart and not vbi_ok:
                vb_st, vb_act, vb_det = DiskStatus.MISSING, PlannedAction.REBUILD, f"{V_BISPINOR_FILENAME} missing/uncommitted"
                fatal.append(f"restart=true bispinor requires committed {vbi_path}")
            else:
                vb_st = DiskStatus.DONE if vbi_ok else DiskStatus.MISSING
                vb_act = PlannedAction.WILL_RUN
                vb_det = "4-current bare Coulomb tiles"
            checks.append(dict(
                key="interactions.v_bispinor", label="4c bare Coulomb V_q",
                path=vbi_path, disk_status=vb_st.value, detail=vb_det,
                action=vb_act.value, required=True, mismatch_reason=None,
            ))

        # 3. Zeta file(s) — ALWAYS reconcile explicit write_zeta_file = True!
        backfill_channels: list[int] = []
        channels = (0, 1, 2, 3) if bispinor else (0,)
        if write_zeta:
            done_chs = 0
            for ch in channels:
                zp = resolve_zeta_path(tmp_dir, mu_l=ch)
                z_ok = False
                if os.path.isfile(zp):
                    try:
                        with open_h5_settled(zp, "r", settle_s=GUARD_SETTLE_S) as h5:
                            z_ok = (
                                _is_committed(h5)
                                and "isdf_header/zeta_is_done" in h5
                                and bool(h5["isdf_header/zeta_is_done"][()])
                            )
                    except Exception:
                        z_ok = False
                if z_ok:
                    done_chs += 1
                else:
                    backfill_channels.append(ch)
            z0_path = resolve_zeta_path(tmp_dir, mu_l=0)
            if not backfill_channels:
                z_st, z_act = DiskStatus.DONE, PlannedAction.REUSE
                z_det = f"{done_chs}/{len(channels)} channel(s) committed"
            elif reuse_bundle:
                z_st = DiskStatus.PARTIAL if done_chs > 0 else DiskStatus.MISSING
                z_act = PlannedAction.BACKFILL
                z_det = f"{done_chs}/{len(channels)} done; requested by write_zeta=true"
            else:
                z_st = DiskStatus.PARTIAL if done_chs > 0 else DiskStatus.MISSING
                z_act = PlannedAction.WILL_RUN
                z_det = "requested by write_zeta=true"
            checks.append(dict(
                key="zeta", label="ISDF zeta basis", path=z0_path,
                disk_status=z_st.value, detail=z_det, action=z_act.value,
                required=True, mismatch_reason=None,
            ))
        else:
            checks.append(dict(
                key="zeta", label="ISDF zeta basis", path=None,
                disk_status=DiskStatus.NOT_NEEDED.value,
                detail="write_zeta=false (default)", action=PlannedAction.SKIP.value,
                required=False, mismatch_reason=None,
            ))

        # 4. Tangential screening & poles export (tmp/screening/, legacy tmp/mpa/ fallback on resume)
        reuse_tang: str | None = None
        need_export_poles = False
        if is_tangential:
            scr_dir = resolve_screening_dir(tmp_dir, for_write=(not want_reuse))
            lbl = "sc_iter0000" if is_qsgw else "oneshot"
            t_dir = os.path.join(scr_dir, f"{lbl}_tangential")
            model_h5 = os.path.join(t_dir, "model.h5")
            bank_rec = os.path.join(t_dir, "bank_receipt.json")
            if want_reuse and os.path.isfile(model_h5):
                reuse_tang = "committed"
                t_st, t_act, t_det = DiskStatus.DONE, PlannedAction.REUSE, "committed tangential model"
            elif want_reuse and os.path.isfile(bank_rec):
                reuse_tang = "bank_resume"
                t_st, t_act, t_det = DiskStatus.PARTIAL, PlannedAction.RESUME, "bank done; constructor pending"
            else:
                t_st = DiskStatus.DONE if os.path.isfile(model_h5) else DiskStatus.MISSING
                t_act = PlannedAction.WILL_RUN
                t_det = "not present"
            checks.append(dict(
                key="screening.tangential", label="Tangential screening",
                path=t_dir, disk_status=t_st.value, detail=t_det,
                action=t_act.value, required=True, mismatch_reason=None,
            ))
            if write_poles:
                poles_h5 = os.path.join(scr_dir, f"{lbl}_poles.h5")
                p_ok = os.path.isfile(poles_h5)
                need_export_poles = (not p_ok) or (not want_reuse)
                checks.append(dict(
                    key="screening.poles", label="Poles export", path=poles_h5,
                    disk_status=(DiskStatus.DONE.value if p_ok else DiskStatus.MISSING.value),
                    detail=("committed" if p_ok else "requested by write_poles=true"),
                    action=(PlannedAction.REUSE.value if (p_ok and want_reuse) else PlannedAction.WILL_RUN.value),
                    required=True, mismatch_reason=None,
                ))

        # 5. Checkpoints: SC (tmp/sc_seed/, legacy sc_seed/ fallback on resume), one-shot sigma, CD
        resume_sc: tuple[str, int] | None = None
        if is_qsgw:
            sc_seed_dir = resolve_sc_seed_dir(run_dir, for_write=(not want_reuse))
            sc_ckpt = os.path.join(sc_seed_dir, "sc_checkpoint.h5")
            sc_seed_rot = resolve_qp_rotations_path(sc_seed_dir)
            if want_reuse and os.path.isfile(sc_ckpt) and os.path.isfile(sc_seed_rot):
                done_maps = 0
                try:
                    with open_h5_settled(sc_ckpt, "r", settle_s=GUARD_SETTLE_S) as h5:
                        if "res" in h5:
                            done_maps = max(0, int(h5["res"].shape[0]) - 1)
                except Exception:
                    done_maps = 0
                resume_sc = (sc_seed_rot, done_maps)
                checks.append(dict(
                    key="checkpoint.sc", label="QSGW SC checkpoint", path=sc_ckpt,
                    disk_status=DiskStatus.PARTIAL.value,
                    detail=f"map {done_maps}/{sc_max_iter} (Anderson history present)",
                    action=PlannedAction.RESUME.value, required=False, mismatch_reason=None,
                ))

        resume_sigma: str | None = None
        if is_tangential and not is_qsgw:
            grid_dbg = bool(getattr(getattr(config, "debug", None), "sigma_omega_grid_debug", False))
            sig_ckpt = os.path.join(
                tmp_dir,
                "sigma_checkpoint_oneshot.h5" if grid_dbg else "sigma_checkpoint_oneshot_on_shell.h5",
            )
            if want_reuse and os.path.isfile(sig_ckpt):
                resume_sigma = sig_ckpt
                checks.append(dict(
                    key="checkpoint.sigma", label="One-shot Sigma ckpt", path=sig_ckpt,
                    disk_status=DiskStatus.DONE.value, detail="sweep checkpoint present",
                    action=PlannedAction.RESUME.value, required=False, mismatch_reason=None,
                ))

        resume_cd: tuple[str, str, int] | None = None
        if is_cd:
            cd_ckpt = os.path.join(tmp_dir, "cd_checkpoint.h5")
            if want_reuse and os.path.isfile(cd_ckpt):
                axis_s, next_c = "imag", 0
                try:
                    with open_h5_settled(cd_ckpt, "r", settle_s=GUARD_SETTLE_S) as h5:
                        axis_s = _decode_str(h5.attrs.get("axis", "imag"))
                        next_c = int(h5.attrs.get("ic", 0))
                except (OSError, KeyError, ValueError, TypeError):
                    axis_s, next_c = "imag", 0
                resume_cd = (cd_ckpt, axis_s, next_c)
                checks.append(dict(
                    key="checkpoint.cd", label="CD Sigma checkpoint", path=cd_ckpt,
                    disk_status=DiskStatus.PARTIAL.value,
                    detail=f"{axis_s} chunk {next_c}",
                    action=PlannedAction.RESUME.value, required=False, mismatch_reason=None,
                ))

        # 6. Terminal requested outputs (WFN_qp.h5, write_qsgw_datasets)
        if write_wfn:
            wfn_qp = os.path.join(run_dir, "WFN_qp.h5")
            checks.append(dict(
                key="output.wfn_qp", label="QP wavefunctions", path=wfn_qp,
                disk_status=(DiskStatus.DONE.value if os.path.isfile(wfn_qp) else DiskStatus.MISSING.value),
                detail="requested by write_wfn=true",
                action=PlannedAction.WILL_RUN.value, required=True, mismatch_reason=None,
            ))
        if write_qsgw:
            sig_h5 = str(getattr(config.paths, "sigma_omega_h5_file", os.path.join(run_dir, "sigma_mnk.h5")))
            checks.append(dict(
                key="output.qsgw_datasets", label="QSGW sigma datasets", path=sig_h5,
                disk_status=(DiskStatus.DONE.value if os.path.isfile(sig_h5) else DiskStatus.MISSING.value),
                detail="requested by write_qsgw_datasets=true",
                action=PlannedAction.WILL_RUN.value, required=True, mismatch_reason=None,
            ))

        return dict(
            checks=checks,
            reuse_bundle=reuse_bundle,
            backfill_channels=backfill_channels,
            need_append_w0=need_append_w0,
            reuse_tang=reuse_tang,
            need_export_poles=need_export_poles,
            resume_sigma=resume_sigma,
            resume_sc=(list(resume_sc) if resume_sc is not None else None),
            resume_cd=(list(resume_cd) if resume_cd is not None else None),
            fatal=fatal,
        )

    raw = rank0_read_payload(run_dir, stage="gw.restart_state.probe", read=_probe_r0, mesh=mesh_xy)
    checks_t = tuple(
        ArtifactCheck(
            key=c["key"], label=c["label"], path=c["path"],
            disk_status=DiskStatus(c["disk_status"]), detail=c["detail"],
            action=PlannedAction(c["action"]), required=bool(c["required"]),
            mismatch_reason=c["mismatch_reason"],
        )
        for c in raw["checks"]
    )
    rsc = raw["resume_sc"]
    rcd = raw["resume_cd"]
    return RestartPlan(
        mode=mode,
        do_preprocessing=do_preproc,
        checks=checks_t,
        reuse_isdf_tensors=bool(raw["reuse_bundle"]),
        need_backfill_zeta_channels=tuple(int(c) for c in raw["backfill_channels"]),
        need_append_w0=bool(raw["need_append_w0"]),
        reuse_tangential_model=raw["reuse_tang"],
        need_export_poles=bool(raw["need_export_poles"]),
        resume_sigma_checkpoint=raw["resume_sigma"],
        resume_sc_checkpoint=(None if rsc is None else (str(rsc[0]), int(rsc[1]))),
        resume_cd_checkpoint=(None if rcd is None else (str(rcd[0]), str(rcd[1]), int(rcd[2]))),
        need_write_wfn_qp=write_wfn,
        need_write_qsgw_datasets=write_qsgw,
        fatal_errors=tuple(str(e) for e in raw["fatal"]),
    )


def _render_checklist(title: str, checks: tuple[ArtifactCheck, ...], *, base_dir: str = ".") -> list[str]:
    headers = ("Artifact", "Path", "Status", "Action", "Details")
    rows = [
        (
            c.label,
            _short_path(c.path, base_dir),
            c.disk_status.value,
            c.action.value,
            c.detail,
        )
        for c in checks
    ]
    widths = [
        max([len(headers[i]), *(len(r[i]) for r in rows)]) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    return heading(title) + table_lines(headers, rows, widths=widths, align="lllll")


def preprocessing_summary_checks(
    pre_plan: PreprocessingPlan,
    *,
    charge_rec: dict[str, Any] | None = None,
    current_rec: dict[str, Any] | None = None,
    onebody_rec: Any = None,
) -> tuple[ArtifactCheck, ...]:
    """Build concise post-preprocessing rows to fold into the single ``RESTART CHECKLIST``."""
    out: list[ArtifactCheck] = []
    by_key = {c.key: c for c in pre_plan.checks}

    c_chk = by_key.get("interp_points")
    if charge_rec is not None:
        dt = float(charge_rec.get("elapsed_s", 0.0))
        out.append(ArtifactCheck(
            key="interp_points",
            label="Interpolation points",
            path=str(charge_rec.get("path") or (c_chk.path if c_chk else None)),
            disk_status=DiskStatus.DONE,
            action=PlannedAction.BUILT,
            detail=f"{int(charge_rec['n_points'])} points ({dt:.1f} s)",
        ))
    elif c_chk is not None:
        out.append(c_chk)

    cc_chk = by_key.get("interp_points_current")
    if current_rec is not None:
        dt = float(current_rec.get("elapsed_s", 0.0))
        out.append(ArtifactCheck(
            key="interp_points_current",
            label="Current interp points",
            path=str(current_rec.get("path") or (cc_chk.path if cc_chk else None)),
            disk_status=DiskStatus.DONE,
            action=PlannedAction.BUILT,
            detail=f"{int(current_rec['n_points'])} points ({dt:.1f} s)",
        ))
    elif cc_chk is not None:
        out.append(cc_chk)

    # Collapse kin_ion / dipole / parallel_transport into one tight One-body row.
    ob_chks = [
        c for c in pre_plan.checks
        if c.key.startswith("onebody.") and c.disk_status is not DiskStatus.NOT_NEEDED
    ]
    if onebody_rec is not None:
        comps = list(getattr(onebody_rec, "components_written", ()) or ())
        reused = [
            c.key.split(".", 1)[1]
            for c in ob_chks
            if c.disk_status is DiskStatus.DONE and c.key.split(".", 1)[1] not in comps
        ]
        all_comps = reused + comps
        dt = float(getattr(onebody_rec, "elapsed_s", 0.0))
        out.append(ArtifactCheck(
            key="onebody",
            label="One-body operators",
            path=str(getattr(onebody_rec, "out_path", None) or (ob_chks[0].path if ob_chks else None)),
            disk_status=DiskStatus.DONE,
            action=PlannedAction.BUILT,
            detail=f"{', '.join(all_comps)} ({dt:.1f} s)" if all_comps else f"{dt:.1f} s",
        ))
    elif ob_chks:
        comps = [c.key.split(".", 1)[1] for c in ob_chks]
        all_done = all(c.disk_status is DiskStatus.DONE for c in ob_chks)
        ob_path = pre_plan.resolved_onebody_path or ob_chks[0].path
        out.append(ArtifactCheck(
            key="onebody",
            label="One-body operators",
            path=ob_path,
            disk_status=(DiskStatus.DONE if all_done else DiskStatus.MISSING),
            action=(PlannedAction.REUSE if all_done else PlannedAction.WILL_RUN),
            detail=", ".join(comps),
        ))
    return tuple(out)


def format_restart_checklist(
    plan: RestartPlan,
    *,
    base_dir: str = ".",
    preprocessing_checks: tuple[ArtifactCheck, ...] = (),
    include_skipped: bool = False,
) -> list[str]:
    """Render one crisp aligned ``RESTART CHECKLIST`` table for ``gw.out``."""
    combined = list(preprocessing_checks) + [
        c for c in plan.checks
        if include_skipped or (
            c.disk_status is not DiskStatus.NOT_NEEDED
            and c.action is not PlannedAction.SKIP
        )
    ]
    return _render_checklist(
        f"RESTART CHECKLIST (mode = {plan.mode.value})",
        tuple(combined),
        base_dir=base_dir,
    )


def format_preprocessing_checklist(plan: PreprocessingPlan, *, base_dir: str = ".") -> list[str]:
    """Render a crisp aligned ``PREPROCESSING CHECKLIST`` table for ``gw.out``."""
    return _render_checklist(
        "PREPROCESSING CHECKLIST (do_preprocessing)",
        plan.checks,
        base_dir=base_dir,
    )


def restart_plan_summary_json(plan: RestartPlan) -> str:
    """Compact deterministic JSON summary for logs/diagnostics."""
    return json.dumps({
        "mode": plan.mode.value,
        "do_preprocessing": plan.do_preprocessing,
        "reuse_isdf_tensors": plan.reuse_isdf_tensors,
        "need_backfill_zeta_channels": list(plan.need_backfill_zeta_channels),
        "need_append_w0": plan.need_append_w0,
        "reuse_tangential_model": plan.reuse_tangential_model,
        "need_export_poles": plan.need_export_poles,
        "resume_sc_checkpoint": plan.resume_sc_checkpoint,
        "resume_cd_checkpoint": plan.resume_cd_checkpoint,
        "fatal_errors": list(plan.fatal_errors),
    }, sort_keys=True)
