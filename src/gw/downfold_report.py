"""Rank-zero scientific report and host-only preflight for ``gw.downfold_cli``.

Matches LORRAX's 92-column production report standard: header, RESOURCES,
pre-flight MEMORY PLAN (from a fast host-only HDF5 header read before any
device work), INPUT PARAMETERS, five ``[i/5]`` stages, RESULTS (with
compression ratio, rank/conditioning, ``W0_lr``/head-wing status, optional
``eps_W``, and the parent-vs-child BSE validation recipe), grouped TIMING,
WARNINGS, OUTPUT FILES AND INPUTS, and the closing status banner.

This module is pure L1 presentation + host header inspection (ZERO JAX imports).
"""
from __future__ import annotations

import os
import re
from typing import Any

from common import report_blocks as blocks
from common.preprocessing_output import ScientificProductionReport, kv_block_lines

__all__ = [
    "DOWNFOLD_STAGES",
    "DownfoldProductionReport",
    "downfold_file_rows",
    "peek_downfold_memory_inputs",
    "run_dir_of",
]

_MULT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*x\s*$", re.IGNORECASE)

#: Major timing table rows matching the five ``StageSequence(5)`` phases.
DOWNFOLD_STAGES = (
    ("Parent metadata & symmetry", "downfold.stage_meta"),
    ("Fit-window wavefunctions", "downfold.stage_psi_win"),
    ("Small ISDF basis selection", "downfold.stage_small_basis"),
    ("1-q Q_ibz overlap transfer", "downfold.stage_transfer"),
    ("Child bundle & BSE deck", "downfold.stage_finalize"),
)


def run_dir_of(h5_path: str) -> str:
    """``<run>/tmp/interactions.h5`` (or legacy ``isdf_tensors_<mu>.h5``) -> ``<run>``; else its dir."""
    d = os.path.dirname(os.path.abspath(h5_path))
    return os.path.dirname(d) if os.path.basename(d) == "tmp" else d


def _resolve_restart_file_host(path: str) -> str:
    """Host-only locator delegating to :func:`gw.downfold_run.resolve_restart_file`."""
    from gw.downfold_run import resolve_restart_file

    return resolve_restart_file(path, local_only=True)


def peek_downfold_memory_inputs(cfg: Any) -> dict[str, Any]:
    """Fast host-only HDF5 header read of ``source_restart`` for pre-flight MEMORY PLAN.

    Performs zero JAX work and zero collectives; call on rank 0 only.
    """
    import json
    import numpy as np
    from file_io.centroids import count_centroid_rows
    from file_io.commit_state import assert_committed, open_h5_settled
    from file_io.qp_wfn import QP_STATE_SOURCE_DATASET, _validate_qp_state_source

    src = _resolve_restart_file_host(cfg.source_restart)
    with open_h5_settled(src, "r") as fh:
        assert_committed(fh, path=src)
        mu_large = (
            int(np.asarray(fh["n_rmu_logical"])[()])
            if "n_rmu_logical" in fh
            else int(fh["V_qmunu"].shape[-1])
        )
        nq_disk = int(fh["V_qmunu"].shape[0])
        psi_shape = tuple(int(s) for s in fh["psi_parent_y"].shape)
        nk_parent, nb_parent, nspinor = psi_shape[0], psi_shape[1], psi_shape[2]
        if "kgrid" in fh:
            kgrid = tuple(int(v) for v in np.asarray(fh["kgrid"])[:3])
            nk_tot = int(kgrid[0] * kgrid[1] * kgrid[2])
        elif "enk_full" in fh:
            nk_tot = int(fh["enk_full"].shape[0])
            kgrid = (nk_tot, 1, 1)
        else:
            nk_tot = nk_parent
            kgrid = (nk_parent, 1, 1)
        n_occ = (
            int(np.asarray(fh["band_window"])[2])
            if "band_window" in fh and len(fh["band_window"]) >= 3
            else None
        )
        has_w0_lr = bool("W0_lr" in fh)
        raw_qs = fh["V_qmunu"].attrs.get("q_storage")
        if isinstance(raw_qs, bytes):
            raw_qs = raw_qs.decode("utf-8", "replace")
        q_storage = (
            str(raw_qs)
            if raw_qs is not None
            else ("ibz" if nq_disk < nk_tot else "full_bz")
        )
        qp_rec = None
        if QP_STATE_SOURCE_DATASET in fh:
            raw_qp = fh[QP_STATE_SOURCE_DATASET][()]
            payload_qp = raw_qp if isinstance(raw_qp, bytes) else np.asarray(raw_qp).tobytes()
            qp_rec = _validate_qp_state_source(
                json.loads(payload_qp.decode("utf-8", "strict").rstrip("\x00")),
                path=str(src),
            )
        is_qp_rotated = isinstance(qp_rec, dict) and qp_rec.get("qp_wfn_stamp") is not None

    qp_rot_file_cfg = str(getattr(cfg, "qp_rotations_file", "") or "").strip()
    has_qp_rot = bool(qp_rot_file_cfg)
    wfn_is_matched_qp = False
    if is_qp_rotated and not has_qp_rot:
        from file_io.restart_bundle import read_qp_wfn_stamp
        from gw.downfold_config import discover_parent_input_file
        from gw.gw_config import LorraxConfig

        try:
            parent_inp = str(getattr(cfg, "parent_input_file", "") or "").strip()
            if not parent_inp:
                parent_inp = discover_parent_input_file(src)
            if parent_inp and os.path.isfile(parent_inp):
                p_cfg = LorraxConfig.from_input_file(parent_inp)
                wfn_st = read_qp_wfn_stamp(p_cfg.paths.wfn_file)
                par_st = qp_rec.get("qp_wfn_stamp") if isinstance(qp_rec, dict) else None
                wfn_is_matched_qp = (
                    isinstance(wfn_st, dict)
                    and isinstance(par_st, dict)
                    and wfn_st.get("scheme") == par_st.get("scheme")
                    and int(wfn_st.get("band_start", -1)) == int(par_st.get("band_start", -2))
                    and int(wfn_st.get("band_stop", -1)) == int(par_st.get("band_stop", -2))
                )
        except (OSError, ValueError, KeyError, TypeError):
            wfn_is_matched_qp = False
        if not wfn_is_matched_qp:
            src_dir = os.path.dirname(os.path.abspath(src))
            run_dir = os.path.dirname(src_dir) if os.path.basename(src_dir) == "tmp" else src_dir
            for cand in (
                os.path.join(run_dir, "sigma_mnk.h5"),
                os.path.join(src_dir, "sigma_mnk.h5"),
                os.path.join(run_dir, "qp_wfn_rotations.h5"),
                os.path.join(src_dir, "qp_wfn_rotations.h5"),
            ):
                if os.path.isfile(cand):
                    try:
                        with open_h5_settled(cand, "r") as rf:
                            if "qp_rotations" in rf or "U_mnk" in rf:
                                has_qp_rot = True
                                break
                    except (OSError, ValueError, KeyError):
                        continue

    can_overlap = (not is_qp_rotated) or wfn_is_matched_qp or has_qp_rot
    req_mode = str(getattr(cfg, "mode", "auto") or "auto").strip().lower()
    resolved_mode = ("overlap" if can_overlap else "cur") if req_mode == "auto" else req_mode

    if cfg.band_range_left is not None and cfg.band_range_right is not None:
        b_lo = min(int(cfg.band_range_left[0]), int(cfg.band_range_right[0]))
        b_hi = max(int(cfg.band_range_left[1]), int(cfg.band_range_right[1]))
        nb_window = max(1, b_hi - b_lo)
    elif cfg.bse_val_bands is not None and cfg.bse_cond_bands is not None:
        nb_window = max(1, int(cfg.bse_val_bands) + int(cfg.bse_cond_bands))
    else:
        nb_window = nb_parent

    mu_small_is_est = False
    cent_small = str(getattr(cfg, "centroids_file_small", "") or "").strip()
    if cent_small and os.path.isfile(cent_small):
        mu_small = max(1, int(count_centroid_rows(cent_small)))
    elif isinstance(cfg.mu_small, int):
        mu_small = max(1, int(cfg.mu_small))
    elif isinstance(cfg.mu_small, str) and _MULT_RE.match(cfg.mu_small):
        mult = float(_MULT_RE.match(cfg.mu_small).group(1))
        mu_small = max(1, int(round(mult * nb_window)))
    else:
        mu_small_is_est = True
        if resolved_mode == "cur":
            mu_small = min(mu_large, max(1, mu_large // 4))
        else:
            mu_small = min(mu_large, max(1, 16 * nb_window))

    return {
        "source_file": src,
        "mu_large": mu_large,
        "mu_small": mu_small,
        "mu_small_is_est": mu_small_is_est,
        "nk_parent": nk_parent,
        "nk_tot": nk_tot,
        "nq_disk": nq_disk,
        "nb_window": nb_window,
        "nb_parent": nb_parent,
        "nspinor": nspinor,
        "kgrid": kgrid,
        "n_occ": n_occ,
        "has_w0_lr": has_w0_lr,
        "q_storage": q_storage,
        "is_qp_rotated": is_qp_rotated,
        "has_qp_rotations": has_qp_rot,
        "wfn_is_matched_qp": wfn_is_matched_qp,
        "resolved_mode": resolved_mode,
    }


def _window_text(cfg: Any, preflight: dict[str, Any] | None = None) -> str:
    if cfg.band_range_left is not None and cfg.band_range_right is not None:
        l0, l1 = cfg.band_range_left
        r0, r1 = cfg.band_range_right
        if (l0, l1) == (r0, r1):
            return f"[{l0}:{l1}) symmetric ({l1 - l0} bands, 0-based)"
        return f"[{l0}:{l1}) x [{r0}:{r1}) asymmetric (0-based)"
    n_occ = (preflight or {}).get("n_occ")
    if cfg.bse_val_bands is not None and cfg.bse_cond_bands is not None:
        nv, nc = int(cfg.bse_val_bands), int(cfg.bse_cond_bands)
        if n_occ is not None:
            lo, hi = int(n_occ) - nv, int(n_occ) + nc
            return f"{nv}v x {nc}c around VBM -> [{lo}:{hi}) ({nv + nc} bands)"
        return f"{nv}v x {nc}c around VBM ({cfg.window_spelling})"
    return str(cfg.window_spelling)


def _basis_size_text(cfg: Any, preflight: dict[str, Any] | None = None) -> str:
    if preflight is None:
        return f"mu_small = {cfg.mu_small}"
    mu_l = int(preflight["mu_large"])
    mu_s = int(preflight["mu_small"])
    if preflight.get("mu_small_is_est"):
        return f"mu_L = {mu_l} -> mu_small = {cfg.mu_small} (est. ~{mu_s})"
    if str(cfg.mu_small) != str(mu_s):
        return f"mu_L = {mu_l} -> mu_S = {mu_s} ({cfg.mu_small})"
    return f"mu_L = {mu_l} -> mu_S = {mu_s}"


def _w0_lr_source_text(cfg: Any, preflight: dict[str, Any] | None, directory: str) -> str:
    if cfg.w0_lr_file:
        return f"sidecar {blocks.display_path(cfg.w0_lr_file, directory)}"
    if preflight and preflight.get("has_w0_lr"):
        return "parent bundle (W0_lr group)"
    return "none (parent lacks W0_lr)"


class DownfoldProductionReport(ScientificProductionReport):
    """Rank-zero 92-column scientific report for ``gw.downfold_cli``."""

    driver = "downfold"
    purpose = "ISDF interaction downfolding"

    def input_parameters(self, cfg: Any, preflight: dict[str, Any] | None = None) -> None:
        """Render the ``INPUT PARAMETERS`` block (<= 92 cols)."""
        req_mode = str(getattr(cfg, "mode", "auto") or "auto").strip().lower()
        resolved_mode = str((preflight or {}).get("resolved_mode") or req_mode).strip().lower()
        is_qp_rot = bool((preflight or {}).get("is_qp_rotated", False))
        has_qp_rot = bool((preflight or {}).get("has_qp_rotations", False))
        wfn_qp_match = bool((preflight or {}).get("wfn_is_matched_qp", False))
        if req_mode == "auto":
            if resolved_mode == "cur":
                mode_desc = "auto -> cur (QP-rotated parent; accuracy-sized orbit-closed CUR)"
            elif resolved_mode == "overlap":
                if is_qp_rot and wfn_qp_match:
                    mode_desc = "auto -> overlap (QP parent + WFN_qp.h5; fresh-centroid overlap)"
                elif has_qp_rot:
                    mode_desc = "auto -> overlap (QSGW /qp_rotations; rotated-orbital overlap)"
                else:
                    mode_desc = "auto -> overlap (DFT parent; fresh-centroid overlap projection)"
            else:
                mode_desc = "auto (overlap when orbitals available, else accuracy-sized cur)"
        else:
            mode_desc = (
                "overlap (fresh-centroid overlap projection)"
                if resolved_mode == "overlap"
                else "cur (orbit-closed CUR subset)"
            )
        plan_desc = f"{cfg.plan} (1-q Q_ibz streaming, 2D sharded)"
        res_desc = "yes" if cfg.report_residual else "no"
        if cfg.residual_refuse_above is not None:
            res_desc += f" (refuse > {cfg.residual_refuse_above:g})"
        rows: list[tuple[str, str]] = [
            ("mode", mode_desc),
            ("plan", plan_desc),
            ("retained window", _window_text(cfg, preflight)),
            ("basis size", _basis_size_text(cfg, preflight)),
            ("downfold_rcond", f"{cfg.downfold_rcond:g} (kappa_cap = {1.0 / cfg.downfold_rcond:.2e})"),
            ("tolerance", f"{cfg.downfold_tolerance_mev:g} meV (interior count-rule target)"),
            ("W0_lr source", _w0_lr_source_text(cfg, preflight, self.directory)),
            ("report_residual", res_desc),
            ("write_bse_deck", "yes (stage lorrax.in)" if cfg.write_bse_deck else "no"),
        ]
        if cfg.centroids_file_small:
            rows.append(("small centroids", blocks.display_path(cfg.centroids_file_small, self.directory)))
        if cfg.parent_centroids_file:
            rows.append(("parent centroids", blocks.display_path(cfg.parent_centroids_file, self.directory)))
        if getattr(cfg, "qp_rotations_file", ""):
            rows.append(("QP rotations", blocks.display_path(cfg.qp_rotations_file, self.directory)))
        if resolved_mode == "cur" and cfg.downfold_select_tol is not None:
            rows.append(("select_tol", f"{cfg.downfold_select_tol:g}"))
        if cfg.memory_per_device_gb > 0.0:
            rows.append(("memory budget", f"{cfg.memory_per_device_gb:g} GB/device"))
        self.heading("Input parameters")
        self.emit_lines(kv_block_lines(rows))

    def downfold_results(self, cfg: Any, result: Any) -> None:
        """Render the ``RESULTS`` block with compression, conditioning, and BSE recipe."""
        import numpy as np

        mu_l = int(result.mu_large)
        mu_s = int(result.mu_small)
        ratio = (float(mu_l) / max(float(mu_s), 1.0)) ** 2
        q_lbl = "Q_ibz" if result.q_storage == "ibz" else "full_bz"
        nk_tot = int(getattr(result, "nk_tot", 0) or result.n_q)

        rank_arr = np.asarray(result.rank_per_q, dtype=np.int64).reshape(-1)
        if rank_arr.size:
            r_min, r_max = int(rank_arr.min()), int(rank_arr.max())
            rank_txt = (
                f"{r_min} (constant across {result.n_q} q)"
                if r_min == r_max
                else f"min {r_min} / max {r_max} across {result.n_q} q"
            )
        else:
            rank_txt = "-"

        kap_arr = np.asarray(getattr(result, "kappa_per_q", ()), dtype=np.float64).reshape(-1)
        kap_fin = kap_arr[np.isfinite(kap_arr)]
        kap_txt = (
            f"kappa_eff min {kap_fin.min():.3e} / max {kap_fin.max():.3e}"
            if kap_fin.size
            else f"cap 1/rcond = {1.0 / cfg.downfold_rcond:.2e}"
        )

        wl = getattr(result, "window_left", (0, 0))
        wr = getattr(result, "window_right", (0, 0))
        n_occ = int(getattr(result, "n_occ", 0) or 0)
        if wl != (0, 0) or wr != (0, 0):
            if tuple(wl) == tuple(wr):
                win_txt = f"[{wl[0]}:{wl[1]}) symmetric ({wl[1] - wl[0]} bands, n_occ={n_occ})"
            else:
                win_txt = f"[{wl[0]}:{wl[1]}) x [{wr[0]}:{wr[1]}) (n_occ={n_occ})"
        else:
            win_txt = str(cfg.window_spelling)

        rows: list[tuple[str, str]] = [
            ("compression", f"mu {mu_l} -> {mu_s} ({ratio:.2f}x tensor reduction, ({mu_l}/{mu_s})^2)"),
            ("q storage", f"{q_lbl} ({result.n_q} of {nk_tot} q-points)"),
            ("retained window", win_txt),
            ("retained rank", f"{rank_txt} (rcond={cfg.downfold_rcond:g})"),
            ("conditioning", kap_txt),
            ("W0_lr transport", "yes (enables w_head_densify = srlr)" if result.wrote_w0_lr else "no"),
            ("head wings", "yes (covariant head_wing_L/R)" if result.wrote_head_wings else "no"),
        ]
        sel_obj = getattr(result, "selection", None)
        if (
            getattr(sel_obj, "accuracy_sized", False)
            and getattr(sel_obj, "achieved_error_mev", None) is not None
        ):
            tol_v = getattr(sel_obj, "tolerance_mev", None)
            eps_v = getattr(sel_obj, "achieved_eps_w", None)
            acc_txt = f"{float(sel_obj.achieved_error_mev):.4g} meV"
            if tol_v is not None:
                acc_txt += f" <= {float(tol_v):g} meV"
            if eps_v is not None:
                acc_txt += f" (eps_W={float(eps_v):.3e})"
            rows.append(("CUR accuracy", acc_txt))
        for name, vals in (result.eps_w or {}).items():
            arr = np.asarray(vals, dtype=np.float64).reshape(-1)
            fin = arr[np.isfinite(arr)]
            short = name.replace("_qmunu", "")
            if fin.size:
                rows.append((
                    f"eps_W ({short})",
                    f"min {fin.min():.3e} / med {np.median(fin):.3e} / max {fin.max():.3e}",
                ))
            else:
                rows.append((f"eps_W ({short})", "n/a (zero norm)"))

        parent_dir = blocks.display_path(run_dir_of(result.source_file), self.directory)
        child_dir = blocks.display_path(run_dir_of(result.output_file), self.directory)
        deck_name = os.path.basename(result.bse_deck_file) if result.bse_deck_file else "lorrax.in"
        bse_cmd = (
            "lorrax bse (same bands in both dirs)"
            if deck_name == "lorrax.in"
            else f"lorrax bse -i {deck_name} (same bands in both dirs)"
        )
        rows.append((
            "BSE validation",
            "Compare parent vs child BSE lowest exciton (target 1-2 meV, e.g. 3x3 -> 4x4):\n"
            f"parent: {parent_dir}\n"
            f"child:  {child_dir}\n"
            f"cmd:    {bse_cmd}",
        ))
        self.results(rows)


def downfold_file_rows(cfg: Any, result: Any) -> list[tuple[str, str, str]]:
    """Build the closing ``OUTPUT FILES AND INPUTS`` rows for :meth:`RunSession.complete`."""
    rows: list[tuple[str, str, str]] = [
        ("downfold input", "read", cfg.input_path),
        ("parent GW bundle", "read", result.source_file),
    ]
    parent_deck = getattr(result, "parent_input_file", "") or cfg.parent_input_file
    if parent_deck:
        rows.append(("parent GW deck", "read", parent_deck))
    if getattr(result, "wfn_file", ""):
        rows.append(("parent WFN", "read", result.wfn_file))
    if result.parent_centroid_file:
        rows.append(("parent centroids", "read", result.parent_centroid_file))
    if cfg.centroids_file_small:
        rows.append(("small centroids", "read", cfg.centroids_file_small))
    if cfg.w0_lr_file:
        rows.append(("W0_lr sidecar", "read", cfg.w0_lr_file))
    if getattr(cfg, "qp_rotations_file", ""):
        rows.append(("QP rotations", "read", cfg.qp_rotations_file))

    rows.append(("downfolded bundle", "written", result.output_file))
    if result.centroid_file:
        rows.append(("child centroids", "written", result.centroid_file))
    if result.bse_deck_file:
        rows.append(("staged BSE deck", "written", result.bse_deck_file))
    if result.zeta_file:
        rows.append(("downfolded zeta", "written", result.zeta_file))
    return rows
