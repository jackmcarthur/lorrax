"""Rank-zero, human-readable GW calculation report.

This is the scientific output of ``gwjax``.  It intentionally does not echo
library inventories, per-rank messages, HDF5 implementation details or the
driver's historical diagnostic prose.  Those remain available behind the one
driver-wide ``LORRAX_DEBUG_PRINT`` switch and in the launcher's own log.
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Mapping

import numpy as np

from common.production_report import ProductionReport, emit_milestone
from common.report_blocks import (
    LABEL, WIDTH, Message, ParameterRow, TimingRow, dimensionality_text, fixed, fmt_count,
    kv_lines, table_lines, timing_lines, underline, wrap_value)
from common.scientific_output import band_range as _code_band_range
from common.units import BOHR_TO_ANG, RYD_TO_EV
from . import quadrature_log
from .gw_config import qp_solver_semantics, sigma_requested_edges_ev


# Stable role labels for the driver's closing file table, at most about 40
# columns so the table stays aligned.  They name the energy definition (the
# diagonal on the fixed DFT states) rather than a method inferred from ``eqpN``.
EQP0_FILE_ROLE = "QP energies, zeroth order (eqp0)"
EQP1_FILE_ROLE = "QP energies, linearized (eqp1)"
QP_ROTATIONS_FILE_ROLE = "QP rotations, full matrix"
QP_WFN_FILE_ROLE = "QP wavefunctions, full matrix"


def band_range(lo: int, hi: int) -> str:
    """A zero-based half-open band interval as band numbers: ``1-3``, or ``3``
    for one band (``common.scientific_output.band_range`` otherwise)."""
    if int(hi) - int(lo) == 1:
        return str(int(hi))
    return _code_band_range(lo, hi)


def band_slice(lo: int, hi: int) -> str:
    """A zero-based half-open band interval in 1-based slice notation: ``[1:178]``."""
    return f"[{int(lo) + 1}:{int(hi)}]"


#: What each self-energy ansatz is: its short name and its METHOD sentence.
_MODE_METHOD = {
    "x_only": ("bare exchange", "bare exchange (Sigma_x)"),
    "cohsex": ("COHSEX", "static COHSEX (partial band sum)"),
    "gn_ppm": ("GN-PPM", "Godby-Needs plasmon-pole GW"),
    "hl_ppm": ("HL-PPM", "Hybertsen-Louie plasmon-pole GW"),
    "cd": ("contour-deformation", "contour-deformation GW"),
    "tangential": ("tangential", "tangential GW"),
}
_DIM_EFFECT = {
    3: "3D bulk: no Coulomb truncation",
    2: "2D slab: Coulomb truncated along z",
    1: "1D wire: Coulomb truncated in the plane",
    0: "0D: Coulomb truncated in every direction",
}
#: Where the q->0 head's response comes from, by ``wcoul0_source``.
_HEAD_SOURCE = {
    "s_tensor": "from dipole.h5",
    "epshead": "from the epsilon head",
}
_SC_HEAD_EFFECT = {
    "parallel_transport": "Berry curvature [A_k, Sigma_k] velocity update",
    "dft_velocity": "head on the QP-rotated DFT velocity (dipole.h5)",
    "off": "the q->0 head is not updated between maps",
}
#: The deck section the GW driver reads (``gw_config._read_input_section``).
_DECK_SECTION = "cohsex"
_DECK_KEY = re.compile(r"^\s*([A-Za-z_][\w.\-]*)\s*=\s*(.*?)\s*$")
_DECK_HEAD = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]")


def deck_flags(path) -> list[tuple[str, str]]:
    """Every ``key = value`` the deck at ``path`` sets in its GW section, as
    written and in its order (``#`` starts a comment); empty when the file
    cannot be read.  The INPUT FLAGS echo: no default is listed."""
    from common.deck_toml import deck_display_rows, is_toml_deck
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            text = stream.read()
    except OSError:
        return []
    if is_toml_deck(str(path), text):
        try:
            return deck_display_rows(str(path), sections=("system", "gw", "expert"))
        except (OSError, ValueError):
            return []
    rows, seen, section = [], set(), None
    lines = text.splitlines()
    sections = [m.group(1).lower() for m in map(_DECK_HEAD.match, lines) if m]
    wanted = _DECK_SECTION if _DECK_SECTION in sections else (sections[0] if sections else None)
    for line in lines:
        body = line.split("#", 1)[0]
        head = _DECK_HEAD.match(body)
        if head:
            section = head.group(1).lower()
            continue
        if wanted is not None and section != wanted:
            continue
        match = _DECK_KEY.match(body)
        if match and match.group(1) not in seen:
            seen.add(match.group(1))
            rows.append((match.group(1), match.group(2)))
    return rows


def stored_w0_row(config) -> str | None:
    """What the ISDF tensor file's ``W0_qmunu`` holds when it is not Sigma's W.

    ``None`` on ``w_rpa`` (the stored W(0) is Sigma's static W).  Under the
    resolvent diagrams the stage persists the Dyson RPA W(0) before the
    resolvent runs and never stores the resolvent's W
    (``gw.screening.driver_persists_w0``), so every later consumer of the
    file (BSE direct term, TD-aGW, fine-grid long-range model, epsmat and
    bsemat exports, downfold) reads the RPA W(0).
    """
    if not config.compute_mode.needs_screening or not bool(
            getattr(config, "write_restart_tensors", True)):
        return None
    diagrams = config.screening.diagrams.value
    if diagrams == "w_bse":
        if config.compute_mode.is_pole_route:
            return "RPA W(0) in W0_qmunu (ladder W not stored on pole route)"
        return "RPA W(0) in W0_qmunu; ladder W(0) in W0_ladder_qmunu"
    if diagrams == "w_rpa_resolvent":
        return "RPA W(0) in W0_qmunu (resolvent W not stored)"
    return None


#: Concise QE-style QP Hamiltonian descriptions (no formulas or mini-essays).
_QP_HAMILTONIAN_SHORT = {
    "one_shot_dft": "Hermitianized full-matrix H(QP)",
    "one_shot_diag": "diagonal (fixed DFT states)",
    "diagonal": "diagonal (fixed DFT states)",
    "self_consistent": "self-consistent Hermitianized full-matrix H(QP)",
}


def _head_source_filename(config) -> str:
    """Actual velocity/dipole source filename (``onebody.h5`` vs legacy ``dipole.h5``)."""
    paths = getattr(config, "paths", None)
    if paths is not None:
        ob = str(getattr(paths, "onebody_file", "") or "").strip()
        if ob:
            return os.path.basename(ob)
        for attr in ("dipole_file", "kin_ion_file"):
            val = str(getattr(paths, attr, "") or "").strip()
            if val and os.path.basename(val) == "onebody.h5":
                return "onebody.h5"
        dip = str(getattr(paths, "dipole_file", "") or "").strip()
        if dip:
            return os.path.basename(dip)
    return "dipole.h5"


def method_rows(config, *, material_class: str | None = None) -> list[tuple[str, str]]:
    """The METHOD block: terse QE-style summary of what calculation is running."""
    mode, solver = config.compute_mode.value, config.qp_solver.value
    mat_cls = str(material_class or "").strip().lower()
    if not mat_cls and getattr(config, "occ_smearing_width_ry", None) is not None:
        mat_cls = "metal"
    is_metal = (mat_cls == "metal")
    short, _what = _MODE_METHOD.get(mode, (mode, mode))
    is_cd = (mode == "cd")
    if is_cd:
        short = "contour-deformation"
    sc = solver == "self_consistent"
    diag_only = solver in ("one_shot_diag", "diagonal")
    qp_desc = _QP_HAMILTONIAN_SHORT.get(solver, qp_solver_semantics(solver).description)
    calc_str = (
        f"QSGW ({short})" if sc else
        "Hartree-Fock exchange (Sigma_x)" if mode == "x_only" else
        "COHSEX (static)" if mode == "cohsex" else
        f"G0W0 (diagonal, {short})" if diag_only else
        f"G0W0 ({short})"
    )
    rows = [
        ("calculation", calc_str),
        ("QP Hamiltonian", qp_desc),
    ]
    diagrams = getattr(getattr(getattr(config, "screening", None), "diagrams", None), "value", "w_rpa")
    if config.compute_mode.needs_screening:
        diag_tag = {
            "w_rpa": "RPA",
            "w_bse": "BSE ladder",
            "w_rpa_resolvent": "RPA resolvent",
        }.get(diagrams, diagrams)
        if getattr(config.screening, "source", "compute") == "bgw_epsmat":
            screening = "imported BerkeleyGW epsmat"
        else:
            omega_p = float(getattr(getattr(config, "ppm", None), "omega_p", 0.0) or 0.0) * RYD_TO_EV
            if is_cd:
                screening = f"{diag_tag} (contour deformation)"
            else:
                suffix = {
                    "gn_ppm": f"GN-PPM; z = 0, i {omega_p:.2f} eV",
                    "hl_ppm": "HL-PPM",
                    "cohsex": "static z = 0",
                    "tangential": "tangential pole model",
                }.get(mode, mode)
                screening = f"{diag_tag} ({suffix})"
        rows.append(("screening", screening))
        stored = stored_w0_row(config)
        if stored is not None:
            rows.append(("stored W(0)", stored))
    head = config.head.correction.value
    source = str(config.head.wcoul0_source)
    if getattr(config.screening, "source", "compute") == "bgw_epsmat":
        source = "bgw_eps0mat"
    sys_dim = int(getattr(config, "sys_dim", 3) or 3)
    src_desc = {
        "s_tensor": _head_source_filename(config),
        "epshead": "eps0mat",
        "bgw_eps0mat": "bgw_eps0mat",
    }.get(source, source)
    if getattr(config.head, "dense_file", None):
        src_desc += " + dense-k"
    if head == "off":
        head_text = "off"
    elif head == "direct":
        if is_metal:
            m_model = str(getattr(config.head, "metal_head_model", "drude") or "drude").strip().lower()
            gamma0 = float(getattr(config.head, "drude_gamma0_ev", 0.0) or 0.0)
            intra_dyn = (
                "anisotropic Lindhard (q\u21920)" if m_model == "lindhard"
                else ("damped Drude (q\u21920)" if gamma0 > 0.0 else "Drude (q\u21920)")
            )
            head_text = (
                "\u03c7_head(q,\u03c9) = \u03c7_inter(q,\u03c9) + \u03c7_intra(q,\u03c9)\n"
                f"interband: \u03c7\u2070 head ({src_desc})\n"
                f"intraband: Thomas-Fermi (\u03c9\u21920) \u2194 {intra_dyn}"
            )
        elif source == "s_tensor":
            head_text = f"\u03c7_head(\u03c9) = \u03c7\u2070_head(\u03c9) from DFT velocity mtx. els. ({src_desc})"
        else:
            head_text = f"\u03c7_head(\u03c9) = \u03c7\u2070_head(\u03c9) ({src_desc})"
    else:
        if diagrams == "w_bse":
            head_text = (
                "\u03c7_head(\u03c9) from implicit BSE ladder dipole resolvent\n"
                f"DFT velocity mtx. els. ({src_desc}); local fields + e-h ladder"
            )
        elif diagrams == "w_rpa_resolvent":
            head_text = (
                "\u03c7_head(\u03c9) from implicit RPA dipole resolvent\n"
                f"DFT velocity mtx. els. ({src_desc}); microscopic local fields"
            )
        elif config.bispinor and getattr(getattr(config, "bispinor_gw", None), "value", "") == "full_tangential":
            head_text = (
                "4x4 photon Dyson head (charge + transverse)\n"
                f"DFT velocity mtx. els. ({src_desc}); coupled 4x4 \u0393 photon body"
            )
            if is_metal:
                head_text += "\nintraband: 4x4 anisotropic Lindhard (tetrahedron atoms)"
        elif is_metal:
            m_model = str(getattr(config.head, "metal_head_model", "drude") or "drude").strip().lower()
            gamma0 = float(getattr(config.head, "drude_gamma0_ev", 0.0) or 0.0)
            intra_dyn = (
                "anisotropic Lindhard (q\u21920)" if m_model == "lindhard"
                else ("damped Drude (q\u21920)" if gamma0 > 0.0 else "Drude (q\u21920)")
            )
            head_text = (
                "\u03c7_head(q,\u03c9) = \u03c7_inter(q,\u03c9) + \u03c7_intra(q,\u03c9)\n"
                f"interband: \u03c7\u2070 head & wings ({src_desc}) + W_body(\u0393,\u03c9)\n"
                f"intraband: Thomas-Fermi (\u03c9\u21920) \u2194 {intra_dyn}"
            )
        else:
            if getattr(config.screening, "source", "compute") == "bgw_epsmat":
                body_desc = "imported BGW epsmat"
            elif is_cd:
                body_desc = "contour deformation"
            else:
                body_desc = {
                    "tangential": "RPA tangential pole fit",
                    "hl_ppm": "RPA HL-PPM",
                    "gn_ppm": "RPA GN-PPM",
                    "cohsex": "static RPA W(0)",
                    "x_only": "bare Coulomb",
                }.get(mode, f"RPA ({mode})")
            chi0_src_line = (
                f"\u03c7\u2070 head & wings from DFT velocity mtx. els. ({src_desc})"
                if source == "s_tensor"
                else f"\u03c7\u2070 head & wings from {src_desc}"
            )
            head_text = (
                "\u03c7_head(\u03c9) = \u03c7\u2070_head(\u03c9) + \u03c7\u2070_wing(\u03c9) W_body(\u0393,\u03c9) \u03c7\u2070_wing(\u03c9)\n"
                f"{chi0_src_line}\n"
                f"W_body(\u0393,\u03c9) from {body_desc}"
            )
    overrides = []
    for attr, lbl in (("vhead", "vhead"), ("whead_0freq", "whead(0)"), ("whead_imfreq", "whead(iw)")):
        val = getattr(config.head, attr, None)
        if val is not None:
            overrides.append(f"{lbl}={float(val):.4g}")
    for attr, lbl, unit in (
        ("metal_drude_omega_p_ev", "\u03c9_p", " eV"),
        ("metal_thomas_fermi_kappa_bohr", "\u03ba_TF", " bohr\u207b\u00b9"),
    ):
        val = getattr(config.head, attr, None)
        if val is not None:
            overrides.append(f"{lbl}={float(val):.4g}{unit}")
    gamma0_ov = getattr(config.head, "drude_gamma0_ev", 0.0)
    if gamma0_ov and float(gamma0_ov) > 0.0:
        gwidth_ov = float(getattr(config.head, "drude_gamma_width_ev", 1.0) or 1.0)
        overrides.append(f"\u03b3\u2080={float(gamma0_ov):.4g} eV (\u0393={gwidth_ov:.4g} eV)")
    if overrides:
        ov_str = "[override: " + ", ".join(overrides) + "]"
        if "\n" in head_text:
            last_ln = head_text.rsplit("\n", 1)[-1]
            if len(last_ln) + 1 + len(ov_str) <= WIDTH - (LABEL + 2):
                head_text += " " + ov_str
            else:
                head_text += "\n" + ov_str
        else:
            head_text += " " + ov_str
    rows.append(("q->0 head", head_text))
    if sys_dim == 3:
        mc_body = bool(getattr(config.head, "mc_average_vcoul_body", True))
        mc_place = str(getattr(config.head, "mc_average_placement", "off") or "off")
        if mc_body:
            dim_desc = "3D bulk (mini-BZ MC avg" + (", BGW post-Dyson rescale)" if mc_place == "bgw" else ")")
        else:
            dim_desc = "3D bulk (pointwise)"
        rows.append(("system dim", dim_desc))
    elif sys_dim == 2:
        rows.append(("system dim", "2D slab (Coulomb truncated)"))
    elif sys_dim == 1:
        rows.append(("system dim", "1D wire (Coulomb truncated)"))
    elif sys_dim == 0:
        rows.append(("system dim", "0D isolated (Coulomb truncated)"))
    if getattr(getattr(config, "paths", None), "hubbard_input", None):
        rows.append(("DFT+U", "Hubbard velocity included"))
    if config.bispinor:
        from .gw_config import (
            bispinor_transverse_terms_stamp,
            packed_bare_transverse_route,
            uses_bare_transverse_tangential,
            uses_full_bispinor_tangential,
        )
        if uses_full_bispinor_tangential(config):
            pr = "coupled charge & transverse tangential Dyson"
        elif uses_bare_transverse_tangential(config):
            pr = "charge-screened W + bare transverse exchange"
        elif config.bispinor_gw.value == "full_static_cohsex":
            pr = "coupled 4x4 static photon Dyson"
        else:
            _bare_taken, _ = packed_bare_transverse_route(config)
            pr = ("bare charge + transverse exchange" if mode == "x_only" else
                  "static charge Dyson + bare transverse" if _bare_taken else
                  "charge-screened W + bare transverse exchange")
        rows.append(("four-current", f"{pr} ({bispinor_transverse_terms_stamp(config)})"))
        from common.bispinor_diag import active_switches
        _diag = active_switches()
        if _diag is not None:
            rows.append(("bispinor DIAG", _diag + " (not production)"))
    if sc:
        dsc = bool(config.density_self_consistent)
        rows.append(("Hartree", "V_H rebuilt each map" if dsc else "V_H fixed at DFT density"))
        head_update = str(config.sc.head_update)
        rows.append(("q->0 head update", _SC_HEAD_EFFECT.get(head_update, head_update)))
    return rows


_VERBOSE_ONLY_PARAM_NAMES = frozenset({
    "G cutoffs (zeta / V)",
    "w_accuracy",
    "head rational poles",
    "Coulomb MC avg",
    "minimax_target",
    "Sigma quad eps",
    "degeneracy avg",
    "zeta_rcond",
    "artifact store",
})


def parameter_rows(config, *, compact: bool = False) -> list[ParameterRow]:
    """Compact 3-column PARAMETERS table (``parameter | value | source``),
    ordered from most physically important to numerical/backend details.

    When ``compact=True`` (default non-verbose ``gw.out``), internal numerical
    defaults that the user did not override in the deck are omitted so the
    preamble stays short and focused on physics.
    """
    raw_keys = {str(k).strip().lower() for k in (getattr(config, "raw_input_keys", ()) or ())}

    def src(*keys: str) -> str:
        return "deck" if any(k.lower() in raw_keys for k in keys) else "default"

    rows: list[ParameterRow] = []
    mode_obj = getattr(config, "compute_mode", None)
    mode = getattr(mode_obj, "value", str(mode_obj or ""))
    needs_scr = bool(getattr(mode_obj, "needs_screening", mode != "x_only"))
    is_dyn = bool(getattr(mode_obj, "is_dynamic", mode in ("gn_ppm", "hl_ppm", "cd", "tangential")))
    solver_obj = getattr(config, "qp_solver", None)
    sc = getattr(solver_obj, "value", str(solver_obj or "")) == "self_consistent"

    backend = getattr(config, "backend", None)
    head = getattr(config, "head", None)
    scr = getattr(config, "screening", None)
    sig = getattr(config, "sigma", None)
    mpa = getattr(config, "mpa", None)
    ppm = getattr(config, "ppm", None)

    # 1. Core physical controls (SC loop, cutoffs, broadening, frequency grid, extrapolation)
    sc_cfg = getattr(config, "sc", None)
    if sc and sc_cfg is not None:
        kset_s = "IBZ" if bool(getattr(config, "sc_on_ibz", True)) else "full BZ"
        rows.append(ParameterRow(
            "SC loop",
            f"max {int(getattr(sc_cfg, 'max_iter', 30))}, tol {float(getattr(sc_cfg, 'tol_ev', 1e-4)):.0e} eV, "
            f"{getattr(sc_cfg, 'accelerator', 'anderson')}(m={int(getattr(sc_cfg, 'history_depth', 20))}), {kset_s}",
            src("sc_max_iter", "sc_tol_ev", "sc_history_depth", "sc_on_ibz"),
        ))
        fc = int(getattr(sc_cfg, "frozen_core_bands", 0) or 0)
        semi = str(getattr(sc_cfg, "semicore", "dft") or "dft")
        rows.append(ParameterRow(
            "SC core/semicore", f"frozen={fc}, semicore={semi}",
            src("sc_frozen_core_bands", "sc_semicore"),
        ))

    if head is not None:
        z_cut = getattr(head, "zeta_cutoff", None)
        v_cut = getattr(head, "bare_coulomb_cutoff", None)
        z_s = f"{float(z_cut):.1f} Ry" if z_cut is not None else "ecutwfc"
        v_s = f"{float(v_cut):.1f} Ry" if v_cut is not None else "ecutwfc"
        rows.append(ParameterRow(
            "G cutoffs (zeta / V)", f"{z_s} / {v_s}",
            src("zeta_cutoff", "bare_coulomb_cutoff"),
        ))

    if is_dyn and sig is not None:
        eta = getattr(sig, "regularization_ev", None)
        if eta is not None:
            rows.append(ParameterRow("broadening eta", f"{float(eta):.2f} eV", src("sigma_regularization_ev", "eta")))
        omega_grid_keys = (
            "sigma_omega_min_ev", "sigma_omega_max_ev",
            "sigma_omega_step_ev", "sigma_omega_range", "sigma_out_of_grid",
        )
        grid_debug = bool(getattr(getattr(config, "debug", None), "sigma_omega_grid_debug", False))
        grid_src = src(*omega_grid_keys)
        if grid_debug or grid_src == "deck":
            omin = getattr(sig, "omega_min_ev", None)
            omax = getattr(sig, "omega_max_ev", None)
            ostep = getattr(sig, "omega_step_ev", None)
            if omin is not None or omax is not None:
                lo_s = f"{float(omin):+.2f}" if omin is not None else "auto"
                hi_s = f"{float(omax):+.2f}" if omax is not None else "auto"
                win_s = f"[{lo_s}, {hi_s}] eV"
            else:
                win_s = "auto (protected bands)"
            if ostep is not None:
                win_s += f", step {float(ostep):.2f} eV"
            rows.append(ParameterRow("Sigma omega grid", win_s, grid_src))
        extrap = bool(getattr(sig, "band_extrapolation", False))
        est = str(getattr(sig, "band_extrapolation_estimator", "spectral_shell") or "spectral_shell")
        extrap_val = ("on" if est == "spectral_shell" else f"on ({est})") if extrap else "off"
        rows.append(ParameterRow(
            "band_extrapolation",
            extrap_val,
            src("use_band_extrapolation", "band_extrapolation"),
        ))

    occ_w = getattr(config, "occ_smearing_width_ry", None)
    if occ_w is not None:
        rows.append(ParameterRow(
            "smearing (FD)", f"{float(occ_w) * RYD_TO_EV:.4f} eV ({float(occ_w):.5f} Ry)",
            src("occ_smearing_width_ry", "smearing_width_ev"),
        ))

    # 2. Screening / frequency-model controls
    if mode == "tangential" and sig is not None:
        tier = str(getattr(sig, "w_accuracy", "production") or "production")
        rows.append(ParameterRow("w_accuracy", tier, src("w_accuracy", "w_qp_window_ev", "w_support_sites_ev")))
        if mpa is not None and getattr(mpa, "n_poles", None) is not None and (head is None or head.correction.value != "off"):
            rows.append(ParameterRow(
                "head rational poles", f"{int(mpa.n_poles)} ({getattr(mpa, 'sampling_schedule', 'auto')})",
                "default",
            ))
    elif mode == "cd" and sig is not None:
        rows.append(ParameterRow(
            "contour deformation",
            f"{int(getattr(sig, 'cd_imaginary_nodes', 96))} imag, step {float(getattr(sig, 'cd_knot_step_ev', 0.0625)):g} eV",
            src("compute_mode", "cd_imaginary_nodes", "cd_knot_step_ev"),
        ))
    elif mode == "hl_ppm" and ppm is not None:
        inv = getattr(ppm, "invalid_mode", "static_limit")
        rows.append(ParameterRow(
            "HL-PPM f-sum",
            f"G-space f-sum rule, invalid_freq = {inv}",
            src("compute_mode", "ppm_invalid_mode"),
        ))
    elif mode == "gn_ppm" and ppm is not None:
        wp = getattr(ppm, "omega_p", None)
        inv = getattr(ppm, "invalid_mode", "static_cohsex")
        if wp is not None:
            rows.append(ParameterRow(
                "ppm_omega_p", f"{float(wp) * RYD_TO_EV:.2f} eV ({float(wp):.2f} Ry), invalid_freq = {inv}",
                src("ppm_omega_p", "ppm_invalid_mode"),
            ))

    if needs_scr and scr is not None:
        diag_val = getattr(getattr(scr, "diagrams", None), "value", "w_rpa")
        if diag_val in ("w_bse", "w_rpa_resolvent"):
            lchunk = int(getattr(scr, "ladder_probe_chunk", 0) or 0)
            rows.append(ParameterRow(
                "ladder W", f"{diag_val}, probe_chunk={'auto' if lchunk <= 0 else lchunk}",
                src("screening_diagrams"),
            ))

    if head is not None:
        m_model = str(getattr(head, "metal_head_model", "drude") or "drude").strip().lower()
        wp_ov = getattr(head, "metal_drude_omega_p_ev", None)
        kp_ov = getattr(head, "metal_thomas_fermi_kappa_bohr", None)
        g0_ov = float(getattr(head, "drude_gamma0_ev", 0.0) or 0.0)
        if m_model != "drude" or "metal_head_model" in raw_keys:
            rows.append(ParameterRow("metal head model", m_model, src("metal_head_model")))
        if wp_ov is not None:
            rows.append(ParameterRow(
                "metal omega_p", f"{float(wp_ov):.4g} eV (deck override)",
                src("metal_drude_omega_p_ev"),
            ))
        if kp_ov is not None:
            rows.append(ParameterRow(
                "metal kappa_TF", f"{float(kp_ov):.4g} bohr^-1 (deck override)",
                src("metal_thomas_fermi_kappa_bohr"),
            ))
        if g0_ov > 0.0:
            gw_ov = float(getattr(head, "drude_gamma_width_ev", 1.0) or 1.0)
            rows.append(ParameterRow(
                "Drude damping", f"gamma0={g0_ov:.4g} eV, Gamma={gw_ov:.4g} eV",
                src("head_drude_gamma0_ev", "head_drude_gamma_width_ev"),
            ))
        mc_body = bool(getattr(head, "mc_average_vcoul_body", True))
        mc_place = str(getattr(head, "mc_average_placement", "off") or "off")
        mc_v = ("on" if mc_body else "off") + (f", placement={mc_place}" if mc_place != "off" else "")
        if bool(getattr(head, "head_minibz_average", False)):
            mc_v += ", head mini-BZ"
        rows.append(ParameterRow(
            "Coulomb MC avg", mc_v,
            src("mc_average_vcoul_body", "mc_average_placement", "head_minibz_average"),
        ))

    # 3. Quadrature tolerances, degeneracy, backend LA, and artifact storage
    if needs_scr and scr is not None:
        mm_err = getattr(scr, "minimax_target_error", None)
        if mm_err is not None and getattr(scr, "source", "compute") == "compute":
            mm_max = getattr(scr, "minimax_max_nodes", None)
            mv = f"{float(mm_err):.0e}" + (f" (max {int(mm_max)} nodes)" if mm_max else "")
            rows.append(ParameterRow("minimax_target", mv, src("minimax_target_error", "minimax_max_nodes")))

    if is_dyn and sig is not None and mode != "cd" and getattr(sig, "quadrature_eps", None) is not None:
        rows.append(ParameterRow(
            "Sigma quad eps", f"{float(sig.quadrature_eps):.0e}",
            src("sigma_quadrature_eps", "sigma_window_edge_factor"),
        ))

    if not sc and hasattr(config, "no_degen_averaging"):
        tol_ry = float(getattr(config, "degen_avg_tol_ry", 1e-6) or 1e-6)
        rows.append(ParameterRow(
            "degeneracy avg",
            "off" if bool(config.no_degen_averaging) else f"on (tol {tol_ry * RYD_TO_EV:.2g} eV)",
            src("no_degen_averaging", "degen_avg_tol_ry"),
        ))

    if backend is not None:
        rcond = getattr(backend, "zeta_rcond", None)
        if rcond is not None:
            rows.append(ParameterRow("zeta_rcond", f"{float(rcond):.0e}", src("zeta_rcond")))

    rst_q = getattr(config, "restart_q_storage_raw", None)
    rot_k = getattr(config, "qp_rotations_k_storage", None)
    dbg = getattr(config, "debug", None)
    wfn_out = getattr(dbg, "write_wfn_h5", None) if dbg is not None else None
    st_parts = []
    if rst_q is not None:
        st_parts.append(f"restart_q={rst_q}")
    if rot_k is not None:
        st_parts.append(f"rot_k={rot_k}")
    if wfn_out is not None:
        st_parts.append(f"WFN_qp={'on' if wfn_out else 'off'}")
    if st_parts:
        rows.append(ParameterRow(
            "artifact store", ", ".join(st_parts),
            src("write_wfn_h5"),
        ))
    if compact:
        rows = [
            r for r in rows
            if r.source == "deck" or r.name not in _VERBOSE_ONLY_PARAM_NAMES
        ]
    return rows


def restart_line(config, tensors_file) -> str:
    """One-line ISDF basis / restart summary for the METHOD block."""
    name = os.path.join("tmp", os.path.basename(str(tensors_file))) if tensors_file else None
    if config.restart:
        return f"reused from {name or 'restart file'}"
    if bool(getattr(config, "write_restart_tensors", False)) and name:
        return f"fresh fit (writes {name})"
    return "fresh fit"


def _fmt_mem_gib(n_bytes: float) -> str:
    """Right-aligned GiB or MiB compact string for fixed-width QC tables."""
    gib = float(n_bytes) / float(1 << 30)
    if abs(gib) >= 1.0:
        return f"{gib:.2f} GiB"
    return f"{float(n_bytes) / float(1 << 20):.1f} MiB"


def _fmt_headroom_gib(headroom_bytes: float) -> str:
    """Signed GiB headroom string (+28.16 GiB / -2.40 GiB)."""
    gib = float(headroom_bytes) / float(1 << 30)
    sign = "+" if gib >= 0.0 else "-"
    return f"{sign}{abs(gib):.2f} GiB"


def _clip_col(text: str, width: int) -> str:
    """Clip ``text`` to ``width`` characters with an ASCII ellipsis when needed."""
    s = str(text)
    return s if len(s) <= width else s[: max(1, width - 3)] + "..."


def memory_budget_table_lines(
    *,
    nk: int,
    nq_irr: int,
    nb_sigma: int,
    nb_chi: int,
    n_mu: int,
    nspinor: int,
    mesh_shape: tuple[int, int],
    budget_bytes: float,
    platform: str = "CUDA",
    ngkmax: int = 0,
    ng_zeta: int | None = None,
    tile_bytes: int = 1 << 30,
    force_distributed_qp: bool = False,
    n_parent: int | None = None,
    sys_dim: int = 3,
    compute_mode: str = "tangential",
    bispinor: bool = False,
    n_mu_t: int = 0,
    fft_grid: tuple[int, int, int] | None = None,
    kgrid: tuple[int, int, int] | None = None,
    trs_allowed: bool = True,
    n_pole: int = 0,
    persist_w0: bool = True,
    include_hartree: bool = False,
    screening_diagrams: str = "w_rpa",
) -> tuple[list[str], list[dict]]:
    """Build decimal-GB MEMORY & ROUTING PLAN tables (<= 92 cols) via ``common.memory_plan``."""
    from common.memory_plan import build_gw_memory_plan, memory_plan_lines

    plan = build_gw_memory_plan(
        nk=nk, nq_irr=nq_irr, nb_sigma=nb_sigma, nb_chi=nb_chi,
        n_mu=n_mu, nspinor=nspinor, mesh_shape=mesh_shape,
        budget_bytes=budget_bytes, backend=platform,
        ngkmax=ngkmax, ng_zeta=ng_zeta, tile_bytes=tile_bytes,
        force_distributed_qp=force_distributed_qp,
        compute_mode=compute_mode, bispinor=bispinor, n_mu_t=n_mu_t,
        sys_dim=sys_dim, n_parent=n_parent, fft_grid=fft_grid, kgrid=kgrid,
        trs_allowed=trs_allowed, n_pole=n_pole, persist_w0=persist_w0,
        include_hartree=include_hartree,
        screening_diagrams=screening_diagrams,
    )
    lines = memory_plan_lines(plan, verbose=True)
    planned_routes = [
        dict(stage=r.op, shape=r.shape, workspace_bytes=int(r.workspace_bytes),
             route=r.route, reason=r.reason)
        for r in plan.routes
    ]
    return lines, planned_routes


def routing_decisions_table_lines(decisions) -> list[str]:
    """Format realized ``distrib_la.Plan.routing_decisions()`` as a QC-style ASCII table (<= 92 cols)."""
    if not decisions:
        return []
    rows = []
    for d in decisions:
        stage_op = f"{d.stage}"
        if len(stage_op) > 22:
            stage_op = stage_op[:19] + "..."
        shape = str(d.shape).replace(" complex128", "").replace(" float64", "")
        if len(shape) > 16:
            shape = shape[:13] + "..."
        ws = _fmt_mem_gib(d.workspace_bytes)
        reason = str(d.reason)
        if len(reason) > 23:
            reason = reason[:20] + "..."
        rows.append((stage_op, shape, ws, str(d.route), reason))
    return table_lines(
        ("Stage", "Shape", "Worksp", "Route", "Reason"),
        rows,
        widths=(22, 16, 9, 16, 23),
        align="llrll",
    )


def linalg_memory_line(config, *, n_mu: int, n_q_irr: int, processes: int) -> str:
    """The dense-linalg MEMORY MODEL row: per-rank whole-matrix and 2D-face footprints."""
    del config
    q_per_rank = (int(n_q_irr) + int(processes) - 1) // int(processes)
    return (f"auto: N_mu = {int(n_mu)} (local-batch {q_per_rank} x N_mu^2 = "
            f"{_fmt_mem_gib(q_per_rank * int(n_mu) ** 2 * 16)}/rank; "
            f"2D-face 1 x N_mu^2/P = {_fmt_mem_gib(int(n_mu) ** 2 * 16 / max(1, int(processes)))}/rank)")



def _ev(value_ry: float) -> str:
    """An energy in eV: three significant figures below 1 eV, two decimals above."""
    ev = float(value_ry) * RYD_TO_EV
    return f"{ev:.3g}" if abs(ev) < 1.0 else f"{ev:.2f}"


#: Width of the ``rule`` column of the chi0 rules table.
_RULE_WIDTH = 12


def chi_rule_name(kind: str, *, single: bool = True) -> str:
    """A chi0 time rule named by the W it builds: ``W(0)`` for the static
    rule, ``W(i omega_p)`` / ``W(omega_p)`` for the plasmon-pole probe (the
    one imaginary / real rule of the run), ``W(i omega)`` / ``W(omega)`` when
    there are several; a direct scan or a line rule keeps its kind."""
    if kind == "static":
        return "W(0)"
    if kind == "imag":
        return "W(i omega_p)" if single else "W(i omega)"
    if kind == "real":
        return "W(omega_p)" if single else "W(omega)"
    return str(kind)


def chi_rules_header() -> str:
    """The header of the chi0 rules table (after its 15-wide label column)."""
    return (f"{'rule':<{_RULE_WIDTH}} {'where':<28} {'nodes':>5} "
            f"{'max err':>7} source")


def chi_rule_detail_row(row: dict, *, single: bool = True) -> str:
    """One screening rule as a stage-2 ``chi0 rules`` row (energies in eV);
    ``single`` says whether it is the run's one rule of its kind."""
    kind = row["kind"]
    name = chi_rule_name(kind, single=single)
    if kind == "direct":
        where = f"z {_ev(row['omega_ry'])} + {_ev(row['varpi_ry'])}i eV"
        return f"{name:<{_RULE_WIDTH}} {where:<28} {'-':>5} {'exact':>7} ordered-pair scan"
    if kind == "line":
        count = row["points"]
        where = f"varpi {_ev(row['varpi_ry'])}, F {_ev(row['freq_max_ry'])} eV ({count}pt)"
        nodes = (f"{row['nodes']}x{row['sweeps']}" if row["sweeps"] > 1
                 else str(row["nodes"]))
        return (f"{name:<{_RULE_WIDTH}} {where:<28} {nodes:>5} "
                f"{'<=' + format(row['target'], '.0e'):>7} Gauss-Legendre")
    where = (f"x {_ev(row['x_min'])}-{_ev(row['x_max'])} eV, "
             f"R {row['x_max'] / row['x_min']:.3g}")
    if kind != "static":
        omega = float(row["omega_ry"]) * RYD_TO_EV
        where = (f"omega {omega:.1f}{'i' if kind == 'imag' else ''}, "
                 f"x {_ev(row['x_min'])}-{_ev(row['x_max'])} eV")
    return (f"{name:<{_RULE_WIDTH}} {where:<28} {row['nodes']:>5} {row['error']:>7.1e} "
            f"{row['source']}")


def chi_rule_rows(rules) -> list[str]:
    """Every chi0 rule's row, each named by the W it builds."""
    kinds = [row["kind"] for row in rules]
    return [chi_rule_detail_row(row, single=kinds.count(row["kind"]) == 1) for row in rules]


_EMITTED_MINIMAX_SIGS: set[tuple] = set()


def _minimax_rule_sig(row: dict) -> tuple:
    """Stable de-duplication key for one chi0 quadrature summary line."""
    kind = str(row.get("kind", ""))
    if kind == "line":
        return (kind, round(float(row.get("varpi_ry", 0.0)), 8),
                round(float(row.get("freq_max_ry", 0.0)), 8), int(row.get("nodes", 0)))
    if kind == "direct":
        return (kind, round(float(row.get("omega_ry", 0.0)), 8),
                round(float(row.get("varpi_ry", 0.0)), 8))
    return (
        kind,
        round(float(row.get("omega_ry", 0.0)), 8),
        round(float(row.get("x_min", 0.0)), 8),
        round(float(row.get("x_max", 0.0)), 8),
        int(row.get("nodes", 0)),
    )


def _fmt_sci_compact(value: float, digits: int = 1) -> str:
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{float(value):.{digits}e}")


def _fmt_g_compact(value: float, sig: int = 3) -> str:
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{float(value):.{sig}g}")


def _extract_kappa0(row: dict, kappa0: float | None = None) -> float | None:
    if kappa0 is not None:
        return float(kappa0)
    if row.get("kappa0") is not None:
        return float(row["kappa0"])
    note = str(row.get("note", "") or "")
    m = re.search(r"\bk0=([0-9eE.+-]+)", note)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def format_minimax_summary(
    row: dict, *, elapsed_s: float | None = None, kappa0: float | None = None,
) -> str:
    """Format ONE crisp ``<= 92``-col ``[minimax]`` summary line for a chi0 rule."""
    kind = str(row.get("kind", "static"))
    dt_full = f" | {float(elapsed_s):.2f} s" if elapsed_s is not None else ""
    dt_tight = f" | {float(elapsed_s):.2f}s" if elapsed_s is not None else ""
    k0 = _extract_kappa0(row, kappa0)
    k0_part = f" | k0={k0:.2f}" if (k0 is not None and math.isfinite(k0) and k0 < 100.0) else (
        f" | k0={_fmt_g_compact(k0, 3)}" if (k0 is not None and math.isfinite(k0)) else ""
    )

    if kind == "direct":
        wr = _fmt_g_compact(row.get("omega_ry", 0.0), 3)
        wi = _fmt_g_compact(row.get("varpi_ry", 0.0), 3)
        line = f"[minimax] direct z={wr}+{wi}i Ry: exact ordered-pair scan{dt_full}"
        return line[:WIDTH]

    if kind == "line":
        vp = _fmt_g_compact(row.get("varpi_ry", 0.0), 3)
        pts = int(row.get("points", 0))
        sweeps = int(row.get("sweeps", 1))
        nodes = f"{int(row['nodes'])}x{sweeps}" if sweeps > 1 else str(int(row["nodes"]))
        tgt = _fmt_eps_short(row.get("target", 1e-6))
        line = f"[minimax] line varpi={vp} Ry ({pts}pt): N={nodes} tau | err<={tgt}{k0_part}{dt_full}"
        if len(line) > WIDTH:
            line = f"[minimax] line vp={vp}Ry ({pts}pt): N={nodes} | err<={tgt}{k0_part}{dt_tight}"
        return line[:WIDTH]

    x_min = float(row["x_min"])
    x_max = float(row["x_max"])
    ratio = x_max / max(x_min, 1e-300)
    n = int(row["nodes"])
    err = float(row["error"])
    tgt_val = row.get("target")
    err_s = _fmt_sci_compact(err, 1)
    if tgt_val is not None and float(tgt_val) > 0.0:
        cmp_op = "<=" if err <= float(tgt_val) * (1.0 + 1e-9) else ">"
        tgt_s = _fmt_eps_short(float(tgt_val))
        err_full = f"err={err_s} {cmp_op} {tgt_s}"
        err_tight = f"err={err_s}{cmp_op}{tgt_s}"
    else:
        err_full = f"err={err_s}"
        err_tight = err_full

    e_lo = _fmt_g_compact(x_min, 3)
    e_hi = _fmt_g_compact(x_max, 3)
    r_s = _fmt_g_compact(ratio, 4)
    r_s3 = _fmt_g_compact(ratio, 3)

    if kind == "static":
        candidates = (
            f"[minimax] static 1/x: N={n} tau | E=[{e_lo}, {e_hi}] Ry (R={r_s}) | {err_full}{k0_part}{dt_full}",
            f"[minimax] static 1/x: N={n} tau | E=[{e_lo},{e_hi}] Ry (R={r_s3}) | {err_tight}{k0_part}{dt_tight}",
            f"[minimax] static: N={n} tau | E=[{e_lo},{e_hi}]Ry R={r_s3} | {err_tight}{k0_part}{dt_tight}",
            f"[minimax] static: N={n} | [{e_lo},{e_hi}]Ry R={r_s3} | {err_tight}{k0_part}{dt_tight}",
        )
    elif kind == "imag":
        wp = _fmt_g_compact(row.get("omega_ry", 0.0), 3)
        src = str(row.get("source", "")).lower()
        tag = "analytic" if "analytic" in src else "minimax"
        odd = row.get("odd_error")
        odd_part = (f" | odd={_fmt_sci_compact(odd, 1)}"
                    if (odd is not None and math.isfinite(float(odd))) else "")
        candidates = (
            f"[minimax] imag iwp={wp} Ry ({tag}): N={n} tau | R={r_s} | {err_full}{odd_part}{k0_part}{dt_full}",
            f"[minimax] imag iwp={wp}Ry ({tag}): N={n} tau | R={r_s3} | {err_tight}{odd_part}{k0_part}{dt_tight}",
            f"[minimax] imag iwp={wp}Ry ({tag}): N={n} | R={r_s3} | {err_tight}{odd_part}{dt_tight}",
        )
    else:
        wp = _fmt_g_compact(row.get("omega_ry", 0.0), 3)
        candidates = (
            f"[minimax] {kind} wp={wp} Ry: N={n} tau | R={r_s} | {err_full}{k0_part}{dt_full}",
            f"[minimax] {kind} wp={wp}Ry: N={n} tau | R={r_s3} | {err_tight}{k0_part}{dt_tight}",
            f"[minimax] {kind} wp={wp}Ry: N={n} | R={r_s3} | {err_tight}{dt_tight}",
        )
    for cand in candidates:
        if len(cand) <= WIDTH:
            return cand
    return candidates[-1][:WIDTH]


def emit_minimax_summary(
    row: dict, *, elapsed_s: float | None = None, kappa0: float | None = None,
    record_dedup: bool = True,
) -> str:
    """Record ONE crisp ``<= 92``-col ``[minimax]`` summary line at DEBUG on rank 0."""
    from common.log import get_logger
    from common.timing import _rank0
    line = format_minimax_summary(row, elapsed_s=elapsed_s, kappa0=kappa0)
    if record_dedup:
        _EMITTED_MINIMAX_SIGS.add(_minimax_rule_sig(row))
    if _rank0():
        get_logger(__name__).debug(line)
    return line


def format_head_dft_summary(
    response,
    *,
    config=None,
    meta=None,
    elapsed_s: float | None = None,
    occupation_state=None,
    skipped_source: str | None = None,
) -> str:
    """Format ONE crisp ``<= 92``-col ``[head_dft]`` summary line for insulators or metals."""
    if skipped_source is not None:
        base = os.path.basename(str(skipped_source))
        prefix = "[head_dft] skipped (reusing certified tangential head from "
        avail = WIDTH - len(prefix) - 1
        if len(base) > avail:
            base = base[:max(avail - 3, 1)] + "..."
        return f"{prefix}{base})"

    dt_full = f" | {float(elapsed_s):.2f} s" if elapsed_s is not None else ""
    dt_tight = f" | {float(elapsed_s):.2f}s" if elapsed_s is not None else ""

    # Geometry & source label
    sys_dim = getattr(getattr(config, "system", None), "sys_dim", None)
    if sys_dim is None:
        sys_dim = getattr(config, "sys_dim", None)
    dim_tag = {0: "0D", 1: "1D", 2: "2D-slab", 3: "3D"}.get(
        int(sys_dim) if sys_dim is not None else -1, "")
    dim_short = {0: "0D", 1: "1D", 2: "2D", 3: "3D"}.get(
        int(sys_dim) if sys_dim is not None else -1, "")

    dense_file = getattr(getattr(config, "head", None), "dense_file", None)
    if dense_file:
        src_tag = f"dense={os.path.basename(str(dense_file))}"
        if len(src_tag) > 22:
            src_tag = "dense"
    else:
        src_tag = _head_source_filename(config)

    is_metal = occupation_state is not None
    tags_long = [src_tag] + ([dim_tag] if dim_tag else []) + (["metal"] if is_metal else [])
    tags_short = [src_tag] + ([dim_short] if dim_short else []) + (["metal"] if is_metal else [])

    omegas = getattr(response, "omegas", None)
    nw = len(omegas) if omegas is not None else 0
    b0 = getattr(meta, "b_id_0", None)
    b4 = getattr(meta, "b_id_4_chi_user", None)
    nelec = getattr(meta, "nelec", None)
    band_full = ""
    band_short = ""
    if b0 is not None and b4 is not None:
        occ_full = f" (occ={int(nelec)})" if (nelec is not None and not is_metal) else ""
        occ_short = f" occ={int(nelec)}" if (nelec is not None and not is_metal) else ""
        band_full = f" | bands=[{int(b0)},{int(b4)}){occ_full}"
        band_short = f" | b=[{int(b0)},{int(b4)}){occ_short}"

    # Optical / Drude diagnostic diagonal
    diag_full = ""
    diag_short = ""
    drude = getattr(response, "drude_tensor", None)
    if is_metal and drude is not None:
        try:
            d_arr = np.real(np.diag(np.asarray(drude, dtype=np.complex128))) * (8.0 * np.pi)
            if d_arr.size == 3 and np.all(np.isfinite(d_arr)):
                vals_f = ", ".join(f"{float(v):.2f}" for v in d_arr)
                vals_s = ",".join(f"{float(v):.2f}" for v in d_arr)
                diag_full = f" | Drude=({vals_f}) Ry^2"
                diag_short = f" | Drude=({vals_s})Ry^2"
        except (TypeError, ValueError, IndexError) as exc:
            from common.log import get_logger
            get_logger(__name__).debug("head_dft Drude summary skipped: %s", exc)
    elif not is_metal:
        s_dir = getattr(response, "S_direct", None)
        if s_dir is not None and omegas is not None and len(omegas) > 0:
            try:
                om_arr = np.asarray(omegas, dtype=np.complex128)
                idx0 = int(np.argmin(np.abs(om_arr)))
                s0 = np.asarray(s_dir[idx0], dtype=np.complex128)
                if s0.shape == (3, 3):
                    eps0 = 1.0 - 8.0 * np.pi * np.real(np.diag(s0))
                    if np.all(np.isfinite(eps0)):
                        vals_f = ", ".join(f"{float(v):.2f}" for v in eps0)
                        vals_s = ",".join(f"{float(v):.2f}" for v in eps0)
                        diag_full = f" | eps_0(IP)=({vals_f})"
                        diag_short = f" | eps_0(IP)=({vals_s})"
            except (TypeError, ValueError, IndexError) as exc:
                from common.log import get_logger
                get_logger(__name__).debug("head_dft eps0 summary skipped: %s", exc)

    candidates = (
        f"[head_dft] full q->0 ({', '.join(tags_long)}): nw={nw}{band_full}{diag_full}{dt_full}",
        f"[head_dft] ({', '.join(tags_short)}): nw={nw}{band_short}{diag_short}{dt_tight}",
        f"[head_dft] {src_tag}: nw={nw}{band_short}{diag_short}{dt_tight}",
        f"[head_dft] nw={nw}{band_short}{diag_short}{dt_tight}",
    )
    for cand in candidates:
        if len(cand) <= WIDTH:
            return cand
    return candidates[-1][:WIDTH]


def slab_lz_bohr(*, wfn=None, meta=None) -> float | None:
    """Supercell height ``L_z`` (bohr) along the out-of-plane slab axis, or ``None``."""
    for obj in (wfn, meta):
        if obj is None:
            continue
        bvec = getattr(obj, "bvec", None)
        if bvec is not None:
            try:
                blat = float(getattr(obj, "blat", 1.0) or 1.0)
                b_cart = np.asarray(bvec, dtype=np.float64) * blat
                if b_cart.shape == (3, 3) and np.all(np.isfinite(b_cart)):
                    b3_norm = float(np.linalg.norm(b_cart[2]))
                    if b3_norm > 0.0:
                        return float(2.0 * np.pi / b3_norm)
            except (TypeError, ValueError):
                pass
        avec = getattr(obj, "avec", None)
        if avec is not None:
            try:
                alat = float(getattr(obj, "alat", 1.0) or 1.0)
                a_cart = np.asarray(avec, dtype=np.float64) * alat
                if a_cart.shape == (3, 3) and np.all(np.isfinite(a_cart)):
                    area = float(np.linalg.norm(np.cross(a_cart[0], a_cart[1])))
                    vol = float(
                        getattr(obj, "cell_volume", 0.0)
                        or getattr(meta, "cell_volume", 0.0)
                        or abs(float(np.dot(a_cart[2], np.cross(a_cart[0], a_cart[1]))))
                    )
                    if area > 0.0 and vol > 0.0:
                        return float(vol / area)
                    a3_norm = float(np.linalg.norm(a_cart[2]))
                    if a3_norm > 0.0:
                        return a3_norm
            except (TypeError, ValueError):
                pass
    return None


def format_dielectric_tensor_details(
    s_cart,
    *,
    label: str,
    sys_dim: int | None = None,
    wfn=None,
    meta=None,
) -> list[tuple[str, str]]:
    """Format full 3x3 Cartesian dielectric tensor ``eps = I - 8*pi*Re(S)`` plus
    vacuum-independent 2D polarizability ``alpha_2D = -2*L_z*Re(S)`` on 2D slabs."""
    s_arr = np.asarray(s_cart, dtype=np.complex128)
    if s_arr.shape != (3, 3) or not np.all(np.isfinite(s_arr)):
        return []
    s_sym = 0.5 * (np.real(s_arr) + np.real(s_arr).T)
    eps = np.eye(3, dtype=np.float64) - 8.0 * np.pi * s_sym
    if not np.all(np.isfinite(eps)):
        return []
    eps_clean = np.where(np.abs(eps) < 5e-3, 0.0, eps)
    fw = max(6, max(len(f"{float(v):.2f}") for v in eps_clean.reshape(-1)))
    mat_lines = [
        "[" + ", ".join(f"{float(eps_clean[i, j]):>{fw}.2f}" for j in range(3)) + "]"
        for i in range(3)
    ]
    out: list[tuple[str, str]] = [(label, "\n".join(mat_lines))]
    if sys_dim is not None and int(sys_dim) == 2:
        lz = slab_lz_bohr(wfn=wfn, meta=meta)
        if lz is not None and np.isfinite(lz) and lz > 0.0:
            alpha = -2.0 * float(lz) * s_sym
            ax, ay = float(alpha[0, 0]), float(alpha[1, 1])
            axy = float(alpha[0, 1])
            if np.isfinite(ax) and np.isfinite(ay):
                ax_a, ay_a = ax * BOHR_TO_ANG, ay * BOHR_TO_ANG
                if abs(axy) >= 5e-3:
                    axy_a = axy * BOHR_TO_ANG
                    alpha_txt = (
                        f"xx = {ax:.2f}, yy = {ay:.2f}, xy = {axy:.2f} bohr\n"
                        f"({ax_a:.2f}, {ay_a:.2f}, {axy_a:.2f} A)"
                    )
                else:
                    alpha_txt = f"xx = {ax:.2f}, yy = {ay:.2f} bohr ({ax_a:.2f}, {ay_a:.2f} A)"
                out.append(("alpha_2D (-2 L_z S)", alpha_txt))
    return out


def emit_head_dft_summary(
    response,
    *,
    config=None,
    meta=None,
    wfn=None,
    elapsed_s: float | None = None,
    occupation_state=None,
    skipped_source: str | None = None,
) -> str:
    """Emit a clean timestamped milestone card for the DFT q->0 head on rank 0."""
    from common.log import get_logger
    from common.timing import _rank0
    line = format_head_dft_summary(
        response, config=config, meta=meta, elapsed_s=elapsed_s,
        occupation_state=occupation_state, skipped_source=skipped_source,
    )
    if _rank0():
        get_logger(__name__).debug(line)
        if skipped_source is not None:
            emit_milestone(
                f"Reused certified tangential q->0 head ({os.path.basename(str(skipped_source))})",
                elapsed_s=elapsed_s,
            )
            return line
        sys_dim = getattr(getattr(config, "system", None), "sys_dim", None)
        if sys_dim is None:
            sys_dim = getattr(config, "sys_dim", None)
        dim_int = int(sys_dim) if sys_dim is not None else None
        dim_short = {0: "0D", 1: "1D", 2: "2D", 3: "3D"}.get(
            dim_int if dim_int is not None else -1, "")
        dense_file = getattr(getattr(config, "head", None), "dense_file", None)
        src_tag = os.path.basename(str(dense_file)) if dense_file else _head_source_filename(config)
        omegas = getattr(response, "omegas", None)
        nw = len(omegas) if omegas is not None else 0
        ctx_parts = [src_tag] + ([dim_short] if dim_short else []) + ([f"nw={nw}"] if nw else [])
        details: list[tuple[str, str]] = []
        b0 = getattr(meta, "b_id_0", None)
        b4 = getattr(meta, "b_id_4_chi_user", None)
        nelec = getattr(meta, "nelec", None)
        is_metal = occupation_state is not None
        if b0 is not None and b4 is not None:
            occ_txt = f" ({int(nelec)} occ)" if (nelec is not None and not is_metal) else (" (metal)" if is_metal else "")
            details.append(("bands", f"[{int(b0) + 1}:{int(b4)}]{occ_txt}"))
        drude = getattr(response, "drude_tensor", None)
        if is_metal and drude is not None:
            try:
                d_arr = np.real(np.diag(np.asarray(drude, dtype=np.complex128))) * (8.0 * np.pi)
                if d_arr.size == 3 and np.all(np.isfinite(d_arr)):
                    ov_tag = (
                        " (deck override)"
                        if getattr(response, "drude_omega_p_override_ev", None) is not None
                        else ""
                    )
                    details.append(("Drude", "(" + ", ".join(f"{float(v):.2f}" for v in d_arr) + f") Ry^2{ov_tag}"))
            except (TypeError, ValueError, IndexError):
                pass
            kp_ov_r = getattr(response, "static_kappa_override_bohr", None)
            if kp_ov_r is not None:
                details.append((
                    "Thomas-Fermi",
                    f"kappa_TF = {float(kp_ov_r):.4f} bohr^-1 (deck override)",
                ))
        elif not is_metal:
            s_dir = getattr(response, "S_direct", None)
            if s_dir is not None and omegas is not None and len(omegas) > 0:
                try:
                    idx0 = int(np.argmin(np.abs(np.asarray(omegas, dtype=np.complex128))))
                    s0 = np.asarray(s_dir[idx0], dtype=np.complex128)
                    if s0.shape == (3, 3):
                        eps_lbl = "eps_0 (IP, supercell)" if dim_int == 2 else "eps_0 (IP, Cart.)"
                        details.extend(format_dielectric_tensor_details(
                            s0, label=eps_lbl, sys_dim=dim_int, wfn=wfn, meta=meta,
                        ))
                except (TypeError, ValueError, IndexError):
                    pass
        emit_milestone(
            f"Built DFT q->0 head ({', '.join(ctx_parts)})",
            elapsed_s=elapsed_s,
            details=details,
        )
    return line


def log_chi_rules(*, elapsed_s: float | None = None) -> None:
    """Emit newly recorded screening quadrature rules as crisp ``<= 92``-col ``[minimax]`` lines."""
    from common.log import get_logger, record
    new_items = quadrature_log.unshown_chi_rules()
    if not new_items:
        return
    keys = [k for k, _ in new_items]
    rules = [v for _, v in new_items]
    log = get_logger(__name__)
    log.debug("chi0 rules", extra=record("screening.chi0_rules", rules=rules))
    for i, r in enumerate(rules):
        sig = _minimax_rule_sig(r)
        if sig in _EMITTED_MINIMAX_SIGS:
            _EMITTED_MINIMAX_SIGS.discard(sig)
            continue
        dt = elapsed_s if (elapsed_s is not None and len(rules) == 1) else None
        emit_minimax_summary(r, elapsed_s=dt, record_dedup=False)
    quadrature_log.mark_chi_shown(keys)


#: A Sigma window's physical contour type as the table names it.
_SIGMA_TYPE_NAME = {
    "crossing": "real-time",
    "sign_definite_positive": "imaginary-time",
    "sign_definite_negative": "imaginary-time",
}
#: Verbose-mode kind names and sign conditions.
_SIGMA_KIND_NAME = {"crossing": "crossing", "sign_definite_positive": "sign-definite",
                    "sign_definite_negative": "sign-definite"}
_SIGMA_KIND_SIGN = {"sign_definite_positive": ("d", ">", "0"),
                    "sign_definite_negative": ("d", "<", "0")}
#: A window name's branch: ``ω≥E_F cond:resonant`` is the branch ``omega >= E_F``
#: and the window ``cond:resonant``.
_BRANCH = re.compile(r"^(?:ω|omega)\s*(≥|>=|≤|<=|<|>)\s*(\S+)\s+(.+)$")
_OPERATOR = {"≥": ">=", "≤": "<="}
_BRANCH_LABEL = {
    ">=": "omega >= E_F (conduction)",
    "<": "omega <  E_F (valence)",
    "<=": "omega <= E_F (valence)",
    ">": "omega >  E_F (conduction)",
}


def _window_branch(name: str) -> tuple[str, str, str, str]:
    """``(variable, operator, bound, window)`` of a Sigma window's name; the
    first three are blank when the name has no branch."""
    match = _BRANCH.match(str(name))
    if not match:
        return "", "", "", str(name)
    return "omega", _OPERATOR.get(match.group(1), match.group(1)), match.group(2), match.group(3)


def _fmt_eps_short(eps: float) -> str:
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{float(eps):.0e}")


def _fmt_ratio_bound(val: float, *, signed: bool = True) -> str:
    """Compact dimensionless ``Re d / eta`` bound (signed or unsigned magnitude)."""
    v = float(val) if signed else abs(float(val))
    av = abs(v)
    if av >= 1000.0:
        return f"{v:+.0f}" if signed else f"{v:.0f}"
    if av >= 10.0:
        return f"{v:+.1f}" if signed else f"{v:.1f}"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def _format_sigma_span(lo: float, hi: float, *, crossing: bool) -> str:
    """Format ``Re d / eta`` span: signed brackets for crossing (real-time) windows,
    sorted positive magnitudes ``[small, large]`` for sign-definite (imaginary-time)."""
    if crossing:
        return f"[{_fmt_ratio_bound(lo, signed=True)}, {_fmt_ratio_bound(hi, signed=True)}]"
    a, b = sorted((abs(float(lo)), abs(float(hi))))
    return f"[{_fmt_ratio_bound(a, signed=False)}, {_fmt_ratio_bound(b, signed=False)}]"


def _window_accuracy_cell(w: dict) -> str:
    """Readable accuracy bound for a Sigma quadrature window."""
    eps = float(w.get("eps", 0.0) or 0.0)
    sup = float(w.get("sup_error", 0.0) or 0.0)
    if eps > 0.0 and sup <= eps * 1.001:
        return f"< {_fmt_eps_short(eps)} rel"
    if sup > 0.0:
        return f"{sup:.1e} rel"
    return "-"


def sigma_rule_detail_lines(geometry: dict, *, energies_ev=None,
                            verbose: bool = False) -> tuple[str, list[str]]:
    """The ``Sigma rules`` summary line and the quadrature window table.

    In default mode, each window prints its physical integration type
    (``real-time`` for crossing windows, ``imaginary-time`` for sign-definite
    windows), dimensionless ``Re d / eta`` span, broadening ``eta`` (eV),
    node count, and certified relative accuracy (strictly <= 79 cols so it fits
    at column 13 inside a 92-column card).  ``verbose=True`` adds ``sup/eps``,
    ``kappa``, and rule provenance.
    """
    eta = float(geometry["eta_ry"])
    count = int(geometry.get("n_windows", 0))
    windows = [window for branch in geometry.get("branches", ())
               for window in branch["windows"]]
    rt_nodes = sum(int(w["node_count"]) for w in windows
                   if _SIGMA_TYPE_NAME.get(w["kind"]) == "real-time")
    it_nodes = sum(int(w["node_count"]) for w in windows
                   if _SIGMA_TYPE_NAME.get(w["kind"]) == "imaginary-time")
    head_parts = [f"{count} window{'' if count == 1 else 's'}"]
    if "distinct_tau_count" in geometry:
        tot_u = int(geometry["distinct_tau_count"])
        head_parts.append(f"{tot_u} unique nodes")
    elif windows:
        head_parts.append(f"{rt_nodes + it_nodes} nodes")
    if rt_nodes or it_nodes:
        head_parts[-1] += f" ({rt_nodes} RT, {it_nodes} IT)"
    head = ", ".join(head_parts)
    if energies_ev is not None:
        lo, hi = (float(v) for v in energies_ev)
        head = f"span {lo:+.2f} .. {hi:+.2f} eV about E_F; " + head
    if not windows:
        return head, []
    parts = [_window_branch(w["name"]) for w in windows]
    if verbose:
        w_name = max([6] + [len(p[3]) for p in parts]) + 2
        w_kind = max(len(name) for name in _SIGMA_KIND_NAME.values())
        header = (f"{'window':<{w_name}} {'kind':<{w_kind}} {'sign':<5} {'Re d / eta':^16} "
                  f"{'nodes':>5} {'sup/eps':>7} {'kappa':>7} rule")
        rows = [header, underline(header)]
        branch = None
        for (var, op, bound, name), w in zip(parts, windows):
            if var and (var, op, bound) != branch:
                branch = (var, op, bound)
                rows.append(f"{var} {op:<2} {bound}")
            w_eta = float(w.get("eta_ry", eta) or eta)
            lo, hi = (float(v) / w_eta for v in w["box_ry"][:2])
            sign = _SIGMA_KIND_SIGN.get(w["kind"])
            sign = f"{sign[0]} {sign[1]} {sign[2]}" if sign else ""
            kind = _SIGMA_KIND_NAME.get(w["kind"], str(w["kind"]))
            ratio = float(w["sup_error"]) / float(w["eps"])
            rows.append(
                f"{'  ' + name if var else name:<{w_name}} {kind:<{w_kind}} {sign:<5} "
                f"{fixed(lo)} .. {fixed(hi)} {int(w['node_count']):>5} "
                f"{fixed(ratio):>7} {float(w['kappa_max']):>7.1e} "
                f"{_rule_source(w['rule_source'])}")
        return head, rows

    w_name = min(max([16] + [len(p[3]) + (2 if p[0] else 0) for p in parts]), 26)
    w_type = 14
    w_eta = 4
    w_nodes = 5
    w_acc = 10
    formatted_spans = []
    for w in windows:
        w_eta_val = float(w.get("eta_ry", eta) or eta)
        lo, hi = (float(v) / w_eta_val for v in w["box_ry"][:2])
        is_crossing = (_SIGMA_TYPE_NAME.get(w["kind"]) == "real-time")
        formatted_spans.append(_format_sigma_span(lo, hi, crossing=is_crossing))
    w_span = max(10, *(len(s) for s in formatted_spans))
    # Prefer 2 spaces between columns while staying strictly <= 79 chars inside col-13 card.
    max_inner = WIDTH - 13
    gaps = [2, 2, 2, 2, 2]
    fixed_cols = w_name + w_type + w_span + w_eta + w_nodes + w_acc
    for g_idx in (4, 3, 2, 1, 0):
        if fixed_cols + sum(gaps) <= max_inner:
            break
        gaps[g_idx] = 1
    if fixed_cols + sum(gaps) > max_inner:
        w_name = max(14, max_inner - (w_type + w_span + w_eta + w_nodes + w_acc + sum(gaps)))
    g0, g1, g2, g3, g4 = (" " * g for g in gaps)
    header = (f"{'window':<{w_name}}{g0}{'type':<{w_type}}{g1}{'Re d / eta':^{w_span}}{g2}"
              f"{'eta':>{w_eta}}{g3}{'nodes':>{w_nodes}}{g4}{'accuracy':<{w_acc}}").rstrip()
    rule = (f"{'-' * w_name}{g0}{'-' * w_type}{g1}{'-' * w_span}{g2}"
            f"{'-' * w_eta}{g3}{'-' * w_nodes}{g4}{'-' * w_acc}")
    rows = [header, rule]
    branch = None
    for (var, op, bound, name), w, span_s in zip(parts, windows, formatted_spans):
        if var and (var, op, bound) != branch:
            branch = (var, op, bound)
            rows.append(_BRANCH_LABEL.get(op, f"{var} {op} {bound}"))
        w_eta_val = float(w.get("eta_ry", eta) or eta)
        w_type_s = _SIGMA_TYPE_NAME.get(w["kind"], str(w["kind"]))
        label = ("  " + name if var else name)[:w_name]
        eta_ev = w_eta_val * RYD_TO_EV
        acc = _window_accuracy_cell(w)
        rows.append(
            f"{label:<{w_name}}{g0}{w_type_s:<{w_type}}{g1}{span_s:^{w_span}}{g2}"
            f"{eta_ev:>{w_eta}.2f}{g3}{int(w['node_count']):>{w_nodes}}{g4}{acc:<{w_acc}}".rstrip())
    rows.append("(eta in eV)")
    return head, rows


def _rule_source(source) -> str:
    """A Sigma window rule's origin in plain words, no digests or rule tags:
    ``built`` (fitted for this window), ``rebuilt`` (an SC map refitted it:
    ``rebuild:sc-fixed:...``) or ``reused`` (another window's or an earlier
    map's rule: ``plan:<digest>``, ``scope:<digest>``, ``hit:sc-fixed``,
    ``resume:sc-fixed``); ``init:<source>`` reads as its source."""
    source = str(source)
    while source.startswith("init:"):
        source = source[len("init:"):]
    if source.startswith("rebuild"):
        return "rebuilt"
    if source.startswith(("plan:", "scope:", "hit:", "resume:")):
        return "reused"
    if source == "analytic-line":
        return "analytic"
    return source.split(":", 1)[0]


def log_sigma_rules(geometry: dict, *, omega_grid_ry=None,
                    efermi_ev: float | None = None,
                    reference: str | None = None,
                    elapsed_s: float | None = None) -> None:
    """The Sigma rule plan under stage 3 as a timestamped milestone card."""
    from runtime import debug_print_enabled
    if quadrature_log.sigma_plan()[1] != 1:
        return
    energies = None
    if omega_grid_ry is not None and np.size(omega_grid_ry):
        grid = np.asarray(omega_grid_ry, dtype=np.float64) * RYD_TO_EV
        energies = (float(np.min(grid)), float(np.max(grid)))
    verbose = bool(debug_print_enabled())
    head, rows = sigma_rule_detail_lines(geometry, energies_ev=energies, verbose=verbose)
    details: list[tuple[str, str]] = []
    if efermi_ev is not None:
        ref = f" ({reference})" if reference else ""
        details.append(("Fermi level", f"E_F = {float(efermi_ev):.3f} eV{ref}"))
    if energies is not None:
        details.append(("energy span", f"{energies[0]:+.2f} .. {energies[1]:+.2f} eV about E_F"))
    summary_only = head.split("; ", 1)[-1] if "; " in head else head
    details.append(("quadrature", summary_only))
    if elapsed_s is None and "planning_seconds" in geometry:
        elapsed_s = float(geometry["planning_seconds"])
    emit_milestone(
        "Built self-energy quadrature integration rules",
        elapsed_s=elapsed_s,
        details=details,
        raw_lines=rows,
    )
    quadrature_log.mark_shown("sigma")


# ── stage rows ───────────────────────────────────────────────────────────────
def v_q_detail(*, n_q: int, n_mu: int, seconds: float | None = None,
               restart_file=None) -> str:
    """The stage-1 ``V(q)`` row: how many q and the matrix size (or the
    restart file it was read from).  No wall: the ``=>`` line carries the
    stage's; ``seconds`` is accepted and unused."""
    text = f"{int(n_q)} q, {int(n_mu)} x {int(n_mu)} per q"
    if restart_file:
        return text + f", read from {os.path.basename(str(restart_file))}"
    return text


def w_roles_detail(roles, *, n_q: int, trs_allowed: bool = True) -> str:
    """The stage-2 ``W roles`` row: each screened W the self-energy reads,
    with its frequency, and the q set the Dyson series ran on.

    ``roles`` are ``(role, omega_ry complex or None)``.
    """
    parts = []
    for role, omega in roles:
        notes = []
        name = {"static": "W(0)"}.get(str(role), str(role))
        if omega is not None:
            omega = complex(omega)
            if str(role) == "probe":
                name = "W(i omega_p)" if omega.real == 0.0 else "W(omega_p)"
            notes.append("omega 0" if omega == 0 else
                         f"omega {omega.imag * RYD_TO_EV:.1f}i eV" if omega.real == 0.0 else
                         f"omega {omega.real * RYD_TO_EV:.1f} eV")
        if role == "probe" and not trs_allowed:
            notes.append("ordered orientations")
        parts.append(name + (f" ({', '.join(notes)})" if notes else ""))
    return ", ".join(parts) + f"; Dyson on {int(n_q)} q"


def head_detail(config) -> str:
    """The stage-2 ``q->0 head`` row: the head correction and its source."""
    head = config.head.correction.value
    if head == "off":
        return "off: no q->0 cell term"
    source = str(config.head.wcoul0_source)
    return f"{head}, " + ("local fields, " if head == "full" else "no local fields, ") + (
        _HEAD_SOURCE.get(source, f"source {source}"))


def log_stage_row(label: str, value: str, *, stage: str = "detail") -> None:
    """One ``label value`` row under the current stage of the main log."""
    from common.log import block, get_logger
    get_logger(__name__).info(value, extra=block(stage, label=label))


# ── setup blocks: AUXILIARY INPUT FILES, ELECTRONIC STRUCTURE, BAND WINDOWS ──
def _same_path(a, b) -> bool:
    """Whether two paths name the same file (both unset counts as different)."""
    if not a or not b:
        return False
    return os.path.realpath(str(a)) == os.path.realpath(str(b))


_PREFLIGHT_K_RE = re.compile(r"\b(\d+\s+(?:IBZ\s+)?k)\b")
_PREFLIGHT_BAND_RE = re.compile(r"\bbands\s+(\[\d+:\d+\])")


def _merge_onebody_preflight_rows(rows):
    """Merge validated ``H0 = K + V_ion`` and ``dipole mtx. els.`` rows when both
    resolve to the same ``onebody.h5`` file (after both passed preflight)."""
    from common.input_preflight import InputFileRow

    kin_idx = next((i for i, r in enumerate(rows) if r.role == "H0 = K + V_ion"), None)
    dip_idx = next((i for i, r in enumerate(rows) if r.role == "dipole mtx. els."), None)
    if kin_idx is None or dip_idx is None:
        return list(rows)
    kin_r, dip_r = rows[kin_idx], rows[dip_idx]
    if kin_r.filename != dip_r.filename:
        return list(rows)

    def _parts(det: str) -> tuple[str | None, str | None]:
        km = _PREFLIGHT_K_RE.search(det)
        bm = _PREFLIGHT_BAND_RE.search(det)
        return (km.group(1) if km else None), (bm.group(1) if bm else None)

    k_kin, b_kin = _parts(kin_r.details)
    k_dip, b_dip = _parts(dip_r.details)
    if b_kin and b_dip:
        if k_kin and k_dip and k_kin == k_dip:
            combined = f"H0 {b_kin}, dipoles {b_dip} ({k_kin})"
        else:
            kin_s = f"H0 {b_kin}" + (f" ({k_kin})" if k_kin else "")
            dip_s = f"dipoles {b_dip}" + (f" ({k_dip})" if k_dip else "")
            combined = f"{kin_s}; {dip_s}"
            if len(combined) > 40:
                k_k_s = k_kin.replace(" IBZ k", " IBZ") if k_kin else ""
                k_d_s = k_dip.replace(" IBZ k", " IBZ") if k_dip else ""
                combined = (
                    f"H0 {b_kin}" + (f" ({k_k_s})" if k_k_s else "")
                    + f", dip {b_dip}" + (f" ({k_d_s})" if k_d_s else "")
                )
    else:
        combined = f"H0: {kin_r.details}; dipoles: {dip_r.details}"

    merged = InputFileRow("H0=K+V_ion, dipoles", kin_r.filename, kin_r.size, combined)
    out = []
    for i, r in enumerate(rows):
        if i == kin_idx:
            out.append(merged)
        elif i == dip_idx:
            continue
        else:
            out.append(r)
    return out


def _dft_gap_ev(wfn, band_slices) -> float | None:
    """Fundamental DFT gap in eV from ``wfn.energies`` and ``band_slices.b2``."""
    try:
        energies = np.asarray(wfn.energies, dtype=np.float64)
        if energies.ndim == 3:
            energies = energies[0]
        if energies.ndim != 2 or band_slices is None:
            return None
        n_occ = int(band_slices.b2)
        if n_occ <= 0 or n_occ >= energies.shape[1]:
            return None
        ev = float(np.max(energies[:, n_occ - 1]))
        ec = float(np.min(energies[:, n_occ]))
        if not (np.isfinite(ev) and np.isfinite(ec)):
            return None
        return (ec - ev) * RYD_TO_EV
    except Exception:                       # noqa: BLE001
        return None


def _wfn_occupations_are_integer(wfn) -> bool | None:
    """Detect whether WFN occupations are exact integers, fractional, or unknown."""
    exact = getattr(wfn, "occupations_are_exact_integer", None)
    if isinstance(exact, (bool, np.bool_)):
        return bool(exact)
    for attr in ("occs", "occupations"):
        raw = getattr(wfn, attr, None)
        if raw is None:
            continue
        try:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.size > 0 and np.all(np.isfinite(arr)):
                return bool(float(np.max(np.abs(arr - np.rint(arr)))) < 1e-6)
        except (TypeError, ValueError):
            continue
    return None


def _qe_smearing_info(wfn) -> str | None:
    """Read QE ``<smearing degauss="..."/>`` from authenticated ``data-file-schema.xml``."""
    import xml.etree.ElementTree as ET
    try:
        resolve = getattr(wfn, "resolve_qe_symmetry", None)
        if not callable(resolve):
            return None
        binding = resolve()
        path = None if binding is None else getattr(binding, "schema_path", None)
        if not path or not os.path.isfile(str(path)):
            return None
        root = ET.parse(path).getroot()
        bands = root.find("output/band_structure")
        sm = bands.find("smearing") if bands is not None else None
        if sm is None:
            sm = root.find("input/bands/smearing")
        if sm is None:
            return None
        kind_raw = (sm.text or "").strip()
        kind = {
            "marzari-vanderbilt": "mv",
            "methfessel-paxton": "mp",
            "fermi-dirac": "fd",
            "gaussian": "gauss",
        }.get(kind_raw.lower(), kind_raw)
        degauss_raw = sm.attrib.get("degauss")
        parts = ["QE"]
        if kind:
            parts.append(kind)
        if degauss_raw is not None:
            # QE data-file-schema.xml stores degauss in Hartree (1 Ha = 2 Ry).
            dg_ry = 2.0 * float(degauss_raw)
            if np.isfinite(dg_ry) and dg_ry > 0.0:
                parts.append(f"{dg_ry:.3f} Ry")
        return " ".join(parts) if len(parts) > 1 else None
    except Exception:  # noqa: BLE001
        return None


def _electronic_state_text(wfn, band_slices, material_class: str) -> str:
    """Format the WAVEFUNCTIONS ``electronic`` row with integer/fractional occ & QE smearing."""
    occ_int = _wfn_occupations_are_integer(wfn)
    qe_sm = _qe_smearing_info(wfn)
    if material_class == "metal":
        ef = getattr(wfn, "efermi", None)
        ef_s = (
            f"E_F = {float(ef) * RYD_TO_EV:.3f} eV"
            if (ef is not None and np.isfinite(float(ef))) else None
        )
        occ_tag = "integer occ" if occ_int is True else "fractional occ"
        if ef_s and qe_sm:
            return f"metal ({ef_s}, {occ_tag}; {qe_sm})"
        if ef_s:
            return f"metal ({ef_s}, {occ_tag})"
        if qe_sm:
            return f"metal ({occ_tag}; {qe_sm})"
        return "metal (integer occupations)" if occ_int is True else "metal (fractional occupations)"
    gap = _dft_gap_ev(wfn, band_slices)
    base = f"{material_class}, DFT gap {gap:.3f} eV" if gap is not None else str(material_class)
    if occ_int is True:
        return f"{base} (integer occupations)"
    if occ_int is False:
        return f"{base} (fractional occ; {qe_sm})" if qe_sm else f"{base} (fractional occupations)"
    return f"{base} ({qe_sm})" if qe_sm else base


def wavefunction_lines(*, wfn, sym, n_bands: int, band_slices=None,
                       material_class: str | None = None,
                       sys_dim: int | None = None,
                       verbose: bool = False) -> list[str]:
    """The ELECTRONIC STRUCTURE (WFN.h5) block: dimensionality, k-grid, bands,
    spinor, magnetism, FFT grid, electrons, and electronic state (with DFT gap)."""
    grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    shift = np.asarray(getattr(wfn, "shift", (0, 0, 0)), dtype=np.float64).reshape(-1)[:3]
    shift_text = ("unshifted" if not np.any(np.abs(shift) > 1e-12) else
                  "shifted (" + ", ".join(f"{v:.2f}" for v in shift) + ")")
    n_full, n_red = int(sym.nk_tot), int(sym.nk_red)
    stored = (f"{n_full} full BZ, {n_red} IBZ" if n_red != n_full
              else f"{n_full} full BZ, all stored")
    bands = str(int(n_bands))
    if verbose and band_slices is not None:
        b = band_slices
        top = int(getattr(b, "b4_logical", b.b4))
        bands += f" ({band_slice(b.b0, top)} loaded"
        if int(b.b4) != top:
            bands += f", padded to {int(b.b4) - int(b.b0)}"
        bands += ")"
    nspinor = int(wfn.nspinor)
    nspin = int(getattr(wfn, "nspin", 1) or 1)
    if nspinor == 4:
        spinor = "four-component bispinor"
    elif nspinor == 2:
        spinor = "non-collinear two-component"
    elif nspin == 2:
        spinor = "collinear spin-polarized"
    else:
        spinor = "spin-unpolarized (scalar)"
    magnetic = (not bool(getattr(sym, "trs_allowed", True))) or (nspin == 2)
    rows: list[tuple[str, str]] = []
    if verbose:
        rows.append(("reader", str(getattr(wfn, "backend", "unknown"))))
    dim_str = dimensionality_text(sys_dim)
    if dim_str:
        rows.append(("dimensionality", dim_str))
    rows.extend([
        ("k-grid", f"{grid[0]}x{grid[1]}x{grid[2]} {shift_text} ({stored})"),
        ("bands", bands),
        ("spin", spinor),
        ("magnetic", "yes" if magnetic else "no"),
    ])
    fft = getattr(wfn, "fft_grid", None)
    if fft is not None:
        fft_str = " x ".join(str(int(v)) for v in np.asarray(fft).reshape(-1)[:3])
        ngkmax = int(getattr(wfn, "ngkmax", 0) or 0)
        if ngkmax > 0:
            fft_str += f" (ngkmax = {ngkmax})"
        rows.append(("FFT grid", fft_str))
    electrons = float(getattr(wfn, "num_electrons", np.nan))
    if np.isfinite(electrons):
        rows.append(("electrons", fmt_count(electrons)))
    try:
        from file_io.hybrid_metadata import resolve_wfn_hybrid_metadata
        hyb = resolve_wfn_hybrid_metadata(wfn, warn=False)
        if hyb.is_hybrid:
            rows.append(("hybrid DFT", hyb.summary_line()))
    except (ImportError, OSError, AttributeError, ValueError) as exc:
        from common.log import get_logger
        get_logger(__name__).debug("  [wavefunction_lines] hybrid metadata probe skipped: %s", exc)
    if material_class:
        rows.append(("electronic", _electronic_state_text(wfn, band_slices, str(material_class))))
    return kv_lines(rows)


def _window_energy_span(energies_ev: np.ndarray | None, ref_ev: float,
                        lo: int, hi: int) -> str:
    """``-170.28 .. +92.15`` eV relative to ``ref_ev``, or ``-`` if unavailable."""
    if energies_ev is None or hi <= lo or lo < 0 or hi > energies_ev.shape[1]:
        return "-"
    sub = energies_ev[:, lo:hi]
    if sub.size == 0 or not np.all(np.isfinite(sub)):
        return "-"
    e_lo = float(np.min(sub)) - ref_ev
    e_hi = float(np.max(sub)) - ref_ev
    if abs(e_lo) < 5e-3:
        e_lo = 0.0
    if abs(e_hi) < 5e-3:
        e_hi = 0.0
    return f"{e_lo:+7.2f} .. {e_hi:+6.2f}"


def _centroid_count_rule_summary(*, wfn, band_slices, zeta_ranges,
                                 centroids=None, meta=None) -> str | None:
    """Compact one-line ISDF centroid count + 5 meV rule prediction."""
    n_rmu = None
    if centroids is not None:
        n_rmu = int(getattr(centroids, "n_rmu", 0) or 0)
    elif meta is not None:
        n_rmu = int(getattr(meta, "n_rmu", 0) or 0)
    if not n_rmu:
        return None
    n_pad = int(getattr(meta, "n_rmu_padded", 0) or 0) if meta is not None else 0
    text = f"{n_rmu} ({n_pad} padded)" if (n_pad and n_pad != n_rmu) else str(n_rmu)
    try:
        atomic_numbers = getattr(wfn, "atomic_numbers", None)
        if atomic_numbers is not None and len(atomic_numbers) > 0:
            from centroid.count_rule import count_rule_for_windows
            rule, _ = count_rule_for_windows(
                left=zeta_ranges[0],
                right=zeta_ranges[1],
                nspinor=int(wfn.nspinor),
                n_occ_bands=int(band_slices.b2),
                n_electrons=float(getattr(wfn, "num_electrons", np.nan)),
                atomic_numbers=atomic_numbers,
                tolerance_mev=5.0,
            )
            pred = int(rule.refined)
            if pred >= 500:
                pred = int(round(pred, -1))
            ratio = float(n_rmu) / max(float(rule.refined), 1.0)
            text += f"; 5 meV RMS Sigma_x rule ~{pred} sites ({ratio:.2f}x)"
    except Exception as exc:                       # noqa: BLE001
        from common.log import get_logger
        get_logger(__name__).debug("Sigma_x rule annotation skipped: %s", exc)
    return text


def _metal_dft_efermi_ry(wfn) -> float | None:
    """Resolve QE's metallic DFT E_F (Ry) from the WFN's authenticated QE schema."""
    import xml.etree.ElementTree as ET
    resolve = getattr(wfn, "resolve_qe_symmetry", None)
    if not callable(resolve):
        return None
    binding = resolve()
    path = None if binding is None else getattr(binding, "schema_path", None)
    if not path:
        return None
    text = ET.parse(path).getroot().findtext("output/band_structure/fermi_energy")
    if text is None:
        return None
    val = 2.0 * float(text)
    return val if np.isfinite(val) else None


def band_window_lines(band_slices, zeta_ranges, *, wfn=None, centroids=None,
                      meta=None, material_class: str | None = None,
                      n_electrons: float | None = None, config=None,
                      verbose: bool = False) -> list[str]:
    """The BAND WINDOWS block: concise 3-column table with 1-based slice
    notation and energy spans, followed by requested-vs-selected notes and
    ISDF centroid / 5 meV rule summary."""
    b = band_slices
    b4_logical = int(getattr(b, "b4_logical", b.b4))
    chi_top = min(int(b.b4_chi), b4_logical)
    sig_top = min(int(b.b4_sigma), b4_logical)
    z_left = (int(zeta_ranges[0][0]), int(zeta_ranges[0][1]))
    z_right = (int(zeta_ranges[1][0]), min(int(zeta_ranges[1][1]), b4_logical))
    clipped_zeta_ranges = (z_left, z_right)

    energies_ev = None
    ref_ev = 0.0
    ref_label = "VBM"
    if wfn is not None and getattr(wfn, "energies", None) is not None:
        try:
            arr = np.asarray(wfn.energies, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 2 and arr.shape[1] >= max(int(b.b2), 1):
                energies_ev = arr * RYD_TO_EV
                if material_class == "metal":
                    ef_ry = None
                    try:
                        ef_ry = _metal_dft_efermi_ry(wfn)
                    except Exception:  # noqa: BLE001
                        ef_ry = None
                    if ef_ry is not None:
                        ref_ev = float(ef_ry) * RYD_TO_EV
                        ref_label = "E_F"
                    elif getattr(wfn, "efermi", None) is not None:
                        ref_ev = float(wfn.efermi) * RYD_TO_EV
                        ref_label = "midgap"
                    else:
                        ref_ev = float(np.max(energies_ev[:, int(b.b2) - 1]))
                else:
                    ref_ev = float(np.max(energies_ev[:, int(b.b2) - 1]))
        except Exception:                   # noqa: BLE001
            energies_ev = None

    zeta_note = "protected x summed"
    if z_right[1] < max(chi_top, sig_top):
        zeta_note = "narrowed via zeta_nband"
    table_rows: list[tuple[str, str, str]] = []
    if verbose:
        table_rows.append((
            "occupied", band_slice(b.b0, b.b2),
            _window_energy_span(energies_ev, ref_ev, int(b.b0), int(b.b2)),
        ))
        if int(b.b1) > int(b.b0):
            table_rows.append((
                "requested val", band_slice(b.b1, b.b2),
                _window_energy_span(energies_ev, ref_ev, int(b.b1), int(b.b2)),
            ))
    prot_span = _window_energy_span(energies_ev, ref_ev, int(b.b0), int(b.b3))
    if verbose and int(b.b1) > int(b.b0):
        prot_span += f" (incl. deep {band_slice(b.b0, b.b1)})"
    table_rows.extend([
        ("protected (QP)", band_slice(b.b0, b.b3), prot_span),
        ("chi0 / W sum", band_slice(b.b0, chi_top),
         _window_energy_span(energies_ev, ref_ev, int(b.b0), chi_top)),
        ("Sigma sum", band_slice(b.b0, sig_top),
         _window_energy_span(energies_ev, ref_ev, int(b.b0), sig_top)),
        ("zeta fit", f"{band_slice(*z_left)} x {band_slice(*z_right)}", zeta_note),
    ])
    sc_cfg = getattr(config, "sc", None) if config is not None else None
    fc = int(getattr(sc_cfg, "frozen_core_bands", 0) or 0) if sc_cfg is not None else 0
    if fc > 0 and getattr(getattr(config, "qp_solver", None), "value", None) == "self_consistent":
        table_rows.insert(
            0, ("frozen core", band_slice(0, fc),
                _window_energy_span(energies_ev, ref_ev, 0, fc)),
        )
    cc = getattr(meta, "coarse_class", None) if meta is not None else None
    n_coarse = int(getattr(cc, "n_coarse", 0) or 0) if cc is not None else 0
    if verbose and n_coarse > 0:
        semi_mode = str(getattr(sc_cfg, "semicore", "dft") or "dft") if sc_cfg is not None else "dft"
        floor_ev = float(getattr(cc, "coarse_floor_ev", -np.inf))
        semi_slice = None
        c_span = "-"
        if energies_ev is not None and np.isfinite(floor_ev):
            semi_mask = energies_ev < floor_ev
            b_idx = np.flatnonzero(np.any(semi_mask, axis=0))
            if b_idx.size > 0:
                b_lo, b_hi = int(b_idx[0]), int(b_idx[-1]) + 1
                semi_slice = band_slice(b_lo, b_hi)
                vals = energies_ev[semi_mask] - float(ref_ev)
                e_lo, e_hi = float(np.min(vals)), float(np.max(vals))
                if abs(e_lo) < 5e-3:
                    e_lo = 0.0
                if abs(e_hi) < 5e-3:
                    e_hi = 0.0
                c_span = f"{e_lo:+6.2f} .. {e_hi:+6.2f}"
                if int(semi_mask.sum()) != int(energies_ev.shape[0]) * int(b_idx.size):
                    c_span += f" ({n_coarse} k,b)"
        if semi_slice is None:
            semi_slice = f"{n_coarse} (k,state)"
        if getattr(getattr(config, "qp_solver", None), "value", None) == "self_consistent" and semi_mode == "dft":
            c_span += " (pinned E_DFT)"
        table_rows.append(("semicore", semi_slice, c_span))
    tx_skip = int(getattr(meta, "transverse_exchange_skip_bands", 0) or 0) if meta is not None else 0
    if tx_skip > 0:
        table_rows.append(("transverse skip", band_slice(0, tx_skip),
                           _window_energy_span(energies_ev, ref_ev, 0, tx_skip)))
    dens_stop = int(getattr(wfn, "physical_density_band_stop", 0) or 0) if wfn is not None else 0
    if material_class == "metal" and dens_stop > int(b.b2):
        table_rows.append(("density support", band_slice(0, dens_stop),
                           _window_energy_span(energies_ev, ref_ev, 0, dens_stop) + " (fractional occ)"))
    w_role = max(16, *(len(r[0]) for r in table_rows))
    w_band = max(19, *(len(r[1]) for r in table_rows))
    lines = table_lines(
        ("role", "bands", f"energy (eV, rel. {ref_label})"),
        table_rows,
        widths=(w_role, w_band, 0),
        align="lll",
    )
    centroid_line = _centroid_count_rule_summary(
        wfn=wfn, band_slices=band_slices, zeta_ranges=clipped_zeta_ranges,
        centroids=centroids, meta=meta,
    )
    if centroid_line:
        n_rmu_t = int(getattr(meta, "n_rmu_transverse", 0) or getattr(meta, "n_rmu_T", 0) or 0) if meta is not None else 0
        if n_rmu_t > 0:
            centroid_line += f"; transverse n_mu_T = {n_rmu_t}"
        lines.append("")
        lines.extend(kv_lines([("ISDF centroids", centroid_line)]))
    if verbose:
        v_rows = [("loaded at r_mu", band_slice(b.b0, b4_logical))]
        if int(b.b4) != b4_logical:
            v_rows.append(("band carrier", f"{band_slice(b.b0, b.b4)} "
                                           f"({int(b.b4) - b4_logical} zero-pad rows)"))
        lines.extend(kv_lines(v_rows))
    return lines


# ── RESULTS ──────────────────────────────────────────────────────────────────
def read_eqp_table(path, *, kpoints=None):
    """A BerkeleyGW ``eqp0.dat`` / ``eqp1.dat`` file read back.

    ``(k_labels, bands, e_dft_ev, e_qp_ev)``: the 1-based index of each k in
    ``kpoints`` (the run's stored list, matched by coordinates; file order when
    a k matches none), the band numbers, and the (nk, nb) DFT and QP columns
    in eV.  ``None`` when the file is missing or not a complete table.
    """
    if not path or not os.path.exists(path):
        return None
    ks, blocks = [], []
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                parts = line.split()
                if not parts or parts[0].startswith("#"):
                    continue
                raw = line.rstrip("\r\n")
                body_row = None
                if blocks and len(raw) >= 46:
                    try:
                        ispin = int(raw[0:8])
                        iband = int(raw[8:16])
                        edft = float(raw[16:31])
                        eqp = float(raw[31:46])
                        if ispin >= 1 and iband >= 1:
                            body_row = (iband, edft, eqp)
                    except ValueError:
                        body_row = None
                if body_row is not None:
                    blocks[-1].append(body_row)
                    continue
                try:
                    ispin = int(parts[0])
                except ValueError:                  # a k header: kx ky kz nb
                    ks.append([float(v) for v in parts[:3]])
                    blocks.append([])
                    continue
                if blocks and ispin >= 1 and len(parts) >= 4:      # spin band E_DFT E_QP
                    blocks[-1].append((int(parts[1]), float(parts[2]), float(parts[3])))
                elif len(parts) >= 4:               # integer k header like "0 0 0 4"
                    ks.append([float(v) for v in parts[:3]])
                    blocks.append([])
    except (OSError, ValueError):
        return None
    if not blocks or not blocks[0] or any(len(b) != len(blocks[0]) for b in blocks):
        return None
    bands = np.asarray([row[0] for row in blocks[0]], dtype=np.int64)
    e_dft = np.asarray([[row[1] for row in block] for block in blocks], dtype=np.float64)
    e_qp = np.asarray([[row[2] for row in block] for block in blocks], dtype=np.float64)
    labels = np.arange(1, len(ks) + 1)
    if kpoints is not None and len(kpoints):
        ref = np.asarray(kpoints, dtype=np.float64).reshape(-1, 3)
        for i, k in enumerate(np.asarray(ks)):
            delta = ref - k[None, :]
            delta -= np.rint(delta)
            hits = np.flatnonzero(np.max(np.abs(delta), axis=1) < 1e-5)
            if hits.size:
                labels[i] = int(hits[0]) + 1
    return labels, bands, e_dft, e_qp


def _k_labels(nk: int, sym):
    """1-based IBZ labels of an energy array's k rows: the stored list as is,
    or each full-zone k's star (``sym.irr_idx_k``); ``None`` when neither fits."""
    if sym is not None and int(nk) == int(getattr(sym, "nk_red", -1)):
        return np.arange(1, int(nk) + 1)
    irr = getattr(sym, "irr_idx_k", None)
    if irr is not None and len(np.asarray(irr)) == int(nk):
        return np.asarray(irr, dtype=np.int64) + 1
    return None


def _band_edge(energies, column, labels, *, top: bool):
    values = np.asarray(energies, dtype=np.float64)[:, column]
    if not np.all(np.isfinite(values)):
        return None
    i = int(np.argmax(values) if top else np.argmin(values))
    return float(values[i]), int(labels[i]) if labels is not None else i + 1


def results_lines(rows, *, valence_band: int,
                  correction_label: str | None = None,
                  headline_prefix: str | None = None) -> list[str]:
    """The RESULTS table: VBM, CBM, fundamental gap, and gap shift relative to
    the reference row (DFT), in eV, followed by the gap correction and
    direct/indirect character (without noisy ``(ik, band)`` indices)."""
    edges = []
    for label, energies, first, labels in rows:
        energies = np.asarray(energies, dtype=np.float64)
        iv, ic = int(valence_band) - int(first), int(valence_band) + 1 - int(first)
        if energies.ndim != 2 or iv < 0 or ic >= energies.shape[1]:
            continue
        vbm = _band_edge(energies, iv, labels, top=True)
        cbm = _band_edge(energies, ic, labels, top=False)
        if vbm is None or cbm is None:
            continue
        direct_gap = float(np.min(energies[:, ic] - energies[:, iv]))
        edges.append((label, vbm, cbm, direct_gap))
    if not edges:
        return ["  no complete valence / conduction pair in the QP result"]
    zero = edges[0][1][0]
    ref_gap = edges[0][2][0] - edges[0][1][0]
    title = f"method (energies in eV, rel. {edges[0][0]} VBM)"
    width = max(40, len(title) + 2, *(len(label) + 2 for label, _, _, _ in edges))
    header = (f"  {title:<{width}}{'VBM (eV)':>10}{'CBM (eV)':>10}"
              f"{'gap (eV)':>10}{'d_gap (eV)':>12}")
    lines = [header, underline(header)]
    for idx, (label, (ev, _kv), (ec, _kc), _dg) in enumerate(edges):
        gap = ec - ev
        if idx == 0:
            d_cell = "-"
        else:
            delta = gap - ref_gap
            if abs(delta) < 5e-4:
                delta = 0.0
            d_cell = f"{delta:+.3f}"
        v_rel = ev - zero
        c_rel = ec - zero
        if abs(v_rel) < 5e-4:
            v_rel = 0.0
        if abs(c_rel) < 5e-4:
            c_rel = 0.0
        lines.append(
            f"  {label:<{width}}{v_rel:>+10.3f}{c_rel:>+10.3f}"
            f"{gap:>10.3f}{d_cell:>12}")
    if len(edges) > 1:
        lines.append("")
        target_idx = len(edges) - 1
        if headline_prefix:
            for idx in range(1, len(edges)):
                if edges[idx][0].startswith(headline_prefix):
                    target_idx = idx
                    break
        target_edge = edges[target_idx]
        delta = (target_edge[2][0] - target_edge[1][0]) - ref_gap
        if abs(delta) < 5e-4:
            delta = 0.0
        target_name = correction_label or target_edge[0]
        short_target = (
            "H(QP)" if target_name == "full-matrix H(QP)"
            else "eqp1" if target_name.startswith("eqp1")
            else target_name
        )
        gap_target = "eqp1" if target_name.startswith("eqp1") else target_name
        summary_rows = [
            ("gap correction", f"{delta:+.3f} eV ({gap_target} vs {edges[0][0]})"),
        ]
        # High-taste physical note: direct vs indirect band gap character.
        ref_direct = (edges[0][1][1] == edges[0][2][1])
        fin_direct = (target_edge[1][1] == target_edge[2][1])
        fin_gap = target_edge[2][0] - target_edge[1][0]
        fin_dgap = target_edge[3]
        if ref_direct == fin_direct:
            char = ("direct" if fin_direct
                    else f"indirect (direct {short_target} gap {fin_dgap:.3f} eV)")
        else:
            from_c = "direct" if ref_direct else "indirect"
            to_c = "direct" if fin_direct else "indirect"
            extra = (f" (direct gap {fin_dgap:.3f} eV)"
                     if (not fin_direct and abs(fin_dgap - fin_gap) >= 1e-3) else "")
            char = f"{from_c} at {edges[0][0]} -> {to_c} at {short_target}{extra}"
        char_wrapped = wrap_value(char, first_col=LABEL + 2)
        summary_rows.append(("gap character", char_wrapped[0]))
        lines += kv_lines(summary_rows) + char_wrapped[1:]
    return lines


def metal_results_lines(rows, *, ef_ev: float | None = None,
                        reference: str | None = None) -> list[str]:
    """RESULTS of a one-shot metallic calculation (no bogus VBM/CBM/band gap)."""
    ref_e = np.asarray(rows[0][1], dtype=np.float64) if rows else np.zeros((0, 0))
    width = max(36, *(len(label) + 2 for label, _, _, _ in rows))
    header = f"  {'method':<{width}}{'state':>8}{'min dE (eV)':>13}{'max dE (eV)':>13}{'RMS dE (eV)':>13}"
    lines = [header, underline(header)]
    for idx, (label, energies, _first, _labels) in enumerate(rows):
        arr = np.asarray(energies, dtype=np.float64)
        if idx == 0 or arr.shape != ref_e.shape or arr.size == 0:
            lines.append(f"  {label:<{width}}{'metal':>8}{'-':>13}{'-':>13}{'-':>13}")
        else:
            diff = arr - ref_e
            finite = diff[np.isfinite(diff)]
            if finite.size == 0:
                lines.append(f"  {label:<{width}}{'metal':>8}{'n/a':>13}{'n/a':>13}{'n/a':>13}")
            else:
                rms = float(np.sqrt(np.mean(finite * finite)))
                lines.append(
                    f"  {label:<{width}}{'metal':>8}"
                    f"{float(np.min(finite)):>+13.3f}{float(np.max(finite)):>+13.3f}{rms:>13.3f}"
                )
    where = ("" if ef_ev is None else
             f"; E_F = {float(ef_ev):.5f} eV" + (f", {reference}" if reference else ""))
    lines.append("")
    lines += kv_lines([("band edges", f"none (metal{where})")])
    return lines


def lorentz_sector_lines(sigma_lorentz_diag_skn_ry=None,
                         head_sigma_split_skn_ry=None) -> list[str]:
    """Structured <= 92-col Lorentz sector table (CC / CT+TC / TT) inside RESULTS."""
    if sigma_lorentz_diag_skn_ry is None and head_sigma_split_skn_ry is None:
        return []
    rows = []
    for title, arr in (("Sigma_xc body+head", sigma_lorentz_diag_skn_ry),
                       ("Gamma-cell head", head_sigma_split_skn_ry)):
        if arr is None:
            continue
        ev = np.asarray(arr) * RYD_TO_EV
        for label, part in zip(("charge", "charge-current", "transverse"), ev):
            a = np.abs(part)
            rows.append((
                f"{title} ({label})",
                f"{float(np.max(a)):.4e}",
                f"{float(np.mean(a)):.4e}",
            ))
    if not rows:
        return []
    return ["", *table_lines(
        ("Four-current channel", "max|diag| (eV)", "mean|diag| (eV)"),
        rows,
        widths=(36, 16, 16),
        align="lrr",
    )]


def tr_odd_sigma_lines(sigma_c_odd_at_dft_ev, *, xc_diag_ev=None,
                       is_pole_route: bool = True,
                       probe_herm: float | None = None,
                       odd_even_ratio: float | None = None,
                       has_sigma_c: bool = True) -> list[str]:
    """Structured <= 92-col broken-TR odd self-energy block inside RESULTS."""
    if sigma_c_odd_at_dft_ev is None:
        return []
    odd_abs = np.abs(np.asarray(sigma_c_odd_at_dft_ev))
    max_odd, mean_odd = float(np.max(odd_abs)), float(np.mean(odd_abs))
    denom = "Sigma_xc" if has_sigma_c else "Sigma_x"
    kv = [
        ("TR-odd Sigma_c",
         f"max {max_odd:.4e} eV, mean {mean_odd:.4e} eV "
         f"({'tangential' if is_pole_route else 'GN-PPM'} ordered residue)"),
    ]
    if xc_diag_ev is not None:
        xc_abs = np.abs(np.asarray(xc_diag_ev))
        max_s = max_odd / float(np.max(xc_abs)) if float(np.max(xc_abs)) > 0 else max_odd
        mean_s = mean_odd / float(np.mean(xc_abs)) if float(np.mean(xc_abs)) > 0 else mean_odd
        kv.append((f"|odd|/|{denom}|", f"max {max_s:.3e}, mean {mean_s:.3e}"))
    extra = []
    if probe_herm is not None:
        extra.append(f"W(i omega_p) Herm = {float(probe_herm):.2e}")
    if odd_even_ratio is not None:
        extra.append(f"max|D|/max|B| = {float(odd_even_ratio):.2e}")
    if extra:
        kv.append(("probe symmetry", "; ".join(extra)))
    return [""] + kv_lines(kv)


def sc_loop_line(run) -> str:
    """The RESULTS ``SC loop`` value: the final map's max|dE| and the map count."""
    maps = [m for m in run.maps if m.max_abs_ev is not None]
    final = maps[-1]
    n = len(maps)
    text = f"final max|dE| {float(final.max_abs_ev):.6f} eV after {n} map{'s' if n != 1 else ''}"
    if final.cutoff_ev is not None:
        text += f" (cutoff {float(final.cutoff_ev):.6f} eV)"
    return text


def sc_results_lines(dft_row, qsgw_row, run, *, valence_band: int, ef_ev: float | None,
                     reference: str | None) -> list[str]:
    """RESULTS of a self-consistent run: the DFT row and the accepted map's
    ``QSGW (map N, converged|not converged)`` row, then the ``SC loop`` line.

    ``dft_row`` / ``qsgw_row`` are :func:`results_lines` rows; ``run`` is the
    :class:`gw.sc_report.SCRun` (its final map names the row and says whether
    the system is a metal).  A metal has no VBM / CBM: its rows carry
    ``metal`` in the gap column and one line says why no edges are given.
    """
    final = run.final
    verdict = ("one map" if final.role == "one_shot" else
               "converged" if run.converged else "not converged")
    label = f"QSGW (map {int(final.call)}, {verdict})"
    loop = kv_lines([("SC loop", sc_loop_line(run))])
    if not final.metal:
        lines = results_lines([dft_row, (label, *qsgw_row[1:])], valence_band=valence_band,
                              correction_label="QSGW")
        return lines + loop
    width = 44
    header = f"  {'band gap':<{width}}{'gap':>7}"
    lines = [header, underline(header)]
    lines += [f"  {name:<{width}}{'metal':>7}" for name in ("DFT", label)]
    where = ("" if ef_ev is None else
             f" (E_F = {float(ef_ev):.5f} eV" + (f", {reference}" if reference else "") + ")")
    lines += kv_lines([("band edges", "none: a metal has no VBM or CBM" + where)])
    return lines + loop


class _Band:
    """One stage row: its seconds and the timing nodes whose time it owns, the
    subtrees under ``plus`` less those under ``minus`` (paths).  Subtracting a band
    removes its subtrees, so a residual row owns exactly the time it reports."""

    __slots__ = ("seconds", "plus", "minus")

    def __init__(self, seconds=0.0, plus=(), minus=()):
        self.seconds, self.plus, self.minus = float(seconds), tuple(plus), tuple(minus)

    def __add__(self, other):
        return _Band(self.seconds + float(other), self.plus + getattr(other, "plus", ()),
                     self.minus + getattr(other, "minus", ()))

    __radd__ = __add__

    def __sub__(self, other):
        return _Band(self.seconds - float(other), self.plus,
                     self.minus + getattr(other, "plus", ()))

    def __float__(self):
        return self.seconds

    def floor(self):
        return _Band(max(self.seconds, 0.0), self.plus, self.minus)

    def owns(self, path):
        under = lambda roots: any(tuple(path[:len(r)]) == tuple(r) for r in roots)
        return under(self.plus) and not under(self.minus)


#: Sections whose own device peak the memory table prints beside the stage rows.
_SUBSTAGE_PEAKS = ("spole.gram_reduction", "spole.passivity_held", "head.sample_terms")


def _substage_peak_lines(paths, rows):
    """Lines of the memory table for :data:`_SUBSTAGE_PEAKS`: each section's own pool
    high-water (max over its calls, max / min over ranks) and where it ran."""
    sub = {}
    for path, row in zip(paths, rows):
        if path and path[-1] in _SUBSTAGE_PEAKS:
            peak = _rank_peaks(row, "peak")
            if np.any(np.isfinite(peak)):
                old = sub.get(path[-1])
                sub[path[-1]] = (peak if old is None else np.fmax(old[0], peak), path)
    if not sub:
        return []
    lines = ["  constructor sub-stages, each section's own pool high-water (max over its calls):"]
    for name in _SUBSTAGE_PEAKS:
        if name in sub:
            peak, path = sub[name]
            lines.append(f"    {name}: peak {_gb_pair(peak, 0)} GB; {' > '.join(path[-3:])}")
    return lines


def _rank_peaks(row, key):
    """Every rank's value of a record's peak (bytes; NaN = unmeasured)."""
    ranks = row.get(key + "_ranks")
    if ranks is not None:
        return np.asarray(ranks, dtype=np.float64)
    local = row.get(key)
    return np.asarray([np.nan if local is None else float(local)])


def _peak_reader(rows):
    """``(peak_of, host_of, n_ranks, host_run)`` for the timing records ``rows``.

    ``peak_of(band)`` is every rank's pool high-water over the timing nodes the
    stage row owns (bytes, NaN where unmeasured; ``None`` when no node was) and
    the path of the node that set it.  ``host_of(band)`` is every rank's measured
    per-stage host RSS peak over those nodes (preferring ``host_peak``/``host_peak_ranks``,
    falling back to ``host``/``host_ranks``).  ``host_run`` is every rank's resident
    high-water over the run (bytes), or ``None`` when no host mark was read.
    """
    paths = [tuple(r.get("path", (r["name"],))) for r in rows]
    selfs = [_rank_peaks(r, "peak_self") for r in rows]
    hosts = [_rank_peaks(r, "host") for r in rows]
    host_peaks = [
        _rank_peaks(r, "host_peak")
        if (r.get("host_peak_ranks") is not None or r.get("host_peak") is not None)
        else _rank_peaks(r, "host")
        for r in rows
    ]
    n_ranks = max([1] + [len(v) for v in selfs + hosts + host_peaks])
    pad = lambda v: v if len(v) == n_ranks else np.full(n_ranks, np.nan)

    def peak_of(band):
        owned = [(p, pad(v)) for p, v in zip(paths, selfs) if band.owns(p)]
        owned = [(p, v) for p, v in owned if np.any(np.isfinite(v))]
        if not owned:
            return None, ()
        stack = np.asarray([v for _, v in owned])
        peak = np.asarray([np.nanmax(col) if np.any(np.isfinite(col)) else np.nan
                           for col in stack.T])
        return peak, owned[int(np.nanargmax(np.nanmax(stack, axis=1)))][0]

    def host_of(band):
        owned = [(p, pad(v)) for p, v in zip(paths, host_peaks) if band.owns(p)]
        owned = [(p, v) for p, v in owned if np.any(np.isfinite(v))]
        if not owned:
            return None
        stack = np.asarray([v for _, v in owned])
        return np.asarray([np.nanmax(col) if np.any(np.isfinite(col)) else np.nan
                           for col in stack.T])

    marks = [pad(v) for v in hosts if np.any(np.isfinite(v))]
    if not marks:
        marks = [pad(v) for v in host_peaks if np.any(np.isfinite(v))]
    host_run = np.nanmax(np.asarray(marks), axis=0) if marks else None
    return peak_of, host_of, n_ranks, host_run


#: The stage each timing row belongs to, by its label (first match wins); a row
#: that matches none is a stage of its own.
_STAGE_OF = (
    ("setup", ("runtime bring-up", "pre-main + imports", "pre-main & imports",
               "input + run setup", "input & deck setup", "inline preprocessing")),
    ("ISDF basis and bare Coulomb", (
        "restart load", "wavefunction I/O", "wavefunctions", "wavefunctions + I/O",
        "ISDF kernel precompile", "ISDF setup + I/O",
        "fit ISDF basis zeta_q,mu(G)", "backfill ISDF basis zeta_q,mu(G)",
        "fit transverse zeta_q,mu(G)", "backfill transverse zeta_q,mu(G)",
        "zeta", "zeta fit", "zeta backfill", "zeta transverse", "zeta backfill transverse",
        "Coulomb matrix <zeta|V_q|zeta>", "V(q)", "bare Coulomb V(q)",
    )),
    ("Quadrature & q->0 head", (
        "minimax tau-quadrature", "minimax quadrature",
        "DFT head & wings (q->0)",
    )),
    ("Screening", (
        "chi0", "chi0(z) quadrature",
        "polarizability chi0(z)", "polarizability chi0(z) & W(q,z)",
        "polarizability chi0 (GN-PPM)", "polarizability chi0 (HL-PPM)",
        "static polarizability chi0(0)",
        "W", "screened W (GN-PPM)", "screened W (HL-PPM)",
        "static screened W(q, 0)", "screened interaction W(q, z)",
        "import BerkeleyGW epsmat",
        "RPA static W(0) rung", "BSE ladder W(q, z) GMRES", "ladder head fit",
        "RPA W0 persist", "ladder W0_ladder persist",
        "pole fit of W(q, omega)", "head-wing corrections",
        "static W(0) persist (BSE)", "screening setup",
        "spole ", "bank", "bank ", "screening support", "W persist + q0 head",
        "SC W response", "SC screening W(q, omega)",
    )),
    ("Self-energy", (
        "bare exchange Sigma_x", "Hartree potential V_H",
        "static SX + COH (COHSEX)", "Sigma_c quadrature rules",
        "GN-PPM pole fit", "HL-PPM pole fit", "HL-PPM G-space f-sum poles",
        "HL-PPM f-sum poles", "GN-PPM fit",
        "W(tau) pole synthesis setup",
        "Sigma_c full-freq integration", "Sigma_c contour deformation",
        "Sigma_c GN-PPM freq integration", "Sigma_c HL-PPM freq integration",
        "Sigma_c head, at-DFT & I/O", "Sigma finalize & I/O",
        "SC V_H density rebuild", "SC q->0 head update",
        "SC map assembly & mixing", "SC QP artifacts I/O",
        "Sigma ", "SC Sigma ",
    )),
    ("QP eigensolve", ("mean-field load", "QP solve + diagonalize", "result writes")),
)


def _group_stages(stages):
    """``[(stage, [(label, band), ...]), ...]`` in first-seen order; a row of no
    stage (``other driver work``) is ``(None, [row])``."""
    groups: list = []
    index: dict = {}
    for name, band in stages:
        stage = next((title for title, labels in _STAGE_OF
                      if any(name == label or (label.endswith(" ") and name.startswith(label))
                             for label in labels)), None)
        if stage is None:
            groups.append((None, [(name, band)]))
            continue
        if stage not in index:
            index[stage] = len(groups)
            groups.append((stage, []))
        groups[index[stage]][1].append((name, band))
    return groups


def _gb_pair(values, width=6):
    """"max / min" over ranks in GB, or "–" when no rank measured it."""
    if values is None or not np.any(np.isfinite(values)):
        return "–"
    return f"{np.nanmax(values) / 1e9:{width}.2f} / {np.nanmin(values) / 1e9:{width}.2f}"


_UNCOVERED_RE = re.compile(r"band\s+(\d+):\s*\[([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)\]")


def _summarize_uncovered_bands(uncovered) -> str:
    """Compact summary of out-of-grid bands (``bands 1-96 ([-61.32, -23.10] eV)``)."""
    bands, lows, highs = [], [], []
    for entry in uncovered:
        m = _UNCOVERED_RE.search(str(entry))
        if m:
            bands.append(int(m.group(1)))
            lows.append(float(m.group(2)))
            highs.append(float(m.group(3)))
    if not bands:
        return f"{len(uncovered)} bands"
    bands = sorted(set(bands))
    ranges, start, prev = [], bands[0], bands[0]
    for b in bands[1:]:
        if b == prev + 1:
            prev = b
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = b
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    span = f" ([{min(lows):+.2f}, {max(highs):+.2f}] eV)" if lows else ""
    return f"bands {', '.join(ranges)}{span}"


_UNSET = object()


def _safe_nonneg_float(value) -> float:
    """Finite non-negative float coercion (returns 0.0 for None/invalid/non-positive)."""
    if value is None:
        return 0.0
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return v if (math.isfinite(v) and v > 0.0) else 0.0


def _process_host_rss_peak_gb() -> float | None:
    """Read-only process host RSS high-water mark in decimal GB (VmHWM -> getrusage)."""
    rss_gb: float | None = None
    try:
        with open("/proc/self/status", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        val = float(parts[1]) * 1024.0 / 1e9
                        if math.isfinite(val) and val >= 0.0:
                            rss_gb = val
                    break
    except (OSError, ValueError):
        rss_gb = None
    if rss_gb is not None:
        return rss_gb
    try:
        import resource
        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        unit = 1.0 if sys.platform == "darwin" else 1024.0
        val = raw * unit / 1e9
        if math.isfinite(val) and val >= 0.0:
            return val
    except Exception:                       # noqa: BLE001
        return None
    return None


def _normalize_health_timing_rows(records) -> list[dict]:
    """Normalize ``timing.records()`` lists or mock section-to-seconds dicts cleanly."""
    if records is None:
        return []
    raw_items = []
    if isinstance(records, Mapping):
        for k, v in records.items():
            name = str(k).strip()
            if not name:
                continue
            if isinstance(v, Mapping):
                entry = dict(v)
                entry.setdefault("name", name)
                raw_items.append(entry)
            else:
                raw_items.append({"name": name, "path": (name,), "inclusive": v})
    else:
        try:
            raw_items = list(records)
        except TypeError:
            return []
    rows: list[dict] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", "") or "").strip()
        if not name:
            continue
        raw_path = item.get("path")
        if isinstance(raw_path, (list, tuple)) and raw_path:
            path = tuple(str(p) for p in raw_path)
        else:
            path = (name,)
        inc_raw = item.get("inclusive")
        if inc_raw is None:
            inc_raw = item.get("seconds", item.get("wall", 0.0))
        norm = {"name": name, "path": path, "inclusive": _safe_nonneg_float(inc_raw)}
        for mkey in ("peak_self", "peak_self_ranks", "peak", "peak_ranks",
                     "host", "host_ranks", "host_peak", "host_peak_ranks"):
            if mkey in item and item[mkey] is not None:
                norm[mkey] = item[mkey]
        rows.append(norm)
    return rows


def _outer_section_seconds(rows: list[dict], predicate) -> float:
    """Sum inclusive seconds of rows matching ``predicate``, excluding nested matches."""
    total_s = 0.0
    for r in rows:
        if not predicate(r["name"]):
            continue
        if any(predicate(str(parent)) for parent in r["path"][:-1]):
            continue
        total_s += r["inclusive"]
    return total_s


def _is_compile_timing_section(name: str) -> bool:
    """True for ``*.compile`` / ``*.compile.*`` timing sections (never ``compile_cache``)."""
    return name == "compile" or name.endswith(".compile") or ".compile." in name


def _max_bytes_from_rows(rows: list[dict], keys: tuple[str, ...]) -> float | None:
    """Largest finite non-negative byte value across ``rows`` for ``keys``."""
    best: float | None = None
    for r in rows:
        for k in keys:
            raw = r.get(k)
            if raw is None:
                continue
            vals = raw if isinstance(raw, (list, tuple, np.ndarray)) else (raw,)
            for v in vals:
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv >= 0.0:
                    best = fv if best is None else max(best, fv)
    return best


def _collect_ffi_demotions(cache_stats: Mapping | None) -> dict[str, str]:
    """Read-only snapshot of active FFI demotions from compile cache and ``ffi.fft``."""
    demoted: dict[str, str] = {}
    if isinstance(cache_stats, Mapping):
        raw_dem = cache_stats.get("demotions")
        if isinstance(raw_dem, Mapping):
            for k, v in raw_dem.items():
                key = str(k).strip()
                if key:
                    demoted[key] = str(v)
        elif isinstance(raw_dem, (list, tuple, set)):
            for item in raw_dem:
                key = str(item).strip()
                if key:
                    demoted[key] = key
    fft_mod = sys.modules.get("ffi.fft")
    if fft_mod is not None:
        try:
            mathdx_down = getattr(fft_mod, "_MATHDX_DOWN", ())
            if mathdx_down:
                if not any(k.lower() in ("kconv", "mathdx", "kconv(mathdx)") for k in demoted):
                    demoted["kconv"] = f"nvidia-mathdx -> XLA: {mathdx_down[0]}"
            kdft_down = getattr(fft_mod, "_KDFT_DOWN", ())
            if kdft_down:
                if not any(k.lower() in ("kconv", "kdft", "kconv(kdft)") for k in demoted):
                    kname = "kconv(kdft)" if "kconv" in demoted else "kconv"
                    demoted[kname] = f"kdft -> XLA: {kdft_down[0]}"
        except Exception:                   # noqa: BLE001
            demoted = dict(demoted)
    return demoted


def _normalize_platform_tag(
    platform: str | None, runtime_facts: Mapping | None, decisions,
) -> str | None:
    """Resolve ``'CUDA'``, ``'ROCM'``, or ``'cpu'`` strictly from in-process facts."""
    raw = str(platform or "").strip()
    if not raw and isinstance(runtime_facts, Mapping):
        raw = str(runtime_facts.get("ffi_platform") or "").strip()
        if not raw:
            backend = str(runtime_facts.get("backend") or "").strip().lower()
            kind = str(runtime_facts.get("device_kind") or "").upper()
            if backend == "cpu":
                raw = "cpu"
            elif backend in ("cuda", "rocm"):
                raw = backend.upper()
            elif backend == "gpu":
                if "NVIDIA" in kind or "CUDA" in kind:
                    raw = "CUDA"
                elif "AMD" in kind or "ROCM" in kind or "MI2" in kind or "MI3" in kind:
                    raw = "ROCM"
    if not raw and decisions:
        for d in decisions:
            p = str(getattr(d, "platform", "") or "").strip()
            if p:
                raw = p
                break
    low = raw.lower()
    if low == "cuda":
        return "CUDA"
    if low == "rocm":
        return "ROCM"
    if low == "cpu":
        return "cpu"
    return None


def _short_route_token(tok: str) -> str:
    s = str(tok).strip()
    return (s.replace("distributed-face", "dist-face")
             .replace("local-batch", "local")
             .replace("host-staged-", "host-"))


def _format_ffi_routes_value(
    *,
    platform: str | None,
    demoted: Mapping[str, str],
    decisions,
    mem_routes,
    max_len: int,
) -> str:
    """Build a compact <= ``max_len`` summary of native FFI routes and demotion count."""
    n_dem = len(demoted)
    dem_keys = sorted(str(k) for k in demoted)
    dem_tail_full = (
        f"demotions: {n_dem} ({', '.join(dem_keys)})" if n_dem > 0 else "demotions: 0"
    )
    dem_tail_short = f"demotions: {n_dem}"

    low_keys = {k.lower() for k in dem_keys}
    kconv_dem = any(tok in k for k in low_keys for tok in ("kconv", "mathdx", "kdft"))
    ag_dem = any("active_gemm" in k for k in low_keys)

    kconv_val = (
        "XLA(demoted)" if kconv_dem
        else {"CUDA": "mathdx", "ROCM": "kdft", "cpu": "fftw"}.get(platform)
    )
    ag_val = (
        "XLA(demoted)" if ag_dem
        else {"CUDA": "device", "ROCM": "device", "cpu": "interval"}.get(platform)
    )

    trivial_dense = frozenset({
        "local", "local-batch", "replicated", "batch_reshard",
        "first", "scan", "backend_batched",
    })

    def _is_nontrivial_dense_la_route(tok: str) -> bool:
        rl = str(tok or "").strip().lower()
        if not rl or rl in trivial_dense:
            return False
        return (
            rl == "distributed-face"
            or rl == "distributed"
            or rl.startswith("distributed-")
            or rl.startswith("host-staged")
            or rl in {"cusolvermp", "scalapack", "elpa", "rocsolver"}
        )

    dense_seen: list[str] = []
    for d in decisions or ():
        r = str(getattr(d, "route", "") or "").strip()
        if r and r.lower() not in trivial_dense and r not in dense_seen:
            dense_seen.append(r)
    for row in mem_routes or ():
        if not isinstance(row, Mapping):
            continue
        site = str(row.get("site", "") or "").lower()
        r = str(row.get("route", "") or "").strip()
        if (
            "distrib_la" in site
            and _is_nontrivial_dense_la_route(r)
            and r not in dense_seen
        ):
            dense_seen.append(r)

    def _join_dense(items: list[str], *, compact: bool) -> str | None:
        if not items:
            return None
        mapped = [_short_route_token(x) if compact else x for x in items]
        mapped = list(dict.fromkeys(mapped))
        if len(mapped) <= 2:
            return "/".join(mapped)
        return "/".join(mapped[:2]) + f"+{len(mapped) - 2}"

    def _assemble(compact: bool, drop_ag: bool, tail: str) -> str:
        parts: list[str] = []
        if kconv_val:
            parts.append(f"kconv={kconv_val}")
        if ag_val and not drop_ag:
            parts.append(f"active_gemm={ag_val}")
        dla = _join_dense(dense_seen, compact=compact)
        if dla:
            parts.append(f"dense_la={dla}")
        if not parts:
            return f"routes: none recorded; {tail}"
        return ", ".join(parts) + "; " + tail

    for compact, drop_ag, tail in (
        (False, False, dem_tail_full),
        (True, False, dem_tail_full),
        (True, True, dem_tail_full),
        (True, True, dem_tail_short),
    ):
        cand = _assemble(compact, drop_ag, tail)
        if len(cand) <= max_len:
            return cand
    if len(dem_tail_short) <= max_len:
        avail = max_len - len(dem_tail_short) - 2
        if avail >= 8:
            prefix = _assemble(True, True, "").rstrip("; ").strip()
            return f"{_clip_col(prefix, avail)}; {dem_tail_short}"
        return dem_tail_short
    return _clip_col(dem_tail_short, max_len)


def runtime_health_lines(
    records=None,
    *,
    wall: float | None = None,
    device_peak_gb=_UNSET,
    budget_gb=_UNSET,
    host_peak_gb=_UNSET,
    runtime_facts: Mapping | None = None,
    cache_stats=_UNSET,
    demotions=_UNSET,
    routing_decisions=_UNSET,
    memory_routes=_UNSET,
    platform: str | None = None,
) -> list[str]:
    """Build the compact 5-row ``RUNTIME HEALTH`` receipt strictly from in-process telemetry.

    Every line is formatted via :func:`common.report_blocks.kv_lines` and
    guaranteed ``<= WIDTH`` (92 columns).  All optional telemetry lookups are
    guarded so empty, minimal, or mock inputs never raise.
    """
    max_val = WIDTH - (LABEL + 2)
    rows = _normalize_health_timing_rows(records)
    wall_s = _safe_nonneg_float(wall)
    if wall_s <= 0.0 and rows:
        top_sum = sum(r["inclusive"] for r in rows if len(r["path"]) == 1)
        wall_s = top_sum if top_sum > 0.0 else max(r["inclusive"] for r in rows)

    # 1. Compile cache & FFI demotions + routes (all guarded, zero side effects)
    if cache_stats is _UNSET:
        try:
            from common.jax_compile_cache import compile_cache_stats
            cs = compile_cache_stats()
        except Exception:                   # noqa: BLE001
            cs = None
    else:
        cs = cache_stats if isinstance(cache_stats, Mapping) else None

    if demotions is _UNSET:
        demoted = _collect_ffi_demotions(cs)
    elif isinstance(demotions, Mapping):
        demoted = {str(k).strip(): str(v) for k, v in demotions.items() if str(k).strip()}
    elif isinstance(demotions, (list, tuple, set)):
        demoted = {str(item).strip(): str(item).strip() for item in demotions if str(item).strip()}
    else:
        demoted = {}

    if routing_decisions is _UNSET:
        try:
            from distrib_la import Plan
            decisions = tuple(Plan.routing_decisions() or ())
        except Exception:                   # noqa: BLE001
            decisions = ()
    else:
        decisions = tuple(routing_decisions or ())

    if memory_routes is _UNSET:
        try:
            from lxkit import memory as _lx_mem
            mem_routes = tuple(_lx_mem.routes() or ())
        except Exception:                   # noqa: BLE001
            mem_routes = ()
    else:
        mem_routes = tuple(memory_routes or ())

    plat = _normalize_platform_tag(platform, runtime_facts, decisions)
    ffi_val = _format_ffi_routes_value(
        platform=plat,
        demoted=demoted,
        decisions=decisions,
        mem_routes=mem_routes,
        max_len=max_val,
    )

    # 2. IO / Async / H2D wait share & compile seconds (reconciled with XLA compile_secs)
    zstore_write_s = _outer_section_seconds(rows, lambda n: n == "zeta_fit.mubatch.zstore_write")
    gslot_read_s = _outer_section_seconds(rows, lambda n: n == "psi_G_store.gslot.read")
    host_stage0_s = _outer_section_seconds(rows, lambda n: n == "zeta_fit.mubatch.host_stage0")
    section_compile_s = _outer_section_seconds(rows, _is_compile_timing_section)
    if isinstance(cs, Mapping) and cs.get("compile_secs") is not None:
        cs_compile_s = _safe_nonneg_float(cs.get("compile_secs"))
        cs_compiles = int(_safe_nonneg_float(cs.get("compiles", cs.get("misses", 0))))
        if cs_compiles == 0 and cs_compile_s == 0.0 and section_compile_s < 5.0:
            compile_s = 0.0
        else:
            compile_s = max(cs_compile_s, section_compile_s)
    else:
        compile_s = section_compile_s

    stage1_s = _outer_section_seconds(rows, lambda n: n == "gw_jax.isdf")
    if stage1_s <= 0.0:
        stage1_s = _outer_section_seconds(
            rows,
            lambda n: (
                n in (
                    "gw_jax.zeta_fit_chunked",
                    "gw_jax.restart_zeta_backfill",
                    "gw_jax.restart_load",
                    "gw_jax.isdf_precompile",
                )
                or n.startswith(("gw_jax.zeta_fit_transverse", "gw_jax.V_q_compute"))
            ),
        )
    if stage1_s <= 0.0 and zstore_write_s > 0.0 and wall_s > 0.0:
        stage1_s = wall_s

    pct_wall = lambda sec: (100.0 * sec / wall_s) if wall_s > 0.0 else 0.0
    zw_wall_pct = pct_wall(zstore_write_s)
    gs_wall_pct = pct_wall(gslot_read_s)
    hs_wall_pct = pct_wall(host_stage0_s)
    comp_wall_pct = pct_wall(compile_s)
    zw_stg1_pct = (100.0 * zstore_write_s / stage1_s) if stage1_s > 0.0 else None

    zw_txt = (
        f"zstore_write {zw_wall_pct:.1f}% ({zw_stg1_pct:.1f}% Stg1)"
        if zw_stg1_pct is not None
        else f"zstore_write {zw_wall_pct:.1f}%"
    )
    io_val = f"{zw_txt}, gslot.read {gs_wall_pct:.1f}%, host_stage0 {hs_wall_pct:.1f}%"
    if len(io_val) > max_val and zw_stg1_pct is not None:
        io_val = (
            f"zstore_write {zw_wall_pct:.1f}% ({zw_stg1_pct:.1f}% S1), "
            f"gslot.read {gs_wall_pct:.1f}%, host_stage0 {hs_wall_pct:.1f}%"
        )
    if len(io_val) > max_val:
        io_val = _clip_col(io_val, max_val)

    # 3. Compile hygiene (timing *.compile + common.jax_compile_cache stats)
    if isinstance(cs, Mapping):
        c_hits = int(_safe_nonneg_float(cs.get("hits", 0)))
        c_misses = int(_safe_nonneg_float(cs.get("compiles", cs.get("misses", 0))))
        raw_entries = cs.get("entries")
        if raw_entries is None and cs.get("keys") is not None:
            try:
                raw_entries = len(cs["keys"])
            except TypeError:
                raw_entries = None
        c_entries = int(_safe_nonneg_float(raw_entries)) if raw_entries is not None else None
        if cs.get("enabled") is False and c_hits == 0 and c_misses == 0 and not c_entries:
            cache_txt = "cache: disabled"
        else:
            c_parts = [f"{c_hits} hits", f"{c_misses} misses"]
            if c_entries is not None:
                c_parts.append(f"{c_entries} entries")
            cache_txt = "cache: " + ", ".join(c_parts)
    else:
        cache_txt = "cache: n/a"

    compile_val = f"{compile_s:.1f}s ({comp_wall_pct:.1f}% wall); {cache_txt}"
    if len(compile_val) > max_val:
        compile_val = f"{compile_s:.1f}s ({comp_wall_pct:.1f}%); {cache_txt}"
    if len(compile_val) > max_val:
        compile_val = _clip_col(compile_val, max_val)

    # 4. Memory integrity (peak device HBM vs budget + host RSS peak)
    if device_peak_gb is _UNSET:
        dev_b = _max_bytes_from_rows(rows, ("peak_self_ranks", "peak_self", "peak_ranks", "peak"))
        dev_gb = (dev_b / 1e9) if dev_b is not None else None
    elif device_peak_gb is None:
        dev_gb = None
    else:
        try:
            _dg = float(device_peak_gb)
            dev_gb = _dg if (math.isfinite(_dg) and _dg >= 0.0) else None
        except (TypeError, ValueError):
            dev_gb = None

    if budget_gb is _UNSET:
        bud_gb: float | None = None
        try:
            from lxkit import memory as _lx_mem
            b_val = _safe_nonneg_float(_lx_mem.run().get("budget", 0.0))
            if b_val > 0.0:
                bud_gb = b_val / 1e9
        except Exception:                   # noqa: BLE001
            bud_gb = None
        if bud_gb is None and isinstance(runtime_facts, Mapping):
            dev_mem = runtime_facts.get("device_memory")
            if isinstance(dev_mem, Mapping):
                b_val = _safe_nonneg_float(dev_mem.get("budget", 0.0))
                if b_val > 0.0:
                    bud_gb = b_val / 1e9
    elif budget_gb is None:
        bud_gb = None
    else:
        _bg = _safe_nonneg_float(budget_gb)
        bud_gb = _bg if _bg > 0.0 else None

    if host_peak_gb is _UNSET:
        host_b = _max_bytes_from_rows(rows, ("host_ranks", "host_peak_ranks", "host", "host_peak"))
        host_gb = (host_b / 1e9) if host_b is not None else _process_host_rss_peak_gb()
    elif host_peak_gb is None:
        host_gb = None
    else:
        try:
            _hg = float(host_peak_gb)
            host_gb = _hg if (math.isfinite(_hg) and _hg >= 0.0) else None
        except (TypeError, ValueError):
            host_gb = None

    if dev_gb is not None and bud_gb is not None:
        hbm_pct = 100.0 * dev_gb / bud_gb
        dev_txt = f"HBM {dev_gb:.2f}/{bud_gb:.2f} GB ({hbm_pct:.0f}%)"
    elif dev_gb is not None:
        dev_txt = f"HBM {dev_gb:.2f} GB"
    elif bud_gb is not None:
        dev_txt = f"HBM n/a (budget {bud_gb:.2f} GB)"
    else:
        dev_txt = "HBM n/a"
    host_txt = f"host RSS peak {host_gb:.2f} GB" if host_gb is not None else "host RSS peak n/a"
    mem_val = f"{dev_txt}, {host_txt}"
    if len(mem_val) > max_val:
        mem_val = _clip_col(mem_val, max_val)

    # 5. One-line HEALTH verdict
    flags_full: list[str] = []
    flags_compact: list[str] = []
    n_dem = len(demoted)
    if n_dem > 0:
        plural = "s" if n_dem != 1 else ""
        names = ", ".join(sorted(demoted))
        flags_full.append(f"{n_dem} FFI demotion{plural}: {names}")
        flags_compact.append(f"{n_dem} FFI demotion{plural}")
    if compile_s > 60.0 and wall_s > 0.0 and (compile_s / wall_s) > 0.25:
        flags_full.append(f"compile {compile_s:.1f}s/{comp_wall_pct:.0f}% wall")
        flags_compact.append(f"compile {compile_s:.0f}s/{comp_wall_pct:.0f}%")
    if zw_stg1_pct is not None and zw_stg1_pct > 30.0:
        flags_full.append(f"zstore_write {zw_stg1_pct:.0f}% Stg1")
        flags_compact.append(f"zstore_write {zw_stg1_pct:.0f}% S1")
    if dev_gb is not None and bud_gb is not None and dev_gb > bud_gb:
        flags_full.append(f"HBM {dev_gb:.1f}>{bud_gb:.1f}GB")
        flags_compact.append("HBM>budget")

    if not flags_full:
        verdict = "OK (0 FFI demotions, 0 async/compile warnings)"
    else:
        verdict = f"WARN ({', '.join(flags_full)})"
        if len(verdict) > max_val:
            verdict = f"WARN ({', '.join(flags_compact)})"
        if len(verdict) > max_val:
            verdict = _clip_col(verdict[:-1], max_val - 1) + ")"

    return kv_lines([
        ("FFI & routes", ffi_val),
        ("IO / H2D wait", io_val),
        ("compile", compile_val),
        ("memory", mem_val),
        ("HEALTH", verdict),
    ])


class GWProductionReport(ProductionReport):
    """One clean GW report, owned and written only by process zero."""

    driver = "gw"
    purpose = "GW quasiparticles"
    _WARNING_WORDS = (
        "WARNING", "FATAL", "FAILURE", "FAILED", "UNPHYSICAL",
        "NOT TRUSTWORTHY", "DEPRECATED",
    )
    def __init__(self, path: str, *, runtime, debug: bool, stdout) -> None:
        super().__init__(path, runtime=runtime, debug=debug, stdout=stdout)
        from distrib_la import Plan
        Plan.reset_routing_decisions()
        self._config = None
        self._timings_emitted = False
        self._coverage_shown = False
        self._quadrature_heading = False

    def settings_block(self, *, config, n_mu: int, n_q_irr: int, processes: int,
                       resolved=(), tensors_file=None, material_class=None) -> None:
        """METHOD + compact PARAMETERS (full INPUT FLAGS & internal defaults in verbose)."""
        from common.log import block, get_logger
        log = get_logger(__name__)
        self._config = config
        verbose = self._verbose()
        if verbose:
            self.flags(deck_flags(getattr(config, "input_file", "") or ""))
        self.heading("Method")
        m_rows = list(method_rows(config, material_class=material_class))
        if bool(getattr(config, "restart", False)):
            m_rows.append(("ISDF basis", restart_line(config, tensors_file)))
        for label, value in m_rows:
            vlines = str(value).splitlines() or [""]
            first_wrapped = wrap_value(vlines[0], first_col=LABEL + 2)
            out_lines = kv_lines([(label, first_wrapped[0])]) + first_wrapped[1:]
            for extra_ln in vlines[1:]:
                w_extra = wrap_value(extra_ln, first_col=LABEL + 2)
                out_lines.append(" " * (LABEL + 2) + w_extra[0])
                out_lines.extend(w_extra[1:])
            self.emit_lines(out_lines)
        self.parameters(parameter_rows(config, compact=not verbose))
        log.info(linalg_memory_line(config, n_mu=n_mu, n_q_irr=n_q_irr, processes=processes),
                 extra=block("memory", label="dense linalg"))
        for line in resolved:
            text = " ".join(str(line).replace("[config provenance]", "").split())
            if text:
                log.debug(f"resolved: {text}")
        if (config.qp_solver.value == "self_consistent"
                and not bool(config.density_self_consistent)):
            self.warn(Message(
                "WARNING", "density_not_self_consistent",
                "V_H stays at the DFT density on every map",
                lines=("a comparison mode, not production QSGW",),
                fix="remove density_self_consistent = false from the deck"))

    def devices(self, *, config) -> None:
        """DEVICES; MATH KERNELS only in verbose mode."""
        kernels = []
        if self._verbose():
            f = self.runtime.facts
            platform = f.get("ffi_platform", str(f.get("backend", "unknown")).lower())
            kconv = {"CUDA": "nvidia-mathdx fused cuFFTDx kernels",
                     "cpu": "FFTW3-ABI host plan route"}.get(
                         platform, "XLA, jnp.fft k-axis transforms")
            kernels = [
                ("dense linalg", "auto (capacity/speed-routed)"),
                ("k-convolutions", f"{platform}, {kconv} (zeta fit and Sigma)"),
            ]
            for dial in f.get("ffi_dials", ()):
                name = str(dial.get("env", ""))
                if name != "LORRAX_BANDS_GEMM_FFI":
                    continue
                if platform not in tuple(dial.get("platforms", ())):
                    state, impl = "NATIVE", str(dial.get("off_label") or "JAX/XLA lowering")
                elif dial.get("enabled"):
                    state, impl = "ON", str(dial.get("target") or "platform FFI kernel")
                else:
                    state, impl = "OFF", str(dial.get("off_label") or "default lowering")
                kernels.append(("G(tau) GEMM", f"{impl} ({name} = {state})"))
        super().devices(mesh_role="centroid axes X x Y", kernels=kernels)

    def wavefunctions(self, *, config, wfn, sym, band_slices=None,
                      material_class=None) -> None:
        """WAVEFUNCTIONS (WFN.h5): dimensionality, k-grid, bands, spin, FFT, state."""
        n_bands = int(np.asarray(wfn.energies).shape[-1])
        self.heading("Wavefunctions", f"({os.path.basename(config.paths.wfn_file)})")
        try:
            from file_io.hybrid_metadata import resolve_wfn_hybrid_metadata
            resolve_wfn_hybrid_metadata(wfn, warn=True)
        except (ImportError, OSError, AttributeError, ValueError) as exc:
            from common.log import get_logger
            get_logger(__name__).debug("  [GWReport.wavefunctions] hybrid metadata probe skipped: %s", exc)
        self.emit_lines(wavefunction_lines(
            wfn=wfn, sym=sym, n_bands=n_bands, band_slices=band_slices,
            material_class=material_class, sys_dim=getattr(config, "sys_dim", None),
            verbose=self._verbose()))

    def auxiliary_files(self, *, config, wfn, sym, centroids=None,
                        zeta_ranges=None, band_slices=None,
                        strict: bool = False) -> None:
        """Upfront INPUT FILES preflight table (verifies all inputs before Stage 1)."""
        from common.input_preflight import InputFileSpec, validate_input_files

        grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
        n_bands = int(np.asarray(wfn.energies).shape[-1])
        nk_tot = int(getattr(sym, "nk_tot", int(np.prod(grid))))
        nk_red = int(getattr(sym, "nk_red", nk_tot))
        nspinor = int(getattr(wfn, "nspinor", 1) or 1)
        b_prot = int(band_slices.b3) if band_slices is not None else None

        specs: list[InputFileSpec] = []
        deck_p = getattr(config, "input_file", None)
        if deck_p:
            specs.append(InputFileSpec("input deck", str(deck_p), kind="deck", required=False))
        wfn_p = getattr(config.paths, "wfn_file", None)
        if wfn_p:
            specs.append(InputFileSpec(
                "wavefunctions", str(wfn_p), kind="wfn", required=strict,
                note=f"{grid[0]}x{grid[1]}x{grid[2]} ({nk_red} IBZ), {n_bands} bands",
            ))

        run_dir = str(getattr(config, "input_dir", ".") or ".")
        raw_keys = getattr(config, "raw_input_keys", frozenset()) or frozenset()
        explicit_ob = str(getattr(config.paths, "onebody_file", "") or "").strip()
        onebody_cand = explicit_ob if explicit_ob else os.path.join(run_dir, "onebody.h5")
        legacy_key_map = {
            "kin_ion": "kin_ion_file",
            "dipole": "dipole_file",
            "parallel_transport": "parallel_transport_file",
        }

        def _pick_onebody(comp: str, explicit_legacy: str | None, legacy_name: str) -> tuple[str, bool]:
            lkey = legacy_key_map.get(comp, "")
            if lkey in raw_keys and explicit_legacy:
                cand = explicit_legacy
            elif explicit_ob and "onebody_file" in raw_keys:
                cand = explicit_ob
            else:
                cand = explicit_legacy or explicit_ob
            try:
                from file_io.onebody import resolve_onebody_path
                chosen, grp = resolve_onebody_path(
                    run_dir, cand, component=comp, legacy_name=legacy_name, mesh=None,
                )
                return chosen, bool(grp)
            except Exception:
                if getattr(self, "rank", 0) == 0 and os.path.isfile(onebody_cand):
                    return onebody_cand, True
                return (str(explicit_legacy) if explicit_legacy else os.path.join(run_dir, legacy_name)), False

        centroid_file = config.paths.centroids_file
        if centroid_file:
            from file_io.paths import resolve_interp_points_path
            resolved_c = resolve_interp_points_path(run_dir, centroid_file, current=False)
            closed = bool(getattr(centroids, "orbit_closed", True)) if centroids is not None else True
            c_note = "orbit-closed" if closed else "orbit open"
            specs.append(InputFileSpec(
                "ISDF interp. points", str(resolved_c), kind="centroids",
                required=True, note=c_note,
            ))
        current = getattr(config.paths, "centroids_file_current", None)
        if current and not _same_path(current, centroid_file):
            from file_io.paths import resolve_interp_points_path
            resolved_cc = resolve_interp_points_path(run_dir, current, current=True)
            cur_closed = getattr(centroids, "transverse_orbit_closed", None) if centroids is not None else None
            c_note = "orbit open" if cur_closed is False else "orbit-closed"
            specs.append(InputFileSpec(
                "current interp. points", str(resolved_cc), kind="centroids",
                required=bool(getattr(config, "bispinor", False)), note=c_note,
            ))

        kin_ion_exp = getattr(config.paths, "kin_ion_file", None)
        kin_path = None
        has_kin_spec = False
        if kin_ion_exp or explicit_ob:
            kin_path, _ = _pick_onebody("kin_ion", kin_ion_exp, "kin_ion.h5")
            has_kin_spec = True
            specs.append(InputFileSpec(
                "H0 = K + V_ion", str(kin_path), kind="kin_ion",
                required=True, min_bands=b_prot, expected_nk=nk_tot, expected_nspinor=nspinor,
            ))

        head_cfg = getattr(config, "head", None)
        scr_cfg = getattr(config, "screening", None)
        needs_scr = bool(getattr(getattr(config, "compute_mode", None), "needs_screening", True))
        head_on = (
            needs_scr
            and head_cfg is not None
            and getattr(getattr(head_cfg, "correction", None), "value", "off") != "off"
        )
        head_overridden = (
            head_cfg is not None
            and getattr(head_cfg, "vhead", None) is not None
            and getattr(head_cfg, "whead_0freq", None) is not None
        )
        wcoul0_src = str(getattr(head_cfg, "wcoul0_source", "s_tensor") or "s_tensor").strip().lower()
        scr_src = str(getattr(scr_cfg, "source", "compute") or "compute").strip().lower()
        need_dipole = bool(head_on and not head_overridden and wcoul0_src == "s_tensor" and scr_src != "bgw_epsmat")
        need_eps0 = bool(head_on and not head_overridden and wcoul0_src == "epshead" and scr_src != "bgw_epsmat")
        dipole_exp = getattr(config.paths, "dipole_file", None)
        dipole_path, _ = _pick_onebody("dipole", dipole_exp, "dipole.h5")
        has_dip_spec = bool(need_dipole or ("dipole_file" in raw_keys and dipole_exp))
        if has_dip_spec:
            specs.append(InputFileSpec(
                "dipole mtx. els.", str(dipole_path), kind="dipole",
                required=need_dipole, min_bands=b_prot,
                expected_nk=nk_tot, expected_nspinor=nspinor,
            ))
        if need_eps0:
            eps0 = os.path.join(run_dir, "eps0mat.h5")
            specs.append(InputFileSpec(
                "BGW head eps0mat", eps0, kind="generic", required=True,
                remedy="place eps0mat.h5 in the run directory or set `wcoul0_source = s_tensor`",
            ))

        is_sc = getattr(getattr(config, "qp_solver", None), "value", None) == "self_consistent"
        sc_head = str(getattr(getattr(config, "sc", None), "head_update", "off") or "off")
        is_hybrid = False
        try:
            from file_io.hybrid_metadata import resolve_wfn_hybrid_metadata
            is_hybrid = bool(resolve_wfn_hybrid_metadata(wfn, warn=False).is_hybrid)
        except (ImportError, OSError, AttributeError, ValueError) as exc:
            from common.log import get_logger
            get_logger(__name__).debug("  [GWReport.auxiliary_files] hybrid metadata probe skipped: %s", exc)
            is_hybrid = False
        need_pt = bool(is_sc and sc_head == "parallel_transport")
        transport_exp = getattr(config.paths, "parallel_transport_file", None)
        transport_path, _ = _pick_onebody("parallel_transport", transport_exp, "parallel_transport.h5")
        if need_pt or ((is_sc or (is_hybrid and need_dipole and nk_tot > 1)) and transport_path):
            specs.append(InputFileSpec(
                "Berry curvature", str(transport_path), kind="parallel_transport",
                required=need_pt, min_bands=b_prot,
            ))

        if bool(getattr(config, "restart", False)):
            rst_f = getattr(config.paths, "restart_file", None)
            if rst_f:
                specs.append(InputFileSpec(
                    "GW restart tensors", str(rst_f), kind="restart", required=True,
                ))

        hall_f = getattr(config.paths, "static_gauge_hall_file", None)
        if getattr(config, "bispinor", False) and hall_f:
            specs.append(InputFileSpec(
                "static Hall gauge", str(hall_f), kind="generic",
                required=False,
                note=("ok" if (getattr(self, "rank", 0) == 0 and os.path.exists(hall_f))
                      else "absent -> sigma_H=0"),
            ))
        init_rot = getattr(getattr(config, "sc", None), "initial_qp_rotations_file", None)
        if init_rot:
            specs.append(InputFileSpec("SC warm-start", str(init_rot), kind="qp_rotations",
                                       required=True, min_bands=b_prot))
        hub_in = getattr(config.paths, "hubbard_input", None)
        if hub_in:
            specs.append(InputFileSpec("DFT+U parameters", str(hub_in), kind="generic", required=True))
        hub_occ = getattr(config.paths, "hubbard_occupations", None)
        if hub_occ:
            specs.append(InputFileSpec("DFT+U occupations", str(hub_occ), kind="generic", required=True))

        rows = validate_input_files(
            specs, strict=bool(strict), collective=bool(strict), stage="gw.input_preflight",
        )
        if has_kin_spec and has_dip_spec and _same_path(kin_path, dipole_path):
            rows = _merge_onebody_preflight_rows(rows)
        self.input_files_card(rows)

    def input_files(self, *, config, wfn, sym, centroids=None, zeta_ranges=None,
                    band_slices=None, material_class=None) -> None:
        """Combined ELECTRONIC STRUCTURE and AUXILIARY INPUT FILES (legacy entry point)."""
        self.wavefunctions(
            config=config, wfn=wfn, sym=sym, band_slices=band_slices,
            material_class=material_class)
        self.auxiliary_files(
            config=config, wfn=wfn, sym=sym, centroids=centroids,
            zeta_ranges=zeta_ranges)

    @staticmethod
    def trs_consequence(*, config, sym, material_class="insulator") -> str | None:
        """The automatic time-reversal-dependent branch this run takes (no deck
        key overrides it), for the symmetry block's time-reversal row."""
        allowed = bool(sym.trs_allowed)
        mode = config.compute_mode.value
        if mode == "tangential":
            if str(material_class) != "insulator":
                route = "fractional-occupation ordered pairs (independent of global TRS completion)"
            elif not allowed:
                route = ("global time reversal MEASURED BROKEN; ordered orientations use "
                         "one contour sweep plus the q-negated conjugate partner, retaining the TR-odd channel")
            else:
                route = "global time reversal MEASURED to hold; incumbent symmetric completion retained bit-for-bit"
            return "tangential chi0: " + route
        if mode == "gn_ppm":
            return ("GN probe: " + ("ordered orientations with the time-odd channel"
                                    if not allowed else "symmetric completion")
                    + ", in its own pass")
        if mode == "hl_ppm":
            return "HL-PPM: static W(0) + G-space f-sum rule (Hermitian; TRS-agnostic)"
        return None

    def bands(self, *, config, wfn, band_slices, zeta_ranges,
              centroids=None, meta=None, material_class=None) -> None:
        """BAND WINDOWS: concise 3-column table + ISDF centroid 5 meV rule."""
        self.heading("Band windows")
        self.emit_lines(band_window_lines(
            band_slices, zeta_ranges, wfn=wfn, centroids=centroids, meta=meta,
            material_class=material_class, config=config, verbose=self._verbose()))

    def memory_and_routing_plan(self, *, config, meta, band_slices, mesh_xy, sym, wfn) -> None:
        """Universal decimal-GB MEMORY PLAN (+ upfront OOM warnings; full tables in verbose)."""
        from common.gpu_utils import device_budget_bytes
        from common.log import get_logger, record
        from common.memory_plan import build_gw_memory_plan, device_memory_limits
        from distrib_la import mesh_platform
        from runtime.tiles import TILE_BYTES

        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        nk = int(getattr(meta, "nk_tot", 1) or 1)
        n_par = int(getattr(sym, "nk_red", None) or getattr(meta, "nk_red", None) or nk)
        nq_irr = int(len(getattr(sym, "q_irr_full_idx", (1,))) or 1)
        nb_sigma = max(1, int(band_slices.b3) - int(band_slices.b0))
        nb_chi = max(1, int(getattr(meta, "b_id_4_chi_user", band_slices.b4_logical)) - int(band_slices.b0))
        n_mu = int(getattr(meta, "n_rmu_padded", None) or getattr(meta, "n_rmu", 1) or 1)
        n_mu_t = int(getattr(meta, "n_rmu_transverse", 0) or getattr(meta, "n_rmu_T", 0) or 0)
        nspinor = int(getattr(meta, "nspinor", 1) or 1)
        restart = bool(getattr(config, "restart", False))
        ngkmax = int(getattr(wfn, "ngkmax", 0) or 0)
        ng_zeta: int | None = None
        head_cfg = getattr(config, "head", None)
        zc_raw = getattr(head_cfg, "zeta_cutoff", None)
        ecutwfc = float(getattr(wfn, "ecutwfc", 0.0) or 0.0)
        zeta_cut = (
            float(zc_raw) if zc_raw is not None
            else (ecutwfc if ecutwfc > 0.0 else None)
        )
        if not restart and zeta_cut is not None and zeta_cut > 0.0:
            try:
                if (getattr(sym, "q_irr_kgrid_int", None) is not None
                        and getattr(meta, "fft_grid", None) is not None
                        and getattr(meta, "kgrid", None) is not None
                        and getattr(meta, "sys_dim", None) is not None
                        and getattr(wfn, "bvec", None) is not None):
                    from .gw_init import zeta_sphere_ngkmax
                    ng_z_val = int(zeta_sphere_ngkmax(wfn, sym, meta, zeta_cut))
                    if ng_z_val > 0:
                        ng_zeta = ng_z_val
            except Exception:  # noqa: BLE001
                ng_zeta = None
            if ng_zeta is None and ngkmax > 0 and ecutwfc > 0.0:
                ng_zeta = max(1, int(round(ngkmax * (zeta_cut / ecutwfc) ** 1.5)))
        budget = float(device_budget_bytes())
        _, limit_b, total_b, _, _ = device_memory_limits(self.runtime, budget_bytes=budget)
        platform = mesh_platform(mesh_xy)
        sc_eigh = str(getattr(getattr(config, "sc", None), "eigh", "auto")).strip().lower()
        force_dist_qp = bool(
            sc_eigh in ("cusolvermp", "scalapack", "elpa")
            or getattr(getattr(config, "sc", None), "force_distributed_eigh", False)
        )
        mode_val = getattr(getattr(config, "compute_mode", None), "value", "tangential")
        w_acc = str(getattr(getattr(config, "sigma", None), "w_accuracy", "production")
                    or "production").strip().lower()
        trs_allowed = bool(getattr(sym, "trs_allowed", True))
        bispinor_flag = bool(getattr(config, "bispinor", False))
        rec_raw = getattr(meta, "tangential_recipe", None)
        rec = rec_raw if isinstance(rec_raw, dict) else {}
        stream_samples = 0
        if str(mode_val) == "tangential":
            from common.memory_plan import tangential_bank_equiv_matrices
            n_s_est = len(rec.get("fit_ids", ())) + len(rec.get("held_ids", ()))
            if n_s_est <= 0:
                n_s_est = 13 if w_acc == "relaxed" else 24
            equiv_m = tangential_bank_equiv_matrices(
                n_samples=n_s_est, w_accuracy=w_acc,
                trs_allowed=trs_allowed, bispinor=bispinor_flag,
                recipe=rec or None,
            )
            n_rows_est = max(1, int(nq_irr)) * (4 if bispinor_flag else 1)
            # Disk bank streams whenever the compressed bank payload does not comfortably fit in device memory.
            bank_per_rank = float(equiv_m * n_rows_est * 16 * n_mu * n_mu) / max(1, px * py)
            if budget > 0.0 and bank_per_rank > 0.35 * budget:
                stream_samples = int(n_s_est)
        fft_raw = getattr(wfn, "fft_grid", None)
        if fft_raw is None:
            fft_raw = getattr(meta, "fft_grid", None)
        fft_grid = (tuple(int(v) for v in fft_raw)
                    if fft_raw is not None and len(fft_raw) == 3 else None)
        kg_raw = getattr(wfn, "kgrid", None)
        if kg_raw is None:
            kg_raw = getattr(meta, "kgrid", None)
        kgrid = (tuple(int(v) for v in kg_raw)
                 if kg_raw is not None and len(kg_raw) == 3 else None)
        persist_w0 = bool(getattr(config, "write_restart_tensors", True))
        write_zeta = bool(getattr(config, "write_zeta_file", True))
        qp_solver = getattr(config, "qp_solver", None)
        qp_solver_val = str(getattr(qp_solver, "value", qp_solver) or "").strip().lower()
        is_sc = qp_solver_val == "self_consistent"
        include_hartree = True
        n_pole_est = 0
        mode_str = str(mode_val).strip().lower()
        if mode_str in ("tangential", "full_tangential"):
            rec = getattr(meta, "tangential_recipe", None) or {}
            tan_cfg = getattr(config, "tangential", None)
            cap_k = getattr(meta, "tangential_k_capacity", None)
            n_pole_est = int(
                (rec.get("Kmax") if isinstance(rec, dict) else getattr(rec, "Kmax", 0))
                or (rec.get("n_pole") if isinstance(rec, dict) else getattr(rec, "n_pole", 0))
                or (getattr(tan_cfg, "n_poles", 0) if tan_cfg is not None else 0)
                or (getattr(tan_cfg, "Kmax", 0) if tan_cfg is not None else 0)
                or (cap_k.get("held", 0) if isinstance(cap_k, dict) else 0)
                or 0
            )
            if n_pole_est <= 0:
                w_acc = str(getattr(getattr(config, "sigma", None), "w_accuracy", "production")
                            or "production").strip().lower()
                frac = float(rec.get("pole_budget_fraction", 0.0) if isinstance(rec, dict) else 0.0)
                if frac <= 0.0:
                    frac = 0.5 if w_acc == "relaxed" else 1.0
                n_pole_est = max(1, int(round(frac * n_mu)))
        _host_node_tot = None
        _ranks_per_node = None
        if str(platform).upper() != "CPU":
            import jax as _jax
            import os as _os
            _on_live_host = (
                _jax.default_backend() != "cpu"
                or any(_os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU"))
            )
            if _on_live_host:
                from common.gpu_utils import detect_host_ram_budget
                _, _host_node_tot, _ranks_per_node = detect_host_ram_budget()
        _diagrams_obj = getattr(getattr(config, "screening", None), "diagrams", "w_rpa")
        _scr_diag = str(getattr(_diagrams_obj, "value", _diagrams_obj) or "w_rpa").strip().lower()
        _nb_zeta_left = max(nb_sigma, nb_chi) if _scr_diag == "w_bse" else nb_sigma
        plan = build_gw_memory_plan(
            nk=nk, nq_irr=nq_irr, nb_sigma=nb_sigma, nb_chi=nb_chi,
            n_mu=n_mu, nspinor=nspinor, mesh_shape=(px, py),
            budget_bytes=budget, limit_bytes=limit_b, total_bytes=total_b,
            backend=platform,
            ngkmax=ngkmax, ng_zeta=ng_zeta, tile_bytes=float(TILE_BYTES),
            force_distributed_qp=force_dist_qp, compute_mode=str(mode_val),
            bispinor=bool(getattr(config, "bispinor", False)),
            n_mu_t=n_mu_t, sys_dim=int(getattr(config, "sys_dim", 3) or 3),
            n_parent=n_par, streamed_bank_samples=stream_samples,
            fft_grid=fft_grid, kgrid=kgrid, trs_allowed=trs_allowed,
            n_pole=n_pole_est, persist_w0=persist_w0,
            include_hartree=include_hartree, self_consistent=is_sc,
            write_zeta_file=write_zeta, restart=restart,
            screening_diagrams=_scr_diag,
            ranks_per_node=_ranks_per_node,
            host_node_total_bytes=_host_node_tot,
            nb_zeta_left=_nb_zeta_left,
            w_accuracy=w_acc,
            tangential_recipe=(rec or None),
        )
        self.memory_plan(plan)
        planned = [
            dict(stage=r.op, shape=r.shape, workspace_bytes=int(r.workspace_bytes),
                 route=r.route, reason=r.reason)
            for r in plan.routes
        ]
        get_logger(__name__).debug(
            "memory and routing plan",
            extra=record("memory.routing_plan", budget_bytes=int(budget),
                         platform=platform, planned_routes=planned),
        )

    def routing_summary(self) -> None:
        """ROUTING SUMMARY (verbose only): realized LA & synthesis routing decisions."""
        if not self._verbose():
            return
        from distrib_la import Plan
        decisions = Plan.routing_decisions()
        if not decisions:
            return
        lines = routing_decisions_table_lines(decisions)
        if not lines:
            return
        self.heading("Routing summary")
        self.emit_lines(lines)

    def sigma_coverage(self, *, config, band_slices, enk_dft_ry,
                       sigma_result, final: bool = False) -> None:
        """The dynamic Sigma grid against Sigma's resolved energy origin, as
        stage-3 rows (``coverage`` and the ``band tail`` fit; the grid is the
        ``Sigma rules`` row's)
        and the ``sigma.coverage`` record.  Shown once: the one-shot shows it
        under its stage (the same result), so the end-of-run call is then a
        no-op.  ``final`` (the end-of-run call) prints the rows in the
        QUADRATURE WINDOWS section (a self-consistent run's final map).

        The result owns this origin: for a metal it is the fixed-N chemical
        potential of the accepted map, while for an insulator it is the
        midgap.  Reconstructing it from ``wfn.efermi`` would silently
        misreport a metal.
        """
        if not config.compute_mode.is_dynamic or self._coverage_shown:
            return
        self._coverage_shown = True
        from common.log import block, get_logger, record
        log = get_logger(__name__)
        b = band_slices
        # The sampled grid the result was built on (grown past the requested
        # edges, or derived from the bands when they are unset).
        _grid = sigma_result.omega_grid_ev
        grid_lo, grid_hi = ((float(_grid[0]), float(_grid[-1])) if _grid is not None
                            else sigma_requested_edges_ev(config.sigma))
        ef_ev = float(sigma_result.efermi_dft_ev)
        provenance = getattr(sigma_result, "omega_reference_provenance", None)
        energies = np.asarray(enk_dft_ry, dtype=np.float64) * RYD_TO_EV
        rel = energies - ef_ev
        lv0, lv1 = b.b1 - b.b0, b.b2 - b.b0
        lc0, lc1 = b.b2 - b.b0, b.b3 - b.b0

        def span(i0, i1):
            if i1 <= i0:
                return None
            values = rel[:, i0:i1]
            return float(np.min(values)), float(np.max(values))

        val_span, cond_span = span(lv0, lv1), span(lc0, lc1)
        target = [v for pair in (val_span, cond_span) if pair is not None
                  for v in pair]
        omega_grid = np.asarray(() if _grid is None else _grid, dtype=np.float64)
        on_shell = sigma_result.sigma_c_on_shell is not None
        step = float(config.sigma.omega_step_ev)
        # The grid itself is the Sigma rules row's (stage 3); after the sweep
        # the log keeps the coverage verdict and the band-tail fit (owner
        # notes 2026-10-20).  The grid's figures stay in the record.
        rows = []
        fields = dict(efermi_ev=ef_ev, reference=str(provenance),
                      grid_ev=[grid_lo, grid_hi], step_ev=step,
                      points=int(omega_grid.size), on_shell=bool(on_shell),
                      dft_valence_ev=val_span, dft_conduction_ev=cond_span)
        if target:
            target_lo, target_hi = min(target), max(target)
            lower_margin = target_lo - grid_lo
            upper_margin = grid_hi - target_hi
            fields.update(margin_below_ev=lower_margin, margin_above_ev=upper_margin)
            if lower_margin >= 0.0 and upper_margin >= 0.0:
                fields["status"] = "COMPLETE"
                if self._verbose():
                    rows.append(("coverage", f"COMPLETE: margins {lower_margin:.2f} eV below "
                                 f"and {upper_margin:.2f} eV above the requested bands"))
            else:
                fields["status"] = "INCOMPLETE"
                shortfalls = []
                if lower_margin < 0.0:
                    shortfalls.append(f"{-lower_margin:.2f} eV below")
                if upper_margin < 0.0:
                    shortfalls.append(f"{-upper_margin:.2f} eV above")
                rows.append(("coverage", "INCOMPLETE: short by " + " and ".join(shortfalls)
                             + " the requested bands"))
                coverage = getattr(sigma_result, "omega_coverage", None)
                policy_name = str(getattr(coverage, "policy", "unknown"))
                affected = ""
                if coverage is not None:
                    mask = np.asarray(getattr(coverage, "mask_kn", ()))
                    default_uncovered = (int(np.count_nonzero(~mask.astype(
                        bool))) if mask.size else 0)
                    n_uncovered = int(getattr(
                        coverage, "n_uncovered", default_uncovered))
                    if mask.size:
                        affected = f", {n_uncovered}/{mask.size} out-of-grid states"
                uncovered = tuple(getattr(coverage, "uncovered_bands", ()) or ())
                if uncovered:
                    log.debug("sigma_grid_incomplete bands: " + "; ".join(uncovered))
                if not uncovered:
                    detail = f"policy {policy_name}: out-of-grid states use Sigma(omega=0)"
                elif self._verbose() or len(uncovered) <= 3:
                    detail = (f"policy {policy_name}: out-of-grid states use Sigma(omega=0) "
                              f"({'; '.join(uncovered)})")
                else:
                    detail = (f"{_summarize_uncovered_bands(uncovered)}; policy {policy_name} "
                              "(Sigma(omega=0)); set LORRAX_DEBUG_PRINT=1 for per-band list")
                self.warn(Message(
                    "WARNING", "sigma_grid_incomplete",
                    "the dynamic Sigma grid does not cover every requested band",
                    found=("grid", "short by " + "; ".join(shortfalls) + affected),
                    lines=(detail,),
                    fix="widen sigma_omega_min_ev / sigma_omega_max_ev, or add a "
                        "sigma_omega_patches_ev window over them"))

        estimator = (getattr(
            sigma_result, "band_extrapolation_estimator", None)
            or config.sigma.band_extrapolation_estimator)
        scheme = (getattr(sigma_result, "band_extrapolation_scheme", None)
                  or config.sigma.band_extrapolation_bracket_scheme)
        counts = getattr(sigma_result, "band_extrapolation_counts", None)
        raw = getattr(sigma_result, "sigma_c_at_dft_diag_unextrap_ev", None) is not None
        fields.update(band_tail=bool(config.sigma.band_extrapolation),
                      tail_estimator=str(estimator), tail_brackets=str(scheme),
                      tail_counts=[int(v) for v in counts] if counts else None,
                      raw_columns=bool(raw))
        if config.sigma.band_extrapolation and (final or self._verbose()):
            tail = f"{estimator} fit"
            if counts:
                tail += " on bands " + " / ".join(str(int(v)) for v in counts)
            rows.append(("band tail", tail))
        elif self._verbose():
            rows.append(("band tail", "off: Sigma_c is the band sum truncated at the Sigma window"))
        log.debug("Sigma coverage", extra=record("sigma.coverage", **fields))
        if not rows:
            return
        if not final:
            for label, value in rows:
                log.info(value, extra=block("sigma", label=label))
            return
        if not self._quadrature_heading:
            self._quadrature_heading = True
            self.heading("Quadrature windows")
        for label, value in rows:
            wrapped = wrap_value(value, first_col=LABEL + 2)
            self.emit_lines(kv_lines([(label, wrapped[0])]) + list(wrapped[1:]))

    def quadrature(self, *, self_consistent: bool = False) -> None:
        """The quadrature rules no stage showed (a self-consistent run's final
        Sigma plan, or rules recorded outside the one-shot stages), in eV.

        A self-consistent run shows its chi0 rules at the start of its SC
        stage, so they are not repeated here (the ``screening.chi0_rules``
        record keeps every rule); its Sigma table is the final map's plan."""
        from common.log import get_logger, record
        rules = quadrature_log.chi_rules()
        geometry, plans = quadrature_log.sigma_plan()
        # A table its stage printed (one-shot: chi0 under Screening, the one
        # Sigma plan under Self-energy) is not repeated here.
        if quadrature_log.shown("chi") or self_consistent:
            if rules and self_consistent:
                get_logger(__name__).debug("chi0 rules (all maps)", extra=record(
                    "screening.chi0_rules_all_maps", rules=rules))
            rules = []
        if quadrature_log.shown("sigma") and plans <= 1:
            geometry = None
        if not rules and geometry is None:
            return
        self._quadrature_heading = True
        self.heading("Quadrature windows")
        if rules:
            self.emit(f"  {'chi0 rules':<15}" + chi_rules_header())
            self.emit("  " + " " * 15 + underline(chi_rules_header()))
            for line in chi_rule_rows(rules):
                self.emit("  " + " " * 15 + line)
        if geometry is not None:
            head, rows = sigma_rule_detail_lines(geometry)
            if self_consistent:
                head = "final map: " + head
            elif plans > 1:
                head += f" (last of {plans} plans)"
            wrapped = wrap_value(head, first_col=LABEL + 2)
            self.emit_lines(kv_lines([("Sigma rules", wrapped[0])]) + list(wrapped[1:]))
            self.emit_lines("  " + row for row in rows)

    def results(self, *, band_slices, e_dft_ry, e_qp_ry, config, sym, wfn,
                sigma_result=None, sc_run=None, material_class: str | None = None,
                sigma_lorentz_diag_skn_ry=None, head_sigma_split_skn_ry=None,
                sigma_c_odd_at_dft_ev=None, sig_x_diag_ry=None,
                sigma_c_at_dft_ev=None, vxc_range_ev=None) -> None:
        """RESULTS: the band edges of DFT, eqp0, eqp1 and the full-matrix H(QP)
        (or metallic E_F + QP shifts for metals), plus on-shell Z-factor,
        optional bispinor Lorentz sector, and TR-odd self-energy tables."""
        dft = np.asarray(e_dft_ry, dtype=np.float64) * RYD_TO_EV
        qp = np.asarray(e_qp_ry, dtype=np.float64) * RYD_TO_EV
        if self.rank != 0:
            return
        b = band_slices
        valence = int(b.b2)                      # 1-based top valence band
        first = int(b.b0) + 1
        kpoints = np.asarray(wfn.kpoints, dtype=np.float64)
        rows: list = []
        dft_row = None
        for label, path in (("eqp0 (Sigma at E_DFT)", config.paths.eqp0_file),
                            ("eqp1 (Z-linearized)", config.paths.eqp1_file)):
            table = read_eqp_table(path, kpoints=kpoints)
            if table is None:
                continue
            labels, bands, e_dft, e_qp = table
            if dft_row is None:
                dft_row = ("DFT", e_dft, int(bands[0]), labels)
            rows.append((label, e_qp, int(bands[0]), labels))
        if dft_row is None:
            dft_row = ("DFT", dft, first, _k_labels(dft.shape[0], sym))
        rows.append(("full-matrix H(QP)", qp, first, _k_labels(qp.shape[0], sym)))
        rows.insert(0, dft_row)
        ef = getattr(sigma_result, "efermi_dft_ev", None)
        reference = getattr(sigma_result, "omega_reference_provenance", None)
        is_metal = (
            str(material_class or "").strip().lower() == "metal"
            or str(getattr(sigma_result, "material_class", "") or "").strip().lower() == "metal"
            or (reference is not None and "metal" in str(reference).lower())
        )
        self.heading("Results")
        if sc_run is not None and sc_run.final is not None:
            self.emit_lines(sc_results_lines(
                rows[0], rows[1], sc_run, valence_band=valence,
                ef_ev=None if ef is None else float(ef),
                reference=str(reference) if reference else None))
        elif is_metal:
            self.emit_lines(metal_results_lines(
                rows, ef_ev=None if ef is None else float(ef),
                reference=str(reference) if reference else None))
        else:
            is_dyn = bool(getattr(getattr(config, "compute_mode", None), "is_dynamic", False))
            self.emit_lines(results_lines(
                rows, valence_band=valence,
                headline_prefix=("eqp1" if is_dyn else None),
            ))
        # On-shell Z-factor summary (analytical dSigma_c/domega) & implied V_xc sanity
        diag_kv: list[tuple[str, str]] = []
        on_shell = getattr(sigma_result, "sigma_c_on_shell", None) if sigma_result is not None else None
        if on_shell is not None:
            try:
                op = np.asarray(on_shell)
                if op.ndim == 3 and op.shape[0] >= 4:
                    ds = np.real(op[2])
                    cov = np.real(op[3]) != 0.0
                    with np.errstate(divide="ignore", invalid="ignore"):
                        z_arr = np.where(cov, 1.0 / (1.0 - ds), np.nan)
                    fin = np.isfinite(z_arr)
                    if np.any(fin):
                        zf = z_arr[fin]
                        n_out = int(np.count_nonzero((zf <= 0.0) | (zf > 1.0)))
                        z_parts = []
                        iv, ic = valence - first, valence + 1 - first
                        if not is_metal and 0 <= iv < dft.shape[1] and 0 <= ic < dft.shape[1] and z_arr.shape == dft.shape:
                            kv = int(np.argmax(dft[:, iv]))
                            kc = int(np.argmin(dft[:, ic]))
                            if np.isfinite(z_arr[kv, iv]) and np.isfinite(z_arr[kc, ic]):
                                z_parts.append(f"Z_VBM = {float(z_arr[kv, iv]):.3f}, Z_CBM = {float(z_arr[kc, ic]):.3f}")
                        z_parts.append(f"range [{float(zf.min()):.3f}, {float(zf.max()):.3f}]")
                        z_parts.append(f"{n_out} outside (0, 1]")
                        diag_kv.append(("Z-factor", "; ".join(z_parts)))
            except Exception as exc:                   # noqa: BLE001
                from common.log import get_logger
                get_logger(__name__).debug("Z-factor summary skipped: %s", exc)
        if vxc_range_ev is not None:
            lo_v, hi_v = float(vxc_range_ev[0]), float(vxc_range_ev[1])
            ok_v = (-50.0 <= lo_v and hi_v <= 2.0)
            diag_kv.append(("implied V_xc", f"[{lo_v:+.2f}, {hi_v:+.2f}] eV ({'PASS' if ok_v else 'check'})"))
        if diag_kv:
            self.emit_lines(kv_lines(diag_kv))
        extra_lorentz = lorentz_sector_lines(
            sigma_lorentz_diag_skn_ry=sigma_lorentz_diag_skn_ry,
            head_sigma_split_skn_ry=head_sigma_split_skn_ry,
        )
        if extra_lorentz:
            self.emit_lines(extra_lorentz)
        if sigma_c_odd_at_dft_ev is not None:
            xc_ev = None
            if sigma_lorentz_diag_skn_ry is not None:
                xc_ev = np.sum(np.asarray(sigma_lorentz_diag_skn_ry), axis=0) * RYD_TO_EV
            elif sig_x_diag_ry is not None:
                xc_ev = (np.asarray(sig_x_diag_ry) * RYD_TO_EV
                         + (0.0 if sigma_c_at_dft_ev is None else np.asarray(sigma_c_at_dft_ev)))
            self.emit_lines(tr_odd_sigma_lines(
                sigma_c_odd_at_dft_ev,
                xc_diag_ev=xc_ev,
                is_pole_route=bool(getattr(config.compute_mode, "is_pole_route", True)),
                probe_herm=getattr(sigma_result, "ppm_probe_hermiticity_residual", None),
                odd_even_ratio=getattr(sigma_result, "ppm_odd_even_residue_ratio", None),
                has_sigma_c=(sigma_c_at_dft_ev is not None or sigma_lorentz_diag_skn_ry is not None),
            ))

    def timings(self, records, *, wall: float, config=None) -> None:
        """Print accumulated, non-overlapping major scientific stages.

        ``gw_jax.isdf`` and ``gw_jax.screening`` are inclusive parent timers.
        Their named child rows are therefore subtracted from a residual setup
        row instead of being added beside the parent.  This keeps the report's
        invariant explicit: every displayed stage contributes to the wall
        exactly once, while retaining the zeta/V and chi0/W distinctions that
        operators use to diagnose scaling. Printed once: a refusal raised after
        the completed run's table (the artifact gate) does not repeat it.
        """
        if self._timings_emitted:
            return
        self._timings_emitted = True
        rows = list(records)

        def total(predicate):
            chosen = [row for row in rows if predicate(row)]
            return _Band(sum(float(row["inclusive"]) for row in chosen),
                         plus=[tuple(row.get("path", (row["name"],))) for row in chosen])

        def top_level(*names):
            wanted = set(names)
            return total(lambda r: r["name"] in wanted
                         and tuple(r.get("path", (r["name"],)))
                         == (r["name"],))

        def outer(*names):
            """The named sections at any depth, less those nested in one of them
            (a stage section a manual stage now holds is no longer top-level)."""
            wanted = set(names)
            return total(lambda r: r["name"] in wanted and not any(
                str(parent) in wanted for parent in tuple(r.get("path", ()))[:-1]))

        def outer_prefixed(prefix, *, within=None, excluding=()):
            def selected(row):
                path = tuple(row.get("path", (row["name"],)))
                if not row["name"].startswith(prefix):
                    return False
                if within is not None and (not path or path[0] != within):
                    return False
                if any(str(parent).startswith(excluding) for parent in path[:-1]):
                    return False
                return not any(str(parent).startswith(prefix)
                               for parent in path[:-1])
            return total(selected)

        def partition(parent, prefixes, label):
            """Replace an inclusive band by disjoint descendants and residuals."""
            parents = [r for r in rows if r["name"] == parent]
            result = []
            for owner in parents:
                path = tuple(owner.get("path", (parent,)))
                selected = {tuple(r["path"]): r for r in rows
                            if tuple(r.get("path", ()))[:len(path)] == path
                            and len(r.get("path", ())) > len(path)
                            and r["name"].startswith(prefixes)}

                def visit(key, row, title):
                    children = [p for p in selected if p[:len(key)] == key
                                and len(p) > len(key)
                                and not any(q != p and len(q) > len(key)
                                            and p[:len(q)] == q for q in selected)]
                    for child in children:
                        name = selected[child]["name"].split(".", 1)[1]
                        visit(child, selected[child], label + " " + name)
                    residual = float(row["inclusive"]) - sum(
                        float(selected[p]["inclusive"]) for p in children)
                    result.append((title + (" other" if children else ""),
                                   _Band(residual, plus=(key,), minus=children).floor()))

                visit(path, owner, label)
            # A name may occur under the first-call probe and ordinary sweep.
            totals = {}
            for name, band in result:
                totals[name] = totals.get(name, 0.0) + band
            return list(totals.items())

        isdf_total = top_level("gw_jax.isdf")
        zeta = total(lambda r: r["name"] == "gw_jax.zeta_fit_chunked"
                     and tuple(r.get("path", ()))[:1] == ("gw_jax.isdf",))
        zeta_backfill = total(
            lambda r: r["name"] == "gw_jax.restart_zeta_backfill"
            and tuple(r.get("path", ()))[:1] == ("gw_jax.isdf",))
        zeta_transverse = outer_prefixed(
            "gw_jax.zeta_fit_transverse", within="gw_jax.isdf")
        zeta_backfill_t = total(
            lambda r: r["name"] == "gw_jax.restart_zeta_backfill_transverse"
            and tuple(r.get("path", ()))[:1] == ("gw_jax.isdf",))
        isdf_precompile = outer_prefixed(
            "gw_jax.isdf_precompile", within="gw_jax.isdf")
        # The bispinor's CC and TT tiles (V_q_compute_cc / _tt) are V(q) too.
        v_q = outer_prefixed("gw_jax.V_q_compute", within="gw_jax.isdf")
        restart_load = total(
            lambda r: r["name"] == "gw_jax.restart_load"
            and tuple(r.get("path", ()))[:1] == ("gw_jax.isdf",))
        isdf_support = (
            isdf_total - zeta - zeta_backfill - zeta_transverse - zeta_backfill_t
            - isdf_precompile - v_q - restart_load).floor()

        screening_total = top_level("gw_jax.screening")
        # A tangential bank or lazy static W(0) persist may call chi/W owners
        # internally. Their inclusive bands already own those seconds; exclude
        # them so nothing is double-counted across Screening rows.
        chi0 = outer_prefixed("chi.", within="gw_jax.screening",
                              excluding=("spole.", "gw_jax.persist_w0"))
        w_screen = outer_prefixed("W.", within="gw_jax.screening",
                                  excluding=("spole.", "gw_jax.persist_w0"))
        # Fused 1-q GN/HL-PPM host-staged fit runs inside W.exec under Screening.
        # Keep gn_ppm.fit in its own stage row and exclude its nested slice from
        # W.exec so Screening + Fit + Sigma never double-count wall time.
        w_screen_gn_fit = total(
            lambda r: r["name"].startswith("gn_ppm.fit")
            and tuple(r.get("path", ()))[:1] == ("gw_jax.screening",)
            and any(str(p).startswith("W.") for p in tuple(r.get("path", ()))[:-1])
            and not any(str(p).startswith(("spole.", "gw_jax.persist_w0", "gn_ppm.fit"))
                        for p in tuple(r.get("path", ()))[:-1]))
        w_screen = (w_screen - w_screen_gn_fit).floor()
        spole_rows = [r for r in rows if r["name"].startswith("spole.")
                      and tuple(r.get("path", ()))[:1] == ("gw_jax.screening",)
                      and not any(str(p).startswith("spole.")
                                  for p in r.get("path", ())[:-1])]
        minimax = outer("gw_jax.minimax_quadrature")
        head_dft = total(
            lambda r: r["name"] in ("gw.head_dft", "gw_jax.head_dft")
            and "spole.screening_finalize" not in tuple(r.get("path", ()))[:-1]
            and "gw.head_dft" not in tuple(r.get("path", ()))[:-1]
            and "gw_jax.head_dft" not in tuple(r.get("path", ()))[:-1])
        w_persist = outer("gw_jax.persist_w0", "gw_jax.persist_ladder_w0", "gw_jax.static_head")
        inside = lambda band: _Band(sum(
            float(r["inclusive"]) for r in rows
            if tuple(r.get("path", ()))[:1] == ("gw_jax.screening",)
            and tuple(r.get("path", ())) in band.plus), plus=[
                p for p in band.plus if p[:1] == ("gw_jax.screening",)])
        inside_sigma = lambda band: _Band(sum(
            float(r["inclusive"]) for r in rows
            if bool(r.get("path"))
            and tuple(r.get("path", ()))[0] in ("gw_jax.sigma", "gw_jax.sc_driver")
            and "sc.w_response" not in tuple(r.get("path", ()))[:-1]
            and tuple(r.get("path", ())) in band.plus), plus=[
                p for p in band.plus
                if bool(p)
                and p[0] in ("gw_jax.sigma", "gw_jax.sc_driver")
                and "sc.w_response" not in p[:-1]])

        sigma_total = top_level("gw_jax.sigma", "gw_jax.sc_driver")
        sc_w_response = outer_prefixed("sc.w_response")
        sig_x = outer_prefixed("sigma.exchange", excluding=("sc.w_response",))
        sig_ppm_fit = (
            outer_prefixed("gn_ppm.fit", excluding=("sc.w_response",))
            + outer_prefixed("hl_ppm.build", excluding=("sc.w_response",))
        )
        setup_rt = total(lambda r: r["name"].startswith("gw_jax.runtime_stack."))
        setup_imp = top_level("gw_jax.imports")
        setup_preproc = top_level("gw_jax.preprocessing")
        setup_in = (top_level("gw_jax.startup") - setup_preproc).floor()
        mean_field = outer("gw_jax.kin_ion_load")
        qp_solve = outer("gw_jax.solve_qp", "gw_jax.qp_eigh")
        result_writes = outer("gw_jax.output")
        verbose = self._verbose()

        if verbose:
            screening_details = []
            for name in dict.fromkeys(r["name"] for r in spole_rows):
                label = name.removeprefix("spole.")
                if label.startswith("device_wait."):
                    label = "wait before " + label.removeprefix("device_wait.")
                elif label.startswith("rank_wait."):
                    continue
                elif label == "passivity_held":
                    label = "passivity + held (fused)"
                if name == "spole.bank" and any(r["name"].startswith("bank.") for r in rows):
                    screening_details.extend(partition("spole.bank", ("bank.",), "bank"))
                    continue
                screening_details.append(("spole " + label,
                    total(lambda r: r in spole_rows and r["name"] == name)))
            screening_details.append(("spole rank synchronization",
                total(lambda r: r in spole_rows and r["name"].startswith("spole.rank_wait."))))
            screening_support = (screening_total - chi0 - w_screen
                                 - inside(minimax) - inside(head_dft) - inside(w_persist)
                                 - inside(sig_ppm_fit) - inside(sig_x)
                                 - inside(outer_prefixed("sigma.input_wait"))
                                 - sum(value for _, value in screening_details)).floor()
            sigma_refit = outer_prefixed("sigma.rule_refit")
            sigma_plan = outer_prefixed("sigma.rule_plan") - sigma_refit
            sigma_sweep = outer_prefixed("sigma.tau_sweep")
            sigma_details = [
                ("Sigma pending inputs", outer_prefixed("sigma.input_wait")
                 + outer_prefixed("sigma.finalize_input_wait")),
                ("Sigma exchange", sig_x),
                ("Sigma Hartree", outer_prefixed("sigma.hartree")),
                ("HL-PPM f-sum poles" if any(r["name"].startswith("hl_ppm.") for r in rows) else "GN-PPM fit", sig_ppm_fit),
                ("Sigma model validation", outer_prefixed("sigma.model_validate")),
                ("Sigma capacity", outer_prefixed("sigma.capacity")),
                ("Sigma branches", outer_prefixed("sigma.branches")),
                ("Sigma census", outer_prefixed("sigma.census")),
                ("Sigma finalize + writes", outer_prefixed("gw_jax.dynamic_sigma_finalize")),
            ]
            sigma_other = (sigma_total - sc_w_response - inside_sigma(sigma_refit)
                           - inside_sigma(sigma_plan) - inside_sigma(sigma_sweep)
                           - sum(inside_sigma(value) for _, value in sigma_details)).floor()
            stages = [
                ("runtime bring-up", setup_rt),
                ("pre-main + imports", setup_imp),
                ("input + run setup", setup_in),
                ("inline preprocessing", setup_preproc),
                ("zeta", zeta),
                ("zeta backfill", zeta_backfill),
                ("zeta transverse", zeta_transverse),
                ("zeta backfill transverse", zeta_backfill_t),
                ("V(q)", v_q),
                ("restart load", restart_load),
                ("ISDF kernel precompile", isdf_precompile),
                ("ISDF setup + I/O", isdf_support),
                ("minimax tau-quadrature", minimax),
                ("DFT head & wings (q->0)", head_dft),
                ("chi0", chi0),
                ("W", w_screen),
                *screening_details,
                ("spole other" if spole_rows else "screening support", screening_support),
                ("W persist + q0 head", w_persist),
                ("SC W response", sc_w_response),
                ("Sigma rule plan", sigma_plan),
                ("SC Sigma rule refit", sigma_refit),
                ("Sigma tau sweep", sigma_sweep),
                *sigma_details,
                ("Sigma other", sigma_other),
                ("mean-field load", mean_field),
                ("QP solve + diagonalize", qp_solve),
                ("result writes", result_writes),
            ]
        else:
            # Default user TIMING table: crisp, mode-aware physics stages only
            # (no internal spole/bank/Sigma plumbing sub-timers).  Disjoint
            # subtraction preserves exact wall accounting and peak ownership.
            cfg = config if config is not None else getattr(self, "_config", None)
            mode_val = getattr(getattr(cfg, "compute_mode", None), "value", None)
            if mode_val is None and spole_rows:
                mode_val = "tangential"
            diagrams_val = getattr(getattr(getattr(cfg, "screening", None), "diagrams", None), "value", "w_rpa")
            is_ladder = diagrams_val in ("w_bse", "w_rpa_resolvent") or any(
                r["name"] in ("gw_jax.w_ladder", "gw_jax.persist_ladder_w0", "gw_jax.ladder_head_fit")
                for r in rows
            )
            spole_chi0 = outer("spole.chi0")
            bank_names = ("spole.bank", "spole.bank_setup", "spole.screening_setup")
            spole_bank = total(lambda r: r in spole_rows and r["name"] in bank_names)
            spole_head = total(lambda r: r in spole_rows and r["name"] == "spole.screening_finalize")
            spole_model = total(lambda r: r in spole_rows
                                and r["name"] not in (*bank_names, "spole.screening_finalize"))
            bgw_import = outer("W.read_bgw_epsmat")
            w_ladder = outer("gw_jax.w_ladder")
            ladder_head = outer("gw_jax.ladder_head_fit")
            rpa_persist = outer("gw_jax.persist_w0")
            ladder_persist = outer("gw_jax.persist_ladder_w0")
            w0_persist_band = rpa_persist + ladder_persist

            chi0_band = chi0 + spole_chi0
            head_corr_band = spole_head + outer("gw_jax.static_head")
            dyson_band = (screening_total - chi0 - inside(minimax) - inside(head_dft)
                          - inside(spole_chi0)
                          - inside(head_corr_band) - inside(w0_persist_band)
                          - inside(w_ladder) - inside(ladder_head) - inside(bgw_import)
                          - inside(sig_ppm_fit) - inside(sig_x)
                          - spole_model).floor()
            has_dyson = float(w_screen) >= 0.005 or float(spole_bank) >= 0.005
            has_other_scr = any(float(b) >= 0.005
                                for b in (chi0_band, spole_model, head_corr_band,
                                          w0_persist_band, sc_w_response, w_ladder, bgw_import))
            if is_ladder:
                chi0_label = "chi0(z) quadrature"
                dyson_label = "RPA static W(0) rung"
            elif mode_val == "cohsex":
                chi0_label = "static polarizability chi0(0)"
                dyson_label = ("static screened W(q, 0)" if has_dyson else
                               "screening setup" if has_other_scr else "Screening")
            elif mode_val == "gn_ppm":
                chi0_label = "polarizability chi0 (GN-PPM)"
                dyson_label = ("screened W (GN-PPM)" if has_dyson else
                               "screening setup" if has_other_scr else "Screening")
            elif mode_val == "hl_ppm":
                chi0_label = "polarizability chi0 (HL-PPM)"
                dyson_label = ("screened W (HL-PPM)" if has_dyson else
                               "screening setup" if has_other_scr else "Screening")
            elif mode_val == "tangential":
                chi0_label = ("chi0(z) quadrature" if float(chi0) < 0.005
                              else "polarizability chi0(z)")
                # Concise: no redundant W(q, z) alongside polarizability chi0(z).
                dyson_label = ("polarizability chi0(z)" if has_dyson else
                               "screening setup" if has_other_scr else "Screening")
            else:
                chi0_label = "polarizability chi0(z)"
                dyson_label = ("screened interaction W(q, z)" if has_dyson else
                               "screening setup" if has_other_scr else "Screening")

            # Exclude persist_w0 / persist_ladder_w0 when nested inside gw_jax.sc_driver
            # so SC runs never double-count static W(0) persistence!
            inside_sc = lambda band: _Band(sum(
                float(r["inclusive"]) for r in rows
                if tuple(r.get("path", ()))[:1] == ("gw_jax.sc_driver",)
                and tuple(r.get("path", ())) in band.plus), plus=[
                    p for p in band.plus if p[:1] == ("gw_jax.sc_driver",)])
            sigma_net = (sigma_total - sc_w_response - inside_sc(w0_persist_band)).floor()
            sig_h = outer_prefixed("sigma.hartree")
            sc_vh = outer_prefixed("vh.rebuild")
            sc_head = outer_prefixed("sc.head_update")
            sc_mix = outer_prefixed("sc.map_assemble") + outer_prefixed("sc.anderson")
            sc_io = outer_prefixed("sc.write_artifacts")
            sig_cohsex = outer_prefixed("sigma.cohsex")
            sig_cd = outer_prefixed("sigma.cd_integrate")
            sig_quad = outer_prefixed("sigma.rule_plan")
            sig_tau_total = outer_prefixed("sigma.tau_sweep")
            sig_tau_prep = outer_prefixed("tau.synthesis_setup")
            sig_tau_int = (sig_tau_total - sig_tau_prep).floor()
            sig_named = (sig_x + sig_h + sc_vh + sc_head + sc_mix + sc_io
                         + sig_cohsex + sig_cd + sig_quad + sig_ppm_fit + sig_tau_total)
            sig_named_in_sigma = inside_sigma(sig_named)
            use_sig_children = float(sig_named) >= 0.005 and (
                float(sigma_net) >= 0.005
                or float(inside(sig_x) + inside(sig_ppm_fit)) >= 0.005
            )
            sig_rest = (sigma_net - sig_named_in_sigma).floor() if use_sig_children else _Band()
            ppm_fit_label = "HL-PPM G-space f-sum poles" if mode_val == "hl_ppm" else "GN-PPM pole fit"
            corr_int_label = (
                "Sigma_c GN-PPM freq integration" if mode_val == "gn_ppm" else
                "Sigma_c HL-PPM freq integration" if mode_val == "hl_ppm" else
                "Sigma_c full-freq integration"
            )
            is_dyn_mode = mode_val in ("tangential", "gn_ppm", "hl_ppm", None)
            sig_rest_label = ("Sigma_c head, at-DFT & I/O"
                              if (is_dyn_mode and float(sig_tau_total + sig_cd) >= 0.005)
                              else "Sigma finalize & I/O")

            persist_rows = (
                [("RPA W0 persist", rpa_persist),
                 ("ladder W0_ladder persist", ladder_persist)]
                if is_ladder else
                [("static W(0) persist (BSE)", w0_persist_band)]
            )
            stages = [
                ("runtime bring-up", setup_rt),
                ("pre-main & imports", setup_imp),
                ("input & deck setup", setup_in),
                ("inline preprocessing", setup_preproc),
                ("restart load", restart_load),
                ("wavefunction I/O", isdf_support),
                ("ISDF kernel precompile", isdf_precompile),
                ("fit ISDF basis zeta_q,mu(G)", zeta),
                ("backfill ISDF basis zeta_q,mu(G)", zeta_backfill),
                ("fit transverse zeta_q,mu(G)", zeta_transverse),
                ("backfill transverse zeta_q,mu(G)", zeta_backfill_t),
                ("Coulomb matrix <zeta|V_q|zeta>", v_q),
                ("minimax tau-quadrature", minimax),
                ("DFT head & wings (q->0)", head_dft),
                ("import BerkeleyGW epsmat", bgw_import),
                (chi0_label, chi0_band),
                (dyson_label, dyson_band),
                ("BSE ladder W(q, z) GMRES", w_ladder),
                ("ladder head fit", ladder_head),
                ("pole fit of W(q, omega)", spole_model),
                ("head-wing corrections", head_corr_band),
                *persist_rows,
                ("SC screening W(q, omega)", sc_w_response),
                *(
                    [
                        ("bare exchange Sigma_x", sig_x),
                        ("Hartree potential V_H", sig_h),
                        ("SC V_H density rebuild", sc_vh),
                        ("SC q->0 head update", sc_head),
                        ("static SX + COH (COHSEX)", sig_cohsex),
                        ("Sigma_c quadrature rules", sig_quad),
                        (ppm_fit_label, sig_ppm_fit),
                        ("W(tau) pole synthesis setup", sig_tau_prep),
                        (corr_int_label, sig_tau_int),
                        ("Sigma_c contour deformation", sig_cd),
                        ("SC map assembly & mixing", sc_mix),
                        ("SC QP artifacts I/O", sc_io),
                        (sig_rest_label, sig_rest),
                    ] if use_sig_children else [("Self-energy", sigma_net)]
                ),
                ("QP eigensolve + output", mean_field + qp_solve + result_writes),
            ]
        # A stage absent in a mode should not occupy a zero-valued report row.
        # Use the table's two-decimal display threshold so a floating-point
        # subtraction residual cannot survive the filter as ``0.00 s``.
        stages = [(name, band) for name, band in stages
                  if float(band) >= 0.005]
        accounted = sum(float(band) for _name, band in stages)
        other_s = max(float(wall) - accounted, 0.0)
        if verbose or other_s >= 0.005 or not stages:
            stages.append(("other driver work" if verbose else "other", _Band(
                other_s,
                plus=[tuple(r.get("path", (r["name"],))) for r in rows
                      if len(r.get("path", (r["name"],))) == 1],
                minus=[p for _name, band in stages for p in band.plus])))
        # Optional hierarchical children for default mode (emitted only when at
        # least two nonzero children exist, suppressing single-child tautology).
        extra_children: dict[str, list[tuple[str, _Band]]] = {}
        if not verbose:
            tang_sub = [
                ("Gram / Ritz eigensolve", outer("spole.gram_reduction")),
                ("passivity + held checks", outer("spole.passivity_held")),
                ("ordered optical projection", outer("spole.ordered_optical_projection")),
            ]
            tang_sub = [(lbl, b) for lbl, b in tang_sub if float(b) >= 0.005]
            if len(tang_sub) >= 2:
                extra_children["tangential model"] = tang_sub
            sigma_sub = [
                ("Hartree + exchange",
                 outer_prefixed("sigma.hartree") + outer_prefixed("sigma.exchange")),
                ("quadrature rules", outer_prefixed("sigma.rule_plan")),
                ("correlation (tau sweep)", outer_prefixed("sigma.tau_sweep")),
            ]
            sigma_sub = [(lbl, b) for lbl, b in sigma_sub if float(b) >= 0.005]
            if len(sigma_sub) >= 2:
                extra_children["Self-energy"] = sigma_sub
        # The table: each stage row is the sum of its parts, its device column
        # the largest pool high-water and its host column the measured host RSS peak.
        peak_of, host_of, n_ranks, host_run = _peak_reader(rows)
        table, leaves, host_leaves = [], [], []
        for parent, children in _group_stages(stages):
            parts = []
            for name, band in children:
                peak, _setter = peak_of(band)
                hpeak = host_of(band)
                row_depth = 1 if parent else 0
                row = TimingRow(
                    name, float(band), row_depth,
                    float(np.nanmax(peak)) / 1e9 if peak is not None else None,
                    float(np.nanmax(hpeak)) / 1e9 if hpeak is not None else None,
                )
                parts.append(row)
                if row.device_gb is not None:
                    leaves.append(row)
                if row.host_gb is not None:
                    host_leaves.append(row)
                for sub_name, sub_band in extra_children.get(name, ()):
                    sub_peak, _ = peak_of(sub_band)
                    sub_hpeak = host_of(sub_band)
                    parts.append(TimingRow(
                        sub_name, float(sub_band), row_depth + 1,
                        float(np.nanmax(sub_peak)) / 1e9 if sub_peak is not None else None,
                        float(np.nanmax(sub_hpeak)) / 1e9 if sub_hpeak is not None else None,
                    ))
            if parent:
                gbs = [row.device_gb for row in parts
                       if row.depth == 1 and row.device_gb is not None]
                hgbs = [row.host_gb for row in parts
                        if row.depth == 1 and row.host_gb is not None]
                table.append(TimingRow(
                    parent, sum(row.seconds for row in parts if row.depth == 1), 0,
                    max(gbs) if gbs else None,
                    max(hgbs) if hgbs else None,
                ))
            table += parts
        top = max(leaves, key=lambda row: row.device_gb, default=None)
        top_host = max(host_leaves, key=lambda row: row.host_gb, default=None)
        from common.log import get_logger, record
        from lxkit import memory
        if self._verbose():
            log = get_logger(__name__)
            from common.timing import stage_sync
            phases = [(str(r["name"])[len("gw_jax.runtime_stack."):], float(r["inclusive"]))
                      for r in rows if str(r["name"]).startswith("gw_jax.runtime_stack.")]
            notes = []
            if phases:
                notes.append("runtime bring-up (rank 0) = " + " + ".join(
                    f"{p} {s:.2f}" for p, s in phases) + " s")
            notes.append("stage walls: " + ("device-attributed (LORRAX_STAGE_SYNC=1)"
                                            if stage_sync() else "host-attributed"))
            log.debug("timing notes: " + " | ".join(notes), extra=record("timing.notes", notes=notes))
            if any(r["name"].startswith("tau.") for r in rows):
                split = partition("sigma.tau_sweep", ("tau.",), "Sigma tau")
                log.debug("Sigma tau split", extra=record("timing.sigma_tau", rows=[
                    {"label": name, "seconds": float(band)} for name, band in split]))
            log.debug("timing table", extra=record("timing.stages", wall_s=float(wall), rows=[
                {"label": row.label, "depth": row.depth, "seconds": row.seconds,
                 "device_gb": row.device_gb, "host_gb": row.host_gb} for row in table]))
        compile_str = None
        cs = None
        try:
            from common.jax_compile_cache import compile_cache_stats
            cs = compile_cache_stats()
            n_comp = int(cs.get("compiles", 0) or 0)
            n_hits = int(cs.get("hits", 0) or 0)
            t_comp = float(cs.get("compile_secs", 0.0) or 0.0)
            if n_comp > 0 or n_hits > 0:
                compile_str = f"{t_comp:.2f} s ({n_comp} compiled, {n_hits} cached)"
        except Exception:                   # noqa: BLE001
            compile_str = None
            cs = None
        try:
            budget = float((memory.run() or {}).get("budget", 0.0) or 0.0) / 1e9
        except Exception:                   # noqa: BLE001
            budget = 0.0
        from common.gpu_utils import local_ranks_per_node
        rpn_local = local_ranks_per_node()
        if rpn_local is not None and n_ranks is not None and n_ranks > 0:
            rpn_local = min(int(rpn_local), int(n_ranks))
        self.heading("Timing")
        self.emit_lines(timing_lines(
            table, wall=float(wall), compile=compile_str,
            hide_zero=not verbose, append_other=False,
            budget_gb=budget or None,
            device_peak=(top.device_gb, top.label) if top is not None else None,
            host_peak=((float(np.nanmax(host_run)) / 1e9, float(np.nanmin(host_run)) / 1e9)
                       if host_run is not None else None),
            host_peak_stage=(top_host.label if top_host is not None else None),
            ranks_per_node=(rpn_local if (rpn_local and rpn_local > 1) else None),
            n_ranks=n_ranks))
        rt_phase_map = {
            str(r["name"])[len("gw_jax.runtime_stack."):]: float(r["inclusive"])
            for r in rows
            if str(r["name"]).startswith("gw_jax.runtime_stack.")
        }
        if rt_phase_map:
            import textwrap
            from common import report_blocks as _rb
            _ordered_keys = (
                ("import", "jax_import"),
                ("jax_support", "jax_support"),
                ("dist_init", "dist_init"),
                ("native_closure", "native_closure"),
                ("env_dist", "env_and_distributed"),
                ("compile_cache", "compile_cache"),
                ("nccl_warmup", "nccl_warmup"),
                ("mesh_warmup", "mesh_and_warmup"),
                ("ffi_gates", "ffi_gates"),
            )
            _seen_keys: set[str] = set()
            _bp_parts: list[str] = []
            for _lbl, _k in _ordered_keys:
                if _k in rt_phase_map:
                    _seen_keys.add(_k)
                    _bp_parts.append(f"{_lbl}={rt_phase_map[_k]:.2f}s")
            for _k, _v in rt_phase_map.items():
                if _k not in _seen_keys and _v >= 0.005:
                    _bp_parts.append(f"{_k}={_v:.2f}s")
            if _bp_parts:
                _wrapped = textwrap.wrap(
                    ", ".join(_bp_parts),
                    width=int(_rb.WIDTH),
                    initial_indent="  bring-up: ",
                    subsequent_indent="            ",
                    break_long_words=False,
                    break_on_hyphens=False,
                )
                self.emit_lines(_wrapped)
        if self._verbose():
            self._stage_memory(rows, stages, wall=wall)
            taken = memory.routes()
            if taken:
                get_logger(__name__).debug("routes taken", extra=record("memory.routes", routes=taken))
            self.routing_summary()
        if top is not None and budget:
            from common.report_blocks import memory_budget_message
            warning = memory_budget_message(top.device_gb, budget, where=top.label)
            if warning is not None:
                self.warn(warning, indent=2)
        self.memory_model()
        self.runtime_health(
            rows,
            wall=float(wall),
            device_peak_gb=(top.device_gb if top is not None else None),
            budget_gb=(budget if budget else _UNSET),
            host_peak_gb=(
                float(np.nanmax(host_run)) / 1e9
                if (host_run is not None and np.any(np.isfinite(host_run)))
                else _UNSET
            ),
            cache_stats=cs,
        )

    def runtime_health(
        self,
        records=None,
        *,
        wall: float | None = None,
        device_peak_gb=_UNSET,
        budget_gb=_UNSET,
        host_peak_gb=_UNSET,
        cache_stats=_UNSET,
    ) -> None:
        """Compact ``RUNTIME HEALTH`` receipt printed right after ``TIMING``."""
        if self.rank != 0:
            return
        facts = getattr(getattr(self, "runtime", None), "facts", None)
        lines = runtime_health_lines(
            records,
            wall=wall,
            device_peak_gb=device_peak_gb,
            budget_gb=budget_gb,
            host_peak_gb=host_peak_gb,
            runtime_facts=facts if isinstance(facts, Mapping) else None,
            cache_stats=cache_stats,
        )
        self.heading("Runtime health")
        self.emit_lines(lines)

    def files(self, rows) -> None:
        """Emit ``OUTPUT FILES AND INPUTS`` followed by BerkeleyGW-style output descriptions."""
        rows_list = list(rows)
        super().files(rows_list)
        if self.rank != 0:
            return
        desc_lines = gw_output_descriptions_lines(rows_list, directory=self.directory)
        if desc_lines:
            self.heading("Output file descriptions")
            self.emit_lines(desc_lines)

    def _stage_memory(self, rows, stages, *, wall) -> None:
        """Per-stage device/host memory DEBUG receipts (verbose only)."""
        from common import gpu_utils, timing
        from common.log import get_logger, record
        from lxkit import memory
        log = get_logger(__name__)
        paths = [tuple(r.get("path", (r["name"],))) for r in rows]
        selfs = [_rank_peaks(r, "peak_self") for r in rows]
        hosts = [_rank_peaks(r, "host") for r in rows]
        rises = [_rank_peaks(r, "host_rise") for r in rows]
        if not any(np.any(np.isfinite(v)) for v in selfs + hosts):
            return
        row_peak, row_host_peak, n_ranks, _host_run = _peak_reader(rows)
        pad = lambda v: v if len(v) == n_ranks else np.full(n_ranks, np.nan)
        gb = lambda value: (None if value is None or not np.isfinite(value)
                            else round(float(value) / 1e9, 4))

        def row_host(band):
            """Max over ranks of the row's host mark and of the rise it caused (bytes)."""
            mine = [i for i, p in enumerate(paths)
                    if band.owns(p) and np.any(np.isfinite(hosts[i]))]
            if not mine:
                return None, None
            mark = np.nanmax([np.nanmax(hosts[i]) for i in mine])
            rise = np.nanmax(np.nansum([pad(rises[i]) for i in mine], axis=0))
            return mark, rise

        table = []
        for name, band in stages:
            peak, setter = row_peak(band)
            mark, rise = row_host(band)
            hpeak_arr = row_host_peak(band)
            if peak is None and mark is None and hpeak_arr is None:
                continue
            finite = peak is not None and np.any(np.isfinite(peak))
            hfinite = hpeak_arr is not None and np.any(np.isfinite(hpeak_arr))
            table.append({
                "stage": name,
                "peak_max_gb": gb(np.nanmax(peak)) if finite else None,
                "peak_min_gb": gb(np.nanmin(peak)) if finite else None,
                "host_gb": gb(mark), "host_rise_gb": gb(rise),
                "host_peak_gb": gb(np.nanmax(hpeak_arr)) if hfinite else gb(mark),
                "set_by": " > ".join(setter[-2:])})
        log.debug("per-stage memory", extra=record(
            "memory.stages", ranks=n_ranks, rows=table,
            held_on_host_gb={name: gb(nbytes)
                             for name, nbytes in gpu_utils.host_holds().items()},
            # Constructor sub-stages with their own pool high-water
            # (TimingNode.peak): what the reduction, passivity and head prices
            # are calibrated against.
            substages=[line.strip() for line in _substage_peak_lines(paths, rows)]))
        priced = []
        for row in memory.receipts():
            peak = _rank_peaks(row, "measured")
            peak = np.where(peak >= 0, peak, np.nan)
            worst = float(np.nanmax(peak)) if np.any(np.isfinite(peak)) else -1.0
            priced.append({"line": memory.receipt_line(row["stage"], row["price"], worst,
                                                       row["exact"], row["source"]),
                           "count": int(row["count"])})
        if priced:
            log.debug("priced stages", extra=record("memory.priced", stages=priced))
        reads, seconds = timing.instrument_cost()
        log.debug("memory sizing", extra=record(
            "memory.sizing", minimum_to_complete=memory.sizing()["line"],
            findings=list(memory.findings()) if memory.STRICT else []))
        log.debug("memory instrument", extra=record(
            "memory.instrument", source=memory.instrument()["source"] or "none",
            mode="calibrate" if memory.CALIBRATE else "production",
            boundary_reads=int(reads), boundary_seconds=float(seconds),
            wall_fraction=float(seconds / wall) if wall else 0.0))


_GW_OUTPUT_GUIDE: tuple[tuple[str, str], ...] = (
    (
        "eqp1.dat",
        "BerkeleyGW format: diagonal QP energies with linear Z-factor extrapolation, "
        "E_qp = E_DFT + Z * (Sigma(E_DFT) - V_xc). Recommended for band structures "
        "(lorrax bands) and BSE.",
    ),
    (
        "eqp0.dat",
        "BerkeleyGW format: zeroth-order diagonal QP energies evaluated at E_DFT "
        "without Z-renormalization (Z = 1).",
    ),
    (
        "eqp_g0w0.dat",
        "Complex G0W0 diagonal QP energies (Re E_qp, Im Sigma_c) and quasiparticle "
        "lifetimes.",
    ),
    (
        "sigma_diag.dat",
        "Band-diagonal self-energy table: E_DFT, V_xc, Sigma_x, Re/Im Sigma_c(E_DFT), "
        "dSigma_c/dw, Z, eqp0, eqp1 (plus raw unextrapolated columns when band "
        "extrapolation is enabled).",
    ),
    (
        "sigma_mnk.h5",
        "Full off-diagonal self-energy matrices Sigma_mnk and full-matrix H(QP) "
        "eigenvectors/eigenvalues (/qp_rotations) for QSGW and wavefunction rotation "
        "(lorrax rotate-wfn).",
    ),
    (
        "qp_rotations.h5",
        "Full-matrix H(QP) eigenvectors U_mnk and eigenvalues E_qp for QSGW restarts "
        "and wavefunction rotation.",
    ),
    (
        "interactions.h5",
        "ISDF bare Coulomb V_q, static screened W(0), and long-range head/wing "
        "channels for downfolding (lorrax downfold), BSE, and GW restarts.",
    ),
    (
        "zeta.h5",
        "ISDF interpolation vectors zeta_q,mu(G) saved for reuse across GW restarts.",
    ),
    (
        "dipole_qsgw.h5",
        "QP-rotated velocity/dipole matrix elements updated from self-consistent H(QP).",
    ),
    (
        "WFN_qp.h5",
        "Wavefunctions rotated into the quasiparticle eigenbasis U_mnk.",
    ),
)


def gw_output_descriptions_lines(rows, *, directory: str) -> list[str]:
    """BerkeleyGW-style concise descriptions of written GW output files (<= WIDTH cols)."""
    from common.report_blocks import display_path
    written_by_base: dict[str, str] = {}
    for _role, state, path in rows:
        if state != "written" or not path:
            continue
        rel = display_path(str(path), directory)
        base = os.path.basename(str(path))
        if base not in written_by_base:
            written_by_base[base] = rel
    items: list[tuple[str, str]] = []
    for base, desc in _GW_OUTPUT_GUIDE:
        if base in written_by_base:
            items.append((written_by_base[base], desc))
    if not items:
        return []
    key_w = max(20, max(len(k) for k, _ in items) + 2)
    first_col = 2 + key_w
    out: list[str] = []
    for key, desc in items:
        wrapped = wrap_value(desc, first_col=first_col)
        out.append(f"  {key:<{key_w}}{wrapped[0]}")
        out.extend(wrapped[1:])
    return out


__all__ = ["GWProductionReport", "gw_output_descriptions_lines", "runtime_health_lines"]
