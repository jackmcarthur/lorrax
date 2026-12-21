"""Rank-zero scientific report for Hamiltonian interpolation (``bandstructure.htransform``).

Matches LORRAX's 92-column QE/Abinit-style production report standard:
header, RESOURCES, INPUT FLAGS, METHOD, NUMERICAL PARAMETERS, ELECTRONIC
STRUCTURE (WFN.h5), SYMMETRY, K POINTS, BAND WINDOWS, AUXILIARY INPUT FILES,
three ``[i/3]`` stages with ``[HH:MM:SS]`` milestone/file-write cards and
framed progress bars, RESULTS, optional BAND CHARACTER AND MOMENTS, grouped
TIMING with device peaks and JAX compile stats, WARNINGS, OUTPUT FILES AND
INPUTS, and the closing status banner.
"""

from __future__ import annotations

import os
import re

import numpy as np

from common.log import get_logger, record
from common.preprocessing_output import results_lines
from common.production_report import (
    ProductionReport,
    emit_file_written,
    emit_milestone,
)
from common.report_blocks import (
    LABEL,
    ParameterRow,
    dimensionality_text,
    fmt_count,
    galerkin_overlap_text,
    kv_lines,
    table_lines,
    wrap_value,
)
from common.scientific_output import (
    FLOAT_DIGITS,
    clean_rounded,
    htransform_quality_lines,
    policy,
    spectral_compression_lines,
)
from common.units import RYD_TO_EV

log = get_logger(__name__)

#: Bands the RESULTS band table lists in full; a wider window lists four
#: valence and four conduction bands around the VBM.
BAND_ROWS_MAX = 16
BAND_ROWS_EDGE = 4

_DECK_SECTION = "cohsex"
_DECK_KEY = re.compile(r"^\s*([A-Za-z_][\w.\-]*)\s*=\s*(.*?)\s*$")
_DECK_HEAD = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]")


def band_slice(lo: int, hi: int) -> str:
    """A zero-based half-open band interval in 1-based slice notation: ``[1:16]``."""
    return f"[{int(lo) + 1}:{int(hi)}]"


def _clean_zero(value: float, digits: int = 4) -> float:
    """Normalize negative zero ``-0.0000`` at the displayed decimal precision."""
    v = float(value)
    return 0.0 if abs(v) < 0.5 * (10.0 ** (-digits)) else v


def _deck_flags_from_file(path: str) -> list[tuple[str, str]]:
    """Every ``key = value`` set in the deck's bandstructure/GW section, in order."""
    from common.deck_toml import deck_display_rows, is_toml_deck
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            text = stream.read()
    except OSError:
        return []
    if is_toml_deck(str(path), text):
        try:
            return deck_display_rows(str(path), sections=("system", "bands", "gw", "expert"))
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


def htransform_deck_flags(input_file: str, *, args=None) -> list[tuple[str, str]]:
    """Deck keys echoed in INPUT FLAGS, plus any explicit CLI overrides."""
    rows = _deck_flags_from_file(input_file) if input_file else []
    if args is None:
        return rows
    cli_overrides: list[tuple[str, str]] = []
    if getattr(args, "wfn_file", None):
        cli_overrides.append(("cli: --wfn-file", str(args.wfn_file)))
    if getattr(args, "qp_rotations", None):
        cli_overrides.append(("cli: --qp-rotations", str(args.qp_rotations)))
    if getattr(args, "eqp_file", None):
        cli_overrides.append(("cli: --eqp-file", str(args.eqp_file)))
    guard = getattr(args, "guard_bands", None)
    if guard is not None and int(guard) != 4:
        cli_overrides.append(("cli: --guard-bands", str(int(guard))))
    if getattr(args, "a_band", None) is not None:
        cli_overrides.append(("cli: --a-band", str(int(args.a_band))))
    colors = getattr(args, "color", None) or []
    if colors:
        cli_overrides.append(("cli: --color", ", ".join(str(c) for c in colors)))
    if getattr(args, "velocity", None):
        cli_overrides.append(("cli: --velocity", str(args.velocity)))
    mg = getattr(args, "moments_grid", None)
    if mg:
        cli_overrides.append(("cli: --moments-grid", " x ".join(str(int(v)) for v in mg)))
    out_f = getattr(args, "output_file", None)
    if out_f and str(out_f) != "bandstructure.dat":
        cli_overrides.append(("cli: --output-file", str(out_f)))
    return rows + cli_overrides


def clean_energy_source_text(*, wfn_path: str, qp_rotations: str | None = None,
                             eqp_file: str | None = None) -> str:
    """Plain, terse energy-source label for METHOD and analysis tables."""
    if qp_rotations:
        return f"QP-rotated ({os.path.basename(str(qp_rotations))})"
    if eqp_file:
        return f"QP ({os.path.basename(str(eqp_file))}, diagonal)"
    base = os.path.basename(str(wfn_path or "WFN.h5"))
    if "qp" in base.lower():
        return f"QP ({base})"
    return "DFT"


def _kpath_label_string(kpath_data) -> str:
    """Format a k-point path as ``G-M-K-G (49 k-points)`` (never saying 'nodes')."""
    if kpath_data is None or kpath_data[0] is None:
        return "none (grid / moments route only)"
    n_pts = int(np.asarray(kpath_data[0]).shape[0])
    labels = [str(lbl).strip() for lbl in (kpath_data[3] or ()) if str(lbl).strip()]
    if labels:
        return f"{'-'.join(labels)} ({n_pts} k-points)"
    return f"{n_pts} k-points (crystal_b)"


def htransform_method_rows(*, params, args, energy_source: str,
                           kpath_data=None, fine_enabled: bool = False) -> list[tuple[str, str]]:
    """The METHOD block: crisp statement of what calculation is running."""
    has_path = kpath_data is not None and kpath_data[0] is not None
    kind = "band interpolation" if has_path else "fine-grid interpolation"
    esrc = str(energy_source or "DFT").strip()
    if esrc.lower().startswith("dft"):
        prefix = "DFT"
    elif esrc.lower().startswith("qp"):
        prefix = esrc
    else:
        prefix = "DFT"
    rows: list[tuple[str, str]] = [
        ("calculation", f"{prefix} {kind}, H-transform (Wu et al., 2025)"),
    ]
    if has_path or not fine_enabled:
        rows.append(("k-point path", _kpath_label_string(kpath_data)))
    if fine_enabled:
        raw_grid = str(params.get("kgrid_fine", "") or "").strip()
        grid_s = " x ".join(raw_grid.replace(",", " ").split()) if raw_grid else "unset"
        raw_shift = str(params.get("kgrid_fine_shift", "") or "").strip()
        shift_s = raw_shift if raw_shift else "unshifted"
        rows.append(("fine k-grid", f"{grid_s} ({shift_s})"))
    colors = list(getattr(args, "color", None) or ()) if args is not None else []
    vel = getattr(args, "velocity", None) if args is not None else None
    mg = getattr(args, "moments_grid", None) if args is not None else None
    if colors or vel or mg:
        parts = []
        if colors:
            parts.append("color: " + ", ".join(str(c) for c in colors))
        if vel:
            parts.append(f"velocity: {os.path.basename(str(vel))}")
        if mg:
            parts.append("moments grid: " + " x ".join(str(int(v)) for v in mg))
        rows.append(("band operators", "; ".join(parts)))
    return rows


_HT_VERBOSE_ONLY_PARAM_NAMES = frozenset({
    "guard_bands",
    "f-transform",
    "subspace eigh",
    "Newton inv tol",
    "Galerkin rcond",
})


def _htransform_eqp_row(*, params, args, energy_source: str | None) -> ParameterRow:
    """Resolved QP energy source row for ``htransform_parameter_rows``."""
    tb_eqp = (params.get("_toml_bands") or {}).get("eqp_corrections") if isinstance(params, dict) else None
    is_auto = (tb_eqp is True or (isinstance(tb_eqp, str) and tb_eqp.strip().lower() == "auto"))
    qp_rot = getattr(args, "qp_rotations", None) if args is not None else None
    eqp_f = getattr(args, "eqp_file", None) if args is not None else None
    if qp_rot:
        base = os.path.basename(str(qp_rot))
        suffix = " (auto)" if is_auto else ""
        val = (
            f"{base} /qp_rotations{suffix}" if "sigma" in base.lower()
            else f"{base} (QP-rotated{', auto' if is_auto else ''})"
        )
        src = "auto" if is_auto else ("deck" if tb_eqp else "CLI")
        return ParameterRow("eqp_corrections", val, src)
    if eqp_f:
        base = os.path.basename(str(eqp_f))
        val = f"{base} (auto)" if is_auto else base
        src = "auto" if is_auto else ("deck" if tb_eqp else "CLI")
        return ParameterRow("eqp_corrections", val, src)
    esrc = str(energy_source or "").strip()
    if esrc and not esrc.lower().startswith("dft"):
        return ParameterRow("eqp_corrections", esrc, "CLI")
    return ParameterRow("eqp_corrections", "DFT (unshifted)", "default")


def htransform_parameter_rows(
    *,
    params,
    args,
    compact: bool = False,
    kpath_data=None,
    fine_enabled: bool = False,
    energy_source: str | None = None,
    n_return_bands: int | None = None,
) -> list[ParameterRow]:
    """Compact 3-column PARAMETERS table ordered from most important to least.

    When ``compact=True`` (default non-verbose ``htransform.out``), untouched
    internal defaults (``guard_bands``, ``f-transform``, ``subspace eigh``,
    ``Newton inv tol``, ``Galerkin rcond``) stay behind ``verbose=True`` while
    key physics rows (``kpath``/``kgrid_fine``, ``bands``, ``eqp_corrections``)
    and any user overrides remain upfront.
    """
    rows: list[ParameterRow] = []
    p = params if isinstance(params, dict) else {}
    has_path = kpath_data is not None and kpath_data[0] is not None
    if has_path:
        rows.append(ParameterRow("kpath", _kpath_label_string(kpath_data), "deck"))
    raw_grid = str(p.get("kgrid_fine", "") or "").strip()
    if fine_enabled or raw_grid:
        grid_s = " x ".join(raw_grid.replace(",", " ").split()) if raw_grid else "unset"
        raw_shift = str(p.get("kgrid_fine_shift", "") or "").strip()
        if raw_shift:
            grid_s += f" (shift {raw_shift})"
        rows.append(ParameterRow("kgrid_fine", grid_s, "deck"))
    nv_raw = p.get("nval")
    nc_raw = p.get("ncond")
    if nv_raw is not None and nc_raw is not None:
        nv, nc = int(nv_raw), int(nc_raw)
        if n_return_bands is not None and int(n_return_bands) != nv + nc:
            b_val = f"{int(n_return_bands)} ({nv}v x {nc}c)"
        else:
            b_val = f"{nv}v x {nc}c"
        rows.append(ParameterRow("bands", b_val, "deck"))
    elif n_return_bands is not None:
        rows.append(ParameterRow("bands", str(int(n_return_bands)), "deck"))
    rows.append(_htransform_eqp_row(params=p, args=args, energy_source=energy_source))
    guard = int(getattr(args, "guard_bands", 4)) if args is not None else 4
    rows.append(ParameterRow("guard_bands", str(guard), "CLI" if guard != 4 else "default"))
    a_band = getattr(args, "a_band", None) if args is not None else None
    a_ref = f"band {int(a_band) + 1}" if a_band is not None else "top fitted band"
    rows.append(ParameterRow(
        "f-transform", f"n = 3.00, a = 4 x BW({a_ref})",
        "CLI" if a_band is not None else "default",
    ))
    occ_w = p.get("occ_smearing_width_ry")
    if occ_w is not None:
        rows.append(ParameterRow(
            "smearing (FD)", f"{float(occ_w) * RYD_TO_EV:.4f} eV ({float(occ_w):.5f} Ry)", "deck",
        ))
    rows.append(ParameterRow("subspace eigh", "block subspace iteration (pad 32 bands)", "default"))
    rows.append(ParameterRow("Newton inv tol", "1.0e-12 Ry", "default"))
    if "htransform_qr_eps" in p:
        qr_val = float(p.get("htransform_qr_eps", 1.0e-3) or 1.0e-3)
        named = p.get("_deck_named_keys")
        if named is not None:
            qr_src = "deck" if "htransform_qr_eps" in named else "default"
        else:
            qr_src = "deck" if abs(qr_val - 1.0e-3) > 1e-12 else "default"
        rows.append(ParameterRow("Galerkin rcond", f"{qr_val:.1e}", qr_src))
    if compact:
        rows = [
            r for r in rows
            if str(r.source).lower() != "default" or r.name not in _HT_VERBOSE_ONLY_PARAM_NAMES
        ]
    return rows


def htransform_numerical_rows(*, params, args) -> list[tuple[str, str]]:
    """Backward-compatible 2-tuple view of :func:`htransform_parameter_rows`."""
    return [(r.name, r.value) for r in htransform_parameter_rows(
        params=params, args=args,
    )]


def htransform_wavefunction_lines(*, wfn, sym, sys_dim=None,
                                  material_class: str | None = None) -> list[str]:
    """ELECTRONIC STRUCTURE (WFN.h5): single-source format consistent with GW."""
    grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    shift = tuple(float(v) for v in np.asarray(
        getattr(wfn, "kgrid_shift", getattr(wfn, "shift", (0.0, 0.0, 0.0)))).reshape(-1)[:3])
    shift_s = ("unshifted" if all(abs(s) < 1e-9 for s in shift)
               else f"shifted ({shift[0]:.2f}, {shift[1]:.2f}, {shift[2]:.2f})")
    n_full, n_ibz = int(sym.nk_tot), int(sym.nk_red)
    energies = np.asarray(wfn.energies, dtype=np.float64)
    n_bands = int(energies.shape[-1]) if energies.ndim >= 1 else 0
    nspinor = int(getattr(wfn, "nspinor", 1) or 1)
    nspin = int(getattr(wfn, "nspin", 1) or 1)
    spinor_s = ("non-collinear two-component" if nspinor == 2
                else "collinear spin-polarized" if nspin == 2
                else "spin-unpolarized (scalar)")
    trs_allowed = bool(getattr(sym, "trs_allowed", True))
    magnetic_s = "yes" if (not trs_allowed or nspin == 2) else "no"
    fft = tuple(int(v) for v in np.asarray(wfn.fft_grid).reshape(-1)[:3])
    ngkmax = int(getattr(wfn, "ngkmax", 0) or 0)
    fft_s = f"{fft[0]} x {fft[1]} x {fft[2]}" + (f" (ngkmax = {ngkmax})" if ngkmax else "")
    nelec = int(round(float(getattr(wfn, "num_electrons", getattr(wfn, "nelec", 0)) or 0)))

    rows: list[tuple[str, str]] = []
    dim_s = dimensionality_text(sys_dim)
    if dim_s:
        rows.append(("dimensionality", dim_s))
    rows.extend([
        ("k-grid", f"{grid[0]}x{grid[1]}x{grid[2]} {shift_s} ({n_full} full BZ, {n_ibz} IBZ)"),
        ("bands", str(n_bands)),
        ("spin", spinor_s),
        ("magnetic", magnetic_s),
        ("FFT grid", fft_s),
        ("electrons", fmt_count(nelec)),
    ])
    occ_bands = int(getattr(wfn, "nelec", 0) or 0)
    is_metal = (material_class == "metal")
    if is_metal:
        rows.append(("electronic", "metal"))
    elif energies.ndim >= 2 and 0 < occ_bands < n_bands:
        vbm = float(np.max(energies[..., occ_bands - 1]))
        cbm = float(np.min(energies[..., occ_bands]))
        gap_ev = (cbm - vbm) * RYD_TO_EV
        rows.append(("electronic", f"insulator, DFT gap {gap_ev:.3f} eV"))
    return kv_lines(rows)


def htransform_band_window_lines(*, wfn, params, n_return_bands: int,
                                 guard_bands: int, fine_enabled: bool = False,
                                 material_class: str | None = None,
                                 metal_efermi_ry: float | None = None) -> list[str]:
    """BANDS: crisp table showing only interpolated and guard bands (plus fine-k if active)."""
    energies = np.asarray(wfn.energies, dtype=np.float64) * RYD_TO_EV
    occ_bands = int(getattr(wfn, "nelec", 0) or 0)
    nval = int(params["nval"])
    b0 = max(0, occ_bands - nval)
    n_keep = int(n_return_bands)
    n_guard = max(0, int(guard_bands))
    n_fit = n_keep + n_guard
    is_metal = (material_class == "metal")

    if is_metal:
        ef_ry = (float(metal_efermi_ry) if metal_efermi_ry is not None
                 else float(getattr(wfn, "efermi", 0.0) or 0.0))
        ref_ev = ef_ry * RYD_TO_EV
        ref_label = "E_F"
    elif energies.ndim >= 2 and 0 < occ_bands <= energies.shape[-1]:
        ref_ev = float(np.max(energies[..., occ_bands - 1]))
        ref_label = "VBM"
    else:
        ref_ev = 0.0
        ref_label = "0"

    def _span(lo: int, hi: int) -> str:
        if energies.ndim < 2 or hi <= lo or hi > energies.shape[-1]:
            return "-"
        sub = energies[..., lo:hi] - ref_ev
        return f"{float(np.min(sub)):+7.2f} .. {float(np.max(sub)):+6.2f}"

    table_rows = [
        ("interpolated", band_slice(b0, b0 + n_keep), _span(b0, b0 + n_keep)),
    ]
    if n_guard > 0:
        table_rows.append(("guard bands", band_slice(b0 + n_keep, b0 + n_fit),
                           _span(b0 + n_keep, b0 + n_fit)))
    if fine_enabled:
        def _cnt(k, d):
            raw = str(params.get(k, "") or "").strip()
            return int(raw) if raw else int(d)
        nv_fi = _cnt("number_val_bands_fine", nval)
        nc_fi = _cnt("number_cond_bands_fine", params["ncond"])
        fi_lo, fi_hi = occ_bands - nv_fi, occ_bands + nc_fi
        table_rows.append(("fine-k output", band_slice(fi_lo, fi_hi), _span(fi_lo, fi_hi)))

    return table_lines(
        ("role", "bands", f"energy (eV, rel. {ref_label})"),
        table_rows,
        widths=(16, 14, 24),
        align="lll",
    )


# ── pure blocks (public API preserved) ───────────────────────────────────────
def centroid_orbit_text(verdict) -> str:
    """The ``centroid orbit`` row from a centroid closure verdict."""
    n_ops, n_bad = int(verdict.n_sym), int(verdict.n_violating)
    sites = int(verdict.n_centroids)
    if bool(verdict.closed):
        return f"closed: {n_ops - n_bad}/{n_ops} operations map the {sites} sites onto themselves"
    return (f"NOT closed: {n_bad}/{n_ops} operations move the {sites}-site set; "
            f"worst residual {float(verdict.worst_residual):.1e} at "
            f"S{int(verdict.worst_op) + 1:02d}")


def path_text(kpath, node_indices, node_labels) -> str:
    """The k path as a multi-line summary: ``G-M-K-G (49 k-points)``, then high-symmetry points."""
    if kpath is None:
        return "none; no K_POINTS {crystal_b} path was supplied"
    points = clean_rounded(kpath, digits=FLOAT_DIGITS)
    labels = [str(lbl).strip() for lbl in (node_labels or ()) if str(lbl).strip()]
    head = (f"{'-'.join(labels)} ({int(points.shape[0])} k-points)"
            if labels else f"{int(points.shape[0])} k-points")
    lines = [head]
    for number, (idx, label) in enumerate(zip(node_indices, node_labels), start=1):
        point = points[int(idx)]
        lines.append(f"P{number:02d}  {label or '-':>3}  k = ({point[0]: .5f} "
                     f"{point[1]: .5f} {point[2]: .5f})  idx {int(idx) + 1}")
    return "\n".join(lines)


def guard_rows(energies_ry, *, start: int, keep: int, fit: int,
               energy_ref_ev: float | None = None) -> list[tuple[str, str]]:
    """The guard-band row: range (rel. VBM/E_F when ``energy_ref_ev`` is given)
    and vertical separation from the top returned band."""
    energies = np.asarray(energies_ry, dtype=np.float64)
    if not (fit > keep and energies.ndim == 2 and energies.shape[0] >= fit):
        return []
    ref = float(energy_ref_ev) if (energy_ref_ev is not None and np.isfinite(float(energy_ref_ev))) else 0.0
    guard_ev = energies[keep:fit] * RYD_TO_EV - ref
    requested_top, fitted_top = energies[keep - 1], energies[fit - 1]
    overlap_ev = (float(np.min(fitted_top)) - float(np.max(requested_top))) * RYD_TO_EV
    vertical_ev = float(np.min(fitted_top - requested_top)) * RYD_TO_EV
    lo_s = f"{float(np.min(guard_ev)):+.2f}" if energy_ref_ev is not None else f"{float(np.min(guard_ev)):.2f}"
    hi_s = f"{float(np.max(guard_ev)):+.2f}" if energy_ref_ev is not None else f"{float(np.max(guard_ev)):.2f}"
    extra = f"; overlap {-overlap_ev:.2f} eV" if overlap_ev < 0.0 else ""
    return [("guard bands",
             f"{band_slice(start + keep, start + fit)}: {lo_s} .. {hi_s} eV "
             f"(>= {vertical_ev:.2f} eV above band {start + keep}{extra})")]


def _zero_text(zero: str) -> str:
    """``VBM`` or ``E_F (DFT)``: the zero of the path energies."""
    return "VBM" if zero == "VBM" else str(zero)


def band_table_lines(energies_ev, *, band_start: int, n_val: int,
                     max_rows: int = BAND_ROWS_MAX,
                     edge: int = BAND_ROWS_EDGE, zero: str = "VBM") -> list[str]:
    """Each returned band's range on the path, eV relative to ``zero``."""
    energies = np.atleast_2d(np.asarray(energies_ev, dtype=np.float64))
    nb = energies.shape[1]
    rows = list(range(nb))
    if nb > max_rows:
        vbm = int(n_val) - 1
        rows = [b for b in rows if vbm - edge < b <= vbm + edge]
    lines = [
        f"  {'band':>6}{'min (eV)':>12}{'max (eV)':>12}{'width (eV)':>12}"
        f"   (on k-path, rel. {_zero_text(zero)})",
        f"  {'----':>6}{'--------':>12}{'--------':>12}{'----------':>12}",
    ]
    for b in rows:
        lo = _clean_zero(float(np.min(energies[:, b])), 4)
        hi = _clean_zero(float(np.max(energies[:, b])), 4)
        wid = _clean_zero(float(np.max(energies[:, b]) - np.min(energies[:, b])), 4)
        tag = ("" if zero != "VBM" else "  VBM" if b == int(n_val) - 1
               else "  CBM" if b == int(n_val) else "")
        lines.append(f"  {band_start + b + 1:>6}{lo:>+12.4f}{hi:>+12.4f}{wid:>12.4f}{tag}")
    if len(rows) < nb:
        lines.append(f"  ({edge} bands on each side of VBM shown; all {nb} bands are in the output file)")
    return lines


def htransform_results_lines(*, energies_ev, band_start: int, n_val: int,
                             n_keep: int, n_fit: int, on_grid=None,
                             guard: list[tuple[str, str]] = (),
                             energy_source: str, written: str,
                             zero: str = "VBM",
                             energy_ref_ev: float | None = None) -> list[str]:
    """The htransform RESULTS block (<= 92 cols)."""
    energies = np.asarray(energies_ev, dtype=np.float64)
    rows: list[tuple[str, str]] = []
    if zero == "VBM" and energies.ndim == 2 and 0 < int(n_val) < energies.shape[1]:
        v_col = energies[:, int(n_val) - 1]
        c_col = energies[:, int(n_val)]
        vbm_idx = int(np.argmax(v_col))
        cbm_idx = int(np.argmin(c_col))
        gap = float(c_col[cbm_idx] - v_col[vbm_idx])
        direct_gap = float(np.min(c_col - v_col))
        if vbm_idx == cbm_idx or abs(direct_gap - gap) < 1e-4:
            rows.append(("path band gap", f"{gap:.4f} eV (direct on path)"))
        else:
            rows.append(("path band gap",
                         f"{gap:.4f} eV (indirect on path; direct {direct_gap:.4f} eV)"))
    if energy_ref_ev is not None and np.isfinite(float(energy_ref_ev)):
        rows.append(("energy zero", f"{_zero_text(zero)} = {float(energy_ref_ev):.4f} eV (subtracted in output)"))
    if on_grid is not None and int(on_grid[0]) > 0:
        n_on = int(on_grid[0])
        max_mev = float(on_grid[1]) * 1e3
        rms_mev = float(on_grid[2]) * 1e3
        worst_b = on_grid[3] if len(on_grid) > 3 else None
        top_max_mev = (float(on_grid[4]) * 1e3
                       if (len(on_grid) > 4 and on_grid[4] is not None) else None)
        top_rms_mev = (float(on_grid[5]) * 1e3
                       if (len(on_grid) > 5 and on_grid[5] is not None) else None)
        band_tag = f" (band {int(worst_b)})" if worst_b is not None else ""
        if top_max_mev is not None and top_rms_mev is not None:
            top_lo = max(band_start + 1, band_start + n_keep - 3)
            top_hi = band_start + n_keep
            if worst_b is not None and top_lo <= int(worst_b) <= top_hi:
                rows.append((
                    "on-grid error",
                    f"RMS {rms_mev:.4f} meV ({n_on} coarse k); "
                    f"top [{top_lo}:{top_hi}]: max {top_max_mev:.4f}, RMS {top_rms_mev:.4f} meV",
                ))
            else:
                rows.append((
                    "on-grid error",
                    f"RMS {rms_mev:.4f}, max {max_mev:.4f} meV{band_tag}; "
                    f"top [{top_lo}:{top_hi}]: max {top_max_mev:.4f} meV ({n_on} coarse k)",
                ))
        else:
            rows.append((
                "on-grid error",
                f"max |dE| {max_mev:.4f} meV{band_tag}, RMS {rms_mev:.4f} meV ({n_on} coarse k)",
            ))
    else:
        rows.append(("on-grid error", "no path point lies on the coarse grid"))
    rows.append(("bands",
                 f"{band_slice(band_start, band_start + n_keep)} returned, "
                 f"{band_slice(band_start, band_start + n_fit)} fitted "
                 f"({int(n_fit) - int(n_keep)} guard)"))
    rows += list(guard)
    table = (band_table_lines(energies, band_start=band_start, n_val=n_val, zero=zero)
             if energies.size else [])
    return results_lines(rows, table=table)


def record_receipts(key: str, *, rank=None, quality=None) -> None:
    """The full Galerkin and locality receipts, for verbose/DEBUG logging."""
    if rank is not None:
        log.debug("htransform spectral compression", extra=record(
            f"{key}.spectral_compression", lines=spectral_compression_lines(rank)))
    if quality is not None:
        log.debug("htransform interpolation quality", extra=record(
            f"{key}.quality", lines=htransform_quality_lines(quality)))


def _galerkin_card_details(*, centroid_file: str, centroids, n_rmu: int,
                           rank_record, verbose: bool = False) -> list[tuple[str, str]]:
    """Procedure -> output detail rows for the Stage 1 Galerkin basis card."""
    details: list[tuple[str, str]] = []
    closure = getattr(centroids, "closure", None) if centroids is not None else None
    if closure is not None and (verbose or not bool(closure.closed)):
        details.append(("centroid orbit", centroid_orbit_text(closure)))
    if rank_record.get("method") == "kmeans_nodes":
        n_nodes, n_cent = int(rank_record["nodes"]), int(rank_record["centroids"])
        n_orb = int(rank_record["orbits"])
        zero_w = int(rank_record.get("zero_weight_nodes", 0) or 0)
        drop_txt = f", {zero_w} zero-weight dropped" if zero_w else ""
        if n_nodes == n_cent and not zero_w:
            sel_txt = f"all {n_nodes} orbit-closed interpolation points ({n_orb} orbits)"
        elif n_nodes + zero_w == n_cent:
            sel_txt = (f"all {n_cent} orbit-closed interpolation points -> "
                       f"{n_nodes} kept ({n_orb} orbits{drop_txt})")
        else:
            sel_txt = (f"orbit-closed density-weighted k-means -> "
                       f"{n_nodes} points ({n_orb} orbits{drop_txt}; "
                       f"from {n_cent} interpolation points)")
        details.append(("point selection", sel_txt))
        details.append((
            "Galerkin basis",
            f"NNLS weights + Loewdin orthonormalization -> "
            f"rank {int(rank_record['retained_rank'])} "
            f"({int(rank_record['stacked_states'])} states fitted)",
        ))
        details.append((
            "basis fit",
            galerkin_overlap_text(float(rank_record["metric_eps"])),
        ))
    else:
        metrics = rank_record["compression"]
        details.append((
            "Galerkin basis",
            f"SVD compression -> rank {int(rank_record['retained_rank'])} of "
            f"{int(rank_record['numerical_rank'])} "
            f"(retained weight {100.0 * float(metrics.retained_frobenius_weight):.2f}%)",
        ))
    return details


# ── the report ───────────────────────────────────────────────────────────────
class HTransformProductionReport(ProductionReport):
    """One human-readable htransform stream, written only by process zero."""

    driver = "htransform"
    purpose = "Hamiltonian interpolation"

    def begin(self, *, input_file: str, output_file: str,
              energy_source: str) -> None:
        """The shared header banner (energy source lives in METHOD)."""
        super().begin(input_file=input_file)

    def intro(self, *, input_file: str, args, params, wfn, sym, wfn_path: str,
              energy_source: str, n_return_bands: int, guard_bands: int,
              kpath_data=None, fine_enabled: bool = False,
              centroid_path: str = "", qp_rotations_path: str | None = None,
              eqp_path: str | None = None, velocity_path: str | None = None,
              basis_cache_path: str | None = None,
              material_class: str | None = None,
              metal_efermi_ry: float | None = None,
              strict_inputs: bool = False) -> None:
        """Emit concise intro narrative: METHOD, compact PARAMETERS (full INPUT
        FLAGS & internal defaults in verbose), INPUT FILES, WAVEFUNCTIONS,
        MEMORY PLAN, SYMMETRY, and concise BANDS (interpolated + guard only)."""
        from common.memory_plan import build_htransform_memory_plan, device_memory_limits

        verbose = self._verbose()
        if verbose:
            self.flags(htransform_deck_flags(input_file, args=args))
        self.heading("Method")
        for label, value in htransform_method_rows(
            params=params, args=args, energy_source=energy_source,
            kpath_data=kpath_data, fine_enabled=fine_enabled,
        ):
            wrapped = wrap_value(value, first_col=LABEL + 2)
            self.emit_lines(kv_lines([(label, wrapped[0])]) + wrapped[1:])
        self.parameters(htransform_parameter_rows(
            params=params, args=args, compact=not verbose,
            kpath_data=kpath_data, fine_enabled=fine_enabled,
            energy_source=energy_source, n_return_bands=n_return_bands,
        ))
        self._coarse_grid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
        from common.input_preflight import InputFileSpec, validate_input_files
        _grid = self._coarse_grid
        _nb = int(np.asarray(wfn.energies).shape[-1])
        _occ = int(getattr(wfn, "nelec", 0) or 0)
        _b_top = max(0, _occ - int(params["nval"])) + int(n_return_bands)
        _specs: list[InputFileSpec] = [
            InputFileSpec("input deck", input_file, kind="deck", required=strict_inputs),
            InputFileSpec("wavefunctions", str(wfn_path), kind="wfn", required=strict_inputs,
                          note=f"{_grid[0]}x{_grid[1]}x{_grid[2]} ({int(sym.nk_red)} IBZ), {_nb} bands"),
        ]
        if centroid_path:
            _specs.append(InputFileSpec("interpolation points", str(centroid_path), kind="centroids", required=strict_inputs))
        if basis_cache_path:
            is_rank0 = (getattr(self, "rank", 0) == 0)
            _specs.append(InputFileSpec(
                "Galerkin basis cache", str(basis_cache_path), kind="galerkin_cache",
                required=False,
                note=("cached" if (is_rank0 and os.path.exists(basis_cache_path)) else "not cached (will fit)"),
            ))
        if qp_rotations_path:
            _specs.append(InputFileSpec("QP rotations", str(qp_rotations_path), kind="qp_rotations",
                                        required=True, min_bands=_b_top))
        if eqp_path:
            _specs.append(InputFileSpec("QP energies", str(eqp_path), kind="eqp",
                                        required=True, expected_nk=int(sym.nk_tot)))
        if velocity_path:
            _specs.append(InputFileSpec("velocity operator", str(velocity_path), kind="dipole",
                                        required=True, min_bands=_b_top,
                                        expected_nk=int(sym.nk_tot),
                                        expected_nspinor=int(getattr(wfn, "nspinor", 1) or 1)))
        self.input_files_card(validate_input_files(
            _specs, strict=bool(strict_inputs), collective=bool(strict_inputs),
            stage="htransform.input_preflight",
        ))
        self.heading("Wavefunctions", f"({os.path.basename(str(wfn_path))})")
        self.emit_lines(htransform_wavefunction_lines(
            wfn=wfn, sym=sym, sys_dim=params.get("sys_dim"),
            material_class=material_class))
        # Honor deck memory_per_device_gb (collective across all ranks) and emit MEMORY PLAN.
        deck_mem_gb = float(params.get("memory_per_device_gb") or 0.0)
        from common.gpu_utils import resolve_device_budget_gb
        resolve_device_budget_gb(deck_mem_gb)
        budget_b, limit_b, total_b, backend, mesh_shape = device_memory_limits(self.runtime)
        nb_fit = int(n_return_bands) + max(0, int(guard_bands))
        from bandstructure.fh_interp import estimate_htransform_node_count
        _b_start = max(0, int(getattr(wfn, "nelec", 0) or 0) - int(params.get("nval", 0) or 0))
        _in_dir = os.path.dirname(os.path.abspath(str(input_file))) if input_file else ""
        n_nodes_est, _ = estimate_htransform_node_count(
            wfn,
            nb_fit,
            band_start=_b_start,
            centroid_path=str(centroid_path or ""),
            input_dir=_in_dir,
            params=params,
            mesh_xy=getattr(self.runtime, "mesh", None),
        )
        fft_g = tuple(int(v) for v in np.asarray(wfn.fft_grid).reshape(-1)[:3])
        nk_t = (int(np.asarray(kpath_data[0]).shape[0])
                if (kpath_data is not None and kpath_data[0] is not None) else 0)
        _kg_fi = None
        if fine_enabled and params.get("kgrid_fine"):
            try:
                _kg_fi = tuple(int(v) for v in str(params["kgrid_fine"]).replace(",", " ").split()[:3])
                if len(_kg_fi) != 3:
                    _kg_fi = None
            except ValueError:
                _kg_fi = None
        plan = build_htransform_memory_plan(
            nk_coarse=int(sym.nk_tot), nb_fit=nb_fit,
            nspinor=int(getattr(wfn, "nspinor", 1) or 1),
            n_nodes=n_nodes_est, nk_target=max(1, nk_t),
            fft_points=fft_g[0] * fft_g[1] * fft_g[2],
            n_mu_out=n_nodes_est if fine_enabled else 0,
            mesh_shape=mesh_shape, budget_bytes=budget_b,
            limit_bytes=limit_b, total_bytes=total_b,
            backend=backend,
            kgrid_coarse=self._coarse_grid,
            kgrid_fine=_kg_fi,
            q_chunk=int(params.get("wfn_fi_q_chunk") or 0),
            nk_ibz=int(sym.nk_red),
            use_active_projector=bool(qp_rotations_path is not None and guard_bands > 0),
        )
        self.memory_plan(plan)
        self.sampling(wfn=wfn, sym=sym, show_grid_header=False, show_kpoints=False)
        self.heading("Bands")
        self.emit_lines(htransform_band_window_lines(
            wfn=wfn, params=params, n_return_bands=n_return_bands,
            guard_bands=guard_bands, fine_enabled=fine_enabled,
            material_class=material_class,
            metal_efermi_ry=metal_efermi_ry))

    def environment(self, *, params, wfn, fine_plan,
                    fine_enabled: bool) -> None:
        """Reader, Galerkin policy and fine-k plan: verbose/DEBUG record only."""
        lines = [
            "Galerkin basis: orbit-closed points (L^2 phase-space prior + "
            "Layer-2 metric expansion); quadrature metric + Loewdin; zero-weight dropped"]
        if fine_enabled and fine_plan is not None:
            from distrib_la import EIGH_BACKENDS
            fine_text = policy(
                fine_plan.requested,
                EIGH_BACKENDS)
            if str(fine_plan.requested) != str(fine_plan.backend):
                fine_text += f" -> {fine_plan.backend}"
            from bandstructure.fh_interp import TOP_BLOCK_PAD
            lines.append(f"Fine-k eigensolve: top block (fitted bands + "
                         f"{TOP_BLOCK_PAD}) by subspace iteration; operand layout "
                         + fine_text)
            batch_text = policy(
                fine_plan.requested_batched_route,
                ("auto", "batch_reshard"))
            if str(fine_plan.requested_batched_route) != str(fine_plan.batched_route):
                batch_text += f" -> {fine_plan.batched_route}"
            lines.append("Batched LA: " + batch_text)
        else:
            lines.append("Fine-k eigensolve: not used (get_centroids_fi = false)")
        log.debug("numerical environment", extra=record(
            "environment",
            wavefunction_reader=str(getattr(wfn, "backend", "unknown")),
            lines=lines))

    def setup_rows(self, *, centroid_file: str, centroids, n_rmu: int,
                   rank_record, basis_state: str = "written",
                   basis_path: str | None = None,
                   elapsed_s: float | None = None,
                   qp_rotations_path: str | None = None,
                   qp_band_range: tuple[int, int] | None = None,
                   qp_elapsed_s: float | None = None) -> None:
        """Stage 1 cards: Galerkin basis (+ file write/load) and optional QP rotation."""
        record_receipts("htransform", rank=rank_record)
        details = _galerkin_card_details(
            centroid_file=centroid_file, centroids=centroids, n_rmu=n_rmu,
            rank_record=rank_record, verbose=self._verbose(),
        )
        if basis_path:
            base_name = os.path.basename(str(basis_path))
        elif isinstance(rank_record, dict) and rank_record.get("nodes"):
            base_name = f"interp_basis_{int(rank_record['nodes'])}.h5"
        else:
            base_name = "interp_basis.h5"
        is_rank0 = (getattr(self, "rank", 0) == 0)
        if basis_state == "written" and basis_path:
            if is_rank0 and os.path.exists(basis_path):
                emit_file_written(
                    base_name,
                    os.path.abspath(basis_path),
                    verb="Wrote",
                    note="Galerkin basis",
                    elapsed_s=elapsed_s,
                    details=details,
                )
            elif is_rank0:
                emit_milestone(
                    "Built Galerkin basis (in memory)",
                    elapsed_s=elapsed_s,
                    details=details,
                )
        elif basis_state == "read" and basis_path:
            details_r = [("loaded from", os.path.abspath(basis_path))] + details
            emit_milestone(
                f"Loaded cached Galerkin basis ({base_name})",
                elapsed_s=elapsed_s,
                details=details_r,
            )
        else:
            emit_milestone(
                "Built Galerkin basis (in memory)",
                elapsed_s=elapsed_s,
                details=details,
            )
        if qp_rotations_path is not None:
            qp_details = []
            if qp_band_range is not None:
                qp_details.append(("rotated bands", band_slice(*qp_band_range)))
            emit_milestone(
                f"Applied full QP Hamiltonian rotation ({os.path.basename(qp_rotations_path)})",
                elapsed_s=qp_elapsed_s,
                details=qp_details,
            )

    def emit_fH_card(self, *, band_start: int, f_transform: dict | None,
                     quality_record=None, elapsed_s: float | None = None) -> None:
        """Emit the Stage 2 real-space f(H)_R milestone card immediately upon completion."""
        record_receipts("htransform", quality=quality_record)
        start = int(band_start)
        fh_details: list[tuple[str, str]] = []
        if f_transform is not None:
            scale_band = start + int(f_transform["scale_band_local"]) + 1
            shoulder_band = start + int(f_transform["shoulder_band_local"]) + 1
            fh_details.append((
                "f-transform",
                f"a = {float(f_transform['a_ry']) * RYD_TO_EV:.3f} eV "
                f"(4 x bandwidth of band {scale_band}), n = {float(f_transform['n']):.2f}",
            ))
            fh_details.append((
                "zero shoulder",
                f"max E(band {shoulder_band}) = "
                f"{float(f_transform['shift_ry']) * RYD_TO_EV:.3f} eV",
            ))
        if quality_record is not None:
            shell = 100.0 * float(quality_record["outer_shell_l2_fraction"])
            shell_max = 100.0 * float(quality_record["outer_shell_max_over_r0"])
            cg = getattr(self, "_coarse_grid", None)
            ws_lbl = (f"WS decay ({cg[0]}x{cg[1]}x{cg[2]})" if cg else "WS decay")
            fh_details.append((
                ws_lbl,
                f"{shell:.2f}% of ||f(H)_R||_F on boundary (max {shell_max:.2f}% of R=0)",
            ))
            iso = float(quality_record.get("row_isometry_max", 0.0) or 0.0)
            if iso > 1e-10:
                fh_details.append(("orthonorm.", f"max_k ||C C^H - I||_2 = {iso:.1e}"))
        emit_milestone(
            "Built real-space transformed Hamiltonian f(H)_R",
            elapsed_s=elapsed_s,
            details=fh_details,
        )

    def transform_rows(self, *, result, quality_record,
                       fH_elapsed_s: float | None = None,
                       path_elapsed_s: float | None = None,
                       fH_already_emitted: bool = False,
                       path_progress_emitted: bool = False) -> None:
        """Stage 2 cards: real-space f(H)_R construction and k-path interpolation."""
        if not fH_already_emitted:
            self.emit_fH_card(
                band_start=int(result["band_start"]),
                f_transform=result.get("f_transform"),
                quality_record=quality_record,
                elapsed_s=fH_elapsed_s,
            )

        kpath, _, node_indices, node_labels, _ = result["kpath_data"]
        if kpath is not None and not path_progress_emitted:
            nb_keep = int(result["nb_keep"])
            p_details: list[tuple[str, str]] = []
            n_on = int(np.size(result.get("coincident_path_indices", ())))
            if n_on and result.get("coincident_max_abs_ry") is not None:
                p_details.append((
                    "on-grid check",
                    f"max |dE| {float(result['coincident_max_abs_ry']) * RYD_TO_EV * 1e3:.4f} meV, "
                    f"RMS {float(result['coincident_rms_ry']) * RYD_TO_EV * 1e3:.4f} meV "
                    f"({n_on} coarse-grid point{'' if n_on == 1 else 's'})",
                ))
            p_lines = path_text(kpath, node_indices, node_labels).splitlines()
            p_details.append(("k-path", p_lines[0]))
            emit_milestone(
                f"Interpolated {nb_keep} bands along {p_lines[0]}",
                elapsed_s=path_elapsed_s,
                details=p_details,
                raw_lines=([f"  {ln}" for ln in p_lines[1:]] if self._verbose() else ()),
            )

    def results(self, *, result, enk_sigma_ry, n_val: int, energy_source: str,
                written: str) -> None:
        """RESULTS from the interpolation's own host outputs."""
        start, keep, fit = (int(result["band_start"]), int(result["nb_keep"]),
                            int(result["nb_fit"]))
        energies = result.get("energies_sorted")
        energies_ev = (np.zeros((0, keep)) if energies is None
                       else np.asarray(energies, dtype=np.float64) * RYD_TO_EV)
        n_on = int(np.size(result.get("coincident_path_indices", ())))
        on_grid = None
        if n_on and result.get("coincident_max_abs_ry") is not None:
            on_grid = (
                n_on,
                float(result["coincident_max_abs_ry"]) * RYD_TO_EV,
                float(result["coincident_rms_ry"]) * RYD_TO_EV,
                result.get("coincident_worst_band"),
                (float(result["coincident_top_max_abs_ry"]) * RYD_TO_EV
                 if result.get("coincident_top_max_abs_ry") is not None else None),
                (float(result["coincident_top_rms_ry"]) * RYD_TO_EV
                 if result.get("coincident_top_rms_ry") is not None else None),
            )
        ref_ev = result.get("energy_reference_ev")
        if ref_ev is None and result.get("energy_reference_ry") is not None:
            ref_ev = float(result["energy_reference_ry"]) * RYD_TO_EV
        self.emit_lines(htransform_results_lines(
            energies_ev=energies_ev, band_start=start, n_val=int(n_val),
            n_keep=keep, n_fit=fit, on_grid=on_grid,
            guard=guard_rows(enk_sigma_ry, start=start, keep=keep, fit=fit,
                             energy_ref_ev=ref_ev),
            energy_source=energy_source, written=written,
            zero=str(result.get("energy_zero", "VBM")),
            energy_ref_ev=ref_ev))

    def timings(self, records, *, wall: float) -> None:
        """Grouped, physics-informed TIMING table with per-stage device peaks."""
        rows = list(records)

        def total(*names: str) -> float:
            wanted = set(names)
            return sum(float(r["inclusive"]) for r in rows if r["name"] in wanted)

        def _row_mark(row, ranks_key: str, scalar_key: str) -> float | None:
            ranks = row.get(ranks_key)
            if ranks is not None:
                vals = [float(v) for v in ranks if v is not None and np.isfinite(float(v))]
                if vals:
                    return max(vals)
            val = row.get(scalar_key)
            if val is not None and np.isfinite(float(val)):
                return float(val)
            return None

        def peak(*names: str) -> float | None:
            wanted = set(names)
            vals = [m for r in rows if r["name"] in wanted
                    for m in (_row_mark(r, "peak_self_ranks", "peak_self"),)
                    if m is not None]
            if not vals:
                vals = [m for r in rows if r["name"] in wanted
                        for m in (_row_mark(r, "peak_ranks", "peak"),)
                        if m is not None]
            return max(vals) if vals else None

        verbose = self._verbose()
        rt_s = sum(float(r["inclusive"]) for r in rows
                   if str(r["name"]).startswith("htransform.runtime_stack."))
        imp_s = total("htransform.imports")
        setup_s = rt_s + imp_s
        gal_s = total("initialize_wfns")
        wfn_read_s = total("ht.wfn_read")
        gal_fit_s = total("ht.galerkin_fit", "ht.galerkin_write")
        gal_load_s = total("ht.galerkin_load")
        qp_rot_s = total("ht.qp_rotations")
        fh_s = total("ht.build_fH_R")
        ws_s = total("ht.ws_code_table")
        prep_s = total("ht.kpath_prep")
        fourier_s = total("ht.kpath_fourier")
        eigh_s = total("ht.kpath_eigh")
        loop_s = total("ht.kpath_loop")
        recov_s = total("ht.post_kpath", "ht.kpath_host_tail")
        fi_s = total("wfns_fi")
        char_s = total("ht.band_character")
        out_s = total("ht.write_outputs")

        if verbose:
            stages: list[tuple] = [
                ("runtime bring-up", rt_s, None, 0),
                ("pre-main + imports", imp_s, None, 0),
                ("read wavefunctions", wfn_read_s, peak("ht.wfn_read"), 0),
                ("Galerkin basis fit", gal_fit_s, peak("ht.galerkin_fit", "ht.galerkin_write"), 0),
                ("load Galerkin basis", gal_load_s, peak("ht.galerkin_load"), 0),
                ("QP rotations", qp_rot_s, peak("ht.qp_rotations"), 0),
                ("fH construction", fh_s, peak("ht.build_fH_R"), 0),
                ("WS code table", ws_s, peak("ht.ws_code_table"), 0),
                ("path route setup", prep_s, peak("ht.kpath_prep"), 0),
                ("path Fourier & eigensolve", loop_s, peak("ht.kpath_loop"), 0),
                ("Newton inversion", recov_s, peak("ht.post_kpath", "ht.kpath_host_tail"), 0),
                ("fine-k wavefunctions", fi_s, peak("wfns_fi"), 0),
                ("band character & moments", char_s, peak("ht.band_character"), 0),
                ("output writes", out_s, peak("ht.write_outputs"), 0),
            ]
            if wfn_read_s < 0.005 and gal_fit_s < 0.005 and gal_load_s < 0.005 and gal_s >= 0.005:
                stages.insert(2, ("read wavefunctions", gal_s, peak("initialize_wfns", "htransform.setup"), 0))
            stages = [s for s in stages if s[1] >= 0.005]
            accounted = sum(s[1] for s in stages)
            stages.append(("other driver work", max(float(wall) - accounted, 0.0), None, 0))
            super().timings(stages, wall=wall)
            return

        stages = []
        if setup_s >= 0.005:
            stages.append(("setup", setup_s, None, 0))

        # Stage 1: wavefunction read and Galerkin basis construction (broken out)
        has_gal_sub = (wfn_read_s >= 0.005 or gal_fit_s >= 0.005 or gal_load_s >= 0.005)
        if has_gal_sub:
            if wfn_read_s >= 0.005:
                stages.append(("read wavefunctions", wfn_read_s, peak("ht.wfn_read"), 0))
            if gal_fit_s >= 0.005:
                stages.append(("Galerkin basis fit", gal_fit_s,
                               peak("ht.galerkin_fit", "ht.galerkin_write"), 0))
            if gal_load_s >= 0.005:
                stages.append(("load Galerkin basis", gal_load_s, peak("ht.galerkin_load"), 0))
        elif gal_s >= 0.005:
            stages.append(("read wavefunctions", gal_s,
                           peak("initialize_wfns", "htransform.setup"), 0))
        if qp_rot_s >= 0.005:
            stages.append(("QP rotations", qp_rot_s, peak("ht.qp_rotations"), 0))

        # Stage 2: Hamiltonian f(H) interpolation (broken out accurately)
        interp_children: list[tuple[str, float, float | None]] = []
        if fh_s >= 0.005:
            interp_children.append(("real-space f(H)_R", fh_s, peak("ht.build_fH_R")))
        if ws_s >= 0.005:
            interp_children.append(("Wigner-Seitz pair table", ws_s, peak("ht.ws_code_table")))
        # Quick k-point placement (< 0.05 s) is omitted; show only when route compile/setup is material.
        if prep_s >= 0.05:
            interp_children.append(("k-path route setup", prep_s, peak("ht.kpath_prep")))
        if fourier_s >= 0.005 or eigh_s >= 0.005:
            if fourier_s >= 0.005:
                interp_children.append(("Fourier interpolation", fourier_s, peak("ht.kpath_fourier")))
            if eigh_s >= 0.005:
                interp_children.append(("k-path eigensolve", eigh_s, peak("ht.kpath_eigh")))
        elif loop_s >= 0.005:
            interp_children.append(("Fourier interp. & eigensolve", loop_s, peak("ht.kpath_loop")))
        if recov_s >= 0.005:
            interp_children.append(("Newton inversion", recov_s,
                                    peak("ht.post_kpath", "ht.kpath_host_tail")))
        if interp_children:
            interp_tot = sum(c[1] for c in interp_children)
            interp_pks = [c[2] for c in interp_children if c[2] is not None]
            interp_pk = max(interp_pks) if interp_pks else peak("htransform.transform", "h_transform")
            stages.append(("Hamiltonian f(H) interpolation", interp_tot, interp_pk, 0))
            for lbl, sec, pk in interp_children:
                stages.append((lbl, sec, pk, 1))

        if fi_s >= 0.005:
            stages.append(("Fine-grid interpolation (BSE)", fi_s, peak("wfns_fi"), 0))
        if char_s >= 0.005:
            stages.append(("Band character & moments", char_s, peak("ht.band_character"), 0))
        if out_s >= 0.005:
            stages.append(("Output writes", out_s, peak("ht.write_outputs"), 0))

        accounted = sum(s[1] for s in stages if s[3] == 0)
        other_s = max(float(wall) - accounted, 0.0)
        if other_s >= 0.005 or not stages:
            stages.append(("other", other_s, None, 0))
        super().timings(stages, wall=wall)


__all__ = [
    "HTransformProductionReport",
    "band_slice",
    "band_table_lines",
    "centroid_orbit_text",
    "clean_energy_source_text",
    "guard_rows",
    "htransform_band_window_lines",
    "htransform_deck_flags",
    "htransform_method_rows",
    "htransform_numerical_rows",
    "htransform_parameter_rows",
    "htransform_results_lines",
    "htransform_wavefunction_lines",
    "path_text",
]
