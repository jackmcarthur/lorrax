"""Pure text blocks of the BSE and exciton-band main logs: facts in, lines out.

Nothing here reads a file, touches a device or decides physics; the drivers
(``bse.bse_jax``, ``bse.exciton_bands``) hand in host values they already hold.
The full htransform receipts behind :func:`galerkin_rows` and
:func:`locality_rows` go to the JSON sidecar; the main log keeps one row each.
"""

from __future__ import annotations

import os
import re
from typing import Sequence

import numpy as np

from common.preprocessing_output import (galerkin_rows, kv_block_lines,
                                         locality_rows, results_lines)
from common.report_blocks import ParameterRow
from common.units import RYD_TO_EV

#: Path points the exciton-band RESULTS table lists in full; a longer path
#: lists its high-symmetry points and points to the ``.dat`` file.
PATH_ROWS_MAX = 40
#: Levels per row of the exciton-band table.
PATH_LEVELS_SHOWN = 4


# ── BSE ──────────────────────────────────────────────────────────────────────
#: The main log lists the first 6 eigenstates by default (full list is in eigenvalues*.dat).
BSE_ROOTS_LISTED = 6
BSE_ROOTS_FIRST = 6
BSE_ROOTS_BRIGHT = 5

_STATE_ROW = re.compile(r"^  S(\d{3,})  ")


def exciton_energy_lines(energies_ev, states=None) -> list[str]:
    """The exciton table: ``  state       energy (eV)`` and one ``  S001  <E>``
    row per root (``states``: the 0-based roots to list, default all).  The
    row text is a harness contract (``tests/hsuite/chain.py``:
    ``^\\s*S\\d+\\s+([0-9.+-]+)\\s*$`` on the rank-0 stdout)."""
    energies = np.asarray(energies_ev, dtype=np.float64)
    lines = ["  state       energy (eV)"]
    for index in (range(energies.size) if states is None else states):
        lines.append(f"  S{int(index) + 1:03d}  {float(energies[int(index)]):15.5f}")
    return lines


def oscillator_lines(dipoles, n_k: int, states=None) -> list[str]:
    """Per-state ``|D_a|^2 / N_k`` (bohr^2 per cell) for ``D = <0|r_a|S>``
    (``states``: the 0-based roots to list, default all).

    Every row carries three numbers in e-format, so no row reads as an
    exciton-energy row."""
    d = np.asarray(dipoles, dtype=np.complex128)
    strength = np.abs(d) ** 2 / max(int(n_k), 1)
    lines = [f"  {'state':<7}{'|D_x|^2/N_k':>14}{'|D_y|^2/N_k':>14}"
             f"{'|D_z|^2/N_k':>14}   (bohr^2 per cell)"]
    for index in (range(strength.shape[0]) if states is None else states):
        lines.append(f"  S{int(index) + 1:03d}  "
                     + "".join(f"{float(v):14.4e}" for v in strength[int(index), :3]))
    return lines


def brightest_states(dipoles, count: int = BSE_ROOTS_BRIGHT) -> list[int]:
    """The 0-based roots of the ``count`` largest ``sum_a |D_a|^2``, brightest
    first (ties in root order)."""
    strength = np.sum(np.abs(np.asarray(dipoles, dtype=np.complex128)) ** 2, axis=1)
    order = sorted(range(strength.size), key=lambda i: (-float(strength[i]), i))
    return order[:int(count)]


def brightest_lines(energies_ev, dipoles, n_k: int, states) -> list[str]:
    """The brightest roots: the energy and ``|D_a|^2 / N_k`` of each."""
    energies = np.asarray(energies_ev, dtype=np.float64)
    strength = np.abs(np.asarray(dipoles, dtype=np.complex128)) ** 2 / max(int(n_k), 1)
    lines = [f"  {'state':<7}{'energy (eV)':>15}{'|D_x|^2/N_k':>14}{'|D_y|^2/N_k':>14}"
             f"{'|D_z|^2/N_k':>14}   (bohr^2 per cell)"]
    for i in states:
        lines.append(f"  S{int(i) + 1:03d}  {float(energies[int(i)]):15.5f}"
                     + "".join(f"{float(v):14.4e}" for v in strength[int(i), :3]))
    return lines


def bse_results_lines(energies_ev, *, gap=None, dipoles=None, n_k: int = 1,
                      helicity: Sequence[str] = (), eigenvectors: str | None = None,
                      roots_file: str | None = None, trim: bool = True,
                      extra_rows: Sequence[tuple[str, str]] = ()) -> list[str]:
    """The BSE RESULTS block.

    ``gap`` is ``(E_gap eV, k index 1-based, "QP" | "DFT")``, the lowest direct
    transition of the solved window; the binding row is ``E_gap - E(S1)``.
    ``dipoles`` (``(n_roots, 3)``) adds the oscillator table, ``helicity``
    the ``helicity_table`` lines; ``eigenvectors`` says what was written,
    ``roots_file`` which file holds every root; ``extra_rows`` follow.

    With ``trim`` and more than :data:`BSE_ROOTS_LISTED` roots the tables list
    the first :data:`BSE_ROOTS_FIRST`, then the :data:`BSE_ROOTS_BRIGHT`
    brightest by ``sum_a |D_a|^2`` (when the dipoles are known).  The rank-0
    stdout carries the untrimmed block (``trim=False``).
    """
    energies_ev = np.asarray(energies_ev, dtype=np.float64)
    n_roots = int(energies_ev.size)
    states = bright = None
    if trim and n_roots > BSE_ROOTS_LISTED:
        states = range(BSE_ROOTS_FIRST)
        if dipoles is not None:
            cand_bright = brightest_states(dipoles)
            if any(i >= BSE_ROOTS_FIRST for i in cand_bright):
                bright = cand_bright
    table = exciton_energy_lines(energies_ev, states)
    if states is not None:
        table.append(f"  [first {BSE_ROOTS_FIRST} of {n_roots} eigenstates; all are in "
                     f"{roots_file or 'the rank-0 stdout'}"
                     + ("" if dipoles is not None else
                        "; the brightest need dipole_file") + "]")
    if dipoles is not None:
        table += [""] + oscillator_lines(dipoles, n_k, states)
    if helicity:
        shown = None if states is None else set(states) | set(bright or ())
        table += [""] + [str(line) for line in helicity if shown is None
                         or not _STATE_ROW.match(str(line))
                         or int(_STATE_ROW.match(str(line)).group(1)) - 1 in shown]
    if bright is not None:
        table += ["", f"  brightest {len(bright)} of {n_roots} by "
                      "|D_x|^2 + |D_y|^2 + |D_z|^2"]
        table += brightest_lines(energies_ev, dipoles, n_k, bright)
    rows = []
    if gap is not None:
        gap_ev, ik, kind = gap
        rows.append((f"{kind} gap", f"{float(gap_ev):.5f} eV, the lowest direct "
                                    f"transition in the window (k {int(ik)})"))
        if energies_ev.size:
            rows.append(("binding (S1)", f"{float(gap_ev) - float(energies_ev[0]):.5f} eV "
                                         f"below the {kind} gap"))
    if dipoles is not None and energies_ev.size:
        strength = np.sum(np.abs(np.asarray(dipoles, dtype=np.complex128)) ** 2, axis=1)
        if strength.size == energies_ev.size and float(np.max(strength)) > 0.0:
            s_max = float(np.max(strength))
            bright_idx = [i for i, val in enumerate(strength) if float(val) > 1e-3 * s_max]
            if bright_idx:
                i_b = bright_idx[0]
                if i_b == 0:
                    rows.append(("optical onset", f"S001 ({float(energies_ev[0]):.5f} eV, bright)"))
                else:
                    split_mev = (float(energies_ev[i_b]) - float(energies_ev[0])) * 1e3
                    rows.append((
                        "optical onset",
                        f"S{i_b + 1:03d} ({float(energies_ev[i_b]):.5f} eV; "
                        f"bright-dark split +{split_mev:.2f} meV above dark S001)",
                    ))
    rows.append(("eigenvectors", eigenvectors or "not written (write_eigenvectors)"))
    if roots_file:
        rows.append(("all states", f"{n_roots} in {roots_file} (BerkeleyGW format)"))
    rows += [(str(label), str(value)) for label, value in extra_rows]
    return results_lines(rows, table=table)


def bse_htransform_card_details(
    *,
    target: tuple[str, str] | None = None,
    rank_records=(),
    quality_records=(),
    extra: Sequence[tuple[str, str]] = (),
) -> list[tuple[str, str]]:
    """Shared abbreviated H-transform card rows for normal BSE and exciton_bands."""
    details: list[tuple[str, str]] = []
    if target is not None:
        details.append((str(target[0]), str(target[1])))
    for receipt in rank_records:
        details.extend(galerkin_rows(receipt))
    for receipt in quality_records:
        details.extend(locality_rows(receipt))
    for k, v in extra:
        details.append((str(k), str(v)))
    return details


def emit_bse_htransform_card(
    *,
    target: tuple[str, str] | None = None,
    rank_records=(),
    quality_records=(),
    extra: Sequence[tuple[str, str]] = (),
    elapsed_s: float | None = None,
    clock: str | None = None,
) -> None:
    """Emit the single shared H-transform interpolation card used by BSE & exciton_bands."""
    from common.production_report import emit_milestone
    details = bse_htransform_card_details(
        target=target, rank_records=rank_records,
        quality_records=quality_records, extra=extra,
    )
    if not details:
        return
    emit_milestone(
        "Interpolated wavefunctions via H-transform (Wu et al., 2025)",
        elapsed_s=elapsed_s,
        details=details,
        clock=clock,
    )


def broadening_text(kind: str, width_ev: float) -> str:
    """``Gaussian, standard deviation 0.1000 eV`` / ``Lorentzian, half width 0.1000 eV``."""
    if kind == "gaussian":
        return f"Gaussian, standard deviation {float(width_ev):.4f} eV"
    if kind == "lorentzian":
        return f"Lorentzian, half width {float(width_ev):.4f} eV"
    raise ValueError(f"broadening {kind!r}: want lorentzian or gaussian")


def spectrum_rows(state_files: Sequence[str] = (), *, kind: str = "gaussian",
                  width_ev: float = 0.0, n_states: int = 0, complete_ev: float = 0.0,
                  haydock_files: Sequence[str] = (), haydock_eta_ev: float = 0.0,
                  haydock_steps: int = 0) -> list[tuple[str, str]]:
    """One RESULTS ``spectrum`` row per spectrum file: its line shape and what it sums.

    ``state_files`` are ``absorption*_eh.dat`` / ``*_noeh.dat`` of the
    eigensolve (``absorption_common.write_state_spectra``): the eh file sums
    the ``n_states`` computed states, so it is complete only below the highest
    of them (``complete_ev``), and its Kramers-Kronig eps1 lacks every state
    above; the noeh file sums every window transition.  ``haydock_files`` are
    the continued-fraction spectra, Lorentzian of half width ``haydock_eta_ev``.
    """
    shape = broadening_text(kind, width_ev)
    rows = []
    for path in state_files:
        name = str(path).rsplit("/", 1)[-1]
        what = ("every window transition" if name.endswith("_noeh.dat") else
                f"the {int(n_states)} computed states, complete below "
                f"{float(complete_ev):.4f} eV (no state above it in eps2 or in "
                f"its Kramers-Kronig eps1)")
        rows.append(("spectrum", f"{name}: {shape}; {what}"))
    for path in haydock_files:
        name = str(path).rsplit("/", 1)[-1]
        rows.append(("spectrum", f"{name}: {broadening_text('lorentzian', haydock_eta_ev)}; "
                                 f"Haydock recursion, {int(haydock_steps)} steps"))
    return rows


def window_direct_gap(eps_v, eps_c, *, n_val: int, n_cond: int):
    """``(E_gap Ry, k index 1-based)``: the lowest direct transition of the
    window's physical bands (host arrays ``(nk, n_val_pad)``, ``(nk,
    n_cond_pad)``; the pad columns are dropped), or ``None``."""
    v = np.asarray(eps_v, dtype=np.float64)[:, :int(n_val)]
    c = np.asarray(eps_c, dtype=np.float64)[:, :int(n_cond)]
    if v.size == 0 or c.size == 0 or v.shape[0] != c.shape[0]:
        return None
    direct = c.min(axis=1) - v.max(axis=1)
    ik = int(np.argmin(direct))
    return float(direct[ik]), ik + 1


# ── shared deck / method / parameter helpers ─────────────────────────────────
_DECK_HEAD = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_DECK_KEY = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\s)\s*(.*?)\s*$")


def deck_flag_rows(input_file: str | None) -> list[tuple[str, str]]:
    """Non-comment key-value pairs from the input deck for INPUT FLAGS."""
    if not input_file:
        return []
    try:
        with open(str(input_file), encoding="utf-8", errors="replace") as stream:
            lines = stream.read().splitlines()
    except OSError:
        return []
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    in_kpoints = False
    for line in lines:
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        upper = body.upper()
        if upper.startswith("K_POINTS"):
            in_kpoints = True
            continue
        if in_kpoints:
            # Skip numeric lines inside a K_POINTS crystal_b block.
            if re.match(r"^[+-]?\d", body):
                continue
            in_kpoints = False
        if _DECK_HEAD.match(body):
            continue
        m = _DECK_KEY.match(body)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            rows.append((m.group(1), m.group(2)))
    return rows


def bse_method_rows(args, *, kgrid_coarse=None, kgrid_fine=None) -> list[tuple[str, str]]:
    """Crisp single-line METHOD block for ``bse.bse_jax``."""
    use_tda = bool(getattr(args, "tda", True))
    include_w = not (bool(getattr(args, "rpa", False)) or not bool(getattr(args, "bse", True)))
    full_solver = str(getattr(args, "full_bse_solver", "davidson"))
    kernel_name = str(getattr(args, "kernel_name", "singlet") if include_w else "local_fields")
    if use_tda:
        calc = (
            "BSE in the Tamm-Dancoff approximation"
            if include_w else "RPA in the Tamm-Dancoff approximation"
        )
    else:
        calc = "full BSE (resonant-antiresonant)" if include_w else "full RPA (resonant-antiresonant)"
    # Only tag spin channel for scalar (singlet/triplet); spinor is stated in WAVEFUNCTIONS.
    if include_w and kernel_name in ("singlet", "triplet"):
        calc = f"{calc} ({kernel_name})"
    precond = getattr(args, "davidson_precond", "exact")
    if use_tda:
        solver_desc = f"Davidson iterative diagonalization ({precond} diagonal)"
    elif full_solver == "davidson":
        solver_desc = (
            f"structure-preserving Davidson iterative diagonalization ({precond} diagonal)"
        )
    else:
        solver_desc = "dense structure-preserving diagonalization"
    qp_rot = getattr(args, "qp_rotations", None)
    eqp = getattr(args, "eqp", None)
    if qp_rot:
        energies_desc = f"QP-rotated ({os.path.basename(str(qp_rot))})"
    elif eqp:
        energies_desc = f"QP ({os.path.basename(str(eqp))})"
    else:
        energies_desc = "DFT"
    rows: list[tuple[str, str]] = [
        ("calculation", calc),
    ]
    if kgrid_fine:
        fi_s = (
            "x".join(str(int(x)) for x in kgrid_fine)
            if not isinstance(kgrid_fine, str)
            else "x".join(kgrid_fine.replace(",", " ").split()[:3])
        )
        if kgrid_coarse:
            co_s = "x".join(str(int(x)) for x in kgrid_coarse)
            rows.append(("interpolation", f"{co_s} -> {fi_s} via H-transform (Wu et al., 2025)"))
        else:
            rows.append(("interpolation", f"to {fi_s} fine grid via H-transform (Wu et al., 2025)"))
    rows.extend([
        ("solver", solver_desc),
        ("energies", energies_desc),
    ])
    optics_parts: list[str] = []
    if getattr(args, "dipole", None):
        bkind = "Lorentzian" if getattr(args, "lorentzian_broadening", False) else "Gaussian"
        eta = float(getattr(args, "haydock_eta_ev", 0.1))
        optics_parts.append(f"<0|r|S> dipoles + {bkind} spectrum (eta {eta:g} eV)")
    if int(getattr(args, "haydock_iter", 0) or 0) > 0:
        optics_parts.append(f"Haydock recursion ({int(args.haydock_iter)} steps)")
    if optics_parts:
        rows.append(("optics", "; ".join(optics_parts)))
    return rows


def bse_parameter_rows(args, *, source, kgrid_fine=None) -> list[ParameterRow]:
    """Compact 3-column PARAMETERS rows for ``bse.bse_jax`` ordered by user importance."""
    use_tda = bool(getattr(args, "tda", True))
    include_w = not (bool(getattr(args, "rpa", False)) or not bool(getattr(args, "bse", True)))
    full_davidson = (not use_tda) and str(getattr(args, "full_bse_solver", "davidson")) == "davidson"
    kernel_name = str(getattr(args, "kernel_name", "singlet") if include_w else "local_fields")
    rows: list[ParameterRow] = [
        ParameterRow("band_window", f"{int(args.n_val)}v x {int(args.n_cond)}c",
                     source("number_val_bands_fine", "number_cond_bands_fine")),
    ]
    if kgrid_fine:
        fi_s = (
            "x".join(str(int(x)) for x in kgrid_fine)
            if not isinstance(kgrid_fine, str)
            else "x".join(kgrid_fine.replace(",", " ").split()[:3])
        )
        rows.append(ParameterRow("kgrid_fine", fi_s, source("kgrid_fine")))
    rows.append(ParameterRow("number_eigenvalues", str(int(args.n_eig)), source("number_eigenvalues")))
    rows.append(ParameterRow("full_bse", "off (TDA)" if use_tda else "on", source("full_bse")))
    if kernel_name != "spinor":
        rows.append(ParameterRow(
            "kernel", kernel_name,
            source("spin_singlet", "spin_triplet", "local_fields", "spinor"),
        ))
    if use_tda or full_davidson:
        rows.append(ParameterRow(
            "davidson_tol_mev", f"{float(args.davidson_tol_mev):g} meV",
            source("davidson_tol_mev"),
        ))
        rows.append(ParameterRow(
            "davidson_precond", str(args.davidson_precond), source("davidson_precond"),
        ))
        rows.append(ParameterRow(
            "davidson_margin", str(int(args.davidson_margin)), source("davidson_margin"),
        ))
        if getattr(args, "max_lanczos_iter", None) is not None:
            rows.append(ParameterRow(
                "solver_max_iter", str(int(args.max_lanczos_iter)), source("solver_max_iter"),
            ))
        if full_davidson:
            rows.append(ParameterRow(
                "full_bse_instability", str(args.full_bse_instability),
                source("full_bse_instability"),
            ))
    else:
        rows.append(ParameterRow("full_bse_solver", "dense", source("full_bse_solver")))
    tol_mev = float(getattr(args, "degeneracy_tol_ry", 0.0)) * RYD_TO_EV * 1.0e3
    rows.append(ParameterRow(
        "band_degeneracy", f"{args.band_degeneracy} ({tol_mev:.2f} meV)",
        source("band_degeneracy", "degeneracy_check_override"),
    ))
    write_eigs = getattr(args, "write_eigs", None)
    if write_eigs is not None:
        wtxt = "all" if int(write_eigs) < 0 else str(int(write_eigs))
        rows.append(ParameterRow("write_eigenvectors", wtxt, source("write_eigenvectors")))
    if int(getattr(args, "haydock_iter", 0) or 0) > 0:
        rows.append(ParameterRow(
            "haydock_iterations",
            f"{int(args.haydock_iter)} (eta {float(args.haydock_eta_ev):g} eV)",
            source("haydock", "number_iterations"),
        ))
    return rows


def qpath_label_string(node_labels: Sequence[str], n_q: int) -> str:
    """Format a Q-path as ``G-M-K-G (49 Q-points)`` (never saying 'nodes')."""
    labels = [str(lbl).strip() for lbl in (node_labels or ()) if str(lbl).strip()]
    if labels:
        return f"{'-'.join(labels)} ({int(n_q)} Q-points)"
    return f"{int(n_q)} Q-points (crystal_b)"


def exb_method_rows(args, *, qpath_summary: str) -> list[tuple[str, str]]:
    """Crisp single-line METHOD block for ``bse.exciton_bands``."""
    full_bse = bool(getattr(args, "full_bse", False))
    full_solver = str(getattr(args, "full_solver", "davidson"))
    formalism = (
        "finite-Q full BSE (nonanalytic Q->0)"
        if full_bse else "finite-Q BSE in the Tamm-Dancoff approximation"
    )
    vq_mode = str(getattr(args, "vq_mode", "interp"))
    exch_desc = {
        "interp": "arbitrary-Q interpolation (exact Gamma)",
        "refit": f"per-Q ISDF refit ({getattr(args, 'refit_window', 'zeta')} window)",
        "ongrid": "stored coarse-grid V_q",
    }.get(vq_mode, vq_mode)
    if full_bse and full_solver == "dense":
        solver_desc = "dense structure-preserving diagonalization per Q"
    elif full_bse:
        solver_desc = (
            f"structure-preserving Davidson iterative diagonalization per Q "
            f"({getattr(args, 'davidson_precond', 'exact')} diagonal, tol {float(args.davidson_tol_mev):g} meV)"
        )
    else:
        solver_desc = (
            f"Davidson iterative diagonalization per Q "
            f"({getattr(args, 'davidson_precond', 'exact')} diagonal, tol {float(args.davidson_tol_mev):g} meV)"
        )
    w_coarse = getattr(args, "w_coarse_grid", None)
    direct_desc = (f"densified from coarse {w_coarse}" if w_coarse else "native k-grid W_R")
    eqp = getattr(args, "eqp", None)
    energies_desc = (f"QP ({os.path.basename(str(eqp))})" if eqp else "DFT")
    return [
        ("calculation", formalism),
        ("Q-path", qpath_summary),
        ("exchange V_Q", exch_desc),
        ("direct W", direct_desc),
        ("solver", solver_desc),
        ("energies", energies_desc),
    ]


def exb_parameter_rows(args, *, source) -> list[ParameterRow]:
    """Compact 3-column PARAMETERS rows for ``bse.exciton_bands``."""
    full_bse = bool(getattr(args, "full_bse", False))
    full_solver = str(getattr(args, "full_solver", "davidson"))
    is_dense = full_bse and full_solver == "dense"
    vq_mode = str(getattr(args, "vq_mode", "interp"))
    rows: list[ParameterRow] = [
        ParameterRow("band_window", f"{int(args.n_val)}v x {int(args.n_cond)}c",
                     source("number_val_bands_fine", "number_cond_bands_fine")),
        ParameterRow("number_eigenvalues", str(int(args.n_eig)), source("number_eigenvalues")),
        ParameterRow("--vq-mode", vq_mode, source("--vq-mode")),
        ParameterRow("full_bse", "on" if full_bse else "off (TDA)", source("full_bse")),
    ]
    if is_dense:
        rows.append(ParameterRow("full_bse_solver", "dense", source("full_bse_solver")))
    else:
        rows.append(ParameterRow(
            "solver", "sp_davidson" if full_bse else str(args.solver),
            source("full_bse_solver") if full_bse else source("solver"),
        ))
        rows.append(ParameterRow(
            "davidson_tol_mev", f"{float(args.davidson_tol_mev):g} meV",
            source("davidson_tol_mev"),
        ))
        rows.append(ParameterRow(
            "davidson_precond", str(getattr(args, "davidson_precond", "exact")),
            source("davidson_precond"),
        ))
        if getattr(args, "max_iter", None) is not None:
            rows.append(ParameterRow(
                "solver_max_iter", str(int(args.max_iter)), source("solver_max_iter"),
            ))
        if full_bse:
            rows.append(ParameterRow(
                "full_bse_instability", str(args.full_instability),
                source("full_bse_instability"),
            ))
    if getattr(args, "w_coarse_grid", None):
        rows.append(ParameterRow("--w-coarse-grid", str(args.w_coarse_grid),
                                 source("--w-coarse-grid")))
    rows.append(ParameterRow("--q-per-segment", str(int(args.q_per_segment)),
                             source("--q-per-segment")))
    tol_mev = float(getattr(args, "degeneracy_tol_ry", 0.0)) * RYD_TO_EV * 1.0e3
    rows.append(ParameterRow(
        "band_degeneracy", f"{args.band_degeneracy} ({tol_mev:.2f} meV)",
        source("band_degeneracy", "degeneracy_check_override"),
    ))
    if vq_mode == "refit":
        rows.append(ParameterRow("--refit-window", str(args.refit_window),
                                 source("--refit-window")))
        rows.append(ParameterRow("--cert-grade", str(args.cert_grade),
                                 source("--cert-grade")))
    return rows


# ── exciton bands ────────────────────────────────────────────────────────────
def path_node_lines(Qpath, node_idx, node_labels) -> list[str]:
    """The high-symmetry Q-path points, one line each (a stage row's table)."""
    points = np.asarray(Qpath, dtype=np.float64)
    lines = []
    for ipoint, (idx, label) in enumerate(zip(node_idx, node_labels), start=1):
        q = points[int(idx)] + 0.0
        q[np.abs(q) < 5e-6] = 0.0
        lines.append(f"Q{ipoint:02d}  {label or '-':>3}  Q = ({q[0]: .5f} {q[1]: .5f} "
                     f"{q[2]: .5f})  index {int(idx) + 1}")
    return lines


def exciton_band_table(path_ev, Qpath, node_idx, node_labels, *,
                       max_rows: int = PATH_ROWS_MAX,
                       shown: int = PATH_LEVELS_SHOWN) -> list[str]:
    """One row per path point (or per high-symmetry point on a long path): the
    point, its label and its lowest exciton levels in eV."""
    levels = np.atleast_2d(np.asarray(path_ev, dtype=np.float64))
    points = np.asarray(Qpath, dtype=np.float64)
    labels = {int(i): (lbl or "") for i, lbl in zip(node_idx, node_labels)}
    n_q, n_eig = levels.shape
    rows = (range(n_q) if n_q <= max_rows
            else sorted(labels) or range(min(n_q, max_rows)))
    width = min(n_eig, shown)
    head = (f"  {'iQ':>4} {'':>3} {'Qx':>8} {'Qy':>8} {'Qz':>8}  "
            + "".join(f"{'E_' + str(j + 1):>10}" for j in range(width))
            + (" .." if n_eig > width else "") + " (eV)")
    lines = [head]
    for iq in rows:
        q = points[iq] + 0.0
        q[np.abs(q) < 5e-6] = 0.0
        lines.append(f"  {iq + 1:>4} {labels.get(iq, ''):>3} {q[0]:8.5f} {q[1]:8.5f} "
                     f"{q[2]:8.5f}  " + "".join(f"{v:10.5f}" for v in levels[iq, :width]))
    if n_q > max_rows:
        lines.append(f"  [high-symmetry points only; all {n_q} path points are in the .dat file]")
    return lines


def exciton_band_results_lines(path_ev, Qpath, node_idx, node_labels, *,
                               hermiticity: str,
                               certificate: str | None, files: str,
                               band_window: str | None = None) -> list[str]:
    """The exciton-band RESULTS block: the per-Q table, lowest level,
    dispersion bandwidth, Hermiticity, optional refit check, and outputs."""
    levels = np.atleast_2d(np.asarray(path_ev, dtype=np.float64))
    n_q, n_eig = levels.shape
    labels = {int(i): (lbl or "") for i, lbl in zip(node_idx, node_labels)}
    iq, _ = np.unravel_index(int(np.argmin(levels)), levels.shape)
    where = labels.get(int(iq)) or f"iQ {int(iq) + 1}"
    e1 = levels[:, 0]
    iq_max = int(np.argmax(e1))
    where_max = labels.get(iq_max) or f"iQ {iq_max + 1}"
    bw_ev = float(e1[iq_max] - e1[int(np.argmin(e1))])
    rows = [
        ("levels", f"{n_eig} per Q at {n_q} path points"),
    ]
    if band_window:
        rows.append(("band window", band_window))
    rows.extend([
        ("lowest E_S", f"{float(levels.min()):.5f} eV at {where}"
                       + (f" (iQ {int(iq) + 1})" if labels.get(int(iq)) else "")),
        ("S1 bandwidth", f"{bw_ev:.5f} eV (max {float(e1[iq_max]):.5f} eV at {where_max})"),
        ("energy range", f"{float(levels.min()):.5f} .. {float(levels.max()):.5f} eV"),
        ("Hermiticity", hermiticity),
    ])
    if certificate and not str(certificate).strip().lower().startswith("not applicable"):
        rows.append(("refit check", str(certificate)))
    rows.append(("written", files))
    return results_lines(rows, table=exciton_band_table(
        levels, Qpath, node_idx, node_labels))


__all__ = [
    "BSE_ROOTS_BRIGHT",
    "BSE_ROOTS_FIRST",
    "BSE_ROOTS_LISTED",
    "PATH_LEVELS_SHOWN",
    "PATH_ROWS_MAX",
    "broadening_text",
    "brightest_lines",
    "brightest_states",
    "bse_htransform_card_details",
    "bse_method_rows",
    "bse_parameter_rows",
    "bse_results_lines",
    "deck_flag_rows",
    "emit_bse_htransform_card",
    "exb_method_rows",
    "exb_parameter_rows",
    "exciton_band_results_lines",
    "exciton_band_table",
    "exciton_energy_lines",
    "galerkin_rows",
    "kv_block_lines",
    "locality_rows",
    "oscillator_lines",
    "path_node_lines",
    "qpath_label_string",
    "spectrum_rows",
    "window_direct_gap",
]
