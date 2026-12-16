"""Pure text blocks of the BSE and exciton-band main logs: facts in, lines out.

Nothing here reads a file, touches a device or decides physics; the drivers
(``bse.bse_jax``, ``bse.exciton_bands``) hand in host values they already hold.
The full htransform receipts behind :func:`galerkin_rows` and
:func:`locality_rows` go to the JSON sidecar; the main log keeps one row each.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from common.preprocessing_output import (galerkin_rows, kv_block_lines,
                                         locality_rows, results_lines)
from common.report_blocks import ParameterRow, grid_shift_text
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


def _parse_grid_tuple(raw) -> tuple[int, int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = raw.replace(",", " ").split()[:3]
        return tuple(int(x) for x in parts) if len(parts) == 3 else None
    seq = tuple(int(x) for x in raw)
    return seq[:3] if len(seq) >= 3 else None


def _parse_shift_tuple(raw) -> tuple[float, float, float]:
    if raw is None or raw == "":
        return (0.0, 0.0, 0.0)
    if isinstance(raw, str):
        parts = raw.replace(",", " ").split()[:3]
        return tuple(float(x) for x in parts) if len(parts) == 3 else (0.0, 0.0, 0.0)
    seq = tuple(float(x) for x in raw)
    return seq[:3] if len(seq) >= 3 else (0.0, 0.0, 0.0)


def bse_htransform_card_details(
    *,
    coarse_grid=None,
    coarse_shift=(0.0, 0.0, 0.0),
    fine_grid=None,
    fine_shift=(0.0, 0.0, 0.0),
    target: tuple[str, str] | None = None,
    rank_records=(),
    quality_records=(),
    extra: Sequence[tuple[str, str]] = (),
) -> list[tuple[str, str]]:
    """Shared abbreviated H-transform card rows for normal BSE and exciton_bands."""
    details: list[tuple[str, str]] = []
    cg = _parse_grid_tuple(coarse_grid)
    fg = _parse_grid_tuple(fine_grid)
    if cg is not None:
        details.append(("coarse grid", grid_shift_text(
            cg, _parse_shift_tuple(coarse_shift), n_k=cg[0] * cg[1] * cg[2],
        )))
    if fg is not None:
        details.append(("fine grid", grid_shift_text(
            fg, _parse_shift_tuple(fine_shift), n_k=fg[0] * fg[1] * fg[2],
        )))
    if target is not None:
        details.append((str(target[0]), str(target[1])))
    for receipt in rank_records:
        details.extend(galerkin_rows(receipt, include_selection=False))
    for receipt in quality_records:
        details.extend(locality_rows(receipt, coarse_grid=cg))
    for k, v in extra:
        details.append((str(k), str(v)))
    return details


def emit_bse_htransform_card(
    *,
    coarse_grid=None,
    coarse_shift=(0.0, 0.0, 0.0),
    fine_grid=None,
    fine_shift=(0.0, 0.0, 0.0),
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
        coarse_grid=coarse_grid, coarse_shift=coarse_shift,
        fine_grid=fine_grid, fine_shift=fine_shift,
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
    from common.deck_toml import deck_display_rows, is_toml_deck
    try:
        with open(str(input_file), encoding="utf-8", errors="replace") as stream:
            text = stream.read()
    except OSError:
        return []
    if is_toml_deck(str(input_file), text):
        try:
            return deck_display_rows(str(input_file), sections=("system", "bse", "expert"))
        except (OSError, ValueError):
            return []
    lines = text.splitlines()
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


def _git_commondir(git_dir: Path) -> Path | None:
    cd = git_dir / "commondir"
    if not cd.is_file():
        return None
    raw = cd.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None
    p = Path(raw)
    return (p if p.is_absolute() else (git_dir / p)).resolve()


@functools.lru_cache(maxsize=1)
def _lorrax_rev8() -> str | None:
    """Short 8-char git revision without spawning subprocesses, or ``None``."""
    try:
        from runtime.source_closure import checkout_version
        ver = checkout_version()
        if isinstance(ver, str):
            m = re.search(r"\b([0-9a-fA-F]{8,40})\b", ver)
            if m:
                return m.group(1)[:8].lower()
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        here = Path(__file__).resolve()
        git_entry = None
        for parent in tuple(here.parents)[:5]:
            cand = parent / ".git"
            if cand.exists():
                git_entry = cand
                break
        if git_entry is None:
            return None
        if git_entry.is_file():
            first = git_entry.read_text(encoding="utf-8", errors="replace").strip()
            if not first.startswith("gitdir:"):
                return None
            raw = first.split(":", 1)[1].strip()
            git_dir = Path(raw)
            if not git_dir.is_absolute():
                git_dir = (git_entry.parent / git_dir).resolve()
        else:
            git_dir = git_entry
        head = (git_dir / "HEAD").read_text(encoding="utf-8", errors="replace").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            for base in (git_dir, _git_commondir(git_dir)):
                if base is None:
                    continue
                ref_file = base / ref
                if ref_file.is_file():
                    oid = ref_file.read_text(encoding="utf-8", errors="replace").strip()
                    if re.fullmatch(r"[0-9a-fA-F]{8,40}", oid):
                        return oid[:8].lower()
                packed = base / "packed-refs"
                if packed.is_file():
                    for ln in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                        parts = ln.strip().split()
                        if len(parts) >= 2 and parts[1] == ref and re.fullmatch(r"[0-9a-fA-F]{8,40}", parts[0]):
                            return parts[0][:8].lower()
            return None
        if re.fullmatch(r"[0-9a-fA-F]{8,40}", head):
            return head[:8].lower()
    except (OSError, ValueError):
        return None
    return None


def lorrax_dat_header(kind: str, details: str = "", *, comment: str = "# ") -> str:
    """Uniform top provenance line for LORRAX-native ``.dat`` outputs."""
    rev = _lorrax_rev8()
    tag = f"LORRAX 1.0 ({rev})" if rev else "LORRAX 1.0"
    tail = f" | {details}" if details else ""
    return f"{comment}{tag} | {kind}{tail}"


def qp_energy_source_text(args) -> str:
    """Transparent resolved QP energy source string for BSE / exciton-band METHOD blocks."""
    qp_rot = getattr(args, "qp_rotations", None)
    eqp = getattr(args, "eqp", None)
    auto = bool(getattr(args, "eqp_auto", False))
    suffix = " (auto)" if auto else ""
    if qp_rot:
        base = os.path.basename(str(qp_rot))
        if "sigma" in base.lower():
            return f"{base} /qp_rotations{suffix}"
        return f"{base} (QP-rotated{', auto' if auto else ''})"
    if eqp:
        return f"{os.path.basename(str(eqp))}{suffix}"
    return "DFT (unshifted)"


def bse_method_rows(args, *, kgrid_coarse=None, kgrid_fine=None,
                    kshift_fine=(0.0, 0.0, 0.0)) -> list[tuple[str, str]]:
    """Combined METHOD block for ``bse.bse_jax`` (physics + essential user settings)."""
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
    if include_w and kernel_name in ("singlet", "triplet"):
        calc = f"{calc} ({kernel_name})"
    if use_tda:
        solver_desc = "Davidson iterative diagonalization"
    elif full_solver == "davidson":
        solver_desc = "structure-preserving Davidson iterative diagonalization"
    else:
        solver_desc = "dense structure-preserving diagonalization"
    cg = _parse_grid_tuple(kgrid_coarse)
    fg = _parse_grid_tuple(kgrid_fine)
    rows: list[tuple[str, str]] = [("calculation", calc)]
    if fg is not None:
        co_s = f"{cg[0]}x{cg[1]}x{cg[2]} -> " if cg is not None else "to "
        rows.append(("interpolation", f"{co_s}{fg[0]}x{fg[1]}x{fg[2]} via H-transform (Wu et al., 2025)"))
    rows.extend([
        ("solver", solver_desc),
        ("QP energies", qp_energy_source_text(args)),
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
    rows.append(("band window", f"{int(args.n_val)}v x {int(args.n_cond)}c"))
    if fg is not None:
        rows.append(("fine k-grid", grid_shift_text(fg, _parse_shift_tuple(kshift_fine))))
    write_eigs = getattr(args, "write_eigs", None)
    w_txt = ""
    if write_eigs is not None:
        w_n = "all" if int(write_eigs) < 0 else str(int(write_eigs))
        w_txt = f" (write {w_n} eigenvectors)"
    rows.append(("eigenvalues", f"{int(args.n_eig)}{w_txt}"))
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
    return [
        ("calculation", formalism),
        ("Q-path", qpath_summary),
        ("exchange V_Q", exch_desc),
        ("direct W", direct_desc),
        ("solver", solver_desc),
        ("QP energies", qp_energy_source_text(args)),
    ]


_EXB_VERBOSE_ONLY_PARAM_NAMES = frozenset({
    "--vq-mode",
    "full_bse",
    "full_bse_solver",
    "solver",
    "davidson_tol_mev",
    "davidson_precond",
    "solver_max_iter",
    "davidson_m_max",
    "full_bse_instability",
    "--q-per-segment",
    "band_degeneracy",
    "--refit-window",
    "--cert-grade",
    "--no-plot",
})


def exb_parameter_rows(
    args,
    *,
    source,
    compact: bool = False,
    qpath_summary: str | None = None,
    kgrid_fine=None,
) -> list[ParameterRow]:
    """Compact 3-column PARAMETERS rows for ``bse.exciton_bands``.

    When ``compact=True`` (default non-verbose ``exciton_bands.out``), untouched
    internal/solver defaults are omitted while user overrides and key physics
    rows (``band_window``, ``Q-path``, ``kgrid_fine``, ``number_eigenvalues``,
    ``eqp_corrections``) remain upfront.  ``compact=False`` (default) returns
    every row for verbose logs and existing direct callers.
    """
    full_bse = bool(getattr(args, "full_bse", False))
    full_solver = str(getattr(args, "full_solver", "davidson"))
    is_dense = full_bse and full_solver == "dense"
    vq_mode = str(getattr(args, "vq_mode", "interp"))
    rows: list[ParameterRow] = [
        ParameterRow("band_window", f"{int(args.n_val)}v x {int(args.n_cond)}c",
                     source("number_val_bands_fine", "number_cond_bands_fine")),
    ]
    if qpath_summary:
        rows.append(ParameterRow("Q-path", str(qpath_summary), "deck"))
    fg = _parse_grid_tuple(kgrid_fine)
    if fg is not None:
        kf_src = source("kgrid_fine")
        rows.append(ParameterRow(
            "kgrid_fine", f"{fg[0]}x{fg[1]}x{fg[2]}",
            kf_src if str(kf_src).lower() != "default" else "deck",
        ))
    rows.append(ParameterRow("number_eigenvalues", str(int(args.n_eig)), source("number_eigenvalues")))
    has_qp = bool(getattr(args, "eqp", None) or getattr(args, "qp_rotations", None))
    eqp_src = (
        "auto" if (has_qp and bool(getattr(args, "eqp_auto", False)))
        else source("eqp_corrections", "eqp_co_corrections")
    )
    rows.append(ParameterRow("eqp_corrections", qp_energy_source_text(args), eqp_src))
    rows.extend([
        ParameterRow("--vq-mode", vq_mode, source("--vq-mode")),
        ParameterRow("full_bse", "on" if full_bse else "off (TDA)", source("full_bse")),
    ])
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
        if getattr(args, "davidson_m_max", None) is not None:
            rows.append(ParameterRow(
                "davidson_m_max", str(int(args.davidson_m_max)), source("davidson_m_max"),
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
    rows.append(ParameterRow(
        "--no-plot", "on" if bool(getattr(args, "no_plot", False)) else "off",
        source("--no-plot"),
    ))
    if compact:
        rows = [
            r for r in rows
            if str(r.source).lower() != "default" or r.name not in _EXB_VERBOSE_ONLY_PARAM_NAMES
        ]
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
    "lorrax_dat_header",
    "oscillator_lines",
    "path_node_lines",
    "qp_energy_source_text",
    "qpath_label_string",
    "spectrum_rows",
    "window_direct_gap",
]
