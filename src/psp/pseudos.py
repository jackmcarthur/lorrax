"""psp/pseudos.py — Pseudopotential loading, element lookup, atom assignments.

Extracted from get_DFT_mtxels.py to give a clean, minimal entry point
for any code that needs pseudopotentials.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np

from common.log import get_logger, message

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Periodic table
# ---------------------------------------------------------------------------

_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
    "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
    "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
    "Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
    "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Fl Lv Ts Og"
).split()


def symbol_to_Z(symbol: str) -> int | None:
    """Element symbol → atomic number, or None if not found."""
    try:
        return _SYMBOLS.index(symbol.strip().capitalize()) + 1
    except ValueError:
        return None


# Backwards-compatible alias
_symbol_to_Z = symbol_to_Z


# ---------------------------------------------------------------------------
# PSP loading
# ---------------------------------------------------------------------------

def load_pseudopotentials(work_dir: str = ".") -> dict:
    """Load all *.upf pseudopotential files from a directory.

    Returns dict mapping element symbol → parsed UPF object.
    """
    from psp.upf.load_upf import load_upf
    from psp.upf.normalize import normalize_dataclass

    upf_files = glob.glob(os.path.join(work_dir, "*.upf"))
    if not upf_files:
        upf_files = glob.glob(os.path.join(work_dir, "*.UPF"))
    if not upf_files:
        log.info(f"No pseudopotentials (*.upf) found in {work_dir}")
        return {}

    pseudos = {}
    for upf_file in sorted(upf_files):
        try:
            pseudo = load_upf(upf_file)
            pseudo = normalize_dataclass(pseudo)
            setattr(pseudo, "_source_path", upf_file)
            element = pseudo.pp_header.element.strip()
            pseudos[element] = pseudo
        except Exception as e:
            log.warning(
                f"failed to load {os.path.basename(upf_file)}: {e}",
                extra=message(id="pseudo_load_failed",
                              found=(os.path.basename(upf_file), str(e)),
                              fix="check that the file is a valid UPF v2 pseudopotential"))
    return pseudos


def load_pseudopotentials_agreed(
    pseudo_dir: str,
    *,
    mesh=None,
    fallback_dirs: tuple[str, ...] | list[str] = (),
    stage: str = "psp.load_pseudopotentials",
    return_source: bool = False,
):
    """Discover and parse ``*.upf`` on rank 0 once and broadcast to all ranks.

    Avoids ``P``-rank Lustre MDS directory storms by running
    :func:`load_pseudopotentials` strictly on rank 0 via
    :func:`file_io.commit_state.rank0_read_payload` and broadcasting the
    parsed objects to peer ranks.
    """
    import pickle
    from file_io.commit_state import rank0_read_payload

    def _read():
        src = os.path.abspath(pseudo_dir)
        ps = load_pseudopotentials(pseudo_dir)
        if not ps and fallback_dirs:
            for fallback in fallback_dirs:
                ps = load_pseudopotentials(fallback)
                if ps:
                    src = os.path.abspath(fallback)
                    log.debug(f"Found pseudopotentials in {fallback}")
                    break
        return pickle.dumps(ps), src

    raw_ps, pseudo_source = rank0_read_payload(
        pseudo_dir, stage=stage, read=_read, mesh=mesh,
    )
    loaded = pickle.loads(raw_ps)
    return (loaded, pseudo_source) if return_source else loaded


# gaunt_pp (breit_salvage/gaunt_pp/build_correction.py) writes this line into
# PP_INFO of every UPF whose PP_DIJ it changed.
_GAUNT_STAMP = re.compile(r"Modified by gaunt_pp on (\S+): variant '([^']+)'")


def _pp_info_text_from_file(path: str) -> str:
    """The raw PP_INFO body of the UPF at ``path`` (text up to ``</PP_INFO>``)."""
    lines = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "</PP_INFO>" in line:
                break
            lines.append(line)
    return "".join(lines)


def gaunt_stamp(pseudo) -> str | None:
    """The gaunt_pp variant a UPF was corrected with, or None if unstamped.

    A gaunt_pp UPF carries the frozen-core Gaunt exchange as a full 2×2 ΔD
    per (ℓ, j) channel added to PP_DIJ, and says so in PP_INFO::

        Modified by gaunt_pp on 2026-11-10: variant 'gaunt_core_so'.

    Parameters
    ----------
    pseudo : parsed UPF object (:func:`load_pseudopotentials`).  PP_INFO is
        read from ``pseudo.pp_info.value`` (the loader keeps the text before
        PP_INPUTFILE); when the stamp is not found there and the object
        carries ``_source_path``, the file's raw PP_INFO is searched too.

    Returns
    -------
    str or None
        The variant as written (``'gaunt_core_so'``, ``'gaunt_core_full'``,
        ``'gaunt_coreval_so'``, ``'gaunt_coreval_full'``), or None.
    """
    info = getattr(getattr(pseudo, "pp_info", None), "value", None) or ""
    m = _GAUNT_STAMP.search(info)
    if m is None:
        path = getattr(pseudo, "_source_path", None)
        if path and os.path.isfile(path):
            m = _GAUNT_STAMP.search(_pp_info_text_from_file(path))
    return m.group(2) if m is not None else None


# ---------------------------------------------------------------------------
# Atom ↔ pseudopotential assignment
# ---------------------------------------------------------------------------

@dataclass
class AtomPP:
    index: int
    atomic_number: int
    element: str
    position: np.ndarray
    pseudo: object | None


def build_atom_pp_assignments(
    atom_positions: np.ndarray,
    atom_types: np.ndarray,
    pseudos: dict,
) -> list[AtomPP]:
    """Map each atom in the cell to its pseudopotential."""
    z_to_pseudo: dict[int, object] = {}
    for element, pseudo in pseudos.items():
        Z = symbol_to_Z(element)
        if Z is not None:
            z_to_pseudo[Z] = pseudo

    assignments = []
    for i in range(atom_positions.shape[0]):
        Z = int(atom_types[i])
        pseudo = z_to_pseudo.get(Z)
        elem = (getattr(pseudo.pp_header, "element", str(Z)).strip()
                if pseudo is not None else str(Z))
        assignments.append(AtomPP(
            index=i, atomic_number=Z, element=elem,
            position=atom_positions[i], pseudo=pseudo))
    return assignments


def print_atomic_structure(wfn, pseudos: dict) -> None:
    """Print compact structure summary and pseudopotential table."""
    log.info(f"\nStructure: nat={wfn.nat}, volume={wfn.cell_volume:.4f} bohr³, "
          f"alat={wfn.alat:.6f} bohr")
    if not pseudos:
        log.info("Pseudopotentials: none found\n")
        return
    log.info("Pseudopotentials:")
    log.info(f"  {'Elem':<6} {'Z_val':>5} {'n_proj':>6}  file")
    for element, pseudo in pseudos.items():
        n_proj = pseudo.pp_header.number_of_proj
        z_val = pseudo.pp_header.z_valence
        fname = os.path.basename(getattr(pseudo, "_source_path", ""))
        log.info(f"  {element:<6} {z_val:>5} {n_proj:>6}  {fname}")
    log.info("")


def _generator_tag(pseudo) -> str:
    """Short (≤15 char) generator/set tag for the report block, or "".

    Derived from PP_HEADER's ``generated`` attribute and the free-text
    PP_INFO body.  Only patterns this repo's staged sets actually carry
    are recognized (ONCVPSP with or without an adjacent version number;
    the PseudoDojo token); anything else yields "" and the tag is simply
    omitted — a guess here would be provenance fiction.
    """
    hdr = getattr(pseudo, "pp_header", None)
    info = getattr(getattr(pseudo, "pp_info", None), "value", None) or ""
    text = f"{getattr(hdr, 'generated', None) or ''} {info[:4000]}"
    m = re.search(r"ONCVPSP[-\s]*v?(\d+\.\d+\.\d+)", text)
    if m is None and "ONCVPSP" in text:
        # ONCVPSP's own PP_INFO prose puts the number two lines below the
        # name ("... version 3.3.0 08/16/2017 by D. R. Hamann").
        m = re.search(r"version\s+(\d+\.\d+\.\d+)", text)
        if m is None:
            return "ONCVPSP"
    if m is not None:
        return f"ONCVPSP-{m.group(1)}"[:15]
    if "PseudoDojo" in text:
        return "PseudoDojo"
    return ""


def pseudo_summary_lines(pseudos: dict) -> list[str]:
    """:func:`pseudo_summary_rows` as ``element   summary`` lines (two-space
    indent, the element padded to 15); ``(none loaded)`` without a file."""
    rows = pseudo_summary_rows(pseudos)
    if not rows:
        return ["  (none loaded)"]
    return [f"  {element:<15} {text}" for element, text in rows]


def pseudo_summary_rows(pseudos: dict) -> list[tuple[str, str]]:
    """ONE ``(element, summary)`` row per species for the SYSTEM block.

        ("Si", "Si.upf, scalar-relativistic, z_val 4, NLCC yes (ONCVPSP-3.3.0)")

    The SR/FR verdict follows the projector policy (radial/
    build_projectors_qe.pseudo_has_j_channels): a beta carrying an
    explicit jjj is what makes a file j-resolved — the PP_HEADER
    ``relativistic``/``has_so`` attributes are advisory, so when they
    disagree with the betas the disagreement is printed and the betas
    win.  The trailing parenthetical is :func:`_generator_tag`, omitted
    when nothing recognizable is in the file.
    """
    from psp.radial.build_projectors_qe import pseudo_has_j_channels

    rows: list[tuple[str, str]] = []
    for element in sorted(pseudos):
        pseudo = pseudos[element]
        hdr = pseudo.pp_header
        fname = os.path.basename(getattr(pseudo, "_source_path", "?"))
        has_j = pseudo_has_j_channels(pseudo)
        rel_attr = getattr(hdr, "relativistic", None)
        rel_attr = getattr(rel_attr, "value", rel_attr)  # enum → str
        kind = "fully-relativistic" if has_j else "scalar-relativistic"
        header_says_full = str(rel_attr).strip().lower() == "full"
        if header_says_full != has_j and rel_attr is not None:
            kind += f' [header relativistic="{rel_attr}"; beta channels win]'
        nlcc = "yes" if getattr(pseudo, "pp_nlcc", None) is not None else "no"
        tag = _generator_tag(pseudo)
        rows.append((str(element),
                     f"{fname}, {kind}, z_val {float(hdr.z_valence):g}, "
                     f"NLCC {nlcc}" + (f" ({tag})" if tag else "")))
    return rows


def upf_input_note(pseudo) -> str:
    """Compact UPF summary for the upfront INPUT FILES card: ``Z_val = 14, SOC = True, NLCC = yes``."""
    from psp.radial.build_projectors_qe import pseudo_has_j_channels
    hdr = pseudo.pp_header
    has_soc = bool(pseudo_has_j_channels(pseudo))
    nlcc = "yes" if getattr(pseudo, "pp_nlcc", None) is not None else "no"
    return f"Z_val = {float(hdr.z_valence):g}, SOC = {has_soc}, NLCC = {nlcc}"
