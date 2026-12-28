"""psp/pseudos.py — Pseudopotential loading, element lookup, atom assignments.

Extracted from get_DFT_mtxels.py to give a clean, minimal entry point
for any code that needs pseudopotentials.
"""
from __future__ import annotations

from collections import OrderedDict
import glob
import os
import re
from dataclasses import dataclass

import numpy as np

from common.log import get_logger, message

log = get_logger(__name__)

# Process-local bounded LRU cache of parsed & normalized UPF dataclasses (pure
# host Python/NumPy objects — zero JAX device arrays), keyed by
# (abspath, st_mtime_ns, st_size, st_ino).
_UPF_PARSE_CACHE_MAX = 64
_UPF_PARSE_CACHE: OrderedDict[tuple[str, int, int, int], tuple[str, object]] = OrderedDict()


def clear_upf_cache() -> None:
    """Clear the process-local parsed UPF cache."""
    _UPF_PARSE_CACHE.clear()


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
            abs_path = os.path.abspath(upf_file)
            st = os.stat(abs_path)
            cache_key = (abs_path, st.st_mtime_ns, st.st_size, st.st_ino)
            cached = _UPF_PARSE_CACHE.get(cache_key)
            if cached is not None:
                _UPF_PARSE_CACHE.move_to_end(cache_key)
                element, pseudo = cached
            else:
                pseudo = load_upf(abs_path)
                pseudo = normalize_dataclass(pseudo)
                setattr(pseudo, "_source_path", abs_path)
                element = pseudo.pp_header.element.strip()
                _UPF_PARSE_CACHE[cache_key] = (element, pseudo)
                if len(_UPF_PARSE_CACHE) > _UPF_PARSE_CACHE_MAX:
                    _UPF_PARSE_CACHE.popitem(last=False)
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
    input_dir: str | None = None,
    *,
    mesh=None,
    allow_fallback: bool = True,
    fallback_dirs: tuple[str, ...] | list[str] | None = None,
    return_source: bool = True,
    return_searched: bool = False,
    stage: str = "psp.load_pseudopotentials",
):
    """Discover and parse ``*.upf`` on rank 0 once and broadcast to all ranks.

    Avoids P-way Lustre/CFS directory scans and repeated XML parsing across
    MPI ranks.  When ``fallback_dirs`` is provided, searches those directories
    in order if ``pseudo_dir`` contains no ``*.upf`` files; otherwise, when
    ``allow_fallback=True``, falls back to ``<input_dir>/../qe/scf`` and
    ``<input_dir>/../qe/nscf``.

    Returns ``(pseudos, pseudo_source, searched)`` when ``return_searched=True``,
    ``(pseudos, pseudo_source)`` when ``return_source=True`` (default), or
    ``pseudos`` otherwise.
    """
    import pickle
    from file_io.commit_state import rank0_read_payload

    pdir = os.fspath(pseudo_dir)
    idir = os.fspath(input_dir) if input_dir is not None else pdir

    def _read():
        searched = [pdir]
        src = os.path.abspath(pdir)
        ps = load_pseudopotentials(pdir)
        if not ps:
            if fallback_dirs is not None:
                fallbacks = tuple(os.fspath(d) for d in fallback_dirs)
            elif allow_fallback:
                fallbacks = (
                    os.path.join(idir, "..", "qe", "scf"),
                    os.path.join(idir, "..", "qe", "nscf"),
                )
            else:
                fallbacks = ()
            for fallback in fallbacks:
                searched.append(fallback)
                ps = load_pseudopotentials(fallback)
                if ps:
                    src = os.path.abspath(fallback)
                    log.debug(f"Found pseudopotentials in {fallback}")
                    break
        return pickle.dumps(ps), src, searched

    raw_ps, pseudo_source, searched = rank0_read_payload(
        pdir, stage=stage, read=_read, mesh=mesh,
    )
    ps = pickle.loads(raw_ps)
    if return_searched:
        return ps, pseudo_source, searched
    if return_source:
        return ps, pseudo_source
    return ps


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


def upf_input_note(pseudo) -> str:
    """Compact UPF summary for the upfront INPUT FILES card: ``Z_val = 14, SOC = True, NLCC = yes``."""
    from psp.radial.build_projectors_qe import pseudo_has_j_channels
    hdr = pseudo.pp_header
    has_soc = bool(pseudo_has_j_channels(pseudo))
    nlcc = "yes" if getattr(pseudo, "pp_nlcc", None) is not None else "no"
    return f"Z_val = {float(hdr.z_valence):g}, SOC = {has_soc}, NLCC = {nlcc}"
