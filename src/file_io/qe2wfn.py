"""Direct parallel Quantum ESPRESSO ``*.save/`` to BerkeleyGW ``WFN.h5`` converter.

Replaces the serial ``pw2bgw.x`` -> binary ``WFN`` -> ``wfn2hdf.x`` -> ``WFN.h5``
chain with a single streaming, MPI-IO-parallel converter that writes the exact
BerkeleyGW HDF5 ``WFN.h5`` schema (version 1) directly from QE's HDF5
(``wfc*.hdf5`` / ``charge-density.hdf5``) OR legacy Fortran unformatted binary
(``wfc*.dat`` / ``charge-density.dat``) saves and ``data-file-schema.xml``.

Backends (``--backend``)
------------------------
- ``auto`` (default): uses ``posix-direct`` (4 MiB-aligned contiguous HDF5 +
  zero-copy ``O_DIRECT`` parallel streaming, bypassing Linux VFS single-inode
  ``i_rwsem`` serialization for 5–14 GB/s on 1 Perlmutter node) when running
  with ``--workers > 1`` (zero-MPI single-node multiprocessing straight from
  LORRAX's ``.venv``!) or under ``mpi4py``; falls back cleanly to LORRAX native
  :class:`file_io.slab_io.SlabIO` on square multi-rank JAX meshes, ``h5py-mpio``
  (independent MPI-IO), or ``h5py-serial`` for single-rank runs.
- ``posix-direct``: force aligned contiguous HDF5 + parallel ``O_DIRECT`` streaming.
- ``slabio``: force LORRAX native ``SlabIO`` / PHDF5 backend.
- ``h5py-mpio``: force ``h5py(driver="mpio")`` independent MPI-IO backend.
- ``h5py-serial``: force single-process ``h5py`` backend.

CLI usage
---------
    python -m file_io.qe2wfn \\
        --save-dir path/to/prefix.save \\
        --out path/to/WFN.h5 \\
        [--backend auto|posix-direct|slabio|h5py-mpio|h5py-serial] \\
        [--workers 32] \\
        [--kgrid nk1 nk2 nk3] [--kshift dk1 dk2 dk3] \\
        [--nbnd N] [--real-or-complex 2] [--symm-type cubic] \\
        [--chunk-mb 256] [--verify-norm] [--copy-schema] \\
        [--log-file path/to/qe2wfn.log] [--quiet]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import math
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
from typing import Sequence, TYPE_CHECKING
import xml.etree.ElementTree as ET

# runtime before numpy: sets OPENBLAS_THREAD_TIMEOUT once (runtime.blas_env; pure stdlib, zero JAX).
import runtime  # noqa: F401

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    h5py = np = open_h5_settled = prestripe_new_file = _LAZY

_DEPS_LOADED = False
_SLABIO_INITIALIZED_RUNTIME = False


def _load_deps() -> None:
    """Defer heavy numpy/h5py imports until conversion or metadata helpers run."""
    global _DEPS_LOADED, h5py, np, open_h5_settled, prestripe_new_file
    if _DEPS_LOADED:
        return
    import h5py as _h5py
    import numpy as _np
    from .commit_state import (
        open_h5_settled as _open_h5_settled,
        prestripe_new_file as _prestripe_new_file,
    )
    h5py = _h5py
    np = _np
    open_h5_settled = _open_h5_settled
    prestripe_new_file = _prestripe_new_file
    _DEPS_LOADED = True


def _copy_schema_atomic(src_schema: str | os.PathLike[str], out_resolved: Path) -> None:
    """Atomically install ``data-file-schema.xml`` beside ``out_resolved``.

    Replaces any stale XML so regenerated WFNs never pair with outdated
    symmetry metadata, while safely skipping when ``src`` and ``dst`` resolve
    to the same file.
    """
    src = Path(src_schema).resolve()
    dst = (out_resolved.parent / "data-file-schema.xml").resolve()
    if src == dst:
        return
    tmp = dst.parent / f".data-file-schema.xml.{os.getpid()}.tmp"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            if os.path.lexists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise

__all__ = [
    "BACKENDS",
    "HybridMetadata",
    "QEMetadata",
    "PreflightReport",
    "ConvertResult",
    "atomic_number",
    "build_gspace_components",
    "build_parser",
    "cli_main",
    "parse_qe_save",
    "preflight_qe_save",
    "qe_ft_to_bgw_tnp",
    "qe_save_to_wfn_h5",
    "unfold_gamma_only_gvecs",
    "main",
]

BACKENDS: tuple[str, ...] = ("auto", "posix-direct", "slabio", "h5py-mpio", "h5py-serial")
DEFAULT_CHUNK_MB: float = 256.0
_MAX_DIRECT_AUTO_CHUNK_MB: float = 1024.0
_MIN_AUTO_CHUNK_MB: float = 16.0
_DIRECT_ALIGN_BYTES: int = 4096
_H5_LARGE_ALIGN_BYTES: int = 4 << 20
_H5_LARGE_ALIGN_THRESHOLD: int = 16 << 20

# ---------------------------------------------------------------------------
# Periodic table (Z = 1..118) — matches QE Modules/atom.f90 / upflib
# ---------------------------------------------------------------------------

_ELEMENTS: tuple[str, ...] = (
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
_SYMBOL_TO_Z: dict[str, int] = {sym: z for z, sym in enumerate(_ELEMENTS, start=1)}

_TWO_PI = 2.0 * math.pi
_EPS6 = 1.0e-6
_EPS8 = 1.0e-8
_WFN_HDF5_VERSION = 1


def atomic_number(species_name: str) -> int:
    """Resolve a QE atomic species label (e.g. ``'Mo'``, ``'Fe1'``, ``'Ni_up'``) to Z."""
    raw = str(species_name).strip()
    if not raw:
        raise ValueError("Empty atomic species name in QE XML.")
    exact = _SYMBOL_TO_Z.get(raw.capitalize())
    if exact is not None:
        return exact
    match = re.match(r"([A-Za-z]+)", raw)
    if match:
        letters = match.group(1)
        if len(letters) >= 2:
            two = _SYMBOL_TO_Z.get(letters[:2].capitalize())
            if two is not None:
                return two
        one = _SYMBOL_TO_Z.get(letters[:1].capitalize())
        if one is not None:
            return one
    raise ValueError(f"Cannot resolve QE atomic species label {species_name!r} to an atomic number.")


# ---------------------------------------------------------------------------
# Metadata containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HybridMetadata:
    """Hybrid / exact-exchange parameters parsed from QE ``<output><dft><hybrid>``."""

    nq: tuple[int, int, int]
    ecutfock_ry: float
    exx_fraction: float
    screening_parameter: float | None
    exxdiv_treatment: str
    x_gamma_extrapolation: bool
    ecutvcut_ry: float | None


@dataclass(frozen=True)
class QEMetadata:
    """Complete parsed QE ``data-file-schema.xml`` metadata needed to build ``WFN.h5``."""

    save_dir: str
    schema_path: str
    schema_sha256: str

    # Crystal
    alat: float
    blat: float
    celvol: float
    recvol: float
    avec: np.ndarray            # (3, 3) float64 — rows a1, a2, a3 in units of alat
    bvec: np.ndarray            # (3, 3) float64 — rows b1, b2, b3 in units of 2*pi/alat
    adot: np.ndarray            # (3, 3) float64 — bohr^2
    bdot: np.ndarray            # (3, 3) float64 — bohr^-2
    nat: int
    atyp: np.ndarray            # (nat,) int32
    apos: np.ndarray            # (nat, 3) float64 — Cartesian in units of alat
    ibrav: int

    # Symmetry
    ntran: int
    cell_symmetry: int          # 0 = cubic, 1 = hexagonal
    mtrx: np.ndarray            # (48, 3, 3) int32 (padded, identity first)
    tnp: np.ndarray             # (48, 3) float64 (padded, BGW 2*pi*tau convention)
    sym_time_rev: np.ndarray    # (ntran,) bool

    # G-space
    fft_grid: np.ndarray        # (3,) int32
    ecutrho: float              # Ry
    ngm_xml: int                # <output><basis_set><ngm> (half-sphere if gamma_only)
    gamma_only: bool

    # K-points & bands
    nspin: int                  # 1 or 2
    nspinor: int                # 1 or 2
    spinorbit: bool
    nrk: int
    nbnd_xml: int               # original bands in QE
    mnband: int                 # bands to write (after optional --nbnd truncation)
    ecutwfc: float              # Ry
    kgrid: np.ndarray           # (3,) int32
    shift: np.ndarray           # (3,) float64
    w: np.ndarray               # (nrk,) float64 (sums to 1)
    rk: np.ndarray              # (nrk, 3) float64 (crystal coords)
    el: np.ndarray              # (nspin, nrk, mnband) float64 (Ry)
    occ: np.ndarray             # (nspin, nrk, mnband) float64
    ifmin: np.ndarray           # (nspin, nrk) int32 (1-based, 0 if empty)
    ifmax: np.ndarray           # (nspin, nrk) int32 (1-based, 0 if empty)
    nelec: float

    # Advanced / provenance metadata parsed from XML
    functional: str
    xc_extensions: tuple[str, ...]
    hybrid: HybridMetadata | None
    assume_isolated: str
    do_magnetization: bool | None
    flavor: int                 # 2 (complex) or 1 (real)


@dataclass(frozen=True)
class PreflightReport:
    """Result of upfront QE ``*.save/`` preflight validation."""

    save_dir: str
    save_format: str            # "hdf5" or "dat"
    charge_density_path: str | None
    n_wfc_files: int
    nrk: int
    nspin: int
    nspinor: int
    nbnd: int
    ng: int
    ngktot: int
    ngkmax: int
    expected_coeffs_bytes: int


@dataclass(frozen=True)
class ConvertResult:
    """Summary returned by :func:`qe_save_to_wfn_h5`."""

    out_path: str
    save_dir: str
    ng: int
    ngktot: int
    ngkmax: int
    coeffs_shape: tuple[int, int, int, int]
    coeffs_bytes: int
    file_bytes: int
    elapsed_s: float
    throughput_gb_s: float
    mpi_size: int
    used_mpio: bool
    max_norm_err: float | None
    metadata: QEMetadata
    backend: str = "h5py-serial"
    save_format: str = "hdf5"


# ---------------------------------------------------------------------------
# Symmetry conversion helpers (matching pw2bgw.f90:827-852 & BGW sort.F90)
# ---------------------------------------------------------------------------

def qe_ft_to_bgw_tnp(rotation: np.ndarray, fractional_translation: np.ndarray) -> np.ndarray:
    """Convert one QE XML symmetry rotation and ``fractional_translation`` to BGW ``tnp``.

    Matches ``pw2bgw.f90`` lines 828-851 verbatim:
    1. ``t2 = inv(rotation) @ ft`` (with ``rotation`` in the raw C-order orientation
       written by QE XML and stored in ``mf_header/symmetry/mtrx``).
    2. Wrap each component into ``[-0.5 + 1e-6, 0.5 + 1e-6)`` using Fortran ``int()``
       truncation toward zero.
    3. Multiply by ``2 * pi``.
    """
    _load_deps()
    mat = np.asarray(rotation, dtype=np.int64)
    ft = np.asarray(fractional_translation, dtype=np.float64)
    if mat.shape != (3, 3) or ft.shape != (3,):
        raise ValueError(
            f"qe_ft_to_bgw_tnp expects rotation (3, 3) and ft (3,), got {mat.shape} and {ft.shape}."
        )
    inv_f = np.linalg.inv(mat.astype(np.float64))
    inv_i = np.rint(inv_f).astype(np.int64)
    eye = np.eye(3, dtype=np.int64)
    if not (np.array_equal(mat @ inv_i, eye) and np.array_equal(inv_i @ mat, eye)):
        raise ValueError(f"Symmetry rotation matrix is not unimodular integer: {mat.tolist()}")
    t2 = inv_i @ ft
    for j in range(3):
        if t2[j] >= _EPS6 + 0.5:
            t2[j] = t2[j] - float(int(t2[j] + 0.5))
        if t2[j] < _EPS6 - 0.5:
            t2[j] = t2[j] - float(int(t2[j] - 0.5))
    return t2 * _TWO_PI


def _ensure_identity_first(
    mtrx: np.ndarray,
    tnp: np.ndarray,
    time_rev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure the identity rotation is at index 0 (BGW ``make_identity_symmetry_first``)."""
    ntran = mtrx.shape[0]
    eye = np.eye(3, dtype=np.int32)
    id_indices = [
        i for i in range(ntran)
        if np.array_equal(mtrx[i], eye) and not bool(time_rev[i])
    ]
    if not id_indices:
        id_indices = [i for i in range(ntran) if np.array_equal(mtrx[i], eye)]
    if not id_indices:
        raise ValueError("Identity operation is missing from QE crystal symmetries.")
    if len(id_indices) > 1:
        raise ValueError(
            f"Duplicate identity operations found in QE crystal symmetries at indices {id_indices}."
        )
    idx = id_indices[0]
    if idx != 0:
        mtrx = mtrx.copy()
        tnp = tnp.copy()
        time_rev = time_rev.copy()
        mtrx[[0, idx]] = mtrx[[idx, 0]]
        tnp[[0, idx]] = tnp[[idx, 0]]
        time_rev[[0, idx]] = time_rev[[idx, 0]]
    return mtrx, tnp, time_rev


def _has_origin_inversion(ntran: int, mtrx: np.ndarray, tnp: np.ndarray) -> bool:
    """Match ``pw2bgw.f90::check_inversion``: -I with zero fractional translation."""
    neg_eye = -np.eye(3, dtype=np.int32)
    for i in range(ntran):
        if np.array_equal(mtrx[i], neg_eye):
            if float(np.sum(np.abs(tnp[i]))) < _EPS6:
                return True
    return False


# ---------------------------------------------------------------------------
# XML parsing
# ---------------------------------------------------------------------------

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(elem: ET.Element | None, name: str) -> ET.Element | None:
    if elem is None:
        return None
    for c in elem:
        if _local(c.tag) == name:
            return c
    return None


def _children(elem: ET.Element | None, name: str) -> list[ET.Element]:
    if elem is None:
        return []
    return [c for c in elem if _local(c.tag) == name]


def _child_text(elem: ET.Element | None, name: str) -> str | None:
    c = _child(elem, name)
    if c is None or c.text is None:
        return None
    return c.text.strip()


def _parse_bool(text: str | None, *, default: bool = False) -> bool:
    if text is None:
        return default
    low = text.strip().lower()
    if low in ("true", ".true.", "1"):
        return True
    if low in ("false", ".false.", "0"):
        return False
    raise ValueError(f"Expected XML boolean true/false, got {text!r}.")


def _parse_floats(text: str | None) -> np.ndarray:
    if text is None or not text.strip():
        return np.empty((0,), dtype=np.float64)
    # Handle occasional Fortran 'D' exponents cleanly.
    return np.fromstring(text.replace("D", "E").replace("d", "e"), sep=" ", dtype=np.float64)


def _compute_cell_symmetry(ibrav: int, symm_type: str) -> int:
    """Match ``pw2bgw.f90`` lines 806-825."""
    st = symm_type.strip().lower()
    if st not in ("cubic", "hexagonal"):
        raise ValueError(f"symm_type must be 'cubic' or 'hexagonal', got {symm_type!r}.")
    if ibrav == 0:
        return 1 if st == "hexagonal" else 0
    ab = abs(int(ibrav))
    if 1 <= ab <= 3 or 6 <= ab <= 14:
        return 0
    if 4 <= ab <= 5:
        return 1
    raise ValueError(f"Unsupported QE bravais_index / ibrav={ibrav}.")


def parse_qe_save(
    save_dir: str | os.PathLike[str],
    *,
    kgrid: Sequence[int] | None = None,
    kshift: Sequence[float] | None = None,
    nbnd: int | None = None,
    symm_type: str = "cubic",
    real_or_complex: int = 2,
) -> QEMetadata:
    """Parse ``data-file-schema.xml`` from a QE ``*.save/`` directory."""
    _load_deps()
    if real_or_complex not in (1, 2):
        raise ValueError(f"real_or_complex must be 1 or 2, got {real_or_complex!r}.")

    save_path = Path(save_dir).expanduser().resolve()
    if not save_path.exists():
        raise FileNotFoundError(
            f"QE save directory does not exist: {save_path} "
            "(check --save-dir path to prefix.save)."
        )
    if not save_path.is_dir():
        raise NotADirectoryError(f"QE save path is not a directory: {save_path}")
    xml_path = save_path / "data-file-schema.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Missing data-file-schema.xml in {save_path}. "
            "Pass the Quantum ESPRESSO prefix.save directory (containing data-file-schema.xml "
            "and wfc*.hdf5 or wfc*.dat)."
        )
    xml_size = int(xml_path.stat().st_size)
    if xml_size == 0:
        raise ValueError(
            f"QE XML schema is empty (0 B): {xml_path}. "
            "The pw.x calculation likely crashed, ran out of walltime, or hit quota before writing XML."
        )

    xml_bytes = xml_path.read_bytes()
    schema_sha256 = hashlib.sha256(xml_bytes).hexdigest()
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        line, col = getattr(exc, "position", (None, None))
        loc = f" at line {line}, column {col}" if line is not None else ""
        raise ValueError(
            f"Malformed or truncated QE XML {xml_path}{loc}: {exc}. "
            "Re-run pw.x to regenerate a complete data-file-schema.xml."
        ) from exc

    inp = _child(root, "input")
    out = _child(root, "output")
    if out is None:
        raise ValueError(f"{xml_path}: missing <output> section.")

    # Algorithmic checks (matching pw2bgw.f90 lines 384-385)
    algo = _child(out, "algorithmic_info")
    if _parse_bool(_child_text(algo, "uspp"), default=False):
        raise ValueError(f"{xml_path}: USPP calculations are not supported by BerkeleyGW WFN.h5.")
    if _parse_bool(_child_text(algo, "paw"), default=False):
        raise ValueError(f"{xml_path}: PAW calculations are not supported by BerkeleyGW WFN.h5.")

    conv = _child(out, "convergence_info")
    wf_collected = _parse_bool(_child_text(conv, "wf_collected"), default=True)
    if not wf_collected:
        raise ValueError(
            f"{xml_path}: <wf_collected> is false; wavefunctions were not collected into {save_path}."
        )

    # Atomic structure & lattice
    struct = _child(out, "atomic_structure")
    if struct is None:
        raise ValueError(f"{xml_path}: missing <output><atomic_structure>.")
    nat = int(struct.attrib["nat"])
    cell = _child(struct, "cell")
    if cell is None:
        raise ValueError(f"{xml_path}: missing <output><atomic_structure><cell>.")
    a1 = _parse_floats(_child_text(cell, "a1"))
    a2 = _parse_floats(_child_text(cell, "a2"))
    a3 = _parse_floats(_child_text(cell, "a3"))
    if a1.shape != (3,) or a2.shape != (3,) or a3.shape != (3,):
        raise ValueError(f"{xml_path}: malformed lattice vectors a1/a2/a3.")
    avec_bohr = np.stack([a1, a2, a3], axis=0).astype(np.float64)
    alat = float(struct.attrib["alat"]) if "alat" in struct.attrib else float(np.linalg.norm(a1))
    blat = _TWO_PI / alat
    celvol = float(abs(np.dot(a1, np.cross(a2, a3))))
    recvol = (8.0 * math.pi ** 3) / celvol
    avec = avec_bohr / alat
    adot = (avec @ avec.T) * (alat ** 2)
    ibrav = int(struct.attrib.get("bravais_index", "0"))

    # Atoms
    pos_grp = _child(struct, "atomic_positions")
    atom_elems = _children(pos_grp, "atom")
    if len(atom_elems) != nat:
        raise ValueError(f"{xml_path}: expected {nat} <atom> elements, found {len(atom_elems)}.")
    if all("index" in a.attrib for a in atom_elems):
        atom_elems = sorted(atom_elems, key=lambda a: int(a.attrib["index"]))
    apos_bohr = np.stack([_parse_floats(a.text) for a in atom_elems], axis=0).astype(np.float64)
    if apos_bohr.shape != (nat, 3):
        raise ValueError(f"{xml_path}: malformed atomic positions shape {apos_bohr.shape}.")
    apos = apos_bohr / alat
    atyp = np.array([atomic_number(a.attrib["name"]) for a in atom_elems], dtype=np.int32)

    # Basis set
    basis = _child(out, "basis_set")
    if basis is None:
        raise ValueError(f"{xml_path}: missing <output><basis_set>.")
    gamma_only = _parse_bool(_child_text(basis, "gamma_only"), default=False)
    ecutwfc_ha = float(_child_text(basis, "ecutwfc"))
    ecutrho_ha = float(_child_text(basis, "ecutrho"))
    ecutwfc = 2.0 * ecutwfc_ha
    ecutrho = 2.0 * ecutrho_ha

    fg = _child(basis, "fft_grid")
    if fg is None:
        raise ValueError(f"{xml_path}: missing <output><basis_set><fft_grid>.")
    fft_grid = np.array(
        [int(fg.attrib["nr1"]), int(fg.attrib["nr2"]), int(fg.attrib["nr3"])],
        dtype=np.int32,
    )
    ngm_text = _child_text(basis, "ngm")
    ngm_xml = int(ngm_text) if ngm_text is not None else 0

    rl = _child(basis, "reciprocal_lattice")
    if rl is None:
        raise ValueError(f"{xml_path}: missing <output><basis_set><reciprocal_lattice>.")
    bvec = np.stack(
        [_parse_floats(_child_text(rl, f"b{i}")) for i in (1, 2, 3)],
        axis=0,
    ).astype(np.float64)
    if bvec.shape != (3, 3):
        raise ValueError(f"{xml_path}: malformed reciprocal_lattice vectors.")
    bdot = (bvec @ bvec.T) * (blat ** 2)

    # Symmetries
    sym_flags_el = _child(inp, "symmetry_flags")
    nosym = _parse_bool(_child_text(sym_flags_el, "nosym"), default=False)
    no_t_rev = _parse_bool(_child_text(sym_flags_el, "no_t_rev"), default=False)
    force_symmorphic = _parse_bool(_child_text(sym_flags_el, "force_symmorphic"), default=False)

    syms_grp = _child(out, "symmetries")
    if syms_grp is None:
        raise ValueError(f"{xml_path}: missing <output><symmetries>.")
    declared_nsym_txt = _child_text(syms_grp, "nsym")
    declared_nsym = int(declared_nsym_txt) if declared_nsym_txt is not None else None

    rot_list: list[np.ndarray] = []
    ft_list: list[np.ndarray] = []
    tr_list: list[bool] = []
    for sym_el in _children(syms_grp, "symmetry"):
        rot_el = _child(sym_el, "rotation")
        if rot_el is None:
            continue
        info_el = _child(sym_el, "info")
        info_kind = (info_el.text or "").strip().lower() if info_el is not None else ""
        if info_kind not in ("", "crystal_symmetry"):
            continue
        vals = _parse_floats(rot_el.text)
        if vals.size != 9:
            raise ValueError(f"{xml_path}: symmetry rotation has {vals.size} entries, expected 9.")
        rot = np.rint(vals.reshape(3, 3)).astype(np.int32)
        ft_el = _child(sym_el, "fractional_translation")
        ft = _parse_floats(ft_el.text) if ft_el is not None else np.zeros(3, dtype=np.float64)
        if ft.shape != (3,):
            raise ValueError(f"{xml_path}: malformed fractional_translation {ft.shape}.")
        tr = _parse_bool(info_el.attrib.get("time_reversal") if info_el is not None else None, default=False)
        rot_list.append(rot)
        ft_list.append(ft)
        tr_list.append(tr)

    if not rot_list:
        raise ValueError(f"{xml_path}: no active crystal_symmetry entries found.")
    if declared_nsym is not None and len(rot_list) != declared_nsym:
        raise ValueError(
            f"{xml_path}: declared nsym={declared_nsym} != {len(rot_list)} crystal_symmetry entries."
        )

    raw_rot = np.stack(rot_list, axis=0)
    raw_ft = np.stack(ft_list, axis=0)
    raw_tr = np.array(tr_list, dtype=bool)

    keep = np.ones(len(rot_list), dtype=bool)
    if nosym:
        eye = np.eye(3, dtype=np.int32)
        id_mask = (
            np.all(raw_rot == eye[None, :, :], axis=(1, 2))
            & (~raw_tr)
            & np.all(np.abs(raw_ft - np.rint(raw_ft)) < _EPS6, axis=1)
        )
        id_rows = np.flatnonzero(id_mask)
        if id_rows.size != 1:
            raise ValueError(f"{xml_path}: nosym=true but found {id_rows.size} identity symmetries.")
        keep[:] = False
        keep[int(id_rows[0])] = True
    else:
        if no_t_rev:
            keep &= ~raw_tr
        if force_symmorphic:
            keep &= np.all(np.abs(raw_ft - np.rint(raw_ft)) < _EPS6, axis=1)

    active_rot = raw_rot[keep]
    active_ft = raw_ft[keep]
    active_tr = raw_tr[keep]
    active_tnp = np.stack(
        [qe_ft_to_bgw_tnp(r, t) for r, t in zip(active_rot, active_ft)],
        axis=0,
    )
    active_rot, active_tnp, active_tr = _ensure_identity_first(active_rot, active_tnp, active_tr)

    ntran = int(active_rot.shape[0])
    if ntran > 48:
        raise ValueError(f"{xml_path}: ntran={ntran} exceeds BerkeleyGW maximum 48.")
    mtrx_pad = np.zeros((48, 3, 3), dtype=np.int32)
    tnp_pad = np.zeros((48, 3), dtype=np.float64)
    mtrx_pad[:ntran] = active_rot
    tnp_pad[:ntran] = active_tnp
    cell_symmetry = _compute_cell_symmetry(ibrav, symm_type)

    # Band structure, spins, k-points, eigenvalues, occupations
    bs = _child(out, "band_structure")
    if bs is None:
        raise ValueError(f"{xml_path}: missing <output><band_structure>.")
    lsda = _parse_bool(_child_text(bs, "lsda"), default=False)
    noncolin = _parse_bool(_child_text(bs, "noncolin"), default=False)
    spinorbit = _parse_bool(_child_text(bs, "spinorbit"), default=False)
    nspinor = 2 if noncolin else 1
    nspin = 2 if (lsda and not noncolin) else 1

    if gamma_only and nspinor == 2:
        raise ValueError(f"{xml_path}: gamma_only=true is incompatible with noncolin/nspinor=2.")
    if real_or_complex == 1:
        if nspin > 1 or nspinor > 1:
            raise ValueError(
                f"real_or_complex=1 (flavor=1) requires nspin=1 and nspinor=1 "
                f"(got nspin={nspin}, nspinor={nspinor})."
            )
        if not _has_origin_inversion(ntran, mtrx_pad, tnp_pad):
            raise ValueError(
                "real_or_complex=1 (flavor=1) requires inversion symmetry about the origin "
                "(mtrx=-I with tnp=0); use real_or_complex=2 for this system."
            )

    if nspin == 2:
        nbnd_up_t = _child_text(bs, "nbnd_up")
        nbnd_dw_t = _child_text(bs, "nbnd_dw")
        nbnd_t = _child_text(bs, "nbnd")
        if nbnd_up_t is not None and nbnd_dw_t is not None:
            nbnd_up = int(nbnd_up_t)
            nbnd_dw = int(nbnd_dw_t)
            if nbnd_up != nbnd_dw:
                raise ValueError(
                    f"{xml_path}: BerkeleyGW WFN.h5 requires nbnd_up == nbnd_dw "
                    f"(got nbnd_up={nbnd_up}, nbnd_dw={nbnd_dw})."
                )
            nbnd_xml = nbnd_up
        elif nbnd_t is not None:
            nbnd_xml = int(nbnd_t)
            nbnd_up = nbnd_dw = nbnd_xml
        else:
            raise ValueError(f"{xml_path}: LSDA XML missing <nbnd_up>/<nbnd_dw> and <nbnd>.")
    else:
        nbnd_t = _child_text(bs, "nbnd")
        if nbnd_t is None:
            raise ValueError(f"{xml_path}: missing <output><band_structure><nbnd>.")
        nbnd_xml = int(nbnd_t)
        nbnd_up = nbnd_dw = nbnd_xml

    if nbnd is not None:
        mnband = int(nbnd)
        if mnband < 1 or mnband > nbnd_xml:
            raise ValueError(f"--nbnd={mnband} out of valid range [1, {nbnd_xml}].")
    else:
        mnband = nbnd_xml

    nelec_t = _child_text(bs, "nelec")
    nelec = float(nelec_t) if nelec_t is not None else 0.0

    # K-grid & shift (CLI override -> output/starting_k_points -> input/k_points_IBZ -> gamma/zeros)
    start_kp = _child(bs, "starting_k_points")
    inp_kp = _child(inp, "k_points_IBZ")
    mp_el = _child(start_kp, "monkhorst_pack")
    if mp_el is None:
        mp_el = _child(inp_kp, "monkhorst_pack")
    has_gamma_tag = (
        _child(start_kp, "gamma") is not None or _child(inp_kp, "gamma") is not None
    )

    if kgrid is not None:
        if len(kgrid) != 3:
            raise ValueError(f"kgrid must have 3 integers, got {kgrid!r}.")
        kgrid_arr = np.array([int(x) for x in kgrid], dtype=np.int32)
        if kshift is not None:
            if len(kshift) != 3:
                raise ValueError(f"kshift must have 3 floats, got {kshift!r}.")
            shift_arr = np.array([float(x) for x in kshift], dtype=np.float64)
        else:
            shift_arr = np.zeros(3, dtype=np.float64)
    else:
        if mp_el is not None:
            kgrid_arr = np.array(
                [int(mp_el.attrib.get(f"nk{i}", 0)) for i in (1, 2, 3)],
                dtype=np.int32,
            )
            xml_shift = np.array(
                [0.5 * float(mp_el.attrib.get(f"k{i}", 0)) for i in (1, 2, 3)],
                dtype=np.float64,
            )
        elif gamma_only or has_gamma_tag:
            kgrid_arr = np.array([1, 1, 1], dtype=np.int32)
            xml_shift = np.zeros(3, dtype=np.float64)
        else:
            kgrid_arr = np.zeros(3, dtype=np.int32)
            xml_shift = np.zeros(3, dtype=np.float64)
        if kshift is not None:
            if len(kshift) != 3:
                raise ValueError(f"kshift must have 3 floats, got {kshift!r}.")
            shift_arr = np.array([float(x) for x in kshift], dtype=np.float64)
        else:
            shift_arr = xml_shift

    ks_list = _children(bs, "ks_energies")
    nrk = len(ks_list)
    if nrk == 0:
        raise ValueError(f"{xml_path}: no <ks_energies> elements found.")
    if gamma_only and nrk != 1:
        raise ValueError(f"{xml_path}: gamma_only=true expected nrk=1, got {nrk}.")

    k_cart = np.empty((nrk, 3), dtype=np.float64)
    wk_xml = np.empty((nrk,), dtype=np.float64)
    el = np.empty((nspin, nrk, mnband), dtype=np.float64)
    occ = np.empty((nspin, nrk, mnband), dtype=np.float64)

    for ik, ks in enumerate(ks_list):
        kp_el = _child(ks, "k_point")
        if kp_el is None:
            raise ValueError(f"{xml_path}: <ks_energies>[{ik}] missing <k_point>.")
        k_vec = _parse_floats(kp_el.text)
        if k_vec.shape != (3,):
            raise ValueError(f"{xml_path}: malformed <k_point> at ik={ik}.")
        k_cart[ik] = k_vec
        wk_xml[ik] = float(kp_el.attrib.get("weight", "0.0"))

        ev_raw = _parse_floats(_child_text(ks, "eigenvalues"))
        oc_raw = _parse_floats(_child_text(ks, "occupations"))
        if nspin == 2:
            need = nbnd_up + nbnd_dw
            if ev_raw.size != need or oc_raw.size != need:
                raise ValueError(
                    f"{xml_path}: LSDA ik={ik} expected {need} eigenvalues/occupations, "
                    f"got {ev_raw.size}/{oc_raw.size}."
                )
            el[0, ik, :] = 2.0 * ev_raw[:mnband]
            el[1, ik, :] = 2.0 * ev_raw[nbnd_up : nbnd_up + mnband]
            occ[0, ik, :] = oc_raw[:mnband]
            occ[1, ik, :] = oc_raw[nbnd_up : nbnd_up + mnband]
        else:
            if ev_raw.size != nbnd_xml or oc_raw.size != nbnd_xml:
                raise ValueError(
                    f"{xml_path}: ik={ik} expected {nbnd_xml} eigenvalues/occupations, "
                    f"got {ev_raw.size}/{oc_raw.size}."
                )
            el[0, ik, :] = 2.0 * ev_raw[:mnband]
            occ[0, ik, :] = oc_raw[:mnband]

    # Exact pw2bgw.f90:964 & 991 conventions:
    # rk = cryst_to_cart(xk, at, -1) = k_cart @ avec.T
    # w  = wk * (nspin * nspinor) / 2.0
    rk = np.ascontiguousarray(k_cart @ avec.T, dtype=np.float64)
    nst = nspin * nspinor
    w = np.ascontiguousarray(wk_xml * (float(nst) / 2.0), dtype=np.float64)

    ifmin = np.zeros((nspin, nrk), dtype=np.int32)
    ifmax = np.zeros((nspin, nrk), dtype=np.int32)
    for ispin in range(nspin):
        for ik in range(nrk):
            occ_idx = np.flatnonzero(occ[ispin, ik] > 0.5)
            if occ_idx.size > 0:
                ifmin[ispin, ik] = int(occ_idx[0]) + 1
                ifmax[ispin, ik] = int(occ_idx[-1]) + 1

    # DFT / hybrid / boundary / magnetization provenance
    dft_el = _child(out, "dft")
    functional = (_child_text(dft_el, "functional") or "").upper()
    xc_ext: list[str] = []
    for tag in ("hybrid", "vdW", "dftU"):
        if _child(dft_el, tag) is not None:
            xc_ext.append(tag)

    hybrid_meta: HybridMetadata | None = None
    hyb_el = _child(dft_el, "hybrid")
    if hyb_el is not None:
        qg = _child(hyb_el, "qpoint_grid")
        nq = (
            (int(qg.attrib.get("nq1", 1)), int(qg.attrib.get("nq2", 1)), int(qg.attrib.get("nq3", 1)))
            if qg is not None else (1, 1, 1)
        )
        ecutfock_t = _child_text(hyb_el, "ecutfock")
        exx_frac_t = _child_text(hyb_el, "exx_fraction")
        scr_t = _child_text(hyb_el, "screening_parameter")
        ecutv_t = _child_text(hyb_el, "ecutvcut")
        hybrid_meta = HybridMetadata(
            nq=nq,
            ecutfock_ry=2.0 * float(ecutfock_t) if ecutfock_t is not None else ecutrho,
            exx_fraction=float(exx_frac_t) if exx_frac_t is not None else 0.0,
            screening_parameter=float(scr_t) if scr_t is not None else None,
            exxdiv_treatment=_child_text(hyb_el, "exxdiv_treatment") or "none",
            x_gamma_extrapolation=_parse_bool(_child_text(hyb_el, "x_gamma_extrapolation"), default=False),
            ecutvcut_ry=2.0 * float(ecutv_t) if ecutv_t is not None else None,
        )

    bc_el = _child(out, "boundary_conditions")
    assume_isolated = _child_text(bc_el, "assume_isolated")
    if not assume_isolated and inp is not None:
        bc_in = _child(inp, "boundary_conditions")
        assume_isolated = _child_text(bc_in, "assume_isolated")
    assume_isolated = (assume_isolated or "none").strip() or "none"

    mag_el = _child(out, "magnetization")
    domag_t = _child_text(mag_el, "do_magnetization")
    do_magnetization = _parse_bool(domag_t) if domag_t is not None else None

    return QEMetadata(
        save_dir=str(save_path),
        schema_path=str(xml_path),
        schema_sha256=schema_sha256,
        alat=alat,
        blat=blat,
        celvol=celvol,
        recvol=recvol,
        avec=avec,
        bvec=bvec,
        adot=adot,
        bdot=bdot,
        nat=nat,
        atyp=atyp,
        apos=apos,
        ibrav=ibrav,
        ntran=ntran,
        cell_symmetry=cell_symmetry,
        mtrx=mtrx_pad,
        tnp=tnp_pad,
        sym_time_rev=active_tr,
        fft_grid=fft_grid,
        ecutrho=ecutrho,
        ngm_xml=ngm_xml,
        gamma_only=gamma_only,
        nspin=nspin,
        nspinor=nspinor,
        spinorbit=spinorbit,
        nrk=nrk,
        nbnd_xml=nbnd_xml,
        mnband=mnband,
        ecutwfc=ecutwfc,
        kgrid=kgrid_arr,
        shift=shift_arr,
        w=w,
        rk=rk,
        el=el,
        occ=occ,
        ifmin=ifmin,
        ifmax=ifmax,
        nelec=nelec,
        functional=functional,
        xc_extensions=tuple(xc_ext),
        hybrid=hybrid_meta,
        assume_isolated=assume_isolated,
        do_magnetization=do_magnetization,
        flavor=int(real_or_complex),
    )


# ---------------------------------------------------------------------------
# G-space generation & gamma_only half-sphere unfolding
# ---------------------------------------------------------------------------

def _sort_gvecs_qe(gvecs: np.ndarray, bvec: np.ndarray) -> np.ndarray:
    """Return permutation sorting Miller indices by ``(round(|G|^2 * 1e8), g1, g2, g3)``."""
    g_cart = gvecs.astype(np.float64) @ np.asarray(bvec, dtype=np.float64)
    tt = np.sum(g_cart * g_cart, axis=-1)
    tt = np.where(tt > _EPS8, tt, 0.0)
    g2_key = np.rint(tt * 1.0e8).astype(np.int64)
    return np.lexsort((gvecs[:, 2], gvecs[:, 1], gvecs[:, 0], g2_key))


def build_gspace_components(
    fft_grid: Sequence[int],
    bvec: np.ndarray,
    blat: float,
    ecutrho: float,
    *,
    expected_ng: int | None = None,
) -> np.ndarray:
    """Build full-sphere charge-density G-vectors matching QE ``recvec_subs.f90::ggen``.

    Uses exact QE bounds ``ni = (nr1 - 1) // 2``, ``nj = (nr2 - 1) // 2``,
    ``nk = (nr3 - 1) // 2`` and cutoff ``|i b1 + j b2 + k b3|^2 <= ecutrho / blat^2``,
    sorted by ``(round(|G|^2 * 1e8), g1, g2, g3)``.
    """
    _load_deps()
    ni = (int(fft_grid[0]) - 1) // 2
    nj = (int(fft_grid[1]) - 1) // 2
    nk = (int(fft_grid[2]) - 1) // 2
    gx = np.arange(-ni, ni + 1, dtype=np.int32)
    gy = np.arange(-nj, nj + 1, dtype=np.int32)
    gz = np.arange(-nk, nk + 1, dtype=np.int32)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    G_all = np.stack([Gx.ravel(), Gy.ravel(), Gz.ravel()], axis=-1)

    bvec_f = np.asarray(bvec, dtype=np.float64)
    g_cart = G_all.astype(np.float64) @ bvec_f
    tt = np.sum(g_cart * g_cart, axis=-1)
    gcutm = float(ecutrho) / (float(blat) ** 2)

    mask = tt <= gcutm
    G_f = G_all[mask]
    tt_f = tt[mask]
    if expected_ng is not None and expected_ng > 0 and G_f.shape[0] != expected_ng:
        # Handle boundary round-off from decimal XML serialization of b1, b2, b3.
        near = tt <= gcutm * (1.0 + 1.0e-10) + 1.0e-10
        G_near = G_all[near]
        tt_near = tt[near]
        if G_near.shape[0] >= expected_ng:
            by_norm = np.argsort(tt_near, kind="mergesort")
            if abs(float(tt_near[by_norm[expected_ng - 1]]) - gcutm) <= 1.0e-6 * max(1.0, gcutm):
                pick = by_norm[:expected_ng]
                G_f = G_near[pick]
                tt_f = tt_near[pick]

    tt_key = np.where(tt_f > _EPS8, tt_f, 0.0)
    g2_key = np.rint(tt_key * 1.0e8).astype(np.int64)
    order = np.lexsort((G_f[:, 2], G_f[:, 1], G_f[:, 0], g2_key))
    return np.ascontiguousarray(G_f[order], dtype=np.int32)


def unfold_gamma_only_gvecs(
    miller_half: np.ndarray,
    bvec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unfold QE ``gamma_only`` half-sphere Miller indices to the full G-sphere.

    Returns ``(miller_full, src_idx, im_sign)``:
    - ``miller_full``: ``(ng_full, 3)`` int32 sorted by ``(|G|^2, g1, g2, g3)``
    - ``src_idx``: ``(ng_full,)`` int64 index into ``miller_half``
    - ``im_sign``: ``(ng_full,)`` float64 in ``{0.0, +1.0, -1.0}`` so that
      ``c_full[:, :, 0] = c_half[:, src_idx, 0]`` and
      ``c_full[:, :, 1] = c_half[:, src_idx, 1] * im_sign`` yields
      ``c(0)`` real, ``c(+G) = c(G)``, ``c(-G) = c(G)*``, preserving norm 1.
    """
    _load_deps()
    mh = np.asarray(miller_half, dtype=np.int32)
    if mh.ndim != 2 or mh.shape[1] != 3:
        raise ValueError(f"Expected MillerIndices shape (ng_half, 3), got {mh.shape}.")

    is_zero = np.all(mh == 0, axis=1)
    z_idx = np.flatnonzero(is_zero)
    nz_idx = np.flatnonzero(~is_zero)
    if z_idx.size > 1:
        raise ValueError(f"Duplicate G=(0,0,0) entries ({z_idx.size}) in gamma_only MillerIndices.")

    miller_unsorted = np.concatenate([mh[z_idx], mh[nz_idx], -mh[nz_idx]], axis=0)
    src_idx = np.concatenate([z_idx, nz_idx, nz_idx], axis=0).astype(np.int64)
    im_sign = np.concatenate([
        np.zeros(z_idx.size, dtype=np.float64),
        np.ones(nz_idx.size, dtype=np.float64),
        -np.ones(nz_idx.size, dtype=np.float64),
    ])

    perm = _sort_gvecs_qe(miller_unsorted, bvec)
    miller_full = np.ascontiguousarray(miller_unsorted[perm], dtype=np.int32)
    src_idx = np.ascontiguousarray(src_idx[perm], dtype=np.int64)
    im_sign = np.ascontiguousarray(im_sign[perm], dtype=np.float64)

    # Guard against malformed input that already contained both +G and -G.
    if miller_full.shape[0] > 1:
        uniq = np.unique(miller_full, axis=0)
        if uniq.shape[0] != miller_full.shape[0]:
            raise ValueError(
                "gamma_only MillerIndices already contains inverted ±G pairs; "
                f"unfolded {miller_full.shape[0]} rows has only {uniq.shape[0]} unique G-vectors."
            )
    return miller_full, src_idx, im_sign


# ---------------------------------------------------------------------------
# Unified QE HDF5 (.hdf5) + Fortran unformatted binary (.dat) readers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _WfcFileSpec:
    """Validated descriptor for one QE wavefunction file (HDF5 or Fortran ``.dat``)."""

    path: str
    fmt: str                # "hdf5" or "dat"
    igwx: int
    nbnd_file: int
    data_offset: int = 0    # .dat byte offset of band 0 Fortran record
    band_rec_stride: int = 0  # .dat byte stride per band record (8 + 16*npol*igwx)


def _read_fortran_record(
    fh,
    expected_bytes: int | None = None,
    *,
    label: str = "Fortran record",
) -> bytes:
    """Read one 4-byte-marker little-endian Fortran unformatted sequential record."""
    head_raw = fh.read(4)
    if len(head_raw) < 4:
        raise ValueError(f"{label}: unexpected EOF reading leading 4-byte Fortran record marker.")
    (reclen,) = struct.unpack("<i", head_raw)
    if reclen < 0:
        raise ValueError(
            f"{label}: invalid negative Fortran record marker ({reclen}); "
            "file is corrupted, big-endian, or uses split >2 GiB subrecords."
        )
    if expected_bytes is not None and reclen != expected_bytes:
        raise ValueError(
            f"{label}: Fortran record length {reclen} B != expected {expected_bytes} B "
            "(wrong format, compiler marker width, or corrupted file)."
        )
    payload = fh.read(reclen)
    if len(payload) < reclen:
        raise ValueError(
            f"{label}: truncated Fortran record (got {len(payload)} B of {reclen} B)."
        )
    tail_raw = fh.read(4)
    if len(tail_raw) < 4:
        raise ValueError(f"{label}: unexpected EOF reading trailing 4-byte Fortran record marker.")
    (tail_len,) = struct.unpack("<i", tail_raw)
    if tail_len != reclen:
        raise ValueError(
            f"{label}: mismatched Fortran record markers (head={reclen} B, tail={tail_len} B)."
        )
    return payload


def _read_charge_density_dat(path: Path) -> tuple[bool, int, np.ndarray]:
    """Read & validate QE ``charge-density.dat`` (matches ``Modules/io_base.f90::write_rhog``)."""
    fsize = int(path.stat().st_size)
    if fsize == 0:
        raise ValueError(f"{path}: file is empty (0 B); QE charge density was not written.")
    with open(path, "rb") as fh:
        # Record 1: gamma_only (LOGICAL i4), ngm_g (i4), nspin (i4)
        rec1 = _read_fortran_record(fh, 12, label=f"{path} header")
        gamma_int, ngm_g, nspin_cd = struct.unpack("<3i", rec1)
        if ngm_g <= 0 or nspin_cd not in (1, 2, 4):
            raise ValueError(
                f"{path}: invalid charge-density.dat header (ngm_g={ngm_g}, nspin={nspin_cd})."
            )
        # Record 2: b1(3), b2(3), b3(3) float64
        _read_fortran_record(fh, 72, label=f"{path} reciprocal lattice")
        # Record 3: mill_g(1:3, 1:ngm_g) int32 (Fortran column-major -> C (ngm_g, 3))
        rec3 = _read_fortran_record(fh, 12 * ngm_g, label=f"{path} MillerIndices")
        mill = np.frombuffer(rec3, dtype="<i4").reshape(ngm_g, 3).copy()
        after_mill = fh.tell()
        rho_rec_stride = 8 + 16 * ngm_g
        expected_size = after_mill + nspin_cd * rho_rec_stride
        if fsize < expected_size:
            raise ValueError(
                f"{path}: truncated charge-density.dat ({fsize} B < expected {expected_size} B "
                f"for ngm_g={ngm_g}, nspin={nspin_cd})."
            )
        fh.seek(expected_size - 4)
        tail_raw = fh.read(4)
        if len(tail_raw) < 4 or struct.unpack("<i", tail_raw)[0] != 16 * ngm_g:
            raise ValueError(
                f"{path}: trailing Fortran record marker mismatch at EOF "
                f"(expected {16 * ngm_g} B for rho_g)."
            )
    return bool(gamma_int != 0), int(ngm_g), np.ascontiguousarray(mill, dtype=np.int32)


def _load_gspace_components(
    meta: QEMetadata,
    *,
    require_charge_density: bool = True,
) -> tuple[np.ndarray, str | None]:
    """Load exact QE ``mf_header/gspace/components`` from ``charge-density.{hdf5,dat}`` or ``ggen``.

    Returns ``(gspace_components, charge_density_path_or_None)``.
    """
    save_path = Path(meta.save_dir)
    cd_h5 = save_path / "charge-density.hdf5"
    cd_dat = save_path / "charge-density.dat"

    if cd_h5.is_file():
        fsize = int(cd_h5.stat().st_size)
        if fsize == 0:
            raise ValueError(
                f"{cd_h5}: file is empty (0 B); QE charge density is corrupted or incomplete."
            )
        try:
            with open_h5_settled(str(cd_h5), "r") as f:
                if "MillerIndices" not in f:
                    raise ValueError(
                        f"{cd_h5}: missing required 'MillerIndices' dataset (truncated/corrupt charge-density.hdf5)."
                    )
                mill = np.asarray(f["MillerIndices"][:], dtype=np.int32)
                if mill.ndim != 2 or mill.shape[1] != 3 or mill.shape[0] == 0:
                    raise ValueError(
                        f"{cd_h5}: malformed MillerIndices shape {mill.shape} (expected (ngm, 3))."
                    )
                cd_gamma = (
                    _attr_bool(f.attrs["gamma_only"]) if "gamma_only" in f.attrs else meta.gamma_only
                )
        except OSError as exc:
            raise ValueError(f"{cd_h5}: cannot read HDF5 charge density ({exc}).") from exc

        if cd_gamma != meta.gamma_only:
            raise ValueError(
                f"{cd_h5}: gamma_only={cd_gamma} disagrees with XML gamma_only={meta.gamma_only}."
            )
        if not meta.gamma_only:
            if meta.ngm_xml > 0 and mill.shape[0] != meta.ngm_xml:
                raise ValueError(
                    f"{cd_h5}: MillerIndices length {mill.shape[0]} != XML ngm={meta.ngm_xml}."
                )
            return np.ascontiguousarray(mill, dtype=np.int32), str(cd_h5)
        full_mill, _, _ = unfold_gamma_only_gvecs(mill, meta.bvec)
        return full_mill, str(cd_h5)

    if cd_dat.is_file():
        cd_gamma, ngm_g, mill = _read_charge_density_dat(cd_dat)
        if cd_gamma != meta.gamma_only:
            raise ValueError(
                f"{cd_dat}: gamma_only={cd_gamma} disagrees with XML gamma_only={meta.gamma_only}."
            )
        if not meta.gamma_only:
            if meta.ngm_xml > 0 and ngm_g != meta.ngm_xml:
                raise ValueError(
                    f"{cd_dat}: MillerIndices length {ngm_g} != XML ngm={meta.ngm_xml}."
                )
            return mill, str(cd_dat)
        full_mill, _, _ = unfold_gamma_only_gvecs(mill, meta.bvec)
        return full_mill, str(cd_dat)

    if require_charge_density:
        raise FileNotFoundError(
            f"Missing QE charge-density file in {save_path} "
            "(expected charge-density.hdf5 or charge-density.dat). "
            "Ensure pw.x completed cleanly and wrote the full prefix.save directory."
        )

    expected_full = None if meta.gamma_only else (meta.ngm_xml if meta.ngm_xml > 0 else None)
    return (
        build_gspace_components(
            meta.fft_grid,
            meta.bvec,
            meta.blat,
            meta.ecutrho,
            expected_ng=expected_full,
        ),
        None,
    )


def _wfc_stem(ik: int, ispin: int, nspin: int) -> str:
    if nspin == 2:
        tag = "up" if ispin == 0 else "dw"
        return f"wfc{tag}{ik + 1}"
    return f"wfc{ik + 1}"


def _locate_wfc_file(save_dir: str, ik: int, ispin: int, nspin: int) -> tuple[Path, str]:
    """Locate QE wavefunction file (auto-detecting ``.hdf5`` vs ``.dat``)."""
    base = Path(save_dir)
    stem = _wfc_stem(ik, ispin, nspin)
    h5_path = base / f"{stem}.hdf5"
    if h5_path.is_file():
        return h5_path, "hdf5"
    dat_path = base / f"{stem}.dat"
    if dat_path.is_file():
        return dat_path, "dat"
    raise FileNotFoundError(
        f"Missing QE wavefunction file {base / stem}.{{hdf5,dat}} "
        f"(k-point {ik + 1}, spin {ispin + 1})."
    )


def _attr_bool(val) -> bool:
    if isinstance(val, (bytes, np.bytes_)):
        val = val.decode("ascii", errors="replace")
    if isinstance(val, np.ndarray) and val.size == 1:
        val = val.reshape(()).item()
        if isinstance(val, (bytes, np.bytes_)):
            val = val.decode("ascii", errors="replace")
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return _parse_bool(str(val), default=False)


def _attr_int(val) -> int:
    if isinstance(val, np.ndarray):
        return int(val.reshape(()).item())
    return int(val)


def _attr_float(val) -> float:
    if isinstance(val, np.ndarray):
        return float(val.reshape(()).item())
    return float(val)


def _inspect_wfc_hdf5(
    path: Path,
    *,
    meta: QEMetadata,
) -> tuple[_WfcFileSpec, np.ndarray]:
    """Validate one QE ``wfc*.hdf5`` file and return ``(spec, MillerIndices)``."""
    fsize = int(path.stat().st_size)
    if fsize == 0:
        raise ValueError(f"{path}: file is empty (0 B); QE wavefunction write failed or was truncated.")
    try:
        with open_h5_settled(str(path), "r") as f:
            if "MillerIndices" not in f or "evc" not in f:
                present = sorted(f.keys())
                raise ValueError(
                    f"{path}: missing required QE datasets 'MillerIndices' and/or 'evc' "
                    f"(found {present})."
                )
            wfc_gamma = _attr_bool(f.attrs["gamma_only"]) if "gamma_only" in f.attrs else meta.gamma_only
            if wfc_gamma != meta.gamma_only:
                raise ValueError(
                    f"{path}: gamma_only={wfc_gamma} disagrees with XML gamma_only={meta.gamma_only}."
                )
            npol_attr = _attr_int(f.attrs["npol"]) if "npol" in f.attrs else meta.nspinor
            if npol_attr != meta.nspinor:
                raise ValueError(
                    f"{path}: npol={npol_attr} disagrees with XML nspinor={meta.nspinor}."
                )
            if "scale_factor" in f.attrs:
                sf = _attr_float(f.attrs["scale_factor"])
                if not math.isclose(sf, 1.0, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(
                        f"{path}: unsupported QE scale_factor={sf!r} (expected 1.0 from pw.x)."
                    )
            mill = np.asarray(f["MillerIndices"][:], dtype=np.int32)
            if mill.ndim != 2 or mill.shape[1] != 3 or mill.shape[0] == 0:
                raise ValueError(f"{path}: malformed MillerIndices shape {mill.shape}.")
            igwx = int(mill.shape[0])
            evc_ds = f["evc"]
            evc_shape = tuple(int(d) for d in evc_ds.shape)
            expected_cols = 2 * meta.nspinor * igwx
            if len(evc_shape) != 2 or evc_shape[0] < meta.mnband or evc_shape[1] != expected_cols:
                raise ValueError(
                    f"{path}: evc shape {evc_shape} incompatible with mnband={meta.mnband}, "
                    f"npol={meta.nspinor}, igwx={igwx} (expected (>= {meta.mnband}, {expected_cols}))."
                )
            nbnd_file = int(evc_shape[0])
            min_evc_bytes = nbnd_file * meta.nspinor * igwx * 16
            if evc_ds.compression is None:
                storage = int(evc_ds.id.get_storage_size())
                if storage < min_evc_bytes:
                    raise ValueError(
                        f"{path}: evc storage size {storage} B < expected {min_evc_bytes} B "
                        f"for ({nbnd_file}, {meta.nspinor}*{igwx}) complex128 (unallocated/truncated)."
                    )
                if fsize < min_evc_bytes:
                    raise ValueError(
                        f"{path}: truncated HDF5 file ({fsize} B < minimum {min_evc_bytes} B "
                        f"for {nbnd_file} bands x {meta.nspinor} spinor x {igwx} G-vecs)."
                    )
    except OSError as exc:
        raise ValueError(
            f"{path}: cannot open/read HDF5 wavefunction file ({exc}); file may be truncated or corrupt."
        ) from exc

    spec = _WfcFileSpec(path=str(path), fmt="hdf5", igwx=igwx, nbnd_file=nbnd_file)
    return spec, np.ascontiguousarray(mill, dtype=np.int32)


def _inspect_wfc_dat(
    path: Path,
    *,
    meta: QEMetadata,
) -> tuple[_WfcFileSpec, np.ndarray]:
    """Validate one QE Fortran binary ``wfc*.dat`` file (``Modules/io_base.f90::write_wfc``)."""
    fsize = int(path.stat().st_size)
    if fsize == 0:
        raise ValueError(f"{path}: file is empty (0 B); QE wavefunction write failed or was truncated.")
    with open(path, "rb") as fh:
        # Record 1: ik (i4), xk(3) (3*f8), ispin (i4), gamma_only (LOGICAL i4), scalef (f8) -> 44 B
        rec1 = _read_fortran_record(fh, 44, label=f"{path} record 1")
        _ik, _xk0, _xk1, _xk2, _ispin, gamma_int, scalef = struct.unpack("<i3diid", rec1)
        wfc_gamma = bool(gamma_int != 0)
        if wfc_gamma != meta.gamma_only:
            raise ValueError(
                f"{path}: gamma_only={wfc_gamma} disagrees with XML gamma_only={meta.gamma_only}."
            )
        if not math.isclose(scalef, 1.0, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"{path}: unsupported QE scale_factor={scalef!r} (expected 1.0 from pw.x)."
            )
        # Record 2: ngw, igwx, npol, nbnd (4*i4) -> 16 B
        rec2 = _read_fortran_record(fh, 16, label=f"{path} record 2")
        _ngw, igwx, npol, nbnd_file = struct.unpack("<4i", rec2)
        if npol != meta.nspinor:
            raise ValueError(
                f"{path}: npol={npol} disagrees with XML nspinor={meta.nspinor}."
            )
        if igwx <= 0:
            raise ValueError(f"{path}: invalid igwx={igwx}.")
        if nbnd_file < meta.mnband:
            raise ValueError(
                f"{path}: nbnd={nbnd_file} < required mnband={meta.mnband}."
            )
        # Record 3: b1(3), b2(3), b3(3) (9*f8) -> 72 B
        _read_fortran_record(fh, 72, label=f"{path} record 3")
        # Record 4: itmp(1:3, 1:igwx) (Fortran column-major -> C (igwx, 3) int32)
        rec4 = _read_fortran_record(fh, 12 * igwx, label=f"{path} MillerIndices")
        mill = np.frombuffer(rec4, dtype="<i4").reshape(igwx, 3).copy()

        data_offset = int(fh.tell())
        band_payload = 16 * npol * igwx
        if band_payload >= (1 << 31):
            raise ValueError(
                f"{path}: single band record ({band_payload} B) exceeds 32-bit Fortran record marker limit; "
                "re-run QE with HDF5 output (wfc*.hdf5)."
            )
        band_rec_stride = 8 + band_payload
        expected_size = data_offset + nbnd_file * band_rec_stride
        if fsize < expected_size:
            complete_bands = max(0, (fsize - data_offset) // band_rec_stride)
            raise ValueError(
                f"{path}: truncated wfc .dat file ({fsize} B < expected {expected_size} B; "
                f"only {complete_bands}/{nbnd_file} complete bands for npol={npol}, igwx={igwx})."
            )
        # Verify the trailing Fortran record marker of the last required band in O(1).
        last_band_end = data_offset + meta.mnband * band_rec_stride
        fh.seek(last_band_end - 4)
        tail_raw = fh.read(4)
        if len(tail_raw) < 4 or struct.unpack("<i", tail_raw)[0] != band_payload:
            raise ValueError(
                f"{path}: corrupted Fortran record marker at band {meta.mnband} "
                f"(expected {band_payload} B)."
            )

    spec = _WfcFileSpec(
        path=str(path),
        fmt="dat",
        igwx=int(igwx),
        nbnd_file=int(nbnd_file),
        data_offset=data_offset,
        band_rec_stride=band_rec_stride,
    )
    return spec, np.ascontiguousarray(mill, dtype=np.int32)


def _preflight_and_scan_save(
    save_dir: str | os.PathLike[str],
    *,
    kgrid: Sequence[int] | None = None,
    kshift: Sequence[float] | None = None,
    nbnd: int | None = None,
    symm_type: str = "cubic",
    real_or_complex: int = 2,
    require_charge_density: bool = True,
) -> tuple[
    PreflightReport,
    QEMetadata,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray] | None],
    dict[tuple[int, int], _WfcFileSpec],
]:
    """Run full upfront preflight validation & scan all ``MillerIndices`` before creating ``WFN.h5``."""
    meta = parse_qe_save(
        save_dir,
        kgrid=kgrid,
        kshift=kshift,
        nbnd=nbnd,
        symm_type=symm_type,
        real_or_complex=real_or_complex,
    )
    gspace_components, cd_path = _load_gspace_components(
        meta, require_charge_density=require_charge_density
    )

    ngk = np.empty((meta.nrk,), dtype=np.int32)
    gvec_blocks: list[np.ndarray] = []
    unfold_plans: list[tuple[np.ndarray, np.ndarray] | None] = []
    wfc_specs: dict[tuple[int, int], _WfcFileSpec] = {}
    formats_seen: set[str] = set()
    problems: list[str] = []

    for ik in range(meta.nrk):
        mill_up: np.ndarray | None = None
        for ispin in range(meta.nspin):
            try:
                fpath, fmt = _locate_wfc_file(meta.save_dir, ik, ispin, meta.nspin)
                formats_seen.add(fmt)
                if fmt == "hdf5":
                    spec, mill = _inspect_wfc_hdf5(fpath, meta=meta)
                else:
                    spec, mill = _inspect_wfc_dat(fpath, meta=meta)
            except (FileNotFoundError, ValueError, OSError) as exc:
                problems.append(f"  - ik={ik + 1}, ispin={ispin + 1}: {exc}")
                continue

            wfc_specs[(ik, ispin)] = spec
            if ispin == 0:
                mill_up = mill
            elif mill_up is not None and not np.array_equal(mill_up, mill):
                problems.append(
                    f"  - ik={ik + 1}: spin-down {fpath.name} MillerIndices differ from spin-up."
                )

        if mill_up is not None and not problems:
            if meta.gamma_only:
                mill_full, src_idx, im_sign = unfold_gamma_only_gvecs(mill_up, meta.bvec)
                ngk[ik] = int(mill_full.shape[0])
                gvec_blocks.append(mill_full)
                unfold_plans.append((src_idx, im_sign))
            else:
                ngk[ik] = int(mill_up.shape[0])
                gvec_blocks.append(np.ascontiguousarray(mill_up, dtype=np.int32))
                unfold_plans.append(None)

    if problems:
        total_expected = meta.nrk * meta.nspin
        shown = problems[:8]
        extra = (
            f"\n  ... and {len(problems) - len(shown)} more error(s)."
            if len(problems) > len(shown) else ""
        )
        raise ValueError(
            f"QE preflight validation failed for {meta.save_dir} "
            f"({len(problems)}/{total_expected} wavefunction file checks failed; "
            f"expected nrk={meta.nrk}, nspin={meta.nspin}, nspinor={meta.nspinor}, nbnd>={meta.mnband}):\n"
            + "\n".join(shown)
            + extra
        )

    if len(formats_seen) > 1:
        raise ValueError(
            f"Mixed QE wavefunction formats ({sorted(formats_seen)}) found in {meta.save_dir}. "
            "Remove stale .dat or .hdf5 files so the save directory contains a single consistent format."
        )
    save_fmt = next(iter(formats_seen))

    wfns_gvecs = np.ascontiguousarray(np.concatenate(gvec_blocks, axis=0), dtype=np.int32)
    ngktot = int(np.sum(ngk, dtype=np.int64))
    ngkmax = int(np.max(ngk))
    expected_coeffs_bytes = (
        int(meta.mnband) * int(meta.nspin * meta.nspinor) * ngktot * int(meta.flavor) * 8
    )
    report = PreflightReport(
        save_dir=meta.save_dir,
        save_format=save_fmt,
        charge_density_path=cd_path,
        n_wfc_files=len(wfc_specs),
        nrk=meta.nrk,
        nspin=meta.nspin,
        nspinor=meta.nspinor,
        nbnd=meta.mnband,
        ng=int(gspace_components.shape[0]),
        ngktot=ngktot,
        ngkmax=ngkmax,
        expected_coeffs_bytes=expected_coeffs_bytes,
    )
    return report, meta, gspace_components, ngk, wfns_gvecs, unfold_plans, wfc_specs


def preflight_qe_save(
    save_dir: str | os.PathLike[str],
    *,
    kgrid: Sequence[int] | None = None,
    kshift: Sequence[float] | None = None,
    nbnd: int | None = None,
    symm_type: str = "cubic",
    real_or_complex: int = 2,
    require_charge_density: bool = True,
) -> PreflightReport:
    """Validate a QE ``*.save/`` directory before conversion and return a :class:`PreflightReport`.

    Checks ``data-file-schema.xml`` (present, non-empty, parseable), ``charge-density.{hdf5,dat}``
    (present, non-empty, valid ``MillerIndices``), and every ``wfc*`` / ``wfcup*`` / ``wfcdw*``
    file discovered from XML (present, non-empty, non-truncated, exact shape/record markers).
    """
    _load_deps()
    report, *_ = _preflight_and_scan_save(
        save_dir,
        kgrid=kgrid,
        kshift=kshift,
        nbnd=nbnd,
        symm_type=symm_type,
        real_or_complex=real_or_complex,
        require_charge_density=require_charge_density,
    )
    return report


class _WfcStreamReader:
    """Per-rank bounded-handle streaming reader for both QE ``.hdf5`` and ``.dat`` files."""

    def __init__(self, cache_limit: int = 16) -> None:
        self._cache_limit = int(cache_limit)
        self._handles: dict[str, tuple[str, object]] = {}

    def _open(self, spec: _WfcFileSpec):
        hit = self._handles.get(spec.path)
        if hit is not None:
            return hit[1]
        if len(self._handles) >= self._cache_limit:
            old_key = next(iter(self._handles))
            _, old_obj = self._handles.pop(old_key)
            old_obj.close()
        if spec.fmt == "hdf5":
            obj = open_h5_settled(spec.path, "r")
        else:
            obj = open(spec.path, "rb")
        self._handles[spec.path] = (spec.fmt, obj)
        return obj

    def read_block(
        self,
        spec: _WfcFileSpec,
        b0: int,
        b1: int,
        *,
        nspinor: int,
        unfold_plan: tuple[np.ndarray, np.ndarray] | None,
    ) -> np.ndarray:
        """Read bands ``[b0, b1)`` and return contiguous ``(nb, nspinor, ngk_out, 2)`` float64."""
        nb = b1 - b0
        fh = self._open(spec)
        if spec.fmt == "hdf5":
            raw = np.asarray(fh["evc"][b0:b1, :], dtype=np.float64)
        else:
            payload_bytes = spec.band_rec_stride - 8
            fh.seek(spec.data_offset + b0 * spec.band_rec_stride)
            total_bytes = nb * spec.band_rec_stride
            buf = fh.read(total_bytes)
            if len(buf) < total_bytes:
                raise ValueError(
                    f"{spec.path}: unexpected EOF reading bands [{b0}, {b1}) "
                    f"(got {len(buf)} B of {total_bytes} B)."
                )
            recs = np.frombuffer(buf, dtype=np.uint8).reshape(nb, spec.band_rec_stride)
            heads = recs[:, :4].view("<i4").ravel()
            tails = recs[:, -4:].view("<i4").ravel()
            if not (np.all(heads == payload_bytes) and np.all(tails == payload_bytes)):
                bad = int(np.flatnonzero((heads != payload_bytes) | (tails != payload_bytes))[0])
                raise ValueError(
                    f"{spec.path}: corrupted Fortran record marker at band {b0 + bad + 1} "
                    f"(head={int(heads[bad])}, tail={int(tails[bad])}, expected={payload_bytes})."
                )
            raw = np.ascontiguousarray(recs[:, 4:-4]).view("<f8").reshape(nb, 2 * nspinor * spec.igwx)

        if unfold_plan is not None:
            half = raw.reshape(nb, spec.igwx, 2)
            src_idx, im_sign = unfold_plan
            full = half[:, src_idx, :]
            full[:, :, 1] *= im_sign[None, :]
            return full[:, None, :, :]
        return raw.reshape(nb, nspinor, spec.igwx, 2)

    def read_into_slab(
        self,
        spec: _WfcFileSpec,
        b0: int,
        b1: int,
        *,
        buf: np.ndarray,
        g_off: int,
        ng_out: int,
        nspin: int,
        ispin: int,
        nspinor: int,
        unfold_plan: tuple[np.ndarray, np.ndarray] | None,
    ) -> np.ndarray:
        """Read bands ``[b0, b1)`` directly into ``buf`` (zero-copy ``read_direct`` when possible).

        Returns the view of the populated sub-array for finiteness / norm checking.
        """
        nb = b1 - b0
        ngktot = int(buf.shape[2])
        if spec.fmt == "hdf5" and unfold_plan is None and buf.flags.c_contiguous:
            fh = self._open(spec)
            evc = fh["evc"]
            if evc.dtype == np.dtype(np.float64):
                if nspin == 1 and nspinor == 1:
                    buf_2d = buf.reshape(nb, 2 * ngktot)
                    evc.read_direct(
                        buf_2d,
                        source_sel=np.s_[b0:b1, :],
                        dest_sel=np.s_[:, 2 * g_off : 2 * (g_off + ng_out)],
                    )
                    return buf[:, :, g_off : g_off + ng_out, :]
                buf_3d = buf.reshape(nb, int(buf.shape[1]), 2 * ngktot)
                if nspin == 2:
                    evc.read_direct(
                        buf_3d,
                        source_sel=np.s_[b0:b1, :],
                        dest_sel=np.s_[:, ispin, 2 * g_off : 2 * (g_off + ng_out)],
                    )
                    return buf[:, ispin, g_off : g_off + ng_out, :]
                # nspinor == 2 (SOC bispinor): QE packs [spinor0(2*igwx), spinor1(2*igwx)].
                evc.read_direct(
                    buf_3d,
                    source_sel=np.s_[b0:b1, 0 : 2 * ng_out],
                    dest_sel=np.s_[:, 0, 2 * g_off : 2 * (g_off + ng_out)],
                )
                evc.read_direct(
                    buf_3d,
                    source_sel=np.s_[b0:b1, 2 * ng_out : 4 * ng_out],
                    dest_sel=np.s_[:, 1, 2 * g_off : 2 * (g_off + ng_out)],
                )
                return buf[:, :, g_off : g_off + ng_out, :]

        # Fallback: .dat, gamma_only half-sphere unfolding, or non-contiguous destination.
        if nspin == 2:
            blk = self.read_block(spec, b0, b1, nspinor=1, unfold_plan=unfold_plan)
            buf[:, ispin, g_off : g_off + ng_out, :] = blk[:, 0, :, :]
            return buf[:, ispin, g_off : g_off + ng_out, :]
        blk = self.read_block(spec, b0, b1, nspinor=nspinor, unfold_plan=unfold_plan)
        buf[:, :, g_off : g_off + ng_out, :] = blk
        return buf[:, :, g_off : g_off + ng_out, :]

    def close(self) -> None:
        for _, obj in self._handles.values():
            try:
                obj.close()
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> "_WfcStreamReader":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Block finiteness & normalization checker
# ---------------------------------------------------------------------------

class _HealthTracker:
    """Track non-finite entries, zero-norm bands, and max |norm - 1| on each rank."""

    def __init__(self, *, verify_norm: bool) -> None:
        self.verify_norm = bool(verify_norm)
        self.max_norm_err: float = 0.0
        self.first_nonfinite: tuple[int, int, int] | None = None
        self.first_zero_norm: tuple[int, int, int] | None = None
        self.first_bad_norm: tuple[int, int, int, float] | None = None

    def check_complex_block(
        self,
        blk: np.ndarray,
        *,
        ispin: int,
        ik: int,
        b0: int,
    ) -> None:
        """Validate ``blk`` of shape ``(nb, nspinor_or_1, ng, 2)`` (or ``(nb, ng, 2)``).

        Uses a single zero-allocation ``np.einsum`` sum-of-squares pass directly on
        contiguous or strided views. Because ``x^2 >= 0`` for all finite reals, any
        ``NaN`` or ``±Inf`` entry guarantees a non-finite ``norms[ib]`` (no cancellation
        of infinities is possible). Only flagged bands are re-inspected to separate
        true ``NaN/Inf`` inputs from finite float64 overflow.
        """
        if blk.ndim == 3:
            norms = np.einsum("ijk,ijk->i", blk, blk)
        elif blk.ndim == 4:
            norms = np.einsum("ijkl,ijkl->i", blk, blk)
        else:
            sum_axes = tuple(range(1, blk.ndim))
            norms = np.sum(blk * blk, axis=sum_axes)

        if not np.isfinite(norms).all():
            if self.first_nonfinite is None:
                bad_bands = np.flatnonzero(~np.isfinite(norms))
                for ib_raw in bad_bands:
                    ib = int(ib_raw)
                    if not np.isfinite(blk[ib]).all():
                        self.first_nonfinite = (int(ispin), int(ik), int(b0 + ib))
                        break
        if not self.verify_norm:
            return
        if self.first_zero_norm is None:
            zeros = np.flatnonzero(norms < 1.0e-12)
            if zeros.size:
                self.first_zero_norm = (int(ispin), int(ik), int(b0 + int(zeros[0])))
        errs = np.abs(norms - 1.0)
        mx_i = int(np.argmax(errs))
        mx_err = float(errs[mx_i])
        if mx_err > self.max_norm_err:
            self.max_norm_err = mx_err
        if self.first_bad_norm is None and mx_err > 1.0e-4:
            self.first_bad_norm = (int(ispin), int(ik), int(b0 + mx_i), float(norms[mx_i]))

    def check_real_block(self, wfc_r: np.ndarray, *, ik: int, b0: int = 0) -> None:
        """Validate real-flavor ``wfc_r`` of shape ``(nb, ng, 1)``."""
        self.check_complex_block(wfc_r, ispin=0, ik=ik, b0=b0)

    def encode_record(self) -> np.ndarray:
        """Pack local status into a fixed ``(9,)`` float64 vector for rank reduction."""
        nf = self.first_nonfinite or (-1, -1, -1)
        zn = self.first_zero_norm or (-1, -1, -1)
        bn = self.first_bad_norm or (-1, -1, -1, 1.0)
        # Layout: [max_err, nf_s, nf_k, nf_b, zn_s, zn_k, zn_b, bn_s, bn_k, bn_b, bn_val]
        return np.array(
            [
                self.max_norm_err,
                float(nf[0]), float(nf[1]), float(nf[2]),
                float(zn[0]), float(zn[1]), float(zn[2]),
                float(bn[0]), float(bn[1]), float(bn[2]), float(bn[3]),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def raise_if_unhealthy(records: np.ndarray, *, verify_norm: bool) -> float | None:
        """Inspect gathered ``(world, 11)`` records and raise clear errors identically on all ranks."""
        recs = np.atleast_2d(np.asarray(records, dtype=np.float64))
        for row in recs:
            if row[1] >= 0:
                raise ValueError(
                    f"Non-finite (NaN/Inf) wavefunction coefficient detected at "
                    f"ispin={int(row[1]) + 1}, ik={int(row[2]) + 1}, ib={int(row[3]) + 1}. "
                    "Aborting before committing WFN.h5."
                )
        if not verify_norm:
            return None
        for row in recs:
            if row[4] >= 0:
                raise ValueError(
                    f"Zero-norm wavefunction band detected (norm ~ 0) at "
                    f"ispin={int(row[4]) + 1}, ik={int(row[5]) + 1}, ib={int(row[6]) + 1} — "
                    "likely an unwritten or corrupted QE band. Aborting before committing WFN.h5."
                )
        global_max = float(np.max(recs[:, 0]))
        first_bad = None
        for row in recs:
            if row[7] >= 0:
                first_bad = (int(row[7]) + 1, int(row[8]) + 1, int(row[9]) + 1, float(row[10]))
                break
        if first_bad is not None or global_max > 1.0e-4:
            detail = (
                f" (first violation: ispin={first_bad[0]}, ik={first_bad[1]}, "
                f"ib={first_bad[2]}, norm={first_bad[3]:.6f})"
                if first_bad is not None else ""
            )
            raise ValueError(
                f"Wavefunction normalization check failed: max |norm - 1| = {global_max:.3e}{detail}."
            )
        return global_max


# ---------------------------------------------------------------------------
# Brief, redirect-safe progress bar & log tee (rank 0 only)
# ---------------------------------------------------------------------------

def _fmt_eta(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h{mins:02d}m"


class _ProgressReporter:
    """Rank-0 progress output: live ``\\r`` bar on TTY, clean periodic lines when redirected."""

    def __init__(
        self,
        *,
        enabled: bool,
        total_items: int,
        item_label: str,
        total_bytes: int,
        log_file: str | os.PathLike[str] | None = None,
        bar_width: int = 20,
    ) -> None:
        self.enabled = bool(enabled)
        self.total_items = max(1, int(total_items))
        self.item_label = str(item_label)
        self.total_bytes = max(1, int(total_bytes))
        self.bar_width = int(bar_width)
        self._is_tty = bool(self.enabled and getattr(sys.stdout, "isatty", lambda: False)())
        self._t0 = time.monotonic()
        self._last_tty_t = 0.0
        self._last_pct_emitted = -1
        self._tty_active = False
        self._last_tty_len = 0
        self._log_fh = None
        if log_file is not None and self.enabled:
            lp = Path(log_file).expanduser().resolve()
            lp.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(lp, "a", encoding="utf-8")

    def close(self) -> None:
        if self._tty_active:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._tty_active = False
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def __enter__(self) -> "_ProgressReporter":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def write_lines(self, text: str) -> None:
        if not self.enabled:
            return
        if self._tty_active:
            sys.stdout.write("\n")
            self._tty_active = False
        sys.stdout.write(text.rstrip("\n") + "\n")
        sys.stdout.flush()
        if self._log_fh is not None:
            self._log_fh.write(text.rstrip("\n") + "\n")
            self._log_fh.flush()

    def header(
        self,
        *,
        meta: QEMetadata,
        save_format: str,
        out_path: Path,
        ng: int,
        ngktot: int,
        coeffs_bytes: int,
        backend: str,
        mpi_size: int,
        stripe_info: tuple[int, int] | None = None,
    ) -> None:
        if not self.enabled:
            return
        flavor_txt = "complex" if meta.flavor == 2 else "real"
        gamma_txt = "  gamma_only=True" if meta.gamma_only else ""
        hyb_txt = (
            f"  hybrid(exx={meta.hybrid.exx_fraction:.3g}"
            + (
                f", omega={meta.hybrid.screening_parameter:.3g}"
                if meta.hybrid.screening_parameter is not None else ""
            )
            + ")"
            if meta.hybrid is not None else ""
        )
        stripe_txt = (
            f"  lustre={stripe_info[0]}x{stripe_info[1] >> 20}MiB"
            if stripe_info is not None else ""
        )
        rank_word = "rank" if mpi_size == 1 else "ranks"
        self.write_lines(
            f"[qe2wfn] {meta.save_dir} ({save_format}) -> {out_path}\n"
            f"         kpts={meta.nrk}  bands={meta.mnband}  ng={ng:,}  ngktot={ngktot:,}  "
            f"spin={meta.nspin}x{meta.nspinor}  flavor={meta.flavor} ({flavor_txt}){gamma_txt}\n"
            f"         size={coeffs_bytes / 1e9:.2f} GB  backend={backend} "
            f"({mpi_size} {rank_word}){stripe_txt}{hyb_txt}"
        )

    def update(self, done_items: int, *, force: bool = False) -> None:
        if not self.enabled:
            return
        done = max(0, min(int(done_items), self.total_items))
        now = time.monotonic()
        elapsed = max(1.0e-6, now - self._t0)
        frac = float(done) / float(self.total_items)
        pct = int(round(100.0 * frac))
        filled = min(self.bar_width, max(0, int(round(self.bar_width * frac))))
        bar = "#" * filled + "-" * (self.bar_width - filled)
        done_gb = (self.total_bytes * frac) / 1.0e9
        rate = done_gb / elapsed
        eta = 0.0 if done >= self.total_items else elapsed * (1.0 - frac) / max(frac, 1.0e-6)
        core = (
            f"[{bar}] {pct:3d}% ({done}/{self.total_items} {self.item_label}, "
            f"{rate:.2f} GB/s, ETA {_fmt_eta(eta)})"
        )
        if self._is_tty:
            if force or done >= self.total_items or (now - self._last_tty_t) >= 0.15:
                pad = max(0, self._last_tty_len - len(core))
                sys.stdout.write(f"\r         {core}{' ' * pad}")
                self._last_tty_len = len(core)
                self._tty_active = True
                if done >= self.total_items:
                    sys.stdout.write("\n")
                    self._tty_active = False
                sys.stdout.flush()
                self._last_tty_t = now

        # Clean periodic timestamped lines for non-TTY stdout or --log-file (zero \r).
        bucket = (pct // 10) * 10
        should_log = (
            force
            or (done >= self.total_items and self._last_pct_emitted < 100)
            or (bucket >= 10 and bucket > self._last_pct_emitted)
        )
        if should_log:
            self._last_pct_emitted = 100 if done >= self.total_items else bucket
            ts = time.strftime("%H:%M:%S", time.localtime())
            line = f"         [{ts}] {core}"
            if not self._is_tty:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            if self._log_fh is not None:
                self._log_fh.write(line + "\n")
                self._log_fh.flush()

    def summary(
        self,
        *,
        out_path: Path,
        file_bytes: int,
        elapsed_s: float,
        throughput_gb_s: float,
        max_norm_err: float | None,
        n_states: int,
    ) -> None:
        if not self.enabled:
            return
        if max_norm_err is not None:
            check_line = f"max|norm-1|={max_norm_err:.2e}  (all {n_states:,} states finite & normalized)"
        else:
            check_line = f"finite check=OK  ({n_states:,} states)"
        self.write_lines(
            f"[qe2wfn] DONE {out_path} ({file_bytes / 1e9:.3f} GB) in "
            f"{elapsed_s:.2f} s ({throughput_gb_s:.2f} GB/s)\n"
            f"         {check_line}"
        )


# ---------------------------------------------------------------------------
# Real wavefunction Gram-Schmidt (exact port of pw2bgw.f90::real_wfng)
# ---------------------------------------------------------------------------

def _real_wfng_k(
    energies_k: np.ndarray,
    wfc_k: np.ndarray,
) -> np.ndarray:
    """Construct real G-space wavefunctions for one k-point (matches ``pw2bgw.f90::real_wfng``).

    Parameters
    ----------
    energies_k : ``(nbnd,)`` float64 in Ry
    wfc_k : ``(nbnd, ngk, 2)`` float64 (re, im)

    Returns
    -------
    ``(nbnd, ngk, 1)`` float64 orthonormal real wavefunctions.
    """
    _load_deps()
    eps2 = 1.0e-2
    eps5 = 1.0e-5
    eps6 = 1.0e-6

    nb = int(energies_k.shape[0])
    ngk = int(wfc_k.shape[1])
    out = np.empty((nb, ngk, 1), dtype=np.float64)

    # Partition bands into degenerate subspaces matching pw2bgw.f90:1375-1389.
    groups: list[tuple[int, int]] = []
    start = 0
    for ib in range(nb):
        if ib == nb - 1 or abs(float(energies_k[ib]) - float(energies_k[ib + 1])) > eps5:
            groups.append((start, ib + 1))
            start = ib + 1

    for b0, b1 in groups:
        deg = b1 - b0
        phi_list: list[np.ndarray] = []
        for ib in range(b0, b1):
            re = wfc_k[ib, :, 0]
            im = wfc_k[ib, :, 1]
            n_re = float(np.dot(re, re))
            n_im = float(np.dot(im, im))
            if n_re > eps2:
                phi_list.append(re / math.sqrt(n_re))
            if n_im > eps2:
                phi_list.append(im / math.sqrt(n_im))
        if not phi_list:
            raise ValueError(
                f"real_wfng: failed Gram-Schmidt dimension span for bands [{b0}, {b1})."
            )
        basis: list[np.ndarray] = [phi_list[0].copy()]
        for vec in phi_list[1:]:
            v = vec.copy()
            for q in basis:
                v -= q * float(np.dot(vec, q))
            nrm = math.sqrt(float(np.dot(v, v)))
            if nrm > eps6:
                basis.append(v / nrm)
        if len(basis) < deg:
            raise ValueError(
                f"real_wfng: failed Gram-Schmidt reduced span ({len(basis)} < {deg}) "
                f"for bands [{b0}, {b1})."
            )
        for j in range(deg):
            out[b0 + j, :, 0] = basis[j]
    return out


def _real_wfng_band_blocks(energies_k: np.ndarray, blk_bands: int) -> list[tuple[int, int]]:
    """Partition ``[0, nbnd)`` into ``<= blk_bands`` blocks without splitting degenerate multiplets.

    Matches :func:`_real_wfng_k`'s ``eps5 = 1e-5`` Ry degeneracy threshold so streaming
    ``real_or_complex=1`` wavefunctions in ``chunk_mb``-bounded band slabs produces
    bit-identical Gram-Schmidt output to processing all bands at once. (An individual
    degenerate subspace of width ``d`` is always kept intact.)
    """
    _load_deps()
    eps5 = 1.0e-5
    nb = int(energies_k.shape[0])
    if nb <= 0:
        return []
    cap = max(1, int(blk_bands))
    groups: list[tuple[int, int]] = []
    start = 0
    for ib in range(nb):
        if ib == nb - 1 or abs(float(energies_k[ib]) - float(energies_k[ib + 1])) > eps5:
            groups.append((start, ib + 1))
            start = ib + 1
    blocks: list[tuple[int, int]] = []
    cur_s, cur_e = groups[0]
    for gs, ge in groups[1:]:
        if (ge - cur_s) <= cap:
            cur_e = ge
        else:
            blocks.append((cur_s, cur_e))
            cur_s, cur_e = gs, ge
    blocks.append((cur_s, cur_e))
    return blocks


# ---------------------------------------------------------------------------
# Header assembly & HDF5 dataset creation helpers
# ---------------------------------------------------------------------------

def _header_dataset_map(
    meta: QEMetadata,
    ngk: np.ndarray,
    gspace_components: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build exact BGW ``mf_header/*`` dataset table with canonical dtypes & shapes."""
    ngk_i32 = np.asarray(ngk, dtype=np.int32)
    gcomp_i32 = np.ascontiguousarray(gspace_components, dtype=np.int32)
    return {
        "mf_header/versionnumber": np.int32(_WFN_HDF5_VERSION),
        "mf_header/flavor": np.int32(meta.flavor),
        # kpoints
        "mf_header/kpoints/nspin": np.int32(meta.nspin),
        "mf_header/kpoints/nspinor": np.int32(meta.nspinor),
        "mf_header/kpoints/nrk": np.int32(meta.nrk),
        "mf_header/kpoints/mnband": np.int32(meta.mnband),
        "mf_header/kpoints/ngkmax": np.int32(int(ngk_i32.max())),
        "mf_header/kpoints/ecutwfc": np.float64(meta.ecutwfc),
        "mf_header/kpoints/kgrid": np.ascontiguousarray(meta.kgrid, dtype=np.int32),
        "mf_header/kpoints/shift": np.ascontiguousarray(meta.shift, dtype=np.float64),
        "mf_header/kpoints/ngk": np.ascontiguousarray(ngk_i32, dtype=np.int32),
        "mf_header/kpoints/ifmin": np.ascontiguousarray(meta.ifmin, dtype=np.int32),
        "mf_header/kpoints/ifmax": np.ascontiguousarray(meta.ifmax, dtype=np.int32),
        "mf_header/kpoints/w": np.ascontiguousarray(meta.w, dtype=np.float64),
        "mf_header/kpoints/rk": np.ascontiguousarray(meta.rk, dtype=np.float64),
        "mf_header/kpoints/el": np.ascontiguousarray(meta.el, dtype=np.float64),
        "mf_header/kpoints/occ": np.ascontiguousarray(meta.occ, dtype=np.float64),
        # gspace
        "mf_header/gspace/ng": np.int32(gcomp_i32.shape[0]),
        "mf_header/gspace/ecutrho": np.float64(meta.ecutrho),
        "mf_header/gspace/FFTgrid": np.ascontiguousarray(meta.fft_grid, dtype=np.int32),
        "mf_header/gspace/components": gcomp_i32,
        # symmetry
        "mf_header/symmetry/ntran": np.int32(meta.ntran),
        "mf_header/symmetry/cell_symmetry": np.int32(meta.cell_symmetry),
        "mf_header/symmetry/mtrx": np.ascontiguousarray(meta.mtrx, dtype=np.int32),
        "mf_header/symmetry/tnp": np.ascontiguousarray(meta.tnp, dtype=np.float64),
        # crystal
        "mf_header/crystal/celvol": np.float64(meta.celvol),
        "mf_header/crystal/recvol": np.float64(meta.recvol),
        "mf_header/crystal/alat": np.float64(meta.alat),
        "mf_header/crystal/blat": np.float64(meta.blat),
        "mf_header/crystal/nat": np.int32(meta.nat),
        "mf_header/crystal/avec": np.ascontiguousarray(meta.avec, dtype=np.float64),
        "mf_header/crystal/bvec": np.ascontiguousarray(meta.bvec, dtype=np.float64),
        "mf_header/crystal/adot": np.ascontiguousarray(meta.adot, dtype=np.float64),
        "mf_header/crystal/bdot": np.ascontiguousarray(meta.bdot, dtype=np.float64),
        "mf_header/crystal/atyp": np.ascontiguousarray(meta.atyp, dtype=np.int32),
        "mf_header/crystal/apos": np.ascontiguousarray(meta.apos, dtype=np.float64),
    }


def _create_coeffs_dataset_nofill(
    h5f: h5py.File,
    shape: tuple[int, int, int, int],
) -> h5py.Dataset:
    """Create contiguous unchunked ``wfns/coeffs`` with ``H5D_FILL_TIME_NEVER``.

    Disabling HDF5 fill writes avoids writing 100% zeros before streaming a
    multi-hundred-GB wavefunction tensor.
    """
    wfns_grp = h5f["wfns"]
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_layout(h5py.h5d.CONTIGUOUS)
    dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    space = h5py.h5s.create_simple(shape)
    dtype_id = h5py.h5t.py_create(np.dtype(np.float64), logical=False)
    dset_id = h5py.h5d.create(wfns_grp.id, b"coeffs", dtype_id, space, dcpl=dcpl)
    return h5py.Dataset(dset_id)


def _split_range(total: int, rank: int, size: int) -> tuple[int, int]:
    """Partition ``[0, total)`` evenly across ``size`` ranks."""
    q, rem = divmod(total, size)
    start = rank * q + min(rank, rem)
    end = start + q + (1 if rank < rem else 0)
    return start, end


def _create_aligned_h5(
    path: str,
    *,
    align_bytes: int = 0,
    comm=None,
) -> h5py.File:
    """Create a new HDF5 file with optional file-offset alignment and MPI-IO driver."""
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    if comm is not None:
        from mpi4py import MPI  # type: ignore[import-not-found]
        fapl.set_fapl_mpio(comm, MPI.Info())
    if align_bytes > 0:
        fapl.set_alignment(align_bytes, align_bytes)
    fid = h5py.h5f.create(os.fsencode(path), h5py.h5f.ACC_TRUNC, fapl=fapl)
    return h5py.File(fid, "w")


def _fill_band_slab(
    buf: np.ndarray,
    *,
    b0: int,
    b1: int,
    k_order: Sequence[int],
    kpt_offsets: np.ndarray,
    ngk: np.ndarray,
    nspin: int,
    nspinor: int,
    unfold_plans: Sequence[tuple[np.ndarray, np.ndarray] | None],
    wfc_specs: dict[tuple[int, int], _WfcFileSpec],
    reader: _WfcStreamReader,
    health: _HealthTracker,
) -> None:
    """Fill ``buf`` ``(b1 - b0, nspin*nspinor, ngktot, 2)`` from QE ``.hdf5``/``.dat`` files."""
    for ik in k_order:
        g_off = int(kpt_offsets[ik])
        ng_out = int(ngk[ik])
        plan = unfold_plans[ik]
        if nspin == 2:
            for ispin in (0, 1):
                view = reader.read_into_slab(
                    wfc_specs[(ik, ispin)], b0, b1,
                    buf=buf, g_off=g_off, ng_out=ng_out,
                    nspin=2, ispin=ispin, nspinor=1, unfold_plan=plan,
                )
                health.check_complex_block(view, ispin=ispin, ik=ik, b0=b0)
        else:
            view = reader.read_into_slab(
                wfc_specs[(ik, 0)], b0, b1,
                buf=buf, g_off=g_off, ng_out=ng_out,
                nspin=1, ispin=0, nspinor=nspinor, unfold_plan=plan,
            )
            health.check_complex_block(view, ispin=0, ik=ik, b0=b0)


# ---------------------------------------------------------------------------
# Backend resolution (auto | slabio | h5py-mpio | h5py-serial)
# ---------------------------------------------------------------------------

def _launcher_world_size() -> int:
    """Best-effort MPI/Slurm rank count from launcher env without initializing MPI/JAX."""
    for key in ("SLURM_NTASKS", "PMI_SIZE", "PMIX_SIZE", "PALS_LOCAL_SIZE", "OMPI_COMM_WORLD_SIZE"):
        raw = os.environ.get(key, "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    return 1


def _read_mem_available_mb() -> float | None:
    """Return node available host memory in MiB via ``common.gpu_utils``, or ``None``.

    Callers (:func:`_local_auto_chunk_mb`) reduce the returned cap across all
    ranks before selecting any collective chunk size.
    """
    try:
        from common.gpu_utils import get_host_memory_available_gb

        return float(get_host_memory_available_gb()) * 1024.0
    except (TypeError, ValueError, ImportError, OSError):
        return None


def _estimate_local_ranks(mpi_size: int) -> int:
    """Estimate MPI ranks sharing one compute node (conservative upper bound)."""
    if mpi_size <= 1:
        return 1
    for key in ("PALS_LOCAL_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE"):
        raw = os.environ.get(key, "").strip()
        if raw.isdigit() and int(raw) > 0:
            return min(mpi_size, int(raw))
    raw_nn = os.environ.get("SLURM_STEP_NUM_NODES", "").strip()
    if raw_nn.isdigit() and int(raw_nn) > 0:
        nn = int(raw_nn)
        return max(1, (mpi_size + nn - 1) // nn)
    return mpi_size


def _local_auto_chunk_mb(
    chunk_mb: float | None,
    mpi_size: int,
    *,
    band_bytes: int | None = None,
    max_chunk_mb: float = DEFAULT_CHUNK_MB,
) -> float:
    """Resolve per-rank streaming buffer budget in MiB.

    When ``chunk_mb`` is ``None``, defaults to :data:`DEFAULT_CHUNK_MB` (256 MiB)
    and scales adaptively up to ``max_chunk_mb`` (up to 1 GiB for ``posix-direct``
    ``O_DIRECT`` when ``band_bytes`` exceeds 256 MiB, e.g. 354-797 MiB SOC bands),
    always clamped to ``MemAvailable / (6 * local_ranks)`` (floored at 16 MiB)
    so dense CPU nodes (64-128 ranks/node) cannot OOM even under depth-1 pipelining.
    """
    if chunk_mb is not None:
        return float(chunk_mb)
    target_mb = DEFAULT_CHUNK_MB
    if band_bytes is not None and int(band_bytes) > int(DEFAULT_CHUNK_MB * (1 << 20)):
        band_mb = float(math.ceil(int(band_bytes) / float(1 << 20)))
        target_mb = min(float(max_chunk_mb), max(DEFAULT_CHUNK_MB, band_mb))
    cap = target_mb
    avail_mb = _read_mem_available_mb()
    if avail_mb is not None and avail_mb > 0.0:
        local_ranks = _estimate_local_ranks(mpi_size)
        safe_mb = avail_mb / (6.0 * float(local_ranks))
        cap = max(_MIN_AUTO_CHUNK_MB, min(target_mb, safe_mb))
    return float(cap)


def _is_perfect_square(n: int) -> bool:
    r = math.isqrt(max(0, int(n)))
    return r * r == int(n) and r > 0


def _nearest_squares(n: int) -> str:
    r = max(1, math.isqrt(max(1, int(n))))
    cands = sorted({max(1, (r - 1) ** 2), r * r, (r + 1) ** 2})
    return ", ".join(str(c) for c in cands)


def _resolve_mpi(comm):
    """Resolve ``(comm, rank, size, has_mpio)`` cleanly with optional ``mpi4py``."""
    if comm is not None:
        rank = int(comm.Get_rank())
        size = int(comm.Get_size())
        return comm, rank, size, bool(h5py.get_config().mpi)
    try:
        from mpi4py import MPI  # type: ignore[import-not-found]
    except ImportError:
        return None, 0, 1, False
    world = MPI.COMM_WORLD
    return world, int(world.Get_rank()), int(world.Get_size()), bool(h5py.get_config().mpi)


def _has_jax_installed() -> bool:
    return importlib.util.find_spec("jax") is not None


def _has_mpi4py_installed() -> bool:
    return importlib.util.find_spec("mpi4py") is not None


def _posix_direct_supported() -> bool:
    return sys.byteorder == "little" and hasattr(os, "pwrite")


def _init_slabio_mesh(mesh, *, verbose: bool):
    """Resolve or initialize the LORRAX device mesh for the ``slabio`` backend."""
    global _SLABIO_INITIALIZED_RUNTIME
    import jax
    from common.collectives import resolve_mesh

    if mesh is not None:
        return resolve_mesh(mesh)
    if not jax.distributed.is_initialized() and _launcher_world_size() > 1:
        from runtime import initialize_communicator_stack

        quiet_fn = None if verbose else (lambda *_a, **_k: None)
        stack = initialize_communicator_stack(print_fn=quiet_fn)
        _SLABIO_INITIALIZED_RUNTIME = True
        return stack.mesh
    jax.config.update("jax_enable_x64", True)
    return resolve_mesh()


def _resolve_backend(
    backend: str,
    *,
    workers: int = 1,
    real_or_complex: int = 2,
    mesh=None,
    comm=None,
    verbose: bool = True,
) -> tuple[str, object | None]:
    """Select concrete backend in ``('posix-direct', 'slabio', 'h5py-mpio', 'h5py-serial')``."""
    _load_deps()
    choice = str(backend).strip().lower()
    if choice not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {BACKENDS}.")

    if choice == "h5py-serial":
        return "h5py-serial", None

    if choice == "posix-direct":
        if not _posix_direct_supported():
            raise RuntimeError(
                "--backend posix-direct requires little-endian POSIX with os.pwrite."
            )
        return "posix-direct", None

    if choice == "h5py-mpio":
        if not h5py.get_config().mpi:
            raise RuntimeError(
                f"--backend h5py-mpio requested, but this h5py ({h5py.__version__}) was built "
                "without MPI-IO (h5py.get_config().mpi=False). Use --backend posix-direct "
                "(--workers N) or --backend slabio inside LORRAX's .venv, or run under parallel h5py."
            )
        return "h5py-mpio", None

    if choice == "slabio":
        if not _has_jax_installed():
            raise RuntimeError(
                "--backend slabio requested, but JAX / LORRAX runtime is not installed in this "
                "Python environment. Run inside LORRAX's .venv, or use --backend posix-direct."
            )
        if mesh is None:
            world = _launcher_world_size()
            if world > 1 and not _is_perfect_square(world):
                raise RuntimeError(
                    f"--backend slabio requires a square MPI rank count (LORRAX 2D mesh), "
                    f"got {world} ranks. Re-launch with -n in {{{_nearest_squares(world)}}}, "
                    "or use --backend posix-direct / --backend h5py-mpio."
                )
        resolved_mesh = _init_slabio_mesh(mesh, verbose=verbose)
        from common.collectives import mesh_is_emulated
        from .slab_io import assert_available

        if not mesh_is_emulated(resolved_mesh):
            assert_available()
        return "slabio", resolved_mesh

    # choice == "auto"
    if mesh is not None:
        return _resolve_backend(
            "slabio", workers=workers, real_or_complex=real_or_complex,
            mesh=mesh, comm=comm, verbose=verbose,
        )

    if workers > 1:
        if _posix_direct_supported():
            return "posix-direct", None
        raise RuntimeError(
            f"--workers {workers} requires posix-direct support (little-endian POSIX os.pwrite)."
        )

    if comm is not None:
        sz = int(comm.Get_size())
        if sz > 1:
            if _posix_direct_supported() and real_or_complex == 2:
                return "posix-direct", None
            if h5py.get_config().mpi:
                return "h5py-mpio", None
            if _posix_direct_supported():
                return "posix-direct", None
            raise RuntimeError(
                f"Passed an MPI communicator of size {sz}, but neither posix-direct nor parallel h5py is available."
            )
        return "h5py-serial", None

    world = _launcher_world_size()
    if world <= 1:
        # Check if an already-initialized JAX multi-process runtime is active.
        if "jax" in sys.modules:
            import jax
            if int(jax.process_count()) > 1:
                world = int(jax.process_count())
        if world <= 1:
            return "h5py-serial", None

    # Multi-rank auto selection:
    # 1. If mpi4py is available on little-endian POSIX, prefer posix-direct (5-14 GB/s O_DIRECT,
    #    zero JAX startup, arbitrary rank counts, works with both serial & parallel h5py).
    if _has_mpi4py_installed() and _posix_direct_supported() and real_or_complex == 2:
        return "posix-direct", None

    # 2. Inside LORRAX .venv (no mpi4py) on square multi-rank launches: use native SlabIO.
    if _has_jax_installed() and _is_perfect_square(world):
        try:
            resolved_mesh = _init_slabio_mesh(None, verbose=verbose)
            from common.collectives import mesh_is_emulated
            from .slab_io import probe_availability

            if mesh_is_emulated(resolved_mesh) or probe_availability()[0]:
                return "slabio", resolved_mesh
        except Exception:
            if not h5py.get_config().mpi and not _has_mpi4py_installed():
                raise

    if h5py.get_config().mpi:
        return "h5py-mpio", None

    if _has_mpi4py_installed() and _posix_direct_supported():
        return "posix-direct", None

    if _has_jax_installed() and not _is_perfect_square(world):
        raise RuntimeError(
            f"qe2wfn launched with {world} MPI ranks in serial-h5py LORRAX environment. "
            f"Use single-rank launch with --workers {world} (posix-direct O_DIRECT, no MPI needed!), "
            f"or re-launch SlabIO with square -n in {{{_nearest_squares(world)}}}, "
            "or run under parallel h5py (e.g. NERSC nersc-h5py)."
        )
    raise RuntimeError(
        f"qe2wfn launched with {world} MPI ranks, but no parallel backend (posix-direct/mpi4py, "
        "LORRAX SlabIO, or parallel h5py) is available. On 1 node, launch 1 process with "
        "--workers N for parallel O_DIRECT."
    )


def _pwrite_all(fd: int, mv: memoryview, file_off: int) -> None:
    """Write ``mv`` completely to ``fd`` at ``file_off`` in <=64 MiB syscalls."""
    n = len(mv)
    step = 64 << 20
    for pos in range(0, n, step):
        seg = min(step, n - pos)
        done = 0
        while done < seg:
            w = os.pwrite(fd, mv[pos + done : pos + seg], file_off + pos + done)
            if w <= 0:
                raise OSError(f"Short os.pwrite at offset {file_off + pos + done}: returned {w}.")
            done += w


def _posix_direct_worker_run(
    *,
    worker_rank: int,
    n_workers: int,
    tmp_path: str,
    ds_offset: int,
    mnband: int,
    nrk: int,
    nspin: int,
    nspinor: int,
    flavor: int,
    ngk: np.ndarray,
    kpt_offsets: np.ndarray,
    el_flavor1: np.ndarray | None,
    unfold_plans: Sequence[tuple[np.ndarray, np.ndarray] | None],
    wfc_specs: dict[tuple[int, int], _WfcFileSpec],
    chunk_bytes: int,
    verify_norm: bool,
    progress_cb=None,
) -> tuple[np.ndarray, list[tuple[int, bytes]], bool]:
    """Execute one worker's disjoint slices of ``wfns/coeffs`` using aligned ``O_DIRECT`` pwrite."""
    _load_deps()
    nst = nspin * nspinor
    ngktot = int(np.sum(ngk, dtype=np.int64))
    band_bytes = nst * ngktot * flavor * 8
    health = _HealthTracker(verify_norm=verify_norm)
    edge_writes: list[tuple[int, bytes]] = []
    use_odirect = False

    # Use O_DIRECT strictly on the contiguous all-k band-slab path
    # (flavor=2 and band_bytes <= chunk_bytes, with adaptive chunk_bytes <= 1 GiB
    # keeping 354-797 MiB SOC bands inside use_band_slab with <= 2*n_rounds
    # edge_writes).  The rare > 1 GiB per-k fallback uses clean buffered pwrite
    # directly so it never creates O(mnband * nst * nrk) edge_writes fragments.
    use_band_slab = (flavor == 2 and band_bytes <= chunk_bytes)
    o_direct_flag = getattr(os, "O_DIRECT", 0)
    if use_band_slab and o_direct_flag and (ds_offset % _DIRECT_ALIGN_BYTES == 0):
        try:
            out_fd = os.open(tmp_path, os.O_RDWR | o_direct_flag)
            use_odirect = True
        except OSError:
            out_fd = os.open(tmp_path, os.O_RDWR)
            use_odirect = False
    else:
        out_fd = os.open(tmp_path, os.O_RDWR)

    mm_pool = None
    buf = None
    try:
        with _WfcStreamReader() as reader:
            if flavor == 1:
                assert el_flavor1 is not None
                k0, k1 = _split_range(nrk, worker_rank, n_workers)
                for idx_k, ik in enumerate(range(k0, k1), start=1):
                    g_off = int(kpt_offsets[ik])
                    ng_out = int(ngk[ik])
                    blk_bands = max(1, chunk_bytes // max(1, ng_out * 16))
                    for b0, b1 in _real_wfng_band_blocks(el_flavor1[ik], blk_bands):
                        wfc_c = reader.read_block(
                            wfc_specs[(ik, 0)], b0, b1,
                            nspinor=1, unfold_plan=unfold_plans[ik],
                        )[:, 0, :, :]
                        health.check_complex_block(wfc_c, ispin=0, ik=ik, b0=b0)
                        wfc_r = np.ascontiguousarray(_real_wfng_k(el_flavor1[ik, b0:b1], wfc_c))
                        health.check_real_block(wfc_r, ik=ik, b0=b0)
                        for j, ib in enumerate(range(b0, b1)):
                            foff = ds_offset + (ib * ngktot + g_off) * 8
                            _pwrite_all(out_fd, memoryview(wfc_r[j]).cast("B"), foff)
                    if progress_cb is not None:
                        progress_cb(min(nrk, idx_k * n_workers), idx_k == (k1 - k0))
            elif use_band_slab:
                blk_bands = max(1, chunk_bytes // max(1, band_bytes))
                round_cap = n_workers * blk_bands
                n_rounds = max(1, (mnband + round_cap - 1) // round_cap)
                k_order = [(step + worker_rank) % nrk for step in range(nrk)]

                max_local_nb = 0
                for rnd in range(n_rounds):
                    sb0, sb1 = _split_range(mnband, rnd, n_rounds)
                    ob0, ob1 = _split_range(sb1 - sb0, worker_rank, n_workers)
                    if ob1 - ob0 > max_local_nb:
                        max_local_nb = ob1 - ob0

                if max_local_nb > 0:
                    pool_bytes = max_local_nb * band_bytes + 2 * _DIRECT_ALIGN_BYTES
                    mm_pool = mmap.mmap(-1, pool_bytes)

                for rnd in range(n_rounds):
                    sb0, sb1 = _split_range(mnband, rnd, n_rounds)
                    ob0, ob1 = _split_range(sb1 - sb0, worker_rank, n_workers)
                    r_b0 = sb0 + ob0
                    r_b1 = sb0 + ob1
                    nb_cur = max(0, r_b1 - r_b0)
                    if nb_cur > 0:
                        assert mm_pool is not None
                        nbytes = nb_cur * band_bytes
                        file_off = ds_offset + r_b0 * band_bytes
                        mem_pad = (file_off % _DIRECT_ALIGN_BYTES) if use_odirect else 0
                        buf = np.frombuffer(
                            mm_pool,
                            dtype=np.float64,
                            count=nb_cur * nst * ngktot * 2,
                            offset=mem_pad,
                        ).reshape(nb_cur, nst, ngktot, 2)
                        _fill_band_slab(
                            buf,
                            b0=r_b0, b1=r_b1,
                            k_order=k_order,
                            kpt_offsets=kpt_offsets,
                            ngk=ngk,
                            nspin=nspin,
                            nspinor=nspinor,
                            unfold_plans=unfold_plans,
                            wfc_specs=wfc_specs,
                            reader=reader,
                            health=health,
                        )
                        mm_mv = memoryview(mm_pool)
                        try:
                            if use_odirect:
                                head_rem = (-file_off) % _DIRECT_ALIGN_BYTES
                                head_len = min(head_rem, nbytes)
                                body_len = ((nbytes - head_len) // _DIRECT_ALIGN_BYTES) * _DIRECT_ALIGN_BYTES
                                tail_off = head_len + body_len
                                tail_len = nbytes - tail_off
                                if head_len > 0:
                                    edge_writes.append(
                                        (file_off, bytes(mm_mv[mem_pad : mem_pad + head_len]))
                                    )
                                if body_len > 0:
                                    _pwrite_all(
                                        out_fd,
                                        mm_mv[mem_pad + head_len : mem_pad + head_len + body_len],
                                        file_off + head_len,
                                    )
                                if tail_len > 0:
                                    edge_writes.append(
                                        (
                                            file_off + tail_off,
                                            bytes(mm_mv[mem_pad + tail_off : mem_pad + nbytes]),
                                        )
                                    )
                            else:
                                _pwrite_all(out_fd, mm_mv[:nbytes], file_off)
                        finally:
                            mm_mv.release()
                        buf = None
                    if progress_cb is not None:
                        progress_cb(sb1, rnd + 1 == n_rounds)
            else:
                # Rare > 1 GiB-per-band streaming fallback: disjoint bands per worker
                # using buffered pwrite directly (zero edge_writes fragmentation).
                b_start, b_end = _split_range(mnband, worker_rank, n_workers)
                k_order = [(step + worker_rank) % nrk for step in range(nrk)]

                def _write_k_segment(seg_arr: np.ndarray, foff: int) -> None:
                    seg_mv = memoryview(seg_arr).cast("B")
                    try:
                        if len(seg_mv) > 0:
                            _pwrite_all(out_fd, seg_mv, foff)
                    finally:
                        seg_mv.release()

                for step_i, ik in enumerate(k_order, start=1):
                    if b_end <= b_start:
                        continue
                    g_off = int(kpt_offsets[ik])
                    ng_out = int(ngk[ik])
                    plan_k = unfold_plans[ik]
                    bytes_per_band_k = nspinor * ng_out * 16
                    blk_bands = max(1, chunk_bytes // max(1, bytes_per_band_k))
                    if nspin == 2:
                        for ispin in (0, 1):
                            for r_b0 in range(b_start, b_end, blk_bands):
                                r_b1 = min(r_b0 + blk_bands, b_end)
                                blk = np.ascontiguousarray(
                                    reader.read_block(
                                        wfc_specs[(ik, ispin)], r_b0, r_b1,
                                        nspinor=1, unfold_plan=plan_k,
                                    )[:, 0, :, :]
                                )
                                health.check_complex_block(blk, ispin=ispin, ik=ik, b0=r_b0)
                                for j, ib in enumerate(range(r_b0, r_b1)):
                                    foff = ds_offset + ((ib * nst + ispin) * ngktot + g_off) * 16
                                    _write_k_segment(blk[j], foff)
                    else:
                        for r_b0 in range(b_start, b_end, blk_bands):
                            r_b1 = min(r_b0 + blk_bands, b_end)
                            blk = np.ascontiguousarray(
                                reader.read_block(
                                    wfc_specs[(ik, 0)], r_b0, r_b1,
                                    nspinor=nspinor, unfold_plan=plan_k,
                                )
                            )
                            health.check_complex_block(blk, ispin=0, ik=ik, b0=r_b0)
                            for j, ib in enumerate(range(r_b0, r_b1)):
                                for s_i in range(nspinor):
                                    foff = ds_offset + ((ib * nst + s_i) * ngktot + g_off) * 16
                                    _write_k_segment(blk[j, s_i], foff)
                    if progress_cb is not None:
                        progress_cb(step_i, step_i == nrk)
    finally:
        buf = None
        if mm_pool is not None:
            try:
                mm_pool.close()
            except BufferError:
                pass
        if not use_odirect:
            try:
                os.fsync(out_fd)
            except OSError:
                pass
        os.close(out_fd)

    return health.encode_record(), edge_writes, use_odirect


def _posix_direct_mp_entry(payload: tuple, res_q) -> None:
    """Top-level multiprocessing worker entry for ``--workers > 1``."""
    _load_deps()
    worker_rank = int(payload[0])
    try:
        (
            worker_rank, n_workers, tmp_path, ds_offset,
            mnband, nrk, nspin, nspinor, flavor,
            ngk, kpt_offsets, el_flavor1, unfold_plans, wfc_specs,
            chunk_bytes, verify_norm,
        ) = payload

        def _prog_cb(done_items: int, is_last: bool) -> None:
            if worker_rank == 0:
                res_q.put(("prog", int(done_items), bool(is_last)))

        rec, edges, used_od = _posix_direct_worker_run(
            worker_rank=worker_rank,
            n_workers=n_workers,
            tmp_path=tmp_path,
            ds_offset=ds_offset,
            mnband=mnband,
            nrk=nrk,
            nspin=nspin,
            nspinor=nspinor,
            flavor=flavor,
            ngk=ngk,
            kpt_offsets=kpt_offsets,
            el_flavor1=el_flavor1,
            unfold_plans=unfold_plans,
            wfc_specs=wfc_specs,
            chunk_bytes=chunk_bytes,
            verify_norm=verify_norm,
            progress_cb=_prog_cb if worker_rank == 0 else None,
        )
        res_q.put(("done", worker_rank, rec, edges, used_od))
    except BaseException as exc:
        import traceback
        res_q.put(("err", worker_rank, type(exc).__name__, str(exc), traceback.format_exc()))


def _convert_posix_direct(
    save_dir: str | os.PathLike[str],
    out_resolved: Path,
    *,
    workers: int,
    kgrid: Sequence[int] | None,
    kshift: Sequence[float] | None,
    nbnd: int | None,
    real_or_complex: int,
    symm_type: str,
    chunk_mb: float | None,
    verify_norm: bool,
    copy_schema: bool,
    require_charge_density: bool,
    comm,
    log_file: str | os.PathLike[str] | None,
    verbose: bool,
    t0: float,
) -> ConvertResult:
    """Convert QE ``*.save/`` to ``WFN.h5`` using aligned contiguous HDF5 + parallel ``O_DIRECT``.

    Rank 0 writes the complete HDF5 metadata skeleton (``mf_header/*``, ``wfns/gvecs``,
    and 4 MiB-aligned contiguous ``wfns/coeffs`` with ``H5D_FILL_TIME_NEVER``) and closes
    the HDF5 file. All ranks (MPI) or local workers (``--workers N``) then stream
    disjoint band slabs directly into ``[ds_offset, ds_offset + coeffs_bytes)`` using
    zero-copy 4 KiB-aligned ``O_DIRECT`` ``os.pwrite`` (bypassing Linux VFS single-inode
    ``i_rwsem`` serialization for 5–14 GB/s on 1 node!). Any tiny (<4 KiB) unaligned
    head/tail edge bytes are flushed by rank 0 via buffered ``pwrite`` + ``fsync`` after
    a barrier before atomic ``os.replace``.
    """
    _load_deps()
    use_mp_pool = False
    if comm is not None:
        rank = int(comm.Get_rank())
        n_workers = int(comm.Get_size())
        use_mpi = n_workers > 1
    elif workers > 1:
        world = _launcher_world_size()
        if world > 1:
            raise RuntimeError(
                f"Cannot combine --workers {workers} with multi-rank MPI launch ({world} ranks); "
                "use either single-rank launch with --workers N OR multi-rank MPI with --workers 1."
            )
        comm, rank, n_workers, use_mpi, use_mp_pool = None, 0, int(workers), False, True
    else:
        comm, rank, n_workers, _ = _resolve_mpi(None)
        use_mpi = comm is not None and n_workers > 1

    # Phase 1: Rank 0 preflight + scan + complete HDF5 skeleton creation.
    meta: QEMetadata | None = None
    save_format: str = "hdf5"
    ngk: np.ndarray | None = None
    unfold_plans: list[tuple[np.ndarray, np.ndarray] | None] | None = None
    wfc_specs: dict[tuple[int, int], _WfcFileSpec] | None = None
    header_ng: int = 0
    tmp_path_str: str | None = None
    ds_offset: int = -1
    stripe_info: tuple[int, int] | None = None
    phase1_exc: BaseException | None = None
    phase1_err_info: tuple[str, str] | None = None

    if rank == 0:
        try:
            (
                report, meta, gspace_components, ngk, wfns_gvecs, unfold_plans, wfc_specs
            ) = _preflight_and_scan_save(
                save_dir,
                kgrid=kgrid,
                kshift=kshift,
                nbnd=nbnd,
                symm_type=symm_type,
                real_or_complex=real_or_complex,
                require_charge_density=require_charge_density,
            )
            save_format = report.save_format
            header_ng = int(gspace_components.shape[0])
            nst = int(meta.nspin * meta.nspinor)
            ngktot = int(np.sum(ngk, dtype=np.int64))
            coeffs_shape = (int(meta.mnband), nst, ngktot, int(meta.flavor))
            coeffs_bytes = int(np.prod(coeffs_shape, dtype=np.int64)) * 8

            out_resolved.parent.mkdir(parents=True, exist_ok=True)
            tmp_path_str = str(out_resolved.parent / f".{out_resolved.name}.qe2wfn.{os.getpid()}.tmp")
            _warn_dvs_if_large(str(out_resolved), coeffs_bytes, verbose)
            stripe_info = prestripe_new_file(
                tmp_path_str, expected_bytes=coeffs_bytes, nranks=n_workers
            )

            align_bytes = (
                _H5_LARGE_ALIGN_BYTES if coeffs_bytes >= _H5_LARGE_ALIGN_THRESHOLD
                else _DIRECT_ALIGN_BYTES
            )
            header_tables = _header_dataset_map(meta, ngk, gspace_components)
            with _create_aligned_h5(tmp_path_str, align_bytes=align_bytes) as h5f:
                for grp in (
                    "mf_header",
                    "mf_header/kpoints",
                    "mf_header/gspace",
                    "mf_header/symmetry",
                    "mf_header/crystal",
                    "wfns",
                ):
                    h5f.create_group(grp)
                for name, val in header_tables.items():
                    h5f.create_dataset(name, data=val)
                h5f.create_dataset("wfns/gvecs", data=wfns_gvecs)
                coeffs_ds = _create_coeffs_dataset_nofill(h5f, coeffs_shape)
                ds_offset = int(coeffs_ds.id.get_offset())

            if ds_offset < 0 or (ds_offset % _DIRECT_ALIGN_BYTES) != 0:
                raise RuntimeError(
                    f"Contiguous wfns/coeffs dataset offset {ds_offset} is not 4 KiB-aligned."
                )
            # Ensure file size covers the full dataset without shrinking past HDF5 stored_eof.
            cur_sz = os.path.getsize(tmp_path_str)
            fd0 = os.open(tmp_path_str, os.O_RDWR)
            try:
                if cur_sz < ds_offset + coeffs_bytes:
                    os.ftruncate(fd0, ds_offset + coeffs_bytes)
                os.fsync(fd0)
            finally:
                os.close(fd0)
            del header_tables, gspace_components, wfns_gvecs
        except BaseException as exc:
            phase1_exc = exc
            phase1_err_info = (type(exc).__name__, str(exc))
            if tmp_path_str is not None and os.path.lexists(tmp_path_str):
                try:
                    os.unlink(tmp_path_str)
                except OSError:
                    pass

    if use_mpi:
        bcast_pkg = (
            (phase1_err_info, meta, save_format, ngk, unfold_plans, wfc_specs, header_ng, tmp_path_str, ds_offset)
            if rank == 0 else None
        )
        (
            phase1_err_info, meta, save_format, ngk, unfold_plans, wfc_specs, header_ng, tmp_path_str, ds_offset
        ) = comm.bcast(bcast_pkg, root=0)
        if phase1_err_info is not None:
            if phase1_exc is not None:
                raise phase1_exc
            raise RuntimeError(
                f"Rank 0 failed during qe2wfn preflight ({phase1_err_info[0]}): {phase1_err_info[1]}"
            )
    elif phase1_exc is not None:
        raise phase1_exc

    assert meta is not None and ngk is not None and unfold_plans is not None
    assert wfc_specs is not None and tmp_path_str is not None

    nst = int(meta.nspin * meta.nspinor)
    ngktot = int(np.sum(ngk, dtype=np.int64))
    ngkmax = int(np.max(ngk))
    kpt_offsets = np.zeros(meta.nrk + 1, dtype=np.int64)
    np.cumsum(ngk, dtype=np.int64, out=kpt_offsets[1:])
    coeffs_shape = (int(meta.mnband), nst, ngktot, int(meta.flavor))
    coeffs_bytes = int(np.prod(coeffs_shape, dtype=np.int64)) * 8

    bytes_per_band_all_k = nst * ngktot * int(meta.flavor) * 8
    local_cmb = _local_auto_chunk_mb(
        chunk_mb,
        n_workers,
        band_bytes=bytes_per_band_all_k if int(meta.flavor) == 2 else None,
        max_chunk_mb=_MAX_DIRECT_AUTO_CHUNK_MB,
    )
    if chunk_mb is None and use_mpi:
        eff_chunk_mb = float(min(comm.allgather(local_cmb)))
    else:
        eff_chunk_mb = local_cmb
    chunk_bytes = max(1 << 20, int(eff_chunk_mb * (1 << 20)))
    total_items = meta.nrk if meta.flavor == 1 else (
        meta.mnband if bytes_per_band_all_k <= chunk_bytes else meta.nrk
    )
    item_label = "kpts" if (meta.flavor == 1 or bytes_per_band_all_k > chunk_bytes) else "bands"
    el_f1 = meta.el[0] if meta.flavor == 1 else None

    with _ProgressReporter(
        enabled=(rank == 0 and verbose),
        total_items=total_items,
        item_label=item_label,
        total_bytes=coeffs_bytes,
        log_file=log_file,
    ) as prog:
        prog.header(
            meta=meta,
            save_format=save_format,
            out_path=out_resolved,
            ng=header_ng,
            ngktot=ngktot,
            coeffs_bytes=coeffs_bytes,
            backend="posix-direct",
            mpi_size=n_workers,
            stripe_info=stripe_info,
        )

        try:
            if use_mp_pool:
                # Single-node multiprocessing: zero MPI / zero JAX needed!
                start_method = (
                    "fork"
                    if (sys.platform.startswith("linux") and "jax" not in sys.modules)
                    else "spawn"
                )
                ctx = mp.get_context(start_method)
                res_q = ctx.Queue()
                procs = []
                for w_rank in range(n_workers):
                    payload = (
                        w_rank, n_workers, tmp_path_str, ds_offset,
                        int(meta.mnband), int(meta.nrk), int(meta.nspin), int(meta.nspinor), int(meta.flavor),
                        ngk, kpt_offsets, el_f1, unfold_plans, wfc_specs,
                        chunk_bytes, verify_norm,
                    )
                    pr = ctx.Process(target=_posix_direct_mp_entry, args=(payload, res_q))
                    pr.start()
                    procs.append(pr)

                import queue as _queue

                done_cnt = 0
                done_workers: set[int] = set()
                health_rows: list[np.ndarray] = []
                all_edges: list[list[tuple[int, bytes]]] = []
                first_err: tuple[int, str, str, str] | None = None
                try:
                    while done_cnt < n_workers:
                        try:
                            msg = res_q.get(timeout=5.0)
                        except _queue.Empty:
                            dead = [
                                (i, pr.exitcode)
                                for i, pr in enumerate(procs)
                                if i not in done_workers and not pr.is_alive()
                            ]
                            if dead:
                                try:
                                    msg = res_q.get_nowait()
                                except _queue.Empty:
                                    raise RuntimeError(
                                        "qe2wfn posix-direct worker(s) terminated abnormally "
                                        f"without reporting completion: {dead}"
                                    )
                            else:
                                continue
                        tag = msg[0]
                        if tag == "prog":
                            prog.update(msg[1], force=msg[2])
                        elif tag == "done":
                            done_cnt += 1
                            done_workers.add(int(msg[1]))
                            health_rows.append(msg[2])
                            if msg[3]:
                                all_edges.append(msg[3])
                        elif tag == "err":
                            done_cnt += 1
                            done_workers.add(int(msg[1]))
                            if first_err is None:
                                first_err = (msg[1], msg[2], msg[3], msg[4])
                except BaseException:
                    for pr in procs:
                        if pr.is_alive():
                            pr.terminate()
                    raise
                finally:
                    for pr in procs:
                        pr.join(timeout=10.0)
                    res_q.close()
                if first_err is not None:
                    raise RuntimeError(
                        f"qe2wfn posix-direct worker {first_err[0]} failed "
                        f"({first_err[1]}): {first_err[2]}"
                    )
                bad_exit = [i for i, pr in enumerate(procs) if pr.exitcode not in (0, None)]
                if bad_exit:
                    raise RuntimeError(f"qe2wfn posix-direct worker(s) {bad_exit} exited abnormally.")
                gathered_health = np.stack(health_rows, axis=0)
            else:
                def _mpi_prog(done_items: int, is_last: bool) -> None:
                    if rank == 0:
                        prog.update(done_items, force=is_last)

                local_err: tuple[int, str, str] | None = None
                local_rec = None
                local_edges: list[tuple[int, bytes]] = []
                try:
                    local_rec, local_edges, _used_od = _posix_direct_worker_run(
                        worker_rank=rank,
                        n_workers=n_workers,
                        tmp_path=tmp_path_str,
                        ds_offset=ds_offset,
                        mnband=int(meta.mnband),
                        nrk=int(meta.nrk),
                        nspin=int(meta.nspin),
                        nspinor=int(meta.nspinor),
                        flavor=int(meta.flavor),
                        ngk=ngk,
                        kpt_offsets=kpt_offsets,
                        el_flavor1=el_f1,
                        unfold_plans=unfold_plans,
                        wfc_specs=wfc_specs,
                        chunk_bytes=chunk_bytes,
                        verify_norm=verify_norm,
                        progress_cb=_mpi_prog if rank == 0 else None,
                    )
                except BaseException as exc:
                    if not use_mpi:
                        raise
                    local_err = (int(rank), type(exc).__name__, str(exc))
                if use_mpi:
                    all_errs = [e for e in (comm.allgather(local_err) or []) if e is not None]
                    if all_errs:
                        r_bad, etype, emsg = all_errs[0]
                        raise RuntimeError(
                            f"qe2wfn posix-direct rank {r_bad} failed ({etype}): {emsg}"
                        )
                    comm.Barrier()
                    gathered_health = np.stack(comm.allgather(local_rec), axis=0)
                    gathered_edges = comm.gather(local_edges, root=0)
                    all_edges = [e for e in (gathered_edges or []) if e]
                else:
                    gathered_health = local_rec[None, :]
                    all_edges = [local_edges] if local_edges else []

            # Validate health across all workers BEFORE flushing edges & atomic commit.
            global_max_norm_err = _HealthTracker.raise_if_unhealthy(
                gathered_health, verify_norm=verify_norm
            )

            file_bytes = 0
            if rank == 0:
                fd_edge = os.open(tmp_path_str, os.O_RDWR)
                try:
                    for worker_edges in all_edges:
                        for foff, data in worker_edges:
                            _pwrite_all(fd_edge, memoryview(data), foff)
                    os.fsync(fd_edge)
                finally:
                    os.close(fd_edge)
                os.replace(tmp_path_str, out_resolved)
                file_bytes = int(out_resolved.stat().st_size)
                if copy_schema:
                    _copy_schema_atomic(meta.schema_path, out_resolved)
            if use_mpi:
                file_bytes = int(comm.bcast(file_bytes, root=0))
        except BaseException:
            if rank == 0:
                try:
                    if os.path.lexists(tmp_path_str):
                        os.unlink(tmp_path_str)
                except OSError:
                    pass
            raise

        elapsed_s = max(1.0e-9, time.monotonic() - t0)
        throughput_gb_s = (file_bytes / 1.0e9) / elapsed_s
        prog.summary(
            out_path=out_resolved,
            file_bytes=file_bytes,
            elapsed_s=elapsed_s,
            throughput_gb_s=throughput_gb_s,
            max_norm_err=global_max_norm_err,
            n_states=int(meta.mnband) * int(meta.nrk) * int(meta.nspin),
        )

    return ConvertResult(
        out_path=str(out_resolved),
        save_dir=meta.save_dir,
        ng=header_ng,
        ngktot=ngktot,
        ngkmax=ngkmax,
        coeffs_shape=coeffs_shape,
        coeffs_bytes=coeffs_bytes,
        file_bytes=file_bytes,
        elapsed_s=elapsed_s,
        throughput_gb_s=throughput_gb_s,
        mpi_size=n_workers,
        used_mpio=(n_workers > 1),
        max_norm_err=global_max_norm_err,
        metadata=meta,
        backend="posix-direct",
        save_format=save_format,
    )


def _warn_dvs_if_large(out_path: str, expected_bytes: int, verbose: bool) -> None:
    if not verbose:
        return
    try:
        from .paths import DVS_COLLECTIVE_LIMIT, dvs_reason
        reason = dvs_reason(out_path)
    except Exception:
        return
    if reason is not None and expected_bytes > DVS_COLLECTIVE_LIMIT:
        print(
            f"[qe2wfn] WARNING: writing {expected_bytes / 1e9:.2f} GB to {out_path} ({reason}); "
            "Lustre scratch ($PSCRATCH) is strongly recommended for large collective writes.",
            file=sys.stderr,
            flush=True,
        )


# ---------------------------------------------------------------------------
# Backend 1: LORRAX native SlabIO / PHDF5 (async independent MPI-IO)
# ---------------------------------------------------------------------------

def _convert_slabio(
    save_dir: str | os.PathLike[str],
    out_resolved: Path,
    *,
    mesh,
    kgrid: Sequence[int] | None,
    kshift: Sequence[float] | None,
    nbnd: int | None,
    real_or_complex: int,
    symm_type: str,
    chunk_mb: float | None,
    verify_norm: bool,
    copy_schema: bool,
    require_charge_density: bool,
    log_file: str | os.PathLike[str] | None,
    verbose: bool,
    t0: float,
) -> ConvertResult:
    """Convert QE ``*.save/`` to ``WFN.h5`` using LORRAX's native :class:`file_io.slab_io.SlabIO`."""
    _load_deps()
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import (
        agree_io_error,
        all_gather_processes,
        barrier,
        device_put_process_tiles,
        mesh_is_emulated,
        process_count,
        process_rank,
    )
    from .commit_state import _resolve_striping, rank0_read_payload
    from .slab_io import SlabIO

    rank = int(process_rank())
    mpi_size = int(process_count())
    mesh_size = int(mesh.devices.size)

    # Phase 1: Rank 0 preflight + header/gvec scan; broadcast lightweight worker plan via KV store.
    r0_meta: QEMetadata | None = None
    r0_header_tables: dict[str, np.ndarray] | None = None
    r0_wfns_gvecs: np.ndarray | None = None

    def _r0_preflight():
        nonlocal r0_meta, r0_header_tables, r0_wfns_gvecs
        report, meta, gspace_comp, ngk_arr, gvecs_arr, unfold_list, specs = _preflight_and_scan_save(
            save_dir,
            kgrid=kgrid,
            kshift=kshift,
            nbnd=nbnd,
            symm_type=symm_type,
            real_or_complex=real_or_complex,
            require_charge_density=require_charge_density,
        )
        r0_meta = meta
        r0_header_tables = _header_dataset_map(meta, ngk_arr, gspace_comp)
        r0_wfns_gvecs = gvecs_arr
        out_resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = str(out_resolved.parent / f".{out_resolved.name}.qe2wfn.{os.getpid()}.tmp")
        specs_ser = [
            (ik, ispin, s.path, s.fmt, s.igwx, s.nbnd_file, s.data_offset, s.band_rec_stride)
            for (ik, ispin), s in sorted(specs.items())
        ]
        return {
            "save_dir": meta.save_dir,
            "schema_path": meta.schema_path,
            "save_format": report.save_format,
            "nrk": int(meta.nrk),
            "mnband": int(meta.mnband),
            "nspin": int(meta.nspin),
            "nspinor": int(meta.nspinor),
            "flavor": int(meta.flavor),
            "gamma_only": bool(meta.gamma_only),
            "ng": int(report.ng),
            "ngk": ngk_arr,
            "el_flavor1": meta.el[0] if meta.flavor == 1 else None,
            "unfold_plans": unfold_list,
            "wfc_specs": specs_ser,
            "tmp_path": tmp_path,
        }

    plan = rank0_read_payload(
        str(out_resolved), stage="qe2wfn.preflight", read=_r0_preflight, mesh=mesh
    )
    nrk = int(plan["nrk"])
    mnband = int(plan["mnband"])
    nspin = int(plan["nspin"])
    nspinor = int(plan["nspinor"])
    flavor = int(plan["flavor"])
    save_format = str(plan["save_format"])
    header_ng = int(plan["ng"])
    ngk = np.asarray(plan["ngk"], dtype=np.int32)
    unfold_plans = plan["unfold_plans"]
    wfc_specs = {
        (int(ik), int(ispin)): _WfcFileSpec(
            path=str(p), fmt=str(fmt), igwx=int(igwx), nbnd_file=int(nbf),
            data_offset=int(doff), band_rec_stride=int(stride),
        )
        for ik, ispin, p, fmt, igwx, nbf, doff, stride in plan["wfc_specs"]
    }
    tmp_path_str = str(plan["tmp_path"])

    nst = nspin * nspinor
    ngktot = int(np.sum(ngk, dtype=np.int64))
    ngkmax = int(np.max(ngk))
    kpt_offsets = np.zeros(nrk + 1, dtype=np.int64)
    np.cumsum(ngk, dtype=np.int64, out=kpt_offsets[1:])
    coeffs_shape = (mnband, nst, ngktot, flavor)
    coeffs_bytes = int(np.prod(coeffs_shape, dtype=np.int64)) * 8

    stripe_info = None
    if rank == 0 and not mesh_is_emulated(mesh):
        try:
            sc, su = _resolve_striping(mpi_size)
            if sc > 0:
                stripe_info = (sc, su)
        except Exception:
            stripe_info = None

    local_cmb = _local_auto_chunk_mb(chunk_mb, mpi_size)
    if chunk_mb is None and mpi_size > 1:
        eff_chunk_mb = float(np.min(all_gather_processes(np.array([local_cmb], dtype=np.float64))))
    else:
        eff_chunk_mb = local_cmb
    chunk_bytes = max(1 << 20, int(eff_chunk_mb * (1 << 20)))
    bytes_per_band_all_k = nst * ngktot * 16
    band_sharding = NamedSharding(mesh, P(tuple(mesh.axis_names), None, None, None))
    health = _HealthTracker(verify_norm=verify_norm)
    k_order = [(step + rank) % nrk for step in range(nrk)]

    total_items = nrk if flavor == 1 else (
        mnband if bytes_per_band_all_k <= chunk_bytes else nrk * mnband
    )
    item_label = "kpts" if flavor == 1 else ("bands" if bytes_per_band_all_k <= chunk_bytes else "k*bands")

    with _ProgressReporter(
        enabled=(rank == 0 and verbose),
        total_items=total_items,
        item_label=item_label,
        total_bytes=coeffs_bytes,
        log_file=log_file,
    ) as prog:
        if rank == 0 and r0_meta is not None:
            prog.header(
                meta=r0_meta,
                save_format=save_format,
                out_path=out_resolved,
                ng=header_ng,
                ngktot=ngktot,
                coeffs_bytes=coeffs_bytes,
                backend="slabio",
                mpi_size=mpi_size,
                stripe_info=stripe_info,
            )

        try:
            with SlabIO(tmp_path_str, mode="w", mesh=mesh, expected_bytes=coeffs_bytes) as io:
                io.create_dataset("wfns/coeffs", shape=coeffs_shape, dtype=np.float64)
                hdr_err: BaseException | None = None
                if rank == 0:
                    try:
                        assert r0_header_tables is not None and r0_wfns_gvecs is not None
                        for name, val in r0_header_tables.items():
                            io.write_attr(name, val)
                        io.write_attr("wfns/gvecs", r0_wfns_gvecs)
                    except BaseException as exc:
                        hdr_err = exc
                agree_io_error(hdr_err, path=tmp_path_str, stage="qe2wfn.slabio.header")

                with _WfcStreamReader() as reader:
                    prev_slab = None
                    if flavor == 1:
                        el_f1 = np.asarray(plan["el_flavor1"], dtype=np.float64)
                        for ik in range(nrk):
                            g_off = int(kpt_offsets[ik])
                            ng_out = int(ngk[ik])
                            blk_bands = max(1, chunk_bytes // max(1, ng_out * 16))
                            for b0, b1 in _real_wfng_band_blocks(el_f1[ik], blk_bands):
                                nb_blk = b1 - b0
                                local_err: BaseException | None = None
                                slab_arr = None
                                try:
                                    wfc_c = reader.read_block(
                                        wfc_specs[(ik, 0)], b0, b1,
                                        nspinor=1, unfold_plan=unfold_plans[ik],
                                    )[:, 0, :, :]
                                    health.check_complex_block(wfc_c, ispin=0, ik=ik, b0=b0)
                                    wfc_r = _real_wfng_k(el_f1[ik, b0:b1], wfc_c)
                                    health.check_real_block(wfc_r, ik=ik, b0=b0)
                                    local_cap = max(1, -(-nb_blk // mesh_size))
                                    carrier_nb = mesh_size * local_cap

                                    def _tile_real(idx, _wr=wfc_r, _ng=ng_out, _nbb=nb_blk):
                                        sl = idx[0]
                                        cap = sl.stop - sl.start
                                        lb0 = sl.start
                                        lb1 = min(_nbb, sl.stop)
                                        nb_r = max(0, lb1 - lb0)
                                        out_t = np.zeros((cap, 1, _ng, 1), dtype=np.float64)
                                        if nb_r > 0:
                                            out_t[:nb_r, 0, :, :] = _wr[lb0:lb1]
                                        return out_t

                                    slab_arr = device_put_process_tiles(
                                        (carrier_nb, 1, ng_out, 1), band_sharding, _tile_real
                                    )
                                except BaseException as exc:
                                    local_err = exc
                                agree_io_error(
                                    local_err, path=tmp_path_str,
                                    stage=f"qe2wfn.slabio.real.k{ik}.b{b0}",
                                )
                                if prev_slab is not None:
                                    io.sync_writes()
                                    if hasattr(prev_slab, "delete") and not prev_slab.is_deleted():
                                        prev_slab.delete()
                                    del prev_slab
                                io.write_slab(
                                    "wfns/coeffs",
                                    slab_arr,
                                    offset=(b0, 0, g_off, 0),
                                    valid_shape=(nb_blk, 1, ng_out, 1),
                                )
                                prev_slab = slab_arr
                            prog.update(ik + 1, force=(ik + 1 == nrk))
                        io.sync_writes()
                        if prev_slab is not None and hasattr(prev_slab, "delete") and not prev_slab.is_deleted():
                            prev_slab.delete()
                        prev_slab = None
                    elif bytes_per_band_all_k <= chunk_bytes:
                        blk_bands = max(1, chunk_bytes // max(1, bytes_per_band_all_k))
                        round_cap = mesh_size * blk_bands
                        n_rounds = max(1, (mnband + round_cap - 1) // round_cap)
                        for rnd in range(n_rounds):
                            slab_b0, slab_b1 = _split_range(mnband, rnd, n_rounds)
                            nb_valid = slab_b1 - slab_b0
                            local_cap = max(1, -(-nb_valid // mesh_size))
                            carrier_nb = mesh_size * local_cap

                            def _tile_all_k(idx, _sb0=slab_b0, _sb1=slab_b1):
                                sl = idx[0]
                                cap = sl.stop - sl.start
                                g_b0 = _sb0 + sl.start
                                g_b1 = min(_sb1, _sb0 + sl.stop)
                                nb_r = max(0, g_b1 - g_b0)
                                tile = np.empty((cap, nst, ngktot, 2), dtype=np.float64)
                                if nb_r > 0:
                                    _fill_band_slab(
                                        tile[:nb_r],
                                        b0=g_b0, b1=g_b1,
                                        k_order=k_order,
                                        kpt_offsets=kpt_offsets,
                                        ngk=ngk,
                                        nspin=nspin,
                                        nspinor=nspinor,
                                        unfold_plans=unfold_plans,
                                        wfc_specs=wfc_specs,
                                        reader=reader,
                                        health=health,
                                    )
                                if nb_r < cap:
                                    tile[nb_r:] = 0.0
                                return tile

                            local_err = None
                            slab_arr = None
                            try:
                                slab_arr = device_put_process_tiles(
                                    (carrier_nb, nst, ngktot, 2), band_sharding, _tile_all_k
                                )
                            except BaseException as exc:
                                local_err = exc
                            agree_io_error(
                                local_err, path=tmp_path_str,
                                stage=f"qe2wfn.slabio.allk.r{rnd}",
                            )
                            if prev_slab is not None:
                                # Strict depth-1 pipelining: overlaps round `rnd` reads with
                                # round `rnd-1` Lustre writes while hard-capping in-flight RAM.
                                io.sync_writes()
                                if hasattr(prev_slab, "delete") and not prev_slab.is_deleted():
                                    prev_slab.delete()
                                del prev_slab
                            io.write_slab(
                                "wfns/coeffs",
                                slab_arr,
                                offset=(slab_b0, 0, 0, 0),
                                valid_shape=(nb_valid, nst, ngktot, 2),
                            )
                            prev_slab = slab_arr
                            if n_rounds > 1 and rnd + 1 < n_rounds:
                                prog.update(slab_b1)
                        io.sync_writes()
                        if prev_slab is not None and hasattr(prev_slab, "delete") and not prev_slab.is_deleted():
                            prev_slab.delete()
                        prev_slab = None
                        prog.update(mnband, force=True)
                    else:
                        # Huge-ngktot streaming fallback: per-k band slabs bounded by chunk_mb.
                        done_kb = 0
                        for ik in range(nrk):
                            g_off = int(kpt_offsets[ik])
                            ng_out = int(ngk[ik])
                            plan_k = unfold_plans[ik]
                            bytes_per_band_k = nst * ng_out * 16
                            blk_bands = max(1, chunk_bytes // max(1, bytes_per_band_k))
                            round_cap = mesh_size * blk_bands
                            n_rounds_k = max(1, (mnband + round_cap - 1) // round_cap)
                            for rnd in range(n_rounds_k):
                                slab_b0, slab_b1 = _split_range(mnband, rnd, n_rounds_k)
                                nb_valid = slab_b1 - slab_b0
                                local_cap = max(1, -(-nb_valid // mesh_size))
                                carrier_nb = mesh_size * local_cap

                                def _tile_one_k(
                                    idx, _ik=ik, _ng=ng_out, _pk=plan_k, _sb0=slab_b0, _sb1=slab_b1
                                ):
                                    sl = idx[0]
                                    cap = sl.stop - sl.start
                                    g_b0 = _sb0 + sl.start
                                    g_b1 = min(_sb1, _sb0 + sl.stop)
                                    nb_r = max(0, g_b1 - g_b0)
                                    tile = np.empty((cap, nst, _ng, 2), dtype=np.float64)
                                    if nb_r > 0:
                                        if nspin == 2:
                                            for ispin in (0, 1):
                                                blk = reader.read_block(
                                                    wfc_specs[(_ik, ispin)], g_b0, g_b1,
                                                    nspinor=1, unfold_plan=_pk,
                                                )
                                                health.check_complex_block(
                                                    blk[:, 0, :, :], ispin=ispin, ik=_ik, b0=g_b0
                                                )
                                                tile[:nb_r, ispin, :, :] = blk[:, 0, :, :]
                                        else:
                                            blk = reader.read_block(
                                                wfc_specs[(_ik, 0)], g_b0, g_b1,
                                                nspinor=nspinor, unfold_plan=_pk,
                                            )
                                            health.check_complex_block(
                                                blk, ispin=0, ik=_ik, b0=g_b0
                                            )
                                            tile[:nb_r, :, :, :] = blk
                                    if nb_r < cap:
                                        tile[nb_r:] = 0.0
                                    return tile

                                local_err = None
                                slab_arr = None
                                try:
                                    slab_arr = device_put_process_tiles(
                                        (carrier_nb, nst, ng_out, 2), band_sharding, _tile_one_k
                                    )
                                except BaseException as exc:
                                    local_err = exc
                                agree_io_error(
                                    local_err, path=tmp_path_str,
                                    stage=f"qe2wfn.slabio.k{ik}.r{rnd}",
                                )
                                if prev_slab is not None:
                                    io.sync_writes()
                                    if hasattr(prev_slab, "delete") and not prev_slab.is_deleted():
                                        prev_slab.delete()
                                    del prev_slab
                                io.write_slab(
                                    "wfns/coeffs",
                                    slab_arr,
                                    offset=(slab_b0, 0, g_off, 0),
                                    valid_shape=(nb_valid, nst, ng_out, 2),
                                )
                                prev_slab = slab_arr
                                done_kb += nb_valid
                                prog.update(done_kb)
                        io.sync_writes()
                        if prev_slab is not None and hasattr(prev_slab, "delete") and not prev_slab.is_deleted():
                            prev_slab.delete()
                        prev_slab = None
                        prog.update(total_items, force=True)

            # Collect finiteness & norm diagnostics across all ranks BEFORE atomic commit.
            gathered_health = all_gather_processes(health.encode_record())
            global_max_norm_err = _HealthTracker.raise_if_unhealthy(
                gathered_health, verify_norm=verify_norm
            )

            barrier("qe2wfn_slabio_pre_replace")
            local_fbytes = np.zeros((1,), dtype=np.int64)
            if rank == 0:
                os.replace(tmp_path_str, out_resolved)
                local_fbytes[0] = int(out_resolved.stat().st_size)
                if copy_schema:
                    _copy_schema_atomic(str(plan["schema_path"]), out_resolved)
            file_bytes = int(all_gather_processes(local_fbytes)[0, 0])
            barrier("qe2wfn_slabio_done")
        except BaseException:
            if rank == 0:
                try:
                    if os.path.lexists(tmp_path_str):
                        os.unlink(tmp_path_str)
                except OSError:
                    pass
            raise

        elapsed_s = max(1.0e-9, time.monotonic() - t0)
        throughput_gb_s = (file_bytes / 1.0e9) / elapsed_s
        prog.summary(
            out_path=out_resolved,
            file_bytes=file_bytes,
            elapsed_s=elapsed_s,
            throughput_gb_s=throughput_gb_s,
            max_norm_err=global_max_norm_err,
            n_states=mnband * nrk * nspin,
        )

    # Non-rank-0 workers parse XML only if caller inspects res.metadata; rank 0 already holds it.
    result_meta = (
        r0_meta if r0_meta is not None
        else parse_qe_save(
            save_dir, kgrid=kgrid, kshift=kshift, nbnd=nbnd,
            symm_type=symm_type, real_or_complex=real_or_complex,
        )
    )
    return ConvertResult(
        out_path=str(out_resolved),
        save_dir=result_meta.save_dir,
        ng=header_ng,
        ngktot=ngktot,
        ngkmax=ngkmax,
        coeffs_shape=coeffs_shape,
        coeffs_bytes=coeffs_bytes,
        file_bytes=file_bytes,
        elapsed_s=elapsed_s,
        throughput_gb_s=throughput_gb_s,
        mpi_size=mpi_size,
        used_mpio=(not mesh_is_emulated(mesh)),
        max_norm_err=global_max_norm_err,
        metadata=result_meta,
        backend="slabio",
        save_format=save_format,
    )


# ---------------------------------------------------------------------------
# Backend 2 & 3: h5py collective MPI-IO (h5py-mpio) & serial h5py (h5py-serial)
# ---------------------------------------------------------------------------

def _convert_h5py(
    save_dir: str | os.PathLike[str],
    out_resolved: Path,
    *,
    backend_name: str,
    kgrid: Sequence[int] | None,
    kshift: Sequence[float] | None,
    nbnd: int | None,
    real_or_complex: int,
    symm_type: str,
    chunk_mb: float | None,
    verify_norm: bool,
    copy_schema: bool,
    require_charge_density: bool,
    comm,
    log_file: str | os.PathLike[str] | None,
    verbose: bool,
    t0: float,
) -> ConvertResult:
    """Convert QE ``*.save/`` to ``WFN.h5`` using ``h5py`` (MPI-IO or serial)."""
    _load_deps()
    if backend_name == "h5py-mpio":
        comm, rank, mpi_size, has_mpio = _resolve_mpi(comm)
        use_mpio = bool(mpi_size > 1 and has_mpio)
        if mpi_size > 1 and not has_mpio:
            raise RuntimeError(
                f"qe2wfn h5py-mpio launched with {mpi_size} MPI ranks, but h5py "
                f"({h5py.__version__}) lacks MPI-IO support (h5py.get_config().mpi=False)."
            )
    else:
        world = _launcher_world_size()
        if world > 1:
            raise RuntimeError(
                f"--backend h5py-serial cannot run with {world} MPI ranks; "
                "use --backend auto, --backend slabio, or --backend h5py-mpio."
            )
        comm, rank, mpi_size, use_mpio = None, 0, 1, False

    # Phase 1: Rank 0 preflight + scan, with MPI-safe error broadcast.
    meta: QEMetadata | None = None
    save_format: str = "hdf5"
    ngk: np.ndarray | None = None
    gspace_components: np.ndarray | None = None
    wfns_gvecs: np.ndarray | None = None
    unfold_plans: list[tuple[np.ndarray, np.ndarray] | None] | None = None
    wfc_specs: dict[tuple[int, int], _WfcFileSpec] | None = None
    header_tables: dict[str, np.ndarray] | None = None
    header_specs: list[tuple[str, tuple[int, ...], str]] | None = None
    tmp_path_str: str | None = None
    phase1_exc: BaseException | None = None
    phase1_err_info: tuple[str, str] | None = None

    if rank == 0:
        try:
            (
                report, meta, gspace_components, ngk, wfns_gvecs, unfold_plans, wfc_specs
            ) = _preflight_and_scan_save(
                save_dir,
                kgrid=kgrid,
                kshift=kshift,
                nbnd=nbnd,
                symm_type=symm_type,
                real_or_complex=real_or_complex,
                require_charge_density=require_charge_density,
            )
            save_format = report.save_format
            header_tables = _header_dataset_map(meta, ngk, gspace_components)
            header_specs = [
                (name, tuple(int(s) for s in np.asarray(val).shape), np.asarray(val).dtype.str)
                for name, val in header_tables.items()
            ]
            out_resolved.parent.mkdir(parents=True, exist_ok=True)
            tmp_path_str = str(out_resolved.parent / f".{out_resolved.name}.qe2wfn.{os.getpid()}.tmp")
        except BaseException as exc:
            phase1_exc = exc
            phase1_err_info = (type(exc).__name__, str(exc))

    if comm is not None and mpi_size > 1:
        bcast_pkg = (
            (phase1_err_info, meta, save_format, ngk, unfold_plans, wfc_specs, header_specs, tmp_path_str)
            if rank == 0 else None
        )
        (
            phase1_err_info, meta, save_format, ngk, unfold_plans, wfc_specs, header_specs, tmp_path_str
        ) = comm.bcast(bcast_pkg, root=0)
        if phase1_err_info is not None:
            if phase1_exc is not None:
                raise phase1_exc
            raise RuntimeError(
                f"Rank 0 failed during qe2wfn preflight ({phase1_err_info[0]}): {phase1_err_info[1]}"
            )
    elif phase1_exc is not None:
        raise phase1_exc

    assert meta is not None and ngk is not None and unfold_plans is not None
    assert wfc_specs is not None and header_specs is not None and tmp_path_str is not None

    nst = int(meta.nspin * meta.nspinor)
    ngktot = int(np.sum(ngk, dtype=np.int64))
    ngkmax = int(np.max(ngk))
    kpt_offsets = np.zeros(meta.nrk + 1, dtype=np.int64)
    np.cumsum(ngk, dtype=np.int64, out=kpt_offsets[1:])
    coeffs_shape = (int(meta.mnband), nst, ngktot, int(meta.flavor))
    coeffs_bytes = int(np.prod(coeffs_shape, dtype=np.int64)) * 8
    header_ng = int(dict((n, s) for n, s, _ in header_specs)["mf_header/gspace/components"][0])

    stripe_info = None
    phase2_exc: BaseException | None = None
    phase2_err_info: tuple[str, str] | None = None
    if rank == 0:
        try:
            _warn_dvs_if_large(str(out_resolved), coeffs_bytes, verbose)
            stripe_info = prestripe_new_file(
                tmp_path_str, expected_bytes=coeffs_bytes, nranks=mpi_size
            )
        except BaseException as exc:
            phase2_exc = exc
            phase2_err_info = (type(exc).__name__, str(exc))

    if comm is not None and mpi_size > 1:
        phase2_err_info = comm.bcast(phase2_err_info, root=0)
        if phase2_err_info is not None:
            if phase2_exc is not None:
                raise phase2_exc
            raise RuntimeError(
                f"Rank 0 failed during qe2wfn pre-open ({phase2_err_info[0]}): {phase2_err_info[1]}"
            )
    elif phase2_exc is not None:
        raise phase2_exc

    local_cmb = _local_auto_chunk_mb(chunk_mb, mpi_size)
    if chunk_mb is None and comm is not None and mpi_size > 1:
        eff_chunk_mb = float(min(comm.allgather(local_cmb)))
    else:
        eff_chunk_mb = local_cmb
    chunk_bytes = max(1 << 20, int(eff_chunk_mb * (1 << 20)))
    bytes_per_band_all_k = nst * ngktot * 16
    total_items = meta.nrk if meta.flavor == 1 else (
        meta.mnband if bytes_per_band_all_k <= chunk_bytes else meta.nrk
    )
    item_label = "kpts" if (meta.flavor == 1 or bytes_per_band_all_k > chunk_bytes) else "bands"
    health = _HealthTracker(verify_norm=verify_norm)
    align_bytes = _H5_LARGE_ALIGN_BYTES if coeffs_bytes >= _H5_LARGE_ALIGN_THRESHOLD else 0

    with _ProgressReporter(
        enabled=(rank == 0 and verbose),
        total_items=total_items,
        item_label=item_label,
        total_bytes=coeffs_bytes,
        log_file=log_file,
    ) as prog:
        prog.header(
            meta=meta,
            save_format=save_format,
            out_path=out_resolved,
            ng=header_ng,
            ngktot=ngktot,
            coeffs_bytes=coeffs_bytes,
            backend=("h5py-mpio" if use_mpio else "h5py-serial"),
            mpi_size=mpi_size,
            stripe_info=stripe_info,
        )

        try:
            all_errs: list[tuple[int, str, str]] = []
            with _create_aligned_h5(
                tmp_path_str, align_bytes=align_bytes, comm=(comm if use_mpio else None)
            ) as h5f:
                for grp in (
                    "mf_header",
                    "mf_header/kpoints",
                    "mf_header/gspace",
                    "mf_header/symmetry",
                    "mf_header/crystal",
                    "wfns",
                ):
                    h5f.create_group(grp)

                for name, shape, dtype_str in header_specs:
                    h5f.create_dataset(name, shape=shape, dtype=np.dtype(dtype_str))
                gvecs_ds = h5f.create_dataset("wfns/gvecs", shape=(ngktot, 3), dtype=np.int32)
                coeffs_ds = _create_coeffs_dataset_nofill(h5f, coeffs_shape)

                hdr_err: tuple[int, str, str] | None = None
                if rank == 0:
                    try:
                        assert header_tables is not None and wfns_gvecs is not None
                        for name, val in header_tables.items():
                            h5f[name][...] = val
                        gvecs_ds[...] = wfns_gvecs
                        del header_tables, gspace_components, wfns_gvecs
                    except BaseException as exc:
                        if comm is None or mpi_size <= 1:
                            raise
                        hdr_err = (int(rank), type(exc).__name__, str(exc))

                if comm is not None and mpi_size > 1:
                    all_errs = [e for e in (comm.allgather(hdr_err) or []) if e is not None]
                    if not all_errs:
                        comm.Barrier()

                if not all_errs:
                    local_err: tuple[int, str, str] | None = None
                    try:
                        with _WfcStreamReader() as reader:
                            if meta.flavor == 1:
                                k0, k1 = _split_range(meta.nrk, rank, mpi_size)
                                for idx_k, ik in enumerate(range(k0, k1), start=1):
                                    g_off = int(kpt_offsets[ik])
                                    ng_out = int(ngk[ik])
                                    blk_bands = max(1, chunk_bytes // max(1, ng_out * 16))
                                    for b0, b1 in _real_wfng_band_blocks(meta.el[0, ik, :], blk_bands):
                                        wfc_c = reader.read_block(
                                            wfc_specs[(ik, 0)], b0, b1,
                                            nspinor=1, unfold_plan=unfold_plans[ik],
                                        )[:, 0, :, :]
                                        health.check_complex_block(wfc_c, ispin=0, ik=ik, b0=b0)
                                        wfc_r = _real_wfng_k(meta.el[0, ik, b0:b1], wfc_c)
                                        health.check_real_block(wfc_r, ik=ik, b0=b0)
                                        coeffs_ds[b0:b1, 0, g_off : g_off + ng_out, :] = wfc_r
                                    done_k = min(meta.nrk, idx_k * mpi_size)
                                    prog.update(done_k, force=(idx_k == (k1 - k0)))
                            elif bytes_per_band_all_k <= chunk_bytes:
                                blk_bands = max(1, chunk_bytes // max(1, bytes_per_band_all_k))
                                round_band_cap = mpi_size * blk_bands
                                n_rounds = max(1, (meta.mnband + round_band_cap - 1) // round_band_cap)
                                k_order = [(step + rank) % meta.nrk for step in range(meta.nrk)]

                                for rnd in range(n_rounds):
                                    slab_b0, slab_b1 = _split_range(meta.mnband, rnd, n_rounds)
                                    off_b0, off_b1 = _split_range(slab_b1 - slab_b0, rank, mpi_size)
                                    r_b0 = slab_b0 + off_b0
                                    r_b1 = slab_b0 + off_b1
                                    nb_cur = max(0, r_b1 - r_b0)
                                    if nb_cur > 0:
                                        buf = np.empty((nb_cur, nst, ngktot, 2), dtype=np.float64)
                                        _fill_band_slab(
                                            buf,
                                            b0=r_b0, b1=r_b1,
                                            k_order=k_order,
                                            kpt_offsets=kpt_offsets,
                                            ngk=ngk,
                                            nspin=meta.nspin,
                                            nspinor=meta.nspinor,
                                            unfold_plans=unfold_plans,
                                            wfc_specs=wfc_specs,
                                            reader=reader,
                                            health=health,
                                        )
                                        # Independent MPI-IO avoids ROMIO's 1-aggregator-per-node collective
                                        # funnel (~1.5x faster on disjoint contiguous band slabs) and lets
                                        # empty ranks skip cleanly with zero collective deadlock risk.
                                        coeffs_ds[r_b0:r_b1, :, :, :] = buf
                                    prog.update(slab_b1, force=(rnd + 1 == n_rounds))
                            else:
                                b_start, b_end = _split_range(meta.mnband, rank, mpi_size)
                                k_order = [(step + rank) % meta.nrk for step in range(meta.nrk)]
                                for step_i, ik in enumerate(k_order, start=1):
                                    if b_end <= b_start:
                                        continue
                                    g_off = int(kpt_offsets[ik])
                                    ng_out = int(ngk[ik])
                                    plan_k = unfold_plans[ik]
                                    bytes_per_band_k = meta.nspinor * ng_out * 16
                                    blk_bands = max(1, chunk_bytes // max(1, bytes_per_band_k))
                                    if meta.nspin == 2:
                                        for ispin in (0, 1):
                                            for r_b0 in range(b_start, b_end, blk_bands):
                                                r_b1 = min(r_b0 + blk_bands, b_end)
                                                blk = reader.read_block(
                                                    wfc_specs[(ik, ispin)], r_b0, r_b1,
                                                    nspinor=1, unfold_plan=plan_k,
                                                )
                                                health.check_complex_block(
                                                    blk[:, 0, :, :], ispin=ispin, ik=ik, b0=r_b0
                                                )
                                                coeffs_ds[r_b0:r_b1, ispin, g_off : g_off + ng_out, :] = blk[:, 0, :, :]
                                    else:
                                        for r_b0 in range(b_start, b_end, blk_bands):
                                            r_b1 = min(r_b0 + blk_bands, b_end)
                                            blk = reader.read_block(
                                                wfc_specs[(ik, 0)], r_b0, r_b1,
                                                nspinor=meta.nspinor, unfold_plan=plan_k,
                                            )
                                            health.check_complex_block(blk, ispin=0, ik=ik, b0=r_b0)
                                            coeffs_ds[r_b0:r_b1, :, g_off : g_off + ng_out, :] = blk
                                    prog.update(step_i, force=(step_i == meta.nrk))
                    except BaseException as exc:
                        if comm is None or mpi_size <= 1:
                            raise
                        local_err = (int(rank), type(exc).__name__, str(exc))
                    if comm is not None and mpi_size > 1:
                        all_errs = [e for e in (comm.allgather(local_err) or []) if e is not None]

            if all_errs:
                r_bad, etype, emsg = all_errs[0]
                raise RuntimeError(f"qe2wfn h5py rank {r_bad} failed ({etype}): {emsg}")

            # Gather finiteness & norm diagnostics across all ranks BEFORE atomic commit.
            local_rec = health.encode_record()
            if comm is not None and mpi_size > 1:
                gathered = np.stack(comm.allgather(local_rec), axis=0)
            else:
                gathered = local_rec[None, :]
            global_max_norm_err = _HealthTracker.raise_if_unhealthy(
                gathered, verify_norm=verify_norm
            )

            if comm is not None and mpi_size > 1:
                comm.Barrier()

            file_bytes = 0
            if rank == 0:
                os.replace(tmp_path_str, out_resolved)
                file_bytes = int(out_resolved.stat().st_size)
                if copy_schema:
                    _copy_schema_atomic(meta.schema_path, out_resolved)
            if comm is not None and mpi_size > 1:
                file_bytes = int(comm.bcast(file_bytes, root=0))
        except BaseException:
            if rank == 0:
                try:
                    if os.path.lexists(tmp_path_str):
                        os.unlink(tmp_path_str)
                except OSError:
                    pass
            raise

        elapsed_s = max(1.0e-9, time.monotonic() - t0)
        throughput_gb_s = (file_bytes / 1.0e9) / elapsed_s
        prog.summary(
            out_path=out_resolved,
            file_bytes=file_bytes,
            elapsed_s=elapsed_s,
            throughput_gb_s=throughput_gb_s,
            max_norm_err=global_max_norm_err,
            n_states=int(meta.mnband) * int(meta.nrk) * int(meta.nspin),
        )

    return ConvertResult(
        out_path=str(out_resolved),
        save_dir=meta.save_dir,
        ng=header_ng,
        ngktot=ngktot,
        ngkmax=ngkmax,
        coeffs_shape=coeffs_shape,
        coeffs_bytes=coeffs_bytes,
        file_bytes=file_bytes,
        elapsed_s=elapsed_s,
        throughput_gb_s=throughput_gb_s,
        mpi_size=mpi_size,
        used_mpio=use_mpio,
        max_norm_err=global_max_norm_err,
        metadata=meta,
        backend=("h5py-mpio" if use_mpio else "h5py-serial"),
        save_format=save_format,
    )


# ---------------------------------------------------------------------------
# Main public entry point
# ---------------------------------------------------------------------------

def qe_save_to_wfn_h5(
    save_dir: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    kgrid: Sequence[int] | None = None,
    kshift: Sequence[float] | None = None,
    nbnd: int | None = None,
    real_or_complex: int = 2,
    symm_type: str = "cubic",
    chunk_mb: float | None = None,
    verify_norm: bool = False,
    copy_schema: bool = True,
    require_charge_density: bool = True,
    backend: str = "auto",
    workers: int = 1,
    mesh=None,
    comm=None,
    log_file: str | os.PathLike[str] | None = None,
    verbose: bool = True,
) -> ConvertResult:
    """Convert a Quantum ESPRESSO ``*.save/`` directory directly into BerkeleyGW ``WFN.h5``.

    Supports BOTH QE HDF5 (``wfc*.hdf5``, ``charge-density.hdf5``) AND legacy
    QE Fortran unformatted binary (``wfc*.dat``, ``charge-density.dat``) saves.

    Parameters
    ----------
    save_dir : path to QE ``prefix.save/`` directory.
    out_path : destination path for ``WFN.h5``.
    kgrid : optional ``(nk1, nk2, nk3)`` overriding XML Monkhorst-Pack grid.
    kshift : optional ``(dk1, dk2, dk3)`` overriding XML Monkhorst-Pack shift.
    nbnd : optional band truncation ``1 <= nbnd <= nbnd_xml``.
    real_or_complex : ``2`` (complex, default) or ``1`` (real, requires origin inversion).
    symm_type : ``'cubic'`` (default) or ``'hexagonal'`` when ``ibrav == 0``.
    chunk_mb : per-rank streaming buffer budget in MiB. When ``None`` (default),
        uses 256 MiB auto-clamped safely to ``MemAvailable / (6 * local_ranks)``
        (floored at 16 MiB) and agreed across all MPI ranks.
    verify_norm : if True, verify ``sum_G |c_{nk}(G)|^2 == 1`` and non-zero norms.
    copy_schema : if True (default), atomically install ``data-file-schema.xml`` alongside ``out_path``.
    require_charge_density : if True (default), preflight requires valid ``charge-density.{hdf5,dat}``.
    backend : ``'auto'`` (default), ``'posix-direct'``, ``'slabio'``, ``'h5py-mpio'``, or ``'h5py-serial'``.
    workers : number of local ``multiprocessing`` workers for single-node parallel ``posix-direct``
        (default ``1``; set e.g. ``32`` to saturate Lustre ``O_DIRECT`` straight from LORRAX's
        ``.venv`` with zero MPI or JAX startup overhead!).
    mesh : optional LORRAX JAX device mesh (implies ``backend='slabio'`` when ``backend='auto'``).
    comm : optional ``mpi4py`` communicator for ``posix-direct`` / ``h5py-mpio``.
    log_file : optional path to append clean, non-``\\r`` timestamped progress lines.
    verbose : emit concise rank-0 progress output to stdout.
    """
    t0 = time.monotonic()
    _load_deps()
    if chunk_mb is not None and chunk_mb <= 0.0:
        raise ValueError(f"chunk_mb must be positive, got {chunk_mb!r}.")
    if int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    chosen, resolved_mesh = _resolve_backend(
        backend,
        workers=int(workers),
        real_or_complex=real_or_complex,
        mesh=mesh,
        comm=comm,
        verbose=verbose,
    )
    out_resolved = Path(out_path).expanduser().resolve()

    if chosen == "posix-direct":
        return _convert_posix_direct(
            save_dir,
            out_resolved,
            workers=int(workers),
            kgrid=kgrid,
            kshift=kshift,
            nbnd=nbnd,
            real_or_complex=real_or_complex,
            symm_type=symm_type,
            chunk_mb=chunk_mb,
            verify_norm=verify_norm,
            copy_schema=copy_schema,
            require_charge_density=require_charge_density,
            comm=comm,
            log_file=log_file,
            verbose=verbose,
            t0=t0,
        )

    if chosen == "slabio":
        return _convert_slabio(
            save_dir,
            out_resolved,
            mesh=resolved_mesh,
            kgrid=kgrid,
            kshift=kshift,
            nbnd=nbnd,
            real_or_complex=real_or_complex,
            symm_type=symm_type,
            chunk_mb=chunk_mb,
            verify_norm=verify_norm,
            copy_schema=copy_schema,
            require_charge_density=require_charge_density,
            log_file=log_file,
            verbose=verbose,
            t0=t0,
        )

    return _convert_h5py(
        save_dir,
        out_resolved,
        backend_name=chosen,
        kgrid=kgrid,
        kshift=kshift,
        nbnd=nbnd,
        real_or_complex=real_or_complex,
        symm_type=symm_type,
        chunk_mb=chunk_mb,
        verify_norm=verify_norm,
        copy_schema=copy_schema,
        require_charge_density=require_charge_density,
        comm=comm,
        log_file=log_file,
        verbose=verbose,
        t0=t0,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m file_io.qe2wfn",
        description="Direct parallel Quantum ESPRESSO *.save/ (.hdf5 or .dat) to BerkeleyGW WFN.h5 converter.",
    )
    p.add_argument("--save-dir", required=True, help="Path to QE prefix.save directory.")
    p.add_argument("--out", required=True, help="Output BerkeleyGW WFN.h5 path.")
    p.add_argument(
        "--backend",
        choices=BACKENDS,
        default="auto",
        help=(
            "Write backend: auto (posix-direct on --workers>1 or mpi4py -> slabio -> "
            "h5py-mpio -> h5py-serial), posix-direct, slabio, h5py-mpio, or h5py-serial."
        ),
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Local parallel worker processes for single-node posix-direct O_DIRECT "
            "(default: 1; e.g. --workers 32 saturates Lustre from LORRAX .venv with zero MPI)."
        ),
    )
    p.add_argument(
        "--kgrid",
        type=int,
        nargs=3,
        metavar=("NK1", "NK2", "NK3"),
        default=None,
        help="Override mf_header/kpoints/kgrid (like pw2bgw wfng_kgrid=.true.).",
    )
    p.add_argument(
        "--kshift",
        type=float,
        nargs=3,
        metavar=("DK1", "DK2", "DK3"),
        default=None,
        help="Override mf_header/kpoints/shift (default 0 0 0 when --kgrid is given, else from XML).",
    )
    p.add_argument(
        "--nbnd",
        type=int,
        default=None,
        help="Optional band truncation count (1 <= nbnd <= nbnd_xml).",
    )
    p.add_argument(
        "--real-or-complex",
        type=int,
        choices=(1, 2),
        default=2,
        help="WFN flavor: 2=complex (default, required by LORRAX), 1=real (requires origin inversion).",
    )
    p.add_argument(
        "--symm-type",
        choices=("cubic", "hexagonal"),
        default="cubic",
        help="Cell symmetry class when QE ibrav==0 (default: cubic, matching pw2bgw).",
    )
    p.add_argument(
        "--chunk-mb",
        type=float,
        default=None,
        help="Per-rank streaming buffer budget in MiB (default: 256, auto-clamped to MemAvailable/(6*local_ranks)).",
    )
    p.add_argument(
        "--verify-norm",
        action="store_true",
        help="Verify sum_G |c_nk(G)|^2 == 1 and non-zero norms for every band, k-point, and spin.",
    )
    p.add_argument(
        "--copy-schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Atomically copy data-file-schema.xml next to output WFN.h5 (default: enabled; pass --no-copy-schema to disable).",
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="Optional log file to tee clean timestamped progress lines (zero \\r).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress rank-0 progress output.",
    )
    return p


build_parser = _build_parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    qe_save_to_wfn_h5(
        args.save_dir,
        args.out,
        kgrid=args.kgrid,
        kshift=args.kshift,
        nbnd=args.nbnd,
        real_or_complex=args.real_or_complex,
        symm_type=args.symm_type,
        chunk_mb=args.chunk_mb,
        verify_norm=args.verify_norm,
        copy_schema=args.copy_schema,
        backend=args.backend,
        workers=args.workers,
        log_file=args.log_file,
        verbose=not args.quiet,
    )
    return 0


def cli_main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point: validate argv pre-runtime, run, and finalize slabio stack."""
    from runtime.cli_seam import refuse_bad_argv

    refuse_bad_argv(build_parser(), argv)
    try:
        rc = int(main(argv) or 0)
    except BaseException:
        if _SLABIO_INITIALIZED_RUNTIME:
            from runtime import run_main_and_finalize
            run_main_and_finalize(lambda: (_ for _ in ()).throw(sys.exc_info()[1]))
        raise
    if _SLABIO_INITIALIZED_RUNTIME:
        from runtime import finalize_process
        finalize_process(rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(cli_main())
