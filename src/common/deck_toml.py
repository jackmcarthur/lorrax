"""Unified ``lorrax.in`` / ``lorrax.toml`` input deck parser and BerkeleyGW-aligned schema mapper.

Layer 1 (pure stdlib — no numpy, jax, h5py, or runtime imports) so it stays
safe under login-node AST lints and isolated config tests.

One ``lorrax.in`` (or ``lorrax.toml``) file serves every LORRAX driver through
clear tables: ``[system]``, ``[gw]``, ``[bse]``, ``[bands]``, ``[interp_points]``
(alias ``[centroids]``), ``[nscf]``, ``[downfold]``, ``[epsmat]``, ``[qe2wfn]``,
``[bsemat]``, and ``[expert]``. Legacy ``[cohsex]`` / ``[nscf]`` / ``[downfold]``
/ ``[epsmat]`` INI decks continue to parse unchanged.
"""
from __future__ import annotations

import math
import os
import re
import sys
import tomllib
from typing import Any, Iterator, Mapping, Sequence

RY_TO_EV = 13.605693122994

#: Calibrated bare-exchange RMS tolerance span (meV) matching ``centroid.count_rule``.
P_TOLERANCE_RANGE: tuple[float, float] = (1.0, 10.0)
DEFAULT_P_TOLERANCE: float = 5.0

_COHSEX_HEADER_RE = re.compile(r"^\s*\[cohsex\]\s*$", re.IGNORECASE | re.MULTILINE)
_SECTION_HEADER_RE = re.compile(
    r"^\s*\[{1,2}\s*([A-Za-z0-9_.-]+)\s*\]{1,2}\s*(?:#.*)?$",
    re.MULTILINE,
)
_TOML_VALUE_SYNTAX_RE = re.compile(
    r'^\s*[A-Za-z0-9_.-]+\s*=\s*(?:["\']|\[|\{)',
    re.MULTILINE,
)

#: Top-level tables recognized in a ``lorrax.in`` / ``lorrax.toml`` deck.
ALLOWED_TABLES = frozenset({
    "system", "gw", "bse", "bands", "interp_points", "centroids",
    "nscf", "downfold", "epsmat", "qe2wfn", "bsemat", "expert",
})

#: Top-level tables that never existed in legacy INI decks.
_TOML_EXCLUSIVE_TABLES = frozenset({
    "system", "interp_points", "centroids", "bse", "bands",
    "qe2wfn", "bsemat", "expert",
})

#: Keys accepted inside ``[gw]`` in TOML decks (used both for schema validation and
#: to distinguish bare legacy ``[gw]`` INI decks such as ``sys_dim = 3``).
_GW_TOML_KEYS = frozenset({
    "calculation", "frequency_dependence", "number_bands",
    "number_bands_chi", "number_bands_sigma",
    "nval", "ncond", "number_bands_protected", "qp_window_ev",
    "sigma_omega_range", "sigma_omega_min_ev", "sigma_omega_max_ev",
    "broadening", "band_extrapolation", "head_correction",
    "smearing", "restart", "do_preprocessing",
    "screening", "relativity", "bispinor_route",
    "sc",
    "interp_points_file", "interp_points_file_current",
    "centroids_file", "centroids_file_current",
    "p_tolerance",
    "onebody_file",
    "write_zeta", "write_zeta_file",
    "write_wfn", "write_wfn_h5",
    "write_poles", "write_qsgw_datasets",
    "bare_coulomb_cutoff", "screened_coulomb_cutoff", "zeta_cutoff",
    "hubbard_input", "hubbard_occupations",
})

#: High-symmetry point coordinates for unambiguous standard labels (hexagonal/cubic Γ).
#: Lattice-dependent letters beyond Γ/M/K/A/H/L require explicit ``coords``.
_HEX_POINTS: dict[str, tuple[float, float, float]] = {
    "G": (0.0, 0.0, 0.0),
    "GAMMA": (0.0, 0.0, 0.0),
    "Γ": (0.0, 0.0, 0.0),
    "M": (0.5, 0.0, 0.0),
    "K": (1.0 / 3.0, 1.0 / 3.0, 0.0),
    "A": (0.0, 0.0, 0.5),
    "H": (1.0 / 3.0, 1.0 / 3.0, 0.5),
    "L": (0.5, 0.0, 0.5),
}

_TRUNCATION_TO_DIM = {
    "none": 3, "3d": 3, "bulk": 3,
    "slab": 2, "2d": 2,
    "box": 0, "0d": 0, "molecule": 0,
}

_CALCULATION_TO_SOLVER = {
    "g0w0": "one_shot_dft",
    "one_shot": "one_shot_dft",
    "one_shot_dft": "one_shot_dft",
    "qsgw": "self_consistent",
    "self_consistent": "self_consistent",
}

_FREQ_TO_MODE = {
    "tangential": ("tangential", None),
    "gn_ppm": ("gn_ppm", None),
    "hl_ppm": ("hl_ppm", None),
    "cd": ("cd", None),
    "contour_deformation": ("cd", None),
    "cohsex": ("cohsex", None),
    "hf": ("x_only", None),
    "x_only": ("x_only", None),
}

_SCREENING_TO_DIAGRAMS = {
    "rpa": "w_rpa",
    "w_rpa": "w_rpa",
    "bse_ladder": "w_bse",
    "w_bse": "w_bse",
    "w_rpa_resolvent": "w_rpa_resolvent",
}

_RELATIVITY_TO_BISPINOR = {
    "scalar": False,
    "2c": False,
    "spinor": False,
    "4c": True,
    "bispinor": True,
}


def is_toml_deck(path: str, text: str | None = None) -> bool:
    """True when ``path`` is a ``.toml`` deck or a TOML-formatted deck (e.g. ``lorrax.in``)."""
    if str(path).lower().endswith(".toml"):
        return True
    if text is None:
        if not os.path.isfile(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            return False
    if _COHSEX_HEADER_RE.search(text):
        return False

    headers = [m.group(1) for m in _SECTION_HEADER_RE.finditer(text)]
    has_toml_exclusive_table = any(
        ("." in h) or (h.split(".", 1)[0] in _TOML_EXCLUSIVE_TABLES)
        for h in headers
    )
    has_toml_value_syntax = bool(_TOML_VALUE_SYNTAX_RE.search(text))
    if has_toml_exclusive_table or has_toml_value_syntax:
        return True

    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return False
    if not (
        isinstance(parsed, dict)
        and bool(parsed)
        and all(isinstance(v, dict) for v in parsed.values())
        and all(k in ALLOWED_TABLES for k in parsed)
    ):
        return False
    # A bare [gw] file without TOML-exclusive tables/value syntax whose keys
    # include legacy INI-only names (e.g. sys_dim = 3) stays on the INI path.
    if set(parsed) == {"gw"}:
        gw_keys = set(parsed["gw"])
        if gw_keys and not (gw_keys <= _GW_TOML_KEYS):
            return False
    return True


def explicit_cli_dests(parser: Any, argv: Sequence[str] | None) -> frozenset[str]:
    """Return argparse ``dest`` names explicitly supplied on the command line.

    Pure stdlib inspection over ``parser._actions`` so CLI overrides beat TOML
    defaults even when the explicit CLI value equals the argparse default, while
    leaving ``parser.parse_args(...)`` defaults untouched for non-TOML callers.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    opt_to_dest: dict[str, str] = {}
    for act in getattr(parser, "_actions", ()):
        for opt in getattr(act, "option_strings", ()):
            opt_to_dest[opt] = act.dest
    found: set[str] = set()
    for tok in tokens:
        if tok == "--":
            break
        if not tok.startswith("-") or tok == "-":
            continue
        head = tok.split("=", 1)[0]
        if head in opt_to_dest:
            found.add(opt_to_dest[head])
    return frozenset(found)


def load_toml_deck(path: str) -> dict[str, Any]:
    """Read and validate top-level structure of a ``lorrax.toml`` file."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    bad_top = [k for k, v in raw.items() if not isinstance(v, dict)]
    if bad_top:
        raise ValueError(
            f"GATE toml_top_level_key: {path} has top-level key(s) {bad_top} outside any table. "
            f"Place keys inside one of {sorted(ALLOWED_TABLES)}."
        )
    unknown = sorted(set(raw) - ALLOWED_TABLES)
    if unknown:
        raise ValueError(
            f"GATE toml_unknown_table: {path} has unrecognized table(s) {unknown}; "
            f"recognized tables are {sorted(ALLOWED_TABLES)}."
        )
    return raw


def _format_seq(val: Any, key: str, *, length: int | None = None, cast=float) -> str:
    if isinstance(val, str):
        parts = val.replace(",", " ").split()
    elif isinstance(val, (list, tuple)):
        parts = list(val)
    else:
        raise ValueError(f"{key} expects a list of numbers, got {val!r}")
    if length is not None and len(parts) != length:
        raise ValueError(f"{key} expects {length} values, got {len(parts)} ({val!r})")
    nums = [cast(x) for x in parts]
    return " ".join(str(x) for x in nums)


def _as_int_triplet(val: Any, key: str) -> tuple[int, int, int]:
    if isinstance(val, str):
        parts = val.replace(",", " ").split()
    elif isinstance(val, (list, tuple)):
        parts = list(val)
    else:
        raise ValueError(f"{key} expects 3 integers [Nx, Ny, Nz], got {val!r}")
    if len(parts) != 3:
        raise ValueError(f"{key} expects 3 integers [Nx, Ny, Nz], got {val!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _as_float_triplet(val: Any, key: str) -> tuple[float, float, float]:
    if isinstance(val, str):
        parts = val.replace(",", " ").split()
    elif isinstance(val, (list, tuple)):
        parts = list(val)
    else:
        raise ValueError(f"{key} expects 3 numbers [dx, dy, dz], got {val!r}")
    if len(parts) != 3:
        raise ValueError(f"{key} expects 3 numbers [dx, dy, dz], got {val!r}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def parse_toml_path(spec: Any, key: str) -> dict[str, list[dict[str, Any]]]:
    """Convert a ``kpath`` / ``qpath`` TOML table into ``kpoints_crystal_b`` dict.

    Accepted forms:
      1. ``{ segments = [{ k = [0,0,0], n = 40, label = "G" }, ...] }``
      2. ``{ coords = [[0,0,0], ...], labels = ["G", ...], n_per_segment = 16 }``
         (or ``counts = [40, 15, 50, 1]``)
      3. ``{ points = ["G", "M", "K", "G"], n_per_segment = 16 }``
    """
    if not isinstance(spec, dict):
        raise ValueError(f"{key} must be a TOML table (e.g. {{ coords = [...], labels = [...], n_per_segment = 16 }})")
    if "segments" in spec:
        segs = []
        raw_segs = spec["segments"]
        if not isinstance(raw_segs, list) or len(raw_segs) < 2:
            raise ValueError(f"{key}.segments must list at least 2 k-point corners")
        for i, row in enumerate(raw_segs):
            if not isinstance(row, dict) or "k" not in row:
                raise ValueError(f"{key}.segments[{i}] must be a table with `k = [kx, ky, kz]`")
            k = _as_float_triplet(row["k"], f"{key}.segments[{i}].k")
            n = int(row.get("n", 1 if i == len(raw_segs) - 1 else 16))
            lbl = row.get("label")
            segs.append({"k": list(k), "n": n, "label": str(lbl) if lbl is not None else None})
        return {"segments": segs}

    n_default = int(spec.get("n_per_segment", 16))
    counts = spec.get("counts")
    if "coords" in spec:
        coords = [_as_float_triplet(c, f"{key}.coords[{i}]") for i, c in enumerate(spec["coords"])]
        labels = list(spec.get("labels", [None] * len(coords)))
        if len(labels) != len(coords):
            raise ValueError(f"{key}.labels length ({len(labels)}) must match coords ({len(coords)})")
    elif "points" in spec:
        pts = list(spec["points"])
        coords = []
        labels = []
        for p in pts:
            lbl = str(p).strip()
            coord = _HEX_POINTS.get(lbl.upper()) or _HEX_POINTS.get(lbl)
            if coord is None:
                raise ValueError(
                    f"{key}.points: high-symmetry label {lbl!r} depends on Bravais lattice; "
                    f"pass explicit `coords = [[kx, ky, kz], ...]` with `labels = [...]`."
                )
            coords.append(coord)
            labels.append(lbl)
    else:
        raise ValueError(f"{key} must set `coords`, `segments`, or `points`")

    if len(coords) < 2:
        raise ValueError(f"{key} needs at least 2 path corners")
    if counts is not None:
        if len(counts) != len(coords):
            raise ValueError(f"{key}.counts length ({len(counts)}) must match path corners ({len(coords)})")
        ns = [int(c) for c in counts]
    else:
        ns = [n_default] * (len(coords) - 1) + [1]
    return {
        "segments": [
            {"k": list(c), "n": n, "label": (str(lbl) if lbl is not None else None)}
            for c, n, lbl in zip(coords, ns, labels)
        ]
    }


def _rank0_fs_read(path: str, *, stage: str, read):
    """Run filesystem auto-discovery on rank 0 and broadcast when distributed; pure stdlib otherwise."""
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        try:
            if int(jax_mod.process_count()) > 1:
                from common.collectives import rank0_read
                return rank0_read(path, stage=stage, read=read)
        except Exception:
            pass
    return read()


def discover_centroids_file(deck_dir: str, *, current: bool = False) -> str | None:
    """Single non-recursive directory scan for interpolation points (``interp_points.dat`` first, legacy fallback; rank-0 broadcast when distributed)."""
    def _scan():
        try:
            return sorted(os.listdir(deck_dir))
        except OSError:
            return None

    entries = _rank0_fs_read(deck_dir, stage="deck_toml.discover_centroids", read=_scan)
    if entries is None:
        return None
    canon = "interp_points_current.dat" if current else "interp_points.dat"
    if canon in entries:
        return canon
    if current:
        matches = [
            e for e in entries
            if e.startswith("centroids_frac_") and e.endswith("_current.txt")
        ]
    else:
        matches = [
            e for e in entries
            if (e.startswith("centroids_frac_") and e.endswith(".txt")
                and not e.endswith("_current.txt"))
            or e in ("centroids_frac.txt", "centroids.txt")
        ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        kind = "current interpolation points" if current else "interpolation points"
        raise ValueError(
            f"GATE centroids_ambiguous: found {len(matches)} {kind} files in {deck_dir}: "
            f"{', '.join(matches)}. Set `interp_points_file` explicitly in [gw] or remove stale files."
        )
    return None


#: LORRAX 1.0 canonical alias for :func:`discover_centroids_file`.
discover_interp_points_file = discover_centroids_file


def _discover_auto_eqp(deck_dir: str, *, is_qsgw: bool) -> tuple[str | None, str]:
    """Return ``(filename_or_None, kind)`` where kind is ``'rotations' | 'eqp' | 'dft'``."""
    def _scan():
        if is_qsgw:
            for rot_cand in ("qp_wfn_rotations.h5", "sigma_mnk.h5"):
                if os.path.isfile(os.path.join(deck_dir, rot_cand)):
                    return [rot_cand, "rotations"]
        for cand in ("eqp1.dat", "eqp_co.dat", "eqp.dat"):
            if os.path.isfile(os.path.join(deck_dir, cand)):
                return [cand, "eqp"]
        return [None, "dft"]

    found, kind = _rank0_fs_read(deck_dir, stage="deck_toml.discover_eqp", read=_scan)
    return found, kind


class DeckSectionView:
    """ConfigParser-section-compatible view over a flattened TOML key dict."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data: dict[str, Any] = {str(k).lower(): v for k, v in data.items()}

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key.lower() in self._data

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key.lower()]

    def items(self):
        return self._data.items()

    def get(self, key: str, fallback: Any = None) -> Any:
        v = self._data.get(key.lower(), None)
        if v is None:
            return fallback
        return v

    def getboolean(self, key: str, fallback: Any = None) -> bool:
        v = self._data.get(key.lower(), fallback)
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in ("true", "yes", "on", "1"):
            return True
        if s in ("false", "no", "off", "0"):
            return False
        raise ValueError(f"Not a boolean for {key}: {v!r}")

    def getint(self, key: str, fallback: Any = None) -> int:
        v = self._data.get(key.lower(), fallback)
        if isinstance(v, bool):
            raise ValueError(f"Expected integer for {key}, got bool {v!r}")
        return int(v)

    def getfloat(self, key: str, fallback: Any = None) -> float:
        v = self._data.get(key.lower(), fallback)
        if isinstance(v, bool):
            raise ValueError(f"Expected float for {key}, got bool {v!r}")
        return float(v)


def _set_unique(flat: dict[str, Any], key: str, val: Any, src: str, origins: dict[str, str]) -> None:
    kl = key.lower()
    if kl in flat and flat[kl] != val:
        raise ValueError(
            f"GATE toml_duplicate_key: `{kl}` set both by {origins[kl]} ({flat[kl]!r}) "
            f"and by {src} ({val!r}). Keep one."
        )
    flat[kl] = val
    origins[kl] = src


def _validate_p_tolerance(val: Any, src: str) -> float:
    """Validate ``p_tolerance`` (meV) against the calibrated count-rule range (pure stdlib)."""
    lo, hi = P_TOLERANCE_RANGE
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"GATE toml_invalid_value: {src} must be a number in meV inside the "
            f"calibrated count-rule validity range {lo:g} to {hi:g} meV "
            f"(default {DEFAULT_P_TOLERANCE:g}), got {val!r}."
        )
    fval = float(val)
    if not (math.isfinite(fval) and lo <= fval <= hi):
        raise ValueError(
            f"GATE toml_invalid_value: {src} = {fval:g} meV is outside the calibrated "
            f"count-rule validity range {lo:g} to {hi:g} meV (default {DEFAULT_P_TOLERANCE:g}). "
            "p_tolerance sets the bare-exchange RMS target (in meV) for ISDF interpolation points."
        )
    return fval


def _check_allowed_keys(tbl: dict[str, Any], allowed: set[str], section: str, path: str) -> None:
    bad = sorted(set(tbl) - allowed)
    if bad:
        raise ValueError(
            f"GATE toml_unknown_key: unrecognized key(s) {bad} in [{section}] of {path}; "
            f"allowed keys are {sorted(allowed)} (low-level overrides go under [expert])."
        )


def flatten_gw_bse_toml(
    raw: dict[str, Any],
    *,
    path: str,
    discover_centroids: bool = True,
) -> tuple[DeckSectionView, dict[str, Any]]:
    """Map ``lorrax.toml`` tables onto flat ``gw_config`` keys + structured metadata.

    Returns ``(section_view, meta)`` where ``meta`` holds optional structured
    fields: ``kpoints_crystal_b``, ``bse_qpath``, ``expected_kgrid``,
    ``expected_kshift``, ``pseudo_dir``, ``toml_nval_auto``, ``toml_centroids``,
    ``toml_bands``, ``toml_bse_qgrid``, ``expert_keys``, ``toml_source``.
    """
    deck_dir = os.path.dirname(os.path.abspath(path))
    flat: dict[str, Any] = {}
    origins: dict[str, str] = {}
    meta: dict[str, Any] = {
        "toml_source": True,
        "expected_kgrid": None,
        "expected_kshift": None,
        "pseudo_dir": None,
        "toml_nval_auto": False,
        "kpoints_crystal_b": None,
        "bse_qpath": None,
        "toml_centroids": {},
        "toml_bands": {},
        "toml_bse_qgrid": None,
        "expert_keys": frozenset(),
        "bse_use_velocity": True,
    }

    # ---- [system] -----------------------------------------------------------
    sys_tbl = raw.get("system", {})
    if "sys_dim" in sys_tbl:
        raise ValueError(
            f"GATE toml_retired_alias: [system] sys_dim in {path} was removed; "
            'use `coulomb_truncation = "none"` (3D), `"slab"` (2D), or `"box"` (0D) instead.'
        )
    _check_allowed_keys(
        sys_tbl,
        {"coulomb_truncation", "kgrid", "kshift", "wfn_file", "pseudo_dir", "verbose"},
        "system", path,
    )
    if "coulomb_truncation" in sys_tbl:
        trunc = str(sys_tbl["coulomb_truncation"]).strip().lower()
        if trunc not in _TRUNCATION_TO_DIM:
            raise ValueError(
                f"GATE toml_invalid_value: [system] coulomb_truncation = {sys_tbl['coulomb_truncation']!r}; "
                "want 'none' (3D), 'slab' (2D), or 'box' (0D, preprocessors only; GWJAX supports 2D/3D)."
            )
        _set_unique(flat, "sys_dim", _TRUNCATION_TO_DIM[trunc], "[system] coulomb_truncation", origins)
    if "kgrid" in sys_tbl:
        meta["expected_kgrid"] = _as_int_triplet(sys_tbl["kgrid"], "[system] kgrid")
    if "kshift" in sys_tbl:
        meta["expected_kshift"] = _as_float_triplet(sys_tbl["kshift"], "[system] kshift")
    if "wfn_file" in sys_tbl:
        _set_unique(flat, "wfn_file", str(sys_tbl["wfn_file"]), "[system] wfn_file", origins)
    if "pseudo_dir" in sys_tbl:
        pdir = str(sys_tbl["pseudo_dir"]).strip()
        meta["pseudo_dir"] = pdir if os.path.isabs(pdir) else os.path.normpath(os.path.join(deck_dir, pdir))
    if "verbose" in sys_tbl:
        _set_unique(flat, "verbose", bool(sys_tbl["verbose"]), "[system] verbose", origins)

    # ---- [gw] ---------------------------------------------------------------
    gw_tbl = raw.get("gw", {})
    _check_allowed_keys(gw_tbl, _GW_TOML_KEYS, "gw", path)
    is_qsgw = False
    if "calculation" in gw_tbl:
        calc = str(gw_tbl["calculation"]).strip().lower()
        if calc not in _CALCULATION_TO_SOLVER:
            raise ValueError(
                f"GATE toml_invalid_value: [gw] calculation = {gw_tbl['calculation']!r}; "
                "want 'g0w0' or 'qsgw'."
            )
        solver = _CALCULATION_TO_SOLVER[calc]
        is_qsgw = solver == "self_consistent"
        _set_unique(flat, "qp_solver", solver, "[gw] calculation", origins)

    if "frequency_dependence" in gw_tbl:
        freq = str(gw_tbl["frequency_dependence"]).strip().lower()
        if freq == "mpa":
            raise ValueError(
                "GATE mpa_removed: [gw] frequency_dependence = 'mpa' (elementwise body MPA) "
                "was removed; use 'tangential' (production full-frequency GW) or 'cd' (contour deformation)."
            )
        if freq not in _FREQ_TO_MODE:
            raise ValueError(
                f"GATE toml_invalid_value: [gw] frequency_dependence = {gw_tbl['frequency_dependence']!r}; "
                f"want one of {sorted(_FREQ_TO_MODE)}."
            )
        cmode, _ = _FREQ_TO_MODE[freq]
        _set_unique(flat, "compute_mode", cmode, "[gw] frequency_dependence", origins)

    for bk in ("number_bands", "number_bands_chi", "number_bands_sigma", "number_bands_protected"):
        if bk in gw_tbl:
            _set_unique(flat, bk, int(gw_tbl[bk]), f"[gw] {bk}", origins)

    if "nval" in gw_tbl:
        _set_unique(flat, "nval", int(gw_tbl["nval"]), "[gw] nval", origins)
    if "ncond" in gw_tbl:
        _set_unique(flat, "ncond", int(gw_tbl["ncond"]), "[gw] ncond", origins)

    if "sigma_omega_range" in gw_tbl:
        rng = gw_tbl["sigma_omega_range"]
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            raise ValueError("[gw] sigma_omega_range expects [min_ev, max_ev]")
        _set_unique(flat, "sigma_omega_min_ev", float(rng[0]), "[gw] sigma_omega_range", origins)
        _set_unique(flat, "sigma_omega_max_ev", float(rng[1]), "[gw] sigma_omega_range", origins)
    for ok in ("sigma_omega_min_ev", "sigma_omega_max_ev"):
        if ok in gw_tbl:
            _set_unique(flat, ok, float(gw_tbl[ok]), f"[gw] {ok}", origins)

    qp_window_pair: tuple[float, float] | None = None
    if "qp_window_ev" in gw_tbl:
        rng = gw_tbl["qp_window_ev"]
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            raise ValueError("[gw] qp_window_ev expects [min_ev, max_ev]")
        qp_window_pair = (float(rng[0]), float(rng[1]))

    if "broadening" in gw_tbl:
        _set_unique(flat, "sigma_regularization_ev", float(gw_tbl["broadening"]), "[gw] broadening", origins)
    if "band_extrapolation" in gw_tbl:
        _set_unique(flat, "use_band_extrapolation", bool(gw_tbl["band_extrapolation"]), "[gw] band_extrapolation", origins)

    if "head_correction" in gw_tbl:
        hc = str(gw_tbl["head_correction"]).strip()
        hcl = hc.lower()
        if hcl in ("auto", "full"):
            _set_unique(flat, "head_correction", "full", "[gw] head_correction", origins)
        elif hcl in ("off", "none", "false"):
            _set_unique(flat, "head_correction", "off", "[gw] head_correction", origins)
        elif hcl.endswith(".h5") or "/" in hc:
            _set_unique(flat, "head_correction", "full", "[gw] head_correction", origins)
            _set_unique(flat, "head_dense_file", hc, "[gw] head_correction", origins)
        else:
            raise ValueError(
                f"GATE toml_invalid_value: [gw] head_correction = {hc!r}; "
                "want 'auto', 'full', 'off', or a dense dipole .h5 path."
            )

    if "smearing" in gw_tbl:
        sm_ev = float(gw_tbl["smearing"])
        _set_unique(flat, "occ_smearing_width_ry", sm_ev / RY_TO_EV, "[gw] smearing", origins)

    if "screening" in gw_tbl:
        scr = str(gw_tbl["screening"]).strip().lower()
        if scr not in _SCREENING_TO_DIAGRAMS:
            raise ValueError(
                f"GATE toml_invalid_value: [gw] screening = {gw_tbl['screening']!r}; "
                "want 'rpa' or 'bse_ladder'."
            )
        _set_unique(flat, "screening_diagrams", _SCREENING_TO_DIAGRAMS[scr], "[gw] screening", origins)

    is_4c = False
    if "relativity" in gw_tbl:
        rel = str(gw_tbl["relativity"]).strip().lower()
        if rel not in _RELATIVITY_TO_BISPINOR:
            raise ValueError(
                f"GATE toml_invalid_value: [gw] relativity = {gw_tbl['relativity']!r}; "
                "want 'scalar', '2c', or '4c'."
            )
        is_4c = _RELATIVITY_TO_BISPINOR[rel]
        _set_unique(flat, "bispinor", is_4c, "[gw] relativity", origins)
    if "bispinor_route" in gw_tbl:
        _set_unique(flat, "bispinor_gw", str(gw_tbl["bispinor_route"]), "[gw] bispinor_route", origins)

    if "sc" in gw_tbl:
        sc = gw_tbl["sc"]
        if not isinstance(sc, dict):
            raise ValueError("[gw] sc must be a table, e.g. { max_iter = 6, tol_ev = 0.005 }")
        _check_allowed_keys(
            sc,
            {"max_iter", "tol_ev", "semicore", "frozen_core_bands",
             "initial_qp_rotations_file", "head_update"},
            "gw.sc", path,
        )
        if "max_iter" in sc:
            _set_unique(flat, "sc_max_iter", int(sc["max_iter"]), "[gw.sc] max_iter", origins)
        if "tol_ev" in sc:
            _set_unique(flat, "sc_tol_ev", float(sc["tol_ev"]), "[gw.sc] tol_ev", origins)
        if "semicore" in sc:
            semi = str(sc["semicore"]).strip().lower()
            _set_unique(flat, "sc_semicore", "dft" if semi == "auto" else semi, "[gw.sc] semicore", origins)
        if "frozen_core_bands" in sc:
            _set_unique(flat, "sc_frozen_core_bands", int(sc["frozen_core_bands"]), "[gw.sc] frozen_core_bands", origins)
        if "initial_qp_rotations_file" in sc:
            _set_unique(flat, "sc_initial_qp_rotations_file", str(sc["initial_qp_rotations_file"]), "[gw.sc]", origins)
        if "head_update" in sc:
            hu = str(sc["head_update"]).strip().lower()
            _set_unique(flat, "sc_head_update", "parallel_transport" if hu == "berry" else hu, "[gw.sc] head_update", origins)

    for fk in ("centroids_file", "centroids_file_current", "onebody_file",
               "hubbard_input", "hubbard_occupations"):
        if fk in gw_tbl:
            _set_unique(flat, fk, str(gw_tbl[fk]), f"[gw] {fk}", origins)
    if "interp_points_file" in gw_tbl:
        _set_unique(flat, "centroids_file", str(gw_tbl["interp_points_file"]), "[gw] interp_points_file", origins)
    if "interp_points_file_current" in gw_tbl:
        _set_unique(
            flat, "centroids_file_current", str(gw_tbl["interp_points_file_current"]),
            "[gw] interp_points_file_current", origins,
        )
    for ck in ("bare_coulomb_cutoff", "screened_coulomb_cutoff", "zeta_cutoff"):
        if ck in gw_tbl:
            _set_unique(flat, ck, float(gw_tbl[ck]), f"[gw] {ck}", origins)
    for bk in ("do_preprocessing", "write_poles", "write_qsgw_datasets",
               "write_wfn_h5", "write_zeta_file"):
        if bk in gw_tbl:
            _set_unique(flat, bk, bool(gw_tbl[bk]), f"[gw] {bk}", origins)
    if "write_zeta" in gw_tbl:
        _set_unique(flat, "write_zeta_file", bool(gw_tbl["write_zeta"]), "[gw] write_zeta", origins)
    if "write_wfn" in gw_tbl:
        _set_unique(flat, "write_wfn_h5", bool(gw_tbl["write_wfn"]), "[gw] write_wfn", origins)

    gw_ptol: float | None = None
    if "p_tolerance" in gw_tbl:
        gw_ptol = _validate_p_tolerance(gw_tbl["p_tolerance"], "[gw] p_tolerance")

    # Auto-discover interp_points.dat (or legacy centroids_frac_*.txt) if omitted
    if discover_centroids and "centroids_file" not in flat:
        auto_c = discover_centroids_file(deck_dir, current=False)
        if auto_c is not None:
            flat["centroids_file"] = auto_c
            origins["centroids_file"] = "auto-discovered"
    if discover_centroids and is_4c and "centroids_file_current" not in flat:
        auto_cc = discover_centroids_file(deck_dir, current=True)
        if auto_cc is not None:
            flat["centroids_file_current"] = auto_cc
            origins["centroids_file_current"] = "auto-discovered"

    # Restart handling: pass policy straight through to gw_config + collective rank-0
    # restart_state.probe_restart_state (no uncoordinated rank-local filesystem probe!).
    if "restart" in gw_tbl:
        rst = gw_tbl["restart"]
        if isinstance(rst, bool):
            _set_unique(flat, "restart", rst, "[gw] restart", origins)
        else:
            rs = str(rst).strip().lower()
            if rs == "auto":
                _set_unique(flat, "restart", "auto", "[gw] restart", origins)
            elif rs in ("do_preprocessing", "preprocess", "preprocessing"):
                _set_unique(flat, "restart", "do_preprocessing", "[gw] restart", origins)
            elif rs in ("fresh", "false", "no", "off", "0"):
                _set_unique(flat, "restart", False, "[gw] restart", origins)
            elif rs in ("true", "yes", "on", "1", "resume"):
                _set_unique(flat, "restart", True, "[gw] restart", origins)
            else:
                raise ValueError(
                    f"GATE toml_invalid_value: [gw] restart = {rst!r}; "
                    "want 'auto', 'do_preprocessing', 'fresh', true, or false."
                )

    # ---- [interp_points] / [centroids] --------------------------------------
    if "interp_points" in raw and "centroids" in raw:
        raise ValueError(
            f"GATE toml_duplicate_table: {path} defines both [interp_points] and [centroids]; keep one."
        )
    ip_sec = "interp_points" if "interp_points" in raw else "centroids"
    c_tbl = raw.get(ip_sec, {})
    _check_allowed_keys(
        c_tbl,
        {"n_points", "n_centroids", "p_tolerance", "tolerance", "refine", "density_mode", "seed", "fit_window"},
        ip_sec, path,
    )
    if "n_points" in c_tbl and "n_centroids" in c_tbl and c_tbl["n_points"] != c_tbl["n_centroids"]:
        raise ValueError(f"[{ip_sec}] n_points and n_centroids disagree; keep one.")
    for nc_key in ("n_points", "n_centroids"):
        if nc_key in c_tbl:
            raw_nc = c_tbl[nc_key]
            if isinstance(raw_nc, bool):
                raise ValueError(
                    f"GATE toml_invalid_value: [{ip_sec}] {nc_key} = {raw_nc!r}; "
                    "want 'auto' or a positive integer."
                )
            if isinstance(raw_nc, str):
                if raw_nc.strip().lower() != "auto":
                    raise ValueError(
                        f"GATE toml_invalid_value: [{ip_sec}] {nc_key} = {raw_nc!r}; "
                        "want 'auto' or a positive integer."
                    )
            elif isinstance(raw_nc, int):
                if raw_nc <= 0:
                    raise ValueError(
                        f"GATE toml_invalid_value: [{ip_sec}] {nc_key} = {raw_nc!r}; "
                        "want 'auto' or a positive integer."
                    )
            else:
                raise ValueError(
                    f"GATE toml_invalid_value: [{ip_sec}] {nc_key} = {raw_nc!r}; "
                    "want 'auto' or a positive integer."
                )
    if "refine" in c_tbl:
        raw_ref = c_tbl["refine"]
        if not isinstance(raw_ref, str) or raw_ref.strip().lower() not in ("auto", "coulomb", "none"):
            raise ValueError(
                f"GATE toml_invalid_value: [{ip_sec}] refine = {raw_ref!r}; "
                "want 'auto', 'coulomb', or 'none'."
            )
    if "density_mode" in c_tbl:
        raw_dm = c_tbl["density_mode"]
        if not isinstance(raw_dm, str) or raw_dm.strip().lower() not in ("auto", "scalar", "current"):
            raise ValueError(
                f"GATE toml_invalid_value: [{ip_sec}] density_mode = {raw_dm!r}; "
                "want 'auto', 'scalar', or 'current'."
            )
    ip_ptol: float | None = None
    if "p_tolerance" in c_tbl:
        ip_ptol = _validate_p_tolerance(c_tbl["p_tolerance"], f"[{ip_sec}] p_tolerance")
    if "tolerance" in c_tbl:
        t_val = _validate_p_tolerance(c_tbl["tolerance"], f"[{ip_sec}] tolerance")
        if ip_ptol is not None and abs(ip_ptol - t_val) > 1e-9 * max(abs(ip_ptol), abs(t_val)):
            raise ValueError(
                f"GATE toml_duplicate_key: `p_tolerance` set both by [{ip_sec}] p_tolerance ({ip_ptol:g}) "
                f"and by [{ip_sec}] tolerance ({t_val:g}). Keep one."
            )
        ip_ptol = t_val
    if gw_ptol is not None and ip_ptol is not None:
        if abs(gw_ptol - ip_ptol) > 1e-9 * max(abs(gw_ptol), abs(ip_ptol)):
            raise ValueError(
                f"GATE toml_duplicate_key: `p_tolerance` set both by [gw] p_tolerance ({gw_ptol:g}) "
                f"and by [{ip_sec}] p_tolerance ({ip_ptol:g}). Keep one."
            )
    resolved_ptol = ip_ptol if ip_ptol is not None else gw_ptol
    tc_norm = dict(c_tbl)
    if "n_points" in tc_norm and "n_centroids" not in tc_norm:
        tc_norm["n_centroids"] = tc_norm["n_points"]
    if resolved_ptol is not None:
        tc_norm["p_tolerance"] = resolved_ptol
        tc_norm["tolerance"] = resolved_ptol
    meta["toml_centroids"] = tc_norm

    # ---- [bands] ------------------------------------------------------------
    bd_tbl = raw.get("bands", {})
    _check_allowed_keys(
        bd_tbl,
        {"kpath", "kgrid_fine", "kshift_fine", "eqp_corrections", "number_bands", "color"},
        "bands", path,
    )
    meta["toml_bands"] = dict(bd_tbl)
    if "kpath" in bd_tbl:
        meta["kpoints_crystal_b"] = parse_toml_path(bd_tbl["kpath"], "[bands] kpath")
    bse_tbl = raw.get("bse", {})
    if "kgrid_fine" in bd_tbl and "kgrid_fine" not in bse_tbl:
        _set_unique(flat, "kgrid_fine", _format_seq(bd_tbl["kgrid_fine"], "[bands] kgrid_fine", length=3, cast=int), "[bands] kgrid_fine", origins)
        _set_unique(flat, "get_centroids_fi", True, "[bands] kgrid_fine", origins)
    if "kshift_fine" in bd_tbl and "kshift_fine" not in bse_tbl:
        _set_unique(flat, "kgrid_fine_shift", _format_seq(bd_tbl["kshift_fine"], "[bands] kshift_fine", length=3, cast=float), "[bands] kshift_fine", origins)

    # ---- [bse] --------------------------------------------------------------
    for bad_bse in ("number_val_bands", "number_cond_bands"):
        if bad_bse in bse_tbl:
            repl_bse = "nval" if bad_bse == "number_val_bands" else "ncond"
            raise ValueError(
                f"GATE toml_retired_alias: [bse] {bad_bse} in {path} was removed; "
                f"use `{repl_bse}` instead."
            )
    _check_allowed_keys(
        bse_tbl,
        {
            "nval", "ncond",
            "number_cond_bands_coarse", "number_eigenvalues",
            "kgrid_fine", "kshift_fine", "qgrid", "full_bse",
            "eqp_corrections", "energy_resolution", "broadening_type",
            "omega_range_ev", "write_eigenvectors", "spin_channel",
            "polarization", "use_velocity", "dipoles", "dipole_file",
            "qpath", "haydock", "number_iterations",
            "exciton_q_shift", "extended_kernel",
        },
        "bse", path,
    )
    if "nval" in bse_tbl:
        bse_nv = int(bse_tbl["nval"])
        _set_unique(flat, "number_val_bands_fine", bse_nv, "[bse] nval", origins)
        _set_unique(flat, "number_val_bands", bse_nv, "[bse] nval", origins)

    if "ncond" in bse_tbl:
        bse_nc = int(bse_tbl["ncond"])
        _set_unique(flat, "number_cond_bands_fine", bse_nc, "[bse] ncond", origins)
        _set_unique(flat, "number_cond_bands", bse_nc, "[bse] ncond", origins)

    if "number_cond_bands_coarse" in bse_tbl:
        _set_unique(flat, "number_cond_bands_coarse", int(bse_tbl["number_cond_bands_coarse"]), "[bse]", origins)
    if "number_eigenvalues" in bse_tbl:
        _set_unique(flat, "number_eigenvalues", int(bse_tbl["number_eigenvalues"]), "[bse] number_eigenvalues", origins)

    has_fine = False
    if "kgrid_fine" in bse_tbl:
        kg_f = _as_int_triplet(bse_tbl["kgrid_fine"], "[bse] kgrid_fine")
        _set_unique(flat, "kgrid_fine", f"{kg_f[0]} {kg_f[1]} {kg_f[2]}", "[bse] kgrid_fine", origins)
        has_fine = True
    if "kshift_fine" in bse_tbl:
        ks_f = _as_float_triplet(bse_tbl["kshift_fine"], "[bse] kshift_fine")
        if any(abs(x) > 0.0 for x in ks_f):
            _set_unique(flat, "kgrid_fine_shift", f"{ks_f[0]} {ks_f[1]} {ks_f[2]}", "[bse] kshift_fine", origins)
    if "qgrid" in bse_tbl:
        meta["toml_bse_qgrid"] = _as_int_triplet(bse_tbl["qgrid"], "[bse] qgrid")
    if "full_bse" in bse_tbl:
        _set_unique(flat, "full_bse", bool(bse_tbl["full_bse"]), "[bse] full_bse", origins)

    if "eqp_corrections" in bse_tbl:
        eqp_raw = bse_tbl["eqp_corrections"]
        if isinstance(eqp_raw, bool):
            eqp_s = "auto" if eqp_raw else "none"
        else:
            eqp_s = str(eqp_raw).strip()
        eqp_l = eqp_s.lower()
        if eqp_l in ("none", "off", "dft", "false"):
            pass
        elif eqp_l == "auto":
            found, kind = _discover_auto_eqp(deck_dir, is_qsgw=is_qsgw)
            if kind == "rotations" and found:
                _set_unique(flat, "qp_rotations_file", found, "[bse] eqp_corrections", origins)
            elif kind == "eqp" and found:
                target_k = "eqp_co_corrections" if has_fine else "eqp_corrections"
                _set_unique(flat, target_k, found, "[bse] eqp_corrections", origins)
        elif eqp_l.endswith(".h5"):
            _set_unique(flat, "qp_rotations_file", eqp_s, "[bse] eqp_corrections", origins)
        else:
            target_k = "eqp_co_corrections" if has_fine else "eqp_corrections"
            _set_unique(flat, target_k, eqp_s, "[bse] eqp_corrections", origins)

    if "energy_resolution" in bse_tbl:
        _set_unique(flat, "energy_resolution", float(bse_tbl["energy_resolution"]), "[bse] energy_resolution", origins)
    if "broadening_type" in bse_tbl:
        bt = str(bse_tbl["broadening_type"]).strip().lower()
        if bt == "gaussian":
            _set_unique(flat, "gaussian_broadening", True, "[bse] broadening_type", origins)
        elif bt == "lorentzian":
            _set_unique(flat, "lorentzian_broadening", True, "[bse] broadening_type", origins)
        else:
            raise ValueError(f"GATE toml_invalid_value: [bse] broadening_type = {bt!r}; want 'gaussian' or 'lorentzian'.")

    if "omega_range_ev" in bse_tbl:
        orng = bse_tbl["omega_range_ev"]
        if not isinstance(orng, (list, tuple)) or len(orng) not in (2, 3):
            raise ValueError("[bse] omega_range_ev expects [min_ev, max_ev] or [min_ev, max_ev, step_ev]")
        _set_unique(flat, "omega_min_ev", float(orng[0]), "[bse] omega_range_ev", origins)
        _set_unique(flat, "omega_max_ev", float(orng[1]), "[bse] omega_range_ev", origins)
        if len(orng) == 3:
            _set_unique(flat, "delta_frequency", float(orng[2]), "[bse] omega_range_ev", origins)

    if "write_eigenvectors" in bse_tbl:
        we = bse_tbl["write_eigenvectors"]
        if isinstance(we, bool):
            we_n = (int(flat["number_eigenvalues"]) if "number_eigenvalues" in flat else -1) if we else 0
        else:
            we_n = int(we)
        _set_unique(flat, "write_eigenvectors", we_n, "[bse] write_eigenvectors", origins)

    if "spin_channel" in bse_tbl:
        sc_ch = str(bse_tbl["spin_channel"]).strip().lower()
        if sc_ch == "auto":
            pass
        elif sc_ch == "singlet":
            _set_unique(flat, "spin_singlet", True, "[bse] spin_channel", origins)
        elif sc_ch == "triplet":
            _set_unique(flat, "spin_triplet", True, "[bse] spin_channel", origins)
        elif sc_ch == "spinor":
            _set_unique(flat, "spinor", True, "[bse] spin_channel", origins)
        elif sc_ch == "rpa":
            _set_unique(flat, "local_fields", True, "[bse] spin_channel", origins)
        else:
            raise ValueError(
                f"GATE toml_invalid_value: [bse] spin_channel = {sc_ch!r}; "
                "want 'auto', 'singlet', 'triplet', 'spinor', or 'rpa'."
            )

    if "polarization" in bse_tbl:
        _set_unique(flat, "polarization", _format_seq(bse_tbl["polarization"], "[bse] polarization", length=3, cast=float), "[bse] polarization", origins)
    if "use_velocity" in bse_tbl:
        uv = bool(bse_tbl["use_velocity"])
        meta["bse_use_velocity"] = uv
        _set_unique(flat, "use_velocity" if uv else "use_momentum", True, "[bse] use_velocity", origins)
    if "dipole_file" in bse_tbl:
        _set_unique(flat, "dipole_file", str(bse_tbl["dipole_file"]), "[bse] dipole_file", origins)
    elif bse_tbl and bse_tbl.get("dipoles", True) is not False and "dipole_file" not in flat:
        def _scan_dipole():
            for dip_cand in ("onebody.h5", "dipole.h5"):
                if os.path.isfile(os.path.join(deck_dir, dip_cand)):
                    return dip_cand
            return None

        dip_found = _rank0_fs_read(deck_dir, stage="deck_toml.discover_dipole", read=_scan_dipole)
        if dip_found is not None:
            flat["dipole_file"] = dip_found
            origins["dipole_file"] = "auto-discovered"

    if "qpath" in bse_tbl:
        qp = parse_toml_path(bse_tbl["qpath"], "[bse] qpath")
        meta["bse_qpath"] = qp
        if meta["kpoints_crystal_b"] is None:
            meta["kpoints_crystal_b"] = qp
    if "haydock" in bse_tbl:
        _set_unique(flat, "haydock", bool(bse_tbl["haydock"]), "[bse] haydock", origins)
    if "number_iterations" in bse_tbl:
        _set_unique(flat, "number_iterations", int(bse_tbl["number_iterations"]), "[bse] number_iterations", origins)
    if "exciton_q_shift" in bse_tbl:
        _set_unique(flat, "exciton_q_shift", _format_seq(bse_tbl["exciton_q_shift"], "[bse] exciton_q_shift", length=4, cast=float), "[bse] exciton_q_shift", origins)
    if "extended_kernel" in bse_tbl:
        _set_unique(flat, "extended_kernel", bool(bse_tbl["extended_kernel"]), "[bse] extended_kernel", origins)

    # ---- [expert] pass-through ----------------------------------------------
    exp_tbl = raw.get("expert", {})
    exp_keys = []
    for k, v in exp_tbl.items():
        kl = str(k).lower()
        exp_keys.append(kl)
        if isinstance(v, (list, tuple)):
            v = " ".join(str(x) for x in v)
        _set_unique(flat, kl, v, f"[expert] {k}", origins)
    meta["expert_keys"] = frozenset(exp_keys)

    # Synthesize derived defaults AFTER [expert] merge so explicit [expert]
    # overrides never collide with GATE toml_duplicate_key.
    if (
        "ncond" in gw_tbl
        and "nval" not in flat
        and "number_bands_protected" not in flat
    ):
        # Explicit ncond without nval -> inherit full valence count from WFN.h5
        meta["toml_nval_auto"] = True
        _set_unique(flat, "nval", 0, "[gw] auto-nval", origins)

    if qp_window_pair is not None:
        lo, hi = qp_window_pair
        if "sigma_omega_min_ev" not in flat:
            _set_unique(flat, "sigma_omega_min_ev", lo, "[gw] qp_window_ev", origins)
        if "sigma_omega_max_ev" not in flat:
            _set_unique(flat, "sigma_omega_max_ev", hi, "[gw] qp_window_ev", origins)
        exp_acc = str(flat.get("sigma_w_accuracy", "")).strip().lower()
        if (
            flat.get("compute_mode") == "tangential"
            and exp_acc in ("optical", "ordered_optical")
            and "sigma_w_qp_window_ev" not in flat
        ):
            _set_unique(flat, "sigma_w_qp_window_ev", f"{lo}:{hi}", "[gw] qp_window_ev", origins)

    return DeckSectionView(flat), meta


def verify_expected_kgrid(wfn: Any, params: Mapping[str, Any], *, source: str = "") -> None:
    """Cross-check ``[system] kgrid`` (and optional ``kshift``) against ``WFN.h5``."""
    exp_kg = params.get("_expected_kgrid")
    if exp_kg is not None:
        wfn_kg = tuple(int(x) for x in list(wfn.kgrid)[:3])
        if wfn_kg != tuple(exp_kg):
            loc = f" in {source}" if source else ""
            raise ValueError(
                f"GATE kgrid_mismatch: [system] kgrid{loc} is {tuple(exp_kg)}, "
                f"but WFN.h5 holds {wfn_kg}. Stage the matching WFN.h5 or fix [system] kgrid."
            )
    exp_sh = params.get("_expected_kshift")
    if exp_sh is not None:
        raw_sh = getattr(wfn, "kgrid_shift", getattr(wfn, "shift", None))
        if raw_sh is not None:
            wfn_sh = tuple(float(x) for x in list(raw_sh)[:3])
            if any(abs(a - b) > 1e-4 for a, b in zip(wfn_sh, exp_sh)):
                loc = f" in {source}" if source else ""
                raise ValueError(
                    f"GATE kshift_mismatch: [system] kshift{loc} is {tuple(exp_sh)}, "
                    f"but WFN.h5 holds {wfn_sh}."
                )


def extract_nscf_toml(path: str) -> dict[str, Any]:
    """Read ``[nscf]`` (+ inherited ``[system] kgrid``) from ``lorrax.toml``."""
    raw = load_toml_deck(path)
    if "nscf" not in raw:
        raise ValueError(f"GATE nscf_missing_table: {path} has no [nscf] table.")
    nscf = dict(raw["nscf"])
    if "kshift" in nscf:
        raise ValueError(
            f"GATE toml_unsupported_key: [nscf] kshift in {path} is not supported by "
            "psp.nscf_input (NSCF runs on an unshifted Monkhorst-Pack kgrid; drop kshift from [nscf])."
        )
    sys_tbl = raw.get("system", {})
    if "number_bands" in nscf and "nbnd" not in nscf:
        nscf["nbnd"] = nscf.pop("number_bands")
    if "kgrid" not in nscf and "kgrid" in sys_tbl:
        nscf["kgrid"] = sys_tbl["kgrid"]
    if "kgrid" in nscf and not isinstance(nscf["kgrid"], str):
        nscf["kgrid"] = _format_seq(nscf["kgrid"], "[nscf] kgrid", length=3, cast=int)
    return nscf


def extract_downfold_toml(path: str) -> dict[str, Any]:
    """Read ``[downfold]`` (+ inherited ``[bse] nval/ncond`` and ``parent_input_file``) from ``lorrax.toml``."""
    raw = load_toml_deck(path)
    if "downfold" not in raw:
        raise ValueError(f"GATE downfold_missing_table: {path} has no [downfold] table.")
    df = dict(raw["downfold"])
    bse = raw.get("bse", {})
    sys_tbl = raw.get("system", {})
    if "nval" in df and "bse_val_bands" not in df:
        df["bse_val_bands"] = df.pop("nval")
    if "ncond" in df and "bse_cond_bands" not in df:
        df["bse_cond_bands"] = df.pop("ncond")
    if "bse_val_bands" not in df and ("nval" in bse or "number_val_bands" in bse):
        df["bse_val_bands"] = bse.get("nval", bse.get("number_val_bands"))
    if "bse_cond_bands" not in df and ("ncond" in bse or "number_cond_bands" in bse):
        df["bse_cond_bands"] = bse.get("ncond", bse.get("number_cond_bands"))
    if "n_centroids" in df and "mu_small" not in df:
        df["mu_small"] = df.pop("n_centroids")
    if "tolerance_mev" in df and "downfold_tolerance_mev" not in df:
        df["downfold_tolerance_mev"] = df.pop("tolerance_mev")
    if "tolerance_ev" in df and "downfold_tolerance_mev" not in df:
        df["downfold_tolerance_mev"] = float(df.pop("tolerance_ev")) * 1000.0
    if "verbose" not in df and "verbose" in sys_tbl:
        df["verbose"] = bool(sys_tbl["verbose"])
    if "parent_input_file" not in df and ("gw" in raw or "system" in raw):
        df["parent_input_file"] = os.path.basename(path)
    if "source_restart" not in df:
        df["source_restart"] = "."
    return df


def extract_epsmat_toml(path: str) -> dict[str, Any]:
    """Read ``[epsmat]`` from ``lorrax.toml``."""
    raw = load_toml_deck(path)
    if "epsmat" not in raw:
        raise ValueError(f"GATE epsmat_missing_table: {path} has no [epsmat] table.")
    ep = dict(raw["epsmat"])
    sys_tbl = raw.get("system", {})
    if "parent_input_file" not in ep and ("gw" in raw or "system" in raw):
        ep["parent_input_file"] = os.path.basename(path)
    if "source_restart" not in ep and ("gw" in raw or "system" in raw):
        ep["source_restart"] = "."
    if "verbose" not in ep and "verbose" in sys_tbl:
        ep["verbose"] = bool(sys_tbl["verbose"])
    if "q0_vector" in ep and not isinstance(ep["q0_vector"], str):
        ep["q0_vector"] = _format_seq(ep["q0_vector"], "[epsmat] q0_vector", length=3, cast=float)
    if "files" in ep and isinstance(ep["files"], (list, tuple)):
        ep["files"] = " ".join(str(x) for x in ep["files"])
    return ep


def _resolve_deck_rel(deck_dir: str, value: Any) -> str:
    s = str(value).strip()
    if not s:
        return ""
    return s if os.path.isabs(s) else os.path.normpath(os.path.join(deck_dir, s))


def extract_qe2wfn_toml(path: str) -> dict[str, Any]:
    """Read ``[qe2wfn]`` (+ inherited ``[system] wfn_file/kgrid/kshift``) from ``lorrax.toml``."""
    raw = load_toml_deck(path)
    if "qe2wfn" not in raw:
        raise ValueError(f"GATE qe2wfn_missing_table: {path} has no [qe2wfn] table.")
    qt = dict(raw["qe2wfn"])
    _check_allowed_keys(
        qt,
        {
            "save_dir", "out", "output", "kgrid", "kshift", "nbnd", "number_bands",
            "real_or_complex", "symm_type", "workers", "chunk_mb", "verify_norm",
            "copy_schema", "log_file", "quiet", "backend",
        },
        "qe2wfn", path,
    )
    deck_dir = os.path.dirname(os.path.abspath(path))
    sys_tbl = raw.get("system", {})
    if "output" in qt and "out" not in qt:
        qt["out"] = qt.pop("output")
    if "number_bands" in qt and "nbnd" not in qt:
        qt["nbnd"] = qt.pop("number_bands")
    if "out" not in qt:
        qt["out"] = str(sys_tbl.get("wfn_file", "WFN.h5"))
    if "kgrid" not in qt and "kgrid" in sys_tbl:
        qt["kgrid"] = sys_tbl["kgrid"]
    if "kshift" not in qt and "kshift" in sys_tbl:
        qt["kshift"] = sys_tbl["kshift"]

    out: dict[str, Any] = {}
    if "save_dir" in qt and qt["save_dir"] is not None:
        out["save_dir"] = _resolve_deck_rel(deck_dir, qt["save_dir"])
    if "out" in qt and qt["out"] is not None:
        out["out"] = _resolve_deck_rel(deck_dir, qt["out"])
    if "log_file" in qt and qt["log_file"] is not None:
        out["log_file"] = _resolve_deck_rel(deck_dir, qt["log_file"])
    if "kgrid" in qt and qt["kgrid"] is not None:
        out["kgrid"] = list(_as_int_triplet(qt["kgrid"], "[qe2wfn] kgrid"))
    if "kshift" in qt and qt["kshift"] is not None:
        out["kshift"] = list(_as_float_triplet(qt["kshift"], "[qe2wfn] kshift"))
    if "nbnd" in qt and qt["nbnd"] is not None:
        out["nbnd"] = int(qt["nbnd"])
    if "real_or_complex" in qt and qt["real_or_complex"] is not None:
        out["real_or_complex"] = int(qt["real_or_complex"])
    if "symm_type" in qt and qt["symm_type"] is not None:
        out["symm_type"] = str(qt["symm_type"]).strip().lower()
    if "workers" in qt and qt["workers"] is not None:
        out["workers"] = int(qt["workers"])
    if "chunk_mb" in qt and qt["chunk_mb"] is not None:
        out["chunk_mb"] = float(qt["chunk_mb"])
    if "verify_norm" in qt:
        out["verify_norm"] = bool(qt["verify_norm"])
    if "copy_schema" in qt:
        out["copy_schema"] = bool(qt["copy_schema"])
    if "quiet" in qt:
        out["quiet"] = bool(qt["quiet"])
    if "backend" in qt and qt["backend"] is not None:
        out["backend"] = str(qt["backend"]).strip().lower()
    return out


def extract_bsemat_toml(path: str) -> dict[str, Any]:
    """Read ``[bsemat]`` (+ inherited ``[bse]`` kernel settings) from ``lorrax.toml``."""
    raw = load_toml_deck(path)
    if "bsemat" not in raw:
        return {}
    bm = dict(raw["bsemat"])
    _check_allowed_keys(
        bm,
        {
            "wfn_co", "bgw_eps", "gauge", "q0_body", "q0_vector", "mu_small",
            "downfold_rcond", "wfnq_co", "output", "out", "summary",
            "nval", "ncond", "number_val_bands", "number_cond_bands",
            "extended_kernel", "exciton_q_shift",
        },
        "bsemat", path,
    )
    deck_dir = os.path.dirname(os.path.abspath(path))
    if "out" in bm and "output" not in bm:
        bm["output"] = bm.pop("out")

    def _as_str_list(v: Any) -> list[str]:
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v]
        return [str(v).strip()]

    out: dict[str, Any] = {}
    for pk in ("wfn_co", "bgw_eps", "wfnq_co", "output", "summary"):
        if pk in bm and bm[pk] is not None and str(bm[pk]).strip():
            out[pk] = _resolve_deck_rel(deck_dir, bm[pk])
    if "gauge" in bm and bm["gauge"] is not None:
        out["gauge"] = _as_str_list(bm["gauge"])
    if "q0_body" in bm and bm["q0_body"] is not None:
        out["q0_body"] = _as_str_list(bm["q0_body"])
    if "mu_small" in bm and bm["mu_small"] is not None:
        out["mu_small"] = _as_str_list(bm["mu_small"])
    if "q0_vector" in bm and bm["q0_vector"] is not None:
        out["q0_vector"] = list(_as_float_triplet(bm["q0_vector"], "[bsemat] q0_vector"))
    if "downfold_rcond" in bm and bm["downfold_rcond"] is not None:
        out["downfold_rcond"] = float(bm["downfold_rcond"])
    nv = bm.get("nval", bm.get("number_val_bands"))
    nc = bm.get("ncond", bm.get("number_cond_bands"))
    if nv is not None:
        out["n_val"] = int(nv)
    if nc is not None:
        out["n_cond"] = int(nc)
    if "extended_kernel" in bm:
        out["extended_kernel"] = bool(bm["extended_kernel"])
    if "exciton_q_shift" in bm and bm["exciton_q_shift"] is not None:
        out["exciton_q_shift"] = [
            float(x) for x in _format_seq(bm["exciton_q_shift"], "[bsemat] exciton_q_shift", length=4, cast=float).split()
        ]
    return out


def _toml_literal(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:g}"
    if isinstance(val, str):
        esc = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{esc}"'
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_literal(x) for x in val) + "]"
    if isinstance(val, dict):
        inner = ", ".join(f"{k} = {_toml_literal(v)}" for k, v in val.items())
        return "{ " + inner + " }"
    return _toml_literal(str(val))


def stage_downfold_bse_toml(
    parent_path: str,
    child_centroids_file: str,
    *,
    default_parent_present: Mapping[str, bool] | None = None,
    window: Any = None,
    n_occ: int | None = None,
) -> str:
    """Render a ready-to-run child ``lorrax.in`` (TOML syntax) for a downfolded restart bundle."""
    raw = load_toml_deck(parent_path)
    parent_abs = os.path.abspath(parent_path)
    parent_dir = os.path.dirname(parent_abs)
    present = dict(default_parent_present or {})

    sys_tbl = dict(raw.get("system", {}))
    gw_tbl = dict(raw.get("gw", {}))
    bse_tbl = dict(raw.get("bse", {}))
    bands_tbl = dict(raw.get("bands", {}))
    exp_tbl = dict(raw.get("expert", {}))

    if "wfn_file" in sys_tbl and sys_tbl["wfn_file"]:
        sys_tbl["wfn_file"] = _resolve_deck_rel(parent_dir, sys_tbl["wfn_file"])
    elif present.get("WFN.h5", False):
        sys_tbl["wfn_file"] = os.path.abspath(os.path.join(parent_dir, "WFN.h5"))
    if "pseudo_dir" in sys_tbl and sys_tbl["pseudo_dir"]:
        sys_tbl["pseudo_dir"] = _resolve_deck_rel(parent_dir, sys_tbl["pseudo_dir"])

    if child_centroids_file:
        gw_tbl.pop("centroids_file", None)
        gw_tbl["interp_points_file"] = os.path.abspath(child_centroids_file)
    elif "interp_points_file" in gw_tbl and gw_tbl["interp_points_file"]:
        gw_tbl["interp_points_file"] = _resolve_deck_rel(parent_dir, gw_tbl["interp_points_file"])
    elif "centroids_file" in gw_tbl and gw_tbl["centroids_file"]:
        gw_tbl["centroids_file"] = _resolve_deck_rel(parent_dir, gw_tbl["centroids_file"])
    for gk in ("interp_points_file_current", "centroids_file_current", "onebody_file",
               "hubbard_input", "hubbard_occupations"):
        if gk in gw_tbl and gw_tbl[gk]:
            gw_tbl[gk] = _resolve_deck_rel(parent_dir, gw_tbl[gk])
    if "head_correction" in gw_tbl and isinstance(gw_tbl["head_correction"], str):
        hc_v = gw_tbl["head_correction"].strip()
        if hc_v.lower().endswith(".h5") or "/" in hc_v:
            gw_tbl["head_correction"] = _resolve_deck_rel(parent_dir, hc_v)
    if isinstance(gw_tbl.get("sc"), dict) and gw_tbl["sc"].get("initial_qp_rotations_file"):
        sc_copy = dict(gw_tbl["sc"])
        sc_copy["initial_qp_rotations_file"] = _resolve_deck_rel(
            parent_dir, sc_copy["initial_qp_rotations_file"],
        )
        gw_tbl["sc"] = sc_copy
    if "onebody_file" not in gw_tbl and present.get("onebody.h5", False):
        gw_tbl["onebody_file"] = os.path.abspath(os.path.join(parent_dir, "onebody.h5"))
    elif "kin_ion_file" not in exp_tbl and present.get("kin_ion.h5", False):
        exp_tbl["kin_ion_file"] = os.path.abspath(os.path.join(parent_dir, "kin_ion.h5"))

    if "dipole_file" in bse_tbl and bse_tbl["dipole_file"]:
        bse_tbl["dipole_file"] = _resolve_deck_rel(parent_dir, bse_tbl["dipole_file"])
    elif present.get("onebody.h5", False):
        bse_tbl["dipole_file"] = os.path.abspath(os.path.join(parent_dir, "onebody.h5"))
    elif present.get("dipole.h5", False):
        bse_tbl["dipole_file"] = os.path.abspath(os.path.join(parent_dir, "dipole.h5"))

    if "eqp_corrections" in bse_tbl:
        eqp_v = bse_tbl["eqp_corrections"]
        if isinstance(eqp_v, str) and eqp_v.strip().lower() not in ("auto", "none", "off", "dft", "false"):
            bse_tbl["eqp_corrections"] = _resolve_deck_rel(parent_dir, eqp_v)
        elif eqp_v is True or (isinstance(eqp_v, str) and eqp_v.strip().lower() == "auto"):
            is_qsgw = str(gw_tbl.get("calculation", "")).strip().lower() in ("qsgw", "self_consistent")
            found, _ = _discover_auto_eqp(parent_dir, is_qsgw=is_qsgw)
            if found:
                bse_tbl["eqp_corrections"] = os.path.abspath(os.path.join(parent_dir, found))
    else:
        is_qsgw = str(gw_tbl.get("calculation", "")).strip().lower() in ("qsgw", "self_consistent")
        found, _ = _discover_auto_eqp(parent_dir, is_qsgw=is_qsgw)
        if found:
            bse_tbl["eqp_corrections"] = os.path.abspath(os.path.join(parent_dir, found))

    if window is not None and n_occ is not None and window.symmetric:
        nv = int(n_occ) - int(window.left[0])
        nc = int(window.left[1]) - int(n_occ)
        if nv > 0 and nc > 0:
            bse_tbl.pop("number_val_bands", None)
            bse_tbl.pop("number_cond_bands", None)
            bse_tbl["nval"] = nv
            bse_tbl["ncond"] = nc
            if "number_cond_bands_coarse" in bse_tbl:
                bse_tbl["number_cond_bands_coarse"] = min(int(bse_tbl["number_cond_bands_coarse"]), nc)

    for ek in ("eqp_corrections", "eqp_co_corrections", "qp_rotations_file",
               "head_dense_file", "wfn_file", "dipole_file",
               "kin_ion_file", "parallel_transport_file"):
        if ek in exp_tbl and isinstance(exp_tbl[ek], str) and exp_tbl[ek].strip():
            exp_tbl[ek] = _resolve_deck_rel(parent_dir, exp_tbl[ek])
    if window is not None and n_occ is not None and window.symmetric:
        nv = int(n_occ) - int(window.left[0])
        nc = int(window.left[1]) - int(n_occ)
        if nv > 0 and nc > 0:
            if "number_val_bands_coarse" in exp_tbl:
                exp_tbl["number_val_bands_coarse"] = min(int(exp_tbl["number_val_bands_coarse"]), nv)
            if "number_cond_bands_coarse" in exp_tbl:
                exp_tbl["number_cond_bands_coarse"] = min(int(exp_tbl["number_cond_bands_coarse"]), nc)

    lines = [
        f"# Auto-staged BSE deck by gw.downfold_run from {parent_abs}",
        "# Run with: lorrax bse  (or python -m bse.bse_jax -i lorrax.in)",
    ]
    for sec_name, tbl in (
        ("system", sys_tbl),
        ("gw", gw_tbl),
        ("bse", bse_tbl),
        ("bands", bands_tbl),
        ("expert", exp_tbl),
    ):
        if not tbl:
            continue
        lines.append("")
        lines.append(f"[{sec_name}]")
        for k, v in tbl.items():
            lines.append(f"{k} = {_toml_literal(v)}")
    lines.append("")
    return "\n".join(lines)


def _format_display_val(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, list):
        return "[" + ", ".join(_format_display_val(x) for x in val) + "]"
    if isinstance(val, dict):
        if "labels" in val:
            pts = "-".join(str(x) for x in val["labels"])
            n = val.get("n_per_segment", "")
            return f"{pts}" + (f" ({n}/seg)" if n else "")
        if "points" in val:
            pts = "-".join(str(x) for x in val["points"])
            n = val.get("n_per_segment", "")
            return f"{pts}" + (f" ({n}/seg)" if n else "")
        if "segments" in val:
            pts = "-".join(str(s.get("label") or "k") for s in val["segments"])
            return f"{pts} ({len(val['segments'])} corners)"
        return ", ".join(f"{k}={_format_display_val(v)}" for k, v in val.items())
    return str(val)


def deck_display_rows(path: str, *, sections: tuple[str, ...] | None = None) -> list[tuple[str, str]]:
    """Return crisp ``(key, value)`` rows for the ``INPUT FLAGS`` report block."""
    raw = load_toml_deck(path)
    wanted = sections if sections is not None else tuple(raw.keys())
    rows: list[tuple[str, str]] = []
    multi = sum(1 for s in wanted if s in raw and raw[s]) > 1
    for sec in wanted:
        tbl = raw.get(sec)
        if not isinstance(tbl, dict):
            continue
        for k, v in tbl.items():
            label = f"{sec}.{k}" if (multi and sec not in ("system", "gw")) else str(k)
            rows.append((label, _format_display_val(v)))
    return rows


def migrate_ini_to_toml(in_path: str) -> str:
    """Convert a legacy ``[cohsex]`` INI deck into a clean minimal ``lorrax.toml``."""
    from gw.gw_config import _DECK_NAMED_KEYS, read_lorrax_input

    params = read_lorrax_input(in_path)
    named = set(params.get(_DECK_NAMED_KEYS, ()))
    sys_lines: list[str] = []
    gw_lines: list[str] = []
    bse_lines: list[str] = []
    bands_lines: list[str] = []
    expert_lines: list[str] = []

    dim_map = {3: "none", 2: "slab", 0: "box"}
    sys_dim = params.get("sys_dim")
    if sys_dim in dim_map:
        sys_lines.append(f'coulomb_truncation = "{dim_map[sys_dim]}"')
    if "wfn_file" in named and params.get("wfn_file") != "WFN.h5":
        sys_lines.append(f'wfn_file           = "{params["wfn_file"]}"')

    solver_map = {"one_shot_dft": "g0w0", "self_consistent": "qsgw"}
    qp_s = str(params.get("qp_solver") or "one_shot_dft").lower()
    gw_lines.append(f'calculation          = "{solver_map.get(qp_s, "g0w0")}"')
    cm = str(params.get("compute_mode") or "tangential").lower()
    if cm == "auto":
        cm = "gn_ppm"
    gw_lines.append(f'frequency_dependence = "{cm}"')
    if "number_bands" in named or "nband" in named:
        gw_lines.append(f'number_bands         = {int(params["number_bands"])}')
    else:
        if "number_bands_chi" in named:
            gw_lines.append(f'number_bands_chi     = {int(params["number_bands_chi"])}')
        if "number_bands_sigma" in named:
            gw_lines.append(f'number_bands_sigma   = {int(params["number_bands_sigma"])}')
    if "nval" in named:
        gw_lines.append(f'nval                 = {int(params["nval"])}')
    if "ncond" in named:
        gw_lines.append(f'ncond                = {int(params["ncond"])}')
    if "number_bands_protected" in named:
        gw_lines.append(f'number_bands_protected = {int(params["number_bands_protected"])}')
    if "sigma_omega_min_ev" in named and "sigma_omega_max_ev" in named:
        gw_lines.append(
            f'sigma_omega_range    = [{float(params["sigma_omega_min_ev"]):g}, {float(params["sigma_omega_max_ev"]):g}]'
        )
    elif "sigma_omega_min_ev" in named:
        gw_lines.append(f'sigma_omega_min_ev   = {float(params["sigma_omega_min_ev"]):g}')
    elif "sigma_omega_max_ev" in named:
        gw_lines.append(f'sigma_omega_max_ev   = {float(params["sigma_omega_max_ev"]):g}')
    gw_lines.append(f'broadening           = {float(params.get("sigma_regularization_ev", 0.25)):g}')
    if "use_band_extrapolation" in named:
        gw_lines.append(f'band_extrapolation   = {"true" if params["use_band_extrapolation"] else "false"}')
    if "head_correction" in named:
        hc = str(params["head_correction"]).lower()
        gw_lines.append(f'head_correction      = "{("auto" if hc == "full" else hc)}"')
    if "occ_smearing_width_ry" in named and params.get("occ_smearing_width_ry"):
        gw_lines.append(f'smearing             = {float(params["occ_smearing_width_ry"]) * RY_TO_EV:.4f}')
    if "centroids_file" in named:
        gw_lines.append(f'interp_points_file   = "{params["centroids_file"]}"')
    if "centroids_file_current" in named and params.get("centroids_file_current"):
        gw_lines.append(f'interp_points_file_current = "{params["centroids_file_current"]}"')
    if "onebody_file" in named and params.get("onebody_file"):
        gw_lines.append(f'onebody_file         = "{params["onebody_file"]}"')
    if "bispinor" in named and params.get("bispinor"):
        gw_lines.append('relativity           = "4c"')
    if "screening_diagrams" in named and params.get("screening_diagrams") == "w_bse":
        gw_lines.append('screening            = "bse_ladder"')
    if "restart" in named:
        rmode = str(params.get("_restart_mode") or ("on" if params["restart"] else "off")).lower()
        if rmode in ("auto", "do_preprocessing"):
            gw_lines.append(f'restart              = "{rmode}"')
        else:
            gw_lines.append(f'restart              = {"true" if params["restart"] else "false"}')
    if "do_preprocessing" in named:
        gw_lines.append(f'do_preprocessing     = {"true" if params["do_preprocessing"] else "false"}')
    if "write_zeta_file" in named:
        gw_lines.append(f'write_zeta           = {"true" if params["write_zeta_file"] else "false"}')
    if "write_wfn_h5" in named:
        gw_lines.append(f'write_wfn            = {"true" if params["write_wfn_h5"] else "false"}')
    if "write_poles" in named:
        gw_lines.append(f'write_poles          = {"true" if params["write_poles"] else "false"}')
    if "write_qsgw_datasets" in named:
        gw_lines.append(f'write_qsgw_datasets  = {"true" if params["write_qsgw_datasets"] else "false"}')
    for ck in ("bare_coulomb_cutoff", "screened_coulomb_cutoff", "zeta_cutoff"):
        if ck in named and params.get(ck) is not None:
            gw_lines.append(f'{ck:<20} = {float(params[ck]):g}')

    # BSE keys
    if "number_val_bands_fine" in named:
        bse_lines.append(f'nval               = {int(params["number_val_bands_fine"])}')
    if "number_cond_bands_fine" in named:
        bse_lines.append(f'ncond              = {int(params["number_cond_bands_fine"])}')
    if "number_eigenvalues" in named:
        bse_lines.append(f'number_eigenvalues = {int(params["number_eigenvalues"])}')
    if "kgrid_fine" in named and params.get("kgrid_fine"):
        kg = [int(x) for x in str(params["kgrid_fine"]).replace(",", " ").split()]
        bse_lines.append(f'kgrid_fine         = {kg}')
    if "kgrid_fine_shift" in named and params.get("kgrid_fine_shift"):
        ks = [float(x) for x in str(params["kgrid_fine_shift"]).replace(",", " ").split()]
        bse_lines.append(f'kshift_fine        = {ks}')
    for ek in ("eqp_co_corrections", "eqp_corrections"):
        if ek in named and params.get(ek):
            bse_lines.append(f'eqp_corrections    = "{params[ek]}"')
            break
    if "energy_resolution" in named:
        bse_lines.append(f'energy_resolution  = {float(params["energy_resolution"]):g}')
    if "gaussian_broadening" in named and params.get("gaussian_broadening"):
        bse_lines.append('broadening_type    = "gaussian"')
    elif "lorentzian_broadening" in named and params.get("lorentzian_broadening"):
        bse_lines.append('broadening_type    = "lorentzian"')
    if "use_velocity" in named and params.get("use_velocity"):
        bse_lines.append("use_velocity       = true")
    elif "use_momentum" in named and params.get("use_momentum"):
        bse_lines.append("use_velocity       = false")
    if "dipole_file" in named and params.get("dipole_file"):
        bse_lines.append(f'dipole_file        = "{params["dipole_file"]}"')

    # K_POINTS -> [bands] kpath
    kp = params.get("kpoints_crystal_b")
    if kp and kp.get("segments"):
        segs = kp["segments"]
        seg_strs = []
        for s in segs:
            lbl = f', label = "{s["label"]}"' if s.get("label") else ""
            seg_strs.append(f'  {{ k = {s["k"]}, n = {s["n"]}{lbl} }},')
        bands_lines.append("kpath = { segments = [\n" + "\n".join(seg_strs) + "\n] }")

    # Remaining non-mapped explicit keys -> [expert]
    handled = {
        "sys_dim", "wfn_file", "qp_solver", "compute_mode",
        "number_bands", "number_bands_chi", "number_bands_sigma",
        "nval", "ncond", "number_bands_protected",
        "sigma_omega_min_ev", "sigma_omega_max_ev", "sigma_regularization_ev",
        "use_band_extrapolation", "head_correction", "occ_smearing_width_ry",
        "centroids_file", "centroids_file_current", "onebody_file",
        "bispinor", "screening_diagrams", "restart", "do_preprocessing",
        "write_zeta_file", "write_wfn_h5", "write_poles", "write_qsgw_datasets",
        "bare_coulomb_cutoff", "screened_coulomb_cutoff", "zeta_cutoff",
        "number_val_bands_fine", "number_cond_bands_fine", "number_eigenvalues",
        "kgrid_fine", "kgrid_fine_shift", "eqp_co_corrections", "eqp_corrections",
        "energy_resolution", "gaussian_broadening", "lorentzian_broadening",
        "use_velocity", "use_momentum", "dipole_file",
    }
    for k in sorted(named - handled):
        v = params[k]
        if isinstance(v, bool):
            expert_lines.append(f'{k} = {"true" if v else "false"}')
        elif isinstance(v, (int, float)):
            expert_lines.append(f"{k} = {v}")
        elif v is not None and str(v) != "":
            expert_lines.append(f'{k} = "{v}"')

    blocks = []
    if sys_lines:
        blocks.append("[system]\n" + "\n".join(sys_lines))
    if gw_lines:
        blocks.append("[gw]\n" + "\n".join(gw_lines))
    if bands_lines:
        blocks.append("[bands]\n" + "\n".join(bands_lines))
    if bse_lines:
        blocks.append("[bse]\n" + "\n".join(bse_lines))
    if expert_lines:
        blocks.append("[expert]\n" + "\n".join(expert_lines))
    return "\n\n".join(blocks) + "\n"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Convert a legacy [cohsex] .in deck to lorrax.in (TOML syntax)")
    ap.add_argument("input", help="Legacy [cohsex] input file")
    ap.add_argument("-o", "--output", default=None, help="Output lorrax.in path (default: stdout)")
    ns = ap.parse_args()
    out_text = migrate_ini_to_toml(ns.input)
    if ns.output:
        with open(ns.output, "w", encoding="utf-8") as fh:
            fh.write(out_text)
    else:
        print(out_text, end="")
