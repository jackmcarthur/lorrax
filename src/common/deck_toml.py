"""Unified ``lorrax.in`` / ``lorrax.toml`` input deck parser and BerkeleyGW-aligned schema mapper.

Layer 1 (pure stdlib — no numpy, jax, h5py, or runtime imports) so it stays
safe under login-node AST lints and isolated config tests.

One ``lorrax.in`` (or ``lorrax.toml``) file serves every LORRAX driver through
clear tables: ``[system]``, ``[gw]``, ``[bse]``, ``[bands]``, ``[interp_points]``,
``[nscf]``, ``[downfold]``, ``[epsmat]``, ``[qe2wfn]``, ``[bsemat]``, and
``[expert]``. Legacy ``[cohsex]`` / ``[nscf]`` / ``[downfold]`` / ``[epsmat]``
INI decks continue to parse unchanged.
"""
from __future__ import annotations

import math
import os
import re
import sys
import tomllib
from typing import Any, Iterator, Mapping, Sequence

RY_TO_EV = 13.605693122994

#: Calibrated approximate Sigma_xc error tolerance span (meV) matching ``centroid.count_rule``.
EQP_TOLERANCE_RANGE: tuple[float, float] = (1.0, 10.0)
DEFAULT_EQP_TOLERANCE: float = 5.0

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
    "system", "gw", "bse", "bands", "interp_points",
    "nscf", "downfold", "epsmat", "qe2wfn", "bsemat", "expert",
})

#: Top-level tables that never existed in legacy INI decks.
_TOML_EXCLUSIVE_TABLES = frozenset({
    "system", "interp_points", "centroids", "bse", "bands",
    "qe2wfn", "bsemat", "expert",
})

#: Retired top-level TOML tables mapped to their canonical 1.0 replacement.
_RETIRED_TABLES: dict[str, str] = {
    "centroids": "interp_points",
}

_KNOWN_OR_RETIRED_TABLES = ALLOWED_TABLES | frozenset(_RETIRED_TABLES)

#: Canonical keys accepted inside ``[gw]`` in TOML decks (used both for schema validation
#: and to distinguish bare legacy ``[gw]`` INI decks such as ``sys_dim = 3``).
_GW_TOML_KEYS = frozenset({
    "calculation", "frequency_dependence", "number_bands",
    "number_bands_chi", "number_bands_sigma",
    "nval", "ncond", "number_bands_protected",
    "sigma_omega_range",
    "broadening", "band_extrapolation", "band_tail", "w_band_tail", "sigma_band_tail",
    "band_tail_outside", "band_tail_moments", "band_tail_exact", "band_tail_indicators",
    "w_imaginary_samples", "w_samples_without_poles",
    "head_correction",
    "rpa_forces", "gw_density_file", "gw_density_state", "force_frequencies", "forces_only", "energy_pseudo_dir",
    "rpa_forces_outside",
    "level_shift", "nlcc", "smearing", "restart",
    "screening", "relativity", "bispinor_route",
    "sc",
    "interp_points_file", "interp_points_file_current",
    "eqp_tolerance",
    "onebody_file",
    "write_zeta", "write_wfn",
    "write_poles", "write_qsgw_datasets",
    "bare_coulomb_cutoff", "screened_coulomb_cutoff", "zeta_cutoff",
    "hubbard_input", "hubbard_occupations",
})

_RETIRED_SYSTEM_KEYS: dict[str, str] = {
    "sys_dim": 'use `coulomb_truncation = "none"` (3D), `"slab"` (2D), or `"box"` (0D) instead.',
}

_RETIRED_GW_KEYS: dict[str, str] = {
    "centroids_file": "use `interp_points_file` instead.",
    "centroids_file_current": "use `interp_points_file_current` instead.",
    "write_zeta_file": "use `write_zeta` instead.",
    "write_wfn_h5": "use `write_wfn` instead.",
    "sigma_omega_min_ev": "use `sigma_omega_range = [min_ev, max_ev]` instead.",
    "sigma_omega_max_ev": "use `sigma_omega_range = [min_ev, max_ev]` instead.",
    "qp_window_ev": (
        "use `sigma_omega_range = [min_ev, max_ev]` instead "
        '(for [expert] sigma_w_accuracy = "optical", set `sigma_w_qp_window_ev` in [expert]).'
    ),
    "do_preprocessing": 'use `restart = "do_preprocessing"` instead.',
    "p_tolerance": "use `eqp_tolerance` instead.",
}

_RETIRED_INTERP_POINTS_KEYS: dict[str, str] = {
    "n_centroids": "use `n_points` instead.",
    "tolerance": "use `eqp_tolerance` instead.",
    "p_tolerance": "use `eqp_tolerance` instead.",
}

_RETIRED_BSE_KEYS: dict[str, str] = {
    "number_val_bands": "use `nval` instead.",
    "number_cond_bands": "use `ncond` instead.",
    "exciton_q_shift": (
        "use `exciton_q = [Qx, Qy, Qz]` instead "
        "(or set raw 4-tuple `exciton_q_shift` in [expert])."
    ),
}

_RETIRED_BSEMAT_KEYS: dict[str, str] = {
    "number_val_bands": "use `nval` instead.",
    "number_cond_bands": "use `ncond` instead.",
}

_RETIRED_QE2WFN_KEYS: dict[str, str] = {
    "output": "use `out` instead.",
    "nbnd": "use `number_bands` instead.",
}

_RETIRED_DOWNFOLD_KEYS: dict[str, str] = {
    "tolerance_ev": "use `tolerance_mev` instead.",
    "n_centroids": "use `n_points` instead.",
}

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
        and all(k in _KNOWN_OR_RETIRED_TABLES for k in parsed)
    ):
        return False
    # A bare [gw] file without TOML-exclusive tables/value syntax whose keys
    # include legacy INI-only names (e.g. sys_dim = 3) stays on the INI path.
    if set(parsed) == {"gw"}:
        gw_keys = set(parsed["gw"])
        if gw_keys and not (gw_keys <= (_GW_TOML_KEYS | frozenset(_RETIRED_GW_KEYS))):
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


def _check_retired_tables(raw: Mapping[str, Any], path: str) -> None:
    for old_tbl, new_tbl in _RETIRED_TABLES.items():
        if old_tbl in raw:
            raise ValueError(
                f"GATE toml_retired_table: table [{old_tbl}] was renamed to [{new_tbl}] "
                f"(in {path}); replace `[{old_tbl}]` with `[{new_tbl}]`."
            )


def _check_retired_keys(
    tbl: Mapping[str, Any],
    retired: Mapping[str, str],
    section: str,
    path: str,
) -> None:
    for old_key, guidance in retired.items():
        if old_key in tbl:
            raise ValueError(
                f"GATE toml_retired_alias: [{section}] {old_key} in {path} was removed; "
                f"{guidance}"
            )


def load_toml_deck(path: str) -> dict[str, Any]:
    """Read and validate top-level structure of a ``lorrax.in`` / ``lorrax.toml`` file."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    bad_top = [k for k, v in raw.items() if not isinstance(v, dict)]
    if bad_top:
        raise ValueError(
            f"GATE toml_top_level_key: {path} has top-level key(s) {bad_top} outside any table. "
            f"Place keys inside one of {sorted(ALLOWED_TABLES)}."
        )
    _check_retired_tables(raw, path)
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
    out: list[float] = []
    for p in parts:
        if isinstance(p, bool):
            raise ValueError(f"GATE toml_invalid_value: {key} expects 3 finite numbers, got {val!r}")
        fv = float(p)
        if not math.isfinite(fv):
            raise ValueError(f"GATE toml_invalid_value: {key} expects 3 finite numbers, got {val!r}")
        out.append(fv)
    return (out[0], out[1], out[2])


def _exciton_q_to_shift(
    val: Any,
    key: str,
    *,
    kgrid: tuple[int, int, int] | None = None,
    has_wfnq: bool = False,
) -> list[float]:
    """Convert physical exciton momentum ``[Qx, Qy, Qz]`` (crystal) to BGW ``[Qflag, -Qx, -Qy, -Qz]``.

    BerkeleyGW ``kernel.x`` stores ``exciton_Q_shift = -Q`` (hole at ``k - Q``,
    electron at ``k``), and ``bse.bsemat_cli`` negates it back to ``exciton_Q``.
    ``Qflag`` is ``1`` at ``Q = 0``, ``0`` for off-grid ``Q`` (or when ``wfnq_co``
    is provided), and ``2`` for on-grid finite ``Q``.
    """
    qx, qy, qz = _as_float_triplet(val, key)
    if all(abs(q) < 1e-12 for q in (qx, qy, qz)):
        return [1.0, 0.0, 0.0, 0.0]
    sx, sy, sz = (-qx + 0.0), (-qy + 0.0), (-qz + 0.0)
    if has_wfnq:
        qflag = 0.0
    elif kgrid is not None:
        on_grid = all(
            abs(q * g - round(q * g)) < 1e-6 for q, g in zip((qx, qy, qz), kgrid)
        )
        qflag = 2.0 if on_grid else 0.0
    else:
        qflag = 2.0
    return [qflag, sx, sy, sz]


def _as_positive_int(val: Any, key: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"GATE toml_invalid_value: {key} expects a positive integer, got {val!r}"
        )
    if val < 1:
        raise ValueError(
            f"GATE toml_invalid_value: {key} must be >= 1, got {val!r}"
        )
    return int(val)


def parse_toml_path(
    spec: Any,
    key: str,
    *,
    default_n_per_segment: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Convert a ``kpath`` / ``qpath`` TOML spec into ``kpoints_crystal_b`` dict.

    Accepted forms:
      1. Compact label list: ``["G", "M", "K", "G"]`` (unambiguous labels only;
         default 30 points/segment or sibling ``kpath_points`` / ``qpath_points``)
      2. Compact coordinate(+label) list:
         ``[[0.5, 0.5, 0.5, "L"], [0, 0, 0, "G"], [0.5, 0, 0.5, "X"]]``
         where each vertex is ``[kx, ky, kz]``, ``[kx, ky, kz, "Label"]``,
         ``[kx, ky, kz, n_pts]``, or ``[kx, ky, kz, "Label", n_pts]`` (labels
         and coordinate vertices may also be mixed in one list)
      3. ``{ segments = [{ k = [0,0,0], n = 40, label = "G" }, ...] }``
      4. ``{ coords = [[0,0,0], ...], labels = ["G", ...], n_per_segment = 16 }``
         (or ``counts = [40, 15, 50, 1]``)
      5. ``{ points = ["G", "M", "K", "G"], n_per_segment = 16 }``
    """
    if isinstance(spec, (list, tuple)):
        if len(spec) < 2:
            raise ValueError(f"{key} needs at least 2 path corners")
        n_default = int(default_n_per_segment) if default_n_per_segment is not None else 30
        segs: list[dict[str, Any]] = []
        last_idx = len(spec) - 1
        for i, item in enumerate(spec):
            is_last = i == last_idx
            if isinstance(item, str):
                lbl = item.strip()
                coord = _HEX_POINTS.get(lbl.upper()) or _HEX_POINTS.get(lbl)
                if coord is None:
                    raise ValueError(
                        f"{key}[{i}]: high-symmetry label {lbl!r} depends on Bravais lattice "
                        f"(unambiguous labels: G/Gamma/Γ, M, K, A, H, L); pass explicit inline "
                        f'coordinates, e.g. [[0.5, 0.0, 0.5, "{lbl}"], [0, 0, 0, "G"]].'
                    )
                segs.append({"k": list(coord), "n": 1 if is_last else n_default, "label": lbl})
            elif isinstance(item, (list, tuple)):
                if len(item) not in (3, 4, 5):
                    raise ValueError(
                        f"{key}[{i}]: compact vertex must be [kx, ky, kz], "
                        f'[kx, ky, kz, "Label"], or [kx, ky, kz, "Label", n_pts], got {item!r}'
                    )
                coords_raw = item[:3]
                if not all(
                    not isinstance(c, bool)
                    and isinstance(c, (int, float))
                    and math.isfinite(float(c))
                    for c in coords_raw
                ):
                    raise ValueError(
                        f"{key}[{i}]: first 3 entries must be finite numbers [kx, ky, kz], got {item!r}"
                    )
                k = [float(coords_raw[0]), float(coords_raw[1]), float(coords_raw[2])]
                lbl_val: str | None = None
                n_val = 1 if is_last else n_default
                if len(item) == 4:
                    extra = item[3]
                    if isinstance(extra, str):
                        s_lbl = extra.strip()
                        lbl_val = s_lbl if s_lbl else None
                    elif not isinstance(extra, bool) and isinstance(extra, int):
                        n_val = _as_positive_int(extra, f"{key}[{i}][3]")
                    else:
                        raise ValueError(
                            f"{key}[{i}]: 4th entry must be a label string or integer n_pts, got {extra!r}"
                        )
                elif len(item) == 5:
                    if not isinstance(item[3], str):
                        raise ValueError(
                            f"{key}[{i}]: 4th entry must be a label string, got {item[3]!r}"
                        )
                    s_lbl = item[3].strip()
                    lbl_val = s_lbl if s_lbl else None
                    n_val = _as_positive_int(item[4], f"{key}[{i}][4]")
                segs.append({"k": k, "n": n_val, "label": lbl_val})
            else:
                raise ValueError(
                    f"{key}[{i}]: expected a high-symmetry label string or compact coordinate list "
                    f'[kx, ky, kz, ...], got {item!r}'
                )
        return {"segments": segs}

    if not isinstance(spec, dict):
        raise ValueError(
            f"{key} must be a compact list (e.g. [\"G\", \"M\", \"K\", \"G\"] or "
            f'[[0.5, 0.5, 0.5, "L"], [0, 0, 0, "G"]]) or a TOML table '
            f"({{ coords = [...], labels = [...], n_per_segment = 16 }})"
        )
    table_default = int(default_n_per_segment) if default_n_per_segment is not None else 16
    if "segments" in spec:
        segs = []
        raw_segs = spec["segments"]
        if not isinstance(raw_segs, list) or len(raw_segs) < 2:
            raise ValueError(f"{key}.segments must list at least 2 k-point corners")
        for i, row in enumerate(raw_segs):
            if not isinstance(row, dict) or "k" not in row:
                raise ValueError(f"{key}.segments[{i}] must be a table with `k = [kx, ky, kz]`")
            k = _as_float_triplet(row["k"], f"{key}.segments[{i}].k")
            n = int(row.get("n", 1 if i == len(raw_segs) - 1 else table_default))
            lbl = row.get("label")
            segs.append({"k": list(k), "n": n, "label": str(lbl) if lbl is not None else None})
        return {"segments": segs}

    n_default = int(spec.get("n_per_segment", table_default))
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
                    f"pass explicit `coords = [[kx, ky, kz], ...]` with `labels = [...]` "
                    f'or compact inline vertices [[0.5, 0.0, 0.5, "{lbl}"], [0, 0, 0, "G"]].'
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


def _discover_auto_eqp(
    deck_dir: str, *, is_qsgw: bool, collective: bool = True,
) -> tuple[str | None, str]:
    """Return ``(filename_or_None, kind)`` where kind is ``'rotations' | 'eqp' | 'dft'``."""
    def _scan():
        if is_qsgw:
            for rot_cand in ("sigma_mnk.h5", "qp_wfn_rotations.h5"):
                if os.path.isfile(os.path.join(deck_dir, rot_cand)):
                    return [rot_cand, "rotations"]
        for cand in ("eqp1.dat", "eqp_co.dat", "eqp.dat"):
            if os.path.isfile(os.path.join(deck_dir, cand)):
                return [cand, "eqp"]
        return [None, "dft"]

    if collective:
        found, kind = _rank0_fs_read(deck_dir, stage="deck_toml.discover_eqp", read=_scan)
    else:
        found, kind = _scan()
    return found, kind


#: Public LORRAX 1.0 alias for :func:`_discover_auto_eqp`.
discover_auto_eqp = _discover_auto_eqp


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


def _validate_eqp_tolerance(val: Any, src: str) -> float:
    """Validate ``eqp_tolerance`` (meV) against the calibrated count-rule range (pure stdlib)."""
    lo, hi = EQP_TOLERANCE_RANGE
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"GATE toml_invalid_value: {src} must be a number in meV inside the "
            f"calibrated count-rule validity range {lo:g} to {hi:g} meV "
            f"(default {DEFAULT_EQP_TOLERANCE:g}), got {val!r}."
        )
    fval = float(val)
    if not (math.isfinite(fval) and lo <= fval <= hi):
        raise ValueError(
            f"GATE toml_invalid_value: {src} = {fval:g} meV is outside the calibrated "
            f"count-rule validity range {lo:g} to {hi:g} meV (default {DEFAULT_EQP_TOLERANCE:g}). "
            "eqp_tolerance sets the approximate error target (in meV) in Sigma_xc(m,n,k) for ISDF interpolation points."
        )
    return fval


def _check_allowed_keys(
    tbl: dict[str, Any], allowed: set[str] | frozenset[str], section: str, path: str,
) -> None:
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
    _check_retired_tables(raw, path)
    exp_tbl = raw.get("expert", {})
    exp_lower = {str(k).lower() for k in exp_tbl}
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
    _check_retired_keys(sys_tbl, _RETIRED_SYSTEM_KEYS, "system", path)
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
    _check_retired_keys(gw_tbl, _RETIRED_GW_KEYS, "gw", path)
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

    if "broadening" in gw_tbl:
        _set_unique(flat, "sigma_regularization_ev", float(gw_tbl["broadening"]), "[gw] broadening", origins)
    if "band_extrapolation" in gw_tbl:
        _set_unique(flat, "use_band_extrapolation", bool(gw_tbl["band_extrapolation"]), "[gw] band_extrapolation", origins)
    if "gw_density_file" in gw_tbl:
        raw_df = gw_tbl["gw_density_file"]
        if isinstance(raw_df, str):
            val_df = raw_df
        elif isinstance(raw_df, (list, tuple)):
            if not raw_df:
                raise ValueError(
                    f"GATE toml_invalid_value: [gw] gw_density_file = {raw_df!r}; "
                    "want a path string or a non-empty list of non-empty path strings."
                )
            parts_df: list[str] = []
            for item in raw_df:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"GATE toml_invalid_value: [gw] gw_density_file = {raw_df!r}; "
                        "want a path string or a list of non-empty path strings."
                    )
                parts_df.append(item.strip())
            val_df = ", ".join(parts_df)
        else:
            raise ValueError(
                f"GATE toml_invalid_value: [gw] gw_density_file = {raw_df!r}; "
                "want a path string or a list of path strings."
            )
        _set_unique(flat, "gw_density_file", val_df, "[gw] gw_density_file", origins)
    if "gw_density_state" in gw_tbl:
        raw_ds = gw_tbl["gw_density_state"]
        if isinstance(raw_ds, bool):
            raise ValueError(
                f"GATE toml_invalid_value: [gw] gw_density_state = {raw_ds!r}; "
                "want an integer >= 1, a range string like '1-3', or a list of integers."
            )
        if isinstance(raw_ds, int):
            val_ds: Any = int(raw_ds)
        elif isinstance(raw_ds, str):
            val_ds = raw_ds.strip()
        elif isinstance(raw_ds, (list, tuple)):
            if not raw_ds or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_ds):
                raise ValueError(
                    f"GATE toml_invalid_value: [gw] gw_density_state = {raw_ds!r}; "
                    "want a non-empty list of integers >= 1."
                )
            val_ds = ", ".join(str(int(x)) for x in raw_ds)
        else:
            raise ValueError(
                f"GATE toml_invalid_value: [gw] gw_density_state = {raw_ds!r}; "
                "want an integer >= 1, a range string like '1-3', or a list of integers."
            )
        _set_unique(flat, "gw_density_state", val_ds, "[gw] gw_density_state", origins)
    if "band_tail_moments" in gw_tbl:
        raw_btm = gw_tbl["band_tail_moments"]
        if isinstance(raw_btm, bool) or not isinstance(raw_btm, int):
            raise ValueError(
                f"GATE toml_invalid_value: [gw] band_tail_moments = {raw_btm!r}; "
                "want an integer (4 or 5)."
            )
        _set_unique(flat, "band_tail_moments", int(raw_btm), "[gw] band_tail_moments", origins)
    for name, kind in (("force_frequencies", int), ("energy_pseudo_dir", str), ("level_shift", str)):
        if name in gw_tbl:
            _set_unique(flat, name, kind(gw_tbl[name]), f"[gw] {name}", origins)
    for bk in ("band_tail", "w_band_tail", "sigma_band_tail", "band_tail_outside", "band_tail_exact",
               "band_tail_indicators", "w_imaginary_samples", "w_samples_without_poles",
               "rpa_forces", "forces_only", "rpa_forces_outside", "nlcc"):
        if bk in gw_tbl:
            if not isinstance(gw_tbl[bk], bool):
                raise ValueError(
                    f"GATE toml_invalid_value: [gw] {bk} = {gw_tbl[bk]!r}; want true or false."
                )
            _set_unique(flat, bk, bool(gw_tbl[bk]), f"[gw] {bk}", origins)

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
             "initial_qp_rotations_file", "initial_qp_wfn_file", "head_update"},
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
        if "initial_qp_wfn_file" in sc:
            _set_unique(flat, "sc_initial_qp_wfn_file", str(sc["initial_qp_wfn_file"]), "[gw.sc]", origins)
        if "head_update" in sc:
            hu = str(sc["head_update"]).strip().lower()
            _set_unique(flat, "sc_head_update", "parallel_transport" if hu == "berry" else hu, "[gw.sc] head_update", origins)

    for fk in ("onebody_file", "hubbard_input", "hubbard_occupations"):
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
    for bk in ("write_poles", "write_qsgw_datasets"):
        if bk in gw_tbl:
            _set_unique(flat, bk, bool(gw_tbl[bk]), f"[gw] {bk}", origins)
    if "write_zeta" in gw_tbl:
        _set_unique(flat, "write_zeta_file", bool(gw_tbl["write_zeta"]), "[gw] write_zeta", origins)
    if "write_wfn" in gw_tbl:
        _set_unique(flat, "write_wfn_h5", bool(gw_tbl["write_wfn"]), "[gw] write_wfn", origins)

    gw_ptol: float | None = None
    if "eqp_tolerance" in gw_tbl:
        gw_ptol = _validate_eqp_tolerance(gw_tbl["eqp_tolerance"], "[gw] eqp_tolerance")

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

    # ---- [interp_points] ----------------------------------------------------
    c_tbl = raw.get("interp_points", {})
    _check_retired_keys(c_tbl, _RETIRED_INTERP_POINTS_KEYS, "interp_points", path)
    _check_allowed_keys(
        c_tbl,
        {"n_points", "eqp_tolerance", "refine", "density_mode", "seed", "fit_window"},
        "interp_points", path,
    )
    if "n_points" in c_tbl:
        raw_nc = c_tbl["n_points"]
        if isinstance(raw_nc, bool):
            raise ValueError(
                f"GATE toml_invalid_value: [interp_points] n_points = {raw_nc!r}; "
                "want 'auto' or a positive integer."
            )
        if isinstance(raw_nc, str):
            if raw_nc.strip().lower() != "auto":
                raise ValueError(
                    f"GATE toml_invalid_value: [interp_points] n_points = {raw_nc!r}; "
                    "want 'auto' or a positive integer."
                )
        elif isinstance(raw_nc, int):
            if raw_nc <= 0:
                raise ValueError(
                    f"GATE toml_invalid_value: [interp_points] n_points = {raw_nc!r}; "
                    "want 'auto' or a positive integer."
                )
        else:
            raise ValueError(
                f"GATE toml_invalid_value: [interp_points] n_points = {raw_nc!r}; "
                "want 'auto' or a positive integer."
            )
    if "refine" in c_tbl:
        raw_ref = c_tbl["refine"]
        if not isinstance(raw_ref, str) or raw_ref.strip().lower() not in ("auto", "coulomb", "none"):
            raise ValueError(
                f"GATE toml_invalid_value: [interp_points] refine = {raw_ref!r}; "
                "want 'auto', 'coulomb', or 'none'."
            )
    if "density_mode" in c_tbl:
        raw_dm = c_tbl["density_mode"]
        if not isinstance(raw_dm, str) or raw_dm.strip().lower() not in ("auto", "scalar", "current"):
            raise ValueError(
                f"GATE toml_invalid_value: [interp_points] density_mode = {raw_dm!r}; "
                "want 'auto', 'scalar', or 'current'."
            )
    ip_ptol: float | None = None
    if "eqp_tolerance" in c_tbl:
        ip_ptol = _validate_eqp_tolerance(c_tbl["eqp_tolerance"], "[interp_points] eqp_tolerance")
    if gw_ptol is not None and ip_ptol is not None:
        if abs(gw_ptol - ip_ptol) > 1e-9 * max(abs(gw_ptol), abs(ip_ptol)):
            raise ValueError(
                f"GATE toml_duplicate_key: `eqp_tolerance` set both by [gw] eqp_tolerance ({gw_ptol:g}) "
                f"and by [interp_points] eqp_tolerance ({ip_ptol:g}). Keep one."
            )
    resolved_ptol = ip_ptol if ip_ptol is not None else gw_ptol
    tc_norm = dict(c_tbl)
    if "n_points" in tc_norm:
        tc_norm["n_centroids"] = tc_norm["n_points"]
    if resolved_ptol is not None:
        tc_norm["eqp_tolerance"] = resolved_ptol
        tc_norm["tolerance"] = resolved_ptol
    meta["toml_centroids"] = tc_norm

    # ---- [bands] ------------------------------------------------------------
    bd_tbl = raw.get("bands", {})
    _check_allowed_keys(
        bd_tbl,
        {"kpath", "kpath_points", "kgrid_fine", "kshift_fine", "eqp_corrections", "number_bands", "color"},
        "bands", path,
    )
    meta["toml_bands"] = dict(bd_tbl)
    if "bands" in raw and "eqp_corrections" not in meta["toml_bands"]:
        meta["toml_bands"]["eqp_corrections"] = "auto"
    kpath_pts = (
        _as_positive_int(bd_tbl["kpath_points"], "[bands] kpath_points")
        if "kpath_points" in bd_tbl
        else None
    )
    if "kpath" in bd_tbl:
        meta["kpoints_crystal_b"] = parse_toml_path(
            bd_tbl["kpath"], "[bands] kpath", default_n_per_segment=kpath_pts
        )
    bse_tbl = raw.get("bse", {})
    if "kgrid_fine" in bd_tbl and "kgrid_fine" not in bse_tbl:
        _set_unique(flat, "kgrid_fine", _format_seq(bd_tbl["kgrid_fine"], "[bands] kgrid_fine", length=3, cast=int), "[bands] kgrid_fine", origins)
        _set_unique(flat, "get_centroids_fi", True, "[bands] kgrid_fine", origins)
    if "kshift_fine" in bd_tbl and "kshift_fine" not in bse_tbl:
        _set_unique(flat, "kgrid_fine_shift", _format_seq(bd_tbl["kshift_fine"], "[bands] kshift_fine", length=3, cast=float), "[bands] kshift_fine", origins)

    # ---- [bse] --------------------------------------------------------------
    _check_retired_keys(bse_tbl, _RETIRED_BSE_KEYS, "bse", path)
    _check_allowed_keys(
        bse_tbl,
        {
            "nval", "ncond",
            "number_cond_bands_coarse", "number_eigenvalues",
            "kgrid_fine", "kshift_fine", "qgrid", "full_bse",
            "eqp_corrections", "energy_resolution", "broadening_type",
            "omega_range_ev", "write_eigenvectors", "exciton_weights", "spin_channel",
            "polarization", "use_velocity", "dipoles", "dipole_file",
            "qpath", "qpath_points", "haydock", "number_iterations",
            "exciton_q", "extended_kernel",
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
    elif "bse" in raw and not (exp_lower & {"eqp_corrections", "eqp_co_corrections", "qp_rotations_file"}):
        # Default eqp_corrections = "auto" when [bse] omits eqp_corrections
        found, kind = _discover_auto_eqp(deck_dir, is_qsgw=is_qsgw)
        if kind == "rotations" and found:
            flat["qp_rotations_file"] = found
            origins["qp_rotations_file"] = "auto-discovered"
        elif kind == "eqp" and found:
            target_k = "eqp_co_corrections" if has_fine else "eqp_corrections"
            flat[target_k] = found
            origins[target_k] = "auto-discovered"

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
        if isinstance(orng, str) and orng.strip().lower() == "auto":
            pass
        elif isinstance(orng, (list, tuple)) and len(orng) in (2, 3):
            _set_unique(flat, "omega_min_ev", float(orng[0]), "[bse] omega_range_ev", origins)
            _set_unique(flat, "omega_max_ev", float(orng[1]), "[bse] omega_range_ev", origins)
            if len(orng) == 3:
                _set_unique(flat, "delta_frequency", float(orng[2]), "[bse] omega_range_ev", origins)
        else:
            raise ValueError(
                '[bse] omega_range_ev expects [min_ev, max_ev], [min_ev, max_ev, step_ev], or "auto"'
            )

    if "write_eigenvectors" in bse_tbl:
        we = bse_tbl["write_eigenvectors"]
        if isinstance(we, bool):
            we_n = (int(flat["number_eigenvalues"]) if "number_eigenvalues" in flat else -1) if we else 0
        else:
            we_n = int(we)
        _set_unique(flat, "write_eigenvectors", we_n, "[bse] write_eigenvectors", origins)

    if "exciton_weights" in bse_tbl:
        w = bse_tbl["exciton_weights"]
        w = w if isinstance(w, (list, tuple)) else [w]
        _set_unique(flat, "exciton_weights", _format_seq(w, "[bse] exciton_weights", length=len(w), cast=float),
                    "[bse] exciton_weights", origins)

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
    dip_disabled = False
    if "dipoles" in bse_tbl:
        dip_val = bse_tbl["dipoles"]
        if isinstance(dip_val, bool):
            dip_disabled = not dip_val
        elif isinstance(dip_val, str):
            ds = dip_val.strip()
            dl = ds.lower()
            if not ds:
                raise ValueError(
                    "GATE toml_invalid_value: [bse] dipoles cannot be empty; "
                    "want true, false, 'auto', or a dipole file path."
                )
            if dl in ("false", "none", "off"):
                dip_disabled = True
            elif dl in ("true", "auto"):
                dip_disabled = False
            else:
                _set_unique(flat, "dipole_file", ds, "[bse] dipoles", origins)
        else:
            raise ValueError(
                f"GATE toml_invalid_value: [bse] dipoles expects true, false, 'auto', "
                f"or a dipole file path, got {dip_val!r}."
            )
    if "dipole_file" in bse_tbl:
        if dip_disabled:
            raise ValueError(
                "GATE toml_duplicate_key: [bse] sets both `dipoles = false` and `dipole_file`; keep one."
            )
        _set_unique(flat, "dipole_file", str(bse_tbl["dipole_file"]), "[bse] dipole_file", origins)
    elif bse_tbl and not dip_disabled and "dipole_file" not in flat and "dipole_file" not in exp_lower:
        def _scan_dipole():
            for dip_cand in ("onebody.h5", "dipole.h5"):
                if os.path.isfile(os.path.join(deck_dir, dip_cand)):
                    return dip_cand
            return None

        dip_found = _rank0_fs_read(deck_dir, stage="deck_toml.discover_dipole", read=_scan_dipole)
        if dip_found is not None:
            flat["dipole_file"] = dip_found
            origins["dipole_file"] = "auto-discovered"

    qpath_pts = (
        _as_positive_int(bse_tbl["qpath_points"], "[bse] qpath_points")
        if "qpath_points" in bse_tbl
        else None
    )
    if "qpath" in bse_tbl:
        qp = parse_toml_path(bse_tbl["qpath"], "[bse] qpath", default_n_per_segment=qpath_pts)
        meta["bse_qpath"] = qp
        if meta["kpoints_crystal_b"] is None:
            meta["kpoints_crystal_b"] = qp
    if "haydock" in bse_tbl:
        _set_unique(flat, "haydock", bool(bse_tbl["haydock"]), "[bse] haydock", origins)
    if "number_iterations" in bse_tbl:
        _set_unique(flat, "number_iterations", int(bse_tbl["number_iterations"]), "[bse] number_iterations", origins)
    if "exciton_q" in bse_tbl:
        has_wfnq = bool(raw.get("bsemat", {}).get("wfnq_co"))
        qshift = _exciton_q_to_shift(
            bse_tbl["exciton_q"], "[bse] exciton_q",
            kgrid=meta["expected_kgrid"], has_wfnq=has_wfnq,
        )
        qshift_str = f"{int(qshift[0])} {qshift[1]} {qshift[2]} {qshift[3]}"
        _set_unique(flat, "exciton_q_shift", qshift_str, "[bse] exciton_q", origins)
    if "extended_kernel" in bse_tbl:
        _set_unique(flat, "extended_kernel", bool(bse_tbl["extended_kernel"]), "[bse] extended_kernel", origins)

    # ---- [expert] pass-through ----------------------------------------------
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
    """Read ``[downfold]`` (+ inherited ``[bse] nval/ncond`` and ``parent_input_file``) from ``lorrax.in``."""
    raw = load_toml_deck(path)
    if "downfold" not in raw:
        raise ValueError(f"GATE downfold_missing_table: {path} has no [downfold] table.")
    df = dict(raw["downfold"])
    _check_retired_keys(df, _RETIRED_DOWNFOLD_KEYS, "downfold", path)
    bse = raw.get("bse", {})
    _check_retired_keys(bse, _RETIRED_BSE_KEYS, "bse", path)
    sys_tbl = raw.get("system", {})
    if "nval" in df and "bse_val_bands" not in df:
        df["bse_val_bands"] = df.pop("nval")
    if "ncond" in df and "bse_cond_bands" not in df:
        df["bse_cond_bands"] = df.pop("ncond")
    if "bse_val_bands" not in df and "nval" in bse:
        df["bse_val_bands"] = bse["nval"]
    if "bse_cond_bands" not in df and "ncond" in bse:
        df["bse_cond_bands"] = bse["ncond"]
    if "n_points" in df and "mu_small" not in df:
        df["mu_small"] = df.pop("n_points")
    if "tolerance_mev" in df and "downfold_tolerance_mev" not in df:
        df["downfold_tolerance_mev"] = df.pop("tolerance_mev")
    if "verbose" not in df and "verbose" in sys_tbl:
        df["verbose"] = bool(sys_tbl["verbose"])
    if "parent_input_file" not in df and ("gw" in raw or "system" in raw):
        df["parent_input_file"] = os.path.basename(path)
    if "source_restart" not in df:
        df["source_restart"] = "."
    if "output_restart" not in df:
        df["output_restart"] = "downfold"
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
    """Read ``[qe2wfn]`` (+ inherited ``[system] wfn_file/kgrid/kshift``) from ``lorrax.in``."""
    raw = load_toml_deck(path)
    if "qe2wfn" not in raw:
        raise ValueError(f"GATE qe2wfn_missing_table: {path} has no [qe2wfn] table.")
    qt = dict(raw["qe2wfn"])
    _check_retired_keys(qt, _RETIRED_QE2WFN_KEYS, "qe2wfn", path)
    _check_allowed_keys(
        qt,
        {
            "save_dir", "out", "kgrid", "kshift", "number_bands",
            "real_or_complex", "symm_type", "workers", "chunk_mb", "verify_norm",
            "copy_schema", "log_file", "quiet", "backend",
        },
        "qe2wfn", path,
    )
    deck_dir = os.path.dirname(os.path.abspath(path))
    sys_tbl = raw.get("system", {})
    if "number_bands" in qt:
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
    _check_retired_keys(bm, _RETIRED_BSEMAT_KEYS, "bsemat", path)
    _check_allowed_keys(
        bm,
        {
            "wfn_co", "bgw_eps", "gauge", "q0_body", "q0_vector", "mu_small",
            "downfold_rcond", "wfnq_co", "output", "out", "summary",
            "nval", "ncond",
            "extended_kernel", "exciton_q", "exciton_q_shift",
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
    if "nval" in bm and bm["nval"] is not None:
        out["n_val"] = int(bm["nval"])
    if "ncond" in bm and bm["ncond"] is not None:
        out["n_cond"] = int(bm["ncond"])
    if "extended_kernel" in bm:
        out["extended_kernel"] = bool(bm["extended_kernel"])
    if "exciton_q" in bm and bm["exciton_q"] is not None and "exciton_q_shift" in bm and bm["exciton_q_shift"] is not None:
        raise ValueError(
            f"GATE toml_duplicate_key: [bsemat] in {path} sets both `exciton_q` and `exciton_q_shift`; keep one."
        )
    if "exciton_q" in bm and bm["exciton_q"] is not None:
        sys_tbl = raw.get("system", {})
        kg = _as_int_triplet(sys_tbl["kgrid"], "[system] kgrid") if "kgrid" in sys_tbl else None
        out["exciton_q_shift"] = _exciton_q_to_shift(
            bm["exciton_q"], "[bsemat] exciton_q",
            kgrid=kg, has_wfnq=bool(out.get("wfnq_co")),
        )
    elif "exciton_q_shift" in bm and bm["exciton_q_shift"] is not None:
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
        return f"{val:.12g}"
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
    for gk in ("interp_points_file_current", "onebody_file",
               "hubbard_input", "hubbard_occupations"):
        if gk in gw_tbl and gw_tbl[gk]:
            gw_tbl[gk] = _resolve_deck_rel(parent_dir, gw_tbl[gk])
    if "head_correction" in gw_tbl and isinstance(gw_tbl["head_correction"], str):
        hc_v = gw_tbl["head_correction"].strip()
        if hc_v.lower().endswith(".h5") or "/" in hc_v:
            gw_tbl["head_correction"] = _resolve_deck_rel(parent_dir, hc_v)
    if isinstance(gw_tbl.get("sc"), dict) and (
        gw_tbl["sc"].get("initial_qp_rotations_file")
        or gw_tbl["sc"].get("initial_qp_wfn_file")
    ):
        sc_copy = dict(gw_tbl["sc"])
        for _sk in ("initial_qp_rotations_file", "initial_qp_wfn_file"):
            if sc_copy.get(_sk):
                sc_copy[_sk] = _resolve_deck_rel(parent_dir, sc_copy[_sk])
        gw_tbl["sc"] = sc_copy
    if "onebody_file" not in gw_tbl and present.get("onebody.h5", False):
        gw_tbl["onebody_file"] = os.path.abspath(os.path.join(parent_dir, "onebody.h5"))
    elif "kin_ion_file" not in exp_tbl and present.get("kin_ion.h5", False):
        exp_tbl["kin_ion_file"] = os.path.abspath(os.path.join(parent_dir, "kin_ion.h5"))

    dip_opt = bse_tbl.get("dipoles")
    dip_off = (dip_opt is False) or (
        isinstance(dip_opt, str) and dip_opt.strip().lower() in ("false", "none", "off")
    )
    if "dipole_file" in bse_tbl and bse_tbl["dipole_file"]:
        bse_tbl["dipole_file"] = _resolve_deck_rel(parent_dir, bse_tbl["dipole_file"])
    elif isinstance(dip_opt, str) and dip_opt.strip() and dip_opt.strip().lower() not in ("true", "auto", "false", "none", "off"):
        bse_tbl["dipoles"] = _resolve_deck_rel(parent_dir, dip_opt)
    elif not dip_off:
        if present.get("onebody.h5", False):
            target_p = os.path.abspath(os.path.join(parent_dir, "onebody.h5"))
            bse_tbl["dipole_file" if "dipole_file" in bse_tbl else "dipoles"] = target_p
        elif present.get("dipole.h5", False):
            target_p = os.path.abspath(os.path.join(parent_dir, "dipole.h5"))
            bse_tbl["dipole_file" if "dipole_file" in bse_tbl else "dipoles"] = target_p

    exp_lower = {str(k).lower() for k in exp_tbl}
    if "eqp_corrections" in bse_tbl:
        eqp_v = bse_tbl["eqp_corrections"]
        if isinstance(eqp_v, str) and eqp_v.strip().lower() not in ("auto", "none", "off", "dft", "false"):
            bse_tbl["eqp_corrections"] = _resolve_deck_rel(parent_dir, eqp_v)
        elif eqp_v is True or (isinstance(eqp_v, str) and eqp_v.strip().lower() == "auto"):
            is_qsgw = str(gw_tbl.get("calculation", "")).strip().lower() in ("qsgw", "self_consistent")
            found, _ = _discover_auto_eqp(parent_dir, is_qsgw=is_qsgw, collective=False)
            if found:
                bse_tbl["eqp_corrections"] = os.path.abspath(os.path.join(parent_dir, found))
    elif not (exp_lower & {"eqp_corrections", "eqp_co_corrections", "qp_rotations_file"}):
        is_qsgw = str(gw_tbl.get("calculation", "")).strip().lower() in ("qsgw", "self_consistent")
        found, _ = _discover_auto_eqp(parent_dir, is_qsgw=is_qsgw, collective=False)
        if found:
            bse_tbl["eqp_corrections"] = os.path.abspath(os.path.join(parent_dir, found))

    has_kgrid_fine = bool(bse_tbl.get("kgrid_fine"))
    if window is not None and n_occ is not None and window.symmetric:
        nv = int(n_occ) - int(window.left[0])
        nc = int(window.left[1]) - int(n_occ)
        if nv > 0 and nc > 0:
            bse_tbl.pop("number_val_bands", None)
            bse_tbl.pop("number_cond_bands", None)
            bse_tbl["nval"] = nv
            bse_tbl["ncond"] = nc
            # When kgrid_fine is set, number_cond_bands_coarse sets the H-transform
            # protecting conduction window (read from WFN.h5 + eqp1.dat, NOT from
            # downfolded V/W); clamping it down to nc would strip all guard bands
            # and trip the f-transform shoulder gate!
            if "number_cond_bands_coarse" in bse_tbl:
                if has_kgrid_fine:
                    bse_tbl["number_cond_bands_coarse"] = max(int(bse_tbl["number_cond_bands_coarse"]), nc)
                else:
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
                if has_kgrid_fine:
                    exp_tbl["number_cond_bands_coarse"] = max(int(exp_tbl["number_cond_bands_coarse"]), nc)
                else:
                    exp_tbl["number_cond_bands_coarse"] = min(int(exp_tbl["number_cond_bands_coarse"]), nc)

    lines = [
        f"# Auto-staged BSE deck by lorrax downfold from {parent_abs}",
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
    elif "sigma_omega_min_ev" in named and params.get("sigma_omega_min_ev") is not None:
        expert_lines.append(f'sigma_omega_min_ev = {float(params["sigma_omega_min_ev"]):g}')
    elif "sigma_omega_max_ev" in named and params.get("sigma_omega_max_ev") is not None:
        expert_lines.append(f'sigma_omega_max_ev = {float(params["sigma_omega_max_ev"]):g}')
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
    rmode = str(params.get("_restart_mode") or ("on" if params.get("restart") else "off")).lower()
    if rmode in ("auto", "do_preprocessing"):
        gw_lines.append(f'restart              = "{rmode}"')
    elif "do_preprocessing" in named and params.get("do_preprocessing") and not params.get("restart"):
        gw_lines.append('restart              = "do_preprocessing"')
    elif "restart" in named:
        gw_lines.append(f'restart              = {"true" if params["restart"] else "false"}')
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
