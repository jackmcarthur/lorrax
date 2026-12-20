"""The downfold driver's OWN input file — schema, defaults and structured GATE refusals.

The downfold reads a finished GW calculation's restart bundle off disk and writes
a smaller, natively wedge-stored restart bundle on the retained BSE window.

Three modes are supported:
- ``auto`` (default): selects ``overlap`` whenever matched orbitals are available
  (DFT parents, QP-rotated parents whose ``WFN_qp.h5`` matches, or QSGW parents
  with ``/qp_rotations`` in ``sigma_mnk.h5`` / ``qp_rotations_file``), and falls
  back to accuracy-sized ``cur`` otherwise.
- ``overlap``: fresh-centroid overlap projection onto a precomputed small centroid
  table (``centroids_file_small``) or fresh orbit-closed BSE-window centroids
  generated on the fly using the interior count rule / ``mu_small``.
- ``cur``: orbit-closed CUR subset selection from the parent's centroids (with
  observable-accuracy sizing when ``mu_small = auto``).

FORMAT.  One ``[downfold]`` section, ``key = value``, ``#`` comments.
UNKNOWN KEYS ARE REFUSED, not ignored.
"""
from __future__ import annotations

import configparser
import math
import os
import re
import sys
from dataclasses import dataclass

from gw.downfold import BandWindow, DEFAULT_RCOND

__all__ = [
    "DOWNFOLD_DEFAULTS",
    "DownfoldConfig",
    "discover_parent_input_file",
    "read_downfold_input",
]


# ---------------------------------------------------------------------------
# THE SCHEMA.  One dict, AST-harvestable by tools/gen_input_reference.py and
# gw/downfold_cli.py (literals and DEFAULT_RCOND only).
# ---------------------------------------------------------------------------

DOWNFOLD_DEFAULTS = {
    # ---- what to read, what to write ---------------------------------
    "source_restart": None,
    "output_restart": None,
    "parent_centroids_file": "",
    "parent_input_file": "",
    "centroids_file_small": "",
    "w0_lr_file": "",
    "qp_rotations_file": "",

    # ---- the retained band window ------------------------------------
    # Preferred BSE spellings:
    #   bse_val_bands / bse_cond_bands -> VBM-centered [n_occ - nv, n_occ + nc)
    #   band_range = "lo:hi"           -> symmetric absolute half-open [lo, hi)
    #   band_range_left / right        -> explicit "lo:hi" legs
    #   (all omitted)                  -> auto-inherit number_val_bands_fine /
    #                                     number_cond_bands_fine from parent_input_file
    # Legacy n_val / n_cond are retained in the key set only so setting them
    # raises a targeted GATE error instead of an unknown-key error.
    "band_range": "",
    "bse_val_bands": None,
    "bse_cond_bands": None,
    "band_range_left": "",
    "band_range_right": "",

    # ---- the size of the answer --------------------------------------
    # Integer count, "auto", or "<N>x" multiplier (e.g. "16x") in overlap mode;
    # optional in overlap mode when centroids_file_small is provided.
    "mu_small": None,

    # ---- conditioning ------------------------------------------------
    "downfold_rcond": DEFAULT_RCOND,
    "downfold_select_tol": None,
    "downfold_tolerance_mev": 1.0,

    # ---- how it runs -------------------------------------------------
    "mode": "auto",
    "report_residual": False,
    "residual_refuse_above": None,
    "memory_per_device_gb": 0.0,
    "write_bse_deck": True,
    "verbose": False,
}

#: Keys whose value is lower-cased and stripped before coercion.
_NORMALIZE_STR = ("mode", "mu_small")

_RANGE_RE = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*$")
_MULT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*x\s*$", re.IGNORECASE)


def _gate(gate_id: str, *, got: str, want: str, why: str, fix: str) -> ValueError:
    return ValueError(
        f"GATE downfold_{gate_id}: got: {got}; want: {want}; why: {why}; fix: {fix}."
    )


def _parse_range(raw: str, key: str) -> tuple[int, int]:
    m = _RANGE_RE.match(raw)
    if not m:
        raise _gate(
            "band_range_syntax",
            got=f"{key}={raw!r}",
            want="'lo:hi' (0-based half-open absolute band indices, e.g. '18:38')",
            why="the retained band window specifies which pair densities are preserved",
            fix=f"set {key} = lo:hi with non-negative integers lo < hi",
        )
    lo, hi = int(m.group(1)), int(m.group(2))
    if lo >= hi:
        raise _gate(
            "band_range_empty",
            got=f"{key}={raw!r} (lo={lo} >= hi={hi})",
            want="non-empty half-open range lo < hi",
            why="an empty band window produces a zero pair-density Gram",
            fix=f"set {key} with lo < hi (e.g. '18:38' for bands 18..37)",
        )
    return lo, hi


_PARENT_GW_SECTIONS = frozenset({"[cohsex]", "[gw]"})


def _is_multi_rank() -> bool:
    """True when multi-process execution (P > 1) is active; never eagerly imports JAX."""
    col = sys.modules.get("common.collectives")
    if col is not None:
        try:
            return int(col.process_count()) > 1
        except Exception:  # noqa: BLE001
            return False
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        try:
            return int(jax_mod.process_count()) > 1
        except Exception:  # noqa: BLE001
            return False
    return False


def _read_text_file(path: str, *, stage: str, errors: str | None = None) -> str:
    """Read a small text file on rank 0 when ``process_count() > 1``."""
    def _read() -> str:
        kw: dict = {"encoding": "utf-8"}
        if errors is not None:
            kw["errors"] = errors
        with open(path, "r", **kw) as fh:
            return fh.read()

    if _is_multi_rank():
        from file_io.commit_state import rank0_read_payload
        return str(rank0_read_payload(path, stage=stage, read=_read))
    return _read()


def _is_file(path: str) -> bool:
    """Check ``os.path.isfile(path)`` on rank 0 when ``process_count() > 1``."""
    if _is_multi_rank():
        from file_io.commit_state import agreed_path_exists
        return agreed_path_exists(path, is_file=True)
    return os.path.isfile(path)


def _read_parent_cohsex_section_local(path: str) -> dict[str, str] | None:
    """Local single-process read of a parent ``[cohsex]``/``[gw]`` INI or unified ``lorrax.toml`` GW deck."""
    from common.deck_toml import flatten_gw_bse_toml, is_toml_deck, load_toml_deck
    if is_toml_deck(path):
        try:
            raw = load_toml_deck(path)
            if "gw" not in raw and "system" not in raw:
                return None
            sec_view, _ = flatten_gw_bse_toml(raw, path=path)
        except (OSError, ValueError):
            return None
        return {
            k.lower(): ("true" if v is True else "false" if v is False else str(v).strip())
            for k, v in sec_view.items()
        }
    from gw.gw_config import _locate_input_blocks, _read_input_section
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return None
    start, end, kp_idx, kp_end = _locate_input_blocks(lines)
    if start is None:
        return None
    hdr = lines[start].split("#", 1)[0].strip().lower()
    if hdr not in _PARENT_GW_SECTIONS:
        return None
    try:
        section, _ = _read_input_section(end, kp_end, kp_idx, lines, start, path)
    except (OSError, ValueError, configparser.Error):
        return None
    return {k.lower(): v.strip() for k, v in section.items()}


def read_parent_cohsex_section(path: str) -> dict[str, str] | None:
    """Read a parent ``[cohsex]`` or ``[gw]`` GW deck with BGW-aware parsing (K_POINTS / bare flags).

    Returns ``{lower_key: stripped_value}`` when ``path`` defines a ``[cohsex]``
    or ``[gw]`` section, or ``None`` if unreadable, missing the header, or malformed.
    Routes through :func:`file_io.commit_state.rank0_read_payload` when ``process_count() > 1``.
    """
    if _is_multi_rank():
        from file_io.commit_state import rank0_read_payload
        return rank0_read_payload(
            path,
            stage="downfold.read_parent_section",
            read=lambda: _read_parent_cohsex_section_local(path),
        )
    return _read_parent_cohsex_section_local(path)


def _is_cohsex_ini(path: str) -> bool:
    """Return True if ``path`` parses as a GW deck with a ``[cohsex]`` or ``[gw]`` section."""
    return read_parent_cohsex_section(path) is not None


def _parent_run_dir(source_restart: str) -> str:
    abs_src = os.path.abspath(source_restart)
    if os.path.isfile(abs_src):
        d = os.path.dirname(abs_src)
        return os.path.dirname(d) if os.path.basename(d) == "tmp" else d
    if os.path.isdir(abs_src):
        return os.path.dirname(abs_src) if os.path.basename(abs_src) == "tmp" else abs_src
    raise _gate(
        "source_missing",
        got=f"source_restart={source_restart!r} (not an existing file or directory)",
        want="an existing GW run directory or isdf_tensors_<mu>.h5 file",
        why="downfold cannot auto-discover parent_input_file or load tensors from a missing path",
        fix="point source_restart at the parent GW run directory or its tmp/isdf_tensors_<mu>.h5",
    )


def discover_parent_input_file(source_restart: str) -> str:
    """Auto-discover the unique ``[cohsex]`` / ``[gw]`` INI file in the parent run directory.

    Uses a single non-recursive ``os.listdir`` (safe on shared HPC Lustre),
    routed through :func:`file_io.commit_state.rank0_read_payload` when ``process_count() > 1``.
    Refuses with a structured ``GATE`` if 0 or >1 ``[cohsex]`` / ``[gw]`` decks are found.
    """
    def _discover() -> str:
        parent_dir = _parent_run_dir(source_restart)
        try:
            entries = sorted(os.listdir(parent_dir))
        except OSError as exc:
            raise _gate(
                "parent_input_unreadable",
                got=f"cannot list {parent_dir!r} ({exc})",
                want="a readable parent GW run directory",
                why="parent_input_file was omitted and auto-discovery needs to inspect parent_dir",
                fix="set parent_input_file explicitly to the parent GW deck",
            ) from exc

        in_files = [
            os.path.join(parent_dir, name)
            for name in entries
            if (name.endswith(".in") or name.endswith(".toml"))
            and os.path.isfile(os.path.join(parent_dir, name))
        ]
        cohsex_decks = [p for p in in_files if _read_parent_cohsex_section_local(p) is not None]
        if len(cohsex_decks) == 1:
            return os.path.abspath(cohsex_decks[0])
        if len(cohsex_decks) == 0:
            raise _gate(
                "parent_input_missing",
                got=f"0 [cohsex]/[gw] *.in or *.toml files in {parent_dir}",
                want="exactly one [cohsex] or [gw] input deck (e.g. gw.in, cohsex.in, or lorrax.toml)",
                why="downfold needs the parent GW deck to locate WFN.h5 and authenticate raw-parent symmetries",
                fix="set parent_input_file = /path/to/parent/gw.in explicitly in [downfold]",
            )
        names = [os.path.basename(p) for p in cohsex_decks]
        raise _gate(
            "parent_input_ambiguous",
            got=f"{len(cohsex_decks)} [cohsex]/[gw] decks in {parent_dir}: {names}",
            want="a unique [cohsex] or [gw] input deck",
            why="guessing among multiple GW decks could bind the wrong WFN.h5 or centroid table",
            fix=f"set parent_input_file explicitly to one of {names}",
        )

    if _is_multi_rank():
        from file_io.commit_state import rank0_read_payload
        return str(rank0_read_payload(
            source_restart, stage="downfold.discover_parent_input", read=_discover,
        ))
    return _discover()


def _read_parent_bse_band_counts(parent_input_file: str) -> tuple[int | None, int | None]:
    """Read BSE valence/conduction band counts from parent GW INI or ``lorrax.toml``."""
    sec = read_parent_cohsex_section(parent_input_file)
    if sec is None:
        return None, None
    for vk, ck in (
        ("number_val_bands_fine", "number_cond_bands_fine"),
        ("number_val_bands_coarse", "number_cond_bands_coarse"),
    ):
        if vk in sec and ck in sec and sec[vk] and sec[ck]:
            try:
                nv, nc = int(sec[vk]), int(sec[ck])
            except ValueError:
                continue
            if nv > 0 and nc > 0:
                return nv, nc
    return None, None


def read_downfold_input(filename: str) -> dict:
    """Parse a ``[downfold]`` INI file or unified ``lorrax.toml`` into typed values.

    Type-driven coercion off :data:`DOWNFOLD_DEFAULTS`. Unknown keys REFUSE.
    Routes file reads (including TOML detection) through
    :func:`file_io.commit_state.rank0_read_payload` when ``process_count() > 1``.
    """
    from common.deck_toml import DeckSectionView, extract_downfold_toml, is_toml_deck

    def _read_payload():
        if is_toml_deck(filename):
            return True, extract_downfold_toml(filename)
        with open(filename, "r", encoding="utf-8") as fh:
            return False, fh.read()

    if _is_multi_rank():
        from file_io.commit_state import rank0_read_payload
        is_toml, payload = rank0_read_payload(
            filename,
            stage="downfold.read_downfold_input",
            read=_read_payload,
        )
    else:
        is_toml, payload = _read_payload()

    if is_toml:
        sec = DeckSectionView(payload)
        named = {k.lower(): v for k, v in sec.items()}
        parser = None
        section = "downfold"
    else:
        text = str(payload)

        parser = configparser.ConfigParser(inline_comment_prefixes=("#",))
        try:
            parser.read_string(text)
        except configparser.Error as exc:
            raise _gate(
                "parse_error",
                got=f"INI parse failure in {filename}: {exc}",
                want="valid INI with one [downfold] section and 'key = value' lines",
                why="malformed syntax cannot be parsed unambiguously",
                fix="fix the INI syntax under [downfold] (use '#' for comments)",
            ) from exc

        if parser.has_section("downfold"):
            section = "downfold"
        elif parser.sections():
            section = parser.sections()[0]
        else:
            raise _gate(
                "missing_section",
                got=f"{filename} has no section header",
                want="a [downfold] section header",
                why="downfold uses its own [downfold] input deck rather than a GW [cohsex] deck",
                fix="add '[downfold]' as the first non-comment line",
            )
        if section != "downfold":
            raise _gate(
                "wrong_section",
                got=f"[{section}] in {filename}",
                want="[downfold]",
                why="pointing downfold at a [cohsex] GW deck is refused so unrelated GW keys are not ignored",
                fix="create a dedicated [downfold] input file naming source_restart and output_restart",
            )
        named = {k.lower(): v for k, v in parser.items(section)}
        sec = None

    if "linalg" in named:
        raise _gate(
            "retired_linalg",
            got=f"linalg = {named['linalg']!r} in {filename}",
            want="no linalg key (linear algebra routing is automatic from memory and matrix size)",
            why="the linalg deck key was retired; downfold routes local vs distributed automatically",
            fix="remove `linalg` from the [downfold] deck",
        )
    if "n_val" in named or "n_cond" in named:
        raise _gate(
            "retired_n_val",
            got=f"n_val={named.get('n_val')!r}, n_cond={named.get('n_cond')!r}",
            want="bse_val_bands / bse_cond_bands (VBM-centered) or band_range = 'lo:hi'",
            why="legacy n_val/n_cond fitted bands [0, n_val) x [n_val, n_val+n_cond), silently including deep semicore states instead of the VBM-centered BSE window",
            fix="replace n_val/n_cond with bse_val_bands & bse_cond_bands (matching bse_jax), or band_range = 'lo:hi'",
        )
    if "plan" in named:
        raise _gate(
            "retired_plan",
            got=f"plan = {named['plan']!r} in {filename}",
            want="no plan key (the 1-q 2D-sharded distributed plan is the only downfold plan)",
            why="the plan deck key was removed; P=1 is the 1-device case of the single 1-q plan",
            fix="remove `plan` from the [downfold] deck",
        )
    unknown = sorted(set(named) - {k.lower() for k in DOWNFOLD_DEFAULTS})
    if unknown:
        raise _gate(
            "unknown_keys",
            got=f"unknown key(s) {unknown} in {filename}",
            want=f"subset of {sorted(DOWNFOLD_DEFAULTS)}",
            why="silently ignoring misspelt keys such as downfold_rcond produces quiet wrong answers",
            fix="remove or correct the unknown key(s); run `python -m gw.downfold_cli --print-schema`",
        )

    out: dict = {}
    for key, default in DOWNFOLD_DEFAULTS.items():
        if key not in named:
            out[key] = default
            continue
        raw = named[key]
        if key in _NORMALIZE_STR and raw is not None:
            raw = str(raw).strip().lower()
        try:
            if isinstance(default, bool):
                out[key] = sec.getboolean(key) if sec is not None else parser.getboolean(section, key)
            elif isinstance(default, int) and not isinstance(default, bool):
                out[key] = sec.getint(key) if sec is not None else parser.getint(section, key)
            elif isinstance(default, float):
                out[key] = sec.getfloat(key) if sec is not None else parser.getfloat(section, key)
            elif default is None:
                out[key] = str(raw).strip() if raw is not None else None
            else:
                out[key] = str(raw).strip()
        except ValueError as exc:
            raise _gate(
                "invalid_value",
                got=f"{key}={raw!r} ({exc})",
                want=f"valid {type(default).__name__} value for {key}",
                why=f"{key} could not be parsed as {type(default).__name__}",
                fix=f"set {key} to a valid {type(default).__name__} in [downfold]",
            ) from exc
    out["_named_keys"] = frozenset(named)
    return out


def _opt_int(val, key: str) -> int | None:
    s = str(val).strip() if val is not None else ""
    if s in ("", "None"):
        return None
    try:
        iv = int(s)
    except ValueError as exc:
        raise _gate(
            "invalid_int",
            got=f"{key}={val!r}",
            want="a positive integer",
            why=f"{key} counts bands and must be an integer",
            fix=f"set {key} to a positive integer",
        ) from exc
    if iv <= 0:
        raise _gate(
            "nonpositive_int",
            got=f"{key}={iv}",
            want="a positive integer (> 0)",
            why=f"{key} must include at least one band",
            fix=f"set {key} >= 1",
        )
    return iv


@dataclass(frozen=True)
class DownfoldConfig:
    """The parsed, validated downfold input."""

    source_restart: str
    output_restart: str
    parent_centroids_file: str
    band_range_left: tuple[int, int] | None
    band_range_right: tuple[int, int] | None
    window_spelling: str
    mu_small: int | str
    downfold_rcond: float
    downfold_select_tol: float | None
    mode: str
    plan: str
    report_residual: bool
    residual_refuse_above: float | None
    input_path: str
    parent_input_file: str = ""
    centroids_file_small: str = ""
    w0_lr_file: str = ""
    qp_rotations_file: str = ""
    bse_val_bands: int | None = None
    bse_cond_bands: int | None = None
    memory_per_device_gb: float = 0.0
    write_bse_deck: bool = True
    downfold_tolerance_mev: float = 1.0
    verbose: bool = False

    def resolve_window(self, n_occ: int, n_bands: int) -> BandWindow:
        """Resolve explicit or VBM-centered BSE window into an authenticated :class:`BandWindow`."""
        if self.band_range_left is not None and self.band_range_right is not None:
            win = BandWindow(left=tuple(self.band_range_left), right=tuple(self.band_range_right))
            win.validate(n_bands)
            return win
        if self.bse_val_bands is None or self.bse_cond_bands is None:
            raise _gate(
                "window_unresolved",
                got="no explicit band_range and no bse_val_bands/bse_cond_bands",
                want="a retained band window",
                why="cannot determine which pair densities the downfold should preserve",
                fix="set bse_val_bands and bse_cond_bands, or band_range = 'lo:hi'",
            )
        lo = int(n_occ) - int(self.bse_val_bands)
        hi = int(n_occ) + int(self.bse_cond_bands)
        if lo < 0 or hi > int(n_bands) or lo >= hi:
            raise _gate(
                "bse_window_bounds",
                got=f"[n_occ={n_occ} - {self.bse_val_bands}, {n_occ} + {self.bse_cond_bands}) = [{lo}, {hi}) vs nb={n_bands}",
                want=f"0 <= lo < hi <= {n_bands}",
                why="VBM-centered BSE window exceeds the parent restart's stored band axis",
                fix="reduce bse_val_bands / bse_cond_bands so [n_occ - nv, n_occ + nc) lies inside [0, nb)",
            )
        win = BandWindow(left=(lo, hi), right=(lo, hi))
        win.validate(n_bands)
        return win

    # -- construction -----------------------------------------------------

    @classmethod
    def from_input_file(cls, filename: str, *, print_fn=print) -> "DownfoldConfig":
        del print_fn
        params = read_downfold_input(filename)
        input_dir = os.path.dirname(os.path.abspath(filename)) or "."

        def _path(key, *, required):
            raw = str(params.get(key) or "").strip()
            if not raw:
                if required:
                    raise _gate(
                        f"missing_{key}",
                        got=f"{key} unset",
                        want=_KEY_HELP[key],
                        why=f"{key} has no default and is required to locate inputs/outputs",
                        fix=f"set {key} in [downfold]",
                    )
                return ""
            return raw if os.path.isabs(raw) else os.path.normpath(
                os.path.join(input_dir, raw))

        source = _path("source_restart", required=True)
        output = _path("output_restart", required=True)
        centroids = _path("parent_centroids_file", required=False)
        centroids_small = _path("centroids_file_small", required=False)
        w0_lr_file = _path("w0_lr_file", required=False)
        qp_rotations_file = _path("qp_rotations_file", required=False)

        parent_input = _path("parent_input_file", required=False)
        if not parent_input:
            parent_input = discover_parent_input_file(source)
        elif not _is_file(parent_input):
            raise _gate(
                "parent_input_not_found",
                got=f"parent_input_file={parent_input!r} does not exist",
                want="an existing parent GW [cohsex]/[gw] deck",
                why="downfold reads WFN.h5 and symmetry metadata referenced by parent_input_file",
                fix="point parent_input_file at the parent GW input file, or omit it for auto-discovery",
            )

        # -- the window: at most one explicit spelling, or auto-inherit ----
        bse_nv = _opt_int(params.get("bse_val_bands"), "bse_val_bands")
        bse_nc = _opt_int(params.get("bse_cond_bands"), "bse_cond_bands")
        br_sym = str(params.get("band_range") or "").strip()
        br_l = str(params.get("band_range_left") or "").strip()
        br_r = str(params.get("band_range_right") or "").strip()

        by_bse = (bse_nv is not None) or (bse_nc is not None)
        by_sym = bool(br_sym)
        by_pair = bool(br_l) or bool(br_r)
        n_spellings = int(by_bse) + int(by_sym) + int(by_pair)
        if n_spellings > 1:
            raise _gate(
                "window_ambiguous",
                got=f"multiple window spellings set (bse_val/cond={by_bse}, band_range={by_sym}, band_range_left/right={by_pair})",
                want="at most one window spelling",
                why="conflicting window definitions cannot be reconciled silently",
                fix="keep only one of: bse_val_bands/bse_cond_bands, band_range, or band_range_left/band_range_right",
            )

        left: tuple[int, int] | None = None
        right: tuple[int, int] | None = None
        if by_sym:
            rng = _parse_range(br_sym, "band_range")
            left = right = rng
            spelling = f"band_range={br_sym}"
        elif by_pair:
            if not br_l or not br_r:
                raise _gate(
                    "window_pair_incomplete",
                    got=f"band_range_left={br_l!r}, band_range_right={br_r!r}",
                    want="both band_range_left and band_range_right (or symmetric band_range)",
                    why="pair densities rho_mn = conj(psi_m) psi_n require both legs",
                    fix="set both band_range_left and band_range_right, or use band_range = 'lo:hi'",
                )
            left = _parse_range(br_l, "band_range_left")
            right = _parse_range(br_r, "band_range_right")
            spelling = f"band_range_left={br_l}, band_range_right={br_r}"
        elif by_bse:
            if bse_nv is None or bse_nc is None:
                raise _gate(
                    "bse_window_incomplete",
                    got=f"bse_val_bands={bse_nv!r}, bse_cond_bands={bse_nc!r}",
                    want="both bse_val_bands and bse_cond_bands",
                    why="a VBM-centered BSE window [n_occ - nv, n_occ + nc) needs both counts",
                    fix="set both bse_val_bands and bse_cond_bands",
                )
            spelling = f"bse_val_bands={bse_nv}, bse_cond_bands={bse_nc}"
        else:
            # Auto-inherit BSE fine/coarse band counts from parent_input_file!
            bse_nv, bse_nc = _read_parent_bse_band_counts(parent_input)
            if bse_nv is None or bse_nc is None:
                raise _gate(
                    "window_missing",
                    got=f"no window keys in {filename} and no number_val_bands_fine/number_cond_bands_fine in {parent_input}",
                    want="bse_val_bands/bse_cond_bands, band_range, or parent BSE band counts",
                    why="the retained band window defines which pair densities are preserved",
                    fix="set bse_val_bands and bse_cond_bands, or band_range = 'lo:hi'",
                )
            spelling = f"inherited({bse_nv}v x {bse_nc}c from {os.path.basename(parent_input)})"

        # -- mode ----------------------------------------------------------
        mode = str(params["mode"]).strip().lower()
        if mode not in ("auto", "overlap", "cur"):
            raise _gate(
                "mode",
                got=f"mode={mode!r}",
                want="'auto' (default: 'cur' on QP-rotated parents, 'overlap' on DFT parents), 'overlap', or 'cur'",
                why="only auto, overlap, and cur are implemented downfold modes",
                fix="set mode = auto (default), mode = overlap, or mode = cur",
            )
        plan = "auto"

        # -- mu_small ------------------------------------------------------
        raw_mu = str(params.get("mu_small") or "").strip().lower()
        if raw_mu in ("", "none"):
            if mode in ("auto", "overlap"):
                mu_small: int | str = "from_file" if centroids_small else "auto"
            else:
                raise _gate(
                    "mu_small_missing",
                    got="mu_small unset under mode = cur",
                    want="a positive integer or 'auto'",
                    why="mode = cur must know how many parent centroids to keep",
                    fix="set mu_small = <int> or mu_small = auto (or switch to mode = overlap)",
                )
        elif raw_mu == "auto":
            mu_small = "auto"
        elif _MULT_RE.match(raw_mu):
            if mode not in ("auto", "overlap"):
                raise _gate(
                    "mu_small_multiplier_mode",
                    got=f"mu_small={raw_mu!r} with mode={mode!r}",
                    want="integer or 'auto' for mode = cur (multipliers like '16x' apply to mode = overlap)",
                    why="band-multiplier sizing scales fresh BSE-window centroid generation",
                    fix="set mode = overlap or pass an explicit integer mu_small",
                )
            mult = float(_MULT_RE.match(raw_mu).group(1))
            if mult <= 0.0:
                raise _gate(
                    "mu_small_multiplier",
                    got=f"mu_small={raw_mu!r}",
                    want="positive multiplier like '16x'",
                    why="a centroid count multiplier must be strictly positive",
                    fix="set mu_small = 16x (or another positive multiplier)",
                )
            mu_small = raw_mu
        else:
            try:
                mu_small = int(raw_mu)
            except ValueError as exc:
                raise _gate(
                    "mu_small_syntax",
                    got=f"mu_small={raw_mu!r}",
                    want="a positive integer, 'auto', or '<N>x' (in overlap mode)",
                    why="mu_small sizes the compressed ISDF basis",
                    fix="set mu_small to a positive integer, 'auto', or e.g. '16x'",
                ) from exc
            if mu_small < 1:
                raise _gate(
                    "mu_small_nonpositive",
                    got=f"mu_small={mu_small}",
                    want=">= 1",
                    why="the small basis must hold at least one centroid",
                    fix="set mu_small >= 1",
                )

        # -- conditioning --------------------------------------------------
        rcond = float(params["downfold_rcond"])
        if not (math.isfinite(rcond) and 0.0 < rcond < 1.0):
            raise _gate(
                "rcond_range",
                got=f"downfold_rcond={rcond!r}",
                want="0 < downfold_rcond < 1 (default 1e-8)",
                why="downfold_rcond is a relative threshold on lambda/lambda_max capping pinv amplification at 1/rcond",
                fix="set downfold_rcond in (0, 1), e.g. 1e-8",
            )
        raw_tol = str(params.get("downfold_select_tol") or "").strip()
        if raw_tol in ("", "None"):
            select_tol = None
        else:
            try:
                select_tol = float(raw_tol)
            except ValueError as exc:
                raise _gate(
                    "select_tol_range",
                    got=f"downfold_select_tol={raw_tol!r}",
                    want="0 < downfold_select_tol < 1",
                    why="downfold_select_tol is relative to the largest initial Gram diagonal",
                    fix="set downfold_select_tol in (0, 1) or leave unset for sqrt(eps)",
                ) from exc
        if select_tol is not None and not (math.isfinite(select_tol) and 0.0 < select_tol < 1.0):
            raise _gate(
                "select_tol_range",
                got=f"downfold_select_tol={select_tol!r}",
                want="0 < downfold_select_tol < 1",
                why="downfold_select_tol is relative to the largest initial Gram diagonal",
                fix="set downfold_select_tol in (0, 1) or leave unset for sqrt(eps)",
            )
        tol_mev = float(params.get("downfold_tolerance_mev", 1.0))
        if not (math.isfinite(tol_mev) and 1.0 <= tol_mev <= 10.0):
            raise _gate(
                "tolerance_range",
                got=f"downfold_tolerance_mev={tol_mev!r}",
                want="1.0 <= downfold_tolerance_mev <= 10.0 (meV; default 1.0)",
                why="the ISDF count rule is calibrated on 1.0 to 10.0 meV",
                fix="set downfold_tolerance_mev between 1.0 and 10.0 (e.g. 1.0 for 1 meV BSE target)",
            )
        raw_refuse = str(params.get("residual_refuse_above") or "").strip()
        if raw_refuse in ("", "None"):
            refuse_above: float | None = None
        else:
            try:
                refuse_above = float(raw_refuse)
            except ValueError as exc:
                raise _gate(
                    "residual_refuse_above",
                    got=f"residual_refuse_above={raw_refuse!r}",
                    want="a finite positive float (> 0) or unset",
                    why="residual_refuse_above sets the maximum admissible eps_W before refusing",
                    fix="set residual_refuse_above to a finite float > 0 (e.g. 0.05) or omit it",
                ) from exc
            if not math.isfinite(refuse_above) or refuse_above <= 0.0:
                raise _gate(
                    "residual_refuse_above",
                    got=f"residual_refuse_above={refuse_above!r}",
                    want="a finite positive float (> 0)",
                    why="a non-finite or non-positive eps_W threshold cannot gate downfold accuracy",
                    fix="set residual_refuse_above to a finite float > 0 (e.g. 0.05) or omit it",
                )
        raw_mem = params.get("memory_per_device_gb")
        if raw_mem is None or str(raw_mem).strip() in ("", "None"):
            mem_gb = 0.0
        else:
            try:
                mem_gb = float(raw_mem)
            except ValueError as exc:
                raise _gate(
                    "memory_budget",
                    got=f"memory_per_device_gb={raw_mem!r}",
                    want="a finite float >= 0.0 (0 = auto-detect)",
                    why="device memory budgets must be finite and non-negative",
                    fix="set memory_per_device_gb >= 0.0",
                ) from exc
        if not math.isfinite(mem_gb) or mem_gb < 0.0:
            raise _gate(
                "memory_budget",
                got=f"memory_per_device_gb={mem_gb!r}",
                want="a finite float >= 0.0 (0 = auto-detect)",
                why="non-finite or negative device memory budgets are unphysical",
                fix="set memory_per_device_gb to a finite float >= 0.0",
            )
        if qp_rotations_file and not _is_file(qp_rotations_file):
            raise _gate(
                "qp_rotations_file_missing",
                got=f"qp_rotations_file={qp_rotations_file!r} does not exist",
                want="an existing sigma_mnk.h5 (/qp_rotations) or legacy qp_wfn_rotations.h5 file",
                why="qp_rotations_file supplies U_mnk to rotate BSE-window orbitals into the QSGW eigenbasis",
                fix="point qp_rotations_file at the parent QSGW sigma_mnk.h5, or leave unset",
            )
        if w0_lr_file and not _is_file(w0_lr_file):
            raise _gate(
                "w0_lr_file_missing",
                got=f"w0_lr_file={w0_lr_file!r} does not exist",
                want="an existing HDF5 file carrying group W0_lr",
                why="w0_lr_file supplies dressed long-range channels for legacy parents lacking W0_lr",
                fix="point w0_lr_file at the sidecar file produced by reconstruct_w0_lr_sidecar, or leave unset",
            )
        if centroids_small and not _is_file(centroids_small):
            raise _gate(
                "centroids_file_small_missing",
                got=f"centroids_file_small={centroids_small!r} does not exist",
                want="an existing centroid coordinate file for mode = overlap",
                why="centroids_file_small supplies the target small centroid set",
                fix="point centroids_file_small at a valid centroid table, or omit it to auto-generate fresh centroids",
            )

        if os.path.abspath(source) == os.path.abspath(output):
            raise _gate(
                "same_source_and_output",
                got=f"source_restart == output_restart == {source!r}",
                want="distinct source_restart and output_restart directories",
                why="writing isdf_tensors_<mu_S>.h5 beside isdf_tensors_<mu_L>.h5 creates ambiguous glob matches for BSE readers",
                fix="give output_restart its own output directory",
            )

        return cls(
            source_restart=source,
            output_restart=output,
            parent_centroids_file=centroids,
            band_range_left=left,
            band_range_right=right,
            window_spelling=spelling,
            mu_small=mu_small,
            downfold_rcond=rcond,
            downfold_select_tol=select_tol,
            mode=mode,
            plan=plan,
            report_residual=bool(params["report_residual"]),
            residual_refuse_above=refuse_above,
            input_path=os.path.abspath(filename),
            parent_input_file=parent_input,
            centroids_file_small=centroids_small,
            w0_lr_file=w0_lr_file,
            qp_rotations_file=qp_rotations_file,
            bse_val_bands=bse_nv,
            bse_cond_bands=bse_nc,
            memory_per_device_gb=mem_gb,
            write_bse_deck=bool(params["write_bse_deck"]),
            downfold_tolerance_mev=tol_mev,
            verbose=bool(params["verbose"]),
        )

    # -- reporting ---------------------------------------------------------

    def describe(self) -> str:
        tol = ("sqrt(eps) (kernel default)"
               if self.downfold_select_tol is None
               else f"{self.downfold_select_tol:g}")
        if self.band_range_left is not None and self.band_range_right is not None:
            win_str = (f"{self.window_spelling}  ->  left [{self.band_range_left[0]}, "
                       f"{self.band_range_left[1]}) x right "
                       f"[{self.band_range_right[0]}, {self.band_range_right[1]})")
        else:
            win_str = f"{self.window_spelling}  (VBM-centered; resolved against WFN n_occ)"
        lines = [
            f"  input file        {self.input_path}",
            f"  source_restart    {self.source_restart}",
            f"  output_restart    {self.output_restart}",
            f"  parent_input_file {self.parent_input_file}",
            f"  retained window   {win_str}",
            f"  mu_small          {self.mu_small}",
            f"  downfold_rcond    {self.downfold_rcond:g}"
            f"  (kappa_cap = {1.0 / self.downfold_rcond:.3e})",
            f"  tolerance_mev     {self.downfold_tolerance_mev:g} meV (count-rule auto target)",
            f"  select_tol        {tol}",
            f"  mode / plan       {self.mode} / {self.plan}",
            f"  report_residual   {self.report_residual}",
            f"  write_bse_deck    {self.write_bse_deck}",
        ]
        if self.centroids_file_small:
            lines.append(f"  small centroids   {self.centroids_file_small}")
        if self.parent_centroids_file:
            lines.append(f"  parent centroids  {self.parent_centroids_file}")
        if self.w0_lr_file:
            lines.append(f"  w0_lr_file        {self.w0_lr_file}")
        if self.qp_rotations_file:
            lines.append(f"  qp_rotations_file {self.qp_rotations_file}")
        if self.memory_per_device_gb > 0.0:
            lines.append(f"  memory_per_device {self.memory_per_device_gb:g} GB")
        if self.residual_refuse_above is not None:
            lines.append(
                f"  refuse eps_W >    {self.residual_refuse_above:g}")
        return "\n".join(lines)


_KEY_HELP = {
    "parent_input_file": (
        "Point it at the GW input file of the run that wrote source_restart, "
        "or omit it to auto-discover the unique [cohsex] deck in the parent directory."),
    "source_restart": (
        "Point it at the finished GW run: either the run directory (the "
        "driver finds tmp/interactions.h5 inside it) or that .h5 file directly."),
    "output_restart": (
        "Name a directory for the downfolded bundle (default: 'downfold'); the driver writes "
        "<dir>/tmp/interactions.h5 and stages a ready-to-run lorrax.in for lorrax bse."),
    "mu_small": (
        "Set it to a positive integer, 'auto', or a multiplier like '16x' (in overlap mode)."),
}
