"""Unified ``lorrax <subcommand>`` command-line dispatcher.

Pure stdlib at import time so ``lorrax --help`` and login-node subcommands
respond immediately without touching JAX, HDF5, or native FFI libraries.
"""
from __future__ import annotations

import importlib
import os
import re
import sys
from typing import Sequence

__version__ = "1.0.8"

_GATE_PREFIX_RE = re.compile(r"^GATE\s+[A-Za-z0-9_.-]+\s*:\s*")
_INLINE_GATE_RE = re.compile(r";\s*GATE\s+[A-Za-z0-9_.-]+\s*:\s*")
_FIELD_LINE_RE = re.compile(r"^\s*(got|want|fix|why|doc|hint)\s*:\s*(.*)$", re.IGNORECASE)
_INLINE_DOC_RE = re.compile(r"(?:[;.]\s*|\s+)doc\s*:\s*docs/[^;\n]*\.?", re.IGNORECASE)
_INLINE_FIX_RE = re.compile(r"(?:^|[;.]\s+)fix\s*:\s*(.+)$", re.IGNORECASE)
_INLINE_WANT_RE = re.compile(r";\s*want(?::\s*|\s+)(.+)$", re.IGNORECASE)
_INLINE_REMEDY_RE = re.compile(
    r"(?:;\s*|\.\s+)((?:use|set|keep|replace|remove|delete|drop|pass|add|place|run|stage|specify|choose)\b.+)$",
    re.IGNORECASE,
)
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_DECK_PARSE_MODULES = frozenset({
    "common.deck_toml",
    "gw.gw_config",
    "bse.bse_deck",
    "configparser",
    "tomllib",
})

#: Canonical public 1.0 subcommands: name -> (module, entry_callable, description, default_deck_flag).
#: ``default_deck_flag`` is ``"-i"`` for drivers that accept ``-i lorrax.in`` (or ``lorrax.toml``)
#: when invoked without an explicit deck argument in a directory containing one.
SUBCOMMANDS: dict[str, tuple[str, str, str, str | None]] = {
    "qe2wfn": ("file_io.qe2wfn", "cli_main", "Convert Quantum ESPRESSO save directory to WFN.h5", None),
    "gw": ("gw.gw_jax", "cli_main", "Run GW (G0W0 / QSGW / COHSEX / HF)", "-i"),
    "bands": ("bandstructure.htransform", "cli_main", "Interpolate band structure / fine-grid WFNs", "-i"),
    "downfold": ("gw.downfold_cli", "cli_main", "Downfold GW interactions to a compact BSE basis", "-i"),
    "bse": ("bse.bse_jax", "cli_main", "Solve BSE (TDA / full BSE / Haydock absorption)", "-i"),
    "exciton-bands": ("bse.exciton_bands", "cli_main", "Compute finite-Q exciton dispersion", "-i"),
    "tdgw": ("tdagw.tdgw_jax", "cli_main", "Run real-time TD-aGW propagation", None),
    "nscf": ("psp.run_nscf", "main", "Run Davidson / pseudobands NSCF to build WFN.h5", "-i"),
    "interp-points": ("centroid.kmeans_cli", "cli_main", "Select & Coulomb-refine ISDF interpolation points", "-i"),
    "onebody": ("psp.get_onebody_mtxels", "cli_main", "Build onebody.h5 (T+V_ion, velocity, and Berry links)", "-i"),
    "rotate-wfn": ("postprocess.rotate_wfn_to_qp", "cli_main", "Rotate WFN.h5 into WFN_qp.h5", None),
    "epsmat": ("gw.epsmat_cli", "cli_main", "Export/project BerkeleyGW eps0mat.h5 / epsmat.h5", "-i"),
    "bsemat": ("bse.bsemat_cli", "cli_main", "Export BerkeleyGW bsemat.h5", "-i"),
    "migrate": ("cli", "_run_migrate", "Convert legacy [cohsex] INI deck to lorrax.in", None),
}

#: Hidden legacy/internal subcommands kept dispatchable for backwards compatibility
#: without cluttering ``lorrax --help``.
_HIDDEN_SUBCOMMANDS: dict[str, tuple[str, str, str, str | None]] = {
    "kin-ion": ("gw.kin_ion_io", "cli_main", "Build kinetic + ionic Hamiltonian matrix elements", "-i"),
    "dipole": ("psp.get_dipole_mtxels", "cli_main", "Build velocity dipole & Berry link matrix elements", "-i"),
    "chain": ("runtime.chain", "main", "Run multiple LORRAX stages in one process", "-i"),
    "doctor": ("lxkit.cli", "main", "Inspect environment or validate a LORRAX deck", None),
}

#: Hidden compatibility aliases mapping to canonical keys in :data:`SUBCOMMANDS`.
ALIASES: dict[str, str] = {
    "centroids": "interp-points",
    "htransform": "bands",
    "prep": "onebody",
}


def resolve_subcommand(name: str) -> tuple[str, str, str, str | None]:
    """Resolve a subcommand or alias into ``(canonical, module, attr, deck_flag)``."""
    key = str(name).strip().lower()
    canonical = ALIASES.get(key, key)
    entry = SUBCOMMANDS.get(canonical) or _HIDDEN_SUBCOMMANDS.get(canonical)
    if entry is None:
        known = ", ".join(sorted(SUBCOMMANDS))
        raise SystemExit(
            f"lorrax: unknown subcommand {name!r}.\n"
            f"Available commands: {known}\n"
            "Run `lorrax --help` for details."
        )
    mod, attr, _desc, deck_flag = entry
    return canonical, mod, attr, deck_flag


def _find_default_deck() -> str | None:
    """Locate default deck in CWD: canonical ``lorrax.in`` or alias ``lorrax.toml``."""
    has_in = os.path.isfile("lorrax.in")
    has_toml = os.path.isfile("lorrax.toml")
    if has_in and has_toml:
        raise SystemExit(
            "lorrax: both 'lorrax.in' and 'lorrax.toml' exist in the current directory. "
            "Pass `-i <path>` explicitly or remove one of them."
        )
    if has_in:
        return "lorrax.in"
    if has_toml:
        return "lorrax.toml"
    return None


def _has_flag(sub_argv: Sequence[str], flags: tuple[str, ...]) -> bool:
    for tok in sub_argv:
        if tok == "--":
            break
        head = tok.split("=", 1)[0]
        if head in flags:
            return True
    return False


def _deck_has_toml_table(path: str, table: str) -> bool:
    """True when ``path`` is a valid LORRAX TOML deck containing ``[<table>]``."""
    import tomllib

    deck_mod = importlib.import_module("common.deck_toml")
    if not deck_mod.is_toml_deck(path):
        return False
    try:
        raw = deck_mod.load_toml_deck(path)
    except OSError:
        return False
    except (ValueError, tomllib.TOMLDecodeError) as exc:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            text = ""
        header_re = re.compile(
            rf"^\s*\[\s*{re.escape(table)}\s*\]\s*(?:#.*)?$",
            re.MULTILINE,
        )
        if header_re.search(text):
            raise SystemExit(
                f"lorrax: failed to parse [{table}] in {path}: {exc}"
            ) from exc
        return False
    return isinstance(raw.get(table), dict)


def _default_deck_to_inject(
    canonical: str, sub_argv: Sequence[str], deck_flag: str | None,
) -> tuple[str, str] | None:
    """Return ``(flag, deck_path)`` to auto-inject, or ``None``."""
    skip_flags = ("-h", "--help", "-i", "--input", "--print-schema")
    if canonical == "qe2wfn":
        if _has_flag(sub_argv, (*skip_flags, "--save-dir")):
            return None
        deck_path = _find_default_deck()
        if deck_path is not None and _deck_has_toml_table(deck_path, "qe2wfn"):
            return ("-i", deck_path)
        return None
    if not deck_flag or _has_flag(sub_argv, skip_flags):
        return None
    deck_path = _find_default_deck()
    if deck_path is None:
        return None
    return (str(deck_flag), deck_path)


def _format_help() -> str:
    lines = [
        "usage: lorrax <command> [args ...]",
        "",
        "LORRAX — Low-scaling Real-space Real-Axis eXcited state package",
        "",
        "Workflow commands (default to -i lorrax.in when present in CWD; lorrax.toml also accepted):",
    ]
    workflow = ("qe2wfn", "gw", "bands", "downfold", "bse", "exciton-bands", "tdgw")
    utilities = ("nscf", "interp-points", "onebody", "rotate-wfn", "epsmat", "bsemat", "migrate")
    for k in workflow:
        lines.append(f"  {k:<16} {SUBCOMMANDS[k][2]}")
    lines.append("")
    lines.append("Setup & utilities:")
    for k in utilities:
        lines.append(f"  {k:<16} {SUBCOMMANDS[k][2]}")
    lines.append("")
    lines.append("Run `lorrax <command> --help` for command-specific options.")
    return "\n".join(lines)


def _run_migrate(argv: Sequence[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="lorrax migrate",
        description="Convert a legacy [cohsex] INI deck into a unified lorrax.in deck (TOML syntax; .toml also accepted).",
    )
    p.add_argument("input", help="Path to legacy INI input deck")
    p.add_argument("-o", "--output", default="lorrax.in",
                   help="Output TOML deck path (default: lorrax.in; .toml also accepted)")
    p.add_argument("--force", action="store_true", help="Overwrite existing output file")
    ns = p.parse_args(list(argv) if argv is not None else None)
    if os.path.exists(ns.output) and not ns.force:
        raise SystemExit(
            f"lorrax migrate: {ns.output!r} already exists (pass --force to overwrite)."
        )
    mod = importlib.import_module("common.deck_toml")
    rendered = mod.migrate_ini_to_toml(ns.input)
    with open(ns.output, "w", encoding="utf-8") as fh:
        fh.write(rendered)
    print(f"Wrote {ns.output} from {ns.input}")
    return 0


def _repo_root() -> str | None:
    """Return the LORRAX checkout root when running from ``<root>/src/cli``."""
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.basename(src_dir) != "src":
        return None
    root = os.path.dirname(src_dir)
    if os.path.isfile(os.path.join(root, "pyproject.toml")) or os.path.exists(os.path.join(root, ".git")):
        return root
    return None


def _package_version(repo_root: str | None = None) -> str:
    """Resolve LORRAX version: source-tree ``pyproject.toml``, else wheel metadata, else ``__version__``."""
    root = _repo_root() if repo_root is None else repo_root
    if root:
        pyproject = os.path.join(root, "pyproject.toml")
        if os.path.isfile(pyproject):
            try:
                import tomllib

                with open(pyproject, "rb") as fh:
                    ver = tomllib.load(fh).get("project", {}).get("version")
                if isinstance(ver, str) and ver.strip():
                    return ver.strip()
            except (OSError, ValueError):
                pass
    try:
        from importlib import metadata as _meta

        try:
            ver = _meta.version("lorrax")
        except _meta.PackageNotFoundError:
            ver = ""
        if isinstance(ver, str) and ver.strip():
            return ver.strip()
    except (ImportError, OSError, ValueError):
        pass
    return __version__


def _resolve_git_dir(repo_root: str) -> tuple[str, str] | None:
    """Resolve ``(git_dir, common_dir)`` for a normal checkout or linked worktree (pure stdlib)."""
    dot_git = os.path.join(repo_root, ".git")
    if os.path.isdir(dot_git):
        return dot_git, dot_git
    if not os.path.isfile(dot_git):
        return None
    try:
        with open(dot_git, "r", encoding="utf-8") as fh:
            first = fh.readline().strip()
    except OSError:
        return None
    if not first.lower().startswith("gitdir:"):
        return None
    rel = first.split(":", 1)[1].strip()
    if not rel:
        return None
    git_dir = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(repo_root, rel))
    common_dir = git_dir
    cd_file = os.path.join(git_dir, "commondir")
    if os.path.isfile(cd_file):
        try:
            with open(cd_file, "r", encoding="utf-8") as fh:
                cd_rel = fh.readline().strip()
            if cd_rel:
                common_dir = (
                    cd_rel if os.path.isabs(cd_rel)
                    else os.path.normpath(os.path.join(git_dir, cd_rel))
                )
        except OSError:
            pass
    return git_dir, common_dir


def _git_short_rev(repo_root: str | None = None, *, length: int = 8) -> str | None:
    """Read the short git commit SHA directly from ``.git/HEAD`` (pure stdlib, zero subprocesses)."""
    root = _repo_root() if repo_root is None else repo_root
    if not root:
        return None
    resolved = _resolve_git_dir(root)
    if resolved is None:
        return None
    git_dir, common_dir = resolved
    try:
        with open(os.path.join(git_dir, "HEAD"), "r", encoding="utf-8") as fh:
            head = fh.readline().strip()
    except OSError:
        return None
    if not head:
        return None

    sha: str | None = None
    if head.lower().startswith("ref:"):
        ref_name = head.split(":", 1)[1].strip()
        for base in (git_dir, common_dir):
            ref_path = os.path.join(base, ref_name)
            if os.path.isfile(ref_path):
                try:
                    with open(ref_path, "r", encoding="utf-8") as fh:
                        sha = fh.readline().strip()
                    break
                except OSError:
                    pass
        if not sha:
            packed = os.path.join(common_dir, "packed-refs")
            if os.path.isfile(packed):
                try:
                    with open(packed, "r", encoding="utf-8") as fh:
                        for line in fh:
                            s = line.strip()
                            if not s or s[0] in ("#", "^"):
                                continue
                            parts = s.split()
                            if len(parts) >= 2 and parts[1] == ref_name:
                                sha = parts[0]
                                break
                except OSError:
                    pass
    else:
        sha = head

    if not sha or len(sha) < length or not all(ch in _HEX_CHARS for ch in sha[:length]):
        return None
    return sha[:length].lower()


def _format_version(repo_root: str | None = None) -> str:
    ver = _package_version(repo_root)
    rev = _git_short_rev(repo_root)
    return f"lorrax {ver} ({rev})" if rev else f"lorrax {ver}"


def _strip_doc_ref(text: str) -> str:
    cleaned = _INLINE_DOC_RE.sub("", text).strip()
    return cleaned.rstrip(";").strip()


def _format_user_error(exc: BaseException) -> str:
    """Format a user-facing configuration/input error into concise ``Error:`` + ``Fix:`` lines."""
    if isinstance(exc, FileNotFoundError):
        raw = str(exc).strip()
        if exc.filename and raw.startswith("[Errno "):
            return (
                f"Error: file not found: {exc.filename}\n"
                "  Fix: check that the path is spelled correctly and the file exists."
            )

    if isinstance(exc, KeyError):
        if len(exc.args) == 1:
            return f"Error: missing key {exc.args[0]!r}"

    raw = str(exc).strip()
    if not raw:
        return f"Error: {type(exc).__name__}"

    if type(exc).__name__ == "TOMLDecodeError":
        return (
            f"Error: invalid TOML syntax: {raw}\n"
            "  Fix: check the TOML syntax in your input deck."
        )

    lines = raw.splitlines()
    has_structured_fields = any(_FIELD_LINE_RE.match(ln) for ln in lines)

    if has_structured_fields:
        header_lines: list[str] = []
        fields: dict[str, list[str]] = {}
        cur_field: str | None = None
        for ln in lines:
            m = _FIELD_LINE_RE.match(ln)
            if m:
                cur_field = m.group(1).lower()
                val = m.group(2).strip()
                fields.setdefault(cur_field, [])
                if val:
                    fields[cur_field].append(val)
                continue
            stripped = ln.strip()
            if not stripped:
                continue
            if cur_field is None:
                if not header_lines:
                    stripped = _GATE_PREFIX_RE.sub("", stripped)
                header_lines.append(stripped)
            else:
                fields[cur_field].append(stripped)

        summary = _strip_doc_ref(" ".join(header_lines).strip())
        if not summary and fields.get("got"):
            summary = _strip_doc_ref(" ".join(fields["got"]).strip())
        remedy = ""
        for key in ("fix", "hint", "want"):
            parts = fields.get(key)
            if parts:
                remedy = _strip_doc_ref(" ".join(parts).strip())
                if key == "want" and remedy and not remedy.lower().startswith(("use ", "set ", "expected ")):
                    remedy = f"expected {remedy}"
                break
        if remedy:
            return f"Error: {summary}\n  Fix: {remedy}"
        return f"Error: {summary}"

    text = " ".join(ln.strip() for ln in lines if ln.strip())
    text = _GATE_PREFIX_RE.sub("", text)
    text = _INLINE_GATE_RE.sub("; ", text)
    text = _strip_doc_ref(text)

    summary = text
    remedy = ""

    m_fix = _INLINE_FIX_RE.search(text)
    if m_fix and m_fix.start() > 0:
        summary = text[:m_fix.start()].strip().rstrip(";").strip()
        remedy = m_fix.group(1).strip()
    else:
        m_want = _INLINE_WANT_RE.search(text)
        if m_want and m_want.start() > 0:
            summary = text[:m_want.start()].strip().rstrip(";").strip()
            want_tail = m_want.group(1).strip()
            want_parts = re.split(r";\s*why\s*:\s*", want_tail, maxsplit=1, flags=re.IGNORECASE)
            want_core = want_parts[0].strip()
            if len(want_parts) > 1 and want_parts[1].strip():
                why_core = want_parts[1].strip().rstrip(".")
                summary = f"{summary} ({why_core})"
            remedy = f"expected {want_core}" if want_core else ""
        else:
            m_rem = _INLINE_REMEDY_RE.search(text)
            if m_rem and m_rem.start() > 0:
                summary = text[:m_rem.start()].strip().rstrip(";").strip()
                remedy = m_rem.group(1).strip()

    if remedy:
        return f"Error: {summary}\n  Fix: {remedy}"
    return f"Error: {summary}"


def _is_deck_parse_key_error(exc: KeyError) -> bool:
    """True when ``KeyError`` originated inside a deck/config parsing module."""
    tb = exc.__traceback__
    while tb is not None:
        mod_name = tb.tb_frame.f_globals.get("__name__", "")
        if mod_name in _DECK_PARSE_MODULES or mod_name.startswith("tomllib."):
            return True
        tb = tb.tb_next
    return False


def _is_user_facing_error(exc: BaseException) -> bool:
    """True for user configuration/input errors rendered concisely at the CLI boundary."""
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return True
    if any(cls.__name__ == "DeckError" for cls in type(exc).__mro__):
        return True
    if isinstance(exc, KeyError):
        return _is_deck_parse_key_error(exc)
    return False


def _debug_tracebacks_enabled(args: Sequence[str]) -> bool:
    """True when ``--verbose`` or ``LORRAX_DEBUG_PRINT=1`` requests raw Python tracebacks."""
    if _has_flag(args, ("--verbose",)):
        return True
    from runtime.env_flags import env_bool

    return env_bool("LORRAX_DEBUG_PRINT", False)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch ``lorrax <command> [args ...]``."""
    from runtime.launch_env import configure_line_buffering, prepare_launch_environment

    configure_line_buffering()
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        if len(args) >= 2 and args[0] == "help":
            return main([args[1], "--help"])
        print(_format_help())
        return 0
    if args[0] in ("-V", "--version"):
        print(_format_version())
        return 0

    canonical, mod_name, attr, deck_flag = resolve_subcommand(args[0])
    sub_argv = list(args[1:])
    if canonical == "doctor":
        sub_argv = ["doctor", *sub_argv]
    else:
        injected = _default_deck_to_inject(canonical, sub_argv, deck_flag)
        if injected is not None:
            sub_argv = [injected[0], injected[1], *sub_argv]

    debug_tracebacks = _debug_tracebacks_enabled(args)

    try:
        if canonical == "migrate":
            return _run_migrate(sub_argv)

        # Preserve console-script identity so runtime.renames.main_program() and
        # refuse_old_cli_flags() match `lorrax-<canonical>` / `python -m <mod_name>`.
        prev_argv = list(sys.argv)
        renames_mod = importlib.import_module("runtime.renames")
        prev_prog = renames_mod.set_active_program(mod_name)
        sys.argv = [f"lorrax-{canonical}", *sub_argv]
        try:
            if canonical not in ("qe2wfn", "migrate", "doctor"):
                if (not os.environ.get("LORRAX_RUNTIME_LOG")
                        and "pytest" not in sys.modules
                        and not os.environ.get("PYTEST_CURRENT_TEST")):
                    try:
                        if os.access(os.getcwd(), os.W_OK):
                            os.environ["LORRAX_RUNTIME_LOG"] = os.path.abspath(
                                os.path.join("tmp", "lorrax_runtime.log"))
                    except OSError:
                        pass
                prepare_launch_environment()
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr)
            rc = fn() if (mod_name == "psp.run_nscf" and attr == "main") else fn(sub_argv)
            return 0 if rc is None else int(rc)
        finally:
            renames_mod.set_active_program(prev_prog)
            sys.argv = prev_argv
    except Exception as exc:
        if debug_tracebacks or not _is_user_facing_error(exc):
            raise
        print(_format_user_error(exc), file=sys.stderr, flush=True)
        return 2


cli_main = main
