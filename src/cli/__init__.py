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

#: Canonical subcommands: name -> (module, entry_callable, description, default_deck_flag).
#: ``default_deck_flag`` is ``"-i"`` for drivers that accept ``-i lorrax.in`` (or ``lorrax.toml``)
#: when invoked without an explicit deck argument in a directory containing one.
SUBCOMMANDS: dict[str, tuple[str, str, str, str | None]] = {
    "gw": ("gw.gw_jax", "cli_main", "Run GW (G0W0 / QSGW / COHSEX / HF)", "-i"),
    "bse": ("bse.bse_jax", "cli_main", "Solve BSE (TDA / full BSE / Haydock absorption)", "-i"),
    "bands": ("bandstructure.htransform", "cli_main", "Interpolate band structure / fine-grid WFNs", "-i"),
    "exciton-bands": ("bse.exciton_bands", "cli_main", "Compute finite-Q exciton dispersion", "-i"),
    "interp-points": ("centroid.kmeans_cli", "cli_main", "Select & Coulomb-refine ISDF interpolation points", "-i"),
    "onebody": ("psp.get_onebody_mtxels", "cli_main", "Build onebody.h5 (kin_ion + dipole + Berry links)", "-i"),
    "downfold": ("gw.downfold_cli", "cli_main", "Downfold GW interactions to a compact BSE basis", "-i"),
    "qe2wfn": ("file_io.qe2wfn", "cli_main", "Convert Quantum ESPRESSO save directory to WFN.h5", None),
    "kin-ion": ("gw.kin_ion_io", "cli_main", "Build kinetic + ionic Hamiltonian matrix elements", "-i"),
    "dipole": ("psp.get_dipole_mtxels", "cli_main", "Build velocity dipole & Berry link matrix elements", "-i"),
    "epsmat": ("gw.epsmat_cli", "cli_main", "Export/project BerkeleyGW eps0mat.h5 / epsmat.h5", "-i"),
    "bsemat": ("bse.bsemat_cli", "cli_main", "Export BerkeleyGW bsemat.h5", "-i"),
    "rotate-wfn": ("postprocess.rotate_wfn_to_qp", "cli_main", "Rotate WFN.h5 into WFN_qp.h5", None),
    "tdgw": ("tdagw.tdgw_jax", "cli_main", "Run real-time TD-aGW propagation", None),
    "chain": ("runtime.chain", "main", "Run multiple LORRAX stages in one process", "-i"),
    "doctor": ("lxkit.cli", "main", "Inspect environment or validate a LORRAX deck", None),
    "migrate": ("cli", "_run_migrate", "Convert legacy [cohsex] INI deck to lorrax.in", None),
}

#: Friendly aliases mapping to canonical keys in :data:`SUBCOMMANDS`.
ALIASES: dict[str, str] = {
    "centroids": "interp-points",
    "htransform": "bands",
    "prep": "onebody",
}


def resolve_subcommand(name: str) -> tuple[str, str, str, str | None]:
    """Resolve a subcommand or alias into ``(canonical, module, attr, deck_flag)``."""
    key = str(name).strip().lower()
    canonical = ALIASES.get(key, key)
    if canonical not in SUBCOMMANDS:
        known = ", ".join(sorted(SUBCOMMANDS))
        raise SystemExit(
            f"lorrax: unknown subcommand {name!r}.\n"
            f"Available commands: {known}\n"
            "Run `lorrax --help` for details."
        )
    mod, attr, _desc, deck_flag = SUBCOMMANDS[canonical]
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
        "Core workflow commands (default to -i lorrax.in when present in CWD; lorrax.toml also accepted):",
    ]
    core = ("qe2wfn", "interp-points", "onebody", "gw", "downfold", "bse", "bands", "exciton-bands")
    other = tuple(k for k in SUBCOMMANDS if k not in core)
    for k in core:
        lines.append(f"  {k:<16} {SUBCOMMANDS[k][2]}")
    lines.append("")
    lines.append("Utilities & interoperability:")
    for k in other:
        lines.append(f"  {k:<16} {SUBCOMMANDS[k][2]}")
    lines.append("")
    lines.append("Aliases: centroids -> interp-points, htransform -> bands, prep -> onebody")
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
        from importlib import metadata as _meta
        try:
            ver = _meta.version("lorrax")
        except Exception:
            ver = "0.1.0"
        print(f"lorrax {ver}")
        return 0

    canonical, mod_name, attr, deck_flag = resolve_subcommand(args[0])
    sub_argv = list(args[1:])
    if canonical == "doctor":
        sub_argv = ["doctor", *sub_argv]
    else:
        injected = _default_deck_to_inject(canonical, sub_argv, deck_flag)
        if injected is not None:
            sub_argv = [injected[0], injected[1], *sub_argv]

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
            prepare_launch_environment()
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, attr)
        rc = fn(sub_argv)
        return 0 if rc is None else int(rc)
    finally:
        renames_mod.set_active_program(prev_prog)
        sys.argv = prev_argv


cli_main = main
