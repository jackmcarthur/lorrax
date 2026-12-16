"""Unified ``lorrax <subcommand>`` command-line dispatcher.

Pure stdlib at import time so ``lorrax --help`` and login-node subcommands
respond immediately without touching JAX, HDF5, or native FFI libraries.
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Sequence

#: Canonical subcommands: name -> (module, entry_callable, description, default_deck_flag).
#: ``default_deck_flag`` is ``"-i"`` for drivers that accept ``-i lorrax.toml`` when
#: invoked without an explicit deck argument in a directory containing ``lorrax.toml``.
SUBCOMMANDS: dict[str, tuple[str, str, str, str | None]] = {
    "gw": ("gw.gw_jax", "cli_main", "Run GW (G0W0 / QSGW / COHSEX / HF)", "-i"),
    "bse": ("bse.bse_jax", "cli_main", "Solve BSE (TDA / full BSE / Haydock absorption)", "-i"),
    "bands": ("bandstructure.htransform", "cli_main", "Interpolate band structure / fine-grid WFNs", "-i"),
    "exciton-bands": ("bse.exciton_bands", "cli_main", "Compute finite-Q exciton dispersion", "-i"),
    "interp-points": ("centroid.kmeans_cli", "cli_main", "Select & Coulomb-refine ISDF interpolation points", None),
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
    "migrate": ("cli", "_run_migrate", "Convert legacy [cohsex] INI deck to lorrax.toml", None),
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


def _should_inject_default_deck(sub_argv: Sequence[str], deck_flag: str | None) -> bool:
    """True when ``lorrax.toml`` exists in CWD and caller omitted ``-i``/``--input``/``--help``."""
    if not deck_flag:
        return False
    for tok in sub_argv:
        head = tok.split("=", 1)[0]
        if head in ("-h", "--help", "-i", "--input", "--print-schema"):
            return False
    return os.path.isfile("lorrax.toml")


def _format_help() -> str:
    lines = [
        "usage: lorrax <command> [args ...]",
        "",
        "LORRAX — Low-scaling Real-space Real-Axis eXcited state package",
        "",
        "Core workflow commands (default to -i lorrax.toml when present in CWD):",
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
        description="Convert a legacy [cohsex] INI deck into a unified lorrax.toml deck.",
    )
    p.add_argument("input", help="Path to legacy INI input deck")
    p.add_argument("-o", "--output", default="lorrax.toml",
                   help="Output TOML path (default: lorrax.toml)")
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
    elif _should_inject_default_deck(sub_argv, deck_flag):
        sub_argv = [str(deck_flag), "lorrax.toml", *sub_argv]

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
