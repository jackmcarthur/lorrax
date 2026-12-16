"""Unified ``lorrax doctor`` CLI implementation (pure stdlib at import time).

Inspects the local Python environment, LORRAX checkout/install state, detected
accelerator device nodes, cache root, and native FFI libraries without touching
JAX, NumPy, or HDF5.  When an input deck is provided (``-i`` / ``--deck``) or
auto-discovered in the current working directory (``lorrax.in`` / ``lorrax.toml``
unless ``--env-only`` is passed), delegates in-process deck preflight to
:mod:`lxkit.deck_doctor` without ever allocating Slurm nodes.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from typing import Any, Sequence


def _discover_source_root(explicit: str | None = None) -> Path | None:
    """Locate the active LORRAX source checkout, or ``None`` if unavailable."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for env_key in ("LORRAX_CHECKOUT", "LORRAX_ROOT"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            candidates.append(Path(raw).expanduser())
    here = Path(__file__).resolve()
    # services/lxkit/src/lxkit/cli.py -> parents[4] is the monorepo root.
    if len(here.parents) >= 5:
        candidates.append(here.parents[4])
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry)
        if p.name == "src":
            candidates.append(p.parent)
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if (resolved / "src" / "runtime" / "__init__.py").is_file():
            return resolved
    return None


def _git_summary(source_root: Path | None) -> dict[str, Any]:
    """Best-effort commit and dirty-tracked status for ``source_root``."""
    if source_root is None:
        return {"root": None, "commit": None, "dirty_tracked": None}
    commit: str | None = None
    dirty: bool | None = None
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(source_root), "status", "--porcelain", "--untracked-files=no"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "root": str(source_root),
        "commit": commit,
        "dirty_tracked": dirty,
    }


def _lorrax_version(source_root: Path | None = None) -> str:
    """Return active LORRAX version (checkout ``pyproject.toml`` first, else installed dist)."""
    if source_root is not None:
        pyproject = source_root / "pyproject.toml"
        if pyproject.is_file():
            import tomllib

            try:
                data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                ver = str(data.get("project", {}).get("version", "")).strip()
                if ver:
                    return ver
            except (OSError, ValueError):
                pass
    from importlib import metadata as _meta

    try:
        return str(_meta.version("lorrax"))
    except (ImportError, ValueError, OSError, KeyError, _meta.PackageNotFoundError):
        return "unknown"


def _ffi_leg_status(env_var: str, default_rel: str, source_root: Path | None) -> dict[str, Any]:
    """Check presence of one native FFI shared library without loading it."""
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        path = Path(env_val).expanduser()
        source = f"env:{env_var}"
    elif source_root is not None:
        path = source_root / default_rel
        source = "checkout"
    else:
        return {
            "path": None,
            "source": "unresolved",
            "present": False,
            "closure_manifest": False,
            "verified_stamp": False,
        }
    exists = path.is_file()
    closure = Path(f"{path}.closure.json").is_file() if exists else False
    verified = Path(f"{path}.verified").is_file() if exists else False
    return {
        "path": str(path),
        "source": source,
        "present": exists,
        "closure_manifest": closure,
        "verified_stamp": verified,
    }


def _collect_env_report(source_root: Path | None) -> dict[str, Any]:
    """Collect login-safe environment, Python, checkout, and FFI summary."""
    from .cache import user_cache_root
    from .legs import accelerator_legs, leg_device_present

    detected = [leg.key for leg in accelerator_legs() if leg_device_present(leg)]
    cache_root = str(user_cache_root())

    env_snapshot = {
        "NERSC_HOST": os.environ.get("NERSC_HOST") or None,
        "LMOD_SYSTEM_NAME": os.environ.get("LMOD_SYSTEM_NAME") or None,
        "LORRAX_SITE_PROFILE": os.environ.get("LORRAX_SITE_PROFILE") or None,
        "LORRAX_PREFIX": os.environ.get("LORRAX_PREFIX") or None,
        "LORRAX_RUNTIME": os.environ.get("LORRAX_RUNTIME") or None,
        "LORRAX_IMAGE_ROOT": os.environ.get("LORRAX_IMAGE_ROOT") or None,
        "LORRAX_CACHE_ROOT": os.environ.get("LORRAX_CACHE_ROOT") or None,
        "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS") or None,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ROCR_VISIBLE_DEVICES": os.environ.get("ROCR_VISIBLE_DEVICES"),
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
    }

    ffi = {
        "host": _ffi_leg_status(
            "LORRAX_FFI_HOST_SO",
            "src/ffi/cpp/build_host/liblorrax_ffi_host.so",
            source_root,
        ),
        "cuda": _ffi_leg_status(
            "LORRAX_FFI_SO",
            "src/ffi/cpp/build/liblorrax_ffi.so",
            source_root,
        ),
        "rocm": _ffi_leg_status(
            "LORRAX_FFI_ROCM_SO",
            "src/ffi/cpp/build_rocm/liblorrax_ffi_rocm.so",
            source_root,
        ),
    }

    return {
        "lorrax_version": _lorrax_version(source_root),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "virtual_env": os.environ.get("VIRTUAL_ENV") or None,
        },
        "host": {
            "hostname": socket.gethostname(),
            "system": platform.system(),
            "machine": platform.machine(),
            "device_nodes": sorted(detected),
        },
        "checkout": _git_summary(source_root),
        "cache_root": cache_root,
        "env": env_snapshot,
        "ffi": ffi,
    }


def _find_cwd_deck() -> tuple[str | None, str | None]:
    """Locate ``lorrax.in`` or ``lorrax.toml`` in CWD.

    Returns ``(deck_path, error_message)``.
    """
    has_in = os.path.isfile("lorrax.in")
    has_toml = os.path.isfile("lorrax.toml")
    if has_in and has_toml:
        return None, (
            "both 'lorrax.in' and 'lorrax.toml' exist in the current directory; "
            "pass `-i <path>` / `--deck <path>` explicitly or `--env-only`."
        )
    if has_in:
        return "lorrax.in", None
    if has_toml:
        return "lorrax.toml", None
    return None, None


def _format_env_text(report: dict[str, Any]) -> str:
    py = report["python"]
    host = report["host"]
    chk = report["checkout"]
    env = report["env"]
    ffi = report["ffi"]

    commit_str = chk["commit"][:12] if chk["commit"] else "unknown"
    if chk["dirty_tracked"] is True:
        commit_str += " (dirty)"
    elif chk["dirty_tracked"] is False:
        commit_str += " (clean)"

    devices = ", ".join(host["device_nodes"]) if host["device_nodes"] else "none (CPU / login node)"
    lines = [
        f"LORRAX doctor (v{report['lorrax_version']})",
        f"  Python      : {py['version']} ({py['executable']})",
        f"  Virtualenv  : {py['virtual_env'] or 'none'}",
        f"  Host        : {host['hostname']} ({host['system']} {host['machine']})",
        f"  GPU devices : {devices}",
        f"  Checkout    : {chk['root'] or 'unresolved'} [{commit_str}]",
        f"  Cache root  : {report['cache_root']}",
    ]
    if env["LORRAX_PREFIX"] or env["LORRAX_RUNTIME"]:
        lines.append(
            f"  Install     : prefix={env['LORRAX_PREFIX'] or 'unset'} "
            f"runtime={env['LORRAX_RUNTIME'] or 'unset'}"
        )
    if env["JAX_PLATFORMS"]:
        lines.append(f"  JAX_PLATFORMS: {env['JAX_PLATFORMS']}")
    lines.append("  Native FFI  :")
    for leg_name in ("host", "cuda", "rocm"):
        info = ffi[leg_name]
        if info["present"]:
            flags = []
            if info["closure_manifest"]:
                flags.append("closure")
            if info["verified_stamp"]:
                flags.append("verified")
            suffix = f" ({', '.join(flags)})" if flags else ""
            lines.append(f"    {leg_name:<4} : OK      {info['path']}{suffix}")
        else:
            lines.append(f"    {leg_name:<4} : absent  {info['path'] or 'n/a'}")
    return "\n".join(lines)


def _run_deck_validation(
    deck_path: str,
    source_root: Path | None,
    *,
    nodes: int,
    gpus_per_node: int,
    ranks: int,
    site_gpus_per_node: int,
    gpu: bool,
    capture: bool,
) -> tuple[int, dict[str, Any]]:
    """Run ``lxkit.deck_doctor.inspect_deck`` in-process (never allocates nodes)."""
    if source_root is None:
        msg = (
            "cannot locate LORRAX source checkout (src/runtime/__init__.py); "
            "pass --source-root or export LORRAX_CHECKOUT"
        )
        if not capture:
            print(f"DECK_DOCTOR_REFUSED LX-DECK-SOURCE\n  got  : {msg}", file=sys.stderr)
        return 2, {"path": str(Path(deck_path).expanduser()), "ok": False, "error": msg, "output": []}

    deck_doctor = importlib.import_module("lxkit.deck_doctor")
    ns = argparse.Namespace(
        deck=deck_path,
        source_root=str(source_root),
        nodes=int(nodes),
        gpus_per_node=int(gpus_per_node),
        ranks=int(ranks),
        site_gpus_per_node=int(site_gpus_per_node),
        gpu=bool(gpu),
    )

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    error_text: str | None = None

    ctx_out = contextlib.redirect_stdout(out_buf) if capture else contextlib.nullcontext()
    ctx_err = contextlib.redirect_stderr(err_buf) if capture else contextlib.nullcontext()
    with ctx_out, ctx_err:
        try:
            deck_doctor.inspect_deck(ns)
        except deck_doctor.DeckDoctorError as exc:
            rc = 2
            error_text = str(exc)
            if not capture:
                deck_doctor._print_refusal(exc)
        except Exception as exc:  # noqa: BLE001 — validator owns its refusal text
            rc = 2
            wrapped = deck_doctor.DeckDoctorError(
                "LX-DECK-VALIDATION",
                f"{type(exc).__name__}: {exc}",
                "a strict, internally consistent deck and authenticated inputs",
                "apply the source validator's named fix above, then rerun doctor",
            )
            error_text = str(wrapped)
            if not capture:
                deck_doctor._print_refusal(wrapped)

    payload: dict[str, Any] = {
        "path": str(Path(deck_path).expanduser().resolve()),
        "ok": rc == 0,
        "gpu_probe": bool(gpu),
    }
    if capture:
        payload["output"] = out_buf.getvalue().splitlines()
        if err_buf.getvalue():
            payload["stderr"] = err_buf.getvalue().splitlines()
    if error_text is not None:
        payload["error"] = error_text
    return rc, payload


def _build_doctor_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lorrax doctor",
        add_help=False,
        description=(
            "Inspect the LORRAX environment, Python/checkout state, and native FFI "
            "libraries, and optionally validate an input deck in-process (never "
            "allocates Slurm nodes)."
        ),
    )
    parser.add_argument("-h", "--help", action="store_true", help="Show this help message and exit.")
    parser.add_argument(
        "-i", "--input",
        dest="input",
        default=None,
        metavar="DECK",
        help="Path to a LORRAX input deck (lorrax.in / lorrax.toml / legacy INI) to validate.",
    )
    parser.add_argument(
        "--deck",
        dest="deck",
        default=None,
        metavar="DECK",
        help="Alias for -i/--input.",
    )
    parser.add_argument(
        "--env-only",
        action="store_true",
        help="Print only the environment/FFI/Python/checkout summary; skip CWD deck auto-detection.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="When validating a deck, run a live single-GPU device/provider probe (default: CPU login-safe).",
    )
    parser.add_argument(
        "--source-root",
        default=None,
        metavar="DIR",
        help="Explicit LORRAX source checkout root (default: auto-detected).",
    )
    parser.add_argument("--nodes", type=int, default=1, help="Science node count to inspect (default: 1).")
    parser.add_argument("--gpus-per-node", type=int, default=4, help="Science GPUs per node (default: 4).")
    parser.add_argument("--ranks", type=int, default=4, help="Science MPI rank count (default: 4).")
    parser.add_argument(
        "--site-gpus-per-node",
        type=int,
        default=4,
        help="Site hardware GPUs per node (default: 4).",
    )
    return parser


def _run_doctor(argv: Sequence[str]) -> int:
    parser = _build_doctor_parser()
    ns = parser.parse_args(list(argv))
    if ns.help:
        parser.print_help()
        return 0

    if ns.input and ns.deck and ns.input != ns.deck:
        parser.error(f"conflicting deck paths: -i/--input={ns.input!r} vs --deck={ns.deck!r}")
    explicit_deck = ns.input or ns.deck
    if explicit_deck and ns.env_only:
        parser.error("cannot combine --env-only with -i/--input/--deck")

    source_root = _discover_source_root(ns.source_root)
    report = _collect_env_report(source_root)

    deck_path: str | None = explicit_deck
    if deck_path is None and not ns.env_only:
        deck_path, cwd_err = _find_cwd_deck()
        if cwd_err is not None:
            if ns.json:
                report["ok"] = False
                report["deck"] = {"path": None, "ok": False, "error": cwd_err}
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                print(_format_env_text(report))
                print(f"lorrax doctor: {cwd_err}", file=sys.stderr)
            return 2

    if deck_path is None:
        report["ok"] = True
        report["deck"] = None
        if ns.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(_format_env_text(report))
            print("  Deck        : none (pass -i <deck> or run in a directory with lorrax.in)")
        return 0

    if not ns.json:
        print(_format_env_text(report))
        print("")

    rc, deck_info = _run_deck_validation(
        deck_path,
        source_root,
        nodes=ns.nodes,
        gpus_per_node=ns.gpus_per_node,
        ranks=ns.ranks,
        site_gpus_per_node=ns.site_gpus_per_node,
        gpu=ns.gpu,
        capture=ns.json,
    )
    report["ok"] = rc == 0
    report["deck"] = deck_info
    if ns.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    return rc


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``lorrax doctor`` (and ``python -m lxkit.cli``)."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens and tokens[0] == "doctor":
        return _run_doctor(tokens[1:])
    if tokens and tokens[0] in ("help",):
        if len(tokens) >= 2 and tokens[1] == "doctor":
            return _run_doctor(["--help"])
        return _run_doctor(["--help"])
    return _run_doctor(tokens)


if __name__ == "__main__":
    raise SystemExit(main())
