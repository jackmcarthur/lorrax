"""AST lint: forbid runtime modules from importing standalone CLI drivers.

Why this exists
---------------
During the Wave 6 pruning pass (Memo §4), ``bandstructure.htransform`` lost its
legacy ``fh_interp`` re-exports and standalone CLI entrypoints were separated
from library modules. Importing a CLI driver (``gw.gw_jax``, ``bse.bse_jax``,
``bandstructure.htransform``, ``*_cli``, ``postprocess.*``, ``psp.run_*``, ...)
from a runtime library module pulls driver/argparse/entry-point side effects
into library code and re-creates dead re-export hubs.

Two tiers are enforced across all runtime library packages
(``gw``, ``bse``, ``isdf``, ``common``, ``centroid``, ``file_io``, ``solvers``,
``mixing``, ``runtime`` — excluding the CLI entrypoints themselves):

1. **Hard ban (top-level AND function-scoped)**: no runtime module may import
   any standalone CLI entrypoint (``*_cli``, ``gw.gw_jax``, ``bse.bse_jax``,
   ``bandstructure.htransform``, ``gw.plane_wave_pipeline``,
   ``bse.dump_window_dipoles``, ``postprocess.*``, ``tdagw.*``,
   ``psp.run_*``, ``psp.kpm_dos``, ``psp.orbital_magnetization``).
2. **Shrinking ratchet on dual-role CLI/utility modules**
   (``bse.exciton_bands``, ``gw.kin_ion_io``, ``psp.get_DFT_mtxels``,
   ``psp.get_dipole_mtxels``): zero top-level imports are allowed anywhere, and
   only the exact audited function-scoped lazy imports listed in
   ``_LEGACY_LAZY_CLI_RATCHET`` may remain until those helpers are extracted.

Runs standalone (``python3 tools/lint/test_runtime_cli_imports.py``), under
``pytest``, and via ``tools/lint/test_layering.py`` inside
``bash tools/release_check.sh``.
"""
from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "src"

#: Runtime packages governed by this lint.
_RUNTIME_PACKAGES = frozenset({
    "gw", "bse", "isdf", "common", "centroid",
    "file_io", "solvers", "mixing", "runtime",
})

#: Standalone CLI drivers that NO runtime library module may ever import
#: (neither at module top level nor lazily inside a function).
_BANNED_CLI_MODULES = frozenset({
    "bandstructure.htransform",
    "gw.gw_jax",
    "gw.downfold_cli",
    "gw.epsmat_cli",
    "gw.plane_wave_pipeline",
    "bse.bse_jax",
    "bse.bsemat_cli",
    "bse.dump_window_dipoles",
    "centroid.kmeans_cli",
    "postprocess.rotate_wfn_to_qp",
    "psp.kpm_dos",
    "psp.orbital_magnetization",
    "psp.run_dense_h",
    "psp.run_nscf",
    "psp.run_sternheimer",
    "tdagw.kernel_export",
    "tdagw.tdgw_bridge",
    "tdagw.tdgw_jax",
})

#: Dual-role CLI scripts that still hold legacy helpers imported lazily inside
#: a handful of functions. Zero top-level imports allowed; lazy imports are
#: locked to the exact shrinking ratchet below.
_DUAL_ROLE_CLI_MODULES = frozenset({
    "bse.exciton_bands",
    "gw.kin_ion_io",
    "psp.get_DFT_mtxels",
    "psp.get_dipole_mtxels",
})

#: Shrinking ratchet: ``(runtime_module, target_cli_module) -> max_lazy_edges``.
#: Never increase a count or add a new entry; delete entries once extracted.
_LEGACY_LAZY_CLI_RATCHET: dict[tuple[str, str], int] = {
    ("bse.bse_densify", "bse.exciton_bands"): 1,
    ("common.mtxel_sweep", "psp.get_DFT_mtxels"): 3,
    ("file_io.restart_bundle", "psp.get_dipole_mtxels"): 2,
    ("gw.cd.sigma", "gw.kin_ion_io"): 1,
    ("gw.dynamic_sigma", "gw.kin_ion_io"): 1,
    ("gw.efermi", "psp.get_DFT_mtxels"): 1,
    ("gw.gw_init", "psp.get_DFT_mtxels"): 1,
    ("gw.qsgw_head", "psp.get_dipole_mtxels"): 1,
    ("gw.sc_iteration", "psp.get_DFT_mtxels"): 4,
}


def _module_name(path: pathlib.Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_banned_cli(mod: str) -> bool:
    if mod in _BANNED_CLI_MODULES:
        return True
    last = mod.rsplit(".", 1)[-1]
    if last.endswith("_cli"):
        return True
    top = mod.split(".", 1)[0]
    return top in ("postprocess", "tdagw")


def _tracked_src_python_files() -> list[pathlib.Path]:
    out = subprocess.check_output(
        ["git", "-C", str(REPO), "ls-files", "src/*.py", "src/**/*.py"],
        text=True,
    )
    return [REPO / p for p in out.splitlines() if p.endswith(".py") and (REPO / p).is_file()]


def scan_source_for_cli_imports(
    source: str,
    mod: str,
    *,
    is_pkg_init: bool = False,
) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, target_mod, scope)]`` for every CLI import in ``source``.

    ``scope`` is ``"top"`` (module/class top level) or ``"lazy"`` (inside a function).
    """
    tree = ast.parse(source, filename=mod)
    pkg = mod if is_pkg_init else (mod.rsplit(".", 1)[0] if "." in mod else "")
    hits: list[tuple[int, str, str]] = []

    def _record_if_cli(lineno: int, target: str, in_fn: bool) -> None:
        if _is_banned_cli(target) or target in _DUAL_ROLE_CLI_MODULES:
            hits.append((lineno, target, "lazy" if in_fn else "top"))

    def _walk(node: ast.AST, in_fn: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.iter_child_nodes(node):
                _walk(child, True)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                _record_if_cli(node.lineno, alias.name, in_fn)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level > 0:
                parts = pkg.split(".") if pkg else []
                keep = len(parts) - (node.level - 1)
                prefix = ".".join(parts[:max(keep, 0)])
                target = f"{prefix}.{base}" if (prefix and base) else (prefix or base)
            else:
                target = base
            if _is_banned_cli(target) or target in _DUAL_ROLE_CLI_MODULES:
                _record_if_cli(node.lineno, target, in_fn)
            else:
                for alias in node.names:
                    cand = f"{target}.{alias.name}" if target else alias.name
                    _record_if_cli(node.lineno, cand, in_fn)
        for child in ast.iter_child_nodes(node):
            _walk(child, in_fn)

    _walk(tree, False)
    return hits


def check_runtime_cli_imports() -> list[str]:
    """Audit all tracked runtime modules under ``src/`` and return violation messages."""
    violations: list[str] = []
    lazy_counts: dict[tuple[str, str], int] = {}

    for path in _tracked_src_python_files():
        mod = _module_name(path)
        top_pkg = mod.split(".", 1)[0]
        if top_pkg not in _RUNTIME_PACKAGES:
            continue
        if _is_banned_cli(mod) or mod in _DUAL_ROLE_CLI_MODULES:
            continue
        source = path.read_text(encoding="utf-8")
        hits = scan_source_for_cli_imports(source, mod, is_pkg_init=(path.name == "__init__.py"))
        for lineno, target, scope in hits:
            if _is_banned_cli(target):
                violations.append(
                    f"{mod}:{lineno} ({scope}) imports banned standalone CLI module {target!r}"
                )
            elif scope == "top":
                violations.append(
                    f"{mod}:{lineno} (top-level) imports dual-role CLI module {target!r}"
                )
            else:
                key = (mod, target)
                lazy_counts[key] = lazy_counts.get(key, 0) + 1

    for key, count in sorted(lazy_counts.items()):
        allowed = _LEGACY_LAZY_CLI_RATCHET.get(key, 0)
        if count > allowed:
            violations.append(
                f"{key[0]} has {count} lazy import(s) of {key[1]!r} (ratchet allows {allowed})"
            )
    for key, allowed in sorted(_LEGACY_LAZY_CLI_RATCHET.items()):
        actual = lazy_counts.get(key, 0)
        if actual < allowed:
            violations.append(
                f"ratchet entry {key} allows {allowed} lazy import(s) but only {actual} exist — tighten ratchet"
            )
    return violations


def test_no_runtime_to_cli_imports():
    violations = check_runtime_cli_imports()
    assert not violations, "Runtime-to-CLI import violations:\n  " + "\n  ".join(violations)


def test_scanner_catches_banned_and_top_level_cli_imports():
    bad_top = "from bandstructure.htransform import f_transform_eigs\n"
    hits = scan_source_for_cli_imports(bad_top, "gw.dummy")
    assert hits == [(1, "bandstructure.htransform", "top")], hits

    bad_lazy = "def f():\n    import gw.gw_jax\n"
    hits2 = scan_source_for_cli_imports(bad_lazy, "gw.dummy")
    assert hits2 == [(2, "gw.gw_jax", "lazy")], hits2

    bad_rel = "from . import downfold_cli\n"
    hits3 = scan_source_for_cli_imports(bad_rel, "gw.dummy")
    assert hits3 == [(1, "gw.downfold_cli", "top")], hits3

    ok_lib = "from bandstructure.fh_interp import f_transform_eigs\n"
    assert scan_source_for_cli_imports(ok_lib, "gw.dummy") == []


def _main() -> int:
    failures: list[str] = []
    for name, fn in (
        ("test_no_runtime_to_cli_imports", test_no_runtime_to_cli_imports),
        ("test_scanner_catches_banned_and_top_level_cli_imports",
         test_scanner_catches_banned_and_top_level_cli_imports),
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"FAIL {name} — {type(exc).__name__}: {exc}")
            print(failures[-1])
        else:
            print(f"ok   {name}")
    print(f"\n{2 - len(failures)}/2 passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
