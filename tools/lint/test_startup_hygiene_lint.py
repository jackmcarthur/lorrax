"""AST lint gate: cold-startup & import-hygiene invariants (Waves 0-19.5).

Guards every concrete startup-latency regression fixed across Waves 0-19.5:

1. **No module-level ``initialize_communicator_stack()`` outside ratcheted CLI drivers**:
   importing a library/helper or new CLI module must never spin up JAX/NCCL/mesh at
   import time (existing legacy CLI drivers such as ``src/bse/bse_jax.py`` carry an
   explicit upper-bound ratchet pointing to the 1.0 fix).
2. **Lazy ``__init__.py`` hubs (PEP 562 ``__getattr__``)**:
   zero top-level ``jax``/``h5py``/``scipy``/``numpy`` imports in any package
   ``__init__.py`` under ``src/`` or ``services/*/src/``; ``src/common/__init__.py``,
   ``src/file_io/__init__.py``, ``services/vcoul/src/vcoul/__init__.py`` and all
   currently-clean (or new) package ``__init__.py`` files must never add eager
   top-level submodule re-exports.
3. **No ``multihost_utils.process_allgather``**:
   strictly zero in startup/runtime/ffi/lxkit; zero new call/import sites anywhere
   else in ``src/`` or ``services/*/src/`` (outside the sanctioned collective owner
   ``src/common/collectives.py`` and the shrinking legacy non-startup ratchet).
   Host metadata gathers must use ``common.collectives.all_gather_processes`` (JAX
   coordination KV store) to avoid extra NCCL cliques and startup XLA compiles.
4. **No ``importlib.invalidate_caches()`` in loops & no ``packages_distributions()``**:
   never call ``invalidate_caches()`` inside ``for``/``while`` loops; never call
   ``importlib.metadata.packages_distributions()`` in ``src/runtime/`` or
   ``services/lxkit/`` (nor anywhere else under ``src/`` / ``services/*/src/``).
5. **No blocking ``.wait(...)`` on background staging threads**:
   ``src/ffi/fft.py::stage_nvrtc_headers`` and ``src/runtime/__init__.py`` must
   never block startup with ``.wait(...)`` on background header-staging threads.
6. **Compile-cache ordering invariant**:
   ``src/runtime/__init__.py::initialize_communicator_stack`` must call
   ``ensure_jax_compile_cache()`` strictly BEFORE ``prepare_mesh()`` so
   ``nccl_warmup()`` JITs hit the persistent cache instead of cold-compiling.
7. **No top-level eager ``numpy``/``scipy``/``jax``/``h5py`` in CLI pre-runtime modules**:
   ``src/centroid/count_rule.py``, ``src/bse/bse_deck.py``, every ``src/runtime/*.py``
   (including ``src/runtime/cli_seam.py``), and every CLI driver above its
   ``initialize_communicator_stack()`` call must remain free of heavy imports.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_startup_hygiene_lint.py``) and under ``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Heavy third-party stacks forbidden at top level in ``__init__.py`` and pre-runtime CLI modules.
_HEAVY_TOP_LEVEL = frozenset({"jax", "h5py", "scipy", "numpy"})

#: Python stdlib module names (fallback set covers Python < 3.10 login nodes).
_STDLIB_NAMES: frozenset[str] = frozenset(
    getattr(sys, "stdlib_module_names", (
        "__future__", "argparse", "atexit", "collections", "contextlib", "ctypes",
        "dataclasses", "enum", "functools", "gc", "importlib", "inspect", "io",
        "itertools", "json", "logging", "math", "os", "pathlib", "re", "shlex",
        "shutil", "socket", "sqlite3", "subprocess", "sys", "tempfile", "threading",
        "time", "tomllib", "typing", "urllib", "warnings", "weakref",
    ))
) | frozenset({"__future__"})

#: Driver packages required by ``test_runtime_first.py`` to ``import runtime`` first.
_DRIVER_PACKAGE_INITS = frozenset({
    "src/bandstructure/__init__.py",
    "src/bse/__init__.py",
    "src/centroid/__init__.py",
    "src/gw/__init__.py",
})

#: Core lazy package hubs pinned to PEP 562 ``__getattr__`` with zero eager re-exports.
_PINNED_LAZY_HUBS = frozenset({
    "src/common/__init__.py",
    "src/file_io/__init__.py",
    "services/vcoul/src/vcoul/__init__.py",
    "services/distrib_la/src/distrib_la/__init__.py",
    "services/symmetry_maps/src/symmetry_maps/__init__.py",
    "services/lxkit/src/lxkit/__init__.py",
})

#: Upper-bound ratchet for existing CLI drivers that still call
#: ``initialize_communicator_stack()`` at module scope (1.0 migration complete:
#: all 13 legacy CLI drivers now initialize inside ``main()`` / ``_ensure_runtime()``).
#: NEVER add any module here — zero module-level runtime init is now permanent.
_LEGACY_MODULE_LEVEL_RUNTIME_DRIVERS: dict[str, int] = {}

#: Upper-bound ratchet for legacy ``__init__.py`` files that still carry eager
#: top-level submodule re-exports (counts may only shrink toward 0).
#: ``src/runtime/__init__.py`` imports only stdlib-only relative startup helpers.
_LEGACY_EAGER_INIT_RATCHET: dict[str, int] = {
    "services/minimax/src/minimax/__init__.py": 4,
    "services/wfn_loader/src/wfn_loader/__init__.py": 1,
    "services/zeta_loader/src/zeta_loader/__init__.py": 1,
    "src/isdf/__init__.py": 2,
    "src/psp/radial/__init__.py": 3,
    "src/psp/upf/__init__.py": 2,
    "src/psp/upf/upf_model_2_0_1/__init__.py": 1,
    "src/runtime/__init__.py": 4,
    "src/solvers/__init__.py": 6,
}

#: Sanctioned collective owner wrapping ``process_allgather`` for device-array host gathers.
_PROCESS_ALLGATHER_OWNER = "src/common/collectives.py"

#: Startup-critical prefixes/files where ``process_allgather`` is strictly forbidden (zero ratchet).
_STARTUP_ZERO_ALLGATHER_PREFIXES = (
    "src/runtime/",
    "src/ffi/",
    "services/lxkit/",
    "src/common/jax_compile_cache.py",
)

#: Upper-bound ratchet for remaining legacy non-startup ``process_allgather`` sites.
#: Counts may only shrink toward 0 as callers migrate to ``all_gather_processes``.
_LEGACY_PROCESS_ALLGATHER_RATCHET: dict[str, int] = {
    "services/symmetry_maps/src/symmetry_maps/density_symmetry_check.py": 1,
    "services/vcoul/src/vcoul/bulk_3d.py": 1,
    "src/bse/vq_interp.py": 1,
    "src/centroid/sketch_select.py": 2,
    "src/gw/minimax_screening.py": 1,
    "src/gw/mixed_basis_pair_convolution.py": 1,
    "src/gw/tangential_sectors.py": 2,
}

#: Non-runtime CLI pre-runtime modules imported before ``initialize_communicator_stack()``.
_CLI_PRERUNTIME_FILES = (
    "src/centroid/count_rule.py",
    "src/bse/bse_deck.py",
    "src/gw/downfold_run.py",
)

#: Heavy third-party stacks forbidden at top level repo-wide (Rule 8, Wave 29).
_BANNED_TOP_LEVEL_THIRD_PARTY = frozenset({
    "scipy", "matplotlib", "pandas", "sklearn", "sympy", "PIL",
    "spglib", "ase", "pymatgen", "numba", "lxml", "yaml", "pkg_resources",
})

#: Exact bidirectional ratchet (actual == budget) for remaining legacy top-level heavy-stack imports.
_LEGACY_TOP_LEVEL_HEAVY_STACK_RATCHET: dict[str, int] = {
    "services/minimax/src/minimax/complex_response.py": 2,
    "services/minimax/src/minimax/response_projection.py": 1,
    "services/minimax/src/minimax/solver.py": 2,
    "src/tdagw/keldysh_rational.py": 1,
    "src/tdagw/snapshot_collision.py": 1,
    "src/tdagw/snapshot_screening.py": 1,
}

#: Hot-path subtrees and files where even function-body heavy SciPy imports are sealed (Rule 9).
_HOT_PATH_SCIPY_PREFIXES = (
    "services/vcoul/",
    "services/symmetry_maps/",
    "services/lxkit/",
    "services/minimax/",
    "src/runtime/",
    "src/ffi/",
)
_HOT_PATH_SCIPY_FILES = frozenset({
    "src/gw/efermi.py",
    "src/tdagw/tdgw_io.py",
})
_HOT_PATH_BANNED_SCIPY_MODULES = frozenset({
    "scipy",
    "scipy.stats",
    "scipy.constants",
    "scipy.spatial",
    "scipy.optimize",
    "scipy.linalg",
    "scipy.special",
})
#: Shrinking upper-bound ratchet for ``services/minimax/`` offline solvers only (hot paths are permanently 0).
_LEGACY_HOT_PATH_SCIPY_RATCHET: dict[str, int] = {
    "services/minimax/src/minimax/analytic_box.py": 1,
    "services/minimax/src/minimax/complex_response.py": 2,
    "services/minimax/src/minimax/matsubara_rules.py": 2,
    "services/minimax/src/minimax/response_projection.py": 1,
    "services/minimax/src/minimax/solver.py": 2,
}

#: Stdlib bloat forbidden at top level in ``src/runtime/`` and ``services/lxkit/`` (Rule 10).
_PRERUNTIME_BANNED_STDLIB = frozenset({
    "importlib.metadata",
    "inspect",
    "sqlite3",
    "xml",
    "urllib",
    "email",
    "zipfile",
})

#: Upper-bound ratchet for conditional ``announce_once(..., emit=<var>)`` calls with non-trivial
#: call expressions in the message argument (Rule 11).
_LEGACY_EAGER_ANNOUNCE_ONCE_RATCHET: dict[str, int] = {
    "services/lxkit/src/lxkit/gate.py": 1,
}


def _repo_sources(root: Path = ROOT) -> list[Path]:
    """List tracked Python sources under ``src/`` and ``services/*/src`` via git."""
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files"],
        text=True,
    ).splitlines()
    return [
        root / rel
        for rel in sorted(out)
        if rel.endswith(".py")
        and (rel.startswith("src/") or (rel.startswith("services/") and "/src/" in rel))
        and (root / rel).is_file()
    ]


def _is_main_guard(test: ast.expr) -> bool:
    """True iff ``test`` is ``__name__ == "__main__"`` (or reversed)."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    lhs, rhs = test.left, test.comparators[0]
    pairs = ((lhs, rhs), (rhs, lhs))
    return any(
        isinstance(a, ast.Name) and a.id == "__name__"
        and isinstance(b, ast.Constant) and b.value == "__main__"
        for a, b in pairs
    )


def _is_type_checking_guard(test: ast.expr) -> bool:
    """True iff ``test`` is ``TYPE_CHECKING`` or ``typing.TYPE_CHECKING``."""
    return (
        (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
        or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
    )


def _call_name(node: ast.Call) -> str | None:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return None


def _iter_top_level_exec_nodes(tree: ast.Module):
    """Yield AST nodes executed at module import time (skipping defs, classes, TYPE_CHECKING)."""
    def _walk(node: ast.AST, *, skip_main: bool = False):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.If):
            if _is_type_checking_guard(node.test):
                for stmt in node.orelse:
                    yield from _walk(stmt, skip_main=skip_main)
                return
            if skip_main and _is_main_guard(node.test):
                for stmt in node.orelse:
                    yield from _walk(stmt, skip_main=skip_main)
                return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from _walk(child, skip_main=skip_main)

    for stmt in tree.body:
        yield from _walk(stmt)


# ---------------------------------------------------------------------------
# Rule 1: No module-level initialize_communicator_stack() outside ratcheted drivers
# ---------------------------------------------------------------------------

def scan_module_level_runtime_init(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, snippet)]`` for import-time ``initialize_communicator_stack()`` calls."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    aliases = {"initialize_communicator_stack"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "initialize_communicator_stack" and alias.asname:
                    aliases.add(alias.asname)
    hits: list[tuple[int, str]] = []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.If):
            if _is_main_guard(node.test):
                for stmt in node.orelse:
                    _walk(stmt)
                return
        if isinstance(node, ast.Call) and _call_name(node) in aliases:
            hits.append((node.lineno, lines[node.lineno - 1].strip()))
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for stmt in tree.body:
        _walk(stmt)
    return hits


def test_no_module_level_runtime_init_outside_approved_drivers():
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "initialize_communicator_stack" not in text:
            continue
        hits = scan_module_level_runtime_init(text, rel)
        budget = _LEGACY_MODULE_LEVEL_RUNTIME_DRIVERS.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {snippet}" for ln, snippet in hits)
            violations.append(f"{rel} ({len(hits)} call(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE startup-module-init: got module-level initialize_communicator_stack() outside "
        "approved legacy CLI drivers [" + " | ".join(violations) + "]; "
        "want zero new module-level runtime initializations; "
        "why importing a module must not spin up JAX/NCCL/mesh or pay multi-second cold-start latency; "
        "fix move initialize_communicator_stack() inside main() or an `if __name__ == '__main__':` guard."
    )


# ---------------------------------------------------------------------------
# Rule 2: Lazy __init__.py hubs (PEP 562 __getattr__, no heavy/eager imports)
# ---------------------------------------------------------------------------

def scan_init_eager_imports(
    source: str,
    relpath: str,
    *,
    allow_runtime_import: bool = False,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]], bool]:
    """Return ``(heavy_hits, eager_submod_hits, has_getattr)`` for a package ``__init__.py``."""
    tree = ast.parse(source, filename=relpath)
    heavy_hits: list[tuple[int, str]] = []
    eager_hits: list[tuple[int, str]] = []

    has_getattr = any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__"
        for stmt in tree.body
    )

    for node in _iter_top_level_exec_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _HEAVY_TOP_LEVEL:
                    heavy_hits.append((node.lineno, f"import {alias.name}"))
                elif top not in _STDLIB_NAMES and not (allow_runtime_import and top == "runtime"):
                    eager_hits.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".", 1)[0]
            if node.level == 0 and top in _HEAVY_TOP_LEVEL:
                heavy_hits.append((node.lineno, f"from {node.module} import ..."))
            elif node.level > 0 or (top not in _STDLIB_NAMES and not (allow_runtime_import and top == "runtime")):
                target = ("." * node.level) + (node.module or "")
                eager_hits.append((node.lineno, f"from {target} import ..."))

    return heavy_hits, eager_hits, has_getattr


def test_lazy_package_init_hubs():
    files = [p for p in _repo_sources(ROOT) if p.name == "__init__.py"]
    rels = {p.relative_to(ROOT).as_posix() for p in files}
    missing_pinned = sorted(_PINNED_LAZY_HUBS - rels)
    assert not missing_pinned, (
        f"GATE startup-lazy-init: got missing pinned lazy hub(s) {missing_pinned}; "
        "want all pinned PEP 562 __init__.py hubs present; "
        "why renamed hubs would silently disable coverage; fix update _PINNED_LAZY_HUBS."
    )

    heavy_violations: list[str] = []
    eager_violations: list[str] = []
    missing_getattr: list[str] = []

    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        heavy, eager, has_getattr = scan_init_eager_imports(
            text, rel, allow_runtime_import=(rel in _DRIVER_PACKAGE_INITS),
        )
        if heavy:
            heavy_violations.append(
                f"{rel}: " + ", ".join(f"L{ln} ({imp})" for ln, imp in heavy)
            )
        budget = 0 if rel in _PINNED_LAZY_HUBS else _LEGACY_EAGER_INIT_RATCHET.get(rel, 0)
        if len(eager) > budget:
            eager_violations.append(
                f"{rel} ({len(eager)} eager import(s), budget {budget}): "
                + ", ".join(f"L{ln} ({imp})" for ln, imp in eager)
            )
        if rel in _PINNED_LAZY_HUBS and not has_getattr:
            missing_getattr.append(rel)

    problems = heavy_violations + eager_violations + [
        f"{r}: missing PEP 562 def __getattr__" for r in missing_getattr
    ]
    assert not problems, (
        "GATE startup-lazy-init: got eager/heavy __init__.py import(s) ["
        + " | ".join(problems) + "]; "
        "want PEP 562 __getattr__ lazy hubs with zero top-level jax/h5py/scipy/numpy "
        "and zero new eager submodule re-exports; "
        "why eager __init__.py hubs trigger cascading import storms on every CLI invocation; "
        "fix move re-exports into _LAZY_EXPORTS + def __getattr__(name)."
    )


# ---------------------------------------------------------------------------
# Rule 3: No multihost_utils.process_allgather
# ---------------------------------------------------------------------------

def scan_process_allgather(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, snippet)]`` for ``process_allgather`` calls or multihost_utils imports."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        hit = False
        if isinstance(node, ast.Call) and _call_name(node) == "process_allgather":
            hit = True
        elif isinstance(node, ast.ImportFrom) and node.module and "multihost_utils" in node.module:
            if any(alias.name == "process_allgather" for alias in node.names):
                hit = True
        if hit:
            hits.append((node.lineno, lines[node.lineno - 1].strip()))
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_multihost_process_allgather():
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel == _PROCESS_ALLGATHER_OWNER:
            continue
        text = path.read_text(encoding="utf-8")
        if "process_allgather" not in text:
            continue
        hits = scan_process_allgather(text, rel)
        if not hits:
            continue
        is_startup = rel.startswith(_STARTUP_ZERO_ALLGATHER_PREFIXES)
        budget = 0 if is_startup else _LEGACY_PROCESS_ALLGATHER_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {s}" for ln, s in hits)
            violations.append(f"{rel} ({len(hits)} hit(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE startup-no-process-allgather: got multihost_utils.process_allgather usage ["
        + " | ".join(violations) + "]; "
        "want zero new process_allgather sites (and strictly zero in runtime/ffi/lxkit/compile_cache); "
        "why process_allgather spawns an extra NCCL clique and startup XLA compile per shape; "
        "fix use common.collectives.all_gather_processes (JAX coordination KV store) for host metadata."
    )


# ---------------------------------------------------------------------------
# Rule 4: No invalidate_caches() in loops & no packages_distributions()
# ---------------------------------------------------------------------------

def scan_invalidate_caches_in_loops(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, snippet)]`` for ``invalidate_caches()`` calls inside for/while loops."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []

    def _walk(node: ast.AST, in_loop: bool) -> None:
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While,
                             ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for child in ast.iter_child_nodes(node):
                _walk(child, True)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for child in ast.iter_child_nodes(node):
                _walk(child, False)
            return
        if in_loop and isinstance(node, ast.Call) and _call_name(node) == "invalidate_caches":
            hits.append((node.lineno, lines[node.lineno - 1].strip()))
        for child in ast.iter_child_nodes(node):
            _walk(child, in_loop)

    _walk(tree, False)
    hits.sort(key=lambda item: item[0])
    return hits


def scan_packages_distributions(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, snippet)]`` for ``packages_distributions`` calls or imports."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        hit = False
        if isinstance(node, ast.Call) and _call_name(node) == "packages_distributions":
            hit = True
        elif isinstance(node, ast.ImportFrom) and any(
            alias.name == "packages_distributions" for alias in node.names
        ):
            hit = True
        if hit:
            hits.append((node.lineno, lines[node.lineno - 1].strip()))
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_invalidate_caches_in_loops_or_packages_distributions():
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    loop_violations: list[str] = []
    pkg_dist_violations: list[str] = []
    saw_runtime = False
    saw_lxkit = False

    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("src/runtime/"):
            saw_runtime = True
        if rel.startswith("services/lxkit/"):
            saw_lxkit = True
        text = path.read_text(encoding="utf-8")
        if "invalidate_caches" in text:
            for ln, snippet in scan_invalidate_caches_in_loops(text, rel):
                loop_violations.append(f"{rel}:{ln}: {snippet}")
        if "packages_distributions" in text:
            for ln, snippet in scan_packages_distributions(text, rel):
                pkg_dist_violations.append(f"{rel}:{ln}: {snippet}")

    assert saw_runtime and saw_lxkit, "expected src/runtime/ and services/lxkit/ in repo scan"
    assert not loop_violations, (
        "GATE startup-no-loop-invalidate-caches: got importlib.invalidate_caches() inside loop ["
        + " | ".join(loop_violations) + "]; "
        "want zero invalidate_caches() calls inside for/while loops; "
        "why clearing import finder caches per iteration re-stats every sys.path entry on Lustre/CFS; "
        "fix call importlib.invalidate_caches() at most once after mutating sys.path."
    )
    assert not pkg_dist_violations, (
        "GATE startup-no-packages-distributions: got importlib.metadata.packages_distributions() ["
        + " | ".join(pkg_dist_violations) + "]; "
        "want zero packages_distributions() calls in src/runtime/ or services/lxkit/ (or repo); "
        "why packages_distributions() scans every *.dist-info directory on shared filesystems at startup; "
        "fix query importlib.metadata.distribution(name).read_text('top_level.txt') directly."
    )


# ---------------------------------------------------------------------------
# Rule 5: No blocking .wait(...) on background staging threads
# ---------------------------------------------------------------------------

def scan_blocking_waits(
    source: str,
    relpath: str,
    *,
    func_name: str | None = None,
) -> list[tuple[int, str]]:
    """Return ``[(lineno, snippet)]`` for any ``*.wait(...)`` call in ``source`` or ``func_name``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    target: ast.AST = tree
    if func_name is not None:
        matches = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name
        ]
        if not matches:
            return [(-1, f"missing expected function {func_name!r}")]
        target = matches[0]

    hits: list[tuple[int, str]] = []
    for node in ast.walk(target):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "wait":
                    hits.append((node.lineno, lines[node.lineno - 1].strip()))
                elif func_name is None and node.func.attr.startswith("wait_nvrtc_headers"):
                    hits.append((node.lineno, lines[node.lineno - 1].strip()))
                elif func_name is not None and node.func.attr == "join":
                    val = node.func.value
                    is_str_join = isinstance(val, ast.Constant) and isinstance(val.value, str)
                    is_path_join = isinstance(val, ast.Attribute) and val.attr == "path"
                    if not (is_str_join or is_path_join):
                        hits.append((node.lineno, lines[node.lineno - 1].strip()))
            elif isinstance(node.func, ast.Name) and func_name is None:
                if node.func.id.startswith("wait_nvrtc_headers"):
                    hits.append((node.lineno, lines[node.lineno - 1].strip()))
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_blocking_wait_in_nvrtc_staging_or_runtime():
    targets = (
        (ROOT / "src" / "ffi" / "fft.py", "stage_nvrtc_headers"),
        (ROOT / "src" / "runtime" / "__init__.py", None),
    )
    violations: list[str] = []
    for path, fn_name in targets:
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_blocking_waits(path.read_text(encoding="utf-8"), rel, func_name=fn_name)
        for ln, snippet in hits:
            loc = f"{rel}::{fn_name}" if fn_name else rel
            violations.append(f"{loc}:{ln}: {snippet}")

    assert not violations, (
        "GATE startup-no-blocking-staging-wait: got blocking .wait(...) call(s) ["
        + " | ".join(violations) + "]; "
        "want zero blocking .wait(...) calls in stage_nvrtc_headers or src/runtime/__init__.py; "
        "why waiting on background header-staging threads stalls cold startup on Lustre/DVS before any NVRTC miss; "
        "fix launch the daemon staging thread non-blockingly and let rtc_build.cc wait only on a cold NVRTC miss."
    )


# ---------------------------------------------------------------------------
# Rule 6: Compile-cache ordering invariant in initialize_communicator_stack
# ---------------------------------------------------------------------------

def check_compile_cache_before_prepare_mesh(
    source: str,
    relpath: str = "src/runtime/__init__.py",
) -> list[str]:
    """Verify ``ensure_jax_compile_cache()`` is called strictly before ``prepare_mesh()``."""
    tree = ast.parse(source, filename=relpath)
    funcs = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "initialize_communicator_stack"
    ]
    if not funcs:
        return [f"{relpath}: missing def initialize_communicator_stack"]

    fn = funcs[0]
    order: list[tuple[str, int]] = []

    def _walk_exec(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in ("ensure_jax_compile_cache", "prepare_mesh"):
                order.append((name, node.lineno))
        for child in ast.iter_child_nodes(node):
            _walk_exec(child)

    for stmt in fn.body:
        _walk_exec(stmt)

    cache_calls = [(i, ln) for i, (name, ln) in enumerate(order) if name == "ensure_jax_compile_cache"]
    mesh_calls = [(i, ln) for i, (name, ln) in enumerate(order) if name == "prepare_mesh"]
    if not cache_calls:
        return [f"{relpath}::initialize_communicator_stack: missing ensure_jax_compile_cache() call"]
    if not mesh_calls:
        return [f"{relpath}::initialize_communicator_stack: missing prepare_mesh() call"]

    first_cache_idx, first_cache_ln = cache_calls[0]
    first_mesh_idx, first_mesh_ln = mesh_calls[0]
    if first_cache_idx >= first_mesh_idx or first_cache_ln >= first_mesh_ln:
        return [
            f"{relpath}::initialize_communicator_stack: ensure_jax_compile_cache() at L{first_cache_ln} "
            f"is NOT before prepare_mesh() at L{first_mesh_ln}"
        ]
    return []


def test_compile_cache_armed_before_prepare_mesh():
    path = ROOT / "src" / "runtime" / "__init__.py"
    problems = check_compile_cache_before_prepare_mesh(
        path.read_text(encoding="utf-8"),
        path.relative_to(ROOT).as_posix(),
    )
    assert not problems, (
        "GATE startup-compile-cache-order: got [" + " | ".join(problems) + "]; "
        "want ensure_jax_compile_cache() called strictly BEFORE prepare_mesh() in "
        "runtime.initialize_communicator_stack; "
        "why prepare_mesh() runs nccl_warmup() JITs which cold-compile every run if the cache is armed afterward; "
        "fix arm ensure_jax_compile_cache() ahead of prepare_mesh()."
    )


# ---------------------------------------------------------------------------
# Rule 7: No top-level eager numpy/scipy/jax/h5py in CLI pre-runtime modules
# ---------------------------------------------------------------------------

def scan_top_level_heavy_imports(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, module)]`` for top-level imports of ``numpy``/``scipy``/``jax``/``h5py``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in _iter_top_level_exec_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _HEAVY_TOP_LEVEL:
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top = (node.module or "").split(".", 1)[0]
            if top in _HEAVY_TOP_LEVEL:
                hits.append((node.lineno, node.module or top))
    return hits


def scan_pre_runtime_driver_heavy_imports(source: str, relpath: str) -> list[tuple[int, str]]:
    """Flag top-level heavy imports appearing BEFORE module-level ``initialize_communicator_stack()``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.If) and (
            _is_type_checking_guard(stmt.test) or _is_main_guard(stmt.test)
        ):
            continue
        if any(
            isinstance(n, ast.Call) and _call_name(n) == "initialize_communicator_stack"
            for n in ast.walk(stmt)
        ):
            break
        for node in ast.walk(stmt):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in _HEAVY_TOP_LEVEL:
                        hits.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                top = (node.module or "").split(".", 1)[0]
                if top in _HEAVY_TOP_LEVEL:
                    hits.append((node.lineno, node.module or top))
    return hits


def test_no_top_level_numpy_in_cli_preruntimes():
    runtime_files = sorted((ROOT / "src" / "runtime").glob("*.py"))
    assert len(runtime_files) >= 10, f"expected >=10 modules under src/runtime/, got {len(runtime_files)}"
    checked = [ROOT / rel for rel in _CLI_PRERUNTIME_FILES] + runtime_files

    violations: list[str] = []
    for path in checked:
        assert path.is_file(), f"missing expected pre-runtime module: {path}"
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_top_level_heavy_imports(path.read_text(encoding="utf-8"), rel)
        for ln, mod in hits:
            violations.append(f"{rel}:{ln}: top-level import {mod!r}")

    # Also verify CLI drivers using runtime.cli_seam.refuse_bad_argv import no heavy stack above startup.
    for path in _repo_sources(ROOT):
        text = path.read_text(encoding="utf-8")
        if "refuse_bad_argv(" not in text or "initialize_communicator_stack(" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, mod in scan_pre_runtime_driver_heavy_imports(text, rel):
            violations.append(f"{rel}:{ln}: pre-runtime driver import {mod!r}")

    assert not violations, (
        "GATE startup-cli-preruntimes-no-numpy: got eager heavy import(s) in pre-runtime CLI module(s) ["
        + " | ".join(violations) + "]; "
        "want zero top-level numpy/scipy/jax/h5py imports in src/runtime/*, count_rule.py, bse_deck.py, "
        "and CLI drivers above initialize_communicator_stack(); "
        "why --help / bad-argv refusal runs pre-runtime and must not pay numpy/OpenBLAS import cost; "
        "fix defer heavy imports inside the functions that need them."
    )


# ---------------------------------------------------------------------------
# Rule 8 (Wave 27C R1): No top-level bootstrap(), jax.config.update(),
# eager jax.*/jnp.* calls, or time.sleep() on warm startup path in runtime
# ---------------------------------------------------------------------------

#: Top-level ``jax.*`` / ``jnp.*`` call targets allowed at module import time.
_ALLOWED_TOP_LEVEL_JAX_CALLS = frozenset({
    "jax.jit",
    "jax.sharding.PartitionSpec",
    "jax.tree_util.register_pytree_node",
    "jax.tree_util.register_pytree_node_class",
    "jax.tree_util.register_dataclass",
    "jnp.dtype",
    "jax.numpy.dtype",
})


def scan_top_level_startup_and_jax_hazards(
    source: str,
    relpath: str,
) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, kind, snippet)]`` for import-time startup/JAX hazards.

    Flags top-level (outside ``def``/``class``/``if __name__ == '__main__':``/
    ``if TYPE_CHECKING:``):
    - ``bootstrap()`` calls;
    - ``jax.config.update(...)`` / ``config.update(...)`` calls;
    - ``jax.*`` / ``jnp.*`` / ``jax.numpy.*`` calls outside
      :data:`_ALLOWED_TOP_LEVEL_JAX_CALLS`.
    """
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.If) and (
            _is_main_guard(node.test) or _is_type_checking_guard(node.test)
        ):
            for stmt in node.orelse:
                _walk(stmt)
            return
        if isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            snippet = lines[node.lineno - 1].strip()
            if fn_src == "bootstrap" or fn_src.endswith(".bootstrap"):
                hits.append((node.lineno, "top-level bootstrap()", snippet))
            elif fn_src in ("jax.config.update", "config.update") or fn_src.endswith(".config.update"):
                hits.append((node.lineno, "top-level jax.config.update()", snippet))
            elif fn_src.startswith(("jax.", "jnp.")) and fn_src not in _ALLOWED_TOP_LEVEL_JAX_CALLS:
                hits.append((node.lineno, f"top-level {fn_src}()", snippet))
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for stmt in tree.body:
        _walk(stmt)
    hits.sort(key=lambda item: item[0])
    return hits


def scan_runtime_sleep_on_warm_startup(
    source: str,
    relpath: str = "src/runtime/__init__.py",
) -> list[tuple[int, str]]:
    """Flag any ``time.sleep(...)`` / ``sleep(...)`` call in ``src/runtime/__init__.py``
    and verify ``_stage_nvrtc_headers_node_local`` checks ``has_valid_kconv_ready_stamp``
    before any ``barrier`` or wait call."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name == "sleep":
                hits.append((node.lineno, lines[node.lineno - 1].strip()))

    funcs = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_stage_nvrtc_headers_node_local"
    ]
    if not funcs:
        hits.append((-1, "missing def _stage_nvrtc_headers_node_local"))
    else:
        fn = funcs[0]
        local_rank_lines: list[int] = []
        barrier_lines: list[int] = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                cname = _call_name(node)
                if cname == "_local_node_rank":
                    local_rank_lines.append(node.lineno)
                elif cname == "barrier":
                    barrier_lines.append(node.lineno)
        if not local_rank_lines:
            hits.append((fn.lineno, "_stage_nvrtc_headers_node_local must short-circuit via _local_node_rank()"))
        if barrier_lines:
            hits.append((min(barrier_lines), "_stage_nvrtc_headers_node_local must remain strictly non-blocking (zero barrier())"))

    hits.sort(key=lambda item: item[0])
    return hits


def test_no_top_level_bootstrap_config_or_jax_calls():
    """Zero top-level bootstrap(), jax.config.update(), or eager jax.*/jnp.* calls repo-wide."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if not any(tok in text for tok in ("bootstrap", "config.update", "jax.", "jnp.")):
            continue
        for ln, kind, snippet in scan_top_level_startup_and_jax_hazards(text, rel):
            violations.append(f"{rel}:{ln} [{kind}]: {snippet}")

    assert not violations, (
        "GATE startup-no-top-level-jax-or-bootstrap: got top-level startup/JAX hazard(s) ["
        + " | ".join(violations) + "]; "
        "want zero top-level bootstrap(), jax.config.update(), or eager jax.*/jnp.* calls; "
        "why import-time JAX calls trigger backend init or XLA compiles ahead of runtime startup; "
        "fix move bootstrap() into main(), rely on runtime JAX_ENABLE_X64=1, and use numpy for host constants."
    )


def test_no_sleep_on_warm_startup_path_in_runtime():
    """Zero time.sleep() in src/runtime/__init__.py; warm stamp hit skips waits and barriers."""
    path = ROOT / "src" / "runtime" / "__init__.py"
    hits = scan_runtime_sleep_on_warm_startup(
        path.read_text(encoding="utf-8"),
        path.relative_to(ROOT).as_posix(),
    )
    assert not hits, (
        "GATE startup-no-warm-sleep: got sleep/ordering violation(s) in src/runtime/__init__.py ["
        + " | ".join(f"L{ln}: {s}" for ln, s in hits) + "]; "
        "want zero time.sleep() in src/runtime/__init__.py and has_valid_kconv_ready_stamp() "
        "checked first in _stage_nvrtc_headers_node_local; "
        "why polling sleep on warm caches adds seconds of startup latency and global barrier overhead; "
        "fix check the readiness stamp first and launch stage_nvrtc_headers() strictly async on hit."
    )


# ---------------------------------------------------------------------------
# Rule 8 (Wave 29): Repo-wide banned top-level heavy-stack ratchet
# ---------------------------------------------------------------------------

def scan_top_level_banned_third_party(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, module)]`` for top-level imports in :data:`_BANNED_TOP_LEVEL_THIRD_PARTY`."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in _iter_top_level_exec_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _BANNED_TOP_LEVEL_THIRD_PARTY:
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mod = node.module or ""
            top = mod.split(".", 1)[0]
            if top in _BANNED_TOP_LEVEL_THIRD_PARTY:
                hits.append((node.lineno, mod))
    return hits


def test_no_top_level_banned_heavy_stack_imports():
    """Repo-wide shrinking ratchet forbidding top-level scipy/matplotlib/pandas/etc. imports."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if not any(pkg in text for pkg in _BANNED_TOP_LEVEL_THIRD_PARTY):
            continue
        hits = scan_top_level_banned_third_party(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _LEGACY_TOP_LEVEL_HEAVY_STACK_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = ", ".join(f"L{ln} ({mod})" for ln, mod in hits)
            violations.append(f"{rel} ({len(hits)} hit(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE startup-no-top-level-heavy-stack: got banned top-level third-party import(s) ["
        + " | ".join(violations) + "]; "
        "want zero new top-level scipy/matplotlib/pandas/sklearn/sympy/PIL/spglib/ase/"
        "pymatgen/numba/lxml/yaml/pkg_resources imports; "
        "why importing heavy third-party stacks at module scope costs 0.4-5.0 s on CFS; "
        "fix replace with pure-NumPy/stdlib or defer inside the specific function that needs it."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_LEGACY_TOP_LEVEL_HEAVY_STACK_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE startup-no-top-level-heavy-stack (exact ratchet): stale "
        "_LEGACY_TOP_LEVEL_HEAVY_STACK_RATCHET entries have slack ["
        + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


# ---------------------------------------------------------------------------
# Rule 9 (Wave 29): Hot-path function-body ban on heavy SciPy imports
# ---------------------------------------------------------------------------

def _is_hot_banned_scipy(mod: str) -> bool:
    if mod in _HOT_PATH_BANNED_SCIPY_MODULES:
        return True
    return any(
        mod.startswith(prefix + ".")
        for prefix in _HOT_PATH_BANNED_SCIPY_MODULES
        if prefix != "scipy"
    )


def scan_hot_path_scipy_imports(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, module)]`` for any-scope (top-level or function-body) banned SciPy imports."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_hot_banned_scipy(alias.name):
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mod = node.module or ""
            if _is_hot_banned_scipy(mod):
                hits.append((node.lineno, mod))
            elif mod == "scipy":
                for alias in node.names:
                    cand = f"scipy.{alias.name}"
                    if _is_hot_banned_scipy(cand):
                        hits.append((node.lineno, cand))
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_hot_path_scipy_imports():
    """Ban heavy scipy imports even inside function bodies on hot startup/physics paths."""
    files = _repo_sources(ROOT)
    checked = [
        p for p in files
        if p.relative_to(ROOT).as_posix().startswith(_HOT_PATH_SCIPY_PREFIXES)
        or p.relative_to(ROOT).as_posix() in _HOT_PATH_SCIPY_FILES
    ]
    assert len(checked) >= 20, f"expected >=20 hot-path files, got {len(checked)}"

    violations: list[str] = []
    for path in checked:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "scipy" not in text:
            continue
        hits = scan_hot_path_scipy_imports(text, rel)
        budget = _LEGACY_HOT_PATH_SCIPY_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = ", ".join(f"L{ln} ({mod})" for ln, mod in hits)
            violations.append(f"{rel} ({len(hits)} hit(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE startup-no-hot-path-scipy: got banned hot-path scipy import(s) ["
        + " | ".join(violations) + "]; "
        "want zero scipy.{stats,constants,spatial,optimize,linalg,special} imports in "
        "vcoul/symmetry_maps/lxkit/runtime/ffi/efermi/tdgw_io (even inside function bodies); "
        "why lazy hot-path scipy imports pull +228 to +681 modules (1.2-5.0 s on CFS) mid-run; "
        "fix implement with pure NumPy or stdlib."
    )


# ---------------------------------------------------------------------------
# Rule 10 (Wave 29): Pre-runtime stdlib bloat seal (src/runtime/ & services/lxkit/)
# ---------------------------------------------------------------------------

def scan_preruntimes_stdlib_bloat(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, import_desc)]`` for top-level heavy stdlib imports."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in _iter_top_level_exec_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                top = name.split(".", 1)[0]
                if (
                    name == "importlib.metadata"
                    or name.startswith("importlib.metadata.")
                    or top in _PRERUNTIME_BANNED_STDLIB
                ):
                    hits.append((node.lineno, f"import {name}"))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mod = node.module or ""
            top = mod.split(".", 1)[0]
            if (
                mod == "importlib.metadata"
                or mod.startswith("importlib.metadata.")
                or top in _PRERUNTIME_BANNED_STDLIB
            ):
                hits.append((node.lineno, f"from {mod} import ..."))
            elif mod == "importlib" and any(a.name == "metadata" for a in node.names):
                hits.append((node.lineno, "from importlib import metadata"))
    return hits


def test_no_preruntimes_stdlib_bloat():
    """Forbid top-level importlib.metadata/inspect/sqlite3/xml/urllib/email/zipfile in runtime & lxkit."""
    files = _repo_sources(ROOT)
    checked = [
        p for p in files
        if p.relative_to(ROOT).as_posix().startswith(("src/runtime/", "services/lxkit/src/lxkit/"))
    ]
    assert len(checked) >= 15, f"expected >=15 runtime/lxkit modules, got {len(checked)}"

    violations: list[str] = []
    for path in checked:
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_preruntimes_stdlib_bloat(path.read_text(encoding="utf-8"), rel)
        for ln, desc in hits:
            violations.append(f"{rel}:{ln}: {desc}")

    assert not violations, (
        "GATE startup-no-preruntimes-stdlib-bloat: got top-level heavy stdlib import(s) ["
        + " | ".join(violations) + "]; "
        "want zero top-level importlib.metadata/inspect/sqlite3/xml/urllib/email/zipfile in "
        "src/runtime/ and services/lxkit/; "
        "why these modules add +167 stdlib modules (~0.5-1.0 s on CFS) on every CLI invocation; "
        "fix defer them inside the specific function that needs them."
    )


# ---------------------------------------------------------------------------
# Rule 11 (Wave 29): Guard conditional announce_once(..., emit=<var>) against eager calls
# ---------------------------------------------------------------------------

_TRIVIAL_STR_METHODS = frozenset({"format", "lower", "upper", "strip"})


def scan_eager_announce_once_calls(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, snippet)]`` for ``announce_once(..., emit=<non-const>)`` evaluating calls in msg."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _call_name(node) == "announce_once"):
            continue
        emit_kw = next((kw for kw in node.keywords if kw.arg == "emit"), None)
        if emit_kw is None or isinstance(emit_kw.value, ast.Constant):
            continue
        msg_node = (
            node.args[1]
            if len(node.args) >= 2
            else next((kw.value for kw in node.keywords if kw.arg in ("msg", "message")), None)
        )
        if msg_node is None:
            continue
        eager_calls = [
            c for c in ast.walk(msg_node)
            if isinstance(c, ast.Call)
            and not (isinstance(c.func, ast.Attribute) and c.func.attr in _TRIVIAL_STR_METHODS)
        ]
        if eager_calls:
            hits.append((node.lineno, lines[node.lineno - 1].strip()))
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_eager_calls_in_conditional_announce_once():
    """Prevent ``announce_once(..., fn(), emit=flag)`` from running expensive ``fn()`` when ``flag=False``."""
    files = _repo_sources(ROOT)
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "announce_once" not in text:
            continue
        hits = scan_eager_announce_once_calls(text, rel)
        budget = _LEGACY_EAGER_ANNOUNCE_ONCE_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {s}" for ln, s in hits)
            violations.append(f"{rel} ({len(hits)} hit(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE startup-no-eager-announce-once: got eager call(s) inside conditional announce_once(..., emit=var) ["
        + " | ".join(violations) + "]; "
        "want expensive message builders guarded with `if emit:` before announce_once(); "
        "why Python evaluates arguments eagerly before announce_once sees emit=False (e.g. os.scandir on every rank); "
        "fix wrap with `if announce: announce_once(..., emit=True)`."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_module_level_runtime_init():
    bad = (
        "from runtime import initialize_communicator_stack\n"
        "RUNTIME = initialize_communicator_stack()\n"
        "if True:\n"
        "    import runtime\n"
        "    runtime.initialize_communicator_stack()\n"
        "def main():\n"
        "    return initialize_communicator_stack()\n"
        "if __name__ == '__main__':\n"
        "    initialize_communicator_stack()\n"
    )
    hits = scan_module_level_runtime_init(bad, "src/lib/bad.py")
    assert [ln for ln, _ in hits] == [2, 5], hits


def test_control_lazy_package_init_hubs():
    bad = (
        "from __future__ import annotations\n"
        "import importlib\n"
        "import jax\n"
        "from numpy import ndarray\n"
        "from .meta import Meta\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import h5py\n"
        "def __getattr__(name):\n"
        "    import numpy\n"
        "    return numpy\n"
    )
    heavy, eager, has_getattr = scan_init_eager_imports(bad, "src/common/__init__.py")
    assert [ln for ln, _ in heavy] == [3, 4], heavy
    assert [ln for ln, _ in eager] == [5], eager
    assert has_getattr is True

    good = (
        "from __future__ import annotations\n"
        "import importlib\n"
        "def __getattr__(name):\n"
        "    return importlib.import_module('common.meta')\n"
    )
    heavy_ok, eager_ok, has_ga_ok = scan_init_eager_imports(good, "src/common/__init__.py")
    assert heavy_ok == [] and eager_ok == [] and has_ga_ok is True


def test_control_no_process_allgather():
    bad = (
        "from jax.experimental import multihost_utils as _mh\n"
        "from jax.experimental.multihost_utils import process_allgather\n"
        "# process_allgather in a comment is ignored\n"
        "def f(x):\n"
        "    a = _mh.process_allgather(x)\n"
        "    b = process_allgather(x, tiled=True)\n"
        "    c = all_gather_processes(x)\n"
        "    return a, b, c\n"
    )
    hits = scan_process_allgather(bad, "src/runtime/bad.py")
    assert [ln for ln, _ in hits] == [2, 5, 6], hits


def test_control_invalidate_caches_and_packages_distributions():
    bad_loop = (
        "import importlib\n"
        "def f(xs):\n"
        "    importlib.invalidate_caches()  # outside loop: ok\n"
        "    for x in xs:\n"
        "        importlib.invalidate_caches()\n"
        "    while False:\n"
        "        invalidate_caches()\n"
    )
    loop_hits = scan_invalidate_caches_in_loops(bad_loop, "src/runtime/bad.py")
    assert [ln for ln, _ in loop_hits] == [5, 7], loop_hits

    bad_pkg = (
        "from importlib import metadata\n"
        "from importlib.metadata import packages_distributions\n"
        "def g():\n"
        "    return metadata.packages_distributions(), packages_distributions()\n"
    )
    pkg_hits = scan_packages_distributions(bad_pkg, "src/runtime/bad.py")
    assert [ln for ln, _ in pkg_hits] == [2, 4, 4], pkg_hits


def test_control_blocking_wait_in_staging():
    bad = (
        "import threading\n"
        "def stage_nvrtc_headers():\n"
        "    ready = threading.Event()\n"
        "    threading.Thread(target=lambda: None, daemon=True).start()\n"
        "    ready.wait(timeout=1.0)\n"
    )
    hits = scan_blocking_waits(bad, "src/ffi/fft.py", func_name="stage_nvrtc_headers")
    assert [ln for ln, _ in hits] == [5], hits

    good = (
        "import threading\n"
        "def stage_nvrtc_headers():\n"
        "    threading.Thread(target=lambda: None, daemon=True).start()\n"
        "    return '/tmp/nvrtc'\n"
    )
    assert scan_blocking_waits(good, "src/ffi/fft.py", func_name="stage_nvrtc_headers") == []


def test_control_compile_cache_ordering():
    swapped = (
        "def initialize_communicator_stack():\n"
        "    mesh = prepare_mesh()\n"
        "    ensure_jax_compile_cache()\n"
        "    return mesh\n"
    )
    assert check_compile_cache_before_prepare_mesh(swapped), "swapped order must fail"

    missing = (
        "def initialize_communicator_stack():\n"
        "    return prepare_mesh()\n"
    )
    assert check_compile_cache_before_prepare_mesh(missing), "missing cache call must fail"

    good = (
        "def initialize_communicator_stack():\n"
        "    try:\n"
        "        ensure_jax_compile_cache()\n"
        "    except Exception:\n"
        "        pass\n"
        "    mesh = prepare_mesh()\n"
        "    return mesh\n"
    )
    assert check_compile_cache_before_prepare_mesh(good) == []


def test_control_no_top_level_numpy_in_preruntimes():
    bad = (
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "from scipy import special\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import jax\n"
        "def lazy_fn():\n"
        "    import numpy as np\n"
        "    return np.zeros(1)\n"
    )
    hits = scan_top_level_heavy_imports(bad, "src/centroid/count_rule.py")
    assert [ln for ln, _ in hits] == [2, 3], hits

    bad_driver = (
        "import argparse\n"
        "import numpy as np\n"
        "from runtime import initialize_communicator_stack\n"
        "RUNTIME = initialize_communicator_stack()\n"
        "import jax\n"
    )
    drv_hits = scan_pre_runtime_driver_heavy_imports(bad_driver, "src/gw/bad_cli.py")
    assert [ln for ln, _ in drv_hits] == [2], drv_hits

    bad_lazy_driver = (
        "import argparse\n"
        "from runtime import initialize_communicator_stack\n"
        "def _ensure_runtime():\n"
        "    return initialize_communicator_stack()\n"
        "import numpy as np\n"
    )
    lazy_hits = scan_pre_runtime_driver_heavy_imports(bad_lazy_driver, "src/gw/bad_lazy_cli.py")
    assert [ln for ln, _ in lazy_hits] == [5], lazy_hits


def test_control_no_top_level_bootstrap_config_or_jax_calls():
    bad = (
        "from runtime import bootstrap\n"
        "import jax\n"
        "import jax.numpy as jnp\n"
        "from jax import config\n"
        "bootstrap()\n"
        "jax.config.update('jax_enable_x64', True)\n"
        "config.update('jax_enable_x64', True)\n"
        "EPS = float(jnp.finfo(jnp.float64).eps)\n"
        "DEV = jax.devices()\n"
        "DT = (jnp.dtype(jnp.float64),)\n"
        "jax.tree_util.register_dataclass(object)\n"
        "def ok():\n"
        "    bootstrap()\n"
        "    jax.config.update('jax_enable_x64', True)\n"
        "    return jnp.zeros(1)\n"
        "if __name__ == '__main__':\n"
        "    bootstrap()\n"
    )
    hits = scan_top_level_startup_and_jax_hazards(bad, "src/bse/bad_top.py")
    assert [ln for ln, _, _ in hits] == [5, 6, 7, 8, 9], hits


def test_control_no_sleep_on_warm_startup_path():
    bad = (
        "import time\n"
        "def _stage_nvrtc_headers_node_local(mesh):\n"
        "    time.sleep(0.02)\n"
        "    barrier('nvrtc_header_stage')\n"
    )
    hits = scan_runtime_sleep_on_warm_startup(bad, "src/runtime/__init__.py")
    assert len(hits) == 3, hits

    good = (
        "def _stage_nvrtc_headers_node_local(mesh):\n"
        "    if _local_node_rank() != 0:\n"
        "        return ''\n"
        "    return stage_nvrtc_headers()\n"
    )
    assert scan_runtime_sleep_on_warm_startup(good, "src/runtime/__init__.py") == []


def test_control_w29_rules_8_to_11():
    # Rule 8: top-level banned third-party
    bad8 = (
        "import scipy.linalg as sla\n"
        "from matplotlib import pyplot\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import pandas\n"
        "def ok():\n"
        "    import scipy.optimize\n"
    )
    assert [ln for ln, _ in scan_top_level_banned_third_party(bad8, "src/gw/bad.py")] == [1, 2]

    # Rule 9: hot-path any-scope scipy
    bad9 = (
        "def f():\n"
        "    from scipy.stats import qmc\n"
        "    import scipy.constants\n"
        "    from scipy import special\n"
    )
    assert [ln for ln, _ in scan_hot_path_scipy_imports(bad9, "services/vcoul/src/vcoul/bad.py")] == [2, 3, 4]

    # Rule 10: pre-runtime stdlib bloat
    bad10 = (
        "from importlib import machinery, metadata\n"
        "import inspect\n"
        "import sqlite3\n"
        "from urllib.parse import urlsplit\n"
        "def lazy():\n"
        "    import inspect, sqlite3\n"
    )
    assert [ln for ln, _ in scan_preruntimes_stdlib_bloat(bad10, "src/runtime/bad.py")] == [1, 2, 3, 4]

    # Rule 11a: wait_nvrtc_headers* bypass in runtime/__init__.py
    bad11a = (
        "def _stage(mesh):\n"
        "    staged = stage_nvrtc_headers()\n"
        "    wait_nvrtc_headers_cufftdx(staged, timeout_s=15.0)\n"
    )
    assert [ln for ln, _ in scan_blocking_waits(bad11a, "src/runtime/__init__.py", func_name=None)] == [3]

    # Rule 11b: eager call inside conditional announce_once(..., emit=var)
    bad11b = (
        "def f(announce):\n"
        "    announce_once(('k',), f'cache {_cubin_cache_summary()}', emit=announce)\n"
        "    if announce:\n"
        "        announce_once(('k',), f'cache {_cubin_cache_summary()}', emit=True)\n"
    )
    assert [ln for ln, _ in scan_eager_announce_once_calls(bad11b, "src/ffi/fft.py")] == [2]


# ===========================================================================
# Login-node standalone runner (no pytest needed)
# ===========================================================================

def _main() -> int:
    n_run, failures = 0, []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        n_run += 1
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            msg = (str(exc).splitlines() or [""])[0]
            failures.append(f"FAIL {name} -- {type(exc).__name__}: {msg}")
            print(failures[-1])
        else:
            print(f"ok   {name}")
    print(f"\n{n_run - len(failures)}/{n_run} passed, {len(failures)} failed")
    for line in failures:
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
