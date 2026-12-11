"""AST lint gate (Wave 27C R4): every module-level device-array cache must export a
``clear_*`` hook registered in ``runtime.release_stage_caches()``.

Guards against permanent GPU HBM leaks from unbounded module-level device caches:
1. Every module-level ``jax.Array`` / ``DeviceLoadTables`` / ``device_load_tables`` /
   ``_NODE_TABLES`` / ``_GINDEX_DEV_CACHE`` / ``_W_LOADS`` / ``_W_TABLES`` /
   ``_CLASS_TABLES`` / ``_device_load_cache`` global dict must have an exported
   ``clear_*`` function in the same module that clears it.
2. Every such ``(module_name, clear_fn_name)`` must be registered in
   ``src/runtime/__init__.py::_STAGE_CACHE_HOOK_SPECS`` and invoked by
   ``runtime.release_stage_caches()``.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_no_device_array_global_caches.py``) and under ``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Known stage-level global cache variable names that hold device tables/buffers.
_KNOWN_STAGE_CACHE_VARS = frozenset({
    "_device_load_cache",
    "_GINDEX_DEV_CACHE",
    "_W_TABLES",
    "_CLASS_TABLES",
    "_NODE_TABLES",
    "_W_LOADS",
})

#: Tiny compile-time constant tables (e.g. 4x4 Dirac gamma matrices, < 2 KiB total).
_TINY_CONSTANT_ALLOWLIST = frozenset({
    ("src/common/gamma_matrices.py", "_DEVICE_CACHE"),
})


def _repo_sources(root: Path = ROOT) -> list[Path]:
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


def _dotted_module_name(relpath: str) -> str:
    """Convert ``src/a/b.py`` or ``services/pkg/src/pkg/b.py`` to ``a.b`` / ``pkg.b``."""
    p = relpath
    if p.startswith("src/"):
        p = p[len("src/"):]
    elif p.startswith("services/") and "/src/" in p:
        p = p.split("/src/", 1)[1]
    if p.endswith("/__init__.py"):
        p = p[:-len("/__init__.py")]
    elif p.endswith(".py"):
        p = p[:-3]
    return p.replace("/", ".")


def extract_registered_stage_hooks(runtime_source: str) -> tuple[dict[str, set[str]], bool]:
    """Parse ``_STAGE_CACHE_HOOK_SPECS`` and verify ``release_stage_caches`` uses it."""
    tree = ast.parse(runtime_source, filename="src/runtime/__init__.py")
    hooks: dict[str, set[str]] = {}
    has_release = False

    for stmt in tree.body:
        target_name = None
        val = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name, val = stmt.target.id, stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_name, val = stmt.targets[0].id, stmt.value
        if target_name == "_STAGE_CACHE_HOOK_SPECS" and isinstance(val, (ast.Tuple, ast.List)):
            for elt in val.elts:
                if (
                    isinstance(elt, (ast.Tuple, ast.List))
                    and len(elt.elts) == 2
                    and all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in elt.elts)
                ):
                    mod_name = elt.elts[0].value
                    fn_name = elt.elts[1].value
                    hooks.setdefault(mod_name, set()).add(fn_name)
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == "release_stage_caches":
            if any(
                isinstance(n, ast.Name) and n.id == "_STAGE_CACHE_HOOK_SPECS"
                for n in ast.walk(stmt)
            ):
                has_release = True

    return hooks, has_release


def _dict_value_ann_is_device_array(ann: ast.expr) -> bool:
    """True for ``dict[K, jax.Array]`` / ``dict[K, DeviceLoadTables]`` (not ``Callable[..., jax.Array]``)."""
    if not isinstance(ann, ast.Subscript):
        return False
    base = ast.unparse(ann.value)
    if base not in ("dict", "Dict", "typing.Dict", "MutableMapping"):
        return False
    if not isinstance(ann.slice, ast.Tuple) or len(ann.slice.elts) != 2:
        return False
    val_src = ast.unparse(ann.slice.elts[1])
    if "Callable" in val_src:
        return False
    return ("jax.Array" in val_src or "DeviceLoadTables" in val_src or val_src == "Array")


def scan_device_array_global_caches(
    source: str,
    relpath: str,
) -> tuple[list[tuple[int, str]], dict[str, set[str]]]:
    """Return ``(device_caches, clear_hooks)`` for one Python module.

    ``device_caches`` is ``[(lineno, var_name)]`` for module-level dicts holding
    device arrays/tables; ``clear_hooks`` maps ``clear_*`` function name to the
    set of module-level variable names on which it calls ``.clear()``.
    """
    tree = ast.parse(source, filename=relpath)
    mod_dicts: dict[str, int] = {}
    flagged: dict[str, int] = {}

    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            val = stmt.value
            if isinstance(val, ast.Dict) or (isinstance(val, ast.Call) and ast.unparse(val.func) == "dict"):
                mod_dicts[name] = stmt.lineno
                if name in _KNOWN_STAGE_CACHE_VARS or _dict_value_ann_is_device_array(stmt.annotation):
                    flagged[name] = stmt.lineno
        elif isinstance(stmt, ast.Assign):
            val = stmt.value
            if isinstance(val, ast.Dict) or (isinstance(val, ast.Call) and ast.unparse(val.func) == "dict"):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        mod_dicts[t.id] = stmt.lineno
                        if t.id in _KNOWN_STAGE_CACHE_VARS:
                            flagged[t.id] = stmt.lineno

    # Detect writes populating a module-level dict via device_load_tables(...) or device_put_process_local(...)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            rhs = ast.unparse(node.value)
            if "device_load_tables(" in rhs or "device_put_process_local(" in rhs:
                for t in node.targets:
                    if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                        vname = t.value.id
                        if vname in mod_dicts and vname not in flagged:
                            flagged[vname] = mod_dicts[vname]

    clear_hooks: dict[str, set[str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("clear_"):
            cleared: set[str] = set()
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "clear"
                    and isinstance(sub.func.value, ast.Name)
                ):
                    cleared.add(sub.func.value.id)
            clear_hooks[stmt.name] = cleared

    caches = sorted(
        [(ln, name) for name, ln in flagged.items() if (relpath, name) not in _TINY_CONSTANT_ALLOWLIST],
        key=lambda item: item[0],
    )
    return caches, clear_hooks


def test_every_device_array_global_cache_has_registered_clear_hook():
    """Every module-level device-array cache must export a clear_* hook registered in runtime.release_stage_caches()."""
    rt_path = ROOT / "src" / "runtime" / "__init__.py"
    registered, has_release = extract_registered_stage_hooks(rt_path.read_text(encoding="utf-8"))
    assert has_release, (
        "GATE cache-release-registry: src/runtime/__init__.py must define "
        "release_stage_caches() reading _STAGE_CACHE_HOOK_SPECS."
    )
    assert len(registered) >= 6, (
        f"GATE cache-release-registry: expected >= 6 registered stage cache hooks in "
        f"src/runtime/__init__.py::_STAGE_CACHE_HOOK_SPECS, found {registered}"
    )

    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    seen_modules: dict[str, dict[str, set[str]]] = {}

    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        mod = _dotted_module_name(rel)
        caches, clear_hooks = scan_device_array_global_caches(text, rel)
        seen_modules[mod] = clear_hooks

        for ln, cache_var in caches:
            matching_hooks = [
                hname for hname, cleared in clear_hooks.items() if cache_var in cleared
            ]
            if not matching_hooks:
                violations.append(
                    f"{rel}:{ln}: global device cache {cache_var!r} lacks an exported clear_*() hook"
                )
                continue
            reg_for_mod = registered.get(mod, set())
            if not any(h in reg_for_mod for h in matching_hooks):
                violations.append(
                    f"{rel}:{ln}: cache {cache_var!r} hook(s) {matching_hooks} not registered in "
                    f"runtime._STAGE_CACHE_HOOK_SPECS for {mod!r}"
                )

    # Also verify every registered hook in runtime._STAGE_CACHE_HOOK_SPECS exists in its module.
    for mod, fn_names in sorted(registered.items()):
        if mod not in seen_modules:
            violations.append(f"runtime._STAGE_CACHE_HOOK_SPECS references unknown module {mod!r}")
            continue
        for fn_name in sorted(fn_names):
            if fn_name not in seen_modules[mod]:
                violations.append(
                    f"runtime._STAGE_CACHE_HOOK_SPECS registers {mod}.{fn_name}, "
                    f"which is not defined in module {mod!r}"
                )

    assert not violations, (
        "GATE no-unreleasable-device-caches: got unregistered/unreleasable device cache(s) ["
        + " | ".join(violations) + "]; "
        "want every module-level device-array cache to export a clear_*() hook registered in "
        "runtime.release_stage_caches(); "
        "why permanent device-array globals leak GPU HBM across stages; "
        "fix export clear_<name>() clearing the cache and register it in runtime._STAGE_CACHE_HOOK_SPECS."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_device_array_global_cache_scanner():
    bad = (
        "import jax\n"
        "_LEAK_ARR: dict[str, jax.Array] = {}\n"
        "_W_LOADS = {}\n"
        "_JIT_FNS: dict[tuple, Callable[..., jax.Array]] = {}\n"
        "def populate(k, tbl, mesh):\n"
        "    _W_LOADS[k] = device_load_tables(tbl, mesh)\n"
    )
    caches, hooks = scan_device_array_global_caches(bad, "src/gw/bad_cache.py")
    assert [name for _, name in caches] == ["_LEAK_ARR", "_W_LOADS"], caches
    assert hooks == {}, hooks

    good = (
        "_W_TABLES = {}\n"
        "def clear_sector_w_tables():\n"
        "    _W_TABLES.clear()\n"
    )
    caches_ok, hooks_ok = scan_device_array_global_caches(good, "src/gw/mpa/sector_sigma.py")
    assert [name for _, name in caches_ok] == ["_W_TABLES"], caches_ok
    assert hooks_ok == {"clear_sector_w_tables": {"_W_TABLES"}}, hooks_ok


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
