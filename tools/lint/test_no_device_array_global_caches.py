"""AST lint gate (Wave 27C R4 + Wave 27F): global device-array cache hygiene & lifecycle seals.

Guards against permanent GPU HBM leaks and stale-``id()`` cache corruption:
1. Every module-level ``jax.Array`` / ``DeviceLoadTables`` / ``device_load_tables`` /
   ``_NODE_TABLES`` / ``_GINDEX_DEV_CACHE`` / ``_W_LOADS`` / ``_W_TABLES`` /
   ``_CLASS_TABLES`` / ``_device_load_cache`` global dict must have an exported
   ``clear_*`` function in the same module that clears it.
2. Every such ``(module_name, clear_fn_name)`` must be registered in
   ``src/runtime/__init__.py::_STAGE_CACHE_HOOK_SPECS`` and invoked by
   ``runtime.release_stage_caches()``.
3. ``src/gw/gw_jax.py`` must actively call ``release_stage_caches()`` (preventing
   dead-hook regressions where hooks are registered but never invoked between stages).
4. Module-level caches across ALL of ``src/`` and ``services/*/src/`` must NOT use
   raw ``id(...)`` inside dict-key tuples (sealing ``_CHI_PRECOMPILED_SUBTILE_ROOM``-style
   stale ``id()`` reuse bugs; only documented pre-existing caches carry an exact
   bidirectional ratchet in :data:`_LEGACY_RAW_ID_CACHE_KEY_RATCHET`).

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

#: Exact bidirectional ratchet (actual == budget) ONLY for documented pre-existing
#: module-level caches across ``src/`` and ``services/*/src/`` (most retain strong
#: refs or verify weakref identity).  Every other file and every cache in
#: :data:`_ZERO_TOLERANCE_ID_CACHES` is held strictly at ZERO.
_LEGACY_RAW_ID_CACHE_KEY_RATCHET: dict[str, int] = {
    "services/symmetry_maps/src/symmetry_maps/qgrid_trs.py": 1,  # _LITTLE_GROUP_FAST_CACHE (strong-ref + is-check)
    "src/bse/bse_w_exact.py": 4,         # _BLOCK_GMRES / _PROBE_RHS / _BRANCH_PROJECTION (strong-ref tuples)
    "src/bse/w_omega_chain.py": 1,       # _CHAIN_STEP_CACHE (strong-ref value tuple)
    "src/common/parallel_transport.py": 1,  # _BAND_MATMUL_CACHE (id(mesh) in jit closure)
    "src/common/sphere_fft.py": 1,       # _SPHERE_PLAN_BY_ID (weakref.ref(g_index) verified)
    "src/gw/mpa/sector_sigma.py": 1,     # _SECTOR_NODES (strong-ref value tuple)
    "src/gw/ppm_tau_kernel.py": 1,       # _sigma_kij_kernel_cache (id(mesh_xy))
    "src/gw/v_q_g_flat.py": 2,           # _Q_TILE / _Q0_ONE_LEG (_HEAD_UNFOLD_CACHE raw id() removed W31-A)
    "src/gw/wavefunction_bundle.py": 1,  # _FACE_ROTATE_CACHE (id(mesh))
}

#: Caches explicitly sealed against raw ``id(...)`` keys even inside ratcheted files.
_ZERO_TOLERANCE_ID_CACHES = frozenset({
    "_CHI_PRECOMPILED_SUBTILE_ROOM",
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


# ---------------------------------------------------------------------------
# Wave 27F: Verify src/gw/gw_jax.py calls runtime.release_stage_caches()
# ---------------------------------------------------------------------------

def scan_gw_jax_release_stage_caches_calls(source: str, relpath: str) -> list[int]:
    """Return sorted line numbers of runtime calls to ``release_stage_caches()`` inside functions."""
    tree = ast.parse(source, filename=relpath)
    call_lines: list[int] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.in_fn = 0

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.in_fn += 1
            self.generic_visit(node)
            self.in_fn -= 1

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Call(self, node: ast.Call) -> None:
            if self.in_fn > 0:
                fn = node.func
                if (isinstance(fn, ast.Name) and fn.id == "release_stage_caches") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "release_stage_caches"
                ):
                    call_lines.append(node.lineno)
            self.generic_visit(node)

    _Visitor().visit(tree)
    call_lines.sort()
    return call_lines


def test_gw_jax_calls_release_stage_caches():
    """Wave 27F: ``src/gw/gw_jax.py`` must invoke ``release_stage_caches()`` (no dead hooks)."""
    rel = "src/gw/gw_jax.py"
    path = ROOT / rel
    assert path.is_file(), f"missing expected GW driver: {rel}"

    call_lines = scan_gw_jax_release_stage_caches_calls(path.read_text(encoding="utf-8"), rel)
    assert len(call_lines) >= 1, (
        f"GATE cache-release-wired: {rel} contains 0 runtime calls to release_stage_caches(); "
        "want >= 1 stage-boundary call to runtime.release_stage_caches() inside gw_jax.py; "
        "why registered stage cache clear_* hooks leak GPU HBM permanently if gw_jax never calls them; "
        "fix invoke runtime.release_stage_caches() at stage boundaries in src/gw/gw_jax.py."
    )


# ---------------------------------------------------------------------------
# Wave 27F: Forbid raw id(...) inside dict-key tuples of module-level caches
# ---------------------------------------------------------------------------

def _is_module_cache_dict_expr(val: ast.expr | None) -> bool:
    if val is None:
        return False
    if isinstance(val, ast.Dict):
        return True
    if isinstance(val, ast.Call):
        fn_u = ast.unparse(val.func)
        if fn_u in (
            "dict",
            "OrderedDict",
            "collections.OrderedDict",
            "defaultdict",
            "collections.defaultdict",
        ):
            return True
    return False


def _is_imported_cache_symbol(name: str) -> bool:
    return name.startswith("_") and name.isupper() and any(
        tok in name
        for tok in ("CACHE", "KERNEL", "PROGRAM", "TABLE", "LOAD", "NODE", "PLAN", "ROOM", "OPERAND")
    )


def _expr_has_raw_id(expr: ast.AST, id_vars: set[str]) -> bool:
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "id":
        return True
    if isinstance(expr, ast.Name) and expr.id in id_vars:
        return True
    for child in ast.iter_child_nodes(expr):
        if _expr_has_raw_id(child, id_vars):
            return True
    return False


def scan_raw_id_module_cache_keys(
    source: str,
    relpath: str,
) -> list[tuple[int, str, str, str]]:
    """Return ``[(lineno, cache_name, fn_name, snippet)]`` for raw ``id(...)`` dict-key tuples."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()

    mod_caches: set[str] = set()
    id_key_helpers: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if _is_module_cache_dict_expr(stmt.value):
                mod_caches.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign) and _is_module_cache_dict_expr(stmt.value):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    mod_caches.add(t.id)
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                nm = alias.asname or alias.name
                if _is_imported_cache_symbol(nm):
                    mod_caches.add(nm)
        elif isinstance(stmt, ast.FunctionDef):
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Return)
                    and isinstance(sub.value, ast.Tuple)
                    and _expr_has_raw_id(sub.value, set())
                ):
                    id_key_helpers.add(stmt.name)

    if not mod_caches:
        return []

    def _is_id_tuple_key(expr: ast.expr, tuple_vars: set[str], id_vars: set[str]) -> bool:
        if isinstance(expr, ast.Tuple):
            return _expr_has_raw_id(expr, id_vars)
        if isinstance(expr, ast.Name) and expr.id in tuple_vars:
            return True
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in id_key_helpers:
            return True
        return False

    hits: list[tuple[int, str, str, str]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        id_vars: set[str] = set()
        tuple_vars: set[str] = set()
        for _ in range(3):
            for n in ast.walk(fn):
                if isinstance(n, ast.Assign):
                    targets = [t.id for t in n.targets if isinstance(t, ast.Name)]
                    if not targets:
                        continue
                    if isinstance(n.value, ast.Tuple) and _expr_has_raw_id(n.value, id_vars):
                        tuple_vars.update(targets)
                    elif (
                        isinstance(n.value, ast.Call)
                        and isinstance(n.value.func, ast.Name)
                        and n.value.func.id in id_key_helpers
                    ):
                        tuple_vars.update(targets)
                    elif _expr_has_raw_id(n.value, id_vars):
                        id_vars.update(targets)

        seen_in_fn: set[str] = set()
        for n in ast.walk(fn):
            cache_name: str | None = None
            key_expr: ast.expr | None = None
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in mod_caches:
                cache_name, key_expr = n.value.id, n.slice
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id in mod_caches
                and n.func.attr in ("get", "pop", "setdefault")
                and n.args
            ):
                cache_name, key_expr = n.func.value.id, n.args[0]
            if cache_name is not None and key_expr is not None and _is_id_tuple_key(key_expr, tuple_vars, id_vars):
                if cache_name not in seen_in_fn:
                    seen_in_fn.add(cache_name)
                    hits.append((n.lineno, cache_name, fn.name, lines[n.lineno - 1].strip()))

    hits.sort(key=lambda item: item[0])
    return hits


def test_no_raw_id_in_module_cache_key_tuples():
    """Wave 27F (repo-wide): forbid new raw ``id(...)`` dict-key tuples across ALL of ``src/`` & ``services/``."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "id(" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_raw_id_module_cache_keys(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        zero_tol = [h for h in hits if h[1] in _ZERO_TOLERANCE_ID_CACHES]
        if zero_tol:
            detail = "; ".join(f"L{ln} {c} ({fn}): {s}" for ln, c, fn, s in zero_tol)
            violations.append(f"{rel} (zero-tolerance sealed cache): {detail}")
        budget = _LEGACY_RAW_ID_CACHE_KEY_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} {c} ({fn}): {s}" for ln, c, fn, s in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE cache-no-raw-id-key: got raw id(...) in module-level cache dict-key tuple(s) ["
        + " | ".join(violations) + "]; "
        "want weakref.ref(obj) + weakref.finalize eviction or value keys (_mesh_key, shape/digest); "
        "why Python reuses memory addresses after GC so raw id(...) keys silently return stale cache entries; "
        "fix key by weakref.ref(obj) with weakref.finalize(..., cache.pop, key, None) or immutable value keys."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_LEGACY_RAW_ID_CACHE_KEY_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE cache-no-raw-id-key (exact ratchet): stale _LEGACY_RAW_ID_CACHE_KEY_RATCHET "
        "entries have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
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


def test_control_gw_jax_release_stage_caches():
    dead = (
        "from runtime import release_stage_caches\n"
        "def run_gw():\n"
        "    return 42\n"
    )
    assert scan_gw_jax_release_stage_caches_calls(dead, "src/gw/gw_jax.py") == []

    live = (
        "import runtime\n"
        "from runtime import release_stage_caches\n"
        "def run_gw():\n"
        "    release_stage_caches()\n"
        "    runtime.release_stage_caches()\n"
    )
    assert scan_gw_jax_release_stage_caches_calls(live, "src/gw/gw_jax.py") == [4, 5]


def test_control_raw_id_module_cache_keys():
    sample = (
        "import weakref\n"
        "_CHI_PRECOMPILED_SUBTILE_ROOM: dict = {}\n"
        "_SAFE_CACHE: dict = {}\n"
        "def bad_use(plan, n):\n"
        "    pre_key = (n, id(plan))\n"
        "    _CHI_PRECOMPILED_SUBTILE_ROOM[pre_key] = 1\n"
        "    return _CHI_PRECOMPILED_SUBTILE_ROOM.get((n, id(plan)))\n"
        "def good_use(plan, n):\n"
        "    ref = weakref.ref(plan)\n"
        "    key = (n, ref)\n"
        "    _SAFE_CACHE[key] = 1\n"
        "    local_seen = set()\n"
        "    local_seen.add((id(plan), n))\n"
        "    return _SAFE_CACHE.get(key)\n"
    )
    hits = scan_raw_id_module_cache_keys(sample, "src/gw/w_isdf.py")
    assert [(ln, c, fn) for ln, c, fn, _ in hits] == [
        (6, "_CHI_PRECOMPILED_SUBTILE_ROOM", "bad_use"),
    ], hits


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
