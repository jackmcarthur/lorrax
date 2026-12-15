"""AST lint gate (Wave 35 — Rule 10M): internal imports, lazy-export tables, module attrs & ``make_array_from_callback`` hygiene.

Pure-stdlib login-node gate (zero JAX, NumPy, h5py, or ``src`` imports) runnable
with plain ``python3 tools/lint/test_internal_imports_and_callbacks_lint.py``,
under ``pytest tools/lint/``, and automatically discovered by
``tools/release_check.sh`` (target wall time < 2.5 s via single-pass parallel
LPT parsing).

Enforces five invariants across all tracked Python sources under ``src/`` and
``services/*/src/``:

1. **``test_internal_imports_resolve`` (0 violations allowed)**:
   Every ``from X import Y`` (top-level AND function/class/if/try lazy,
   absolute AND relative ``level > 0``), ``import X``, and
   ``importlib.import_module("literal")`` targeting any of the 8 internal
   package roots must resolve to a real runtime binding (or submodule) in the
   target module. Understands tuple-unpack assigns, ``_LAZY_EXPORTS``,
   ``_LAZY_RUNTIME_HELPERS``, ``w_isdf._FACADE_OWNERS``,
   ``_DEFERRED_EXPORTS`` + ``_load_deps()``, module ``__getattr__``, and
   submodules, while separating ``if TYPE_CHECKING:`` bindings so runtime
   imports of ``TYPE_CHECKING``-only names fail.
2. **``test_lazy_export_tables_and_all_valid`` (0 violations allowed)**:
   Every target in ``_LAZY_EXPORTS``, ``_LAZY_RUNTIME_HELPERS``,
   ``_FACADE_OWNERS``, ``__getattr__`` delegation tables, ``_DEFERRED_EXPORTS``,
   and ``__all__`` resolves.
3. **``test_internal_module_attr_and_getattr_valid`` (0 violations allowed)**:
   Scope-local aliases for imported internal modules (``import a.b as m``,
   ``from a import b as m``, ``m = importlib.import_module(...)``) verify every
   ``m.attr`` load and 2-arg ``getattr(m, "attr")`` exists in the target module.
4. **``test_no_raw_make_array_from_callback_dict_lookup``**:
   - **Hard 0 ratchet** on any ``make_array_from_callback(shape, sharding, cb)``
     whose callback indexes a dict/mapping by raw ``sl`` or
     ``(slice(0, n), ...)``, or uses ``sl[k].start`` without ``or 0`` /
     ``is None`` / ``.indices(...)``.
   - **Shrinking monotonic per-file upper-bound ratchet** on raw
     ``make_array_from_callback`` / ``make_array_from_single_device_arrays`` /
     ``make_array_from_process_local_data`` outside the 5 canonical placement
     owners (``lxkit/placement.py``, ``common/collectives.py``,
     ``file_io/_slab_io_{ffi,rank,serial}.py``) so zero new raw calls can ever
     be added.
5. **``test_lint_catches_regressions``**:
   Synthetic AST self-tests proving every check above catches real regressions.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import multiprocessing
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]

_MAKE_ARRAY_FUNCS = frozenset({
    "make_array_from_callback",
    "make_array_from_single_device_arrays",
    "make_array_from_process_local_data",
})

#: Canonical placement owners allowed to call raw ``jax.make_array_from_*``.
_CANONICAL_PLACEMENT_OWNERS = frozenset({
    "services/lxkit/src/lxkit/placement.py",
    "src/common/collectives.py",
    "src/file_io/_slab_io_ffi.py",
    "src/file_io/_slab_io_rank.py",
    "src/file_io/_slab_io_serial.py",
})

#: Shrinking monotonic per-file upper-bound ratchet (``count <= allowed``) for
#: legacy raw ``make_array_from_*`` calls outside canonical placement owners.
#: Zero new files or increased counts may ever be added; counts may only shrink.
_RAW_MAKE_ARRAY_RATCHET: dict[str, int] = {
    "services/wfn_loader/src/wfn_loader/loader.py": 1,
    "src/bandstructure/fh_interp.py": 2,
    "src/centroid/refine_face.py": 6,
    "src/centroid/refine_probes.py": 3,
    "src/centroid/refine_sketch.py": 9,
    "src/gw/isdf_fitting.py": 5,
    "src/gw/mpa/sigma_pole_source.py": 1,
    "src/gw/qsgw_utils.py": 1,
    "src/gw/tangential_local.py": 1,
    "src/gw/tangential_sectors.py": 1,
    "src/gw/v_q_g_flat.py": 1,
    "src/tdagw/model.py": 1,
    "src/tdagw/tdgw_bridge.py": 1,
}

#: Mapping-suggestive variable suffixes/names used to flag raw ``sl`` dict lookups
#: even when a dict arrives as an untyped parameter.
_MAPPING_NAME_TOKENS = (
    "dict", "map", "lookup", "by_slice", "by_idx", "by_index",
    "by_key", "by_dev", "shard_map", "shards_by", "payload",
)

_DICT_CTOR_NAMES = frozenset({
    "dict", "defaultdict", "OrderedDict", "ChainMap", "MappingProxyType",
})
_DICT_TYPE_NAMES = frozenset({
    "dict", "Dict", "Mapping", "MutableMapping", "DefaultDict", "OrderedDict",
})
_DICT_METHOD_PRODUCERS = frozenset({
    "addressable_devices_indices_map", "devices_indices_map",
})


# ---------------------------------------------------------------------------
# Compact, pickle-friendly per-file AST summary
# ---------------------------------------------------------------------------

@dataclass
class ModuleSummary:
    relpath: str
    module: str
    is_package: bool
    runtime_bindings: set[str] = field(default_factory=set)
    tc_bindings: set[str] = field(default_factory=set)
    star_imports: list[tuple[int, str, bool]] = field(default_factory=list)
    # (lineno, kind, target_mod, imported_name_or_None, in_tc)
    imports: list[tuple[int, str, str, str | None, bool]] = field(default_factory=list)
    # (lineno, table_name, export_name, target_mod, target_attr_or_None)
    lazy_table_entries: list[tuple[int, str, str, str, str | None]] = field(default_factory=list)
    # (lineno, export_name)
    all_entries: list[tuple[int, str]] = field(default_factory=list)
    # (lineno, export_name)
    deferred_exports: list[tuple[int, str]] = field(default_factory=list)
    load_deps_bindings: set[str] = field(default_factory=set)
    load_deps_exposes_all_public: bool = False
    has_load_deps: bool = False
    # Names synthesized directly by __getattr__ without delegating to another module
    getattr_local_exports: set[str] = field(default_factory=set)
    # (lineno, alias_name, target_mod, attr_name, kind, in_tc)
    attr_accesses: list[tuple[int, str, str, str, str, bool]] = field(default_factory=list)
    # (lineno, detail)
    callback_hazards: list[tuple[int, str]] = field(default_factory=list)
    # (lineno, func_name)
    raw_make_array_calls: list[tuple[int, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Path & module-name utilities
# ---------------------------------------------------------------------------

def _discover_source_roots(root: Path = ROOT) -> list[Path]:
    """Return ``src/`` plus every ``services/*/src/`` under ``root``."""
    roots: list[Path] = []
    src_root = root / "src"
    if src_root.is_dir():
        roots.append(src_root)
    services_dir = root / "services"
    if services_dir.is_dir():
        for entry in sorted(services_dir.iterdir()):
            cand = entry / "src"
            if cand.is_dir():
                roots.append(cand)
    return roots


def _relpath_to_module(relpath: str) -> tuple[str, bool] | None:
    """Map a repo-relative ``src/...`` or ``services/*/src/...`` path to ``(module, is_package)``."""
    parts = Path(relpath).parts
    if len(parts) >= 2 and parts[0] == "src":
        sub = parts[1:]
    elif len(parts) >= 4 and parts[0] == "services" and parts[2] == "src":
        sub = parts[3:]
    else:
        return None
    if not sub or not sub[-1].endswith(".py"):
        return None
    stem = sub[-1][:-3]
    if stem == "__init__":
        if len(sub) == 1:
            return None
        return ".".join(sub[:-1]), True
    return ".".join((*sub[:-1], stem)), False


def _repo_python_files(root: Path = ROOT) -> list[tuple[str, str, str, bool]]:
    """Return ``(abs_path, relpath, module, is_package)`` sorted largest-first (LPT)."""
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "--", "src/", "services/"],
        text=True,
    ).splitlines()
    items: list[tuple[int, str, str, str, bool]] = []
    for rel in sorted(set(out)):
        if not rel.endswith(".py"):
            continue
        if "/tests/" in rel or "/bench/" in rel:
            continue
        if rel.startswith("src/ffi/cpp/"):
            # Build/staging harness scripts live outside the Python runtime package tree.
            continue
        mod_info = _relpath_to_module(rel)
        if mod_info is None:
            continue
        full = root / rel
        if not full.is_file():
            continue
        mod_name, is_pkg = mod_info
        try:
            size = full.stat().st_size
        except OSError:
            size = 0
        items.append((size, str(full), rel, mod_name, is_pkg))
    # Largest-first (LPT) scheduling minimizes worker tail latency.
    items.sort(key=lambda x: (-x[0], x[2]))
    return [(abs_p, rel, mod, is_pkg) for _, abs_p, rel, mod, is_pkg in items]


def _resolve_relative_module(
    current_mod: str, is_package: bool, level: int, mod_tail: str | None,
) -> str:
    """Resolve an AST ``ImportFrom`` (or relative ``importlib.import_module``) to a dotted name."""
    if level <= 0:
        return mod_tail or ""
    pkg = current_mod if is_package else current_mod.rsplit(".", 1)[0] if "." in current_mod else ""
    parts = pkg.split(".") if pkg else []
    up = level - 1
    if up > len(parts):
        return ""
    base = parts[: len(parts) - up] if up > 0 else parts
    if mod_tail:
        base = [*base, *mod_tail.split(".")]
    return ".".join(p for p in base if p)


def _resolve_importlib_target(
    call: ast.Call, current_mod: str, is_package: bool,
) -> str | None:
    """Return resolved dotted module name for ``importlib.import_module('lit'[, pkg])`` or ``None``."""
    fn = call.func
    is_import_mod = (
        (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
        or (isinstance(fn, ast.Name) and fn.id == "import_module")
    )
    if not is_import_mod or not call.args:
        return None
    arg0 = call.args[0]
    if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
        return None
    raw = arg0.value.strip()
    if not raw:
        return None
    if raw.startswith("."):
        dots = len(raw) - len(raw.lstrip("."))
        tail = raw[dots:] or None
        # Check optional package argument (defaults to current package if __name__ / __package__).
        pkg_arg = call.args[1] if len(call.args) >= 2 else None
        if pkg_arg is None:
            for kw in call.keywords:
                if kw.arg == "package":
                    pkg_arg = kw.value
                    break
        if isinstance(pkg_arg, ast.Constant) and isinstance(pkg_arg.value, str):
            return _resolve_relative_module(pkg_arg.value, True, dots, tail)
        return _resolve_relative_module(current_mod, is_package, dots, tail)
    return raw


# ---------------------------------------------------------------------------
# AST helpers for bindings, TYPE_CHECKING, and constant collections
# ---------------------------------------------------------------------------

def _is_type_checking_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "TYPE_CHECKING":
        return True
    if isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING":
        return True
    return False


def _type_checking_branch_polarities(test: ast.AST) -> tuple[bool | None, bool | None]:
    """Return ``(body_is_tc, orelse_is_tc)`` for an ``if`` test, or ``(None, None)`` if unrelated."""
    if _is_type_checking_expr(test):
        return True, False
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_type_checking_expr(test.operand):
        return False, True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        if any(_is_type_checking_expr(v) for v in test.values):
            return True, None
    return None, None


def _extract_target_names(target: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_extract_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.extend(_extract_target_names(target.value))
    return names


def _extract_str_collection(
    node: ast.AST,
    known_collections: dict[str, list[tuple[str, int]]],
) -> list[tuple[str, int]] | None:
    """Evaluate a literal tuple/list/set/frozenset/dict-keys of strings (supporting ``*VAR``, ``|``, ``+``)."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out: list[tuple[str, int]] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append((elt.value, int(elt.lineno)))
            elif isinstance(elt, ast.Starred) and isinstance(elt.value, ast.Name):
                ref = known_collections.get(elt.value.id)
                if ref is not None:
                    out.extend((s, int(elt.lineno)) for s, _ in ref)
            else:
                return None
        return out
    if isinstance(node, ast.Dict):
        out = []
        for k, v in zip(node.keys, node.values):
            if k is None and isinstance(v, ast.Name):
                ref = known_collections.get(v.id)
                if ref is not None:
                    out.extend((s, int(v.lineno)) for s, _ in ref)
            elif isinstance(k, ast.Constant) and isinstance(k.value, str):
                out.append((k.value, int(k.lineno)))
            else:
                return None
        return out
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"frozenset", "set", "tuple", "list"}
        and len(node.args) == 1
        and not node.keywords
    ):
        return _extract_str_collection(node.args[0], known_collections)
    if isinstance(node, ast.Name) and node.id in known_collections:
        return list(known_collections[node.id])
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.BitOr)):
        left = _extract_str_collection(node.left, known_collections)
        right = _extract_str_collection(node.right, known_collections)
        if left is not None and right is not None:
            return [*left, *right]
    return None


def _extract_lazy_dict(
    node: ast.AST,
    current_mod: str,
    is_package: bool,
    table_name: str,
) -> list[tuple[int, str, str, str, str | None]]:
    """Parse ``_LAZY_EXPORTS`` / ``_LAZY_RUNTIME_HELPERS`` dict literal ``{k: (mod, attr_or_None)}``."""
    entries: list[tuple[int, str, str, str, str | None]] = []
    if not isinstance(node, ast.Dict):
        return entries
    for k, v in zip(node.keys, node.values):
        if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
            continue
        if not (isinstance(v, (ast.Tuple, ast.List)) and len(v.elts) == 2):
            continue
        m_node, a_node = v.elts
        if not (isinstance(m_node, ast.Constant) and isinstance(m_node.value, str)):
            continue
        raw_mod = m_node.value
        if raw_mod.startswith("."):
            dots = len(raw_mod) - len(raw_mod.lstrip("."))
            target_mod = _resolve_relative_module(current_mod, is_package, dots, raw_mod[dots:] or None)
        else:
            target_mod = raw_mod
        if isinstance(a_node, ast.Constant) and (a_node.value is None or isinstance(a_node.value, str)):
            entries.append((int(k.lineno), table_name, k.value, target_mod, a_node.value))
    return entries


def _extract_facade_owners(
    node: ast.AST,
    known_collections: dict[str, list[tuple[str, int]]],
    top_mod_aliases: dict[str, str],
) -> list[tuple[int, str, str, str, str | None]]:
    """Parse ``_FACADE_OWNERS`` dict literals and ``{**{name: mod for name in _LIST}, ...}``."""
    entries: list[tuple[int, str, str, str, str | None]] = []
    if not isinstance(node, ast.Dict):
        return entries
    for k, v in zip(node.keys, node.values):
        if k is None and isinstance(v, ast.DictComp):
            # Pattern: {name: _owner_mod for name in _REEXPORTS}
            if (
                len(v.generators) == 1
                and isinstance(v.key, ast.Name)
                and isinstance(v.value, ast.Name)
                and isinstance(v.generators[0].target, ast.Name)
                and v.generators[0].target.id == v.key.id
                and isinstance(v.generators[0].iter, ast.Name)
            ):
                owner_mod = top_mod_aliases.get(v.value.id)
                names = known_collections.get(v.generators[0].iter.id)
                if owner_mod and names is not None:
                    for sym, ln in names:
                        entries.append((ln, "_FACADE_OWNERS", sym, owner_mod, sym))
        elif isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Name):
            owner_mod = top_mod_aliases.get(v.id)
            if owner_mod:
                entries.append((int(k.lineno), "_FACADE_OWNERS", k.value, owner_mod, k.value))
    return entries


def _analyze_load_deps(
    fn: ast.FunctionDef,
    summary: ModuleSummary,
) -> None:
    """Collect bindings populated into module globals by ``def _load_deps()``."""
    summary.has_load_deps = True
    local_names: set[str] = set()
    global_names: set[str] = set()
    exposes_public_locals = False

    def _visit_stmts(stmts: list[ast.stmt]) -> None:
        nonlocal exposes_public_locals
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                local_names.add(st.name)
                continue
            if isinstance(st, ast.Global):
                global_names.update(st.names)
            elif isinstance(st, ast.Import):
                for alias in st.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    local_names.add(bound)
            elif isinstance(st, ast.ImportFrom):
                for alias in st.names:
                    if alias.name != "*":
                        local_names.add(alias.asname or alias.name)
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    for nm in _extract_target_names(t):
                        local_names.add(nm)
                    if (
                        isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Call)
                        and isinstance(t.value.func, ast.Name)
                        and t.value.func.id == "globals"
                        and isinstance(t.slice, ast.Constant)
                        and isinstance(t.slice.value, str)
                    ):
                        summary.runtime_bindings.add(t.slice.value)
                        local_names.add(t.slice.value)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                local_names.update(_extract_target_names(st.target))
            elif isinstance(st, ast.For):
                # Detect: for _k, _v in locals().items(): if not _k.startswith("_"): globals().setdefault(_k, _v)
                if (
                    isinstance(st.iter, ast.Call)
                    and isinstance(st.iter.func, ast.Attribute)
                    and st.iter.func.attr == "items"
                    and isinstance(st.iter.func.value, ast.Call)
                    and isinstance(st.iter.func.value.func, ast.Name)
                    and st.iter.func.value.func.id == "locals"
                ):
                    for sub in ast.walk(st):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr in {"setdefault", "update"}
                            and isinstance(sub.func.value, ast.Call)
                            and isinstance(sub.func.value.func, ast.Name)
                            and sub.func.value.func.id == "globals"
                        ):
                            exposes_public_locals = True
                _visit_stmts(st.body)
                _visit_stmts(st.orelse)
            elif isinstance(st, (ast.If, ast.While, ast.With, ast.AsyncWith)):
                _visit_stmts(st.body)
                _visit_stmts(st.orelse if hasattr(st, "orelse") else [])
            elif isinstance(st, ast.Try):
                _visit_stmts(st.body)
                for h in st.handlers:
                    _visit_stmts(h.body)
                _visit_stmts(st.orelse)
                _visit_stmts(st.finalbody)

    _visit_stmts(fn.body)
    summary.load_deps_bindings.update(local_names)
    summary.load_deps_bindings.update(global_names)
    summary.load_deps_exposes_all_public = exposes_public_locals
    # Any explicit ``global X`` assigned inside _load_deps is also a runtime global.
    for nm in global_names:
        if nm in local_names:
            summary.runtime_bindings.add(nm)


def _analyze_module_getattr(
    fn: ast.FunctionDef,
    summary: ModuleSummary,
    known_collections: dict[str, list[tuple[str, int]]],
) -> None:
    """Extract lazy exports & delegation targets from module-level ``def __getattr__(name)``."""
    param = fn.args.args[0].arg if fn.args.args else "name"

    def _matched_names(test: ast.AST) -> tuple[str | None, list[tuple[str, int]]]:
        """Return ``(collection_name_or_None, [(name, lineno), ...])`` matched by ``test``."""
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            left, op, right = test.left, test.ops[0], test.comparators[0]
            if isinstance(left, ast.Name) and left.id == param:
                if isinstance(op, ast.Eq) and isinstance(right, ast.Constant) and isinstance(right.value, str):
                    return None, [(right.value, int(right.lineno))]
                if isinstance(op, ast.In):
                    if isinstance(right, ast.Name):
                        if right.id == "__all__":
                            return "__all__", [(n, ln) for ln, n in summary.all_entries]
                        if right.id in known_collections:
                            return right.id, list(known_collections[right.id])
                    vals = _extract_str_collection(right, known_collections)
                    if vals is not None:
                        return None, vals
        return None, []

    def _find_delegated_module(stmts: list[ast.stmt]) -> tuple[str | None, dict[str, tuple[str, str]]]:
        """Inspect an ``if name in ...:`` body for ``from X import sub as _s; return getattr(_s, name)``."""
        mod_aliases: dict[str, str] = {}
        direct_imports: dict[str, tuple[str, str]] = {}
        delegated_mod: str | None = None
        for st in stmts:
            if isinstance(st, ast.Import):
                for al in st.names:
                    mod_aliases[al.asname or al.name.split(".", 1)[0]] = al.name
            elif isinstance(st, ast.ImportFrom):
                base = _resolve_relative_module(summary.module, summary.is_package, st.level, st.module)
                for al in st.names:
                    if al.name == "*":
                        continue
                    bound = al.asname or al.name
                    sub_mod = f"{base}.{al.name}" if base else al.name
                    mod_aliases[bound] = sub_mod
                    direct_imports[bound] = (base, al.name)
            elif isinstance(st, ast.Return) and st.value is not None:
                ret = st.value
                if (
                    isinstance(ret, ast.Call)
                    and isinstance(ret.func, ast.Name)
                    and ret.func.id == "getattr"
                    and len(ret.args) >= 2
                    and isinstance(ret.args[0], ast.Name)
                    and isinstance(ret.args[1], ast.Name)
                    and ret.args[1].id == param
                ):
                    delegated_mod = mod_aliases.get(ret.args[0].id)
                elif isinstance(ret, ast.Name) and ret.id in direct_imports:
                    # Single-name lazy import: ``from X import Foo as _fn; return _fn``
                    pass
        return delegated_mod, direct_imports

    for st in fn.body:
        if not isinstance(st, ast.If):
            continue
        col_name, names = _matched_names(st.test)
        if names:
            delegated_mod, direct_imports = _find_delegated_module(st.body)
            if delegated_mod is not None:
                tbl = col_name or "__getattr__"
                for sym, ln in names:
                    summary.lazy_table_entries.append((ln, tbl, sym, delegated_mod, sym))
                    summary.runtime_bindings.add(sym)
            elif len(names) == 1 and direct_imports:
                sym, ln = names[0]
                summary.runtime_bindings.add(sym)
                summary.getattr_local_exports.add(sym)
            else:
                for sym, _ in names:
                    summary.runtime_bindings.add(sym)
                    summary.getattr_local_exports.add(sym)
        else:
            # Check pattern: ``if not _DEPS_LOADED ...: _load_deps(); if name in globals(): return globals()[name]``
            calls_load_deps = any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_load_deps"
                for n in ast.walk(st)
            )
            if calls_load_deps and summary.load_deps_exposes_all_public:
                for nm in summary.load_deps_bindings:
                    if not nm.startswith("_"):
                        summary.runtime_bindings.add(nm)


# ---------------------------------------------------------------------------
# Callback hazard detector (Rule 10M-d)
# ---------------------------------------------------------------------------

def _is_dict_expr(node: ast.AST, known_dicts: set[str]) -> bool:
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return True
    if isinstance(node, ast.Name) and node.id in known_dicts:
        return True
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in _DICT_CTOR_NAMES:
            return True
        if isinstance(fn, ast.Attribute):
            if fn.attr in _DICT_CTOR_NAMES or fn.attr in _DICT_METHOD_PRODUCERS:
                return True
            if fn.attr == "copy" and _is_dict_expr(fn.value, known_dicts):
                return True
    return False


def _is_dict_annotation(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Name) and ann.id in _DICT_TYPE_NAMES:
        return True
    if isinstance(ann, ast.Attribute) and ann.attr in _DICT_TYPE_NAMES:
        return True
    if isinstance(ann, ast.Subscript):
        return _is_dict_annotation(ann.value)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _is_dict_annotation(ann.left) or _is_dict_annotation(ann.right)
    return False


def _name_suggests_mapping(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _MAPPING_NAME_TOKENS)


def _collect_dict_names_in_scope(
    stmts: list[ast.stmt],
    args: ast.arguments | None = None,
    inherited: set[str] | None = None,
) -> set[str]:
    dicts = set(inherited) if inherited else set()
    if args is not None:
        all_args = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        if args.vararg:
            all_args.append(args.vararg)
        if args.kwarg:
            all_args.append(args.kwarg)
        for a in all_args:
            if _is_dict_annotation(a.annotation):
                dicts.add(a.arg)
            else:
                dicts.discard(a.arg)
        if args.kwarg:
            dicts.add(args.kwarg.arg)

    def _walk_stmts(body: list[ast.stmt]) -> None:
        for st in body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.Assign):
                is_d = _is_dict_expr(st.value, dicts)
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        if is_d:
                            dicts.add(t.id)
                        else:
                            dicts.discard(t.id)
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                if _is_dict_annotation(st.annotation) or (st.value is not None and _is_dict_expr(st.value, dicts)):
                    dicts.add(st.target.id)
                elif st.value is not None:
                    dicts.discard(st.target.id)
            elif isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _walk_stmts(st.body)
                _walk_stmts(getattr(st, "orelse", []))
            elif isinstance(st, ast.Try):
                _walk_stmts(st.body)
                for h in st.handlers:
                    _walk_stmts(h.body)
                _walk_stmts(st.orelse)
                _walk_stmts(st.finalbody)

    _walk_stmts(stmts)
    return dicts


def _is_slice_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "slice"


def _contains_slice_ctor_in_tuple(node: ast.AST) -> bool:
    """True when ``node`` is a tuple literal containing ``slice(...)`` (e.g. ``(slice(0, n), ...)``)."""
    if isinstance(node, ast.Tuple):
        return any(_is_slice_call(elt) for elt in node.elts)
    return False


def _is_raw_slice_key(node: ast.AST, sl_param: str, raw_sl_aliases: set[str], tuple_sl_aliases: set[str]) -> str | None:
    """Return a hazard reason if ``node`` is a raw slice-tuple key (``sl`` or ``(slice(...), ...)``)."""
    if isinstance(node, ast.Name):
        if node.id == sl_param or node.id in raw_sl_aliases:
            return f"raw slice tuple '{node.id}'"
        if node.id in tuple_sl_aliases:
            return f"raw '(slice(...), ...)' tuple alias '{node.id}'"
    if _contains_slice_ctor_in_tuple(node):
        return "raw '(slice(...), ...)' tuple"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tuple":
        if len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
            if _is_slice_call(node.args[0].elt):
                return "raw 'tuple(slice(...) for ...)'"
    return None


def _is_slice_elem_expr(node: ast.AST, sl_param: str, sl_elem_vars: set[str]) -> bool:
    """True when ``node`` denotes one ``slice`` object extracted from ``sl`` (e.g. ``sl[0]`` or ``s``)."""
    if isinstance(node, ast.Name) and node.id in sl_elem_vars:
        return True
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == sl_param
        and not isinstance(node.slice, ast.Slice)
    ):
        return True
    return False


def _is_none_check_on(test: ast.AST, target_dump: str) -> bool:
    """True when ``test`` checks ``<target> is None`` / ``is not None`` / ``== None`` / ``!= None``."""
    for sub in ast.walk(test):
        if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and len(sub.comparators) == 1:
            op = sub.ops[0]
            if isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                l_is_none = isinstance(sub.left, ast.Constant) and sub.left.value is None
                r_is_none = isinstance(sub.comparators[0], ast.Constant) and sub.comparators[0].value is None
                if r_is_none and ast.dump(sub.left) == target_dump:
                    return True
                if l_is_none and ast.dump(sub.comparators[0]) == target_dump:
                    return True
    return False


def _check_callback_body(
    cb_node: ast.Lambda | ast.FunctionDef,
    outer_dicts: set[str],
    call_lineno: int,
) -> list[tuple[int, str]]:
    """Inspect a ``make_array_from_callback`` callback for dict-by-slice lookup & unguarded ``.start``."""
    hazards: list[tuple[int, str]] = []
    pos_args = [*cb_node.args.posonlyargs, *cb_node.args.args]
    if not pos_args:
        return hazards
    sl_param = pos_args[0].arg

    # Track default-arg dict bindings (e.g. ``lambda ix, p=payload: ...``)
    local_dicts = set(outer_dicts)
    n_defaults = len(cb_node.args.defaults)
    if n_defaults:
        defaulted = pos_args[-n_defaults:]
        for arg, dval in zip(defaulted, cb_node.args.defaults):
            if _is_dict_expr(dval, outer_dicts) or _is_dict_annotation(arg.annotation):
                local_dicts.add(arg.arg)
            else:
                local_dicts.discard(arg.arg)
    for arg in pos_args[: len(pos_args) - n_defaults]:
        if _is_dict_annotation(arg.annotation):
            local_dicts.add(arg.arg)
        else:
            local_dicts.discard(arg.arg)

    if isinstance(cb_node, ast.FunctionDef):
        local_dicts = _collect_dict_names_in_scope(cb_node.body, args=None, inherited=local_dicts)

    # Track aliases inside callback body:
    # - raw_sl_aliases: ``k = sl``
    # - tuple_sl_aliases: ``k = (slice(0, n), ...)``
    # - sl_elem_vars: ``s = sl[0]``, ``s0, s1 = sl``, ``for s in sl:``
    # - start_vars: ``st = sl[0].start`` -> lineno (must be checked for None or ``or 0``)
    raw_sl_aliases: set[str] = set()
    tuple_sl_aliases: set[str] = set()
    sl_elem_vars: set[str] = set()
    start_vars: dict[str, int] = {}
    guarded_start_vars: set[str] = set()
    safe_start_node_ids: set[int] = set()

    if isinstance(cb_node, ast.FunctionDef):
        for st in ast.walk(cb_node):
            if isinstance(st, ast.Assign):
                if isinstance(st.value, ast.Name) and st.value.id == sl_param:
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            raw_sl_aliases.add(t.id)
                        elif isinstance(t, (ast.Tuple, ast.List)):
                            sl_elem_vars.update(_extract_target_names(t))
                elif _contains_slice_ctor_in_tuple(st.value):
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            tuple_sl_aliases.add(t.id)
                elif _is_slice_elem_expr(st.value, sl_param, sl_elem_vars):
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            sl_elem_vars.add(t.id)
                elif (
                    isinstance(st.value, ast.Attribute)
                    and st.value.attr == "start"
                    and _is_slice_elem_expr(st.value.value, sl_param, sl_elem_vars)
                ):
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            start_vars[t.id] = int(st.value.lineno)
                            safe_start_node_ids.add(id(st.value))
            elif isinstance(st, ast.For):
                if isinstance(st.iter, ast.Name) and st.iter.id == sl_param:
                    sl_elem_vars.update(_extract_target_names(st.target))
                elif (
                    isinstance(st.iter, ast.Call)
                    and isinstance(st.iter.func, ast.Name)
                    and st.iter.func.id == "enumerate"
                    and st.iter.args
                    and isinstance(st.iter.args[0], ast.Name)
                    and st.iter.args[0].id == sl_param
                    and isinstance(st.target, (ast.Tuple, ast.List))
                    and len(st.target.elts) == 2
                ):
                    sl_elem_vars.update(_extract_target_names(st.target.elts[1]))

    # Also handle comprehension loop vars: ``for s in sl`` inside Lambda or FunctionDef.
    for node in ast.walk(cb_node):
        if isinstance(node, ast.comprehension):
            if isinstance(node.iter, ast.Name) and node.iter.id == sl_param:
                sl_elem_vars.update(_extract_target_names(node.target))
            elif (
                isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "enumerate"
                and node.iter.args
                and isinstance(node.iter.args[0], ast.Name)
                and node.iter.args[0].id == sl_param
                and isinstance(node.target, (ast.Tuple, ast.List))
                and len(node.target.elts) == 2
            ):
                sl_elem_vars.update(_extract_target_names(node.target.elts[1]))

    # Mark all guarded ``.start`` occurrences (``or 0``, ``is None``, ``IfExp``/``If`` guards).
    for node in ast.walk(cb_node):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) >= 2:
            first = node.values[0]
            if isinstance(first, ast.Attribute) and first.attr == "start":
                safe_start_node_ids.add(id(first))
            elif isinstance(first, ast.Name) and first.id in start_vars:
                guarded_start_vars.add(first.id)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op = node.ops[0]
            if isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                for side, other in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
                    if isinstance(other, ast.Constant) and other.value is None:
                        if isinstance(side, ast.Attribute) and side.attr == "start":
                            safe_start_node_ids.add(id(side))
                        elif isinstance(side, ast.Name) and side.id in start_vars:
                            guarded_start_vars.add(side.id)
        elif isinstance(node, (ast.IfExp, ast.If)):
            # Any ``expr.start`` checked for None in ``node.test`` is safe inside ``node.body`` / ``node.orelse``.
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Attribute) and sub.attr == "start":
                    tdump = ast.dump(sub)
                    if _is_none_check_on(node.test, tdump):
                        safe_start_node_ids.add(id(sub))
                        branches = (node.body, node.orelse) if isinstance(node, ast.IfExp) else (*node.body, *node.orelse)
                        for br in branches:
                            for ch in ast.walk(br):
                                if isinstance(ch, ast.Attribute) and ch.attr == "start" and ast.dump(ch) == tdump:
                                    safe_start_node_ids.add(id(ch))
                elif isinstance(sub, ast.Name) and sub.id in start_vars:
                    if _is_none_check_on(node.test, ast.dump(sub)):
                        guarded_start_vars.add(sub.id)

    # Now scan callback expressions for hazards.
    for node in ast.walk(cb_node):
        # 1a. Subscript ``obj[key]``
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            key = node.slice
            reason = _is_raw_slice_key(key, sl_param, raw_sl_aliases, tuple_sl_aliases)
            if reason is not None:
                is_tuple_slice = _contains_slice_ctor_in_tuple(key) or (
                    isinstance(key, ast.Name) and key.id in tuple_sl_aliases
                )
                is_dict_target = _is_dict_expr(node.value, local_dicts) or (
                    isinstance(node.value, ast.Name) and _name_suggests_mapping(node.value.id)
                ) or (
                    isinstance(node.value, ast.Attribute) and _name_suggests_mapping(node.value.attr)
                )
                if is_tuple_slice or is_dict_target:
                    hazards.append((
                        int(getattr(node, "lineno", call_lineno)),
                        f"make_array_from_callback callback indexes dict/mapping by {reason} "
                        "(slice(None) vs slice(0, n) differs across JAX/mesh backends; "
                        "use lxkit.placement / collectives.put_local_device_shards or normalize with .indices(n))",
                    ))
        # 1b. ``obj.get(sl, ...)`` / ``obj.pop(sl, ...)``
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "pop", "setdefault"}
            and node.args
        ):
            reason = _is_raw_slice_key(node.args[0], sl_param, raw_sl_aliases, tuple_sl_aliases)
            if reason is not None:
                hazards.append((
                    int(getattr(node, "lineno", call_lineno)),
                    f"make_array_from_callback callback calls .{node.func.attr}({reason}) on mapping "
                    "(slice(None) vs slice(0, n) differs across JAX/mesh backends)",
                ))
        # 1c. ``sl in obj`` / ``(slice(...), ...) in obj``
        elif isinstance(node, ast.Compare):
            if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                reason = _is_raw_slice_key(node.left, sl_param, raw_sl_aliases, tuple_sl_aliases)
                if reason is not None:
                    hazards.append((
                        int(getattr(node, "lineno", call_lineno)),
                        f"make_array_from_callback callback tests membership of {reason} in mapping",
                    ))
        # 2. Unguarded ``sl[k].start``
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "start"
            and isinstance(node.ctx, ast.Load)
            and id(node) not in safe_start_node_ids
            and _is_slice_elem_expr(node.value, sl_param, sl_elem_vars)
        ):
            hazards.append((
                int(getattr(node, "lineno", call_lineno)),
                "make_array_from_callback callback reads unguarded 'sl[k].start' "
                "(replicated axes pass slice(None) whose .start is None; use 'sl[k].start or 0', "
                "'0 if sl[k].start is None else sl[k].start', or 'sl[k].indices(dim)')",
            ))

    for var_name, ln in sorted(start_vars.items()):
        if var_name not in guarded_start_vars:
            hazards.append((
                ln,
                f"make_array_from_callback callback assigns unguarded '{var_name} = sl[k].start' "
                "without an 'is None' / 'or 0' guard",
            ))

    return hazards


# ---------------------------------------------------------------------------
# Single-file AST analyzer (executed in worker processes)
# ---------------------------------------------------------------------------

def _analyze_source(source: str, relpath: str, module: str, is_package: bool) -> ModuleSummary:
    tree = ast.parse(source, filename=relpath)
    summary = ModuleSummary(relpath=relpath, module=module, is_package=is_package)

    known_collections: dict[str, list[tuple[str, int]]] = {}
    top_mod_aliases: dict[str, str] = {}
    top_func_defs: dict[str, ast.FunctionDef] = {}
    module_getattr_fn: ast.FunctionDef | None = None
    load_deps_fn: ast.FunctionDef | None = None
    lazy_assigns: list[tuple[str, ast.AST]] = []

    # Pass 1: Module top-level runtime vs TYPE_CHECKING bindings & export tables.
    def _collect_top_stmts(stmts: list[ast.stmt], in_tc: bool) -> None:
        nonlocal module_getattr_fn, load_deps_fn
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                (summary.tc_bindings if in_tc else summary.runtime_bindings).add(st.name)
                if not in_tc and isinstance(st, ast.FunctionDef):
                    top_func_defs[st.name] = st
                    if st.name == "__getattr__":
                        module_getattr_fn = st
                    elif st.name == "_load_deps":
                        load_deps_fn = st
            elif isinstance(st, ast.ClassDef):
                (summary.tc_bindings if in_tc else summary.runtime_bindings).add(st.name)
            elif isinstance(st, ast.Import):
                for al in st.names:
                    bound = al.asname or al.name.split(".", 1)[0]
                    (summary.tc_bindings if in_tc else summary.runtime_bindings).add(bound)
                    if not in_tc:
                        top_mod_aliases[bound] = al.name if al.asname else al.name.split(".", 1)[0]
            elif isinstance(st, ast.ImportFrom):
                base = _resolve_relative_module(module, is_package, st.level, st.module)
                for al in st.names:
                    if al.name == "*":
                        if not in_tc:
                            summary.star_imports.append((int(st.lineno), base, in_tc))
                    else:
                        bound = al.asname or al.name
                        (summary.tc_bindings if in_tc else summary.runtime_bindings).add(bound)
                        if not in_tc and base:
                            top_mod_aliases[bound] = f"{base}.{al.name}"
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    names = _extract_target_names(t)
                    target_set = summary.tc_bindings if in_tc else summary.runtime_bindings
                    target_set.update(names)
                    if (
                        not in_tc
                        and isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Call)
                        and isinstance(t.value.func, ast.Name)
                        and t.value.func.id == "globals"
                        and isinstance(t.slice, ast.Constant)
                        and isinstance(t.slice.value, str)
                    ):
                        summary.runtime_bindings.add(t.slice.value)
                    if not in_tc and isinstance(t, ast.Name):
                        nm = t.id
                        if nm in {"_LAZY_EXPORTS", "_LAZY_RUNTIME_HELPERS", "_FACADE_OWNERS"}:
                            lazy_assigns.append((nm, st.value))
                        col = _extract_str_collection(st.value, known_collections)
                        if col is not None:
                            known_collections[nm] = col
                            if nm == "__all__":
                                summary.all_entries.extend((ln, s) for s, ln in col)
                            elif nm == "_DEFERRED_EXPORTS":
                                summary.deferred_exports.extend((ln, s) for s, ln in col)
                        elif isinstance(st.value, ast.Call):
                            imp_mod = _resolve_importlib_target(st.value, module, is_package)
                            if imp_mod:
                                top_mod_aliases[nm] = imp_mod
            elif isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    names = _extract_target_names(st.target)
                    (summary.tc_bindings if in_tc else summary.runtime_bindings).update(names)
                    if not in_tc and isinstance(st.target, ast.Name):
                        nm = st.target.id
                        if nm in {"_LAZY_EXPORTS", "_LAZY_RUNTIME_HELPERS", "_FACADE_OWNERS"}:
                            lazy_assigns.append((nm, st.value))
                        col = _extract_str_collection(st.value, known_collections)
                        if col is not None:
                            known_collections[nm] = col
                            if nm == "__all__":
                                summary.all_entries.extend((ln, s) for s, ln in col)
                            elif nm == "_DEFERRED_EXPORTS":
                                summary.deferred_exports.extend((ln, s) for s, ln in col)
                else:
                    # Annotation-only declaration (e.g. ``x: int`` inside TYPE_CHECKING or module top):
                    # does NOT create a runtime attribute binding.
                    summary.tc_bindings.update(_extract_target_names(st.target))
            elif isinstance(st, ast.AugAssign):
                if not in_tc and isinstance(st.target, ast.Name):
                    summary.runtime_bindings.add(st.target.id)
                    if st.target.id == "__all__" and isinstance(st.op, ast.Add):
                        col = _extract_str_collection(st.value, known_collections)
                        if col is not None:
                            summary.all_entries.extend((ln, s) for s, ln in col)
            elif isinstance(st, ast.Expr) and not in_tc:
                # Handle ``__all__.extend([...])`` / ``globals().setdefault("X", ...)``
                val = st.value
                if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute):
                    if (
                        isinstance(val.func.value, ast.Name)
                        and val.func.value.id == "__all__"
                        and val.func.attr == "extend"
                        and len(val.args) == 1
                    ):
                        col = _extract_str_collection(val.args[0], known_collections)
                        if col is not None:
                            summary.all_entries.extend((ln, s) for s, ln in col)
                    elif (
                        isinstance(val.func.value, ast.Name)
                        and val.func.value.id == "__all__"
                        and val.func.attr == "append"
                        and len(val.args) == 1
                        and isinstance(val.args[0], ast.Constant)
                        and isinstance(val.args[0].value, str)
                    ):
                        summary.all_entries.append((int(val.args[0].lineno), val.args[0].value))
                    elif (
                        isinstance(val.func.value, ast.Call)
                        and isinstance(val.func.value.func, ast.Name)
                        and val.func.value.func.id == "globals"
                        and val.func.attr == "setdefault"
                        and val.args
                        and isinstance(val.args[0], ast.Constant)
                        and isinstance(val.args[0].value, str)
                    ):
                        summary.runtime_bindings.add(val.args[0].value)
            elif isinstance(st, ast.If):
                b_tc, e_tc = _type_checking_branch_polarities(st.test)
                _collect_top_stmts(st.body, in_tc if b_tc is None else b_tc)
                _collect_top_stmts(st.orelse, in_tc if e_tc is None else e_tc)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                if not in_tc:
                    summary.runtime_bindings.update(_extract_target_names(st.target))
                _collect_top_stmts(st.body, in_tc)
                _collect_top_stmts(st.orelse, in_tc)
            elif isinstance(st, ast.While):
                _collect_top_stmts(st.body, in_tc)
                _collect_top_stmts(st.orelse, in_tc)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                if not in_tc:
                    for item in st.items:
                        if item.optional_vars is not None:
                            summary.runtime_bindings.update(_extract_target_names(item.optional_vars))
                _collect_top_stmts(st.body, in_tc)
            elif isinstance(st, ast.Try):
                _collect_top_stmts(st.body, in_tc)
                for h in st.handlers:
                    if not in_tc and h.name:
                        summary.runtime_bindings.add(h.name)
                    _collect_top_stmts(h.body, in_tc)
                _collect_top_stmts(st.orelse, in_tc)
                _collect_top_stmts(st.finalbody, in_tc)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                for case in st.cases:
                    _collect_top_stmts(case.body, in_tc)

    _collect_top_stmts(tree.body, in_tc=False)

    # Materialize lazy-export tables, _FACADE_OWNERS, _load_deps, and __getattr__.
    for tbl_name, val_node in lazy_assigns:
        if tbl_name in {"_LAZY_EXPORTS", "_LAZY_RUNTIME_HELPERS"}:
            entries = _extract_lazy_dict(val_node, module, is_package, tbl_name)
            summary.lazy_table_entries.extend(entries)
            for _, _, exp_name, _, _ in entries:
                summary.runtime_bindings.add(exp_name)
        elif tbl_name == "_FACADE_OWNERS":
            entries = _extract_facade_owners(val_node, known_collections, top_mod_aliases)
            summary.lazy_table_entries.extend(entries)
            for _, _, exp_name, _, _ in entries:
                summary.runtime_bindings.add(exp_name)

    if load_deps_fn is not None:
        _analyze_load_deps(load_deps_fn, summary)
    for _, exp_name in summary.deferred_exports:
        summary.runtime_bindings.add(exp_name)
    if module_getattr_fn is not None:
        _analyze_module_getattr(module_getattr_fn, summary, known_collections)

    # Pass 2: Full lexical-scope walk for:
    # - all imports (top-level & lazy, absolute & relative, importlib.import_module)
    # - scope-local module alias attr loads & 2-arg getattr(m, "attr")
    # - make_array_from_* calls & callback hazards
    def _walk_scope(
        stmts: list[ast.stmt],
        inherited_aliases: dict[str, tuple[str, bool]],
        inherited_funcs: dict[str, ast.FunctionDef],
        inherited_dicts: set[str],
        in_tc: bool,
        *,
        is_class_body: bool = False,
        param_names: set[str] | None = None,
        args_node: ast.arguments | None = None,
    ) -> None:
        aliases = dict(inherited_aliases)
        local_funcs = dict(inherited_funcs)
        scope_dicts = _collect_dict_names_in_scope(stmts, args=args_node, inherited=inherited_dicts)

        if param_names:
            for p in param_names:
                aliases.pop(p, None)

        # Pre-register local defs in this scope so callback resolution finds defs defined below too.
        for st in stmts:
            if isinstance(st, ast.FunctionDef):
                local_funcs[st.name] = st
                aliases.pop(st.name, None)
            elif isinstance(st, (ast.AsyncFunctionDef, ast.ClassDef)):
                aliases.pop(st.name, None)

        def _resolve_mod_expr(expr: ast.AST) -> tuple[str, str] | None:
            """Return ``(display_alias, candidate_module)`` for a module alias, dotted chain, or ``import_module(...)``."""
            if isinstance(expr, ast.Name):
                al = aliases.get(expr.id)
                if al is not None:
                    return expr.id, al[0]
                return None
            if isinstance(expr, ast.Call):
                imp_m = _resolve_importlib_target(expr, module, is_package)
                if imp_m:
                    return f"import_module({imp_m!r})", imp_m
                return None
            if isinstance(expr, ast.Attribute):
                parent = _resolve_mod_expr(expr.value)
                if parent is not None:
                    p_disp, p_mod = parent
                    return f"{p_disp}.{expr.attr}", f"{p_mod}.{expr.attr}"
            return None

        def _scan_expr(expr: ast.AST, cur_in_tc: bool) -> None:
            for node in _iter_expr_nodes(expr):
                if isinstance(node, ast.Call):
                    # 1. importlib.import_module("literal")
                    imp_mod = _resolve_importlib_target(node, module, is_package)
                    if imp_mod:
                        summary.imports.append((int(node.lineno), "import_module", imp_mod, None, cur_in_tc))

                    # 2. 2-arg getattr(m, "attr")
                    if (
                        isinstance(node.func, ast.Name)
                        and node.func.id == "getattr"
                        and len(node.args) == 2
                        and not node.keywords
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                    ):
                        resolved_target = _resolve_mod_expr(node.args[0])
                        if resolved_target is not None:
                            disp, t_mod = resolved_target
                            summary.attr_accesses.append((
                                int(node.lineno), disp, t_mod,
                                node.args[1].value, "getattr", cur_in_tc,
                            ))

                    # 3. make_array_from_* calls & callback checks
                    fn = node.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname in _MAKE_ARRAY_FUNCS:
                        summary.raw_make_array_calls.append((int(node.lineno), fname))
                        if fname == "make_array_from_callback":
                            cb_arg = node.args[2] if len(node.args) >= 3 else None
                            if cb_arg is None:
                                for kw in node.keywords:
                                    if kw.arg == "data_callback":
                                        cb_arg = kw.value
                                        break
                            cb_node = _resolve_callback_node(cb_arg, local_funcs)
                            if cb_node is not None:
                                summary.callback_hazards.extend(
                                    _check_callback_body(cb_node, scope_dicts, int(node.lineno))
                                )

                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    # Resolve ``m.attr``, dotted ``a.b.attr``, or ``importlib.import_module('a.b').attr``.
                    resolved_target = _resolve_mod_expr(node.value)
                    if resolved_target is not None:
                        disp, t_mod = resolved_target
                        summary.attr_accesses.append((
                            int(node.lineno), disp, t_mod,
                            node.attr, "attr", cur_in_tc,
                        ))

        def _visit_block(block: list[ast.stmt], cur_in_tc: bool) -> None:
            for st in block:
                if isinstance(st, ast.Import):
                    for al in st.names:
                        summary.imports.append((int(st.lineno), "import", al.name, None, cur_in_tc))
                        if al.asname:
                            aliases[al.asname] = (al.name, True)
                        else:
                            top = al.name.split(".", 1)[0]
                            aliases[top] = (top, True)
                elif isinstance(st, ast.ImportFrom):
                    base = _resolve_relative_module(module, is_package, st.level, st.module)
                    for al in st.names:
                        if al.name == "*":
                            summary.imports.append((int(st.lineno), "from_star", base, None, cur_in_tc))
                        else:
                            summary.imports.append((int(st.lineno), "from", base, al.name, cur_in_tc))
                            bound = al.asname or al.name
                            # ``from pkg import sub as m``: record candidate submodule ``pkg.sub``
                            # (Check c filters to candidates that actually resolve to a known module).
                            if base:
                                aliases[bound] = (f"{base}.{al.name}", False)
                            else:
                                aliases.pop(bound, None)
                elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in st.decorator_list:
                        _scan_expr(dec, cur_in_tc)
                    for d in (*st.args.defaults, *(x for x in st.args.kw_defaults if x is not None)):
                        _scan_expr(d, cur_in_tc)
                    pnames = {
                        a.arg for a in (
                            *st.args.posonlyargs, *st.args.args, *st.args.kwonlyargs,
                            *(x for x in (st.args.vararg, st.args.kwarg) if x is not None),
                        )
                    }
                    # Python class bodies do not expose class-level names to nested methods.
                    pass_aliases = inherited_aliases if is_class_body else aliases
                    pass_funcs = inherited_funcs if is_class_body else local_funcs
                    pass_dicts = inherited_dicts if is_class_body else scope_dicts
                    _walk_scope(
                        st.body, pass_aliases, pass_funcs, pass_dicts, cur_in_tc,
                        param_names=pnames, args_node=st.args,
                    )
                elif isinstance(st, ast.ClassDef):
                    for dec in st.decorator_list:
                        _scan_expr(dec, cur_in_tc)
                    for base_e in st.bases:
                        _scan_expr(base_e, cur_in_tc)
                    for kw in st.keywords:
                        _scan_expr(kw.value, cur_in_tc)
                    _walk_scope(
                        st.body, aliases, local_funcs, scope_dicts, cur_in_tc,
                        is_class_body=True,
                    )
                elif isinstance(st, ast.Assign):
                    _scan_expr(st.value, cur_in_tc)
                    for t in st.targets:
                        _scan_target_subscripts(t, _scan_expr, cur_in_tc)
                    imp_mod = _resolve_importlib_target(st.value, module, is_package) if isinstance(st.value, ast.Call) else None
                    # Preserve alias propagation ``m2 = m1``
                    rhs_alias = aliases.get(st.value.id) if isinstance(st.value, ast.Name) else None
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            if imp_mod:
                                aliases[t.id] = (imp_mod, True)
                            elif rhs_alias is not None:
                                aliases[t.id] = rhs_alias
                            else:
                                aliases.pop(t.id, None)
                        else:
                            for nm in _extract_target_names(t):
                                aliases.pop(nm, None)
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr(st.value, cur_in_tc)
                        imp_mod = _resolve_importlib_target(st.value, module, is_package) if isinstance(st.value, ast.Call) else None
                        if isinstance(st.target, ast.Name):
                            if imp_mod:
                                aliases[st.target.id] = (imp_mod, True)
                            else:
                                aliases.pop(st.target.id, None)
                        else:
                            for nm in _extract_target_names(st.target):
                                aliases.pop(nm, None)
                elif isinstance(st, ast.AugAssign):
                    _scan_expr(st.value, cur_in_tc)
                    _scan_target_subscripts(st.target, _scan_expr, cur_in_tc)
                elif isinstance(st, ast.If):
                    _scan_expr(st.test, cur_in_tc)
                    b_tc, e_tc = _type_checking_branch_polarities(st.test)
                    _visit_block(st.body, cur_in_tc if b_tc is None else b_tc)
                    _visit_block(st.orelse, cur_in_tc if e_tc is None else e_tc)
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _scan_expr(st.iter, cur_in_tc)
                    for nm in _extract_target_names(st.target):
                        aliases.pop(nm, None)
                    _visit_block(st.body, cur_in_tc)
                    _visit_block(st.orelse, cur_in_tc)
                elif isinstance(st, ast.While):
                    _scan_expr(st.test, cur_in_tc)
                    _visit_block(st.body, cur_in_tc)
                    _visit_block(st.orelse, cur_in_tc)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr(item.context_expr, cur_in_tc)
                        if item.optional_vars is not None:
                            for nm in _extract_target_names(item.optional_vars):
                                aliases.pop(nm, None)
                    _visit_block(st.body, cur_in_tc)
                elif isinstance(st, ast.Try):
                    _visit_block(st.body, cur_in_tc)
                    for h in st.handlers:
                        if h.type is not None:
                            _scan_expr(h.type, cur_in_tc)
                        if h.name:
                            aliases.pop(h.name, None)
                        _visit_block(h.body, cur_in_tc)
                    _visit_block(st.orelse, cur_in_tc)
                    _visit_block(st.finalbody, cur_in_tc)
                elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                    _scan_expr(st.subject, cur_in_tc)
                    for case in st.cases:
                        if case.guard is not None:
                            _scan_expr(case.guard, cur_in_tc)
                        _visit_block(case.body, cur_in_tc)
                else:
                    for ch in ast.iter_child_nodes(st):
                        if isinstance(ch, ast.expr):
                            _scan_expr(ch, cur_in_tc)

        _visit_block(stmts, in_tc)

    _walk_scope(tree.body, {}, top_func_defs, set(), in_tc=False)
    return summary


def _iter_expr_nodes(expr: ast.AST):
    """Yield AST nodes inside an expression (descending into lambdas/comprehensions)."""
    yield expr
    for ch in ast.iter_child_nodes(expr):
        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield from _iter_expr_nodes(ch)


def _scan_target_subscripts(target: ast.AST, scan_fn, cur_in_tc: bool) -> None:
    if isinstance(target, ast.Subscript):
        scan_fn(target.value, cur_in_tc)
        scan_fn(target.slice, cur_in_tc)
    elif isinstance(target, ast.Attribute):
        scan_fn(target.value, cur_in_tc)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _scan_target_subscripts(elt, scan_fn, cur_in_tc)
    elif isinstance(target, ast.Starred):
        _scan_target_subscripts(target.value, scan_fn, cur_in_tc)


def _resolve_callback_node(
    cb_arg: ast.AST | None,
    local_funcs: dict[str, ast.FunctionDef],
) -> ast.Lambda | ast.FunctionDef | None:
    if cb_arg is None:
        return None
    if isinstance(cb_arg, ast.Lambda):
        return cb_arg
    if isinstance(cb_arg, ast.Name):
        return local_funcs.get(cb_arg.id)
    if isinstance(cb_arg, ast.Call):
        fn = cb_arg.func
        fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if fname == "partial" and cb_arg.args:
            return _resolve_callback_node(cb_arg.args[0], local_funcs)
    return None


def _worker_analyze_file(task: tuple[str, str, str, bool]) -> ModuleSummary:
    abs_path, relpath, module, is_package = task
    text = Path(abs_path).read_text(encoding="utf-8")
    return _analyze_source(text, relpath, module, is_package)


# ---------------------------------------------------------------------------
# Whole-repo module index & verification checks
# ---------------------------------------------------------------------------

@dataclass
class RepoIndex:
    summaries: dict[str, ModuleSummary]          # module -> ModuleSummary
    by_relpath: dict[str, ModuleSummary]         # relpath -> ModuleSummary
    submodules: dict[str, set[str]]              # pkg_module -> direct child submodule names
    internal_roots: set[str]                     # top-level internal root package/module names
    namespace_pkgs: set[str]                     # dotted package prefixes without __init__.py
    resolved_runtime: dict[str, set[str]]        # module -> expanded runtime exports (incl. star imports)
    resolved_tc_only: dict[str, set[str]]        # module -> TYPE_CHECKING-only names


def _build_index(summaries_list: list[ModuleSummary]) -> RepoIndex:
    summaries: dict[str, ModuleSummary] = {}
    by_relpath: dict[str, ModuleSummary] = {}
    submodules: dict[str, set[str]] = {}
    internal_roots: set[str] = set()
    namespace_pkgs: set[str] = set()

    for s in summaries_list:
        summaries[s.module] = s
        by_relpath[s.relpath] = s
        parts = s.module.split(".")
        internal_roots.add(parts[0])
        for depth in range(1, len(parts)):
            parent = ".".join(parts[:depth])
            child = parts[depth]
            submodules.setdefault(parent, set()).add(child)
            if parent not in summaries:
                namespace_pkgs.add(parent)

    # Remove non-namespace packages once all summaries are registered.
    namespace_pkgs -= set(summaries.keys())

    # Expand star-imports to a fixed point so ``from .sub import *`` propagates exports.
    resolved_runtime: dict[str, set[str]] = {
        m: set(s.runtime_bindings) | set(submodules.get(m, ()))
        for m, s in summaries.items()
    }
    for _ in range(8):
        changed = False
        for m, s in summaries.items():
            if not s.star_imports:
                continue
            cur = resolved_runtime[m]
            before = len(cur)
            for _, target_mod, _ in s.star_imports:
                target_s = summaries.get(target_mod)
                if target_s is None:
                    continue
                if target_s.all_entries:
                    cur.update(name for _, name in target_s.all_entries)
                else:
                    cur.update(n for n in resolved_runtime.get(target_mod, ()) if not n.startswith("_"))
            if len(cur) != before:
                changed = True
        if not changed:
            break

    resolved_tc_only: dict[str, set[str]] = {
        m: set(s.tc_bindings) - resolved_runtime[m]
        for m, s in summaries.items()
    }
    return RepoIndex(
        summaries=summaries,
        by_relpath=by_relpath,
        submodules=submodules,
        internal_roots=internal_roots,
        namespace_pkgs=namespace_pkgs,
        resolved_runtime=resolved_runtime,
        resolved_tc_only=resolved_tc_only,
    )


def _is_internal_module(mod_name: str, idx: RepoIndex) -> bool:
    if not mod_name:
        return False
    return mod_name.split(".", 1)[0] in idx.internal_roots


def _module_exists(mod_name: str, idx: RepoIndex) -> bool:
    return mod_name in idx.summaries or mod_name in idx.namespace_pkgs


def _name_resolves_in_module(
    mod_name: str, name: str, idx: RepoIndex, *, allow_tc: bool = False,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` checking whether ``name`` exists in internal module ``mod_name``."""
    if not _module_exists(mod_name, idx):
        return False, f"target module {mod_name!r} does not exist"
    if name in idx.submodules.get(mod_name, ()):
        return True, ""
    if mod_name in idx.namespace_pkgs:
        return False, f"{name!r} is not a submodule of namespace package {mod_name!r}"
    if name in idx.resolved_runtime.get(mod_name, ()):
        return True, ""
    if name in idx.resolved_tc_only.get(mod_name, ()):
        if allow_tc:
            return True, ""
        return False, f"{name!r} in {mod_name!r} is defined ONLY under 'if TYPE_CHECKING:' (unavailable at runtime)"
    return False, f"{name!r} does not exist in {mod_name!r}"


def _follow_lazy_reexport_module(mod_name: str, name: str, idx: RepoIndex) -> str | None:
    """If ``mod_name.name`` is a submodule or lazy-exported submodule, return its dotted module name."""
    cand = f"{mod_name}.{name}"
    if _module_exists(cand, idx):
        return cand
    s = idx.summaries.get(mod_name)
    if s is not None:
        for _, _, exp_name, target_mod, target_attr in s.lazy_table_entries:
            if exp_name == name and target_attr is None and _module_exists(target_mod, idx):
                return target_mod
    return None


def scan_repo(root: Path = ROOT) -> RepoIndex:
    """Single-pass parse of all tracked ``src/`` and ``services/*/src/`` Python files."""
    tasks = _repo_python_files(root)
    n_workers = min(4, os.cpu_count() or 1)
    summaries: list[ModuleSummary] | None = None
    if len(tasks) >= 32 and n_workers > 1 and "fork" in multiprocessing.get_all_start_methods():
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=n_workers) as pool:
                summaries = pool.map(_worker_analyze_file, tasks, chunksize=4)
        except (OSError, PermissionError):
            summaries = None
    if summaries is None:
        summaries = [_worker_analyze_file(t) for t in tasks]
    return _build_index(summaries)


_REPO_INDEX_CACHE: dict[Path, RepoIndex] = {}


def _get_repo_index(root: Path = ROOT) -> RepoIndex:
    idx = _REPO_INDEX_CACHE.get(root)
    if idx is None:
        idx = scan_repo(root)
        _REPO_INDEX_CACHE[root] = idx
    return idx


def scan_virtual_modules(files: dict[str, str]) -> RepoIndex:
    """Build a :class:`RepoIndex` from in-memory ``{relpath: source}`` for unit self-tests."""
    summaries: list[ModuleSummary] = []
    for rel, src in sorted(files.items()):
        mod_info = _relpath_to_module(rel)
        if mod_info is None:
            raise ValueError(f"Virtual path {rel!r} must live under src/ or services/<svc>/src/")
        mod_name, is_pkg = mod_info
        summaries.append(_analyze_source(src, rel, mod_name, is_pkg))
    return _build_index(summaries)


# ---------------------------------------------------------------------------
# Five verification scanners
# ---------------------------------------------------------------------------

def check_internal_imports_resolve(idx: RepoIndex) -> list[str]:
    """Check (a): every internal import & ``importlib.import_module('lit')`` resolves at runtime."""
    hits: list[str] = []
    for rel, s in sorted(idx.by_relpath.items()):
        for lineno, kind, target_mod, name, in_tc in s.imports:
            if not _is_internal_module(target_mod, idx):
                continue
            if kind in {"import", "import_module", "from_star"}:
                if not _module_exists(target_mod, idx):
                    hits.append(f"{rel}:{lineno}: broken internal {kind} {target_mod!r}")
            elif kind == "from" and name is not None:
                ok, reason = _name_resolves_in_module(target_mod, name, idx, allow_tc=in_tc)
                if not ok:
                    hits.append(f"{rel}:{lineno}: broken internal import 'from {target_mod} import {name}' ({reason})")
    return hits


def check_lazy_export_tables_and_all(idx: RepoIndex) -> list[str]:
    """Check (b): every target in ``_LAZY_EXPORTS``, ``_LAZY_RUNTIME_HELPERS``, ``_FACADE_OWNERS``, ``__all__``, ``_DEFERRED_EXPORTS`` resolves."""
    hits: list[str] = []
    for rel, s in sorted(idx.by_relpath.items()):
        # 1. _LAZY_EXPORTS, _LAZY_RUNTIME_HELPERS, _FACADE_OWNERS, __getattr__ delegation tables
        for lineno, tbl, exp_name, target_mod, target_attr in s.lazy_table_entries:
            if not _is_internal_module(target_mod, idx):
                continue
            if target_attr is None:
                if not _module_exists(target_mod, idx):
                    hits.append(
                        f"{rel}:{lineno}: {tbl}[{exp_name!r}] points to nonexistent module {target_mod!r}"
                    )
            else:
                ok, reason = _name_resolves_in_module(target_mod, target_attr, idx, allow_tc=False)
                if not ok:
                    hits.append(
                        f"{rel}:{lineno}: {tbl}[{exp_name!r}] -> ({target_mod!r}, {target_attr!r}) failed ({reason})"
                    )

        # 2. _DEFERRED_EXPORTS must exist in _load_deps() (or module top-level bindings)
        if s.deferred_exports:
            avail = s.load_deps_bindings | (s.runtime_bindings - {nm for _, nm in s.deferred_exports})
            for lineno, exp_name in s.deferred_exports:
                if exp_name not in avail:
                    hits.append(
                        f"{rel}:{lineno}: _DEFERRED_EXPORTS entry {exp_name!r} is not bound by _load_deps() or module scope"
                    )

        # 3. __all__ entries must resolve in the module itself
        for lineno, exp_name in s.all_entries:
            ok, reason = _name_resolves_in_module(s.module, exp_name, idx, allow_tc=False)
            if not ok:
                hits.append(f"{rel}:{lineno}: __all__ entry {exp_name!r} does not resolve ({reason})")
    return hits


def check_internal_module_attrs(idx: RepoIndex) -> list[str]:
    """Check (c): ``m.attr`` loads and 2-arg ``getattr(m, 'attr')`` on imported internal modules resolve."""
    hits: list[str] = []
    for rel, s in sorted(idx.by_relpath.items()):
        for lineno, alias, candidate_mod, attr, kind, in_tc in s.attr_accesses:
            if attr.startswith("__") and attr.endswith("__"):
                continue
            # Resolve module target (including lazy-exported submodules like ``from lxkit import memory``).
            target_mod: str | None = None
            if _is_internal_module(candidate_mod, idx) and _module_exists(candidate_mod, idx):
                target_mod = candidate_mod
            elif "." in candidate_mod:
                parent, leaf = candidate_mod.rsplit(".", 1)
                if _is_internal_module(parent, idx):
                    target_mod = _follow_lazy_reexport_module(parent, leaf, idx)
            if target_mod is None:
                continue
            ok, reason = _name_resolves_in_module(target_mod, attr, idx, allow_tc=in_tc)
            if not ok:
                desc = f"{alias}.{attr}" if kind == "attr" else f"getattr({alias}, {attr!r})"
                hits.append(f"{rel}:{lineno}: broken internal module attribute {desc} on {target_mod!r} ({reason})")
    return hits


def check_make_array_callbacks_and_ratchet(
    idx: RepoIndex,
    *,
    ratchet: dict[str, int] = _RAW_MAKE_ARRAY_RATCHET,
    canonical_owners: frozenset[str] = _CANONICAL_PLACEMENT_OWNERS,
) -> tuple[list[str], list[str]]:
    """Check (d): return ``(callback_hazard_hits, raw_ratchet_hits)``."""
    cb_hits: list[str] = []
    ratchet_hits: list[str] = []
    for rel, s in sorted(idx.by_relpath.items()):
        for lineno, detail in sorted(s.callback_hazards):
            cb_hits.append(f"{rel}:{lineno}: {detail}")
        if rel in canonical_owners:
            continue
        count = len(s.raw_make_array_calls)
        allowed = int(ratchet.get(rel, 0))
        if count > allowed:
            lines_s = ", ".join(f"L{ln}:{fn}" for ln, fn in sorted(s.raw_make_array_calls))
            ratchet_hits.append(
                f"{rel}: {count} raw make_array_from_* call(s) exceed shrinking ratchet {allowed} "
                f"(use lxkit.placement / collectives.put_local_device_shards; calls: {lines_s})"
            )
    return cb_hits, ratchet_hits


# ---------------------------------------------------------------------------
# Pytest & standalone test entry points
# ---------------------------------------------------------------------------

def test_internal_imports_resolve() -> None:
    idx = _get_repo_index()
    hits = check_internal_imports_resolve(idx)
    assert not hits, (
        f"Rule 10M-a: {len(hits)} broken internal import(s) found:\n  " + "\n  ".join(hits[:40])
    )


def test_lazy_export_tables_and_all_valid() -> None:
    idx = _get_repo_index()
    hits = check_lazy_export_tables_and_all(idx)
    assert not hits, (
        f"Rule 10M-b: {len(hits)} invalid lazy-export / __all__ / _DEFERRED_EXPORTS target(s):\n  "
        + "\n  ".join(hits[:40])
    )


def test_internal_module_attr_and_getattr_valid() -> None:
    idx = _get_repo_index()
    hits = check_internal_module_attrs(idx)
    assert not hits, (
        f"Rule 10M-c: {len(hits)} broken internal module attribute / 2-arg getattr() access(es):\n  "
        + "\n  ".join(hits[:40])
    )


def test_no_raw_make_array_from_callback_dict_lookup() -> None:
    idx = _get_repo_index()
    cb_hits, ratchet_hits = check_make_array_callbacks_and_ratchet(idx)
    assert not cb_hits, (
        f"Rule 10M-d (HARD ZERO): {len(cb_hits)} unsafe make_array_from_callback callback(s):\n  "
        + "\n  ".join(cb_hits[:40])
    )
    assert not ratchet_hits, (
        f"Rule 10M-d (shrinking ratchet): {len(ratchet_hits)} file(s) exceeded raw make_array_from_* ceiling:\n  "
        + "\n  ".join(ratchet_hits[:40])
    )


def test_lint_catches_regressions() -> None:
    """Synthetic AST self-tests proving Rule 10M catches every target regression class."""
    # 1. Wrong-module lazy import (Wave-34 regression class: _reserve_staging_path in wrong module)
    idx_bad_lazy = scan_virtual_modules({
        "src/file_io/__init__.py": "",
        "src/file_io/commit_state.py": "def open_h5_settled(): pass\n",
        "src/file_io/staging.py": "def _reserve_staging_path(): pass\n",
        "src/gw/consumer.py": (
            "def f():\n"
            "    from file_io.commit_state import _reserve_staging_path\n"
            "    return _reserve_staging_path()\n"
        ),
    })
    imp_hits = check_internal_imports_resolve(idx_bad_lazy)
    assert len(imp_hits) == 1 and "_reserve_staging_path" in imp_hits[0], imp_hits

    # 2. TYPE_CHECKING-only runtime import fails; TYPE_CHECKING-guarded import passes
    idx_tc = scan_virtual_modules({
        "src/pkg/__init__.py": "",
        "src/pkg/types_mod.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    class OnlyForTyping: pass\n"
            "REAL_CONST = 1\n"
        ),
        "src/pkg/bad_user.py": "from pkg.types_mod import OnlyForTyping\n",
        "src/pkg/good_user.py": (
            "from typing import TYPE_CHECKING\n"
            "from pkg.types_mod import REAL_CONST\n"
            "if TYPE_CHECKING:\n"
            "    from pkg.types_mod import OnlyForTyping\n"
        ),
    })
    tc_hits = check_internal_imports_resolve(idx_tc)
    assert len(tc_hits) == 1 and "bad_user.py" in tc_hits[0] and "TYPE_CHECKING" in tc_hits[0], tc_hits

    # 3. Dead __all__, _LAZY_EXPORTS, _FACADE_OWNERS, and _DEFERRED_EXPORTS targets
    idx_tables = scan_virtual_modules({
        "src/demo/__init__.py": (
            "_LAZY_EXPORTS = {\n"
            "    'good': ('demo.impl', 'real_fn'),\n"
            "    'bad': ('demo.impl', 'deleted_fn'),\n"
            "}\n"
            "__all__ = ['good', 'ghost_export']\n"
        ),
        "src/demo/impl.py": (
            "a, b = 1, 2\n"
            "def real_fn(): return a + b\n"
            "__all__ = ['a', 'b', 'real_fn']\n"
        ),
        "src/demo/facade.py": (
            "from . import impl as _impl\n"
            "_REEX = ('real_fn', 'missing_facade_sym')\n"
            "_FACADE_OWNERS = {**{n: _impl for n in _REEX}}\n"
        ),
        "src/demo/deferred.py": (
            "_DEFERRED_EXPORTS = frozenset({'ok_sym', 'missing_dep'})\n"
            "def _load_deps():\n"
            "    ok_sym = 42\n"
        ),
    })
    tbl_hits = check_lazy_export_tables_and_all(idx_tables)
    joined_tbl = "\n".join(tbl_hits)
    assert "deleted_fn" in joined_tbl, tbl_hits
    assert "ghost_export" in joined_tbl, tbl_hits
    assert "missing_facade_sym" in joined_tbl, tbl_hits
    assert "missing_dep" in joined_tbl, tbl_hits
    assert len(tbl_hits) == 4, tbl_hits

    # 4. Internal module attribute access & 2-arg getattr vs 3-arg getattr
    idx_attrs = scan_virtual_modules({
        "src/demo/__init__.py": "",
        "src/demo/mod.py": "def real_fn(): pass\n",
        "src/demo/caller.py": (
            "import importlib\n"
            "import demo.mod as dm\n"
            "from demo import mod as dm_from\n"
            "import demo.mod\n"
            "def f():\n"
            "    m2 = importlib.import_module('demo.mod')\n"
            "    dm.real_fn()\n"
            "    dm.missing_attr()\n"
            "    demo.mod.missing_dotted()\n"
            "    getattr(m2, 'missing_2arg')\n"
            "    getattr(dm_from, 'missing_from_getattr')\n"
            "    getattr(m2, 'optional_3arg', None)\n"
        ),
    })
    attr_hits = check_internal_module_attrs(idx_attrs)
    assert len(attr_hits) == 4, attr_hits
    assert any("missing_attr" in h for h in attr_hits), attr_hits
    assert any("missing_dotted" in h for h in attr_hits), attr_hits
    assert any("missing_2arg" in h for h in attr_hits), attr_hits
    assert any("missing_from_getattr" in h for h in attr_hits), attr_hits

    # 5 & 6. make_array_from_callback dict lookup by raw sl / (slice(0, n), ...) & unguarded sl[0].start
    idx_cb = scan_virtual_modules({
        "src/gw/bad_cb.py": (
            "import jax\n"
            "def f(shape, sh, n, arr):\n"
            "    by_sl = {}\n"
            "    a = jax.make_array_from_callback(shape, sh, lambda sl: by_sl[sl])\n"
            "    b = jax.make_array_from_callback(shape, sh, lambda sl: by_sl[(slice(0, n), sl[1])])\n"
            "    c = jax.make_array_from_callback(shape, sh, lambda sl: by_sl.get(sl))\n"
            "    d = jax.make_array_from_callback(shape, sh, lambda sl: arr[sl[0].start:sl[0].stop])\n"
            "    def _cb(sl):\n"
            "        st = sl[0].start\n"
            "        return arr[st:]\n"
            "    e = jax.make_array_from_callback(shape, sh, _cb)\n"
            "    return a, b, c, d, e\n"
        ),
        "src/gw/good_cb.py": (
            "import jax\n"
            "def g(shape, sh, arr, payload: dict, key_fn):\n"
            "    a = jax.make_array_from_callback(shape, sh, lambda idx: arr[idx])\n"
            "    b = jax.make_array_from_callback(shape, sh, lambda ix, p=payload: p[key_fn(ix[1:])])\n"
            "    c = jax.make_array_from_callback(shape, sh, lambda i: arr[i[0].start or 0])\n"
            "    def _cb_ok(sl):\n"
            "        s0, e0, _ = sl[0].indices(shape[0])\n"
            "        s1 = 0 if sl[1].start is None else sl[1].start\n"
            "        return arr[s0:e0, s1:]\n"
            "    d = jax.make_array_from_callback(shape, sh, _cb_ok)\n"
            "    return a, b, c, d\n"
        ),
    })
    cb_hits, ratchet_hits = check_make_array_callbacks_and_ratchet(
        idx_cb, ratchet={"src/gw/good_cb.py": 4}, canonical_owners=frozenset(),
    )
    assert all("bad_cb.py" in h for h in cb_hits), cb_hits
    assert len(cb_hits) == 5, cb_hits
    assert any("raw slice tuple" in h for h in cb_hits), cb_hits
    assert any("(slice(...), ...)" in h for h in cb_hits), cb_hits
    assert any(".get(" in h for h in cb_hits), cb_hits
    assert any("unguarded 'sl[k].start'" in h for h in cb_hits), cb_hits
    assert any("unguarded 'st = sl[k].start'" in h for h in cb_hits), cb_hits
    # Shrinking ratchet blocks bad_cb.py (not in ratchet) while allowing good_cb.py (4 <= 4)
    assert len(ratchet_hits) == 1 and "bad_cb.py" in ratchet_hits[0], ratchet_hits


# ===========================================================================
# Standalone login-node runner (for tools/release_check.sh)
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
            failures.append(f"FAIL {name} -- {type(exc).__name__}: {exc}")
            print(failures[-1])
        else:
            print(f"ok   {name}")
    print(f"\n{n_run - len(failures)}/{n_run} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
