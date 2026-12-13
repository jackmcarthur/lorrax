"""AST lint gate (Wave 27F): forbid NumPy/JAX mixed scalar+slice+fancy indexing.

In NumPy and JAX, mixing a scalar integer/loop index (``0``, ``q``, ``i``) with
a non-slice, non-scalar fancy index (``lcols``, ``cols``, ``idx``) separated by
at least one slice (``:`` or ``r0:r1``) triggers NumPy's separated-advanced-index
rule, silently hoisting the fancy axis to the front of the result and
transposing axes (for example, ``arr[0, :, lcols]`` returns shape ``(K, R)``
instead of ``(R, K)``, and ``arr[q, r0:r1, cols] = rhs`` transposes the target
slice!).

Safe alternatives:
- Chain indexing so the scalar axis is dropped first: ``arr[0][:, lcols]``
- Use ``np.take`` / ``jnp.take`` along an explicit axis: ``np.take(arr[0], lcols, axis=1)``
- Use pure basic indexing with scalar integers or ``slice`` objects:
  ``arr[0, :, 1]``, ``arr[:, 0, :]``, ``arr[i, :, j]``
- Or, for intentional multi-axis fused gathers, immediately transpose the
  moved axes back with ``np.transpose`` / ``jnp.transpose`` / ``.transpose(...)``.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_numpy_mixed_indexing_lint.py``) and under
``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: NumPy index-expression helper objects whose ``[...]`` syntax is not array indexing.
_IGNORED_INDEX_OWNERS = frozenset({"r_", "c_", "s_", "ogrid", "mgrid"})

#: Scalar integer conversion / cardinality call names.
_SCALAR_INT_CALLS = frozenset({
    "int", "len", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64", "intp",
})

#: Array / sequence producer call names (definitely non-scalar).
_ARRAY_PRODUCER_CALLS = frozenset({
    "array", "asarray", "ascontiguousarray", "arange", "linspace",
    "zeros", "ones", "empty", "full", "concatenate", "stack",
    "flatnonzero", "nonzero", "where", "argwhere", "argsort", "unique",
    "sorted", "list", "tuple", "set", "range", "take", "ix_",
    "meshgrid", "broadcast_to",
})

#: Attributes / methods whose presence on ``x`` proves ``x`` is an array/sequence, not a scalar int.
_ARRAY_PROOF_ATTRS = frozenset({
    "shape", "ndim", "size", "dtype", "astype", "reshape", "ravel",
    "flatten", "tolist", "transpose", "any", "all", "min", "max", "sum",
})

#: Arithmetic operators that preserve scalar-int-ness when all operands are scalar ints.
_INT_BINOPS = (
    ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod,
    ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor,
)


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


def _call_name(node: ast.Call) -> str | None:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return None


def _is_const_int(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, int) and not isinstance(expr.value, bool)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
        return _is_const_int(expr.operand)
    return False


def _is_ignored_axis_elt(expr: ast.expr) -> bool:
    """True for ``None``, ``...`` (Ellipsis), or ``np.newaxis`` / ``jnp.newaxis``."""
    if isinstance(expr, ast.Constant) and (expr.value is None or expr.value is Ellipsis):
        return True
    if isinstance(expr, ast.Attribute) and expr.attr == "newaxis":
        return True
    return False


def _is_slice_expr(expr: ast.expr, slice_vars: set[str]) -> bool:
    if isinstance(expr, ast.Slice):
        return True
    if isinstance(expr, ast.Name) and expr.id in slice_vars:
        return True
    if isinstance(expr, ast.Call) and _call_name(expr) == "slice":
        return True
    if isinstance(expr, ast.IfExp):
        return _is_slice_expr(expr.body, slice_vars) and _is_slice_expr(expr.orelse, slice_vars)
    return False


def _is_scalar_int_expr(expr: ast.expr, scalar_vars: set[str], array_vars: set[str]) -> bool:
    if _is_const_int(expr):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in scalar_vars and expr.id not in array_vars
    if isinstance(expr, ast.Call):
        cname = _call_name(expr)
        if cname in _SCALAR_INT_CALLS:
            return True
        return False
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
        return _is_scalar_int_expr(expr.operand, scalar_vars, array_vars)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, _INT_BINOPS):
        return (
            _is_scalar_int_expr(expr.left, scalar_vars, array_vars)
            and _is_scalar_int_expr(expr.right, scalar_vars, array_vars)
        )
    if isinstance(expr, ast.IfExp):
        return (
            _is_scalar_int_expr(expr.body, scalar_vars, array_vars)
            and _is_scalar_int_expr(expr.orelse, scalar_vars, array_vars)
        )
    return False


def _is_array_expr(expr: ast.expr, array_vars: set[str]) -> bool:
    if isinstance(expr, (ast.List, ast.Tuple, ast.ListComp, ast.SetComp)):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in array_vars
    if isinstance(expr, ast.Call):
        cname = _call_name(expr)
        if cname in _SCALAR_INT_CALLS or cname == "slice":
            return False
        if cname in _ARRAY_PRODUCER_CALLS:
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in _ARRAY_PROOF_ATTRS:
            return True
        return False
    if isinstance(expr, ast.Subscript):
        # Indexing with a slice or None/newaxis produces an array (e.g. ``lpi[:, None]``).
        sl = expr.slice
        if isinstance(sl, ast.Slice) or _is_ignored_axis_elt(sl):
            return True
        if isinstance(sl, ast.Tuple) and any(
            isinstance(e, ast.Slice) or _is_ignored_axis_elt(e) for e in sl.elts
        ):
            return True
        return False
    if isinstance(expr, ast.UnaryOp):
        return _is_array_expr(expr.operand, array_vars)
    if isinstance(expr, ast.BinOp):
        return _is_array_expr(expr.left, array_vars) or _is_array_expr(expr.right, array_vars)
    if isinstance(expr, ast.IfExp):
        return _is_array_expr(expr.body, array_vars) or _is_array_expr(expr.orelse, array_vars)
    return False


def _annotation_kind(ann: ast.expr | None) -> str | None:
    if ann is None:
        return None
    src = ast.unparse(ann)
    if src in ("int", "np.int32", "np.int64", "jnp.int32", "jnp.int64"):
        return "SCALAR"
    if any(tok in src for tok in ("ndarray", "Array", "list", "List", "Sequence", "tuple", "Tuple")):
        return "ARRAY"
    if src == "slice":
        return "SLICE"
    return None


def _iter_scope_nodes(root_node: ast.AST):
    """Yield AST nodes within the same function/module scope (skipping nested defs/classes)."""
    for child in ast.iter_child_nodes(root_node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield child
        yield from _iter_scope_nodes(child)


def _record_loop_targets(
    target: ast.expr,
    iter_expr: ast.expr,
    scalar_vars: set[str],
) -> None:
    """Record provably scalar-int loop targets from ``range(...)`` and ``enumerate(...)``."""
    if isinstance(iter_expr, ast.Call):
        cname = _call_name(iter_expr)
        if cname == "range" and isinstance(target, ast.Name):
            scalar_vars.add(target.id)
        elif cname == "enumerate" and isinstance(target, (ast.Tuple, ast.List)) and target.elts:
            first = target.elts[0]
            if isinstance(first, ast.Name):
                scalar_vars.add(first.id)


def _collect_scope_facts(
    node: ast.AST,
    inherited: tuple[set[str], set[str], set[str]],
) -> tuple[set[str], set[str], set[str]]:
    """Infer ``(slice_vars, scalar_vars, array_vars)`` for ``node``'s body."""
    slice_vars = set(inherited[0])
    scalar_vars = set(inherited[1])
    array_vars = set(inherited[2])

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        for arg in all_args:
            # Shadow inherited facts for parameters of the inner function.
            slice_vars.discard(arg.arg)
            scalar_vars.discard(arg.arg)
            array_vars.discard(arg.arg)
            kind = _annotation_kind(arg.annotation)
            if kind == "SCALAR":
                scalar_vars.add(arg.arg)
            elif kind == "ARRAY":
                array_vars.add(arg.arg)
            elif kind == "SLICE":
                slice_vars.add(arg.arg)

    assigns: list[tuple[list[str], ast.expr]] = []
    for n in _iter_scope_nodes(node):
        if isinstance(n, (ast.For, ast.AsyncFor)):
            _record_loop_targets(n.target, n.iter, scalar_vars)
        elif isinstance(n, ast.comprehension):
            _record_loop_targets(n.target, n.iter, scalar_vars)
        elif isinstance(n, ast.Assign):
            names = [t.id for t in n.targets if isinstance(t, ast.Name)]
            if names:
                assigns.append((names, n.value))
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            kind = _annotation_kind(n.annotation)
            if kind == "SCALAR":
                scalar_vars.add(n.target.id)
            elif kind == "ARRAY":
                array_vars.add(n.target.id)
            elif kind == "SLICE":
                slice_vars.add(n.target.id)
            if n.value is not None:
                assigns.append(([n.target.id], n.value))
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            if n.attr in _ARRAY_PROOF_ATTRS:
                array_vars.add(n.value.id)
        elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            # Subscripting ``v[...]`` proves ``v`` is an indexable container/array, not a scalar int.
            array_vars.add(n.value.id)

    # Fixed-point propagation over local assignments.
    changed = True
    while changed:
        changed = False
        for names, value in assigns:
            if _is_slice_expr(value, slice_vars):
                for nm in names:
                    if nm not in slice_vars:
                        slice_vars.add(nm)
                        changed = True
            elif _is_array_expr(value, array_vars):
                for nm in names:
                    if nm not in array_vars:
                        array_vars.add(nm)
                        changed = True
            elif _is_scalar_int_expr(value, scalar_vars, array_vars):
                for nm in names:
                    if nm not in scalar_vars and nm not in array_vars:
                        scalar_vars.add(nm)
                        changed = True

    scalar_vars -= array_vars
    scalar_vars -= slice_vars
    return slice_vars, scalar_vars, array_vars


def _is_transpose_of_name(stmt: ast.stmt, var_name: str) -> bool:
    """True when ``stmt`` immediately transposes ``var_name`` (explicit axis restoration)."""
    val = None
    if isinstance(stmt, ast.Assign):
        val = stmt.value
    elif isinstance(stmt, ast.Return):
        val = stmt.value
    elif isinstance(stmt, ast.Expr):
        val = stmt.value
    if not isinstance(val, ast.Call):
        return False
    cname = _call_name(val)
    if cname not in ("transpose", "swapaxes", "moveaxis"):
        return False
    if isinstance(val.func, ast.Attribute) and isinstance(val.func.value, ast.Name):
        if val.func.value.id == var_name:
            return True
    if val.args and isinstance(val.args[0], ast.Name) and val.args[0].id == var_name:
        return True
    return False


def _collect_immediately_transposed_subscripts(tree: ast.AST) -> set[int]:
    """Return ``id(sub)`` for subscripts wrapped directly in or followed by ``transpose(...)``."""
    exempt: set[int] = set()
    for node in ast.walk(tree):
        # Direct wrapper: ``jnp.transpose(arr[...], ...)`` or ``arr[...].transpose(...)``
        if isinstance(node, ast.Call) and _call_name(node) in ("transpose", "swapaxes", "moveaxis"):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Subscript):
                exempt.add(id(node.func.value))
            if node.args and isinstance(node.args[0], ast.Subscript):
                exempt.add(id(node.args[0]))
        # Statement-pair pattern: ``d = D[...]; d = jnp.transpose(d, ...)``
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if not isinstance(stmts, list):
                continue
            for idx in range(len(stmts) - 1):
                cur, nxt = stmts[idx], stmts[idx + 1]
                if (
                    isinstance(cur, ast.Assign)
                    and len(cur.targets) == 1
                    and isinstance(cur.targets[0], ast.Name)
                    and isinstance(cur.value, ast.Subscript)
                    and _is_transpose_of_name(nxt, cur.targets[0].id)
                ):
                    exempt.add(id(cur.value))
    return exempt


def _classify_index(
    elt: ast.expr,
    slice_vars: set[str],
    scalar_vars: set[str],
    array_vars: set[str],
) -> str:
    if _is_ignored_axis_elt(elt):
        return "IGNORE"
    if _is_slice_expr(elt, slice_vars):
        return "SLICE"
    if _is_scalar_int_expr(elt, scalar_vars, array_vars):
        return "SCALAR"
    if _is_array_expr(elt, array_vars):
        return "ARRAY"
    return "UNKNOWN"


def _is_mixed_transposing_subscript(
    node: ast.Subscript,
    slice_vars: set[str],
    scalar_vars: set[str],
    array_vars: set[str],
) -> bool:
    """True if ``node`` mixes a slice between a scalar index and a fancy index that transposes axes."""
    if not isinstance(node.slice, ast.Tuple):
        return False
    if isinstance(node.value, ast.Attribute) and node.value.attr in _IGNORED_INDEX_OWNERS:
        return False

    filtered: list[tuple[ast.expr, str]] = []
    for elt in node.slice.elts:
        kind = _classify_index(elt, slice_vars, scalar_vars, array_vars)
        if kind != "IGNORE":
            filtered.append((elt, kind))

    if len(filtered) < 3:
        return False
    if not any(kind == "SLICE" for _, kind in filtered):
        return False

    for i in range(len(filtered)):
        elt_i, kind_i = filtered[i]
        if kind_i == "SLICE":
            continue
        for j in range(i + 1, len(filtered)):
            elt_j, kind_j = filtered[j]
            if kind_j == "SLICE":
                continue
            # Require at least one slice strictly between positions i and j.
            if not any(filtered[s][1] == "SLICE" for s in range(i + 1, j)):
                continue

            # Pattern 1: scalar/loop index before a slice, non-scalar fancy index after the slice
            # (e.g. ``arr[0, :, lcols]`` or ``arr[q, r0:r1, cols]``).
            left_is_scalar_like = (
                kind_i == "SCALAR"
                or (kind_i == "UNKNOWN" and isinstance(elt_i, ast.Name))
            )
            right_is_fancy = kind_j in ("ARRAY", "UNKNOWN")
            if left_is_scalar_like and right_is_fancy:
                return True

            # Pattern 2: slice precedes fancy index, and another slice separates it from a scalar
            # (e.g. ``arr[:, lcols, :, 0]`` — NumPy hoists ``lcols`` ahead of the leading slice).
            has_leading_slice = any(filtered[s][1] == "SLICE" for s in range(0, i))
            left_is_fancy = kind_i in ("ARRAY", "UNKNOWN")
            if has_leading_slice and left_is_fancy and kind_j == "SCALAR":
                return True

    return False


def scan_numpy_mixed_indexing(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, fn_chain, snippet)]`` for mixed scalar+slice+fancy subscripts."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    exempt = _collect_immediately_transposed_subscripts(tree)
    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.facts_stack: list[tuple[set[str], set[str], set[str]]] = [
                _collect_scope_facts(tree, (set(), set(), set()))
            ]

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            facts = _collect_scope_facts(node, self.facts_stack[-1])
            self.fn_stack.append(node.name)
            self.facts_stack.append(facts)
            for stmt in node.body:
                self.visit(stmt)
            self.facts_stack.pop()
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def _visit_comp(self, node: ast.AST) -> None:
            # Comprehensions introduce local range/enumerate loop targets.
            sl, sc, ar = self.facts_stack[-1]
            sc2 = set(sc)
            for gen in getattr(node, "generators", ()):
                _record_loop_targets(gen.target, gen.iter, sc2)
            self.facts_stack.append((sl, sc2, ar))
            self.generic_visit(node)
            self.facts_stack.pop()

        visit_ListComp = _visit_comp
        visit_SetComp = _visit_comp
        visit_DictComp = _visit_comp
        visit_GeneratorExp = _visit_comp

        def visit_Subscript(self, node: ast.Subscript) -> None:
            if id(node) not in exempt:
                sl, sc, ar = self.facts_stack[-1]
                if _is_mixed_transposing_subscript(node, sl, sc, ar):
                    chain = ">".join(self.fn_stack) or "<module>"
                    hits.append((node.lineno, chain, lines[node.lineno - 1].strip()))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_numpy_mixed_scalar_slice_fancy_indexing():
    """Zero silent-transpose mixed scalar+slice+fancy subscripts across ``src/`` and ``services/``."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "[" not in text or ":" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, chain, snippet in scan_numpy_mixed_indexing(text, rel):
            violations.append(f"{rel}:{ln} ({chain}): {snippet}")

    assert not violations, (
        "GATE numpy-mixed-indexing: got mixed scalar+slice+fancy subscript(s) ["
        + " | ".join(violations) + "]; "
        "want zero subscripts mixing a slice between a scalar/loop index and a fancy index; "
        "why NumPy/JAX separated advanced indexing hoists the fancy axis to the front and "
        "silently transposes axes (e.g. arr[0, :, lcols] yields (K, R) instead of (R, K)); "
        "fix use chained indexing arr[0][:, lcols] or np.take(arr[0], lcols, axis=1)."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_numpy_mixed_indexing_scanner():
    sample = (
        "import numpy as np\n"
        "def bad_cases(arr, q, r0, r1, cols, lcols, rhs):\n"
        "    a = arr[0, :, lcols]\n"
        "    b = arr[q, r0:r1, cols]\n"
        "    arr[0, r0:r1, lcols] = rhs\n"
        "    c = arr[:, lcols, :, 0]\n"
        "    for i in range(4):\n"
        "        d = arr[i, :, np.array([1, 2])]\n"
        "    return a, b, c, d\n"
        "def good_cases(arr, q, r0, r1, lcols, gvec, idx, source_slot):\n"
        "    _ = idx.shape[0]\n"
        "    _ = source_slot.shape[0]\n"
        "    a = arr[0][:, lcols]\n"
        "    b = np.take(arr[0], lcols, axis=1)\n"
        "    c = arr[0, :, 1]\n"
        "    d = arr[:, 0, :]\n"
        "    sl = slice(r0, r1)\n"
        "    e = arr[0, :, :, sl]\n"
        "    f = gvec[idx, :, source_slot]\n"
        "    for i in range(4):\n"
        "        for j in range(3):\n"
        "            g = arr[i, :, j]\n"
        "    h = arr[0, :, int(q)]\n"
        "    t = arr[0, :, lcols]\n"
        "    t = np.transpose(t, (1, 0))\n"
        "    return a, b, c, d, e, f, g, h, t\n"
    )
    hits = scan_numpy_mixed_indexing(sample, "src/isdf/sample.py")
    assert [ln for ln, _, _ in hits] == [3, 4, 5, 6, 8], hits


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
