"""AST lint gate (Wave 28E): aliased ``.delete()`` use-after-delete & ownership contracts (Bug Class 5.1).

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_delete_aliasing_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces two structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 5.1A — No unguarded ``.delete()`` after identity-capable helpers**:
   tracks ``out = fn(inp, ...)`` where ``fn`` may return ``inp`` unchanged
   (``pack_operator``, ``unpack_operator``, ``unfold_isdf_operator``, ``_unfold_op``,
   ``batch_layout``, ``everywhere``, ``_everywhere``, ``restore_from_host``,
   ``_prep_1x``, ``with_sharding_constraint``) and flags any subsequent
   ``inp.delete()`` not guarded by ``out is not inp``, as well as
   ``try: return fn(inp, ...) finally: inp.delete()``.
2. **Rule 5.1B — No deleting a caller-owned function parameter without an ownership contract**:
   flags ``param.delete()`` inside public functions where ``param`` is a non-reassigned
   parameter and the function neither has a ``consume``/``delete``/``donate`` parameter
   nor is named as an explicit deleter (``release_*``/``delete_*``/``drop_*``/``close_*``).
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Helpers known to return their first argument unchanged (``out is inp``) on fast paths.
_IDENTITY_CAPABLE_HELPERS = frozenset({
    "pack_operator",
    "unpack_operator",
    "unfold_isdf_operator",
    "_unfold_op",
    "batch_layout",
    "everywhere",
    "_everywhere",
    "restore_from_host",
    "_prep_1x",
    "with_sharding_constraint",
})

_EXPLICIT_DELETER_PREFIXES = ("release_", "delete_", "drop_", "close_", "free_", "clear_")

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_51A_RATCHET: dict[str, int] = {
    "src/bandstructure/fh_interp.py": 1,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/restart_bundle.py": 2,   # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/downfold_run.py": 1,          # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/gw_init.py": 2,               # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/gw_output.py": 1,             # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/screening.py": 3,             # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_51B_RATCHET: dict[str, int] = {
    "src/bandstructure/orbital.py": 2,    # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/mpa/sigma.py": 1,             # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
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


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Call):
        return _call_name(fn)
    return ""


def _first_arg_name(call: ast.Call) -> str | None:
    if call.args and isinstance(call.args[0], ast.Name):
        return call.args[0].id
    return None


def _cond_guards_alias(test: ast.expr, out_name: str, inp_name: str) -> bool:
    s = ast.unparse(test)
    return (f"{out_name} is not {inp_name}" in s) or (f"{inp_name} is not {out_name}" in s)


def scan_unguarded_aliased_deletes(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 5.1A: return ``[(lineno, detail)]`` for unguarded ``.delete()`` after identity-capable helpers."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.aliases: list[dict[str, tuple[str, str, int]]] = [{}]
            self.guarded: list[set[str]] = [set()]

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.aliases.append({})
            self.guarded.append(set())
            self.generic_visit(node)
            self.guarded.pop()
            self.aliases.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Assign(self, node: ast.Assign) -> None:
            if isinstance(node.value, ast.Call):
                cn = _call_name(node.value)
                if cn in _IDENTITY_CAPABLE_HELPERS:
                    inp = _first_arg_name(node.value)
                    if inp and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                        out = node.targets[0].id
                        if out != inp:
                            self.aliases[-1][inp] = (out, cn, node.lineno)
            self.generic_visit(node)

        def visit_Try(self, node: ast.Try) -> None:
            returned_inps: set[tuple[str, str]] = set()
            for s in node.body:
                if isinstance(s, ast.Return) and isinstance(s.value, ast.Call):
                    cn = _call_name(s.value)
                    if cn in _IDENTITY_CAPABLE_HELPERS:
                        inp = _first_arg_name(s.value)
                        if inp:
                            returned_inps.add((inp, cn))
            if returned_inps and node.finalbody:
                for sub in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
                    if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "delete" and isinstance(sub.func.value, ast.Name)):
                        for inp, cn in returned_inps:
                            if sub.func.value.id == inp:
                                hits.append((sub.lineno, f"try-return {cn}({inp}) finally {inp}.delete()"))
            self.generic_visit(node)

        def visit_If(self, node: ast.If) -> None:
            added: set[str] = set()
            for inp, (out, _, _) in list(self.aliases[-1].items()):
                if _cond_guards_alias(node.test, out, inp):
                    added.add(inp)
            self.guarded[-1] |= added
            for s in node.body:
                self.visit(s)
            self.guarded[-1] -= added
            for s in node.orelse:
                self.visit(s)

        def visit_Call(self, node: ast.Call) -> None:
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "delete"
                    and isinstance(node.func.value, ast.Name)):
                v = node.func.value.id
                if v in self.aliases[-1] and v not in self.guarded[-1]:
                    out, cn, ln = self.aliases[-1][v]
                    hits.append((node.lineno, f"{v}.delete() unguarded after {out} = {cn}({v}) at L{ln}"))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


def scan_uncontracted_param_deletes(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule 5.1B: return ``[(lineno, fn_name, detail)]`` for deleting caller param without consume/delete/donate."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn.name.startswith("_") or fn.name.startswith(_EXPLICIT_DELETER_PREFIXES):
            continue
        all_args = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
        if any(any(k in a.lower() for k in ("consume", "delete", "donate")) for a in all_args):
            continue
        param_set = set(all_args) - {"self", "cls"}
        if not param_set:
            continue

        reassigned: set[str] = set()
        deletes: list[tuple[int, str]] = []
        stack: list[ast.AST] = list(fn.body)
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(n, ast.Assign):
                for tgt in n.targets:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name) and sub.id in param_set:
                            reassigned.add(sub.id)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id in param_set:
                reassigned.add(n.target.id)
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "delete" and isinstance(n.func.value, ast.Name)
                    and n.func.value.id in param_set):
                deletes.append((n.lineno, n.func.value.id))
            stack.extend(ast.iter_child_nodes(n))

        for ln, v in deletes:
            if v not in reassigned:
                hits.append((ln, fn.name, f"deletes caller param `{v}` without consume/delete/donate contract"))

    hits.sort(key=lambda item: item[0])
    return hits


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================


def test_no_unguarded_delete_after_identity_helper():
    """Rule 5.1A: zero unguarded .delete() calls after identity-capable helpers."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if ".delete(" not in text:
            continue
        hits = scan_unguarded_aliased_deletes(text, rel)
        budget = _RULE_51A_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE delete-aliasing (Rule 5.1A unguarded aliased .delete()): got unguarded "
        "inp.delete() after identity-capable helper [" + " | ".join(violations) + "]; "
        "want `if out is not inp and not inp.is_deleted(): inp.delete()`; "
        "why identity fast-paths return `out is inp` so unguarded delete causes immediate UAD; "
        "fix guard deletion with `out is not inp`."
    )


def test_no_uncontracted_param_delete():
    """Rule 5.1B: zero public functions deleting caller-owned parameters without consume/delete/donate."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if ".delete(" not in text:
            continue
        hits = scan_uncontracted_param_deletes(text, rel)
        budget = _RULE_51B_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE delete-aliasing (Rule 5.1B uncontracted param delete): got public function "
        "deleting caller parameter without consume/delete/donate keyword contract ["
        + " | ".join(violations)
        + "]; want explicit `consume: bool = False` (or `delete` / `donate`) parameter; "
        "why deleting a caller-owned array silently causes UAD in callers that reuse it; "
        "fix gate deletion behind an explicit `consume` keyword parameter."
    )


# ===========================================================================
# Negative & positive control self-tests
# ===========================================================================


def test_control_rule_51a_aliased_delete():
    sample = (
        "def bad_unfold(w_p):\n"
        "    out = unfold_isdf_operator(w_p)\n"
        "    w_p.delete()\n"
        "    return out\n"
        "def bad_finally(vp):\n"
        "    try:\n"
        "        return _unfold_op(vp)\n"
        "    finally:\n"
        "        vp.delete()\n"
        "def good_guarded(w_p):\n"
        "    out = unfold_isdf_operator(w_p)\n"
        "    if out is not w_p and not w_p.is_deleted():\n"
        "        w_p.delete()\n"
        "    return out\n"
    )
    hits = scan_unguarded_aliased_deletes(sample, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [3, 9], hits


def test_control_rule_51b_param_delete():
    sample = (
        "def bad_moments(fH_R):\n"
        "    res = fH_R + 1\n"
        "    fH_R.delete()\n"
        "    return res\n"
        "def good_moments(fH_R, *, consume=False):\n"
        "    res = fH_R + 1\n"
        "    if consume:\n"
        "        fH_R.delete()\n"
        "    return res\n"
        "def release_buffer(buf):\n"
        "    buf.delete()\n"
    )
    hits = scan_uncontracted_param_deletes(sample, "src/bandstructure/example.py")
    assert [ln for ln, _, _ in hits] == [3], hits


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
