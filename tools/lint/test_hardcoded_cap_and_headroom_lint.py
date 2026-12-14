"""AST lint gate (Wave 28E): ``select_subtile_2d_grid`` headroom & ``1x1 axis`` gate consistency (Bug Class 5.3).

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_hardcoded_cap_and_headroom_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces two structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 5.3A — Explicit ``headroom_target_bytes=...`` required on every ``select_subtile_2d_grid`` call**:
   strictly zero ratchet across the entire repo.
2. **Rule 5.3B — No unguarded ``<= room`` / ``<= room_before_poles`` / ``<= lim`` / ``<= budget``
   ``1x1 axis`` short-circuit before ``select_subtile_2d_grid`` / ``sigma_subtile_2d_route``**:
   prevents decks in the ``[84%, 100%]`` HBM regime from bypassing 2D subtiling into
   un-subtiled ``1x1 axis``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_53B_RATCHET: dict[str, int] = {
    "src/common/memory_plan.py": 1,      # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/mpa/sigma.py": 2,            # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/stage_inventory.py": 1,      # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/w_isdf.py": 1,               # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

_RAW_CAP_NAMES = frozenset({"room", "room_before_poles", "lim", "budget"})
_SUBTILE_ROUTER_FUNCS = frozenset({"select_subtile_2d_grid", "sigma_subtile_2d_route"})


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
    return ""


def _own_fn_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def scan_subtile_grid_headroom_kwarg(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 5.3A: return ``[(lineno, snippet)]`` for ``select_subtile_2d_grid(...)`` missing ``headroom_target_bytes``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _call_name(n) == "select_subtile_2d_grid":
            if not any(kw.arg == "headroom_target_bytes" for kw in n.keywords):
                hits.append((n.lineno, lines[n.lineno - 1].strip()))
    hits.sort(key=lambda item: item[0])
    return hits


def scan_unguarded_axis_short_circuits(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule 5.3B: return ``[(lineno, fn_name, cond)]`` for raw ``<= room/budget`` short-circuits before subtile routing."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = _own_fn_nodes(fn)
        has_router = any(
            isinstance(n, ast.Call) and _call_name(n) in _SUBTILE_ROUTER_FUNCS
            for n in nodes
        )
        if not has_router:
            continue
        for n in nodes:
            if isinstance(n, ast.If) and isinstance(n.test, ast.Compare):
                if (len(n.test.ops) == 1
                        and isinstance(n.test.ops[0], (ast.LtE, ast.Lt))
                        and len(n.test.comparators) == 1):
                    rhs = ast.unparse(n.test.comparators[0])
                    if rhs in _RAW_CAP_NAMES and any(isinstance(s, ast.Return) for s in n.body):
                        hits.append((n.lineno, fn.name, ast.unparse(n.test)[:70]))

    hits.sort(key=lambda item: item[0])
    return hits


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================


def test_select_subtile_2d_grid_requires_headroom_target_bytes():
    """Rule 5.3A: every select_subtile_2d_grid(...) call must pass headroom_target_bytes=... (zero ratchet)."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "select_subtile_2d_grid" not in text:
            continue
        hits = scan_subtile_grid_headroom_kwarg(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {s}" for ln, s in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE headroom-cap (Rule 5.3A select_subtile_2d_grid headroom): got call missing "
        "headroom_target_bytes=... [" + " | ".join(violations) + "]; "
        "want explicit headroom_target_bytes = max(0.0, 0.84 * budget - base); "
        "why omitting headroom_target_bytes lets subtiled routes fill >90% HBM and OOM; "
        "fix pass headroom_target_bytes explicitly."
    )


def test_no_unguarded_1x1_axis_short_circuit_before_subtile_router():
    """Rule 5.3B: zero raw <= room/budget 1x1 axis short-circuits bypassing select_subtile_2d_grid."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "select_subtile_2d_grid" not in text and "sigma_subtile_2d_route" not in text:
            continue
        hits = scan_unguarded_axis_short_circuits(text, rel)
        budget = _RULE_53B_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {cond}" for ln, fn, cond in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE headroom-cap (Rule 5.3B 1x1 axis headroom bypass): got raw `<= room`/`<= budget` "
        "early return before select_subtile_2d_grid [" + " | ".join(violations) + "]; "
        "want gating 1x1 axis against min(0.90 * room, max(0.0, 0.84 * budget - base)); "
        "why raw <= room short-circuits decks in the [84%, 100%] HBM regime before 2D subtiling; "
        "fix apply the headroom target cap to the 1x1 axis gate."
    )


# ===========================================================================
# Negative & positive control self-tests
# ===========================================================================


def test_control_rule_53a_headroom_kwarg():
    sample = (
        "def bad(room):\n"
        "    return select_subtile_2d_grid(room, 100, 100)\n"
        "def good(room, ht):\n"
        "    return select_subtile_2d_grid(room, 100, 100, headroom_target_bytes=ht)\n"
    )
    hits = scan_subtile_grid_headroom_kwarg(sample, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [2], hits


def test_control_rule_53b_axis_short_circuit():
    sample = (
        "def bad_route(axis_need, room, budget, base):\n"
        "    if axis_need <= room:\n"
        "        return None\n"
        "    ht = max(0.0, 0.84 * budget - base)\n"
        "    return select_subtile_2d_grid(room, 100, 100, headroom_target_bytes=ht)\n"
        "def good_route(axis_need, room, budget, base):\n"
        "    ht = max(0.0, 0.84 * budget - base)\n"
        "    if axis_need <= min(0.90 * room, ht):\n"
        "        return None\n"
        "    return select_subtile_2d_grid(room, 100, 100, headroom_target_bytes=ht)\n"
    )
    hits = scan_unguarded_axis_short_circuits(sample, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [2], hits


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
