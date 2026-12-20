"""AST lint gate (Wave 28E): collective temporary-buffer & trailing-slice hygiene (Bug Class 5.2).

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_collective_temp_and_slice_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces three structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 5.2A — No trailing slice directly on ``lax.all_to_all`` / ``lax.all_gather``**:
   forbids ``lax.all_to_all(...)[...]`` / ``lax.all_gather(...)[...]`` which materialize
   both the full padded collective output and a sliced copy simultaneously in HBM.
2. **Rule 5.2B — Ratcheted non-leading-axis ``lax.all_gather(..., axis=k)`` (``k > 0``)
   outside chunked loops**:
   XLA emits a full layout-conversion temporary for non-leading-axis ``all_gather``;
   new un-chunked ``axis > 0`` gathers are strictly forbidden outside ``lax.scan`` /
   ``lax.fori_loop`` / ``lax.map`` / Python chunk loops.
3. **Rule 5.2C — Zero ``lax.psum(jnp.where(rx == ry, ...))`` transpose anti-pattern**:
   forbids emulating a 2D mesh diagonal transpose via ``zeros_like`` + ``psum`` instead
   of a single point-to-point ``lax.ppermute`` (strictly 0 across the entire repo).
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Exact bidirectional ratchet for audited direct-slice sites (actual == budget).
_RULE_52A_RATCHET: dict[str, int] = {
    "src/centroid/sketch_select.py": 1,     # audited sketch slice
    "src/gw/qsgw_density.py": 1,
}

#: Exact bidirectional ratchet for audited un-chunked non-leading-axis all_gather sites (actual == budget).
_RULE_52B_RATCHET: dict[str, int] = {
    "services/distrib_la/src/distrib_la/_panel_matmul.py": 2,
    "services/symmetry_maps/src/symmetry_maps/qgrid_trs.py": 2,
    "services/symmetry_maps/src/symmetry_maps/unfold_load.py": 4,
    "src/bse/bse_ring_comm.py": 4,
    "src/bse/bse_stack_matvec.py": 2,
    "src/bse/w_ladder.py": 1,
    "src/common/contract_bands.py": 1,
    "src/common/wfn_transforms.py": 2,
    "src/file_io/restart_bundle.py": 1,
    "src/gw/lr_channels.py": 2,
    "src/gw/minimax_screening.py": 2,
    "src/gw/qsgw_density.py": 3,
    "src/gw/tangential_directions.py": 1,
    "src/isdf/zeta_mubatch.py": 3,
}

_DIAG_AXIS_NAMES = frozenset({"rx", "ry", "px", "py", "ix", "iy"})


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


def scan_trailing_slice_on_collective(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 5.2A: return ``[(lineno, detail)]`` for subscript slicing directly on ``all_to_all`` / ``all_gather``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Call):
            cn = _call_name(n.value)
            if cn in ("all_to_all", "all_gather"):
                hits.append((n.lineno, f"{cn}(...)[{ast.unparse(n.slice)[:30]}]"))
    hits.sort(key=lambda item: item[0])
    return hits


def scan_non_leading_all_gather(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 5.2B: return ``[(lineno, detail)]`` for ``all_gather(..., axis=k)`` (``k > 0``) outside loops."""
    tree = ast.parse(source, filename=relpath)
    loop_fns: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _call_name(n) in ("scan", "fori_loop", "map"):
            for a in n.args[:3]:
                if isinstance(a, ast.Name):
                    loop_fns.add(a.id)

    hits: list[tuple[int, str]] = []

    def _walk(node: ast.AST, in_loop: bool) -> None:
        now_loop = in_loop
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in loop_fns:
            now_loop = True
        if isinstance(node, ast.For):
            now_loop = True
        if isinstance(node, ast.Call) and _call_name(node) == "all_gather":
            ax: int | None = None
            for kw in node.keywords:
                if kw.arg == "axis" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                    ax = kw.value.value
            if ax is None and len(node.args) > 3 and isinstance(node.args[3], ast.Constant) and isinstance(node.args[3].value, int):
                ax = node.args[3].value
            if ax is not None and ax > 0 and not now_loop:
                hits.append((node.lineno, f"un-chunked all_gather(axis={ax})"))
        for ch in ast.iter_child_nodes(node):
            _walk(ch, now_loop)

    _walk(tree, False)
    hits.sort(key=lambda item: item[0])
    return hits


def scan_psum_where_diagonal_transpose(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 5.2C: return ``[(lineno, detail)]`` for ``lax.psum(jnp.where(rx == ry, ...))``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "psum" and node.args:
            a0 = node.args[0]
            if isinstance(a0, ast.Call) and _call_name(a0) == "where" and a0.args:
                cond = a0.args[0]
                if isinstance(cond, ast.Compare) and len(cond.ops) == 1 and isinstance(cond.ops[0], ast.Eq):
                    lhs = ast.unparse(cond.left)
                    rhs = ast.unparse(cond.comparators[0])
                    if lhs != rhs and {lhs, rhs} <= _DIAG_AXIS_NAMES:
                        hits.append((node.lineno, ast.unparse(node)[:80]))
    hits.sort(key=lambda item: item[0])
    return hits


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================


def test_no_new_trailing_slice_on_collectives():
    """Rule 5.2A: zero new direct trailing slices on lax.all_to_all / lax.all_gather."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "all_to_all" not in text and "all_gather" not in text:
            continue
        hits = scan_trailing_slice_on_collective(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _RULE_52A_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE collective-temp-slice (Rule 5.2A trailing slice on collective): got direct "
        "subscript slice on lax.all_to_all / lax.all_gather [" + " | ".join(violations) + "]; "
        "want keeping padded carrier or slicing inside a bounded lax.scan; why trailing slices "
        "directly after collectives force 2x-3x peak HBM copies; fix avoid direct post-collective slices."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_52A_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE collective-temp-slice (Rule 5.2A exact ratchet): stale _RULE_52A_RATCHET "
        "entries have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


def test_no_new_unchunked_non_leading_all_gather():
    """Rule 5.2B: zero new un-chunked non-leading-axis lax.all_gather(axis=k > 0)."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "all_gather" not in text:
            continue
        hits = scan_non_leading_all_gather(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _RULE_52B_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE collective-temp-slice (Rule 5.2B non-leading all_gather): got new un-chunked "
        "all_gather(..., axis=k) with k > 0 outside scan/loop [" + " | ".join(violations) + "]; "
        "want leading axis=0 gather or chunked lax.scan / lax.fori_loop; why XLA allocates a "
        "full layout-conversion temporary for non-leading-axis all_gather; fix chunk or gather on axis=0."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_52B_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE collective-temp-slice (Rule 5.2B exact ratchet): stale _RULE_52B_RATCHET "
        "entries have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


def test_no_psum_where_diagonal_transpose():
    """Rule 5.2C: strictly zero lax.psum(jnp.where(rx == ry, ...)) diagonal transposes anywhere."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "psum" not in text or "where" not in text:
            continue
        hits = scan_psum_where_diagonal_transpose(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE collective-temp-slice (Rule 5.2C psum-where transpose): got lax.psum(jnp.where(rx == ry, ...)) "
        "[" + " | ".join(violations) + "]; want single point-to-point lax.ppermute across "
        "((r * px + c, c * px + r)); why psum+where allocates zeros_like and sends px-times traffic; "
        "fix replace with lax.ppermute."
    )


# ===========================================================================
# Negative & positive control self-tests
# ===========================================================================


def test_control_rule_52a_trailing_slice():
    sample = (
        "def bad(x, axes, n):\n"
        "    a = lax.all_to_all(x, axes, split_axis=0, concat_axis=3, tiled=True)[..., :n]\n"
        "    b = lax.all_gather(x, axes, axis=0, tiled=True)[:n]\n"
        "    return a, b\n"
        "def good(x, axes):\n"
        "    return lax.all_to_all(x, axes, split_axis=0, concat_axis=3, tiled=True)\n"
    )
    hits = scan_trailing_slice_on_collective(sample, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [2, 3], hits


def test_control_rule_52b_non_leading_all_gather():
    sample = (
        "def bad(x):\n"
        "    return lax.all_gather(x, 'y', axis=3, tiled=True)\n"
        "def good_leading(x):\n"
        "    return lax.all_gather(x, 'y', axis=0, tiled=True)\n"
        "def good_scanned(xs):\n"
        "    def step(carry, x):\n"
        "        return carry, lax.all_gather(x, 'y', axis=2, tiled=True)\n"
        "    return lax.scan(step, None, xs)\n"
    )
    hits = scan_non_leading_all_gather(sample, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [2], hits


def test_control_rule_52c_psum_where_transpose():
    sample = (
        "def bad(x_row, rx, ry):\n"
        "    return lax.psum(jnp.where(rx == ry, x_row, jnp.zeros_like(x_row)), 'x')\n"
        "def good(x_row, across):\n"
        "    return lax.ppermute(x_row, ('x', 'y'), perm=across)\n"
    )
    hits = scan_psum_where_diagonal_transpose(sample, "src/centroid/example.py")
    assert [ln for ln, _ in hits] == [2], hits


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
