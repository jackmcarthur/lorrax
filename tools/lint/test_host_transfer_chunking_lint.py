"""AST lint gate (Wave 27F): forbid unchunked direct ``.copy_to_host_async()`` calls.

Calling ``buf.copy_to_host_async()`` directly on unchunked device shards outside
``src/common/collectives.py`` expands PJRT's permanent pinned
``host_memory_allocator_`` BFC pool to multi-GB high-water marks (causing Linux
OOM on multi-rank runs — Bombs #1/#2).

Every GPU->host transfer in ``src/`` and ``services/*/src/`` must route through
``src/common/collectives.py``'s ``<= 512 MiB`` strip-chunked streaming helpers
(``spill_to_q_host``, ``AsyncQHostWriter``, ``stream_q_host_*``, etc.).

Only strictly ``<= 512 MiB``-bounded audited sites carry an explicit monotonic
ratchet entry in :data:`_BOUNDED_D2H_ALLOWLIST`; every other file in ``src/``
and ``services/*/src/`` (including ``src/gw/mpa/sigma.py``) is held strictly at
ZERO.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_host_transfer_chunking_lint.py``) and under
``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Sanctioned owner of strip-chunked (<= 512 MiB) PJRT async D2H helpers.
SANCTIONED_D2H_OWNERS = frozenset({
    "src/common/collectives.py",
    "src/common/host_spill.py",
})

#: Exact bidirectional ratchet allowlist (actual == budget) ONLY for strictly <= 512 MiB-bounded
#: audited D2H sites. Every other module (including ``src/gw/mpa/sigma.py``) is held strictly at 0.
_BOUNDED_D2H_ALLOWLIST: dict[str, int] = {
    # Double-buffered strip D2H explicitly capped by _double_buf_strip_cap(_pinned_burst_cap()) <= 512 MiB.
    "src/isdf/core.py": 1,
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


def scan_direct_copy_to_host_async(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, fn_chain, snippet)]`` for direct ``.copy_to_host_async()`` calls."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Call(self, node: ast.Call) -> None:
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "copy_to_host_async":
                chain = ">".join(self.fn_stack) or "<module>"
                hits.append((node.lineno, chain, lines[node.lineno - 1].strip()))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_direct_copy_to_host_async_outside_collectives():
    """Zero direct ``.copy_to_host_async()`` outside ``src/common/collectives.py`` (and <=512 MiB allowlist)."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in SANCTIONED_D2H_OWNERS:
            continue
        text = path.read_text(encoding="utf-8")
        if "copy_to_host_async" not in text:
            continue
        hits = scan_direct_copy_to_host_async(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _BOUNDED_D2H_ALLOWLIST.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({ch}): {s}" for ln, ch, s in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE host-transfer-chunking: got direct .copy_to_host_async() outside "
        "src/common/collectives.py [" + " | ".join(violations) + "]; "
        "want zero unchunked D2H calls outside sanctioned <= 512 MiB streaming helpers; "
        "why direct copy_to_host_async() on multi-GB shards grows PJRT's permanent pinned "
        "host_memory_allocator_ pool and triggers host Linux OOM; "
        "fix route through common.collectives strip-chunked (<= 512 MiB) spill/stream helpers."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_BOUNDED_D2H_ALLOWLIST.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE host-transfer-chunking (exact ratchet): stale _BOUNDED_D2H_ALLOWLIST "
        "entries have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


def test_isdf_core_allowlisted_d2h_enforces_strip_cap():
    """Guardrail: if ``src/isdf/core.py`` retains its allowlisted D2H site, it must stay strip-capped."""
    path = ROOT / "src" / "isdf" / "core.py"
    text = path.read_text(encoding="utf-8")
    hits = scan_direct_copy_to_host_async(text, "src/isdf/core.py")
    if hits:
        assert "_pinned_burst_cap" in text and "_double_buf_strip_cap" in text, (
            "GATE host-transfer-chunking: src/isdf/core.py retains a direct copy_to_host_async() "
            "site without _double_buf_strip_cap(_pinned_burst_cap()) <= 512 MiB strip bounding."
        )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_copy_to_host_async_scanner():
    sample = (
        "def bad_spill(shards):\n"
        "    for sh in shards:\n"
        "        sub = slice_1pq(sh.data)\n"
        "        if hasattr(sub, 'copy_to_host_async'):\n"
        "            sub.copy_to_host_async()\n"
        "def good_spill(arr):\n"
        "    # hasattr alone or docstring mention must not fire\n"
        "    return spill_to_q_host(arr, delete=True)\n"
    )
    hits = scan_direct_copy_to_host_async(sample, "src/gw/mpa/sigma.py")
    assert [ln for ln, _, _ in hits] == [5], hits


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
