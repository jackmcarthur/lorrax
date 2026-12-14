"""AST lint gate (Wave 28E): chunk-scaling & block-cap anti-pattern guards (Bug Class #6).

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_chunk_scaling_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces three structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 6B — No ``max(ndev, ndev * (... // ...))`` overflow-floor chunk pattern**:
   when the division yields 0 at large scale, flooring at ``ndev`` forces ``ndev``
   simultaneous slabs on GPU and triggers catastrophic OOM (the ``vq_interp.py:1246`` bug).
2. **Rule 6C — Strictly zero exact-divisor upward subtile searches
   ``for d in range(min_sub, local_dim + 1): if local_dim % d == 0``**:
   on rough/prime ``local_dim`` (e.g. ``10,002 = 2 * 3 * 1667`` or ``21,729 = 3 * 7243``),
   an exact-divisor search explodes subtile counts to ``2.78M–52.5M`` iterations
   (strictly 0 across the entire repo).
3. **Rule 6D — No hardcoded ``min(256, TILE_BYTES // ...)`` ceilings inside collective scans**:
   clamps panel width 10x+ below the byte budget and multiplies collective launches.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_6B_RATCHET: dict[str, int] = {
    "src/bse/vq_interp.py": 1,           # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_6D_RATCHET: dict[str, int] = {
    "src/gw/qsgw_head.py": 2,            # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

_NDEV_NAMES = frozenset({"ndev", "n_dev", "n_devices", "world_size", "P"})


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


def scan_ndev_floor_chunk_pattern(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 6B: return ``[(lineno, snippet)]`` for ``max(ndev, ndev * (... // ...))``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "max" and len(n.args) == 2:
            a0, a1 = n.args
            if isinstance(a0, ast.Name) and a0.id in _NDEV_NAMES:
                if isinstance(a1, ast.BinOp) and isinstance(a1.op, ast.Mult):
                    s1 = ast.unparse(a1)
                    if "//" in s1 and a0.id in s1:
                        hits.append((n.lineno, ast.unparse(n)[:80]))
    hits.sort(key=lambda item: item[0])
    return hits


def scan_exact_divisor_subtile_loops(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 6C: return ``[(lineno, snippet)]`` for exact-divisor upward search loops on ``local_dim``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
                and len(node.iter.args) == 2):
            src = ast.unparse(node)
            if "%" in src and "== 0" in src and ("min_sub" in src or "local_dim" in src):
                hits.append((node.lineno, src.splitlines()[0][:80]))
    hits.sort(key=lambda item: item[0])
    return hits


def scan_hardcoded_256_tile_cap(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 6D: return ``[(lineno, snippet)]`` for ``min(256, <budget> // <denom>)``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "min" and len(n.args) == 2:
            a0, a1 = n.args
            if (isinstance(a0, ast.Constant) and a0.value == 256
                    and isinstance(a1, ast.BinOp) and isinstance(a1.op, ast.FloorDiv)):
                hits.append((n.lineno, ast.unparse(n)[:80]))
            elif (isinstance(a1, ast.Constant) and a1.value == 256
                    and isinstance(a0, ast.BinOp) and isinstance(a0.op, ast.FloorDiv)):
                hits.append((n.lineno, ast.unparse(n)[:80]))
    hits.sort(key=lambda item: item[0])
    return hits


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================


def test_no_ndev_floor_chunk_overflow():
    """Rule 6B: zero max(ndev, ndev * (... // ...)) chunk formulas that blow past HBM on overflow."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "max(" not in text:
            continue
        hits = scan_ndev_floor_chunk_pattern(text, rel)
        budget = _RULE_6B_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE chunk-scaling (Rule 6B max(ndev, ndev*(...//...))): got chunk formula flooring at "
        "ndev on overflow [" + " | ".join(violations) + "]; "
        "want max(1, budget // per_rank_unit_bytes); why flooring at ndev allocates ndev full "
        "slabs simultaneously and OOMs (315-850 GB/rank); fix floor at 1 and compute per-rank bytes."
    )


def test_no_exact_divisor_subtile_search():
    """Rule 6C: strictly zero exact-divisor upward subtile search loops (zero ratchet)."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "range(" not in text or "%" not in text:
            continue
        hits = scan_exact_divisor_subtile_loops(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE chunk-scaling (Rule 6C exact-divisor subtile cliff): got exact-divisor upward search "
        "on local_dim [" + " | ".join(violations) + "]; "
        "want balanced tail-padded/clamped subtiles `n_sub = ceil(local_dim / target)` and "
        "`sub = ceil(local_dim / n_sub)`; why exact-divisor searches explode to 2.78M-52.5M "
        "subtiles on prime/rough local_dim; fix use balanced tail-handled subtiles."
    )


def test_no_hardcoded_256_tile_cap_in_collective_scans():
    """Rule 6D: zero hardcoded min(256, TILE_BYTES // ...) ceilings clamping panel widths."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "256" not in text:
            continue
        hits = scan_hardcoded_256_tile_cap(text, rel)
        budget = _RULE_6D_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE chunk-scaling (Rule 6D min(256, TILE_BYTES // ...)): got hardcoded 256 panel ceiling "
        "[" + " | ".join(violations) + "]; want letting the byte budget govern panel width "
        "(or raising cap >= 2048); why min(256, ...) multiplies collective psum/ppermute launches "
        "10x at 80 Ry / 200k; fix remove the hardcoded 256 ceiling."
    )


# ===========================================================================
# Negative & positive control self-tests
# ===========================================================================


def test_control_rule_6b_ndev_floor():
    sample = (
        "def bad(ndev, n_mu, ngkmax):\n"
        "    return max(ndev, ndev * (5e9 // (n_mu * ngkmax * 16 * ndev)))\n"
        "def good(ndev, n_mu, ngkmax, room):\n"
        "    per_q = max(1, (n_mu * ngkmax * 16) // ndev)\n"
        "    return max(1, int(0.5 * room) // per_q)\n"
    )
    hits = scan_ndev_floor_chunk_pattern(sample, "src/bse/example.py")
    assert [ln for ln, _ in hits] == [2], hits


def test_control_rule_6c_exact_divisor_subtile():
    sample = (
        "def bad(local_dim, target):\n"
        "    min_sub = -(-local_dim // target)\n"
        "    for d in range(min_sub, local_dim + 1):\n"
        "        if local_dim % d == 0:\n"
        "            return d\n"
        "    return 1\n"
        "def good(local_dim, target):\n"
        "    return 1 if local_dim <= target else -(-local_dim // target)\n"
    )
    hits = scan_exact_divisor_subtile_loops(sample, "src/centroid/example.py")
    assert [ln for ln, _ in hits] == [3], hits


def test_control_rule_6d_hardcoded_256_cap():
    sample = (
        "def bad(win_n, TILE_BYTES, per_band):\n"
        "    return min(win_n, max(1, min(256, int(TILE_BYTES) // per_band)))\n"
        "def good(win_n, TILE_BYTES, per_band):\n"
        "    return min(win_n, max(1, int(TILE_BYTES) // per_band))\n"
    )
    hits = scan_hardcoded_256_tile_cap(sample, "src/gw/example.py")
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
