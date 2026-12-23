"""AST lint gate (Wave 48): canonical ``lxkit.all_to_all`` routing hygiene.

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_all_to_all_routing_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces one structural invariant across ``src/`` and ``services/*/src/``:

- **Rule A2A-1 — Zero raw ``jax.lax.all_to_all`` / ``lax.all_to_all`` outside
  ``services/lxkit/src/lxkit/collectives.py``**:
  All mesh ``all_to_all`` collectives must route through :func:`lxkit.all_to_all`
  so large-scale 2D ``('x', 'y')`` exchanges factor into ``O(sqrt(P))`` peers at
  ``P >= 64`` (``P >= 32`` on ROCm) and multi-node ROCm exchanges (`p >= 6`)
  lower cleanly to single-peer shift-by-k ``ppermute`` rings instead of hitting
  Frontier RCCL 2.30.4 / Slingshot CXI multi-peer proxy deadlocks.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_OWNER = "services/lxkit/src/lxkit/collectives.py"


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


def _is_raw_lax_all_to_all_call(node: ast.Call, lax_aliases: set[str], jax_aliases: set[str]) -> bool:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr == "all_to_all":
        base = fn.value
        # lax.all_to_all(...) or aliased _lax.all_to_all(...)
        if isinstance(base, ast.Name) and base.id in lax_aliases:
            return True
        # jax.lax.all_to_all(...) or aliased _jax.lax.all_to_all(...)
        if (
            isinstance(base, ast.Attribute)
            and base.attr == "lax"
            and isinstance(base.value, ast.Name)
            and base.value.id in jax_aliases
        ):
            return True
    return False


def scan_raw_lax_all_to_all(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, detail)]`` for raw ``jax.lax.all_to_all`` / ``lax.all_to_all``."""
    if relpath == _OWNER:
        return []
    tree = ast.parse(source, filename=relpath)
    lax_aliases: set[str] = {"lax"}
    jax_aliases: set[str] = {"jax"}
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "jax":
                    jax_aliases.add(alias.asname or "jax")
                elif alias.name in ("jax.lax", "jax._src.lax"):
                    lax_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "jax":
                for alias in node.names:
                    if alias.name == "lax":
                        lax_aliases.add(alias.asname or "lax")
            elif node.module in ("jax.lax", "jax._src.lax"):
                for alias in node.names:
                    if alias.name == "all_to_all":
                        hits.append((node.lineno, f"from {node.module} import all_to_all"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_raw_lax_all_to_all_call(node, lax_aliases, jax_aliases):
            hits.append((node.lineno, ast.unparse(node.func)))
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_raw_lax_all_to_all_outside_lxkit():
    """Rule A2A-1: strictly zero raw jax.lax.all_to_all / lax.all_to_all outside lxkit/collectives.py."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel == _OWNER or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "all_to_all" not in text:
            continue
        hits = scan_raw_lax_all_to_all(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE all-to-all-routing (Rule A2A-1): got raw lax.all_to_all outside "
        f"{_OWNER} [" + " | ".join(violations) + "]; "
        "want lxkit.all_to_all; why raw lax.all_to_all bypasses O(sqrt(P)) 2D factoring "
        "and ROCm single-peer ppermute-ring deadlock protection at P >= 64..4096; "
        "fix replace jax.lax.all_to_all / lax.all_to_all with lxkit.all_to_all."
    )


def test_control_all_to_all_routing_lint():
    bad = (
        "import jax\n"
        "from jax import lax\n"
        "from jax import lax as _lax\n"
        "from jax.lax import all_to_all\n"
        "def f(x):\n"
        "    a = jax.lax.all_to_all(x, 'x', 0, 1, tiled=True)\n"
        "    b = lax.all_to_all(a, ('x', 'y'), split_axis=0, concat_axis=0, tiled=True)\n"
        "    c = _lax.all_to_all(b, 'y', 0, 1, tiled=True)\n"
        "    return c\n"
    )
    hits = scan_raw_lax_all_to_all(bad, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [4, 6, 7, 8], hits
    # Owner file is exempt.
    assert scan_raw_lax_all_to_all(bad, _OWNER) == []

    good = (
        "import lxkit\n"
        "def f(x):\n"
        "    return lxkit.all_to_all(x, ('x', 'y'), split_axis=0, concat_axis=0, tiled=True)\n"
    )
    assert scan_raw_lax_all_to_all(good, "src/gw/example.py") == []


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
