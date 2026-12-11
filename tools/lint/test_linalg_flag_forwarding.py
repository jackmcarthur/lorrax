"""AST lint gate (Wave 27C R3): require explicit linalg flag forwarding on driver calls.

Guards against silent defaults overriding the user's deck linalg policy:
1. Calls to ``compute_wfns_fi``, ``h_transform``, ``interpolate_band_operator``, and
   ``grid_moments`` under ``src/`` and ``services/*/src/`` must explicitly pass
   ``use_low_mem_eigh=`` or ``linalg=``.
2. ``downfold`` calls to ``linalg_plan("eigh", ...)`` must explicitly forward
   ``batched_route=`` from a variable/config expression rather than omitting it or
   hardcoding the literal ``"auto"``.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_linalg_flag_forwarding.py``) and under ``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Calls that must explicitly forward ``use_low_mem_eigh=`` or ``linalg=``.
_LOW_MEM_EIGH_TARGETS = frozenset({
    "compute_wfns_fi",
    "h_transform",
    "interpolate_band_operator",
    "grid_moments",
})
_LOW_MEM_EIGH_KWS = frozenset({"use_low_mem_eigh", "linalg"})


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


def _is_eigh_first_arg(node: ast.Call) -> bool:
    if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "eigh":
        return True
    for kw in node.keywords:
        if kw.arg == "op" and isinstance(kw.value, ast.Constant) and kw.value.value == "eigh":
            return True
    return False


def scan_linalg_flag_forwarding(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, reason, snippet)]`` for calls dropping explicit linalg flags."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []
    is_downfold = "downfold" in relpath

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name is None:
            continue
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        snippet = lines[node.lineno - 1].strip()

        if name in _LOW_MEM_EIGH_TARGETS:
            if not (set(kw_map) & _LOW_MEM_EIGH_KWS):
                hits.append((
                    node.lineno,
                    f"{name}() missing explicit use_low_mem_eigh= / linalg=",
                    snippet,
                ))
        elif is_downfold and name == "linalg_plan" and _is_eigh_first_arg(node):
            if "batched_route" not in kw_map:
                hits.append((
                    node.lineno,
                    "downfold linalg_plan('eigh') missing explicit batched_route=",
                    snippet,
                ))
            else:
                val = kw_map["batched_route"]
                if isinstance(val, ast.Constant) and val.value == "auto":
                    hits.append((
                        node.lineno,
                        "downfold linalg_plan('eigh') hardcodes batched_route='auto' instead of forwarding flag",
                        snippet,
                    ))

    hits.sort(key=lambda item: item[0])
    return hits


def test_linalg_flags_explicitly_forwarded():
    """Every call to compute_wfns_fi / h_transform / interpolate_band_operator / grid_moments
    and downfold linalg_plan('eigh') must forward linalg policy flags explicitly."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if not any(tok in text for tok in (*_LOW_MEM_EIGH_TARGETS, "linalg_plan")):
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, reason, snippet in scan_linalg_flag_forwarding(text, rel):
            violations.append(f"{rel}:{ln} [{reason}]: {snippet}")

    assert not violations, (
        "GATE linalg-flag-forwarding: got call(s) omitting or hardcoding linalg flags ["
        + " | ".join(violations) + "]; "
        "want explicit use_low_mem_eigh=/linalg= on compute_wfns_fi, h_transform, "
        "interpolate_band_operator, grid_moments and forwarded batched_route= on downfold linalg_plan('eigh'); "
        "why omitted flags silently fall back to non-distributed eigh or ignore user batched_route; "
        "fix thread the resolved linalg/batched_route flag explicitly at every call site."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_linalg_flag_forwarding():
    bad_driver = (
        "def run():\n"
        "    compute_wfns_fi(ctilde=c, mesh_xy=m)\n"
        "    h_transform(meta, ctilde)\n"
        "    interpolate_band_operator(op, B_at_mu=B)\n"
        "    grid_moments(B_at_mu=B)\n"
        "    compute_wfns_fi(ctilde=c, use_low_mem_eigh=flag)\n"
        "    h_transform(meta, ctilde, linalg=lin)\n"
        "    interpolate_band_operator(op, B_at_mu=B, use_low_mem_eigh=flag)\n"
        "    grid_moments(B_at_mu=B, linalg=lin)\n"
    )
    hits = scan_linalg_flag_forwarding(bad_driver, "src/bse/sample_driver.py")
    assert [ln for ln, _, _ in hits] == [2, 3, 4, 5], hits

    bad_downfold = (
        "def run(batched_route):\n"
        "    linalg_plan('eigh', mesh, n=64)\n"
        "    linalg_plan('eigh', mesh, n=64, batched_route='auto')\n"
        "    linalg_plan('eigh', mesh, n=64, batched_route=batched_route)\n"
    )
    df_hits = scan_linalg_flag_forwarding(bad_downfold, "src/gw/downfold.py")
    assert [ln for ln, _, _ in df_hits] == [2, 3], df_hits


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
