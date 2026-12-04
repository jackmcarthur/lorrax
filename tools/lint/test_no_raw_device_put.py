"""No raw ``jax.device_put`` outside sanctioned placement owners (``lxkit.placement``, ``common.collectives``).

Calling ``jax.device_put(host_arr, NamedSharding(mesh, spec))`` directly on a
multi-process mesh triggers JAX's hidden cross-process equality all-gather
(O(P) overhead and full-array replication risks) or fails under multi-host
sharding.  Every distributed host-to-device transfer in ``src/`` and
``services/*/src`` must route through ``lxkit.device_put_process_local`` /
``common.collectives.device_put_process_local`` (or ``replicate_to_mesh``).

Legacy sites in files outside this lint's cleanup scope carry an explicit
per-file upper-bound ratchet (:data:`_LEGACY_RATCHET`).  Every other file in
``src/`` and ``services/*/src`` (420+ modules) is held at ZERO raw
``jax.device_put`` calls: any new raw call anywhere fails immediately, while
ratcheted files may only decrease toward 0.

Runs standalone on login nodes with plain ``python3 tools/lint/test_no_raw_device_put.py``
(no JAX required) as well as under ``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Sanctioned placement owners allowed to call ``jax.device_put`` directly.
SANCTIONED_OWNERS = frozenset({
    "services/lxkit/src/lxkit/placement.py",
    "src/common/collectives.py",
})

#: Monotonic upper-bound ratchet for remaining legacy raw ``jax.device_put``
#: sites outside the cleaned modules.  Counts may only shrink toward 0.
_LEGACY_RATCHET: dict[str, int] = {
    "services/distrib_la/src/distrib_la/_result_check.py": 1,
    "services/distrib_la/src/distrib_la/nonnegative.py": 1,
    "services/symmetry_maps/src/symmetry_maps/density_symmetry_check.py": 3,
    "services/symmetry_maps/src/symmetry_maps/maps.py": 1,
    "services/wfn_loader/src/wfn_loader/loader.py": 3,
    "src/bandstructure/fh_interp.py": 3,
    "src/bse/vq_interp.py": 1,
    "src/common/ws_images.py": 2,
    "src/gw/qsgw_head.py": 1,
    "src/gw/response_pencil.py": 11,
    "src/gw/sc_iteration.py": 3,
    "src/gw/tangential_head_scalar.py": 1,
    "src/isdf/core.py": 2,
    "src/mixing/acceleration.py": 1,
}


def _repo_sources(root: Path = ROOT) -> list[Path]:
    """List tracked Python sources under ``src/`` and ``services/*/src`` via git."""
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files"],
        text=True,
    ).splitlines()
    paths = [
        root / rel
        for rel in sorted(out)
        if rel.endswith(".py")
        and (rel.startswith("src/") or (rel.startswith("services/") and "/src/" in rel))
        and (root / rel).is_file()
    ]
    return paths


def _raw_device_put_hits(path: Path, *, root: Path = ROOT) -> list[str]:
    """Return formatted ``relpath:lineno: line`` entries for raw ``device_put`` uses."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    lines = text.splitlines()
    rel = path.relative_to(root).as_posix()
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        hit = False
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "device_put":
                hit = True
            elif isinstance(fn, ast.Name) and fn.id == "device_put":
                hit = True
        elif isinstance(node, ast.ImportFrom) and node.module == "jax":
            if any(alias.name == "device_put" for alias in node.names):
                hit = True
        if hit:
            hits.append((node.lineno, f"{rel}:{node.lineno}: {lines[node.lineno - 1].strip()}"))
    hits.sort(key=lambda item: item[0])
    return [msg for _, msg in hits]


def test_no_new_raw_device_put_calls():
    """Zero raw ``jax.device_put`` in all non-ratcheted modules; ratcheted files never grow."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in SANCTIONED_OWNERS:
            continue
        hits = _raw_device_put_hits(path, root=ROOT)
        budget = _LEGACY_RATCHET.get(rel, 0)
        if len(hits) > budget:
            violations.append(
                f"{rel}: found {len(hits)} raw jax.device_put call(s) (budget {budget}):\n    "
                + "\n    ".join(hits)
            )
    assert not violations, (
        "Raw jax.device_put call(s) exceed budget; use lxkit.device_put_process_local "
        "or common.collectives.device_put_process_local:\n  " + "\n  ".join(violations)
    )


def test_lint_catches_raw_device_put_and_import():
    """Control variant: verifies the AST scanner flags both call forms and direct imports."""
    tmp_dir = Path(tempfile.mkdtemp())
    bad = tmp_dir / "sample.py"
    bad.write_text(
        "import jax\n"
        "from jax import device_put\n"
        "from common.collectives import device_put_process_local\n"
        "def f(x, sh):\n"
        "    a = jax.device_put(x, sh)\n"
        "    b = device_put(x, sh)\n"
        "    c = device_put_process_local(x, sh)\n"
        "    return a, b, c\n",
        encoding="utf-8",
    )
    hits = _raw_device_put_hits(bad, root=tmp_dir)
    lines = [int(h.split(":")[1]) for h in hits]
    assert lines == [2, 5, 6], hits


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
