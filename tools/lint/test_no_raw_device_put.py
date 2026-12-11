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
    "services/symmetry_maps/src/symmetry_maps/density_symmetry_check.py": 3,
    "services/symmetry_maps/src/symmetry_maps/maps.py": 1,
    "services/wfn_loader/src/wfn_loader/loader.py": 2,
    "src/common/ws_images.py": 2,
    "src/gw/qsgw_head.py": 1,
    "src/gw/response_pencil.py": 11,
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


def _is_scalar_expr(node: ast.expr) -> bool:
    """True only for provably 0-D scalar literals or scalar casts like ``float(x)`` / ``int(x)``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex, bool)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_scalar_expr(node.operand)
    if isinstance(node, ast.Tuple) and len(node.elts) == 0:
        return True
    if isinstance(node, ast.Call):
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
        if name in ("int", "float", "complex", "bool", "int32", "int64", "float32", "float64", "complex128"):
            return True
    return False


def _gather_reput_and_local_device_hits(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Flag ``jnp.asarray(gather_to_host(...), device=...)`` and non-scalar ``device=jax.local_devices()[0]``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    def _is_jnp_ctor(node: ast.Call) -> bool:
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr in (
            "asarray", "array", "zeros", "ones", "full", "empty",
        ):
            val = fn.value
            if isinstance(val, ast.Name) and val.id == "jnp":
                return True
            if isinstance(val, ast.Attribute) and val.attr in ("numpy", "jnp"):
                return True
        return False

    def _has_gather_to_host(expr: ast.AST) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call):
                fn = sub.func
                if (isinstance(fn, ast.Name) and fn.id == "gather_to_host") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "gather_to_host"
                ):
                    return True
        return False

    def _is_local_devices_0(expr: ast.expr) -> bool:
        src = ast.unparse(expr)
        return "local_devices()[0]" in src

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_jnp_ctor(node):
            continue
        dev_kw = next((kw for kw in node.keywords if kw.arg == "device"), None)
        if dev_kw is None:
            continue
        first_arg = node.args[0] if node.args else None
        snippet = lines[node.lineno - 1].strip()
        if first_arg is not None and _has_gather_to_host(first_arg):
            hits.append((node.lineno, "gather_to_host-reput", snippet))
        elif _is_local_devices_0(dev_kw.value) and (first_arg is None or not _is_scalar_expr(first_arg)):
            hits.append((node.lineno, "nonscalar-local_devices[0]", snippet))

    hits.sort(key=lambda item: item[0])
    return hits


def test_no_gather_reput_or_nonscalar_local_devices_put():
    """Ban ``jnp.asarray(gather_to_host(...), device=...)`` and non-scalar ``device=jax.local_devices()[0]``."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in SANCTIONED_OWNERS:
            continue
        text = path.read_text(encoding="utf-8")
        if "device=" not in text:
            continue
        for ln, kind, snippet in _gather_reput_and_local_device_hits(text, rel):
            violations.append(f"{rel}:{ln} [{kind}]: {snippet}")

    assert not violations, (
        "GATE device-put-no-gather-reput: got forbidden single-device placement(s) ["
        + " | ".join(violations) + "]; "
        "want zero jnp.asarray(gather_to_host(...), device=...) or non-scalar device=jax.local_devices()[0]; "
        "why gathering to host and re-putting onto local_devices()[0] breaks multi-process sharding and wastes HBM; "
        "fix keep tensors sharded on mesh or place with device_put_process_local(..., NamedSharding(mesh, spec))."
    )


def test_lint_catches_gather_reput_and_nonscalar_local_devices():
    """Control variant: verifies the AST scanner flags gather_to_host re-puts and non-scalar local_devices()[0]."""
    bad = (
        "import jax, jax.numpy as jnp, numpy as np\n"
        "def f(x, dev0):\n"
        "    a = jnp.asarray(np.asarray(gather_to_host(x)), device=dev0)\n"
        "    b = jnp.asarray(x, device=jax.local_devices()[0])\n"
        "    c = jnp.asarray(0.0, device=jax.local_devices()[0])\n"
        "    d = jnp.asarray(float(x), device=jax.local_devices()[0])\n"
        "    return a, b, c, d\n"
    )
    hits = _gather_reput_and_local_device_hits(bad, "src/bse/sample.py")
    assert [(ln, k) for ln, k, _ in hits] == [
        (3, "gather_to_host-reput"),
        (4, "nonscalar-local_devices[0]"),
    ], hits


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
