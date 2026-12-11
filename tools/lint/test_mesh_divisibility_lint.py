"""AST lint gate (Wave 27C R6): mesh-divisibility & ``IndivisibleError`` safety invariants.

Guards against Class 7 ``IndivisibleError`` crashes on square 2D processor grids:
1. **No unguarded ``jnp.eye(nb_full)`` constrained onto ``NamedSharding(..., P(..., 'x', 'y'))``**:
   any function building ``jnp.eye(dim)`` and constraining it onto both ``'x'`` and ``'y'``
   must guard divisibility (``% px`` / ``% py`` / ``can_xy`` / ``spec_divisor`` / padded extent)
   or select replicated sharding when indivisible.
2. **No ``r_pad_divisor = 1`` alongside ``'x'``/``'y'`` ``NamedSharding``**:
   an r-chunk carrier sharded across ``'y'`` (or ``('y','x')``) must derive its divisor
   from ``spec_divisor(...)``, never hardcode ``1``.
3. **No unpadded ``(nc, nv)`` placement in ``_on_mesh`` and no ``NamedSharding(mesh_xy, ...)``
   inside an ``if mesh_xy is None:`` branch**:
   transition eigenvectors and host 2D exchange tiles placed onto ``P(..., 'x', 'y', ...)``
   must pad to mesh multiples, and ``mesh_xy is None`` branches must never construct
   ``NamedSharding(mesh_xy, ...)``.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_mesh_divisibility_lint.py``) and under ``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _repo_sources(root: Path = ROOT) -> list[Path]:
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


def _spec_contains_axes(node: ast.AST, wanted: set[str]) -> bool:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in wanted:
            found.add(sub.value)
    return wanted <= found


def _has_divisibility_guard(fn: ast.AST) -> bool:
    src = ast.unparse(fn)
    return any(
        tok in src
        for tok in (
            "% px", "% py", "% p_x", "% p_y",
            "can_xy", "spec_divisor", "padded_axis", "nb_storage",
            "pad_c", "pad_v", "pad_x", "pad_y", "_pad_2d_xy_host",
        )
    )


def _expr_has_nonconst_eye(expr: ast.AST) -> ast.Call | None:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "jnp.eye" and sub.args:
            arg0 = sub.args[0]
            if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, int) and arg0.value <= 8):
                return sub
    return None


def scan_unguarded_eye_xy_sharding(source: str, relpath: str) -> list[tuple[int, str]]:
    """Flag functions constraining a ``jnp.eye(non_const)`` (or variable derived from it)
    onto an unguarded ``NamedSharding(..., P(..., 'x', 'y'))``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []

    def _walk_fn_body(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
        """Nodes in ``fn`` excluding nested function/class bodies."""
        out: list[ast.AST] = []

        def _rec(n: ast.AST) -> None:
            if n is not fn and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            out.append(n)
            for c in ast.iter_child_nodes(n):
                _rec(c)

        _rec(fn)
        return out

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if _has_divisibility_guard(fn):
            continue
        own_nodes = _walk_fn_body(fn)
        eye_vars: dict[str, int] = {}
        unguarded_xy_vars: set[str] = set()
        for node in own_nodes:
            if isinstance(node, ast.Assign):
                eye_call = _expr_has_nonconst_eye(node.value)
                if eye_call is not None:
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            eye_vars[t.id] = eye_call.lineno
                if (
                    isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func) in ("NamedSharding", "jax.sharding.NamedSharding")
                    and _spec_contains_axes(node.value, {"x", "y"})
                    and not any(isinstance(s, ast.IfExp) for s in ast.walk(node.value))
                ):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            unguarded_xy_vars.add(t.id)
        for node in own_nodes:
            if not (isinstance(node, ast.Call) and ast.unparse(node.func).endswith("with_sharding_constraint")):
                continue
            if len(node.args) < 2:
                continue
            arg_val, arg_sh = node.args[0], node.args[1]
            sh_is_unguarded_xy = (
                (isinstance(arg_sh, ast.Name) and arg_sh.id in unguarded_xy_vars)
                or (
                    isinstance(arg_sh, ast.Call)
                    and ast.unparse(arg_sh.func) in ("NamedSharding", "jax.sharding.NamedSharding")
                    and _spec_contains_axes(arg_sh, {"x", "y"})
                    and not any(isinstance(s, ast.IfExp) for s in ast.walk(arg_sh))
                )
            )
            if not sh_is_unguarded_xy:
                continue
            direct_eye = _expr_has_nonconst_eye(arg_val)
            if direct_eye is not None:
                ln = direct_eye.lineno
                hits.append((ln, f"def {fn.name}: {lines[ln - 1].strip()}"))
            elif isinstance(arg_val, ast.Name) and arg_val.id in eye_vars:
                ln = eye_vars[arg_val.id]
                hits.append((ln, f"def {fn.name}: {lines[ln - 1].strip()}"))

    hits.sort(key=lambda item: item[0])
    return hits


def scan_r_pad_divisor_one_with_sharding(source: str, relpath: str) -> list[tuple[int, str]]:
    """Flag ``r_pad_divisor = 1`` inside a function using ``'x'`` or ``'y'`` ``NamedSharding``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        has_xy_sh = any(
            isinstance(n, ast.Call)
            and ast.unparse(n.func) in ("NamedSharding", "jax.sharding.NamedSharding")
            and (_spec_contains_axes(n, {"y"}) or _spec_contains_axes(n, {"x"}))
            for n in ast.walk(fn)
        )
        if not has_xy_sh:
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                if (
                    any(isinstance(t, ast.Name) and t.id == "r_pad_divisor" for t in node.targets)
                    and isinstance(node.value, ast.Constant)
                    and node.value.value == 1
                ):
                    hits.append((node.lineno, f"def {fn.name}: {lines[node.lineno - 1].strip()}"))

    hits.sort(key=lambda item: item[0])
    return hits


def scan_unpadded_xy_placement_and_none_mesh(source: str, relpath: str) -> list[tuple[int, str]]:
    """Flag ``NamedSharding(mesh, ...)`` inside ``if mesh is None:`` and unpadded ``_on_mesh``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        # 1. ``if <m> is None: ... NamedSharding(<m>, ...)``
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            if (
                len(node.test.ops) == 1
                and isinstance(node.test.ops[0], ast.Is)
                and len(node.test.comparators) == 1
                and isinstance(node.test.left, ast.Name)
                and isinstance(node.test.comparators[0], ast.Constant)
                and node.test.comparators[0].value is None
            ):
                mesh_var = node.test.left.id
                for stmt in node.body:
                    for sub in ast.walk(stmt):
                        if (
                            isinstance(sub, ast.Call)
                            and ast.unparse(sub.func) in ("NamedSharding", "jax.sharding.NamedSharding")
                            and sub.args
                            and isinstance(sub.args[0], ast.Name)
                            and sub.args[0].id == mesh_var
                        ):
                            hits.append((sub.lineno, f"NamedSharding({mesh_var}, ...) when {mesh_var} is None: {lines[sub.lineno - 1].strip()}"))

        # 2. ``_on_mesh`` placing raw (n_eig, 2, nc, nv, nk) onto P(None, None, 'x', 'y', None) without padding
        if isinstance(node, ast.FunctionDef) and node.name == "_on_mesh":
            has_xy_put = any(
                isinstance(sub, ast.Call)
                and ast.unparse(sub.func) in ("NamedSharding", "jax.sharding.NamedSharding")
                and _spec_contains_axes(sub, {"x", "y"})
                for sub in ast.walk(node)
            )
            if has_xy_put and not _has_divisibility_guard(node):
                hits.append((node.lineno, f"def _on_mesh: unpadded (nc, nv) placed onto ('x','y') without pad guard"))

    hits.sort(key=lambda item: item[0])
    return hits


def test_mesh_divisibility_invariants():
    """Repo-wide AST check for unguarded jnp.eye, r_pad_divisor=1, unpadded _on_mesh, and NamedSharding(None)."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "NamedSharding" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, detail in scan_unguarded_eye_xy_sharding(text, rel):
            violations.append(f"{rel}:{ln} [unguarded-eye-xy]: {detail}")
        for ln, detail in scan_r_pad_divisor_one_with_sharding(text, rel):
            violations.append(f"{rel}:{ln} [r-pad-divisor-1]: {detail}")
        for ln, detail in scan_unpadded_xy_placement_and_none_mesh(text, rel):
            violations.append(f"{rel}:{ln} [unpadded-or-none-mesh]: {detail}")

    assert not violations, (
        "GATE mesh-divisibility-safety: got Class-7 IndivisibleError hazard(s) ["
        + " | ".join(violations) + "]; "
        "want guarded jnp.eye sharding, spec_divisor-derived r_pad_divisor, padded (nc, nv) in _on_mesh, "
        "and zero NamedSharding(None, ...) calls; "
        "why unpadded/indivisible extents crash JAX with IndivisibleError on P >= 4 square meshes; "
        "fix pad to spec_divisor or fall back to replicated P(None, ...) when indivisible."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_mesh_divisibility_scanners():
    bad_eye = (
        "def embed(U, nb_full, mesh_xy):\n"
        "    sh = NamedSharding(mesh_xy, P(None, 'x', 'y'))\n"
        "    eye = jax.lax.with_sharding_constraint(jnp.eye(nb_full), sh)\n"
        "    return eye\n"
    )
    assert len(scan_unguarded_eye_xy_sharding(bad_eye, "src/gw/bad.py")) == 1

    good_eye = (
        "def embed(U, nb_full, mesh_xy):\n"
        "    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])\n"
        "    can_xy = (nb_full % px == 0 and nb_full % py == 0)\n"
        "    sh = NamedSharding(mesh_xy, P(None, 'x', 'y') if can_xy else P(None, None, None))\n"
        "    eye = jax.lax.with_sharding_constraint(jnp.eye(nb_full), sh)\n"
        "    return eye\n"
    )
    assert scan_unguarded_eye_xy_sharding(good_eye, "src/gw/good.py") == []

    bad_rpad = (
        "def prep(mesh_xy):\n"
        "    out_y = NamedSharding(mesh_xy, P(None, None, None, 'y'))\n"
        "    r_pad_divisor = 1\n"
        "    return out_y, r_pad_divisor\n"
    )
    assert len(scan_r_pad_divisor_one_with_sharding(bad_rpad, "src/common/bad.py")) == 1

    bad_mesh_none = (
        "def f(V_rows, mesh_xy):\n"
        "    if mesh_xy is None:\n"
        "        return device_put_process_local(V_rows, NamedSharding(mesh_xy, P(None, 'x', 'y')))\n"
        "def _on_mesh(evecs, mesh_xy):\n"
        "    return device_put_process_local(evecs, NamedSharding(mesh_xy, P(None, None, 'x', 'y', None)))\n"
    )
    hits = scan_unpadded_xy_placement_and_none_mesh(bad_mesh_none, "src/bse/bad.py")
    assert [ln for ln, _ in hits] == [3, 4], hits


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
