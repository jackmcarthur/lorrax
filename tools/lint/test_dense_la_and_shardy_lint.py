"""AST lint gate: Dense-LA Meta & Shardy panel-sharding invariants.

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with ``python3 tools/lint/test_dense_la_and_shardy_lint.py``, under ``pytest
tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces five structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule LA-1A — Zero raw ``left_side=True, lower=True`` ``triangular_solve``
   outside ``distrib_la/local_lu.py``:**
   Every left-side lower triangular solve must route through
   ``distrib_la.tri_solve_local`` so ROCm's ``>2^31``-byte ``trsm`` span bug is
   guarded uniformly across CUDA, ROCm, and CPU.
2. **Rule LA-1B — Zero un-broadcast size-1 RHS (``[None]`` / ``jnp.eye(...)``)
   into ``triangular_solve`` / ``tri_solve_local``:**
   JAX's Shardy partitioner accepts ``(1, n, n)`` against ``(b, n, n)`` when
   ``b == 1`` and crashes with ``Batching dimension corresponds to two sizes``
   at ``b > 1``.  Callers must explicitly ``jnp.broadcast_to(..., g.shape)``
   before calling a batched triangular solve.
3. **Rule LA-2 — Ratcheted ``cuda_lhs_jit(...)`` without explicit
   ``out_shardings=``:**
   Omitting ``out_shardings=`` on a ``cuda_lhs_jit`` wrapper over sharded
   inputs allows XLA/Shardy to silently replicate face stacks.  Zero new sites
   are allowed; existing audited sites are monotonically ratcheted.
4. **Rule LA-3 — Zero pinned ``jnp.eye`` and ratcheted ``jnp.{arange,zeros,ones,linspace}``
   outside traced functions inside ``@lru_cache`` kernel factories:**
   Allocating ``jnp.eye(ell)`` in an ``@lru_cache`` closure outside ``@jit``
   pins 70–268 MiB device arrays per cache entry and bloats StableHLO with hex
   constants.  Construct index/identity arrays inside the traced function.
5. **Rule LA-4 — Ratcheted direct ``jnp.linalg.{svd,solve,inv,pinv}`` and
   ``jax.scipy.linalg.{lu_solve,cho_solve}`` in ``src/``:**
   Extends ``test_eigh_owner.py`` so new driver-level dense LA routes through
   ``distrib_la`` (single owner for CUDA/ROCm/CPU backends & capacity pricing).
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Rule LA-1A: strictly only local_lu.py may invoke raw left_side=True lower=True triangular_solve.
_RAW_LEFT_TRI_SOLVE_ALLOWLIST = frozenset({
    "services/distrib_la/src/distrib_la/local_lu.py",
})

#: Rule LA-2: monotonic ratchet for audited cuda_lhs_jit calls lacking explicit out_shardings=.
_RULE_LA2_CUDA_LHS_RATCHET: dict[str, int] = {
    "services/distrib_la/src/distrib_la/matmul_plan.py": 4,
    "src/bse/bsemat_export.py": 1,
    "src/common/contract_bands.py": 1,
    "src/common/mtxel_sweep.py": 1,
    "src/gw/epsmat_export.py": 1,
    "src/gw/greens_function_kernel.py": 1,
    "src/isdf/zeta_mubatch.py": 4,
}

#: Rule LA-3: monotonic ratchet for audited small 1D index/mask arrays in @lru_cache factories
#: (jnp.eye is strictly 0 everywhere — never allowlisted).
_RULE_LA3_LRU_OUTER_ARRAY_RATCHET: dict[str, int] = {
    "services/distrib_la/src/distrib_la/nonnegative.py": 6,
    "src/bse/vq_interp.py": 4,
    "src/common/chi_from_dipole.py": 2,
    "src/common/psi_G_store.py": 1,
    "src/gw/cohsex_sigma.py": 1,
    "src/gw/downfold_run.py": 2,
    "src/gw/ppm_accumulators.py": 3,
    "src/gw/subtile_stream.py": 3,
    "src/isdf/core.py": 1,
}

#: Rule LA-4: monotonic ratchet for audited tiny-matrix direct jnp.linalg.{svd,solve,inv,pinv} in src/.
_RULE_LA4_SRC_DIRECT_LA_RATCHET: dict[str, int] = {
    "src/bse/bse_densify.py": 2,
    "src/bse/bse_gmres.py": 2,
    "src/bse/exciton_bands.py": 1,
    "src/centroid/kmeans_isdf.py": 1,
    "src/centroid/sketch_select.py": 1,
    "src/gw/downfold_run.py": 2,
    "src/gw/head_correction.py": 3,
    "src/gw/lr_channels.py": 2,
    "src/gw/photon_direct_head.py": 1,
    "src/mixing/acceleration.py": 1,
    "src/tdagw/propagate.py": 2,
}

_BANNED_SRC_LA_CALLS = frozenset({
    "jnp.linalg.svd",
    "jnp.linalg.solve",
    "jnp.linalg.inv",
    "jnp.linalg.pinv",
    "jax.scipy.linalg.lu_solve",
    "jax.scipy.linalg.cho_solve",
})

_OUTER_CONST_FNS = frozenset({
    "jnp.arange",
    "jnp.zeros",
    "jnp.ones",
    "jnp.linspace",
})


_AST_CACHE: dict[Path, list[tuple[str, str, ast.AST]]] = {}


def _parsed_repo_sources(root: Path = ROOT) -> list[tuple[str, str, ast.AST]]:
    """Parse tracked Python sources once per root (5x faster under release_check.sh)."""
    cached = _AST_CACHE.get(root)
    if cached is not None:
        return cached
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files"],
        text=True,
    ).splitlines()
    parsed: list[tuple[str, str, ast.AST]] = []
    for rel in sorted(out):
        if (
            rel.endswith(".py")
            and (rel.startswith("src/") or (rel.startswith("services/") and "/src/" in rel))
            and (root / rel).is_file()
        ):
            src = (root / rel).read_text()
            parsed.append((rel, src, ast.parse(src, filename=rel)))
    _AST_CACHE[root] = parsed
    return parsed


def _bool_kw(call: ast.Call, name: str, default: bool | None = None) -> bool | None:
    for kw in call.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
            return kw.value.value
    return default


def _is_size1_eye_expr(node: ast.AST) -> bool:
    """True for ``jnp.eye(...)[None]`` or ``jnp.eye(...)[None, :, :]`` literals."""
    if not isinstance(node, ast.Subscript):
        return False
    if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "jnp.eye":
        sl = node.slice
        if isinstance(sl, ast.Constant) and sl.value is None:
            return True
        if isinstance(sl, ast.Tuple) and sl.elts and isinstance(sl.elts[0], ast.Constant) and sl.elts[0].value is None:
            return True
    return False


def scan_raw_left_triangular_solve(source: str, relpath: str, tree: ast.AST | None = None) -> list[tuple[int, str]]:
    """Rule LA-1A: raw ``triangular_solve`` with ``left_side=True, lower=True``."""
    if relpath in _RAW_LEFT_TRI_SOLVE_ALLOWLIST:
        return []
    tree = ast.parse(source, filename=relpath) if tree is None else tree
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "triangular_solve":
            left_side = _bool_kw(n, "left_side", default=False)
            lower = _bool_kw(n, "lower", default=False)
            if left_side is True and lower is True:
                hits.append((n.lineno, ast.unparse(n)[:100]))
    return hits


def scan_unbroadcast_eye_tri_solve(source: str, relpath: str, tree: ast.AST | None = None) -> list[tuple[int, str]]:
    """Rule LA-1B: size-1 ``jnp.eye(...)[None]`` variable or literal passed to triangular solve."""
    tree = ast.parse(source, filename=relpath) if tree is None else tree
    hits: list[tuple[int, str]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        size1_names: set[str] = set()
        for stmt in ast.walk(fn):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                if _is_size1_eye_expr(stmt.value):
                    size1_names.add(stmt.targets[0].id)
        for n in ast.walk(fn):
            if not isinstance(n, ast.Call):
                continue
            cname = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")
            if cname not in ("triangular_solve", "tri_solve_local"):
                continue
            if len(n.args) >= 2:
                rhs = n.args[1]
                if _is_size1_eye_expr(rhs) or (isinstance(rhs, ast.Name) and rhs.id in size1_names):
                    hits.append((n.lineno, f"{cname} RHS '{ast.unparse(rhs)}' is size-1 jnp.eye(...)[None]; broadcast to batch shape"))
    return hits


def scan_cuda_lhs_jit_missing_out_shardings(source: str, relpath: str, tree: ast.AST | None = None) -> list[int]:
    """Rule LA-2: ``cuda_lhs_jit(...)`` calls without explicit ``out_shardings=``."""
    tree = ast.parse(source, filename=relpath) if tree is None else tree
    lines: list[int] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            fn = ast.unparse(n.func)
            if fn.endswith("cuda_lhs_jit") and not any(kw.arg == "out_shardings" for kw in n.keywords):
                lines.append(n.lineno)
    return sorted(lines)


def scan_lru_cache_outer_device_arrays(source: str, relpath: str, tree: ast.AST | None = None) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Rule LA-3: ``jnp.eye`` (zero tolerance) and ``jnp.{arange,zeros,ones,linspace}`` outside nested defs in ``@lru_cache`` factories."""
    tree = ast.parse(source, filename=relpath) if tree is None else tree
    eye_hits: list[tuple[int, str]] = []
    other_hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.FunctionDef):
            continue
        is_cached = any(
            ("lru_cache" in ast.unparse(d)) or ("_rsvd_kernel_cache" in ast.unparse(d))
            for d in n.decorator_list
        )
        if not is_cached:
            continue
        if not any(isinstance(s, ast.FunctionDef) for s in n.body):
            continue
        for stmt in n.body:
            if isinstance(stmt, ast.FunctionDef):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    fn = ast.unparse(sub.func)
                    if fn == "jnp.eye":
                        eye_hits.append((sub.lineno, f"{n.name}: {fn}"))
                    elif fn in _OUTER_CONST_FNS:
                        other_hits.append((sub.lineno, f"{n.name}: {fn}"))
    return eye_hits, other_hits


def scan_src_direct_dense_la(source: str, relpath: str, tree: ast.AST | None = None) -> list[tuple[int, str]]:
    """Rule LA-4: direct ``jnp.linalg.{svd,solve,inv,pinv}`` / ``jax.scipy.linalg.{lu_solve,cho_solve}`` in ``src/``."""
    if not relpath.startswith("src/"):
        return []
    tree = ast.parse(source, filename=relpath) if tree is None else tree
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            fn = ast.unparse(n.func)
            if fn in _BANNED_SRC_LA_CALLS:
                hits.append((n.lineno, fn))
    return hits


def test_rule_la1a_zero_raw_left_triangular_solve():
    """Every left-side lower triangular_solve routes through distrib_la.tri_solve_local (ROCm >2^31B safety)."""
    bad = []
    for rel, src, tree in _parsed_repo_sources():
        for ln, detail in scan_raw_left_triangular_solve(src, rel, tree):
            bad.append(f"{rel}:{ln}: {detail}")
    assert not bad, "use distrib_la.tri_solve_local instead of raw left_side=True lower=True triangular_solve:\n  " + "\n  ".join(bad)


def test_rule_la1b_zero_unbroadcast_eye_tri_solve():
    """Zero size-1 jnp.eye(...)[None] RHS passed to triangular_solve/tri_solve_local (Shardy b>1 safety)."""
    bad = []
    for rel, src, tree in _parsed_repo_sources():
        for ln, detail in scan_unbroadcast_eye_tri_solve(src, rel, tree):
            bad.append(f"{rel}:{ln}: {detail}")
    assert not bad, "Shardy b>1 hazard (broadcast eye to batch shape before triangular solve):\n  " + "\n  ".join(bad)


def test_rule_la2_cuda_lhs_jit_out_shardings_ratchet():
    """Zero new cuda_lhs_jit(...) calls without explicit out_shardings= (prevents silent replication)."""
    bad = []
    for rel, src, tree in _parsed_repo_sources():
        lines = scan_cuda_lhs_jit_missing_out_shardings(src, rel, tree)
        cap = _RULE_LA2_CUDA_LHS_RATCHET.get(rel, 0)
        if len(lines) > cap:
            bad.append(f"{rel}: {len(lines)} > ratchet {cap} at lines {lines}")
    assert not bad, "new cuda_lhs_jit without explicit out_shardings=:\n  " + "\n  ".join(bad)


def test_rule_la3_zero_pinned_eye_and_ratchet_lru_outer_arrays():
    """Zero jnp.eye and zero new jnp.{arange,zeros,ones,linspace} allocated outside traced defs in @lru_cache factories."""
    bad_eye = []
    bad_other = []
    for rel, src, tree in _parsed_repo_sources():
        eyes, others = scan_lru_cache_outer_device_arrays(src, rel, tree)
        for ln, detail in eyes:
            bad_eye.append(f"{rel}:{ln}: {detail}")
        cap = _RULE_LA3_LRU_OUTER_ARRAY_RATCHET.get(rel, 0)
        if len(others) > cap:
            bad_other.append(f"{rel}: {len(others)} > ratchet {cap} ({others})")
    assert not bad_eye, "pinned jnp.eye outside traced function in @lru_cache factory:\n  " + "\n  ".join(bad_eye)
    assert not bad_other, "new pinned jnp.{arange,zeros,ones,linspace} outside traced function in @lru_cache factory:\n  " + "\n  ".join(bad_other)


def test_rule_la4_src_direct_dense_la_ratchet():
    """Zero new direct jnp.linalg.{svd,solve,inv,pinv} or jax.scipy.linalg.{lu_solve,cho_solve} in src/."""
    bad = []
    for rel, src, tree in _parsed_repo_sources():
        hits = scan_src_direct_dense_la(src, rel, tree)
        cap = _RULE_LA4_SRC_DIRECT_LA_RATCHET.get(rel, 0)
        if len(hits) > cap:
            bad.append(f"{rel}: {len(hits)} > ratchet {cap} ({hits})")
    assert not bad, "new direct dense LA call in src/ (route through distrib_la):\n  " + "\n  ".join(bad)


def test_self_synthetic_violations_caught():
    """Self-test: prove Rules LA-1..LA-4 catch synthetic Shardy and Dense-LA regressions."""
    assert scan_raw_left_triangular_solve(
        "def f(l, b):\n    return jax.lax.linalg.triangular_solve(l, b, left_side=True, lower=True)\n",
        "src/gw/foo.py",
    )
    assert not scan_raw_left_triangular_solve(
        "def f(l, b):\n    return jax.lax.linalg.triangular_solve(l, b, left_side=True, lower=True)\n",
        "services/distrib_la/src/distrib_la/local_lu.py",
    )
    assert scan_unbroadcast_eye_tri_solve(
        "def f(l):\n    eye_ell = jnp.eye(8)[None]\n    return tri_solve_local(l, eye_ell, transpose=True)\n",
        "services/distrib_la/src/distrib_la/foo.py",
    )
    assert not scan_unbroadcast_eye_tri_solve(
        "def f(l):\n    eye_b = jnp.broadcast_to(jnp.eye(8)[None], l.shape)\n    return tri_solve_local(l, eye_b, transpose=True)\n",
        "services/distrib_la/src/distrib_la/foo.py",
    )
    assert scan_cuda_lhs_jit_missing_out_shardings(
        "@distrib_la.cuda_lhs_jit(mesh)\ndef f(x): return x\n",
        "src/gw/foo.py",
    )
    eyes, others = scan_lru_cache_outer_device_arrays(
        "@lru_cache(maxsize=8)\ndef make(n):\n    e = jnp.eye(n)\n    idx = jnp.arange(n)\n    def run(x): return x\n    return run\n",
        "src/gw/foo.py",
    )
    assert len(eyes) == 1 and len(others) == 1
    assert scan_src_direct_dense_la("def f(a, b): return jnp.linalg.solve(a, b)\n", "src/gw/foo.py")


def _main():
    n_run, failures = 0, []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        n_run += 1
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            msg = (str(exc).splitlines() or [""])[0]
            failures.append("FAIL %s -- %s: %s" % (name, type(exc).__name__, msg))
            print(failures[-1])
        else:
            print("ok   %s" % name)
    print("\n%d/%d passed, %d failed" % (n_run - len(failures), n_run, len(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
