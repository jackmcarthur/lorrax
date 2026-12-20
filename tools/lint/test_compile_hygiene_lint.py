"""AST lint gate: XLA compile-time & HLO-bloat hygiene invariants (Waves 0-19.6).

Guards every concrete XLA compile-time and HLO-bloat regression fixed across Waves 0-19.6:

1. **No ``jax.jit(...)`` inside a runtime ``for``/``while`` loop body**:
   catches accidental per-iteration re-tracing and recompilation (including
   ``@jax.jit`` / ``@partial(jax.jit, ...)`` decorators inside loops), while
   cleanly permitting deferred factory callbacks passed to cache helpers
   (``_cached_jit``, ``_synthesis_program``) and the 3 audited one-time setup
   loops in ``_SANCTIONED_SETUP_JIT_LOOPS``.
2. **No banned dynamic range/count/room names in ``static_argnames`` or ``static_argnums``**:
   forbids specializing XLA executables on ``ri_bands``, ``band_lo``, ``band_hi``,
   ``n_live``, ``m_logical``, ``m_count``, or live-room names (``room``,
   ``room_bytes``, ``live_room``, ``free_bytes``, ``budget_bytes``,
   ``avail_bytes``, ``avail_room``) — forces traced ``int32`` scalars, masks,
   or power-of-2 bucketed caps (1 compile instead of N).
3. **No unrolled Python bracket loops in sigma tau/sector kernels**:
   forbids Python-unrolled ``for ... in range(n_br)`` / ``range(n_brackets)`` or
   ``zip(bracket_masks, ...)`` / ``zip(*bracketed)`` inside
   ``src/gw/ppm_tau_kernel.py``, ``src/gw/mpa/sigma.py``, and
   ``src/gw/mpa/sector_sigma.py`` (excluding only the two tiny post-kernel
   cumulative sum reducers), and asserts all three files keep ``lax.fori_loop``.
4. **No multi-axis ``jnp.arange``-tuple fancy indexing (>= 4 non-slice indices)**:
   blocks Wave 19.6's 3.08 GB 5D ``start_indices`` gather-tensor bug across all
   ``src/`` and ``services/*/src/`` modules (ratcheting only the 2 pre-existing
   legacy sites in ``src/ffi/fft.py`` and ``src/gw/qsgw_utils.py``; forcing
   separable 1D ``jnp.take`` / ``jax.lax.gather`` everywhere else).
5. **No raw ``jnp.einsum`` with > 4 array operands**:
   prevents exponential contraction-path search and bloated fused HLO graphs.

6. **No immediately-invoked un-jitted ``shard_map(...)(...)`` (Wave 27C R2)**:
   prevents per-invocation tracing/recompilation of eager ``shard_map``.
7. **R82 + ``HloEvaluator`` outer-schedule barrier seal (Wave 27F)**:
   forbids scanning raw unbarriered constant ``jnp.arange(...)`` /
   ``jnp.asarray(...)`` schedules in ``lax.scan`` when the loop body contains
   an inner ``optimization_barrier`` (and forbids bare
   ``optimization_barrier(idx)`` on a ``fori_loop``/``scan`` loop index inside
   ``cuda_lhs_jit`` scopes), preventing XLA GPU ``HloEvaluator UNIMPLEMENTED``
   crashes while keeping R82 carry+index ordering intact.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_compile_hygiene_lint.py``) and under ``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Dynamic per-bracket / per-step range, count, and live-room names banned from static specialization.
BANNED_STATIC_ARG_NAMES = frozenset({
    "ri_bands",
    "band_lo",
    "band_hi",
    "n_live",
    "m_logical",
    "m_count",
    "room",
    "room_bytes",
    "live_room",
    "free_bytes",
    "budget_bytes",
    "avail_bytes",
    "avail_room",
})

#: Audited one-time setup/warmup loops permitted to construct ``jax.jit`` executables.
_SANCTIONED_SETUP_JIT_LOOPS = frozenset({
    ("services/distrib_la/src/distrib_la/_collectives.py", "warm_mesh_cliques"),
    ("src/common/collectives.py", "warm_mesh_cliques"),
    ("src/gw/mixed_basis_pair_convolution.py", "_build_expand"),
})

#: Wave 19.5 Lane A compacted sigma kernel modules (must use ``lax.fori_loop``).
_SIGMA_BRACKET_KERNEL_FILES = (
    "src/gw/ppm_tau_kernel.py",
    "src/gw/mpa/sigma_synthesis_tau.py",
    "src/gw/mpa/sector_sigma.py",
)

#: Post-kernel cumulative prefix-sum reducers over finished bracket outputs (not tau kernels).
_ALLOWED_POST_KERNEL_BRACKET_REDUCERS = frozenset({
    ("src/gw/mpa/sigma_synthesis_tau.py", "_band_count_reduce"),
    ("src/gw/mpa/sigma_synthesis_tau.py", "_build_on_shell_reduce"),
})

#: Upper-bound ratchet for legacy >=4-axis ``jnp.arange``-tuple fancy indexing sites.
#: Every other module (including ``src/centroid/refine_objective.py``) is held at 0.
_LEGACY_MULTIAXIS_ARANGE_RATCHET: dict[str, int] = {
    "src/ffi/fft.py": 1,
    "src/gw/qsgw_utils.py": 1,
}

#: Exact bidirectional ratchet (actual == budget) for legacy immediately-invoked
#: ``shard_map(...)(...)`` sites outside ``@jax.jit`` / ``@cuda_lhs_jit`` (mostly
#: traced helpers called inside outer JITs).  Every unlisted module is held strictly
#: at ZERO; stale entries fail the test so cleanups lock in immediately.
_LEGACY_UNJITTED_SHARD_MAP_RATCHET: dict[str, int] = {
    "src/bandstructure/fh_interp.py": 4,
    "src/common/collectives.py": 1,
    "src/gw/ppm_tau_kernel.py": 1,
    "src/gw/subtile_stream.py": 4,
    "src/gw/tangential_gates.py": 1,
    "src/gw/tangential_pencil.py": 1,
}

#: Monotonic upper-bound ratchet for pre-existing non-``cuda_lhs_jit`` chunk-tiling
#: ``lax.scan(..., jnp.arange(...))`` loops with an inner ``optimization_barrier``.
#: Every ``cuda_lhs_jit`` scope (plus ``_panel_matmul.py`` and ``src/gw/mpa/sigma*.py``)
#: and every other module in ``src/`` & ``services/*/src/`` is held strictly at ZERO.
_LEGACY_UNBARRIERED_SCAN_SCHEDULE_RATCHET: dict[str, int] = {
    "services/symmetry_maps/src/symmetry_maps/maps.py": 1,
    "src/common/centroid_basis.py": 1,
}

#: Modules whose scan loops run inside ``cuda_lhs_jit`` callers even when the helper
#: function itself is not directly decorated with ``@cuda_lhs_jit``.
_CUDA_LHS_CALLEE_MODULES = frozenset({
    "services/distrib_la/src/distrib_la/_panel_matmul.py",
    "src/gw/mpa/sigma.py",
    "src/gw/mpa/sigma_tangential.py",
    "src/gw/mpa/sigma_synthesis_tau.py",
})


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


def _is_jit_call(node: ast.Call) -> bool:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr == "jit":
        return True
    if isinstance(fn, ast.Name) and fn.id == "jit":
        return True
    if _call_name(node) == "partial" and node.args:
        first = node.args[0]
        return (
            (isinstance(first, ast.Name) and first.id == "jit")
            or (isinstance(first, ast.Attribute) and first.attr == "jit")
        )
    return False


def _is_jit_decorator(dec: ast.expr) -> bool:
    """True for ``@jax.jit``, ``@jit``, ``@jax.jit(...)``, ``@partial(jax.jit, ...)``."""
    if isinstance(dec, ast.Name) and dec.id == "jit":
        return True
    if isinstance(dec, ast.Attribute) and dec.attr == "jit":
        return True
    if isinstance(dec, ast.Call):
        if _is_jit_call(dec):
            return True
        if _call_name(dec) == "partial" and dec.args:
            first = dec.args[0]
            return (
                (isinstance(first, ast.Name) and first.id == "jit")
                or (isinstance(first, ast.Attribute) and first.attr == "jit")
            )
    return False


def _is_cache_factory_call(node: ast.Call) -> bool:
    """True for cache-lookup/registration helpers like ``_cached_jit`` or ``_synthesis_program``."""
    name = (_call_name(node) or "").lower()
    return "cache" in name or name.endswith("_program")


def _extract_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


# ---------------------------------------------------------------------------
# Rule 1: No jax.jit(...) inside runtime for/while loops
# ---------------------------------------------------------------------------

def scan_jit_inside_loops(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, fn_chain, snippet)]`` for ``jax.jit`` inside runtime loops."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    def _collect_loop_callback_usage(loop_node: ast.AST) -> tuple[set[str], set[str]]:
        """Identify local helper defs that are passed to cache factories vs called directly."""
        cache_passed: set[str] = set()
        direct_called: set[str] = set()
        for n in ast.walk(loop_node):
            if not isinstance(n, ast.Call):
                continue
            if _is_cache_factory_call(n):
                for arg in n.args:
                    cache_passed |= _extract_names(arg)
                for kw in n.keywords:
                    cache_passed |= _extract_names(kw.value)
            elif isinstance(n.func, ast.Name):
                direct_called.add(n.func.id)
        return cache_passed, direct_called

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.loop_stack: list[tuple[set[str], set[str]]] = []

        def _in_runtime_loop(self) -> bool:
            return bool(self.fn_stack) and bool(self.loop_stack)

        def _visit_loop(self, node: ast.AST) -> None:
            usage = _collect_loop_callback_usage(node)
            self.loop_stack.append(usage)
            self.generic_visit(node)
            self.loop_stack.pop()

        visit_For = _visit_loop
        visit_AsyncFor = _visit_loop
        visit_While = _visit_loop

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            if self._in_runtime_loop():
                for dec in node.decorator_list:
                    if _is_jit_decorator(dec):
                        chain = ">".join(self.fn_stack + [node.name])
                        hits.append((dec.lineno, chain, lines[dec.lineno - 1].strip()))
                # If this nested helper is ONLY passed as a deferred callback to a
                # cache-factory call (never directly called in the enclosing loop),
                # its body runs only on cache miss, not per iteration.
                cache_passed, direct_called = self.loop_stack[-1]
                if node.name in cache_passed and node.name not in direct_called:
                    return
            self.fn_stack.append(node.name)
            for stmt in node.body:
                self.visit(stmt)
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Call(self, node: ast.Call) -> None:
            if self._in_runtime_loop():
                if _is_jit_call(node):
                    chain = ">".join(self.fn_stack)
                    hits.append((node.lineno, chain, lines[node.lineno - 1].strip()))
                if _is_cache_factory_call(node):
                    # Deferred ``lambda: jax.jit(...)`` inside a cache-factory call
                    # executes only on cache miss.
                    self.visit(node.func)
                    for arg in node.args:
                        if not isinstance(arg, ast.Lambda):
                            self.visit(arg)
                    for kw in node.keywords:
                        if not isinstance(kw.value, ast.Lambda):
                            self.visit(kw.value)
                    return
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_jax_jit_inside_runtime_loops():
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "jit" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, chain, snippet in scan_jit_inside_loops(text, rel):
            if any((rel, fn) in _SANCTIONED_SETUP_JIT_LOOPS for fn in chain.split(">")):
                continue
            violations.append(f"{rel}:{ln} ({chain}): {snippet}")

    assert not violations, (
        "GATE compile-no-jit-in-loop: got jax.jit(...) or @jax.jit inside runtime loop ["
        + " | ".join(violations) + "]; "
        "want zero per-iteration jit creations inside for/while loops; "
        "why constructing a new jit wrapper inside a loop retraces and recompiles on every step; "
        "fix hoist jax.jit(...) outside the loop or construct via a bounded cache factory."
    )


# ---------------------------------------------------------------------------
# Rule 2: No banned dynamic range/count names in static_argnames / static_argnums
# ---------------------------------------------------------------------------

def _const_strings(expr: ast.AST) -> list[str]:
    return [
        n.value for n in ast.walk(expr)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]


def _const_ints(expr: ast.AST) -> list[int]:
    return [
        n.value for n in ast.walk(expr)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, int)
        and not isinstance(n.value, bool)
    ]


def scan_banned_static_args(source: str, relpath: str) -> list[tuple[int, str]]:
    """Flag banned dynamic names in ``static_argnames`` or resolved ``static_argnums``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "static_argnames":
                    bad = sorted(set(_const_strings(kw.value)) & BANNED_STATIC_ARG_NAMES)
                    if bad:
                        hits.append((node.lineno, f"static_argnames={bad}"))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = [a.arg for a in node.args.posonlyargs + node.args.args]
            for dec in node.decorator_list:
                for call in ast.walk(dec):
                    if not isinstance(call, ast.Call):
                        continue
                    for kw in call.keywords:
                        if kw.arg == "static_argnums":
                            bad = sorted({
                                params[idx]
                                for idx in _const_ints(kw.value)
                                if 0 <= idx < len(params) and params[idx] in BANNED_STATIC_ARG_NAMES
                            })
                            if bad:
                                hits.append((node.lineno, f"def {node.name} static_argnums->{bad}"))

    hits.sort(key=lambda item: item[0])
    return hits


def test_no_banned_dynamic_static_argnames_or_argnums():
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "static_argnames" not in text and "static_argnums" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, detail in scan_banned_static_args(text, rel):
            violations.append(f"{rel}:{ln}: {detail}")

    assert not violations, (
        "GATE compile-no-dynamic-static-args: got banned dynamic range/count static arg(s) ["
        + " | ".join(violations) + "]; "
        f"want zero {sorted(BANNED_STATIC_ARG_NAMES)} in static_argnames or static_argnums; "
        "why static specialization on per-bracket/per-step bounds triggers N XLA compiles instead of 1; "
        "fix pass traced int32 scalars and boolean masks to a single compiled executable."
    )


# ---------------------------------------------------------------------------
# Rule 3: No unrolled Python bracket loops in sigma tau/sector kernels
# ---------------------------------------------------------------------------

_BRACKET_COUNT_NAMES = frozenset({"n_br", "n_brackets", "n_bracket"})
_BRACKET_SEQ_NAMES = frozenset({"bracket_masks", "bracket_ranges", "bracketed"})


def _is_unrolled_bracket_iter(iter_expr: ast.expr) -> bool:
    """True for ``range(...n_br/n_brackets...)`` or ``zip/enumerate(...bracket_masks/ranges/bracketed...)``."""
    names = _extract_names(iter_expr)
    if isinstance(iter_expr, ast.Call):
        cname = _call_name(iter_expr)
        if cname == "range":
            if names & (_BRACKET_COUNT_NAMES | _BRACKET_SEQ_NAMES | {"brackets"}):
                return True
        if cname in ("zip", "enumerate") and (names & _BRACKET_SEQ_NAMES):
            return True
    if names & _BRACKET_SEQ_NAMES:
        return True
    return False


def scan_unrolled_bracket_loops(source: str, relpath: str) -> tuple[list[tuple[int, str, str]], bool]:
    """Return ``(violations, has_fori_loop)`` for a sigma bracket kernel module."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []
    has_fori_loop = False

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
            nonlocal has_fori_loop
            if _call_name(node) == "fori_loop":
                has_fori_loop = True
            self.generic_visit(node)

        def visit_For(self, node: ast.For) -> None:
            if _is_unrolled_bracket_iter(node.iter):
                chain = ">".join(self.fn_stack) or "<module>"
                hits.append((node.lineno, chain, lines[node.lineno - 1].strip()))
            self.generic_visit(node)

        def visit_comprehension(self, node: ast.comprehension) -> None:
            if _is_unrolled_bracket_iter(node.iter):
                ln = getattr(node.iter, "lineno", 0)
                chain = ">".join(self.fn_stack) or "<module>"
                snippet = lines[ln - 1].strip() if 0 < ln <= len(lines) else ast.unparse(node.iter)
                hits.append((ln, chain, snippet))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits, has_fori_loop


def test_no_unrolled_bracket_loops_in_sigma_kernels():
    violations: list[str] = []
    for rel in _SIGMA_BRACKET_KERNEL_FILES:
        path = ROOT / rel
        assert path.is_file(), f"missing expected sigma kernel file: {rel}"
        hits, has_fori = scan_unrolled_bracket_loops(path.read_text(encoding="utf-8"), rel)
        if not has_fori:
            violations.append(f"{rel}: missing compacted jax.lax.fori_loop")
        for ln, chain, snippet in hits:
            if any((rel, fn) in _ALLOWED_POST_KERNEL_BRACKET_REDUCERS for fn in chain.split(">")):
                continue
            violations.append(f"{rel}:{ln} ({chain}): {snippet}")

    assert not violations, (
        "GATE compile-no-unrolled-bracket-loop: got Python-unrolled bracket loop(s) ["
        + " | ".join(violations) + "]; "
        "want compacted jax.lax.fori_loop(0, n_live, ...) in ppm_tau_kernel, mpa/sigma, mpa/sector_sigma; "
        "why unrolling brackets in Python multiplies HLO size, compile time, and spatial HBM by n_brackets; "
        "fix pack live brackets into dense arrays and iterate with jax.lax.fori_loop."
    )


# ---------------------------------------------------------------------------
# Rule 4: No multi-axis jnp.arange-tuple fancy indexing (>= 4 non-slice axes)
# ---------------------------------------------------------------------------

def _expr_has_jnp_arange(expr: ast.AST) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "arange":
                val = node.func.value
                if isinstance(val, ast.Name) and val.id == "jnp":
                    return True
                if isinstance(val, ast.Attribute) and val.attr in ("numpy", "jnp"):
                    return True
    return False


def _collect_local_arange_vars(fn: ast.FunctionDef | ast.AsyncFunctionDef, inherited: set[str]) -> set[str]:
    """Fixed-point set of variables derived from ``jnp.arange(...)`` within ``fn``."""
    assigns: list[tuple[list[str], ast.expr]] = []

    def _gather(node: ast.AST) -> None:
        if node is not fn and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if targets:
                assigns.append((targets, node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assigns.append(([node.target.id], node.value))
        for child in ast.iter_child_nodes(node):
            _gather(child)

    _gather(fn)
    derived = set(inherited)
    changed = True
    while changed:
        changed = False
        for targets, value in assigns:
            if _expr_has_jnp_arange(value) or bool(_extract_names(value) & derived):
                for name in targets:
                    if name not in derived:
                        derived.add(name)
                        changed = True
    return derived


def scan_multiaxis_arange_indexing(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Flag ``arr[i0, i1, i2, i3, ...]`` with >= 4 non-slice indices involving ``jnp.arange``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.arange_stack: list[set[str]] = [set()]

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            derived = _collect_local_arange_vars(node, self.arange_stack[-1])
            self.fn_stack.append(node.name)
            self.arange_stack.append(derived)
            self.generic_visit(node)
            self.arange_stack.pop()
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Subscript(self, node: ast.Subscript) -> None:
            if isinstance(node.slice, ast.Tuple):
                if not (isinstance(node.value, ast.Attribute) and node.value.attr in ("r_", "c_")):
                    non_slice = [e for e in node.slice.elts if not isinstance(e, ast.Slice)]
                    if len(non_slice) >= 4:
                        arange_vars = self.arange_stack[-1]
                        if any(
                            _expr_has_jnp_arange(e) or bool(_extract_names(e) & arange_vars)
                            for e in non_slice
                        ):
                            chain = ">".join(self.fn_stack) or "<module>"
                            hits.append((node.lineno, chain, lines[node.lineno - 1].strip()))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_multiaxis_arange_fancy_indexing():
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "arange" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_multiaxis_arange_indexing(text, rel)
        budget = _LEGACY_MULTIAXIS_ARANGE_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({ch}): {s}" for ln, ch, s in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE compile-no-multiaxis-arange-index: got multi-axis (>=4 non-slice) jnp.arange "
        "fancy indexing [" + " | ".join(violations) + "]; "
        "want zero new multi-axis arange-tuple gather sites; "
        "why broadcasted 4D/5D arange fancy indexing materializes multi-GB XLA gather start_indices "
        "tensors and defeats remat (Wave 19.6: 3.08 GB -> 114 KB); "
        "fix replace with separable 1D jnp.take(..., axis=...) or jax.lax.gather."
    )


# ---------------------------------------------------------------------------
# Rule 5: No raw jnp.einsum with > 4 operands
# ---------------------------------------------------------------------------

def scan_high_arity_einsum(
    source: str,
    relpath: str,
    *,
    max_operands: int = 4,
) -> list[tuple[int, str]]:
    """Flag ``jnp.einsum`` / ``jax.numpy.einsum`` calls with more than ``max_operands`` array args."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    jnp_einsum_imported = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "jax.numpy"
        and any(a.name == "einsum" for a in n.names)
        for n in ast.walk(tree)
    )

    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_jnp_einsum = (
            (isinstance(fn, ast.Attribute) and fn.attr == "einsum"
             and ((isinstance(fn.value, ast.Name) and fn.value.id == "jnp")
                  or (isinstance(fn.value, ast.Attribute) and fn.value.attr in ("numpy", "jnp"))))
            or (jnp_einsum_imported and isinstance(fn, ast.Name) and fn.id == "einsum")
        )
        if not is_jnp_einsum or not node.args:
            continue
        # Subscript-string form: jnp.einsum("ij,jk->ik", A, B) -> len(args) - 1 operands.
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            n_ops = len(node.args) - 1
        else:
            # Interleaved form: jnp.einsum(A, [0, 1], B, [1, 2], ...) -> floor(len / 2) operands.
            n_ops = len(node.args) // 2
        if n_ops > max_operands:
            hits.append((node.lineno, f"{n_ops} operands: {lines[node.lineno - 1].strip()}"))

    hits.sort(key=lambda item: item[0])
    return hits


def test_no_high_arity_jnp_einsum():
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "einsum" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, detail in scan_high_arity_einsum(text, rel):
            violations.append(f"{rel}:{ln}: {detail}")

    assert not violations, (
        "GATE compile-no-high-arity-einsum: got jnp.einsum with > 4 operands ["
        + " | ".join(violations) + "]; "
        "want <= 4 array operands per jnp.einsum call; "
        "why high-arity einsum triggers exponential contraction-path search and huge fused XLA HLO; "
        "fix factor into pairwise jnp.einsum or jax.lax.dot_general contractions."
    )


# ---------------------------------------------------------------------------
# Rule 6 (Wave 27C R2): No immediately-invoked un-jitted shard_map(...)
# ---------------------------------------------------------------------------

_SHARD_MAP_NAMES = frozenset({
    "shard_map",
    "jax.shard_map",
    "_shard_map_fn",
    "jax.experimental.shard_map.shard_map",
})


def _is_jit_or_cuda_lhs_decorator(dec: ast.expr) -> bool:
    if _is_jit_decorator(dec):
        return True
    u = ast.unparse(dec)
    if "cuda_lhs_jit" in u:
        return True
    # Match local jit aliases such as ``@_mom_jit`` or ``@partial(_mom_jit, ...)``.
    if isinstance(dec, ast.Name) and dec.id.endswith("_jit"):
        return True
    if isinstance(dec, ast.Call):
        fn_u = ast.unparse(dec.func)
        if fn_u.endswith("_jit"):
            return True
        if fn_u in ("partial", "functools.partial") and dec.args:
            a0 = ast.unparse(dec.args[0])
            if a0.endswith("_jit") or "cuda_lhs_jit" in a0:
                return True
    return False


def _iter_scope_stmts(stmts: list[ast.stmt]):
    """Yield statements in the current function/module scope, descending into compound blocks
    (if/for/while/with/try) without descending into nested FunctionDef/ClassDef bodies."""
    for s in stmts:
        yield s
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(s, attr, None)
            if isinstance(sub, list):
                yield from _iter_scope_stmts(sub)
        handlers = getattr(s, "handlers", None)
        if isinstance(handlers, list):
            for h in handlers:
                yield from _iter_scope_stmts(h.body)


def _walk_without_nested_defs(node: ast.AST):
    """Yield AST nodes inside ``node`` excluding nested FunctionDef/ClassDef subtrees."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield child
        yield from _walk_without_nested_defs(child)


def _collect_scope_jitted_helpers(stmts: list[ast.stmt]) -> set[str]:
    """Local function names wrapped by ``jax.jit(f)`` / ``cuda_lhs_jit(f)`` or only called inside jitted siblings."""
    scope_stmts = list(_iter_scope_stmts(stmts))
    local_defs = {
        s.name: s for s in scope_stmts
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not local_defs:
        return set()
    jitted: set[str] = set()
    for name, fn in local_defs.items():
        if any(_is_jit_or_cuda_lhs_decorator(d) for d in fn.decorator_list):
            jitted.add(name)
    # Functions passed directly as first arg to jax.jit(f) / cuda_lhs_jit(f) / _fused_jit(f)
    for s in scope_stmts:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in _walk_without_nested_defs(s):
            if isinstance(sub, ast.Call) and sub.args:
                fn_u = ast.unparse(sub.func)
                if _is_jit_call(sub) or "cuda_lhs_jit" in fn_u or fn_u.endswith("_jit"):
                    a0 = sub.args[0]
                    if isinstance(a0, ast.Name) and a0.id in local_defs:
                        jitted.add(a0.id)
    # Local helpers called ONLY from inside already-jitted siblings (never directly outside jit)
    eager_called: set[str] = set()
    jit_called: set[str] = set()
    for s in scope_stmts:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            target_set = jit_called if s.name in jitted else eager_called
            for sub in ast.walk(s):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local_defs:
                    target_set.add(sub.func.id)
        else:
            for sub in _walk_without_nested_defs(s):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local_defs:
                    eager_called.add(sub.func.id)
    # Fixed-point propagation through jitted helpers
    changed = True
    while changed:
        changed = False
        for name in list(local_defs):
            if name not in jitted and name in jit_called and name not in eager_called:
                jitted.add(name)
                changed = True
                for sub in ast.walk(local_defs[name]):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local_defs:
                        jit_called.add(sub.func.id)
    return jitted


def scan_unjitted_shard_map_calls(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Flag immediately-invoked ``shard_map(...)(...)`` outside ``@jax.jit`` / ``@cuda_lhs_jit``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.jit_depth = 0
            self.scope_jitted_stack: list[set[str]] = [_collect_scope_jitted_helpers(tree.body)]

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            is_j = (
                any(_is_jit_or_cuda_lhs_decorator(d) for d in node.decorator_list)
                or node.name in self.scope_jitted_stack[-1]
            )
            self.fn_stack.append(node.name)
            self.scope_jitted_stack.append(_collect_scope_jitted_helpers(node.body))
            if is_j:
                self.jit_depth += 1
            for stmt in node.body:
                self.visit(stmt)
            if is_j:
                self.jit_depth -= 1
            self.scope_jitted_stack.pop()
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Call(self, node: ast.Call) -> None:
            fn_u = ast.unparse(node.func)
            if _is_jit_call(node) or fn_u.endswith("cuda_lhs_jit"):
                self.jit_depth += 1
                for arg in node.args:
                    self.visit(arg)
                for kw in node.keywords:
                    self.visit(kw.value)
                self.jit_depth -= 1
                return
            if self.jit_depth == 0 and isinstance(node.func, ast.Call):
                inner_u = ast.unparse(node.func.func)
                if inner_u in _SHARD_MAP_NAMES:
                    chain = ">".join(self.fn_stack) or "<module>"
                    hits.append((node.lineno, chain, lines[node.lineno - 1].strip()))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_immediately_invoked_unjitted_shard_map():
    """Zero new immediately-invoked un-jitted shard_map(...)(...) calls outside @jit."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "shard_map" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_unjitted_shard_map_calls(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _LEGACY_UNJITTED_SHARD_MAP_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({ch}): {s}" for ln, ch, s in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE compile-no-unjitted-shard-map: got immediately-invoked un-jitted shard_map(...)(...) ["
        + " | ".join(violations) + "]; "
        "want every shard_map wrapped in @jax.jit / @cuda_lhs_jit or cached jax.jit(shard_map(...)); "
        "why eager shard_map(...)(...) re-traces and recompiles on every invocation; "
        "fix wrap shard_map in a cached jax.jit program or enclose inside @jax.jit."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_LEGACY_UNJITTED_SHARD_MAP_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE compile-no-unjitted-shard-map (exact ratchet): stale "
        "_LEGACY_UNJITTED_SHARD_MAP_RATCHET entries have slack ["
        + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


# ---------------------------------------------------------------------------
# Rule 7 (Wave 27F): R82 + HloEvaluator outer-schedule barrier seal
# ---------------------------------------------------------------------------

def _is_opt_barrier_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return _call_name(node) == "optimization_barrier"


def _has_opt_barrier(node: ast.AST) -> bool:
    return any(_is_opt_barrier_call(sub) for sub in ast.walk(node))


def _is_raw_jnp_schedule_ctor(node: ast.Call) -> bool:
    """True for ``jnp.arange(...)``, ``jnp.asarray(...)``, ``jax.numpy.arange/asarray(...)``."""
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr in ("arange", "asarray"):
        val = fn.value
        if isinstance(val, ast.Name) and val.id == "jnp":
            return True
        if isinstance(val, ast.Attribute) and val.attr in ("numpy", "jnp"):
            return True
    return False


def _expr_has_unbarriered_schedule(expr: ast.AST, unbarriered_vars: set[str]) -> bool:
    """True if ``expr`` contains a raw ``jnp.arange`` / ``jnp.asarray`` not inside ``optimization_barrier``."""
    if _is_opt_barrier_call(expr):
        return False
    if isinstance(expr, ast.Call):
        if _is_raw_jnp_schedule_ctor(expr):
            return True
        return any(
            _expr_has_unbarriered_schedule(a, unbarriered_vars) for a in expr.args
        ) or any(
            _expr_has_unbarriered_schedule(kw.value, unbarriered_vars) for kw in expr.keywords
        )
    if isinstance(expr, ast.Name):
        return expr.id in unbarriered_vars
    for child in ast.iter_child_nodes(expr):
        if _expr_has_unbarriered_schedule(child, unbarriered_vars):
            return True
    return False


def _is_cuda_lhs_decorator(dec: ast.expr, cuda_aliases: set[str]) -> bool:
    u = ast.unparse(dec)
    if "cuda_lhs_jit" in u:
        return True
    if isinstance(dec, ast.Name) and dec.id in cuda_aliases:
        return True
    if isinstance(dec, ast.Call):
        fn_u = ast.unparse(dec.func)
        if fn_u in cuda_aliases:
            return True
        if fn_u in ("partial", "functools.partial") and dec.args:
            a0 = ast.unparse(dec.args[0])
            if "cuda_lhs_jit" in a0 or a0 in cuda_aliases:
                return True
    return False


def _collect_cuda_lhs_scope_info(
    stmts: list[ast.stmt],
    inherited_aliases: set[str],
) -> tuple[set[str], set[str]]:
    """Return ``(cuda_jit_aliases, cuda_jitted_fn_names)`` for a scope."""
    aliases = set(inherited_aliases)
    scope_stmts = list(_iter_scope_stmts(stmts))
    local_defs = {
        s.name: s for s in scope_stmts
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    # Find aliases such as ``_jit = partial(cuda_lhs_jit, mesh_xy) if ... else jax.jit``.
    for s in scope_stmts:
        if isinstance(s, ast.Assign) and "cuda_lhs_jit" in ast.unparse(s.value):
            for t in s.targets:
                if isinstance(t, ast.Name):
                    aliases.add(t.id)

    cuda_fns: set[str] = set()
    for name, fn in local_defs.items():
        if any(_is_cuda_lhs_decorator(d, aliases) for d in fn.decorator_list):
            cuda_fns.add(name)

    # Functions wrapped directly as ``cuda_lhs_jit(mesh, fn)`` or ``_jit(fn)``.
    for s in scope_stmts:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in _walk_without_nested_defs(s):
            if isinstance(sub, ast.Call):
                fn_u = ast.unparse(sub.func)
                if "cuda_lhs_jit" in fn_u or fn_u in aliases:
                    for arg in sub.args:
                        if isinstance(arg, ast.Name) and arg.id in local_defs:
                            cuda_fns.add(arg.id)
                    for kw in sub.keywords:
                        if isinstance(kw.value, ast.Name) and kw.value.id in local_defs:
                            cuda_fns.add(kw.value.id)

    return aliases, cuda_fns


def _resolve_loop_body_node(
    f_arg: ast.expr | None,
    local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> ast.AST | None:
    if f_arg is None:
        return None
    if isinstance(f_arg, ast.Lambda):
        return f_arg
    if isinstance(f_arg, ast.Name):
        return local_defs.get(f_arg.id)
    if isinstance(f_arg, ast.Call) and _call_name(f_arg) == "partial" and f_arg.args:
        return _resolve_loop_body_node(f_arg.args[0], local_defs)
    return None


def _has_bare_loop_index_barrier(body_node: ast.AST, idx_param_pos: int) -> int | None:
    """Return line number if ``body_node`` calls ``optimization_barrier(idx)`` on its bare loop index."""
    if not isinstance(body_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    params = [a.arg for a in body_node.args.posonlyargs + body_node.args.args]
    if idx_param_pos >= len(params):
        return None
    idx_name = params[idx_param_pos]
    for sub in ast.walk(body_node):
        if _is_opt_barrier_call(sub) and len(sub.args) == 1 and not sub.keywords:
            a0 = sub.args[0]
            if isinstance(a0, ast.Name) and a0.id == idx_name:
                return sub.lineno
    return None


def scan_unbarriered_scan_schedules(
    source: str,
    relpath: str,
) -> list[tuple[int, str, bool, str]]:
    """Return ``[(lineno, kind, in_cuda_lhs, snippet)]`` for R82/HloEvaluator barrier hazards.

    Flags:
    1. ``lax.scan(body, init, xs, ...)`` where ``body`` contains an inner
       ``optimization_barrier`` and ``xs`` contains an unbarriered
       ``jnp.arange(...)`` / ``jnp.asarray(...)`` schedule (inline, in a tuple,
       or via an unbarriered local variable).
    2. Inside ``cuda_lhs_jit`` scopes, ``lax.fori_loop`` / ``lax.scan`` bodies
       wrapping their bare integer loop index in ``optimization_barrier(idx)``
       (without coupling the loop carry).
    """
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, bool, str]] = []
    module_is_cuda_callee = relpath in _CUDA_LHS_CALLEE_MODULES

    def _scan_block(
        stmts: list[ast.stmt],
        outer_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        outer_unbar: set[str],
        in_cuda_lhs: bool,
        inherited_aliases: set[str],
    ) -> None:
        aliases, cuda_fns = _collect_cuda_lhs_scope_info(stmts, inherited_aliases)
        local_defs = dict(outer_defs)
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_defs[s.name] = s

        unbar = set(outer_unbar)
        barriered_sched: set[str] = set()

        def _walk_stmts(block: list[ast.stmt], cur_cuda: bool) -> None:
            for s in block:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    child_cuda = cur_cuda or (s.name in cuda_fns)
                    # Shadow parameters in nested function.
                    child_unbar = set(unbar)
                    for arg in s.args.posonlyargs + s.args.args + s.args.kwonlyargs:
                        child_unbar.discard(arg.arg)
                    _scan_block(s.body, local_defs, child_unbar, child_cuda, aliases)
                    continue
                if isinstance(s, ast.ClassDef):
                    _scan_block(s.body, local_defs, set(), False, aliases)
                    continue

                if isinstance(s, ast.Assign):
                    targets = [t.id for t in s.targets if isinstance(t, ast.Name)]
                    if _is_opt_barrier_call(s.value):
                        has_ctor = any(
                            isinstance(n, ast.Call) and _is_raw_jnp_schedule_ctor(n)
                            for n in ast.walk(s.value)
                        )
                        for nm in targets:
                            unbar.discard(nm)
                            if has_ctor:
                                barriered_sched.add(nm)
                            else:
                                barriered_sched.discard(nm)
                    elif _expr_has_unbarriered_schedule(s.value, unbar):
                        for nm in targets:
                            unbar.add(nm)
                            barriered_sched.discard(nm)
                    else:
                        for nm in targets:
                            unbar.discard(nm)
                            barriered_sched.discard(nm)
                elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None:
                    nm = s.target.id
                    if _is_opt_barrier_call(s.value):
                        unbar.discard(nm)
                        if any(
                            isinstance(n, ast.Call) and _is_raw_jnp_schedule_ctor(n)
                            for n in ast.walk(s.value)
                        ):
                            barriered_sched.add(nm)
                        else:
                            barriered_sched.discard(nm)
                    elif _expr_has_unbarriered_schedule(s.value, unbar):
                        unbar.add(nm)
                        barriered_sched.discard(nm)
                    else:
                        unbar.discard(nm)
                        barriered_sched.discard(nm)

                # Inspect lax.scan / lax.fori_loop calls in this statement (excluding nested defs).
                for node in [s, *_walk_without_nested_defs(s)]:
                    if not isinstance(node, ast.Call):
                        continue
                    fn_u = ast.unparse(node.func)
                    if fn_u in ("lax.scan", "jax.lax.scan", "scan"):
                        f_arg = node.args[0] if len(node.args) >= 1 else None
                        xs = (
                            node.args[2]
                            if len(node.args) >= 3
                            else next((kw.value for kw in node.keywords if kw.arg == "xs"), None)
                        )
                        body_node = _resolve_loop_body_node(f_arg, local_defs)
                        if body_node is not None and _has_opt_barrier(body_node):
                            xs_is_unbar = xs is not None and _expr_has_unbarriered_schedule(xs, unbar)
                            if xs_is_unbar:
                                hits.append((
                                    node.lineno,
                                    "unbarriered-scan-schedule",
                                    cur_cuda,
                                    lines[node.lineno - 1].strip(),
                                ))
                            xs_is_const_sched = xs_is_unbar or (
                                xs is not None
                                and isinstance(xs, ast.Name)
                                and xs.id in barriered_sched
                            )
                            if cur_cuda and xs_is_const_sched:
                                bare_ln = _has_bare_loop_index_barrier(body_node, 1)
                                if bare_ln is not None:
                                    hits.append((
                                        bare_ln,
                                        "bare-scan-index-opt-barrier",
                                        True,
                                        lines[bare_ln - 1].strip(),
                                    ))
                    elif cur_cuda and fn_u in ("lax.fori_loop", "jax.lax.fori_loop", "fori_loop"):
                        f_arg = node.args[2] if len(node.args) >= 3 else next(
                            (kw.value for kw in node.keywords if kw.arg == "body_fun"), None
                        )
                        body_node = _resolve_loop_body_node(f_arg, local_defs)
                        if body_node is not None:
                            bare_ln = _has_bare_loop_index_barrier(body_node, 0)
                            if bare_ln is not None:
                                hits.append((
                                    bare_ln,
                                    "bare-fori-index-opt-barrier",
                                    True,
                                    lines[bare_ln - 1].strip(),
                                ))

                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(s, attr, None)
                    if isinstance(sub, list):
                        _walk_stmts(sub, cur_cuda)
                handlers = getattr(s, "handlers", None)
                if isinstance(handlers, list):
                    for h in handlers:
                        _walk_stmts(h.body, cur_cuda)

        _walk_stmts(stmts, in_cuda_lhs)

    _scan_block(tree.body, {}, set(), module_is_cuda_callee, set())
    hits.sort(key=lambda item: (item[0], item[1]))
    # Deduplicate same (line, kind)
    deduped: list[tuple[int, str, bool, str]] = []
    seen: set[tuple[int, str]] = set()
    for item in hits:
        key = (item[0], item[1])
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def test_no_unbarriered_constant_scan_schedule_with_inner_opt_barrier():
    """Rule 7 (Wave 27F): outer schedule barrier required whenever lax.scan has inner opt-barrier."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "optimization_barrier" not in text:
            continue
        if "scan" not in text and "fori_loop" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_unbarriered_scan_schedules(text, rel)
        cuda_hits = [h for h in hits if h[2]]
        other_hits = [h for h in hits if not h[2]]
        if cuda_hits:
            detail = "; ".join(f"L{ln} [{k}]: {s}" for ln, k, _, s in cuda_hits)
            violations.append(f"{rel} (cuda_lhs_jit, budget 0): {detail}")
        budget = _LEGACY_UNBARRIERED_SCAN_SCHEDULE_RATCHET.get(rel, 0)
        if len(other_hits) > budget:
            detail = "; ".join(f"L{ln} [{k}]: {s}" for ln, k, _, s in other_hits)
            violations.append(f"{rel} ({len(other_hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE compile-r82-outer-schedule-barrier: got unbarriered constant scan schedule "
        "or bare index opt-barrier [" + " | ".join(violations) + "]; "
        "want outer optimization_barrier(jnp.arange/asarray(...)) before lax.scan whenever "
        "an inner optimization_barrier is present (and zero bare optimization_barrier(idx)); "
        "why XLA GPU HloEvaluator crashes with UNIMPLEMENTED when constant-folding small scans "
        "containing opt-barrier; "
        "fix wrap the schedule table in jax.lax.optimization_barrier(...) outside lax.scan and "
        "couple carry + index in one inner R82 optimization_barrier((carry, idx, ...))."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_no_jit_inside_loops():
    bad = (
        "import jax\n"
        "from functools import partial\n"
        "def run_steps(xs):\n"
        "    hoisted = jax.jit(lambda z: z + 1)\n"
        "    for x in xs:\n"
        "        y = jax.jit(lambda z: z * 2)(x)\n"
        "        @jax.jit\n"
        "        def inner(z): return z + 1\n"
        "        @partial(jax.jit, donate_argnums=(0,))\n"
        "        def inner2(z): return z\n"
        "        def uncached_mk():\n"
        "            return jax.jit(lambda z: z)\n"
        "        z = uncached_mk()(x)\n"
        "        ok = _cached_jit('k', x.shape, lambda: jax.jit(lambda v: v))\n"
        "        def _cached_mk():\n"
        "            return jax.jit(lambda v: v)\n"
        "        ok2 = _cached_jit('k2', x.shape, _cached_mk)\n"
        "        y2 = partial(jax.jit, static_argnames=('a',))(lambda z, a=1: z)(x)\n"
        "    while False:\n"
        "        f = jax.jit(hoisted)\n"
    )
    hits = scan_jit_inside_loops(bad, "src/gw/bad_loop.py")
    assert [ln for ln, _, _ in hits] == [6, 7, 9, 12, 18, 20], hits


def test_control_banned_static_args():
    bad = (
        "from functools import partial\n"
        "import jax\n"
        "@partial(jax.jit, static_argnames=('ri_bands',))\n"
        "def f1(x, ri_bands=None): return x\n"
        "@partial(jax.jit, static_argnames='band_lo')\n"
        "def f2(x, band_lo): return x\n"
        "g = jax.jit(f1, static_argnames=('m_logical', 'm_count'))\n"
        "@partial(jax.jit, static_argnums=(1,))\n"
        "def f3(x, n_live): return x\n"
        "@partial(jax.jit, static_argnames=('room_bytes',))\n"
        "def f4(x, room_bytes=None): return x\n"
        "@partial(jax.jit, static_argnums=(1,))\n"
        "def f5(x, room): return x\n"
        "@partial(jax.jit, static_argnames=('layout',))\n"
        "def ok1(x, layout='face'): return x\n"
        "@partial(jax.jit, static_argnums=(1,))\n"
        "def ok2(x, layout): return x\n"
    )
    hits = scan_banned_static_args(bad, "src/gw/bad_static.py")
    assert [ln for ln, _ in hits] == [3, 5, 7, 9, 10, 13], hits


def test_control_unrolled_bracket_loops():
    bad = (
        "def tau_kernel(bracket_masks, bracket_ranges, n_br, n_brackets):\n"
        "    out = []\n"
        "    for b in range(n_br):\n"
        "        out.append(b)\n"
        "    for b in range(n_brackets):\n"
        "        out.append(b)\n"
        "    for sel, br in zip(bracket_masks, bracket_ranges):\n"
        "        out.append(sel)\n"
        "    ys = [sel for sel in bracket_masks]\n"
        "    return out, ys\n"
    )
    hits, has_fori = scan_unrolled_bracket_loops(bad, "src/gw/ppm_tau_kernel.py")
    assert has_fori is False
    assert [ln for ln, _, _ in hits] == [3, 5, 7, 9], hits

    good = (
        "import jax\n"
        "def tau_kernel(brackets, n_live, acc):\n"
        "    los = [lo for lo, _ in brackets]\n"
        "    return jax.lax.fori_loop(0, n_live, lambda i, a: a, acc), los\n"
    )
    hits_ok, has_fori_ok = scan_unrolled_bracket_loops(good, "src/gw/ppm_tau_kernel.py")
    assert hits_ok == [] and has_fori_ok is True


def test_control_multiaxis_arange_indexing():
    bad = (
        "import jax.numpy as jnp\n"
        "import numpy as np\n"
        "def _gather_2d_5d_bad(a, idx):\n"
        "    nw, ns0, ns1, m0, _ = a.shape\n"
        "    w = jnp.arange(nw, dtype=jnp.int32)[:, None, None, None]\n"
        "    s0 = jnp.arange(ns0, dtype=jnp.int32)[None, :, None, None]\n"
        "    s1 = jnp.arange(ns1, dtype=jnp.int32)[None, None, :, None]\n"
        "    a = a[w, s0, s1, idx[None, None, None, :]]\n"
        "    m_i = jnp.arange(m0, dtype=jnp.int32)\n"
        "    return a[w[:, :, :, :, None], s0[:, :, :, :, None], s1[:, :, :, :, None], m_i[None, None, None, :, None], idx[None, None, None, None, :]]\n"
        "def _ok_patterns(a, idx, nb):\n"
        "    x = jnp.take(jnp.take(a, idx, axis=-2), idx, axis=-1)\n"
        "    d = a[:, :, jnp.arange(nb), jnp.arange(nb)]\n"
        "    r = np.r_[0, 1, 2, 3]\n"
        "    return x, d, r\n"
    )
    hits = scan_multiaxis_arange_indexing(bad, "src/centroid/refine_objective.py")
    assert [ln for ln, _, _ in hits] == [8, 10], hits


def test_control_high_arity_einsum():
    bad = (
        "import jax.numpy as jnp\n"
        "def f(a, b, c, d, e):\n"
        "    ok = jnp.einsum('ab,bc,cd,de->ae', a, b, c, d)\n"
        "    bad5 = jnp.einsum('ab,bc,cd,de,ef->af', a, b, c, d, e)\n"
        "    return ok, bad5\n"
    )
    hits = scan_high_arity_einsum(bad, "src/gw/bad_einsum.py")
    assert [ln for ln, _ in hits] == [4], hits


def test_control_unjitted_shard_map():
    bad = (
        "import jax\n"
        "from jax import shard_map\n"
        "def eager_bad(x, mesh):\n"
        "    return shard_map(lambda a: a, mesh=mesh, in_specs=None, out_specs=None)(x)\n"
        "@jax.jit\n"
        "def jitted_ok(x, mesh):\n"
        "    return shard_map(lambda a: a, mesh=mesh, in_specs=None, out_specs=None)(x)\n"
        "@cuda_lhs_jit\n"
        "def cuda_ok(x, mesh):\n"
        "    return shard_map(lambda a: a, mesh=mesh, in_specs=None, out_specs=None)(x)\n"
        "def cached_ok(x, mesh):\n"
        "    fn = jax.jit(shard_map(lambda a: a, mesh=mesh, in_specs=None, out_specs=None))\n"
        "    return fn(x)\n"
    )
    hits = scan_unjitted_shard_map_calls(bad, "src/gw/bad_sm.py")
    assert [ln for ln, _, _ in hits] == [4], hits


def test_control_unbarriered_scan_schedule_with_opt_barrier():
    sample = (
        "import jax, jax.numpy as jnp\n"
        "from jax import lax\n"
        "@cuda_lhs_jit(mesh)\n"
        "def bad_cuda_scans(acc, wu_stack):\n"
        "    def step1(c, i):\n"
        "        c, i = lax.optimization_barrier((c, i))\n"
        "        return c + i, None\n"
        "    out1 = lax.scan(step1, acc, jnp.arange(4, dtype=jnp.int32), unroll=1)[0]\n"
        "    def step2(c, b_in):\n"
        "        c, b_in = lax.optimization_barrier((c, b_in))\n"
        "        return c, None\n"
        "    out2 = lax.scan(step2, out1, (jnp.arange(4), wu_stack), unroll=1)[0]\n"
        "    sched = jnp.asarray(((0, 0), (0, 1)), jnp.int32)\n"
        "    out3 = lax.scan(step2, out2, sched, unroll=1)[0]\n"
        "    def bad_fori(idx, c):\n"
        "        idx = lax.optimization_barrier(idx)\n"
        "        return c + idx\n"
        "    out4 = lax.fori_loop(0, 4, bad_fori, out3)\n"
        "    return out4\n"
        "@cuda_lhs_jit(mesh)\n"
        "def good_cuda_scans(acc, wu_stack):\n"
        "    idx_tbl = lax.optimization_barrier(jnp.arange(4, dtype=jnp.int32))\n"
        "    def step_ok(c, i):\n"
        "        c, i = lax.optimization_barrier((c, i))\n"
        "        return c + i, None\n"
        "    out1 = lax.scan(step_ok, acc, idx_tbl, unroll=1)[0]\n"
        "    def step_no_barrier(c, i):\n"
        "        return c + i, None\n"
        "    out2 = lax.scan(step_no_barrier, out1, jnp.arange(4), unroll=1)[0]\n"
        "    def step_runtime_xs(c, wf):\n"
        "        wf = lax.optimization_barrier(wf)\n"
        "        return c + wf, None\n"
        "    out3 = lax.scan(step_runtime_xs, out2, wu_stack, unroll=1)[0]\n"
        "    return out3\n"
    )
    hits = scan_unbarriered_scan_schedules(sample, "src/gw/bad_r82.py")
    assert [(ln, k, cl) for ln, k, cl, _ in hits] == [
        (8, "unbarriered-scan-schedule", True),
        (12, "unbarriered-scan-schedule", True),
        (14, "unbarriered-scan-schedule", True),
        (16, "bare-fori-index-opt-barrier", True),
    ], hits


# ===========================================================================
# Login-node standalone runner (no pytest needed)
# ===========================================================================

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
