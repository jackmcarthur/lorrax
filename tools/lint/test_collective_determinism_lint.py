"""AST lint gate (Wave 27F): multi-rank collective determinism & Frontier safety invariants.

Permanently seals three recurring multi-rank / cross-machine collective bug classes:

1. **Rule A — No negative axis literals in JAX lax collectives (Frontier JAX 0.9.1 crash seal)**:
   forbids negative integer literals (e.g. ``axis=-1``, ``split_axis=-2``,
   ``concat_axis=-1``, ``scatter_dimension=-1``) on ``all_gather``, ``all_to_all``,
   ``psum_scatter``, and ``ordered_psum_scatter`` across ``src/`` and
   ``services/*/src/``.  Older JAX/ROCm releases (Frontier JAX 0.9.1) crash on
   negative collective axis indices; always pass explicit nonnegative axes.
2. **Rule B — No raw ``lax.psum`` / ``lax.psum_scatter`` in ``src/bse/bse_stack_matvec.py``**:
   prevents regressions where raw ``lax.psum`` / ``lax.psum_scatter`` bypasses
   ``lxkit.ordered_psum`` / ``lxkit.ordered_psum_scatter`` in the BSE stack
   matvec, causing non-deterministic cross-rank reduction noise.
3. **Rule C — No direct ``if``/``while`` control-flow branches on un-agreed ``memory_stats()``**:
   guards against rank-divergent collective deadlocks caused by branching on
   rank-local ``device.memory_stats()`` counters (``bytes_in_use``,
   ``largest_free_block_bytes``, etc.) without process-wide agreement
   (``all_gather_processes`` / ``agreed_chunk`` / ``minimum_process_budget_gb``).
   Sanctioned memory owners ``services/lxkit/src/lxkit/memory.py`` and
   ``src/common/gpu_utils.py`` are exempt; pure availability null-checks and
   pure logging/diagnostic readers are cleanly permitted.
4. **Rule D — No rank-asymmetric collective calls inside rank-predicated branches**:
   forbids calling cross-rank collectives (``all_gather_processes``,
   ``reduce_bytes_to_all``, ``broadcast_bytes``, ``broadcast_from_process``,
   ``barrier``, ``agreed_chunk``, ``agreed_path_exists``, ``agreed_card_bytes``,
   ``gather_to_host``, ``ordered_psum``, ``psum_replicate``, etc.) inside any
   rank-predicated ``if`` / ``while`` / ternary / short-circuit boolean guard
   (``if rank == ...``, ``if process_rank() ...``, ``if jax.process_index() ...``)
   outside the explicitly whitelisted transport owners (``collectives.py``,
   ``broadcast.py``) and audited paired coordinator/follower protocols.
5. **Rule E — No live memory/host room probes inside ``for`` / ``while`` loops**:
   forbids direct calls to ``memory.room(...)``, ``memory.room_or_none(...)``,
   ``shared_device_room(...)``, or ``host_bytes_per_process(...)`` (including
   local import aliases) lexically inside ``for`` / ``while`` loop bodies or
   comprehensions across ``src/`` and ``services/*/src/`` (excluding canonical
   owners ``lxkit/memory.py``, ``common/gpu_utils.py``, ``common/stage_plan.py``,
   and ``common/collectives.py``). Callers must hoist a single ``StagePlan`` or
   agreed room snapshot outside the loop and pass ``stage_plan`` / ``room_bytes``
   down.

Pure stdlib AST — no JAX, no numpy, no ``src`` imports. Runs standalone on login
nodes (``python3 tools/lint/test_collective_determinism_lint.py``) and under
``pytest``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Collective functions subject to Rule A's nonnegative-axis requirement.
_LAX_COLLECTIVE_FUNCS = frozenset({
    "all_gather",
    "all_to_all",
    "psum_scatter",
    "ordered_psum_scatter",
})

#: Keyword argument names representing collective axes in Rule A.
_COLLECTIVE_AXIS_KWS = frozenset({
    "axis",
    "split_axis",
    "concat_axis",
    "scatter_dimension",
})

#: Sanctioned memory-model owners allowed to inspect ``memory_stats()`` directly (Rule C).
_SANCTIONED_MEMORY_OWNERS = frozenset({
    "services/lxkit/src/lxkit/memory.py",
    "src/common/gpu_utils.py",
})

#: Agreement / process-collective helpers that make a derived memory value safe across ranks.
_AGREEMENT_CALLS = frozenset({
    "all_gather_processes",
    "process_allgather",
    "agreed_chunk",
    "agreed_chunks",
    "minimum_process_budget_gb",
    "host_bytes_per_process",
})

#: Allocator-classification helpers (static allocator policy, not live per-rank byte usage).
_ALLOCATOR_CLASSIFIER_CALLS = frozenset({
    "enforced",
    "classify_xla_pool",
})

#: Pure diagnostic / logging call names permitted in ``if`` bodies without control-flow divergence.
_DIAGNOSTIC_CALL_NAMES = frozenset({
    "debug", "info", "warning", "warn", "error", "critical", "log",
    "print", "append", "setdefault",
})

#: Cross-rank collective calls forbidden inside rank-predicated branches (Rule D).
_RANK_GATED_COLLECTIVES = frozenset({
    "all_gather_processes",
    "reduce_bytes_to_all",
    "broadcast_bytes",
    "broadcast_from_process",
    "barrier",
    "agreed_chunk",
    "agreed_chunks",
    "agreed_path_exists",
    "agreed_card_bytes",
    "gather_to_host",
    "ordered_psum",
    "ordered_psum_scatter",
    "psum_replicate",
    "gather_indexed_blocks",
    "gather_indexed_blocks_to_owner",
    "gather_contiguous_processes",
    "gather_k_blocks",
    "agree_io_error",
    "rank0_transaction",
    "rank0_read",
    "rank0_atomic_file_transaction",
    "collective_atomic_file_transaction",
})

#: Function/method call names returning a rank-dependent identity or rank-0 predicate (Rule D).
_RANK_PREDICATE_CALLS = frozenset({
    "process_rank",
    "process_index",
    "rank0",
    "_rank0",
    "is_rank0",
    "_resolve_proc_id",
    "_local_node_rank",
    "axis_index",
})

#: Tuple-returning ``(rank, world)`` helpers whose first element is rank-dependent (Rule D).
_RANK_WORLD_PAIR_CALLS = frozenset({
    "process_rank_world",
    "_rank_world",
})

#: Parameter names representing a process rank or rank-0 predicate (Rule D).
_RANK_PARAM_NAMES = frozenset({
    "rank",
    "proc_idx",
    "process_index",
    "process_rank",
    "proc_rank",
    "is_rank0",
    "is_root",
    "rank0",
})

#: Transport implementation owners allowed to branch on rank inside collective primitives (Rule D).
_RANK_GATED_EXEMPT_FILES = frozenset({
    "src/common/collectives.py",
    "src/ffi/common/broadcast.py",
})

#: Exact bidirectional ratchet of audited paired coordinator/follower protocols outside transport owners.
#: Keys are ``(relpath, fn_chain)`` -> exact sanctioned call sites (actual == budget).
_RANK_GATED_SANCTIONED_FUNCTIONS: dict[tuple[str, str], int] = {
    # Paired if process_rank() != 0 / else gather_to_host loop while rank 0 holds open HDF5 file.
    ("src/bse/bse_io.py", "_write_eigenvectors_serial"): 2,
}

#: Canonical memory/stage-plan owners exempt from Rule E in-loop room-probe checks.
_IN_LOOP_ROOM_EXEMPT_FILES = frozenset({
    "services/lxkit/src/lxkit/memory.py",
    "src/common/gpu_utils.py",
    "src/common/stage_plan.py",
    "src/common/collectives.py",
})

#: Strictly zero legacy ratchet for Rule E (zero live room/host probes inside loops).
_IN_LOOP_ROOM_RATCHET: dict[str, int] = {}

#: Default receiver identifiers treated as ``lxkit.memory`` module aliases (Rule E).
_MEMORY_MODULE_ALIASES = frozenset({
    "memory",
    "_memory",
    "_lx_memory",
    "_lx_mem",
    "_mem",
})

#: Direct function names always treated as live room/host probes (Rule E).
_ROOM_PROBE_FUNC_NAMES = frozenset({
    "room_or_none",
    "shared_device_room",
    "host_bytes_per_process",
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


def _is_negative_int_literal(expr: ast.expr) -> bool:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        op = expr.operand
        if isinstance(op, ast.Constant) and isinstance(op.value, int) and not isinstance(op.value, bool):
            return op.value > 0
    return False


# ---------------------------------------------------------------------------
# Rule A: No negative integer axis literals on lax collectives
# ---------------------------------------------------------------------------

def scan_negative_collective_axes(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, detail, snippet)]`` for negative axis literals in lax collectives."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute):
            name = fn.attr
            if name not in _LAX_COLLECTIVE_FUNCS:
                continue
            recv = ast.unparse(fn.value)
            if not (recv in ("lax", "jax.lax", "_lax") or recv.endswith(".lax")):
                continue
        elif isinstance(fn, ast.Name):
            name = fn.id
            if name not in _LAX_COLLECTIVE_FUNCS:
                continue
        else:
            continue

        bad: list[str] = []
        for kw in node.keywords:
            if kw.arg in _COLLECTIVE_AXIS_KWS and _is_negative_int_literal(kw.value):
                bad.append(f"{kw.arg}={ast.unparse(kw.value)}")

        # Positional axis arguments:
        #   all_to_all(x, axis_name, split_axis, concat_axis, ...) -> args[2], args[3]
        #   all_gather(x, axis_name, axis_index_groups, axis, ...) -> args[3]
        #   psum_scatter(x, axis_name, scatter_dimension, ...)     -> args[2]
        if name == "all_to_all":
            for pos, aname in ((2, "split_axis"), (3, "concat_axis")):
                if len(node.args) > pos and _is_negative_int_literal(node.args[pos]):
                    bad.append(f"{aname}(arg{pos})={ast.unparse(node.args[pos])}")
        elif name == "all_gather":
            if len(node.args) > 3 and _is_negative_int_literal(node.args[3]):
                bad.append(f"axis(arg3)={ast.unparse(node.args[3])}")
        elif name in ("psum_scatter", "ordered_psum_scatter"):
            if len(node.args) > 2 and _is_negative_int_literal(node.args[2]):
                bad.append(f"scatter_dimension(arg2)={ast.unparse(node.args[2])}")

        if bad:
            hits.append((
                node.lineno,
                f"{name}({', '.join(bad)})",
                lines[node.lineno - 1].strip(),
            ))

    hits.sort(key=lambda item: item[0])
    return hits


def test_no_negative_axis_in_lax_collectives():
    """Rule A: zero negative integer axis literals on all_gather / all_to_all / psum_scatter."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if not any(tok in text for tok in _LAX_COLLECTIVE_FUNCS):
            continue
        rel = path.relative_to(ROOT).as_posix()
        for ln, detail, snippet in scan_negative_collective_axes(text, rel):
            violations.append(f"{rel}:{ln} [{detail}]: {snippet}")

    assert not violations, (
        "GATE collective-no-negative-axis: got negative axis literal(s) on lax collective ["
        + " | ".join(violations) + "]; "
        "want explicit nonnegative axis indices on all_gather/all_to_all/psum_scatter; "
        "why negative collective axis literals crash older JAX/ROCm (Frontier JAX 0.9.1); "
        "fix pass explicit nonnegative axis = ndim + neg_axis."
    )


# ---------------------------------------------------------------------------
# Rule B: No raw lax.psum / lax.psum_scatter in src/bse/bse_stack_matvec.py
# ---------------------------------------------------------------------------

def scan_raw_psum_in_bse_stack_matvec(source: str, relpath: str) -> tuple[list[tuple[int, str, str]], bool]:
    """Return ``(raw_psum_hits, uses_ordered_psum)`` for ``bse_stack_matvec.py``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []
    uses_ordered = False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        cname = _call_name(node)
        if cname in ("ordered_psum", "ordered_psum_scatter"):
            uses_ordered = True
            continue
        if cname not in ("psum", "psum_scatter"):
            continue
        if isinstance(fn, ast.Attribute):
            recv = ast.unparse(fn.value)
            if not (recv in ("lax", "jax.lax", "_lax") or recv.endswith(".lax")):
                continue
        hits.append((node.lineno, ast.unparse(fn), lines[node.lineno - 1].strip()))

    hits.sort(key=lambda item: item[0])
    return hits, uses_ordered


def test_bse_stack_matvec_uses_ordered_psum():
    """Rule B: ``src/bse/bse_stack_matvec.py`` must use ordered_psum / ordered_psum_scatter."""
    rel = "src/bse/bse_stack_matvec.py"
    path = ROOT / rel
    assert path.is_file(), f"missing expected BSE file: {rel}"

    hits, uses_ordered = scan_raw_psum_in_bse_stack_matvec(path.read_text(encoding="utf-8"), rel)
    assert uses_ordered, (
        f"GATE collective-bse-ordered-psum: {rel} must invoke ordered_psum / ordered_psum_scatter."
    )
    assert not hits, (
        "GATE collective-bse-ordered-psum: got raw lax.psum / lax.psum_scatter in "
        f"{rel} [" + " | ".join(f"L{ln} ({fn}): {s}" for ln, fn, s in hits) + "]; "
        "want ordered_psum / ordered_psum_scatter for every BSE matvec reduction; "
        "why raw lax.psum introduces cross-rank reduction non-determinism across 2D grids; "
        "fix replace lax.psum / lax.psum_scatter with lxkit.ordered_psum / ordered_psum_scatter."
    )


def scan_unmarked_raw_lax_psum(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Return raw ``lax.psum`` / ``lax.psum_scatter`` calls lacking ``# exact-reduce:``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = _call_name(node)
        if cname not in ("psum", "psum_scatter"):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute):
            recv = ast.unparse(fn.value)
            if not (recv in ("lax", "jax.lax", "_lax") or recv.endswith(".lax")):
                continue
        else:
            continue
        end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
        span = "\n".join(lines[max(0, node.lineno - 1):min(len(lines), end_ln)])
        if "exact-reduce:" in span:
            continue
        hits.append((node.lineno, ast.unparse(fn), lines[node.lineno - 1].strip()))

    hits.sort(key=lambda item: item[0])
    return hits


def test_no_unmarked_raw_lax_psum_repo_wide():
    """Rule B2: every raw lax.psum/lax.psum_scatter in src/ and services/ must carry # exact-reduce:."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel == "services/lxkit/src/lxkit/collectives.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "psum" not in text:
            continue
        for ln, fn_str, snippet in scan_unmarked_raw_lax_psum(text, rel):
            violations.append(f"{rel}:{ln} ({fn_str}): {snippet}")

    assert not violations, (
        "GATE collective-no-raw-lax-psum: got unmarked raw lax.psum/lax.psum_scatter ["
        + " | ".join(violations) + "]; "
        "want lxkit.ordered_psum / ordered_psum_scatter (or '# exact-reduce: <reason>' on exact sums); "
        "why unmarked raw lax.psum crashes at P>=4 under LORRAX_REDUCTION_GUARD=raise; "
        "fix switch to ordered_psum / ordered_psum_scatter or add '# exact-reduce: <reason>'."
    )


def test_negative_control_unmarked_raw_lax_psum():
    sample = (
        "import jax\n"
        "from jax import lax\n"
        "def f(x):\n"
        "    a = jax.lax.psum(x, ('x', 'y'))\n"
        "    b = lax.psum_scatter(x, 'y', scatter_dimension=1, tiled=True)\n"
        "    c = jax.lax.psum(x, 'x')  # exact-reduce: one owner\n"
        "    return a, b, c\n"
    )
    hits = scan_unmarked_raw_lax_psum(sample, "src/gw/bad_psum.py")
    assert [ln for ln, _, _ in hits] == [4, 5], hits


# ---------------------------------------------------------------------------
# Rule C: No direct if/while branches on un-agreed memory_stats() calls
# ---------------------------------------------------------------------------

def _contains_memory_stats_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub) == "memory_stats":
            return True
    return False


def _contains_agreement_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub) in _AGREEMENT_CALLS:
            return True
    return False


def _contains_allocator_classifier(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub) in _ALLOCATOR_CLASSIFIER_CALLS:
            return True
    return False


def _expr_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_empty_fallback(node: ast.expr) -> bool:
    return (
        (isinstance(node, ast.Constant) and node.value is None)
        or (isinstance(node, ast.Dict) and not node.keys)
    )


def _is_direct_memory_stats_expr(val: ast.expr, raw_stats_vars: set[str]) -> bool:
    """True when ``val`` directly captures ``memory_stats()`` (or an alias/empty fallback),
    without deriving a numeric or boolean value from it."""
    if isinstance(val, ast.Call) and _call_name(val) == "memory_stats":
        return True
    if isinstance(val, ast.Name) and val.id in raw_stats_vars:
        return True
    if isinstance(val, ast.BoolOp) and isinstance(val.op, ast.Or):
        has_raw = any(_is_direct_memory_stats_expr(v, raw_stats_vars) for v in val.values)
        all_ok = all(
            _is_direct_memory_stats_expr(v, raw_stats_vars) or _is_empty_fallback(v)
            for v in val.values
        )
        return has_raw and all_ok
    if isinstance(val, ast.IfExp):
        return (
            (_is_direct_memory_stats_expr(val.body, raw_stats_vars) and _is_empty_fallback(val.orelse))
            or (_is_direct_memory_stats_expr(val.orelse, raw_stats_vars) and _is_empty_fallback(val.body))
        )
    if isinstance(val, ast.ListComp):
        return _is_direct_memory_stats_expr(val.elt, raw_stats_vars)
    return False


def _is_null_or_presence_check(
    test: ast.expr,
    raw_stats_vars: set[str],
    derived_tainted_vars: set[str],
) -> bool:
    """True ONLY for pure availability checks on raw stats dicts (``if stats:``,
    ``if not stats:``, ``x is None``, ``x is not None``) — NEVER on derived
    tainted variables such as ``if need_spill:``."""
    if isinstance(test, ast.Name):
        return test.id in raw_stats_vars or test.id not in derived_tainted_vars
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_null_or_presence_check(test.operand, raw_stats_vars, derived_tainted_vars)
    if isinstance(test, ast.Compare):
        if all(isinstance(op, (ast.Is, ast.IsNot)) for op in test.ops) and all(
            isinstance(c, ast.Constant) and c.value is None for c in test.comparators
        ):
            return True
    if isinstance(test, ast.BoolOp):
        return all(
            _is_null_or_presence_check(v, raw_stats_vars, derived_tainted_vars)
            for v in test.values
        )
    return False


def _is_pure_diagnostic_branch(stmts: list[ast.stmt]) -> bool:
    """True if every statement in a branch body only logs, formats notes, or appends metrics."""
    if not stmts:
        return True
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if _call_name(stmt.value) in _DIAGNOSTIC_CALL_NAMES:
                continue
            return False
        if isinstance(stmt, ast.Assign):
            # Allow formatting a diagnostic string (e.g. ``memory_note = f"..."``)
            if isinstance(stmt.value, (ast.JoinedStr, ast.Constant)):
                continue
            return False
        return False
    return True


def _iter_scope_stmts(stmts: list[ast.stmt]):
    """Yield statements inside a scope without crossing into nested FunctionDef/ClassDef."""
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


def scan_unagreed_memory_stats_branches(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Flag direct ``if``/``while`` branches on un-agreed ``memory_stats()`` results."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    def _scan_scope(
        stmts: list[ast.stmt],
        fn_chain: list[str],
        inherited_raw: set[str],
        inherited_derived: set[str],
    ) -> None:
        raw_stats_vars = set(inherited_raw)
        derived_tainted_vars = set(inherited_derived)

        def _update_targets(val: ast.expr, targets: list[str]) -> None:
            if _contains_agreement_call(val) or _contains_allocator_classifier(val):
                for nm in targets:
                    raw_stats_vars.discard(nm)
                    derived_tainted_vars.discard(nm)
            elif _is_direct_memory_stats_expr(val, raw_stats_vars):
                for nm in targets:
                    raw_stats_vars.add(nm)
                    derived_tainted_vars.discard(nm)
            elif (
                _contains_memory_stats_call(val)
                or bool(_expr_names(val) & (raw_stats_vars | derived_tainted_vars))
            ):
                for nm in targets:
                    derived_tainted_vars.add(nm)
                    raw_stats_vars.discard(nm)
            else:
                for nm in targets:
                    raw_stats_vars.discard(nm)
                    derived_tainted_vars.discard(nm)

        def _visit_block(block: list[ast.stmt]) -> None:
            for s in block:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Shadow parameters in nested function.
                    nested_raw = set(raw_stats_vars)
                    nested_derived = set(derived_tainted_vars)
                    for arg in s.args.posonlyargs + s.args.args + s.args.kwonlyargs:
                        nested_raw.discard(arg.arg)
                        nested_derived.discard(arg.arg)
                    _scan_scope(s.body, fn_chain + [s.name], nested_raw, nested_derived)
                    continue
                if isinstance(s, ast.ClassDef):
                    _scan_scope(s.body, fn_chain + [s.name], set(), set())
                    continue

                if isinstance(s, ast.Assign):
                    targets = [t.id for t in s.targets if isinstance(t, ast.Name)]
                    _update_targets(s.value, targets)
                elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None:
                    _update_targets(s.value, [s.target.id])
                elif isinstance(s, ast.While):
                    all_tainted = raw_stats_vars | derived_tainted_vars
                    uses_raw = (
                        _contains_memory_stats_call(s.test)
                        or bool(_expr_names(s.test) & all_tainted)
                    )
                    if uses_raw and not _contains_agreement_call(s.test):
                        chain = ">".join(fn_chain) or "<module>"
                        hits.append((s.lineno, f"while ({chain})", lines[s.lineno - 1].strip()))
                    _visit_block(s.body)
                    _visit_block(s.orelse)
                elif isinstance(s, ast.If):
                    all_tainted = raw_stats_vars | derived_tainted_vars
                    uses_raw = (
                        _contains_memory_stats_call(s.test)
                        or bool(_expr_names(s.test) & all_tainted)
                    )
                    if uses_raw and not _contains_agreement_call(s.test):
                        exempt = (
                            _is_null_or_presence_check(s.test, raw_stats_vars, derived_tainted_vars)
                            or (_is_pure_diagnostic_branch(s.body) and _is_pure_diagnostic_branch(s.orelse))
                        )
                        if not exempt:
                            chain = ">".join(fn_chain) or "<module>"
                            hits.append((s.lineno, f"if ({chain})", lines[s.lineno - 1].strip()))
                    _visit_block(s.body)
                    _visit_block(s.orelse)
                else:
                    for attr in ("body", "orelse", "finalbody"):
                        sub = getattr(s, attr, None)
                        if isinstance(sub, list):
                            _visit_block(sub)
                    handlers = getattr(s, "handlers", None)
                    if isinstance(handlers, list):
                        for h in handlers:
                            _visit_block(h.body)

        _visit_block(stmts)

    _scan_scope(tree.body, [], set(), set())
    hits.sort(key=lambda item: item[0])
    return hits


def test_no_unagreed_memory_stats_branch():
    """Rule C: zero direct if/while control-flow branches on un-agreed memory_stats()."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _SANCTIONED_MEMORY_OWNERS:
            continue
        text = path.read_text(encoding="utf-8")
        if "memory_stats" not in text:
            continue
        for ln, detail, snippet in scan_unagreed_memory_stats_branches(text, rel):
            violations.append(f"{rel}:{ln} [{detail}]: {snippet}")

    assert not violations, (
        "GATE collective-no-unagreed-memory-stats-branch: got rank-local memory_stats() "
        "branch(es) [" + " | ".join(violations) + "]; "
        "want zero if/while control-flow branches on un-agreed device.memory_stats(); "
        "why rank-local memory counters diverge across GPUs and deadlock collectives; "
        "fix route through lxkit.memory.room / common.gpu_utils or agree via all_gather_processes / agreed_chunk."
    )


# ---------------------------------------------------------------------------
# Rule D: No rank-asymmetric collective calls inside rank-predicated branches
# ---------------------------------------------------------------------------

def _is_rank_predicate_expr(expr: ast.AST, rank_vars: set[str]) -> bool:
    """True when ``expr`` reads a rank-specific identity (e.g. ``process_rank()``,
    ``jax.process_index()``, ``_rank0()``, or a local variable derived from one)."""
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call) and _call_name(sub) in _RANK_PREDICATE_CALLS:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in ("process_index", "process_rank"):
            return True
    return bool(_expr_names(expr) & rank_vars)


def _iter_expr_calls_shallow(node: ast.AST):
    """Yield ``ast.Call`` nodes inside ``node`` without crossing into nested defs/classes/lambdas."""
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Call):
            yield cur
        stack.extend(ast.iter_child_nodes(cur))


def scan_rank_gated_collectives(source: str, relpath: str) -> list[tuple[int, str, str, int, str, str]]:
    """Flag collective calls executed inside rank-predicated branches or short-circuit guards.

    Returns ``[(lineno, collective_name, fn_chain, guard_lineno, guard_expr, snippet)]``.
    """
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str, int, str, str]] = []

    def _scan_scope(stmts: list[ast.stmt], fn_chain: list[str], inherited_rank_vars: set[str]) -> None:
        rank_vars = set(inherited_rank_vars)
        chain = ">".join(fn_chain) or "<module>"

        def _collect_branch_calls(block: list[ast.stmt], guard_ln: int, guard_expr: str) -> None:
            for s in block:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                for call in _iter_expr_calls_shallow(s):
                    cname = _call_name(call)
                    if cname in _RANK_GATED_COLLECTIVES:
                        hits.append((
                            call.lineno,
                            cname,
                            chain,
                            guard_ln,
                            guard_expr,
                            lines[call.lineno - 1].strip(),
                        ))

        def _check_inline_rank_gates(stmt: ast.stmt) -> None:
            stack: list[ast.AST] = [stmt]
            while stack:
                cur = stack.pop()
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(cur, ast.IfExp) and _is_rank_predicate_expr(cur.test, rank_vars):
                    guard_expr = ast.unparse(cur.test)
                    for side in (cur.body, cur.orelse):
                        for call in _iter_expr_calls_shallow(side):
                            cname = _call_name(call)
                            if cname in _RANK_GATED_COLLECTIVES:
                                hits.append((
                                    call.lineno,
                                    cname,
                                    chain,
                                    cur.lineno,
                                    guard_expr,
                                    lines[call.lineno - 1].strip(),
                                ))
                elif isinstance(cur, ast.BoolOp):
                    saw_rank = False
                    for val in cur.values:
                        if saw_rank:
                            for call in _iter_expr_calls_shallow(val):
                                cname = _call_name(call)
                                if cname in _RANK_GATED_COLLECTIVES:
                                    hits.append((
                                        call.lineno,
                                        cname,
                                        chain,
                                        cur.lineno,
                                        ast.unparse(cur),
                                        lines[call.lineno - 1].strip(),
                                    ))
                        if _is_rank_predicate_expr(val, rank_vars):
                            saw_rank = True
                for child in ast.iter_child_nodes(cur):
                    if not isinstance(child, ast.stmt):
                        stack.append(child)

        def _visit_block(block: list[ast.stmt], in_rank_branch: bool = False) -> None:
            for s in block:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nested_vars = set(rank_vars)
                    params = [a.arg for a in (s.args.posonlyargs + s.args.args + s.args.kwonlyargs)]
                    for p in params:
                        nested_vars.discard(p)
                        if p in _RANK_PARAM_NAMES:
                            nested_vars.add(p)
                    _scan_scope(s.body, fn_chain + [s.name], nested_vars)
                    continue
                if isinstance(s, ast.ClassDef):
                    _scan_scope(s.body, fn_chain + [s.name], set())
                    continue

                if isinstance(s, ast.Assign):
                    if isinstance(s.value, ast.Call) and _call_name(s.value) in _RANK_WORLD_PAIR_CALLS:
                        for t in s.targets:
                            if isinstance(t, (ast.Tuple, ast.List)) and t.elts:
                                if isinstance(t.elts[0], ast.Name):
                                    rank_vars.add(t.elts[0].id)
                                for rest in t.elts[1:]:
                                    if isinstance(rest, ast.Name):
                                        rank_vars.discard(rest.id)
                    else:
                        tainted = _is_rank_predicate_expr(s.value, rank_vars)
                        for t in s.targets:
                            if isinstance(t, ast.Name):
                                if tainted:
                                    rank_vars.add(t.id)
                                else:
                                    rank_vars.discard(t.id)
                elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None:
                    if _is_rank_predicate_expr(s.value, rank_vars):
                        rank_vars.add(s.target.id)
                    else:
                        rank_vars.discard(s.target.id)

                if not in_rank_branch:
                    _check_inline_rank_gates(s)

                if isinstance(s, (ast.If, ast.While)):
                    if not in_rank_branch and _is_rank_predicate_expr(s.test, rank_vars):
                        guard_expr = ast.unparse(s.test)
                        _collect_branch_calls(s.body, s.lineno, guard_expr)
                        _collect_branch_calls(s.orelse, s.lineno, guard_expr)
                        _visit_block(s.body, in_rank_branch=True)
                        _visit_block(s.orelse, in_rank_branch=True)
                    else:
                        _visit_block(s.body, in_rank_branch=in_rank_branch)
                        _visit_block(s.orelse, in_rank_branch=in_rank_branch)
                else:
                    for attr in ("body", "orelse", "finalbody"):
                        sub = getattr(s, attr, None)
                        if isinstance(sub, list):
                            _visit_block(sub, in_rank_branch=in_rank_branch)
                    handlers = getattr(s, "handlers", None)
                    if isinstance(handlers, list):
                        for h in handlers:
                            _visit_block(h.body, in_rank_branch=in_rank_branch)

        _visit_block(stmts)

    _scan_scope(tree.body, [], set())
    hits.sort(key=lambda item: (item[0], item[1]))
    return hits


def test_no_rank_gated_collectives():
    """Rule D: zero rank-asymmetric collective calls inside rank-predicated branches."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[tuple[str, str], int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _RANK_GATED_EXEMPT_FILES:
            continue
        text = path.read_text(encoding="utf-8")
        if not any(tok in text for tok in _RANK_GATED_COLLECTIVES):
            continue
        hits = scan_rank_gated_collectives(text, rel)
        if not hits:
            continue
        by_fn: dict[str, list[tuple[int, str, str, int, str, str]]] = {}
        for h in hits:
            by_fn.setdefault(h[2], []).append(h)
        for fn_chain, fn_hits in sorted(by_fn.items()):
            actual_counts[(rel, fn_chain)] = len(fn_hits)
            budget = _RANK_GATED_SANCTIONED_FUNCTIONS.get((rel, fn_chain), 0)
            if len(fn_hits) > budget:
                for ln, cname, _, gln, gexpr, snippet in fn_hits:
                    violations.append(
                        f"{rel}:{ln} [{cname} in {fn_chain} under L{gln} `{gexpr}`]: {snippet}"
                    )

    assert not violations, (
        "GATE collective-no-rank-gated-call: got collective call(s) inside rank-predicated "
        "branch(es) [" + " | ".join(violations) + "]; "
        "want every rank to execute collectives unconditionally at the identical call site; "
        "why rank-predicated collectives deadlock peers or fail GATE host-gather-site-mismatch; "
        "fix move the collective outside the rank branch (compute rank-local value inside the "
        "branch, then call the collective unconditionally on all ranks)."
    )

    stale = [
        f"{rel}:{fn_chain} (actual={actual_counts.get((rel, fn_chain), 0)}, budget={budget})"
        for (rel, fn_chain), budget in sorted(_RANK_GATED_SANCTIONED_FUNCTIONS.items())
        if actual_counts.get((rel, fn_chain), 0) != budget
    ]
    assert not stale, (
        "GATE collective-no-rank-gated-call (exact ratchet): stale "
        "_RANK_GATED_SANCTIONED_FUNCTIONS entries have slack [" + " | ".join(stale) + "]; "
        "shrink or delete entries to lock in."
    )


# ---------------------------------------------------------------------------
# Rule E: No live memory.room / shared_device_room / host_bytes_per_process in loops
# ---------------------------------------------------------------------------

def scan_in_loop_memory_probes(
    source: str, relpath: str,
) -> list[tuple[int, str, str, tuple[str, int], str]]:
    """Return ``[(lineno, call_repr, fn_chain, (loop_kind, loop_lineno), snippet)]``
    for live memory/host room probes lexically inside ``for`` / ``while`` loops or comprehensions.
    """
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()

    mem_aliases = set(_MEMORY_MODULE_ALIASES)
    fn_aliases = set(_ROOM_PROBE_FUNC_NAMES)
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            for al in n.names:
                bound = al.asname or al.name
                if mod == "lxkit" and al.name == "memory":
                    mem_aliases.add(bound)
                elif mod in ("lxkit.memory", "memory") and al.name in ("room", "room_or_none"):
                    fn_aliases.add(bound)
                elif mod in ("common.gpu_utils", "gpu_utils") and al.name in (
                    "shared_device_room", "host_bytes_per_process",
                ):
                    fn_aliases.add(bound)
        elif isinstance(n, ast.Import):
            for al in n.names:
                if al.name == "lxkit.memory" and al.asname:
                    mem_aliases.add(al.asname)

    def _match_probe(call: ast.Call) -> str | None:
        fn = call.func
        if isinstance(fn, ast.Name):
            return fn.id if fn.id in fn_aliases else None
        if isinstance(fn, ast.Attribute):
            if fn.attr in _ROOM_PROBE_FUNC_NAMES:
                return ast.unparse(fn)
            if fn.attr == "room":
                recv = ast.unparse(fn.value)
                if recv in mem_aliases or recv.endswith(".memory"):
                    return f"{recv}.room"
        return None

    hits: list[tuple[int, str, str, tuple[str, int], str]] = []

    def _visit(
        node: ast.AST,
        loop_stack: list[tuple[str, int]],
        fn_stack: list[str],
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.iter_child_nodes(node):
                _visit(child, loop_stack, fn_stack + [node.name])
            return
        if isinstance(node, ast.ClassDef):
            for child in ast.iter_child_nodes(node):
                _visit(child, loop_stack, fn_stack + [node.name])
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            _visit(node.iter, loop_stack, fn_stack)
            nxt = loop_stack + [("for", int(node.lineno))]
            for stmt in node.body:
                _visit(stmt, nxt, fn_stack)
            for stmt in node.orelse:
                _visit(stmt, loop_stack, fn_stack)
            return
        if isinstance(node, ast.While):
            nxt = loop_stack + [("while", int(node.lineno))]
            _visit(node.test, nxt, fn_stack)
            for stmt in node.body:
                _visit(stmt, nxt, fn_stack)
            for stmt in node.orelse:
                _visit(stmt, loop_stack, fn_stack)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            if node.generators:
                _visit(node.generators[0].iter, loop_stack, fn_stack)
                nxt = loop_stack + [("comp", int(node.lineno))]
                for g in node.generators[1:]:
                    _visit(g.iter, nxt, fn_stack)
                for g in node.generators:
                    for cond in g.ifs:
                        _visit(cond, nxt, fn_stack)
                if isinstance(node, ast.DictComp):
                    _visit(node.key, nxt, fn_stack)
                    _visit(node.value, nxt, fn_stack)
                else:
                    _visit(node.elt, nxt, fn_stack)
            return
        if isinstance(node, ast.Call) and loop_stack:
            probe = _match_probe(node)
            if probe is not None:
                chain = ">".join(fn_stack) or "<module>"
                hits.append((
                    int(node.lineno),
                    probe,
                    chain,
                    loop_stack[-1],
                    lines[node.lineno - 1].strip(),
                ))
        for child in ast.iter_child_nodes(node):
            _visit(child, loop_stack, fn_stack)

    _visit(tree, [], [])
    hits.sort(key=lambda item: (item[0], item[1]))
    return hits


def test_no_in_loop_memory_probes():
    """Rule E: zero live memory.room / shared_device_room / host_bytes_per_process calls inside loops."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _IN_LOOP_ROOM_EXEMPT_FILES or "/tests/" in rel or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if (
            "room" not in text
            and "shared_device_room" not in text
            and "host_bytes_per_process" not in text
        ):
            continue
        hits = scan_in_loop_memory_probes(text, rel)
        budget = _IN_LOOP_ROOM_RATCHET.get(rel, 0)
        if len(hits) > budget:
            for ln, probe, fn_chain, (lkind, lln), snippet in hits:
                violations.append(
                    f"{rel}:{ln} [{probe} in {fn_chain} inside {lkind}@L{lln}]: {snippet}"
                )

    assert not violations, (
        "GATE collective-no-in-loop-memory-probe (Rule E): got live memory/host room probe(s) "
        "inside a loop [" + " | ".join(violations) + "]; "
        "want ONE StagePlan (common.stage_plan.plan_stage_memory) or room snapshot hoisted "
        "outside the loop and threaded down via stage_plan / room_bytes; "
        "why mid-loop room probes add per-iteration collectives and drift across iterations."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================

def test_control_negative_collective_axes():
    sample = (
        "import jax\n"
        "from jax import lax\n"
        "def bad(x):\n"
        "    a = jax.lax.all_gather(x, 'y', axis=-1, tiled=True)\n"
        "    b = lax.all_gather(x, 'x', axis=-2, tiled=True)\n"
        "    c = jax.lax.all_to_all(x, 'x', split_axis=-1, concat_axis=0)\n"
        "    d = lax.all_to_all(x, 'x', -2, 1)\n"
        "    e = lax.psum_scatter(x, 'y', scatter_dimension=-1, tiled=True)\n"
        "    f = ordered_psum_scatter(x, 'y', scatter_dimension=-2, tiled=True)\n"
        "    return a, b, c, d, e, f\n"
        "def good(x):\n"
        "    a = jax.lax.all_gather(x, 'y', axis=1, tiled=True)\n"
        "    b = lax.all_to_all(x, 'x', split_axis=2, concat_axis=1)\n"
        "    c = lax.psum_scatter(x, 'y', scatter_dimension=1, tiled=True)\n"
        "    return a, b, c\n"
    )
    hits = scan_negative_collective_axes(sample, "src/gw/tangential_sample.py")
    assert [ln for ln, _, _ in hits] == [4, 5, 6, 7, 8, 9], hits


def test_control_bse_ordered_psum():
    bad = (
        "from jax import lax\n"
        "from lxkit import ordered_psum\n"
        "def matvec(x):\n"
        "    a = ordered_psum(x, 'x')\n"
        "    b = lax.psum(a, 'y')\n"
        "    c = lax.psum_scatter(b, 'x', scatter_dimension=1, tiled=True)\n"
        "    return c\n"
    )
    hits, uses_ordered = scan_raw_psum_in_bse_stack_matvec(bad, "src/bse/bse_stack_matvec.py")
    assert uses_ordered is True
    assert [ln for ln, _, _ in hits] == [5, 6], hits


def test_control_unagreed_memory_stats_branch():
    sample = (
        "import jax\n"
        "def bad_direct(dev, limit):\n"
        "    if (dev.memory_stats() or {}).get('bytes_in_use', 0) > limit:\n"
        "        return 'spill'\n"
        "    return 'keep'\n"
        "def bad_derived(dev, limit):\n"
        "    st = dev.memory_stats() or {}\n"
        "    free = st.get('bytes_limit', 0) - st.get('bytes_in_use', 0)\n"
        "    if free < limit:\n"
        "        return 'spill'\n"
        "    need_spill = free < limit\n"
        "    if need_spill:\n"
        "        return 'spill'\n"
        "    if not need_spill:\n"
        "        return 'stay'\n"
        "    if st and need_spill:\n"
        "        return 'spill'\n"
        "    while (dev.memory_stats() or {}).get('bytes_in_use', 0) > limit:\n"
        "        pass\n"
        "    return 'keep'\n"
        "def good_agreed_and_diag(dev, limit, log):\n"
        "    st = dev.memory_stats() or {}\n"
        "    if st:\n"
        "        _is_bfc = bool(enforced(st))\n"
        "    if _is_bfc:\n"
        "        x = 1\n"
        "    if st.get('peak_bytes_in_use') is not None:\n"
        "        log.info('peak')\n"
        "    free = st.get('bytes_limit', 0) - st.get('bytes_in_use', 0)\n"
        "    avail = agreed_chunk(free)\n"
        "    if avail < limit:\n"
        "        return 'spill'\n"
        "    return 'keep'\n"
    )
    hits = scan_unagreed_memory_stats_branches(sample, "src/gw/bad_mem.py")
    assert [ln for ln, _, _ in hits] == [3, 9, 12, 14, 16, 18], hits


def test_control_rank_gated_collectives():
    sample = (
        "import jax\n"
        "def bad_direct(x):\n"
        "    if jax.process_index() == 0:\n"
        "        return all_gather_processes(x)\n"
        "    if process_rank() != 0:\n"
        "        barrier('mismatch')\n"
        "    return x\n"
        "def bad_vars_and_inline(x):\n"
        "    rank, world = process_rank_world()\n"
        "    if world > 1:\n"
        "        y = agreed_chunk(4)  # OK: world is rank-uniform\n"
        "    if rank == 0:\n"
        "        z = agreed_card_bytes(None)\n"
        "    is_r0 = (rank == 0)\n"
        "    if is_r0:\n"
        "        broadcast_bytes(x, key='k')\n"
        "    else:\n"
        "        reduce_bytes_to_all(x, key='k', reduce=lambda r: r[0])\n"
        "    v = agreed_path_exists('p') if is_r0 else False\n"
        "    w = is_r0 and gather_to_host(x)\n"
        "    return y, z, v, w\n"
        "def good_symmetric(x):\n"
        "    rank, world = process_rank_world()\n"
        "    local_val = x if rank == 0 else 0\n"
        "    return all_gather_processes(local_val)\n"
    )
    hits = scan_rank_gated_collectives(sample, "src/gw/bad_rank_coll.py")
    assert [(ln, cn) for ln, cn, *_ in hits] == [
        (4, "all_gather_processes"),
        (6, "barrier"),
        (13, "agreed_card_bytes"),
        (16, "broadcast_bytes"),
        (18, "reduce_bytes_to_all"),
        (19, "agreed_path_exists"),
        (20, "gather_to_host"),
    ], hits


def test_control_in_loop_memory_probes():
    sample = (
        "from lxkit import memory as _lx_mem\n"
        "from common.gpu_utils import shared_device_room as _sdr, host_bytes_per_process as _hbp\n"
        "def bad_loops(xs):\n"
        "    for x in xs:\n"
        "        a = _lx_mem.room(bucketed=False)\n"
        "        b = _lx_mem.room_or_none(bucketed=False)\n"
        "        c = _sdr('stage')\n"
        "        d = _hbp(0.8)\n"
        "    while _lx_mem.room() > 0:\n"
        "        break\n"
        "    vals = [_lx_mem.room() for _ in xs]\n"
        "    return a, b, c, d, vals\n"
        "def good_hoisted(xs):\n"
        "    r0 = _lx_mem.room(bucketed=False)\n"
        "    h0 = _hbp(0.9)\n"
        "    s0 = _sdr('stage')\n"
        "    def room(n):\n"
        "        return n * 2\n"
        "    out = []\n"
        "    for x in xs:\n"
        "        out.append((r0, h0, s0, room(x)))\n"
        "    return out\n"
    )
    hits = scan_in_loop_memory_probes(sample, "src/gw/bad_loop_room.py")
    assert [(ln, probe) for ln, probe, *_ in hits] == [
        (5, "_lx_mem.room"),
        (6, "_lx_mem.room_or_none"),
        (7, "_sdr"),
        (8, "_hbp"),
        (9, "_lx_mem.room"),
        (11, "_lx_mem.room"),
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
