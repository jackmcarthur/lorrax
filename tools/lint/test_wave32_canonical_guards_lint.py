"""AST lint gate (Wave 32): permanent canonical-owner & invariant ratchets (Rules 10A–10E).

Pure-stdlib login-node gate (zero JAX, NumPy, h5py, or ``src`` imports) runnable
with plain ``python3 tools/lint/test_wave32_canonical_guards_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces eight structural invariants across ``src/`` and ``services/*/src/``
(all held at a strict 0 ratchet):

1. **Rule 10A — Zero blocking cross-rank memory/collective calls inside traced JAX bodies**:
   forbids calling ``<mem/lx>.room(...)``, ``room_cap_bytes``, ``shared_device_room``,
   ``host_bytes_per_process``, ``all_gather_processes``, ``process_allgather``,
   ``agreed_chunk``, ``agreed_chunks``, ``minimum_process_budget_gb``, ``barrier``,
   ``agreed_path_exists``, ``rank0_transaction``, ``rank0_read_payload``, or
   ``rank0_read`` inside ``@jit`` / ``@jax.jit`` / ``@cuda_lhs_jit`` / ``@shard_map`` /
   ``@*_jit``, direct traced wrappers (``jax.jit(f)``, ``cuda_lhs_jit(f)``,
   ``shard_map(...)(f)``, ``lax.{scan,fori_loop,while_loop,cond,switch}``, ``jax.vmap``),
   or intra-scope helpers called exclusively from traced siblings.
2. **Rule 10B.2 — Zero unbucketed live ``room`` / ``int(frac * room)`` in compiled-program cache keys**:
   intra-function taint flow from unbucketed live room sources into intra-module
   ``@lru_cache``/``@cache`` compiled builders or ``*cache*key*`` tuples, cleared
   only by sanctioned quantizer/cap/planner sanitizers.
3. **Rule 10C.1 — Single-owner canonical scratch-dir resolution**:
   forbids ``getattr(..., "_scratch_dir", ...)``, ``getattr(..., "_scratch", ...)``,
   direct ``._scratch_dir`` access, and ``def _resolve_*scratch_dir*`` outside
   the canonical owners (``collectives.py``, ``q_sweep.py``, ``_rank_local_scratch.py``,
   ``_slab_io_contig.py``, ``_slab_io_rank.py``).
4. **Rule 10C.2 — Single-owner canonical room helpers**:
   forbids ``def _agreed_room_bytes``, ``def _resolve_agreed_room_bytes``,
   ``def _remaining_room_bytes``, and ``def _room_cap_bytes`` outside
   ``services/lxkit/src/lxkit/memory.py`` and ``src/runtime/tiles.py``.
5. **Rule 10D — Logical band-edge provenance invariant (``b4_logical`` / ``b_id_4_user``)**:
   forbids writing mesh-padded ``.b4`` / ``.b4_chi`` / ``.b4_sigma`` / ``.b_id_4``
   into ``"b4"`` / ``"b4_chi"`` / ``"b4_sigma"`` provenance dicts or
   ``ArtifactIdentity`` / ``build_artifact_identity`` kwargs without a logical
   bound guard.
6. **Rule 10E.1 — Layout-guarded ``real_rows`` & ``leading_response_directions`` face strip**:
   outside ``services/distrib_la/``, every non-``None`` ``real_rows=`` passed to
   ``leading_eigenvectors`` / ``right_singular_vectors`` /
   ``leading_eigenvectors_above`` / ``retain_leading_eigenvectors`` /
   ``leading_response_directions`` must be an ``IfExp`` with strict face->``None``
   polarity or follow an early return on ``is_face(...)``; and
   ``leading_response_directions`` must strip ``real_rows`` under ``if is_face_stack(...):``
   before forwarding ``**fb_kwargs``.
7. **Rule 10E.2 — ``QDiskSpill`` prefetch/sweep discipline**:
   outside ``src/common/collectives.py`` and ``src/common/q_sweep.py``, any ``for``
   loop inside a ``QDiskSpill``/``QSpillBase``-handling function calling
   ``read_q_slice(...)`` / ``.read_q(...)`` must pair with ``.prefetch(...)``,
   ``staged_q_sweep``, or ``iter_q_spill_slots``.
8. **Rule 10E.3 — Multi-node KV locality in ``src/ffi/fft.py``**:
   every ``prewarm_*`` calling ``_register_prewarm_coordination(...)`` and
   ``seed_cubin_cache`` calling ``key_value_set*`` must call
   ``_cubin_cache_locality(...)``, include ``host_tag`` in the KV scope/key, and
   use ``eff_rank`` (``my_rank=eff_rank`` for prewarm coordination).
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Shared AST & repo helpers (pure stdlib)
# ---------------------------------------------------------------------------

_AST_CACHE: dict[tuple[str, int, int], tuple[str, ast.Module]] = {}


def _load_source_and_tree(path: Path, relpath: str) -> tuple[str, ast.Module]:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _AST_CACHE.get(key)
    if cached is not None:
        return cached
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=relpath)
    _AST_CACHE[key] = (text, tree)
    return text, tree


def _parse_or_use(source: str, relpath: str, tree: ast.Module | None = None) -> ast.Module:
    return tree if tree is not None else ast.parse(source, filename=relpath)


def _repo_sources(root: Path = ROOT) -> list[Path]:
    """List tracked + untracked non-ignored Python sources under ``src/`` and ``services/*/src/``."""
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
        text=True,
    ).splitlines()
    return [
        root / rel
        for rel in sorted(set(out))
        if rel.endswith(".py")
        and (rel.startswith("src/") or (rel.startswith("services/") and "/src/" in rel))
        and "/tests/" not in rel
        and "/bench/" not in rel
        and (root / rel).is_file()
    ]


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _iter_scope_stmts(stmts: list[ast.stmt]):
    """Yield statements in one lexical scope, descending into compound blocks but not nested defs/classes."""
    for s in stmts:
        yield s
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(s, attr, None)
            if isinstance(sub, list):
                yield from _iter_scope_stmts(sub)
        for h in getattr(s, "handlers", None) or ():
            yield from _iter_scope_stmts(h.body)


def _walk_without_nested_defs(node: ast.AST):
    """Yield AST nodes under ``node`` excluding nested ``FunctionDef``/``AsyncFunctionDef``/``ClassDef``."""
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield ch
        yield from _walk_without_nested_defs(ch)


def _stmt_header_nodes(stmt: ast.stmt):
    """Yield AST nodes in a statement's own expressions (excluding nested compound sub-blocks and defs)."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    skip_fields = {"body", "orelse", "finalbody", "handlers"}
    for field, value in ast.iter_fields(stmt):
        if field in skip_fields:
            continue
        if isinstance(value, ast.AST):
            yield value
            yield from _walk_without_nested_defs(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    yield item
                    yield from _walk_without_nested_defs(item)


def _target_names(node: ast.AST) -> list[str]:
    return [sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)]


# ---------------------------------------------------------------------------
# Rule 10A: Zero blocking cross-rank memory/collective calls inside traced JAX bodies
# ---------------------------------------------------------------------------

_BANNED_TRACED_CALLS = frozenset({
    "room_cap_bytes",
    "shared_device_room",
    "host_bytes_per_process",
    "all_gather_processes",
    "process_allgather",
    "agreed_chunk",
    "agreed_chunks",
    "minimum_process_budget_gb",
    "barrier",
    "agreed_path_exists",
    "rank0_transaction",
    "rank0_read_payload",
    "rank0_read",
})

_LAX_HOFS = frozenset({"scan", "fori_loop", "while_loop", "cond", "switch"})


def _is_traced_decorator(dec: ast.expr) -> bool:
    """True for ``@jit``, ``@jax.jit``, ``@cuda_lhs_jit``, ``@shard_map``, ``@*_jit``, or ``@partial(...)``."""
    if isinstance(dec, ast.Name):
        return dec.id in ("jit", "cuda_lhs_jit", "shard_map") or dec.id.endswith("_jit")
    if isinstance(dec, ast.Attribute):
        return dec.attr in ("jit", "cuda_lhs_jit", "shard_map") or dec.attr.endswith("_jit")
    if isinstance(dec, ast.Call):
        cn = _call_name(dec)
        if cn in ("jit", "cuda_lhs_jit", "shard_map") or cn.endswith("_jit"):
            return True
        if cn == "partial" and dec.args:
            return _is_traced_decorator(dec.args[0])
    return False


def _is_traced_wrapper_call(node: ast.Call) -> bool:
    """True for ``jax.jit(...)``, ``cuda_lhs_jit(...)``, ``*_jit(...)``, ``shard_map(...)(...)``, ``lax.scan(...)``, ``jax.vmap(...)``."""
    cn = _call_name(node)
    if cn in ("jit", "cuda_lhs_jit", "shard_map", "vmap") or cn.endswith("_jit"):
        return True
    if isinstance(node.func, ast.Call):
        inner_cn = _call_name(node.func)
        if inner_cn in ("shard_map", "jit", "cuda_lhs_jit", "vmap") or inner_cn.endswith("_jit"):
            return True
        if inner_cn == "partial" and node.func.args and _is_traced_decorator(node.func.args[0]):
            return True
    if cn in _LAX_HOFS:
        fn_u = ast.unparse(node.func)
        if fn_u in _LAX_HOFS or fn_u.startswith(("lax.", "jax.lax.")):
            return True
    return False


def _unwrap_callable_refs(expr: ast.expr) -> list[ast.expr]:
    """Extract direct callable expressions (names or lambdas), unwrapping ``partial(...)`` and tuples/lists."""
    if isinstance(expr, (ast.Name, ast.Lambda)):
        return [expr]
    if isinstance(expr, (ast.Tuple, ast.List)):
        out: list[ast.expr] = []
        for elt in expr.elts:
            out.extend(_unwrap_callable_refs(elt))
        return out
    if isinstance(expr, ast.Call) and _call_name(expr) == "partial" and expr.args:
        return _unwrap_callable_refs(expr.args[0])
    return []


def _traced_call_lambda_ids(call: ast.Call) -> set[int]:
    """Return ``id(lambda_node)`` for lambdas passed as traced callables to ``call``."""
    if not _is_traced_wrapper_call(call):
        return set()
    ids: set[int] = set()
    for a in call.args:
        for ref in _unwrap_callable_refs(a):
            if isinstance(ref, ast.Lambda):
                ids.add(id(ref))
    for kw in call.keywords:
        for ref in _unwrap_callable_refs(kw.value):
            if isinstance(ref, ast.Lambda):
                ids.add(id(ref))
    return ids


def _collect_scope_traced_defs(stmts: list[ast.stmt]) -> set[str]:
    """Identify intra-scope ``def``s traced via decorators, wrappers, or exclusive traced-sibling calls."""
    scope_stmts = list(_iter_scope_stmts(stmts))
    local_defs = {
        s.name: s for s in scope_stmts
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not local_defs:
        return set()

    traced: set[str] = {
        nm for nm, fn in local_defs.items()
        if any(_is_traced_decorator(d) for d in fn.decorator_list)
    }

    for s in scope_stmts:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in _walk_without_nested_defs(s):
            if isinstance(sub, ast.Call) and _is_traced_wrapper_call(sub):
                for a in sub.args:
                    for ref in _unwrap_callable_refs(a):
                        if isinstance(ref, ast.Name) and ref.id in local_defs:
                            traced.add(ref.id)
                for kw in sub.keywords:
                    for ref in _unwrap_callable_refs(kw.value):
                        if isinstance(ref, ast.Name) and ref.id in local_defs:
                            traced.add(ref.id)

    # Fixed-point propagation to intra-scope helper defs called exclusively from traced siblings.
    eager_called: set[str] = set()
    traced_called: set[str] = set()
    for s in scope_stmts:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            tgt = traced_called if s.name in traced else eager_called
            for sub in ast.walk(s):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local_defs:
                    tgt.add(sub.func.id)
        else:
            for sub in _walk_without_nested_defs(s):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local_defs:
                    eager_called.add(sub.func.id)

    changed = True
    while changed:
        changed = False
        for nm in list(local_defs):
            if nm not in traced and nm in traced_called and nm not in eager_called:
                traced.add(nm)
                changed = True
                for sub in ast.walk(local_defs[nm]):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local_defs:
                        traced_called.add(sub.func.id)

    return traced


def _banned_traced_call_label(node: ast.Call) -> str | None:
    cn = _call_name(node)
    if cn in _BANNED_TRACED_CALLS:
        return ast.unparse(node.func)
    if cn == "room" and isinstance(node.func, ast.Attribute):
        recv = ast.unparse(node.func.value).lower()
        if any(tok in recv for tok in ("mem", "lx")):
            return ast.unparse(node.func)
    return None


def scan_blocking_calls_in_traced(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10A: return ``[(lineno, fn_chain, call_label)]`` for blocking calls in traced JAX bodies."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.traced_depth = 0
            self.fn_stack: list[str] = []
            self.scope_traced: list[set[str]] = [_collect_scope_traced_defs(tree.body)]
            self.traced_lambdas: set[int] = set()

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            is_traced = (
                any(_is_traced_decorator(d) for d in node.decorator_list)
                or node.name in self.scope_traced[-1]
            )
            self.fn_stack.append(node.name)
            self.scope_traced.append(_collect_scope_traced_defs(node.body))
            if is_traced:
                self.traced_depth += 1
            for stmt in node.body:
                self.visit(stmt)
            if is_traced:
                self.traced_depth -= 1
            self.scope_traced.pop()
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Lambda(self, node: ast.Lambda) -> None:
            is_traced = id(node) in self.traced_lambdas
            if is_traced:
                self.traced_depth += 1
            self.visit(node.body)
            if is_traced:
                self.traced_depth -= 1

        def visit_Call(self, node: ast.Call) -> None:
            if self.traced_depth > 0:
                label = _banned_traced_call_label(node)
                if label is not None:
                    chain = ">".join(self.fn_stack) or "<module>"
                    hits.append((int(node.lineno), chain, label))
            lam_ids = _traced_call_lambda_ids(node)
            if lam_ids:
                self.traced_lambdas.update(lam_ids)
            self.generic_visit(node)
            if lam_ids:
                self.traced_lambdas.difference_update(lam_ids)

    _Visitor().visit(tree)
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule 10B.2: Zero unbucketed live room / int(frac * room) in compiled cache keys
# ---------------------------------------------------------------------------

_ROOM_SANITIZERS = frozenset({
    "bucket",
    "room_cap_bytes",
    "static_cap_bytes",
    "scaled_tile_bytes",
    "plan_room",
    "room_class",
    "tile_units",
    "tile_plan",
    "bit_length",
    "dyson_q_chunk",
    "dyson_panel_cap_bytes",
    "staged_batch_q_width",
    "choose_q_batch_width",
    "select_subtile_2d_grid",
    "decide_route",
    "plan",
})

_ROOM_SOURCE_CALLS = frozenset({
    "shared_device_room",
    "_agreed_room_bytes",
    "_resolve_agreed_room_bytes",
})


def _is_room_sanitizer_call(node: ast.Call) -> bool:
    cn = _call_name(node)
    return cn in _ROOM_SANITIZERS or cn.startswith("_quantize_") or cn.startswith("_bucket_")


def _is_cache_decorator(dec: ast.expr) -> bool:
    u = ast.unparse(dec)
    return (
        "lru_cache" in u
        or u in ("cache", "functools.cache")
        or (isinstance(dec, ast.Call) and _call_name(dec) in ("lru_cache", "cache"))
    )


def _fn_builds_compiled_program(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            cn = _call_name(sub)
            if cn in ("jit", "shard_map", "cuda_lhs_jit") or cn.endswith("_jit"):
                return True
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not fn:
            if any(_is_traced_decorator(d) for d in sub.decorator_list):
                return True
    return False


def _is_float_fraction_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, float) and 0.0 < node.value < 1.0


def _is_live_room_ident(name: str) -> bool:
    lo = name.lower()
    if "cap" in lo or "bucket" in lo or "quant" in lo:
        return False
    return "room" in lo or "free_bytes" in lo or "avail_bytes" in lo


def _expr_references_live_room(node: ast.AST, sanitized: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _is_room_sanitizer_call(sub):
            continue
        if isinstance(sub, ast.Name):
            if sub.id not in sanitized and _is_live_room_ident(sub.id):
                return True
        elif isinstance(sub, ast.Attribute) and _is_live_room_ident(sub.attr):
            return True
    return False


def _is_direct_room_source(node: ast.AST, sanitized: set[str]) -> bool:
    if isinstance(node, ast.Call):
        cn = _call_name(node)
        if cn in _ROOM_SOURCE_CALLS:
            return True
        if cn == "room":
            for kw in node.keywords:
                if kw.arg == "bucketed" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if (
            (_is_float_fraction_literal(node.left) and _expr_references_live_room(node.right, sanitized))
            or (_is_float_fraction_literal(node.right) and _expr_references_live_room(node.left, sanitized))
        ):
            return True
    return False


def _expr_is_room_tainted(node: ast.AST | None, tainted: set[str], sanitized: set[str]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Call):
        if _is_room_sanitizer_call(node):
            return False
        if _is_direct_room_source(node, sanitized):
            return True
        return any(_expr_is_room_tainted(a, tainted, sanitized) for a in node.args) or any(
            _expr_is_room_tainted(kw.value, tainted, sanitized) for kw in node.keywords
        )
    if _is_direct_room_source(node, sanitized):
        return True
    if isinstance(node, ast.Name):
        return node.id in tainted
    if isinstance(node, ast.Compare):
        return False
    if isinstance(node, ast.IfExp):
        return _expr_is_room_tainted(node.body, tainted, sanitized) or _expr_is_room_tainted(
            node.orelse, tainted, sanitized
        )
    return any(_expr_is_room_tainted(ch, tainted, sanitized) for ch in ast.iter_child_nodes(node))


def _expr_is_sanitized(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Call) and _is_room_sanitizer_call(node)


def scan_unbucketed_room_in_cache_keys(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10B.2: return ``[(lineno, fn_name, detail)]`` for unbucketed room taint reaching compiled cache keys."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    module_cached_builders: set[str] = set()
    class_cached_builders: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(_is_cache_decorator(d) for d in node.decorator_list) and _fn_builds_compiled_program(node):
                module_cached_builders.add(node.name)
        elif isinstance(node, ast.ClassDef):
            cset: set[str] = set()
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(_is_cache_decorator(d) for d in m.decorator_list) and _fn_builds_compiled_program(m):
                        cset.add(m.name)
            if cset:
                class_cached_builders[node.name] = cset

    def _scan_fn(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        outer_tainted: set[str],
        outer_sanitized: set[str],
        outer_cached: set[str],
        enclosing_class: str | None,
    ) -> None:
        local_cached = set(outer_cached)
        for s in _iter_scope_stmts(fn.body):
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(_is_cache_decorator(d) for d in s.decorator_list) and _fn_builds_compiled_program(s):
                    local_cached.add(s.name)

        params = {
            a.arg for a in (
                list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
                + ([fn.args.vararg] if fn.args.vararg else [])
                + ([fn.args.kwarg] if fn.args.kwarg else [])
            )
        }
        tainted = set(outer_tainted) - params
        sanitized = set(outer_sanitized) - params
        cls_builders = class_cached_builders.get(enclosing_class or "", set())

        def _check_expr_sinks(stmt: ast.stmt) -> None:
            for sub in _stmt_header_nodes(stmt):
                if not isinstance(sub, ast.Call):
                    continue
                is_sink = False
                if isinstance(sub.func, ast.Name) and sub.func.id in local_cached:
                    is_sink = True
                elif (
                    isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in ("self", "cls")
                    and sub.func.attr in cls_builders
                ):
                    is_sink = True
                if not is_sink:
                    continue
                sink_name = _call_name(sub)
                for a in sub.args:
                    if _expr_is_room_tainted(a, tainted, sanitized):
                        hits.append((
                            int(sub.lineno), fn.name,
                            f"unbucketed room passed to cached compiled builder {sink_name}({ast.unparse(a)[:60]})",
                        ))
                for kw in sub.keywords:
                    if _expr_is_room_tainted(kw.value, tainted, sanitized):
                        hits.append((
                            int(sub.lineno), fn.name,
                            f"unbucketed room passed to cached compiled builder {sink_name}({kw.arg}={ast.unparse(kw.value)[:60]})",
                        ))

        def _handle_assign(targets: list[ast.expr], value: ast.expr, lineno: int) -> None:
            val_tainted = _expr_is_room_tainted(value, tainted, sanitized)
            val_sanitized = _expr_is_sanitized(value)
            for tgt in targets:
                for nm in _target_names(tgt):
                    lo = nm.lower()
                    if "cache" in lo and "key" in lo and isinstance(value, ast.Tuple):
                        if any(_expr_is_room_tainted(e, tainted, sanitized) for e in value.elts):
                            hits.append((
                                int(lineno), fn.name,
                                f"unbucketed room in cache key tuple {nm} = {ast.unparse(value)[:70]}",
                            ))
                    if val_tainted:
                        tainted.add(nm)
                        sanitized.discard(nm)
                    else:
                        tainted.discard(nm)
                        if val_sanitized:
                            sanitized.add(nm)

        def _walk_stmts(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_fn(st, tainted, sanitized, local_cached, enclosing_class)
                    continue
                if isinstance(st, ast.ClassDef):
                    continue
                _check_expr_sinks(st)
                if isinstance(st, ast.Assign):
                    _handle_assign(st.targets, st.value, st.lineno)
                elif isinstance(st, ast.AnnAssign) and st.value is not None:
                    _handle_assign([st.target], st.value, st.lineno)
                for attr in ("body", "orelse", "finalbody"):
                    sub_block = getattr(st, attr, None)
                    if isinstance(sub_block, list):
                        _walk_stmts(sub_block)
                for h in getattr(st, "handlers", None) or ():
                    _walk_stmts(h.body)

        _walk_stmts(fn.body)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan_fn(node, set(), set(), module_cached_builders, None)
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_fn(m, set(), set(), module_cached_builders, node.name)

    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule 10C.1 & 10C.2: Single-owner canonical primitive enforcement
# ---------------------------------------------------------------------------

_SCRATCH_DIR_OWNERS = frozenset({
    "src/common/collectives.py",
    "src/common/q_sweep.py",
    "src/file_io/_rank_local_scratch.py",
    "src/file_io/_slab_io_contig.py",
    "src/file_io/_slab_io_rank.py",
})

_ROOM_HELPER_OWNERS = frozenset({
    "services/lxkit/src/lxkit/memory.py",
    "src/runtime/tiles.py",
})

_BANNED_ROOM_HELPER_DEFS = frozenset({
    "_agreed_room_bytes",
    "_resolve_agreed_room_bytes",
    "_remaining_room_bytes",
    "_room_cap_bytes",
})


def scan_scratch_dir_owner_violations(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str]]:
    """Rule 10C.1: forbid private ``_scratch_dir`` / ``_scratch`` probes & ``_resolve_*scratch_dir*`` outside owners."""
    if relpath in _SCRATCH_DIR_OWNERS:
        return []
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value in ("_scratch_dir", "_scratch"):
                hits.append((int(node.lineno), f"getattr(..., {node.args[1].value!r}, ...) — use common.collectives.resolve_scratch_dir / .scratch_dir"))
        elif isinstance(node, ast.Attribute) and node.attr == "_scratch_dir":
            hits.append((int(node.lineno), "direct ._scratch_dir access — use public .scratch_dir or resolve_scratch_dir()"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_resolve_") and "scratch_dir" in node.name:
                hits.append((int(node.lineno), f"def {node.name} — use canonical common.collectives.resolve_scratch_dir()"))
    return sorted(set(hits))


def scan_room_helper_owner_violations(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str]]:
    """Rule 10C.2: forbid re-implementing room helpers outside ``lxkit/memory.py`` and ``runtime/tiles.py``."""
    if relpath in _ROOM_HELPER_OWNERS:
        return []
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _BANNED_ROOM_HELPER_DEFS:
            hits.append((int(node.lineno), f"def {node.name} — use lxkit.memory.room_or_none / room_cap_bytes / runtime.tiles.static_cap_bytes"))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule 10D: Logical band-edge provenance invariant (b4_logical / b_id_4_user)
# ---------------------------------------------------------------------------

_BAND_EDGE_KEYS = frozenset({"b4", "b4_chi", "b4_sigma"})
_PADDED_EDGE_ATTRS = frozenset({"b4", "b4_chi", "b4_sigma", "b_id_4", "b_id_4_chi", "b_id_4_sigma"})
_LOGICAL_EDGE_GUARDS = (
    "b4_logical",
    "b_id_4_user",
    "b_id_4_chi_user",
    "b_id_4_sigma_user",
    "logical_top",
    "_logical_edge",
    "_b4_log",
    "want_b4_logical",
    "b4_raw",
    "b4_chi_val",
)
_IDENTITY_CTORS = frozenset({"ArtifactIdentity", "build_artifact_identity"})


def _token_has_logical_guard(name: str) -> bool:
    return any(name == g or name.startswith(g) for g in _LOGICAL_EDGE_GUARDS)


def _expr_has_logical_guard(expr: ast.AST, local_defs: dict[str, ast.expr]) -> bool:
    seen: set[str] = set()

    def _check(node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if _token_has_logical_guard(sub.id):
                    return True
                if sub.id in local_defs and sub.id not in seen:
                    seen.add(sub.id)
                    if _check(local_defs[sub.id]):
                        return True
            elif isinstance(sub, ast.Attribute):
                if _token_has_logical_guard(sub.attr):
                    return True
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if _token_has_logical_guard(sub.value):
                    return True
        return False

    return _check(expr)


def _expr_reads_padded_band_edge(expr: ast.AST, local_defs: dict[str, ast.expr]) -> bool:
    seen: set[str] = set()

    def _check(node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and sub.attr in _PADDED_EDGE_ATTRS:
                return True
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "getattr"
                and len(sub.args) >= 2
                and isinstance(sub.args[1], ast.Constant)
                and sub.args[1].value in _PADDED_EDGE_ATTRS
            ):
                return True
            if isinstance(sub, ast.Name) and sub.id in local_defs and sub.id not in seen:
                seen.add(sub.id)
                if _check(local_defs[sub.id]):
                    return True
        return False

    return _check(expr)


def scan_padded_band_edge_provenance(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10D: flag mesh-padded ``.b4``/``.b4_chi``/``.b4_sigma``/``.b_id_4`` in provenance dicts/identity calls without logical guard."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _scan_scope(stmts: list[ast.stmt], scope_name: str, outer_assigns: dict[str, ast.expr]) -> None:
        local_assigns = dict(outer_assigns)

        def _check_kv(key: str, val: ast.expr, lineno: int, ctx: str) -> None:
            if _expr_reads_padded_band_edge(val, local_assigns) and not _expr_has_logical_guard(val, local_assigns):
                hits.append((
                    int(lineno), scope_name,
                    f"{ctx} {key}={ast.unparse(val)[:70]} uses mesh-padded band edge without logical bound guard",
                ))

        def _walk(block: list[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_scope(st.body, st.name, local_assigns)
                    continue
                if isinstance(st, ast.ClassDef):
                    _scan_scope(st.body, st.name, {})
                    continue
                if isinstance(st, ast.Assign):
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            local_assigns[t.id] = st.value
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    local_assigns[st.target.id] = st.value
                for sub in _stmt_header_nodes(st):
                    if isinstance(sub, ast.Dict):
                        for k, v in zip(sub.keys, sub.values):
                            if isinstance(k, ast.Constant) and k.value in _BAND_EDGE_KEYS and v is not None:
                                _check_kv(str(k.value), v, getattr(v, "lineno", sub.lineno), "dict")
                    elif isinstance(sub, ast.Call) and _call_name(sub) in _IDENTITY_CTORS:
                        cn = _call_name(sub)
                        for kw in sub.keywords:
                            if kw.arg in _BAND_EDGE_KEYS:
                                _check_kv(kw.arg, kw.value, getattr(kw.value, "lineno", sub.lineno), cn)
                for attr in ("body", "orelse", "finalbody"):
                    sub_b = getattr(st, attr, None)
                    if isinstance(sub_b, list):
                        _walk(sub_b)
                for h in getattr(st, "handlers", None) or ():
                    _walk(h.body)

        _walk(stmts)

    _scan_scope(tree.body, "<module>", {})
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule 10E.1: Layout-guarded real_rows & leading_response_directions face strip
# ---------------------------------------------------------------------------

_REAL_ROWS_GUARDED_CALLS = frozenset({
    "leading_eigenvectors",
    "right_singular_vectors",
    "leading_eigenvectors_above",
    "retain_leading_eigenvectors",
})


def _is_none_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _test_checks_face_or_layout(test: ast.AST) -> bool:
    for sub in ast.walk(test):
        if isinstance(sub, ast.Call) and _call_name(sub) in ("is_face", "is_face_stack", "is_batch_layout"):
            return True
        if isinstance(sub, ast.Name):
            lo = sub.id.lower()
            if "face" in lo or "layout" in lo or "batch_mode" in lo:
                return True
        if isinstance(sub, ast.Attribute):
            lo = sub.attr.lower()
            if "face" in lo or "layout" in lo:
                return True
    return False


def _is_strict_face_to_none_ifexp(expr: ast.AST) -> bool:
    """True iff ``expr`` is an ``IfExp`` enforcing strict ``face -> None`` polarity."""
    if not isinstance(expr, ast.IfExp):
        return False
    if not _test_checks_face_or_layout(expr.test):
        return False
    # Form 1: None if <face_test> else <val> — test must NOT be `And` (could fall through to <val> on face).
    if _is_none_const(expr.body) and not _is_none_const(expr.orelse):
        return not (isinstance(expr.test, ast.BoolOp) and isinstance(expr.test.op, ast.And))
    # Form 2: <val> if <not_face_test> else None — test must NOT be `Or` (catches Fe 20^3 bug!).
    if _is_none_const(expr.orelse) and not _is_none_const(expr.body):
        return not (isinstance(expr.test, ast.BoolOp) and isinstance(expr.test.op, ast.Or))
    return False


def _if_early_returns_on_is_face(stmt: ast.If) -> bool:
    """True when ``if <...is_face(...)...>: return/raise``."""
    has_is_face = any(
        isinstance(sub, ast.Call) and _call_name(sub) in ("is_face", "is_face_stack")
        for sub in ast.walk(stmt.test)
    )
    if not has_is_face:
        return False
    return any(isinstance(b, (ast.Return, ast.Raise)) for b in stmt.body)


def scan_unguarded_real_rows(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10E.1: require strict face->None polarity on ``real_rows=`` outside ``services/distrib_la/``."""
    if relpath.startswith("services/distrib_la/"):
        return []
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _scan_fn(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        outer_assigns: dict[str, ast.expr],
        outer_early_face_return: bool,
    ) -> None:
        local_assigns = dict(outer_assigns)
        early_face_ret = outer_early_face_return

        def _walk(stmts: list[ast.stmt]) -> None:
            nonlocal early_face_ret
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_fn(st, local_assigns, early_face_ret)
                    continue
                if isinstance(st, ast.ClassDef):
                    continue
                if isinstance(st, ast.Assign):
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            local_assigns[t.id] = st.value
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    local_assigns[st.target.id] = st.value

                for sub in _stmt_header_nodes(st):
                    if not isinstance(sub, ast.Call):
                        continue
                    cn = _call_name(sub)
                    if cn not in _REAL_ROWS_GUARDED_CALLS:
                        continue
                    for kw in sub.keywords:
                        if kw.arg != "real_rows" or _is_none_const(kw.value):
                            continue
                        expr = kw.value
                        ok = _is_strict_face_to_none_ifexp(expr)
                        if not ok and isinstance(expr, ast.Name) and expr.id in local_assigns:
                            ok = _is_strict_face_to_none_ifexp(local_assigns[expr.id])
                        if not ok and early_face_ret:
                            ok = True
                        if not ok:
                            hits.append((
                                int(sub.lineno), fn.name,
                                f"{cn}(..., real_rows={ast.unparse(expr)[:60]}) lacks strict face->None guard",
                            ))

                if isinstance(st, ast.If) and _if_early_returns_on_is_face(st):
                    early_face_ret = True
                for attr in ("body", "orelse", "finalbody"):
                    sub_b = getattr(st, attr, None)
                    if isinstance(sub_b, list):
                        _walk(sub_b)
                for h in getattr(st, "handlers", None) or ():
                    _walk(h.body)

        _walk(fn.body)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan_fn(node, {}, False)
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_fn(m, {}, False)

    return sorted(set(hits))


def check_leading_response_directions_face_strip(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str]]:
    """Rule 10E.1b: assert ``leading_response_directions`` strips ``real_rows`` under ``is_face_stack(...)`` before ``**fb_kwargs``."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != "leading_response_directions":
            continue
        face_vars: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and any(
                isinstance(c, ast.Call) and _call_name(c) == "is_face_stack" for c in ast.walk(sub.value)
            ):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        face_vars.add(t.id)

        def _is_face_cond(expr: ast.AST) -> bool:
            return any(
                (isinstance(t, ast.Call) and _call_name(t) == "is_face_stack")
                or (isinstance(t, ast.Name) and t.id in face_vars)
                for t in ast.walk(expr)
            )

        def _is_strip_real_rows(expr: ast.AST) -> bool:
            for n in ast.walk(expr):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "pop"
                    and n.args
                    and isinstance(n.args[0], ast.Constant)
                    and n.args[0].value == "real_rows"
                ):
                    return True
                if (
                    isinstance(n, ast.Delete)
                    and any(
                        isinstance(t, ast.Subscript)
                        and isinstance(t.slice, ast.Constant)
                        and t.slice.value == "real_rows"
                        for t in n.targets
                    )
                ):
                    return True
            return False

        strip_lines: list[int] = []
        forward_lines: list[int] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.If) and _is_face_cond(sub.test):
                for b in sub.body:
                    if _is_strip_real_rows(b):
                        strip_lines.append(int(b.lineno))
            elif isinstance(sub, ast.IfExp) and _is_face_cond(sub.test) and _is_strip_real_rows(sub.body):
                strip_lines.append(int(sub.lineno))
            elif isinstance(sub, ast.Call) and _call_name(sub) == "leading_eigenvectors":
                if any(kw.arg is None for kw in sub.keywords):
                    forward_lines.append(int(sub.lineno))
        if not forward_lines:
            hits.append((int(node.lineno), "leading_response_directions missing leading_eigenvectors(..., **fb_kwargs) call"))
        elif not strip_lines or min(strip_lines) >= min(forward_lines):
            hits.append((
                int(min(forward_lines)),
                "leading_response_directions forwards **fb_kwargs without stripping 'real_rows' under `is_face_stack(...)` first",
            ))
    return hits


# ---------------------------------------------------------------------------
# Rule 10E.2: QDiskSpill prefetch/sweep discipline
# ---------------------------------------------------------------------------

_Q_SWEEP_OWNERS = frozenset({
    "src/common/collectives.py",
    "src/common/q_sweep.py",
})

_QSPILL_HANDLING_MARKERS = frozenset({
    "QDiskSpill",
    "QSpillBase",
    "QDiskSpillRowView",
    "is_disk_spill",
    "is_q_spill",
    "allocate_q_disk_spill",
    "as_q_spill_view",
})


def _fn_handles_qspill(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name) and sub.id in _QSPILL_HANDLING_MARKERS:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in _QSPILL_HANDLING_MARKERS:
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in _QSPILL_HANDLING_MARKERS:
            return True
        if isinstance(sub, ast.Call) and _call_name(sub) == "read_q_slice":
            return True
    return False


def _fn_has_q_prefetch_or_sweep(fn: ast.AST) -> bool:
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            cn = _call_name(sub)
            if cn in ("staged_q_sweep", "iter_q_spill_slots"):
                return True
            if isinstance(sub.func, ast.Attribute) and sub.func.attr == "prefetch":
                return True
    return False


def scan_qdiskspill_unprefetched_loops(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10E.2: flag ``for`` loops calling ``read_q_slice``/``.read_q`` in QDiskSpill functions without prefetch/sweep."""
    if relpath in _Q_SWEEP_OWNERS:
        return []
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not _fn_handles_qspill(fn):
            continue
        if _fn_has_q_prefetch_or_sweep(fn):
            continue
        for sub in _walk_without_nested_defs(fn):
            if not isinstance(sub, ast.For):
                continue
            for inner in _walk_without_nested_defs(sub):
                if not isinstance(inner, ast.Call):
                    continue
                cn = _call_name(inner)
                is_q_read = (
                    cn == "read_q_slice"
                    or (isinstance(inner.func, ast.Attribute) and inner.func.attr == "read_q")
                )
                if is_q_read:
                    hits.append((
                        int(inner.lineno), fn.name,
                        f"for-loop calls {ast.unparse(inner.func)}(...) without .prefetch(), staged_q_sweep, or iter_q_spill_slots",
                    ))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule 10E.3: Multi-node KV locality in src/ffi/fft.py
# ---------------------------------------------------------------------------

def _unpacked_locality_vars(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, str | None, str | None]:
    """Return ``(called_locality, eff_rank_var, host_tag_var)`` from ``_cubin_cache_locality(...)``."""
    called = False
    eff_rank_var: str | None = None
    host_tag_var: str | None = None
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call) and _call_name(sub) == "_cubin_cache_locality":
            called = True
        if (
            isinstance(sub, ast.Assign)
            and isinstance(sub.value, ast.Call)
            and _call_name(sub.value) == "_cubin_cache_locality"
        ):
            called = True
            for t in sub.targets:
                if isinstance(t, (ast.Tuple, ast.List)) and len(t.elts) >= 4:
                    if isinstance(t.elts[1], ast.Name):
                        eff_rank_var = t.elts[1].id
                    if isinstance(t.elts[3], ast.Name):
                        host_tag_var = t.elts[3].id
    return called, eff_rank_var, host_tag_var


def scan_ffi_kv_locality(source: str, relpath: str = "src/ffi/fft.py") -> list[tuple[int, str, str]]:
    """Rule 10E.3: enforce ``_cubin_cache_locality``, ``host_tag`` KV scoping, and ``eff_rank`` in ``src/ffi/fft.py``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        # Part A: prewarm_* calling _register_prewarm_coordination(...)
        if node.name.startswith("prewarm_"):
            reg_calls = [
                sub for sub in ast.walk(node)
                if isinstance(sub, ast.Call) and _call_name(sub) == "_register_prewarm_coordination"
            ]
            if not reg_calls:
                continue
            called, eff_rank_var, host_tag_var = _unpacked_locality_vars(node)
            want_rank = eff_rank_var or "eff_rank"
            want_tag = host_tag_var or "host_tag"
            if not called:
                hits.append((int(node.lineno), node.name, "calls _register_prewarm_coordination without _cubin_cache_locality(...)"))

            # Verify host_tag appears in scope assignment or directly in _register_prewarm_coordination scope arg.
            scope_assigns: dict[str, ast.expr] = {}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            scope_assigns[t.id] = sub.value
            for rc in reg_calls:
                # Check my_rank=eff_rank
                my_rank_kw = next((kw.value for kw in rc.keywords if kw.arg == "my_rank"), None)
                if not (isinstance(my_rank_kw, ast.Name) and my_rank_kw.id == want_rank):
                    hits.append((
                        int(rc.lineno), node.name,
                        f"_register_prewarm_coordination must pass my_rank={want_rank}",
                    ))
                # Check host_tag in scope/key expression
                scope_arg = rc.args[0] if rc.args else next((kw.value for kw in rc.keywords if kw.arg == "scope"), None)
                scope_exprs = [scope_arg] if scope_arg is not None else []
                if isinstance(scope_arg, ast.Name) and scope_arg.id in scope_assigns:
                    scope_exprs.append(scope_assigns[scope_arg.id])
                has_tag = any(
                    isinstance(n, ast.Name) and n.id == want_tag
                    for ex in scope_exprs
                    for n in ast.walk(ex)
                )
                if not has_tag:
                    hits.append((
                        int(rc.lineno), node.name,
                        f"_register_prewarm_coordination scope missing {want_tag} from _cubin_cache_locality(...)",
                    ))

        # Part B: seed_cubin_cache calling key_value_set*
        elif node.name == "seed_cubin_cache":
            kv_calls = [
                sub for sub in ast.walk(node)
                if isinstance(sub, ast.Call) and _call_name(sub).startswith("key_value_set")
            ]
            if not kv_calls:
                continue
            called, eff_rank_var, host_tag_var = _unpacked_locality_vars(node)
            want_rank = eff_rank_var or "eff_rank"
            want_tag = host_tag_var or "host_tag"
            if not called:
                hits.append((int(node.lineno), node.name, "calls key_value_set* without _cubin_cache_locality(...)"))

            local_assigns: dict[str, ast.expr] = {}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            local_assigns[t.id] = sub.value

            def _expr_uses_var(expr: ast.AST | None, target_var: str, seen: set[str] | None = None) -> bool:
                if expr is None:
                    return False
                seen = set() if seen is None else seen
                for sub in ast.walk(expr):
                    if isinstance(sub, ast.Name):
                        if sub.id == target_var:
                            return True
                        if sub.id in local_assigns and sub.id not in seen:
                            seen.add(sub.id)
                            if _expr_uses_var(local_assigns[sub.id], target_var, seen):
                                return True
                return False

            for kvc in kv_calls:
                key_arg = kvc.args[0] if kvc.args else next((kw.value for kw in kvc.keywords if kw.arg == "key"), None)
                if not _expr_uses_var(key_arg, want_tag):
                    hits.append((
                        int(kvc.lineno), node.name,
                        f"seed_cubin_cache KV key missing {want_tag} from _cubin_cache_locality(...)",
                    ))
            uses_eff_rank = any(
                isinstance(sub, ast.Compare)
                and any(isinstance(n, ast.Name) and n.id == want_rank for n in ast.walk(sub))
                for sub in ast.walk(node)
            )
            if not uses_eff_rank:
                hits.append((
                    int(node.lineno), node.name,
                    f"seed_cubin_cache must guard KV leadership with {want_rank} from _cubin_cache_locality(...)",
                ))

    return sorted(set(hits))


# ===========================================================================
# Repository-wide AST hygiene tests (strict 0 ratchets)
# ===========================================================================

def test_rule_10a_no_blocking_memory_or_collective_calls_in_traced_jax() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text, tree = _load_source_and_tree(path, rel)
        if not any(tok in text for tok in ("jit", "shard_map", "scan", "fori_loop", "while_loop", "cond", "switch", "vmap")):
            continue
        for ln, chain, label in scan_blocking_calls_in_traced(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln} ({chain}): {label}")
    assert not violations, (
        "GATE wave32-10a-traced-blocking-call: blocking cross-rank memory/collective call(s) "
        "inside traced JAX body [" + " | ".join(violations) + "]; "
        "want zero blocking memory/collective probes inside jit/shard_map/lax/vmap bodies; "
        "why host collectives inside traced bodies either deadlock on divergent trace cache hits or crash on Tracers; "
        "fix resolve room/caps/FS agreement outside JIT (or use runtime.tiles.static_cap_bytes)."
    )


def test_rule_10b2_no_unbucketed_room_in_compiled_cache_keys() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text, tree = _load_source_and_tree(path, rel)
        if "room" not in text and "free_bytes" not in text and "avail_bytes" not in text:
            continue
        for ln, fn, detail in scan_unbucketed_room_in_cache_keys(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln} ({fn}): {detail}")
    assert not violations, (
        "GATE wave32-10b2-unbucketed-room-cache-key: unbucketed live room flows into compiled cache key ["
        + " | ".join(violations) + "]; "
        "want power-of-2 bucketed caps via lxkit.memory.room_cap_bytes / runtime.tiles.static_cap_bytes / bucket(); "
        "why raw live room bytes churn every call and explode XLA compile caches; "
        "fix quantize/bucket room before passing to @lru_cache compiled builders or *cache*key* tuples."
    )


def test_rule_10c1_single_owner_scratch_dir() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _SCRATCH_DIR_OWNERS:
            continue
        text, tree = _load_source_and_tree(path, rel)
        if "_scratch" not in text and "scratch_dir" not in text:
            continue
        for ln, msg in scan_scratch_dir_owner_violations(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln}: {msg}")
    assert not violations, (
        "GATE wave32-10c1-scratch-dir-owner: private _scratch_dir / _scratch probe or duplicate resolver outside canonical owners ["
        + " | ".join(violations) + "]; "
        "want common.collectives.resolve_scratch_dir() or public QSpillBase.scratch_dir; "
        "fix delete duplicate resolver / private attribute probe and call resolve_scratch_dir()."
    )


def test_rule_10c2_single_owner_room_helpers() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _ROOM_HELPER_OWNERS:
            continue
        text, tree = _load_source_and_tree(path, rel)
        if "room_bytes" not in text and "room_cap_bytes" not in text:
            continue
        for ln, msg in scan_room_helper_owner_violations(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln}: {msg}")
    assert not violations, (
        "GATE wave32-10c2-room-helper-owner: duplicate room helper definition outside lxkit/memory.py and runtime/tiles.py ["
        + " | ".join(violations) + "]; "
        "want lxkit.memory.room_or_none / lxkit.memory.room_cap_bytes / runtime.tiles.static_cap_bytes; "
        "fix delete local _agreed_room_bytes/_remaining_room_bytes/_room_cap_bytes wrapper and call the canonical owner."
    )


def test_rule_10d_logical_band_edge_provenance() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text, tree = _load_source_and_tree(path, rel)
        if not any(k in text for k in ("b4", "ArtifactIdentity", "build_artifact_identity")):
            continue
        for ln, scope, detail in scan_padded_band_edge_provenance(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln} ({scope}): {detail}")
    assert not violations, (
        "GATE wave32-10d-logical-band-edge-provenance: mesh-padded band edge stored in provenance without logical guard ["
        + " | ".join(violations) + "]; "
        "want BandSlices.b4_logical / Meta.b_id_4_user / b_id_4_chi_user / b_id_4_sigma_user; "
        "why mesh-padded b4 varies with process count P and invalidates cross-P restarts; "
        "fix clamp or read the logical band edge before writing provenance."
    )


def test_rule_10e1_layout_guarded_real_rows() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    found_lrd = False
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("services/distrib_la/"):
            continue
        text, tree = _load_source_and_tree(path, rel)
        if "real_rows" in text:
            for ln, fn, detail in scan_unguarded_real_rows(text, rel, _tree=tree):
                violations.append(f"{rel}:{ln} ({fn}): {detail}")
        if "def leading_response_directions" in text:
            found_lrd = True
            for ln, detail in check_leading_response_directions_face_strip(text, rel, _tree=tree):
                violations.append(f"{rel}:{ln}: {detail}")
    assert found_lrd, "GATE wave32-10e1: could not locate def leading_response_directions in repo"
    assert not violations, (
        "GATE wave32-10e1-real-rows-layout-guard: unguarded real_rows on spectral direction call ["
        + " | ".join(violations) + "]; "
        "want strict face->None polarity (`None if is_face(W) else real`) or early return on is_face(), "
        "plus `if is_face_stack(mat): fb_kwargs.pop('real_rows', None)` inside leading_response_directions; "
        "why distrib_la raises ValueError when real_rows is passed on a 'face' stack (Fe 20^3 regression)."
    )


def test_rule_10e2_qdiskspill_prefetch_discipline() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _Q_SWEEP_OWNERS:
            continue
        text, tree = _load_source_and_tree(path, rel)
        if "read_q_slice" not in text and ".read_q(" not in text:
            continue
        for ln, fn, detail in scan_qdiskspill_unprefetched_loops(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln} ({fn}): {detail}")
    assert not violations, (
        "GATE wave32-10e2-qdiskspill-prefetch: synchronous QDiskSpill loop without prefetch/sweep ["
        + " | ".join(violations) + "]; "
        "want .prefetch(...), common.q_sweep.staged_q_sweep, or common.collectives.iter_q_spill_slots; "
        "fix overlap disk reads via staged_q_sweep / iter_q_spill_slots / explicit prefetch."
    )


def test_rule_10e3_ffi_fft_kv_locality() -> None:
    fft_path = ROOT / "src/ffi/fft.py"
    assert fft_path.is_file(), f"missing {fft_path}"
    text = fft_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename="src/ffi/fft.py")
    prewarm_count = sum(
        1 for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name.startswith("prewarm_")
        and any(isinstance(c, ast.Call) and _call_name(c) == "_register_prewarm_coordination" for c in ast.walk(n))
    )
    has_seed = any(isinstance(n, ast.FunctionDef) and n.name == "seed_cubin_cache" for n in ast.walk(tree))
    assert prewarm_count >= 4 and has_seed, (
        f"GATE wave32-10e3: expected >= 4 coordinated prewarm_* funcs and seed_cubin_cache in src/ffi/fft.py "
        f"(got prewarm_count={prewarm_count}, has_seed={has_seed})"
    )
    hits = scan_ffi_kv_locality(text, "src/ffi/fft.py")
    assert not hits, (
        "GATE wave32-10e3-ffi-kv-locality: multi-node KV locality violation in src/ffi/fft.py ["
        + " | ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits) + "]; "
        "want _cubin_cache_locality(...), host_tag in KV scope/key, and eff_rank (my_rank=eff_rank); "
        "why node-local /tmp caches deadlock or race across nodes without host_tag scoping and node-local rank."
    )


def scan_shard_data_subscript(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10F: ban direct subscript slicing on single-device ``shard.data`` buffers.

    Slicing ``shard.data[a:b]`` (or an alias ``sdata = shard.data; sdata[...]``)
    triggers single-device ``jax.lax.slice`` XLA compilations whose bounds often
    depend on rank-local valid extents (``vcnt``/``rows_n``), deadlocking
    cross-rank compile agreement on non-divisible dimensions (Fe 20^3 63217209).
    Callers must use ``file_io.slab_io.iter_device_shard_strips(...)`` or detach
    to host NumPy via ``np.asarray(shard.data)[...]`` / ``detach_host_array``.
    """
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _is_shard_data_attr(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "data"
            and isinstance(node.value, ast.Name)
            and node.value.id in ("shard", "sh", "s")
        )

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if "addressable_shards" not in source:
            continue
        # Only inspect functions that actually touch addressable_shards.
        has_addr = any(
            isinstance(n, ast.Attribute) and n.attr == "addressable_shards"
            for n in ast.walk(fn)
        )
        if not has_addr:
            continue
        aliases: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                if _is_shard_data_attr(node.value):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            aliases.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _is_shard_data_attr(node.value) and isinstance(node.target, ast.Name):
                    aliases.add(node.target.id)
        for node in ast.walk(fn):
            if not isinstance(node, ast.Subscript):
                continue
            val = node.value
            if _is_shard_data_attr(val):
                hits.append((
                    node.lineno,
                    fn.name,
                    f"direct subscript on {val.value.id}.data[...]; use iter_device_shard_strips or np.asarray(...)[...]",
                ))
            elif isinstance(val, ast.Name) and val.id in aliases:
                hits.append((
                    node.lineno,
                    fn.name,
                    f"direct subscript on shard.data alias {val.id}[...]; use iter_device_shard_strips or np.asarray(...)[...]",
                ))
    return sorted(set(hits))


def test_rule_10f_no_shard_data_direct_subscript() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text, tree = _load_source_and_tree(path, rel)
        if "addressable_shards" not in text:
            continue
        for ln, fn, detail in scan_shard_data_subscript(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln} ({fn}): {detail}")
    assert not violations, (
        "GATE wave32-10f-no-shard-data-subscript: direct JAX slicing on single-device shard.data ["
        + " | ".join(violations) + "]; "
        "want file_io.slab_io.iter_device_shard_strips(...) or np.asarray(shard.data)[...]; "
        "why rank-local slicing of shard.data compiles divergent jit_slice keys and deadlocks compile agreement."
    )


# ===========================================================================
# Synthetic positive & negative controls for EVERY rule (10A–10F)
# ===========================================================================

def test_control_rule_10a_traced_blocking_calls() -> None:
    bad = (
        "import jax\n"
        "from jax import lax, shard_map\n"
        "@jax.jit\n"
        "def bad_dec(x):\n"
        "    r = memory.room()\n"
        "    return x + r\n"
        "def bad_wrapped(x):\n"
        "    c = room_cap_bytes(0.1)\n"
        "    return x + c\n"
        "f_jit = jax.jit(bad_wrapped)\n"
        "def _traced_only_helper(x):\n"
        "    barrier('deadlock')\n"
        "    return x\n"
        "@cuda_lhs_jit\n"
        "def bad_via_helper(x):\n"
        "    return _traced_only_helper(x)\n"
        "def bad_scan_and_vmap(xs, x0):\n"
        "    def step(c, v):\n"
        "        _ = shared_device_room('scan')\n"
        "        return c + v, None\n"
        "    lax.scan(step, x0, xs)\n"
        "    jax.vmap(lambda z: z + agreed_chunk(10))(xs)\n"
        "    shard_map(mesh=m, in_specs=p, out_specs=p)(lambda z: rank0_read('a'))(x0)\n"
    )
    hits = scan_blocking_calls_in_traced(bad, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [5, 8, 12, 19, 22, 23], hits

    good = (
        "import jax\n"
        "from jax import lax\n"
        "def _shared_eager_helper(x):\n"
        "    barrier('ok_when_eager')\n"
        "    return x\n"
        "def caller(x):\n"
        "    r = memory.room()\n"
        "    cap = room_cap_bytes(0.1, room_bytes=r)\n"
        "    if agreed_path_exists('/tmp/x'):\n"
        "        _shared_eager_helper(x)\n"
        "    @jax.jit\n"
        "    def body(a):\n"
        "        return lax.optimization_barrier(a + cap)\n"
        "    return body(x)\n"
    )
    assert scan_blocking_calls_in_traced(good, "src/gw/example.py") == []


def test_control_rule_10b2_unbucketed_room_cache_keys() -> None:
    bad = (
        "from functools import lru_cache\n"
        "import jax\n"
        "@lru_cache(maxsize=8)\n"
        "def _prog(shape, cap):\n"
        "    return jax.jit(lambda x: x)\n"
        "def bad_caller_raw(x):\n"
        "    r = memory.room(bucketed=False)\n"
        "    return _prog(x.shape, r)(x)\n"
        "def bad_caller_frac(x, room_bytes):\n"
        "    cap = int(0.25 * room_bytes)\n"
        "    cache_key = (x.shape, cap)\n"
        "    return _prog(x.shape, cap)(x), cache_key\n"
        "def bad_caller_shared(x):\n"
        "    r = shared_device_room('stage')\n"
        "    return _prog(x.shape, r)(x)\n"
    )
    hits = scan_unbucketed_room_in_cache_keys(bad, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [8, 11, 12, 15], hits

    good = (
        "from functools import lru_cache\n"
        "import jax\n"
        "@lru_cache(maxsize=8)\n"
        "def _prog(shape, cap):\n"
        "    return jax.jit(lambda x: x)\n"
        "def good_caller(x):\n"
        "    r = memory.room(bucketed=False)\n"
        "    c1 = room_cap_bytes(0.25, room_bytes=r)\n"
        "    c2 = bucket(int(0.25 * r))\n"
        "    c3 = 1 << (r.bit_length() - 1)\n"
        "    c4 = static_cap_bytes(0.03)\n"
        "    cache_key = (x.shape, c1, c2, c3, c4)\n"
        "    return _prog(x.shape, c1)(x), cache_key\n"
    )
    assert scan_unbucketed_room_in_cache_keys(good, "src/gw/example.py") == []


def test_control_rule_10c1_and_10c2_single_owners() -> None:
    bad_scratch = (
        "def f(x):\n"
        "    a = getattr(x, '_scratch_dir', None)\n"
        "    b = getattr(x, '_scratch', None)\n"
        "    c = x._scratch_dir\n"
        "    return a, b, c\n"
        "def _resolve_disk_pole_scratch_dir(x):\n"
        "    return '/tmp'\n"
    )
    hits_s = scan_scratch_dir_owner_violations(bad_scratch, "src/gw/screening.py")
    assert [ln for ln, _ in hits_s] == [2, 3, 4, 6], hits_s
    assert scan_scratch_dir_owner_violations(bad_scratch, "src/common/collectives.py") == []
    assert scan_scratch_dir_owner_violations(bad_scratch, "src/common/q_sweep.py") == []
    assert scan_scratch_dir_owner_violations("d = resolve_scratch_dir(x)\ns = x.scratch_dir\n", "src/gw/screening.py") == []

    bad_room = (
        "def _agreed_room_bytes(): return 0\n"
        "def _resolve_agreed_room_bytes(): return 0\n"
        "def _remaining_room_bytes(): return 0\n"
        "def _room_cap_bytes(): return 0\n"
    )
    hits_r = scan_room_helper_owner_violations(bad_room, "src/gw/hartree.py")
    assert [ln for ln, _ in hits_r] == [1, 2, 3, 4], hits_r
    assert scan_room_helper_owner_violations(bad_room, "services/lxkit/src/lxkit/memory.py") == []
    assert scan_room_helper_owner_violations(bad_room, "src/runtime/tiles.py") == []


def test_control_rule_10d_logical_band_edge_provenance() -> None:
    bad = (
        "def write_prov(band_slices, meta):\n"
        "    d1 = {'b4': int(band_slices.b4), 'b4_chi': int(band_slices.b4_chi)}\n"
        "    d2 = {'b4_sigma': int(meta.b_id_4_sigma)}\n"
        "    id1 = ArtifactIdentity(b4=int(meta.b_id_4))\n"
        "    id2 = build_artifact_identity(b4_chi=band_slices.b4_chi)\n"
        "    return d1, d2, id1, id2\n"
    )
    hits = scan_padded_band_edge_provenance(bad, "src/gw/gw_init.py")
    assert len(hits) == 5, hits
    assert sorted(ln for ln, _, _ in hits) == [2, 2, 3, 4, 5], hits

    good = (
        "def write_prov(band_slices, meta, b4_raw, b4_chi_val):\n"
        "    d1 = {\n"
        "        'b4': (_b4_log_w := int(getattr(band_slices, 'b4_logical', 0) or band_slices.b4)),\n"
        "        'b4_chi': min(int(getattr(band_slices, 'b4_chi', 0) or band_slices.b4), _b4_log_w),\n"
        "        'b4_sigma': _logical_edge('b4_sigma', 'b_id_4_sigma_user', 'b_id_4_sigma'),\n"
        "    }\n"
        "    d2 = {'b4': b4_raw, 'b4_chi': int(b4_chi_val)}\n"
        "    id1 = ArtifactIdentity(b4=int(meta.b_id_4_user), b4_chi=int(meta.b_id_4_chi_user))\n"
        "    return d1, d2, id1\n"
    )
    assert scan_padded_band_edge_provenance(good, "src/gw/gw_init.py") == []


def test_control_rule_10e1_real_rows_layout_guard() -> None:
    bad = (
        "def bad_fe20(W, real, eigh_plan, column_extent):\n"
        "    # Exact Fe 20^3 regression: Or test lets face stack pass real_rows!\n"
        "    sr = real if (not is_face_stack(W) or real < W.shape[0]) else None\n"
        "    leading_eigenvectors(W, 4, eigh_plan=eigh_plan, column_extent=column_extent, real_rows=sr)\n"
        "    # And test on None-branch also leaks real on face stack!\n"
        "    sr2 = None if (is_face_stack(W) and real == W.shape[0]) else real\n"
        "    leading_eigenvectors(W, 4, eigh_plan=eigh_plan, column_extent=column_extent, real_rows=sr2)\n"
        "    # Unconditional real_rows\n"
        "    right_singular_vectors(W, 1e-6, eigh_plan=eigh_plan, column_extent=column_extent, real_rows=real)\n"
    )
    hits = scan_unguarded_real_rows(bad, "src/gw/tangential_directions.py")
    assert [ln for ln, _, _ in hits] == [4, 7, 9], hits

    good = (
        "def good_inline(W, real, eigh_plan, column_extent):\n"
        "    leading_eigenvectors(W, 4, eigh_plan=eigh_plan, column_extent=column_extent, real_rows=(None if is_face_stack(W) else real))\n"
        "    sr = real if (not is_face(W)) else None\n"
        "    leading_eigenvectors(W, 4, eigh_plan=eigh_plan, column_extent=column_extent, real_rows=sr)\n"
        "    right_singular_vectors(W, 1e-6, eigh_plan=eigh_plan, column_extent=column_extent, real_rows=None)\n"
        "def good_early_return(pairs, real, eigh_plan, column_extent):\n"
        "    if any(is_face(q) for q, _ in pairs):\n"
        "        return []\n"
        "    return leading_eigenvectors_above(p, t, 1e-3, real=real, eigh_plan=eigh_plan, column_extent=column_extent, real_rows=real)\n"
    )
    assert scan_unguarded_real_rows(good, "src/gw/tangential_directions.py") == []
    assert scan_unguarded_real_rows(bad, "services/distrib_la/src/distrib_la/polar.py") == []

    bad_lrd = (
        "def leading_response_directions(matrix, width, **kwargs):\n"
        "    fb_kwargs = dict(kwargs)\n"
        "    return distrib_la.leading_eigenvectors(matrix, width, **fb_kwargs)\n"
    )
    assert check_leading_response_directions_face_strip(bad_lrd, "src/gw/tangential_directions.py")
    good_lrd = (
        "def leading_response_directions(matrix, width, **kwargs):\n"
        "    fb_kwargs = dict(kwargs)\n"
        "    if is_face_stack(matrix):\n"
        "        fb_kwargs.pop('real_rows', None)\n"
        "    return distrib_la.leading_eigenvectors(matrix, width, **fb_kwargs)\n"
    )
    assert check_leading_response_directions_face_strip(good_lrd, "src/gw/tangential_directions.py") == []


def test_control_rule_10e2_qdiskspill_prefetch_discipline() -> None:
    bad = (
        "def bad_sync_loop(spill: QDiskSpill, nq: int):\n"
        "    for q in range(nq):\n"
        "        arr = spill.read_q(q)\n"
        "        arr2 = read_q_slice(spill, q)\n"
        "    return arr, arr2\n"
    )
    hits = scan_qdiskspill_unprefetched_loops(bad, "src/gw/w_dyson.py")
    assert [ln for ln, _, _ in hits] == [3, 4], hits
    assert scan_qdiskspill_unprefetched_loops(bad, "src/common/collectives.py") == []
    assert scan_qdiskspill_unprefetched_loops(bad, "src/common/q_sweep.py") == []

    good = (
        "def good_prefetch(spill: QDiskSpill, nq: int):\n"
        "    spill.prefetch(0)\n"
        "    for q in range(nq):\n"
        "        if q + 1 < nq:\n"
        "            spill.prefetch(q + 1)\n"
        "        arr = spill.read_q(q)\n"
        "    return arr\n"
        "def good_sweep(spill: QSpillBase, nq: int):\n"
        "    return staged_q_sweep(spill, nq)\n"
    )
    assert scan_qdiskspill_unprefetched_loops(good, "src/gw/w_dyson.py") == []


def test_control_rule_10e3_ffi_kv_locality() -> None:
    bad = (
        "def prewarm_demo(mesh, cdir):\n"
        "    scope = _prewarm_scope_digest('demo', 4)\n"
        "    _register_prewarm_coordination(scope, (0,), my_rank=jax.process_index())\n"
        "def seed_cubin_cache(store, cache):\n"
        "    seed_key = f'lorrax/seed/{store}'\n"
        "    if jax.process_index() == 0:\n"
        "        client.key_value_set_bytes(seed_key, b'1')\n"
    )
    hits = scan_ffi_kv_locality(bad, "src/ffi/fft.py")
    assert len(hits) == 6, hits

    good = (
        "def prewarm_demo(mesh, cdir):\n"
        "    _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)\n"
        "    scope = _prewarm_scope_digest('demo', 4, host_tag)\n"
        "    _register_prewarm_coordination(scope, (0,), my_rank=eff_rank)\n"
        "def seed_cubin_cache(store, cache):\n"
        "    _shared, eff_rank, _eff_world, host_tag = _cubin_cache_locality(cache)\n"
        "    digest = hashlib.sha256(f'{store}|{cache}{host_tag}'.encode()).hexdigest()\n"
        "    seed_key = f'lorrax/seed/{digest}/ready'\n"
        "    if eff_rank == 0:\n"
        "        client.key_value_set_bytes(seed_key, b'1')\n"
    )
    assert scan_ffi_kv_locality(good, "src/ffi/fft.py") == []


def test_control_rule_10f_no_shard_data_direct_subscript() -> None:
    bad = (
        "def bad_stream(arr, n):\n"
        "    for shard in arr.addressable_shards:\n"
        "        sdata = shard.data\n"
        "        a = sdata[:n]\n"
        "        b = shard.data[0:n]\n"
        "    return a, b\n"
    )
    hits = scan_shard_data_subscript(bad, "src/file_io/example.py")
    assert [ln for ln, _, _ in hits] == [4, 5], hits

    good = (
        "def good_stream(arr, n):\n"
        "    for shard in arr.addressable_shards:\n"
        "        for _, _, _, _, host_chunk in iter_device_shard_strips(shard.data, strip_cap_bytes=1024):\n"
        "            a = host_chunk[:n]\n"
        "        b = np.asarray(shard.data)[:n]\n"
        "    return a, b\n"
    )
    assert scan_shard_data_subscript(good, "src/file_io/example.py") == []


# ===========================================================================
# Standalone login-node runner (for tools/release_check.sh)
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
