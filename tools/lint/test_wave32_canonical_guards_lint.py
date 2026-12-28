"""AST lint gate (Wave 32–34): permanent canonical-owner & deadlock-guard ratchets (Rules 10A–10L).

Pure-stdlib login-node gate (zero JAX, NumPy, h5py, or ``src`` imports) runnable
with plain ``python3 tools/lint/test_wave32_canonical_guards_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces fourteen structural invariants across ``src/`` and ``services/*/src/``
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
9. **Rule 10F / 10H — No direct JAX subscript slicing on single-device shard buffers**:
   tracks arbitrary loop variable names in ``for <var> in <expr>.addressable_shards:``
   (plus ``addressable_shards[i].data`` and aliases) and forbids direct subscript on
   ``.addressable_data(...)[...]`` (detach first via ``np.asarray(...)`` /
   ``detach_host_array(...)`` / ``iter_device_shard_strips(...)``).
10. **Rule 10G — Stderr routing for control-plane & diagnostic prints**:
    forbids bare ``print(...)`` without explicit non-stdout ``file=`` (e.g.
    ``file=sys.stderr``) in ``broadcast.py``, ``jax_compile_cache.py``,
    ``collectives.py`` (``barrier`` / ``agree_io_error``), ``aot_memory.py``,
    ``jax_support.py``, and any ``print(...)`` containing ``[host control]``,
    ``LORRAX SANITY``, ``DEMOTED``, or ``WARNING [``; also bans ``print_fn=print``
    default on ``collectives.barrier``.
11. **Rule 10I — Symmetric eager Jacobi fallback & slotted ``compile_ahead``**:
    forbids rank-conditional eager ``if not bool(...)`` -> ``eigh_local_jacobi`` /
    ``_jacobi_repair_batch`` inside ``local_eigh.py`` and unslotted
    ``_pool().submit(lowered.compile)`` in ``jax_compile_cache.py``.
12. **Rule 10Jb — Agreed contiguous POSIX open**:
    forbids raw ``os.open(...)`` inside ``SlabContigHandle.__init__``.
13. **Rule 10K — Tangential budget baseline & ``peak.resident_increment`` accounting**:
    forbids passing ``self.price(row)`` against bare
    ``row['available_device_bytes_per_rank']`` (without ``+ self.baseline_bytes_per_rank``)
    into ``memory.admit(...)`` in ``tangential_recipe.py``, and forbids
    ``int(peak.total) - counted`` in ``sigma_synthesis_tau.py`` /
    ``sigma_tangential.py``.
14. **Rule 10L — Repo-wide collective async-I/O & thread-pool safety (Wave 34, replaces narrow 2-file 10Ja)**:
    scans ALL ``src/**/*.py`` and ``services/*/src/**/*.py``:
    - ``10L-a``: forbids asymmetric ``__exit__`` and ``@contextmanager`` ``finally:``
      blocks (``agree=(exc_type is None)``, ``suppress_error=(exc_type is not None)``,
      or ``if exc_type is None: ... agree_io_error(...)``).
    - ``10L-b``: forbids rank-local gating of ``agree_io_error`` /
      ``check_errors(agree=True)`` / ``agree_io`` on instance or local flags
      (``_err_surfaced``, ``_agreed_err_surfaced``, ``_read``, ``_closed``,
      ``_io_closed``, ``_released``, ``_already_agreed``, ``_fd``,
      ``already_agreed``, ``exc_seen``).
    - ``10L-c``: forbids ad-hoc ``ThreadPoolExecutor(...)`` outside the approved
      shared-pool singletons.
    - ``10L-d``: requires explicit ``scratch_dir=`` or ``explicit_path=`` on
      every ``RankLocalScratchFile(...)`` call outside ``tests/``.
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
    "panel_budget_bytes",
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


def _kw_value(node: ast.Call, name: str) -> ast.expr | None:
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_unsnapped_room_cap_call(node: ast.Call) -> bool:
    if _call_name(node) != "room_cap_bytes":
        return False
    snap_kw = _kw_value(node, "snap")
    return isinstance(snap_kw, ast.Constant) and snap_kw.value is False


def _is_room_sanitizer_call(node: ast.Call) -> bool:
    if _is_unsnapped_room_cap_call(node):
        return False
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
            bkw = _kw_value(node, "bucketed")
            if isinstance(bkw, ast.Constant) and bkw.value is False:
                return True
        if cn == "room_or_none":
            # room_or_none() defaults to bucketed=False; only explicit bucketed=True is quantized.
            bkw = _kw_value(node, "bucketed")
            if bkw is None or (isinstance(bkw, ast.Constant) and bkw.value is False):
                return True
        if _is_unsnapped_room_cap_call(node):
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
    "src/common/host_spill.py",
    "src/common/q_store.py",
    "src/common/q_sweep.py",
    "src/file_io/_disk_spill.py",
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
    "src/common/host_spill.py",
    "src/common/q_store.py",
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
    """Rules 10F & 10H: ban direct subscript slicing on ``shard.data`` or ``.addressable_data(...)``.

    Tracks arbitrary loop variable names in ``for <var> in <expr>.addressable_shards:``
    (including ``enumerate(...)``, comprehensions, and local shard-list aliases),
    direct ``.addressable_shards[i].data[...]``, ``shard.data`` aliases, and direct
    ``.addressable_data(...)[...]`` subscripts.

    Slicing single-device shard buffers in JAX triggers rank-local ``jax.lax.slice``
    compilations that deadlock cross-rank compile agreement (Fe 20^3 63217209).
    Callers must detach first via ``np.asarray(x.addressable_data(0))[...]``,
    ``detach_host_array(...)[...]``, or ``file_io.slab_io.iter_device_shard_strips(...)``.
    """
    if "addressable_shards" not in source and "addressable_data" not in source:
        return []
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _expr_has_addr_shards(expr: ast.AST) -> bool:
        for n in ast.walk(expr):
            if isinstance(n, ast.Attribute) and n.attr == "addressable_shards":
                return True
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "getattr"
                and len(n.args) >= 2
                and isinstance(n.args[1], ast.Constant)
                and n.args[1].value == "addressable_shards"
            ):
                return True
        return False

    def _is_addr_shards_elem(expr: ast.AST, shard_list_vars: set[str]) -> bool:
        if isinstance(expr, ast.Subscript):
            v = expr.value
            if isinstance(v, ast.Attribute) and v.attr == "addressable_shards":
                return True
            if isinstance(v, ast.Name) and v.id in shard_list_vars:
                return True
        return False

    def _is_addr_data_call(expr: ast.AST) -> bool:
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "addressable_data"
        )

    def _is_shard_data_expr(
        expr: ast.AST, shard_vars: set[str], shard_list_vars: set[str],
    ) -> str | None:
        if isinstance(expr, ast.Attribute) and expr.attr == "data":
            if isinstance(expr.value, ast.Name) and expr.value.id in shard_vars:
                return f"{expr.value.id}.data"
            if _is_addr_shards_elem(expr.value, shard_list_vars):
                return ast.unparse(expr)[:50]
        return None

    def _scan_scope(
        stmts: list[ast.stmt],
        scope_name: str,
        outer_shard_lists: set[str],
        outer_shard_vars: set[str],
        outer_aliases: set[str],
    ) -> None:
        shard_list_vars = set(outer_shard_lists)
        shard_vars = set(outer_shard_vars)
        aliases = set(outer_aliases)

        scope_stmts = list(_iter_scope_stmts(stmts))
        has_addr_shards = any(
            _expr_has_addr_shards(sub)
            for s in scope_stmts
            if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for sub in _stmt_header_nodes(s)
        )
        if has_addr_shards:
            shard_vars.update(("shard", "sh", "s"))

        # Pass 1: collect shard-list vars, arbitrary shard loop vars, and shard.data aliases in this scope.
        for s in scope_stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, ast.Assign):
                if _expr_has_addr_shards(s.value):
                    for tgt in s.targets:
                        if isinstance(tgt, ast.Name):
                            shard_list_vars.add(tgt.id)
                elif _is_addr_shards_elem(s.value, shard_list_vars):
                    for tgt in s.targets:
                        if isinstance(tgt, ast.Name):
                            shard_vars.add(tgt.id)
            elif isinstance(s, ast.AnnAssign) and s.value is not None and isinstance(s.target, ast.Name):
                if _expr_has_addr_shards(s.value):
                    shard_list_vars.add(s.target.id)
                elif _is_addr_shards_elem(s.value, shard_list_vars):
                    shard_vars.add(s.target.id)

        def _iter_matches_shards(it: ast.expr) -> bool:
            if _expr_has_addr_shards(it):
                return True
            if isinstance(it, ast.Name) and it.id in shard_list_vars:
                return True
            if isinstance(it, ast.Call):
                for a in it.args:
                    if _expr_has_addr_shards(a) or (isinstance(a, ast.Name) and a.id in shard_list_vars):
                        return True
            return False

        def _extract_loop_shard_targets(it: ast.expr, target: ast.expr) -> None:
            if (
                isinstance(it, ast.Call)
                and _call_name(it) == "enumerate"
                and isinstance(target, (ast.Tuple, ast.List))
                and len(target.elts) >= 2
            ):
                tgt = target.elts[1]
            else:
                tgt = target
            for nm in _target_names(tgt):
                if nm != "_":
                    shard_vars.add(nm)

        for s in scope_stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, ast.For) and _iter_matches_shards(s.iter):
                _extract_loop_shard_targets(s.iter, s.target)
            for sub in _stmt_header_nodes(s):
                if isinstance(sub, ast.comprehension) and _iter_matches_shards(sub.iter):
                    _extract_loop_shard_targets(sub.iter, sub.target)

        for s in scope_stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, ast.Assign):
                if _is_shard_data_expr(s.value, shard_vars, shard_list_vars) is not None:
                    for tgt in s.targets:
                        if isinstance(tgt, ast.Name):
                            aliases.add(tgt.id)
            elif isinstance(s, ast.AnnAssign) and s.value is not None and isinstance(s.target, ast.Name):
                if _is_shard_data_expr(s.value, shard_vars, shard_list_vars) is not None:
                    aliases.add(s.target.id)

        # Pass 2: flag direct subscripts on shard.data, shard.data aliases, or .addressable_data(...).
        for s in scope_stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _scan_scope(s.body, s.name, shard_list_vars, shard_vars, aliases)
                continue
            if isinstance(s, ast.ClassDef):
                _scan_scope(s.body, s.name, set(), set(), set())
                continue
            for sub in _stmt_header_nodes(s):
                if not isinstance(sub, ast.Subscript):
                    continue
                val = sub.value
                sd_lbl = _is_shard_data_expr(val, shard_vars, shard_list_vars)
                if sd_lbl is not None:
                    hits.append((
                        int(sub.lineno),
                        scope_name,
                        f"direct subscript on {sd_lbl}[...]; use iter_device_shard_strips or np.asarray(...)[...]",
                    ))
                elif isinstance(val, ast.Name) and val.id in aliases:
                    hits.append((
                        int(sub.lineno),
                        scope_name,
                        f"direct subscript on shard.data alias {val.id}[...]; use iter_device_shard_strips or np.asarray(...)[...]",
                    ))
                elif _is_addr_data_call(val):
                    hits.append((
                        int(sub.lineno),
                        scope_name,
                        f"direct subscript on {ast.unparse(val)[:50]}[...]; wrap in np.asarray(...)[...] or detach_host_array(...)[...]",
                    ))

    _scan_scope(tree.body, "<module>", set(), set(), set())
    return sorted(set(hits))


def test_rule_10f_no_shard_data_direct_subscript() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text, tree = _load_source_and_tree(path, rel)
        if "addressable_shards" not in text and "addressable_data" not in text:
            continue
        for ln, fn, detail in scan_shard_data_subscript(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln} ({fn}): {detail}")
    assert not violations, (
        "GATE wave33-10f-10h-no-shard-data-subscript: direct JAX slicing on single-device shard.data or .addressable_data(...) ["
        + " | ".join(violations) + "]; "
        "want file_io.slab_io.iter_device_shard_strips(...), np.asarray(x.addressable_data(0))[...], or detach_host_array(...)[...]; "
        "why rank-local slicing of device shard buffers compiles divergent jit_slice keys and deadlocks compile agreement."
    )


# ---------------------------------------------------------------------------
# Rule 10G: Stderr routing for control-plane & diagnostic prints
# ---------------------------------------------------------------------------

_STDERR_PRINT_OWNED_FILES = frozenset({
    "src/ffi/common/broadcast.py",
    "src/common/jax_compile_cache.py",
    "src/runtime/aot_memory.py",
    "src/runtime/jax_support.py",
})

_STDERR_PRINT_COLLECTIVES_FUNCS = frozenset({"barrier", "agree_io_error"})

_STDERR_BANNER_TOKENS = (
    "[host control]",
    "LORRAX SANITY",
    "DEMOTED",
    "WARNING [",
)


def _is_bare_print_ref(expr: ast.expr | None) -> bool:
    if isinstance(expr, ast.Name) and expr.id == "print":
        return True
    if (
        isinstance(expr, ast.Attribute)
        and expr.attr == "print"
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "builtins"
    ):
        return True
    return False


def _print_has_non_stdout_file(call: ast.Call) -> bool:
    file_kw = next((kw.value for kw in call.keywords if kw.arg == "file"), None)
    if file_kw is None:
        return False
    if isinstance(file_kw, ast.Constant) and file_kw.value is None:
        return False
    u = ast.unparse(file_kw).strip()
    if u in ("None", "sys.stdout", "stdout", "sys.__stdout__", "__stdout__"):
        return False
    return True


def _print_banner_token(call: ast.Call) -> str | None:
    parts: list[str] = []
    for arg in call.args:
        arg_parts: list[str] = []
        for sub in ast.walk(arg):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                arg_parts.append(sub.value)
        joined = "".join(arg_parts)
        parts.extend(arg_parts)
        if joined:
            parts.append(joined)
    for tok in _STDERR_BANNER_TOKENS:
        if any(tok in p for p in parts):
            return tok
    return None


def scan_stderr_diagnostic_prints(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10G: enforce non-stdout ``file=`` on control-plane & diagnostic prints and ``barrier`` default."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _scan_scope(stmts: list[ast.stmt], scope_name: str, in_collectives_target: bool) -> None:
        for st in _iter_scope_stmts(stmts):
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if relpath == "src/common/collectives.py" and st.name == "barrier":
                    pos_args = list(st.args.posonlyargs) + list(st.args.args)
                    pad = len(pos_args) - len(st.args.defaults)
                    for idx, arg in enumerate(pos_args):
                        if arg.arg == "print_fn" and idx >= pad:
                            if _is_bare_print_ref(st.args.defaults[idx - pad]):
                                hits.append((
                                    int(st.lineno),
                                    "barrier",
                                    "barrier() default print_fn=print writes to stdout (silenced by ProductionStdout); route default to sys.stderr",
                                ))
                    for arg, dflt in zip(st.args.kwonlyargs, st.args.kw_defaults):
                        if arg.arg == "print_fn" and _is_bare_print_ref(dflt):
                            hits.append((
                                int(st.lineno),
                                "barrier",
                                "barrier() default print_fn=print writes to stdout (silenced by ProductionStdout); route default to sys.stderr",
                            ))
                child_coll = in_collectives_target or (
                    relpath == "src/common/collectives.py"
                    and st.name in _STDERR_PRINT_COLLECTIVES_FUNCS
                )
                _scan_scope(st.body, st.name, child_coll)
                continue
            if isinstance(st, ast.ClassDef):
                _scan_scope(st.body, st.name, False)
                continue
            for sub in _stmt_header_nodes(st):
                if not isinstance(sub, ast.Call) or not _is_bare_print_ref(sub.func):
                    continue
                if _print_has_non_stdout_file(sub):
                    continue
                if relpath in _STDERR_PRINT_OWNED_FILES or in_collectives_target:
                    hits.append((
                        int(sub.lineno),
                        scope_name,
                        "bare print(...) without explicit non-stdout file= (e.g. file=sys.stderr)",
                    ))
                else:
                    tok = _print_banner_token(sub)
                    if tok is not None:
                        hits.append((
                            int(sub.lineno),
                            scope_name,
                            f"diagnostic print containing {tok!r} without explicit non-stdout file= (e.g. file=sys.stderr)",
                        ))

    _scan_scope(tree.body, "<module>", False)
    return sorted(set(hits))


def test_rule_10g_stderr_diagnostic_prints() -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"
    violations: list[str] = []
    saw_barrier = False
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text, tree = _load_source_and_tree(path, rel)
        if rel == "src/common/collectives.py" and "def barrier(" in text:
            saw_barrier = True
        if (
            rel not in _STDERR_PRINT_OWNED_FILES
            and rel != "src/common/collectives.py"
            and "print(" not in text
        ):
            continue
        for ln, fn, detail in scan_stderr_diagnostic_prints(text, rel, _tree=tree):
            violations.append(f"{rel}:{ln} ({fn}): {detail}")
    assert saw_barrier, "GATE wave33-10g: could not locate def barrier in src/common/collectives.py"
    assert not violations, (
        "GATE wave33-10g-stderr-diagnostic-prints: control-plane or diagnostic print routes to stdout ["
        + " | ".join(violations) + "]; "
        "want file=sys.stderr (or explicit non-stdout file=) and non-stdout default print_fn on barrier(); "
        "why ProductionStdout redirects sys.stdout to /dev/null on ranks, hiding deadlock heartbeats and demotions."
    )


# ---------------------------------------------------------------------------
# Rule 10I: Symmetric eager Jacobi fallback & slotted compile_ahead
# ---------------------------------------------------------------------------

def scan_local_eigh_rank_conditional_jacobi(
    source: str,
    relpath: str = "services/distrib_la/src/distrib_la/local_eigh.py",
    *,
    _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10Ia: ban rank-conditional eager ``if not bool(...)`` -> Jacobi fallback in ``local_eigh.py``."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []
    _JACOBI_CALLS = ("eigh_local_jacobi", "_jacobi_repair_batch")

    def _has_jacobi_call(node: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Call) and _call_name(n) in _JACOBI_CALLS
            for n in ast.walk(node)
        )

    def _test_calls_bool(test: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "bool"
            for n in ast.walk(test)
        )

    def _test_checks_tracer(test: ast.AST) -> bool:
        for n in ast.walk(test):
            if isinstance(n, ast.Call) and _call_name(n) == "isinstance":
                if any("Tracer" in ast.unparse(a) for a in n.args[1:]):
                    return True
        return False

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not _has_jacobi_call(fn):
            continue
        for st in _iter_scope_stmts(fn.body):
            if not isinstance(st, ast.If):
                continue
            if _test_calls_bool(st.test):
                hits.append((
                    int(st.lineno),
                    fn.name,
                    f"rank-conditional `if {ast.unparse(st.test)[:50]}:` inside Jacobi fallback function; route eager calls symmetrically through a cached lax.cond JIT",
                ))
            elif _test_checks_tracer(st.test):
                direct_in_body = any(
                    isinstance(c, ast.Call) and _call_name(c) in _JACOBI_CALLS
                    for b in st.body
                    for c in ast.walk(b)
                )
                has_cond_in_body = any(
                    isinstance(c, ast.Call) and _call_name(c) == "cond"
                    for b in st.body
                    for c in ast.walk(b)
                )
                if direct_in_body and not has_cond_in_body:
                    hits.append((
                        int(st.lineno),
                        fn.name,
                        "eager non-Tracer branch directly invokes eigh_local_jacobi/_jacobi_repair_batch without symmetric lax.cond JIT",
                    ))
    return sorted(set(hits))


def scan_compile_ahead_unslotted_submit(
    source: str,
    relpath: str = "src/common/jax_compile_cache.py",
    *,
    _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10Ib: ban unslotted ``_pool().submit(lowered.compile)`` in ``jax_compile_cache.py``."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _scan_scope(stmts: list[ast.stmt], scope_name: str) -> None:
        for st in _iter_scope_stmts(stmts):
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _scan_scope(st.body, st.name)
                continue
            if isinstance(st, ast.ClassDef):
                _scan_scope(st.body, st.name)
                continue
            for sub in _stmt_header_nodes(st):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "submit"
                    and sub.args
                ):
                    arg0 = sub.args[0]
                    is_raw_compile = isinstance(arg0, ast.Attribute) and arg0.attr == "compile"
                    is_unslotted_in_ahead = (
                        scope_name == "compile_ahead"
                        and not (isinstance(arg0, ast.Name) and arg0.id == "_compile_in_slot")
                    )
                    if is_raw_compile or is_unslotted_in_ahead:
                        hits.append((
                            int(sub.lineno),
                            scope_name,
                            f"unslotted background submit({ast.unparse(arg0)[:60]}) races on _compile_sequence; compile synchronously when module is None or submit _compile_in_slot",
                        ))

    _scan_scope(tree.body, "<module>")
    return sorted(set(hits))


def test_rule_10i_eager_jacobi_and_compile_ahead_safety() -> None:
    le_path = ROOT / "services/distrib_la/src/distrib_la/local_eigh.py"
    jcc_path = ROOT / "src/common/jax_compile_cache.py"
    assert le_path.is_file(), f"missing {le_path}"
    assert jcc_path.is_file(), f"missing {jcc_path}"
    le_text, le_tree = _load_source_and_tree(le_path, "services/distrib_la/src/distrib_la/local_eigh.py")
    jcc_text, jcc_tree = _load_source_and_tree(jcc_path, "src/common/jax_compile_cache.py")
    violations: list[str] = []
    for ln, fn, msg in scan_local_eigh_rank_conditional_jacobi(le_text, _tree=le_tree):
        violations.append(f"services/distrib_la/src/distrib_la/local_eigh.py:{ln} ({fn}): {msg}")
    for ln, fn, msg in scan_compile_ahead_unslotted_submit(jcc_text, _tree=jcc_tree):
        violations.append(f"src/common/jax_compile_cache.py:{ln} ({fn}): {msg}")
    assert not violations, (
        "GATE wave33-10i-jacobi-and-compile-ahead: compile-sequence divergence hazard ["
        + " | ".join(violations) + "]; "
        "want symmetric lax.cond JIT for eager Jacobi retry and synchronous compile when module is None."
    )


# ---------------------------------------------------------------------------
# Rule 10J: Collective I/O error gating & SlabContigHandle agreed open
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Rule 10Jb & Rule 10L: Repo-wide collective async-I/O, thread-pool & scratch guards
# ---------------------------------------------------------------------------

_RANK_LOCAL_GATE_ATTRS = frozenset({
    "_err_surfaced",
    "_agreed_err_surfaced",
    "_read",
    "_closed",
    "_io_closed",
    "_released",
    "_already_agreed",
    "_fd",
})

_RANK_LOCAL_GATE_NAMES = frozenset({
    "already_agreed",
    "exc_seen",
    "err_surfaced",
    "agreed_err_surfaced",
    "was_closed",
})

_APPROVED_THREAD_POOL_FILES = frozenset({
    "src/file_io/_rank_local_scratch.py",
    "src/common/host_spill.py",
    "src/gw/minimax_screening.py",
    "src/common/jax_compile_cache.py",
    "services/lxkit/src/lxkit/native_provider.py",
    "services/minimax/src/minimax/uniform_rule.py",
    "src/ffi/fft.py",
})

# Legacy unowned close() method awaiting CollectiveIOGuard migration.
_RULE_10LB_LEGACY_WAIVERS = frozenset({
    ("src/file_io/slab_io.py", "close"),
})


def _is_self_attr_in(node: ast.AST, attrs: frozenset[str] | tuple[str, ...]) -> str | None:
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr in attrs
    ):
        return f"self.{node.attr}"
    return None


def _is_agree_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id in ("agree", "do_agree", "agree_errors"):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "bool"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in ("agree", "do_agree", "agree_errors")
    ):
        return True
    return False


def _test_rank_local_gate_flag(node: ast.AST) -> str | None:
    """Return the rank-local flag name if ``node`` can skip collective agreement."""
    direct = _is_self_attr_in(node, _RANK_LOCAL_GATE_ATTRS)
    if direct is not None:
        return direct
    if isinstance(node, ast.Name) and node.id in _RANK_LOCAL_GATE_NAMES:
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _test_rank_local_gate_flag(node.operand)
    if isinstance(node, ast.Compare):
        left = _test_rank_local_gate_flag(node.left)
        if left is not None:
            return left
        for comp in node.comparators:
            found = _test_rank_local_gate_flag(comp)
            if found is not None:
                return found
        return None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        for v in node.values:
            flag = _test_rank_local_gate_flag(v)
            if flag is not None:
                return flag
        return None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        if any(_is_agree_expr(v) for v in node.values):
            return None
        for v in node.values:
            flag = _test_rank_local_gate_flag(v)
            if flag is not None:
                return flag
        return None
    return None


def _collective_io_error_call_label(call: ast.Call) -> str | None:
    cn = _call_name(call)
    if cn in ("agree_io_error", "_agree_io_error"):
        return f"{cn}(...)"
    if cn == "agree_io" and isinstance(call.func, ast.Attribute):
        return f"{ast.unparse(call.func)}(...)"
    if cn == "check_errors" and isinstance(call.func, ast.Attribute):
        agree_kw = next((kw.value for kw in call.keywords if kw.arg == "agree"), None)
        if isinstance(agree_kw, ast.Constant) and agree_kw.value is False:
            return None
        return ast.unparse(call)[:60]
    return None


def _expr_references_names(expr: ast.AST, names: set[str]) -> bool:
    return any(isinstance(sub, ast.Name) and sub.id in names for sub in ast.walk(expr))


def _is_contextmanager_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any("contextmanager" in ast.unparse(d) for d in fn.decorator_list)


def scan_asymmetric_context_exit(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10L-a: forbid asymmetric ``__exit__`` and ``@contextmanager`` ``finally:`` blocks."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _scan_exit_block(
        stmts: list[ast.stmt], scope_name: str, exc_names: set[str],
    ) -> None:
        # 1. Ban agree=(exc_type is None) / suppress_error=(exc_type is not None) kwargs.
        for st in _iter_scope_stmts(stmts):
            for sub in _stmt_header_nodes(st):
                if not isinstance(sub, ast.Call):
                    continue
                for kw in sub.keywords:
                    if kw.arg in ("agree", "agree_errors", "suppress_error", "suppress_worker_err"):
                        if _expr_references_names(kw.value, exc_names):
                            hits.append((
                                int(sub.lineno),
                                scope_name,
                                f"asymmetric {kw.arg}={ast.unparse(kw.value)[:50]} in context exit; "
                                "pass context_error=exc so every rank enters collective agreement",
                            ))

        # 2. Ban gating agree_io_error / check_errors(agree=True) / agree_io on exc_type / exc.
        def _walk(block: list[ast.stmt], gated_by: str | None) -> None:
            early_gate = gated_by
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if early_gate is not None:
                    for sub in _stmt_header_nodes(st):
                        if isinstance(sub, ast.Call):
                            lbl = _collective_io_error_call_label(sub)
                            if lbl is not None:
                                hits.append((
                                    int(sub.lineno),
                                    scope_name,
                                    f"{lbl} gated on exception state `{early_gate}` in context exit; "
                                    "all ranks must participate in collective agreement",
                                ))
                if isinstance(st, ast.If):
                    cond = ast.unparse(st.test)[:50] if _expr_references_names(st.test, exc_names) else None
                    branch_gate = cond or early_gate
                    _walk(st.body, branch_gate)
                    _walk(st.orelse, branch_gate if cond is not None else early_gate)
                    if cond is not None and any(isinstance(b, (ast.Return, ast.Raise)) for b in st.body):
                        early_gate = cond
                else:
                    for attr in ("body", "orelse", "finalbody"):
                        sub_b = getattr(st, attr, None)
                        if isinstance(sub_b, list):
                            _walk(sub_b, early_gate)
                    for h in getattr(st, "handlers", None) or ():
                        _walk(h.body, early_gate)

        _walk(stmts, None)

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        base_exc = {"exc_type", "exc_val", "exc_seen", "had_exc", "ctx_exc"}
        if node.name == "__exit__":
            exc_names = set(base_exc)
            pos = [a.arg for a in node.args.args]
            if len(pos) >= 2:
                exc_names.add(pos[1])
            if len(pos) >= 3:
                exc_names.add(pos[2])
            if node.args.vararg is not None:
                exc_names.add(node.args.vararg.arg)
            _scan_exit_block(node.body, "__exit__", exc_names)
        elif _is_contextmanager_fn(node):
            for st in _iter_scope_stmts(node.body):
                if isinstance(st, ast.Try) and st.finalbody:
                    exc_names = set(base_exc)
                    for h in st.handlers:
                        if h.name:
                            exc_names.add(h.name)
                        for hst in _iter_scope_stmts(h.body):
                            if isinstance(hst, ast.Assign):
                                for t in hst.targets:
                                    exc_names.update(_target_names(t))
                            elif isinstance(hst, ast.AnnAssign):
                                exc_names.update(_target_names(hst.target))
                    _scan_exit_block(st.finalbody, f"{node.name}:finally", exc_names)

    return sorted(set(hits))


def scan_rank_local_io_error_gating(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10L-b: repo-wide ban on gating collective I/O agreement on rank-local flags."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _walk_block(stmts: list[ast.stmt], scope_name: str, gated_by: str | None) -> None:
        if (relpath, scope_name) in _RULE_10LB_LEGACY_WAIVERS:
            return
        early_gate = gated_by
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_block(st.body, st.name, None)
                continue
            if isinstance(st, ast.ClassDef):
                _walk_block(st.body, st.name, None)
                continue
            if early_gate is not None:
                for sub in _stmt_header_nodes(st):
                    if isinstance(sub, ast.Call):
                        lbl = _collective_io_error_call_label(sub)
                        if lbl is not None:
                            hits.append((
                                int(sub.lineno),
                                scope_name,
                                f"{lbl} gated on rank-local {early_gate}; collective error agreement must run on every rank",
                            ))
            if isinstance(st, ast.If):
                flag = _test_rank_local_gate_flag(st.test)
                branch_gate = flag or early_gate
                _walk_block(st.body, scope_name, branch_gate)
                _walk_block(st.orelse, scope_name, branch_gate if flag is not None else early_gate)
                if flag is not None and any(isinstance(b, ast.Return) for b in st.body):
                    early_gate = flag
            else:
                for attr in ("body", "orelse", "finalbody"):
                    sub_b = getattr(st, attr, None)
                    if isinstance(sub_b, list):
                        _walk_block(sub_b, scope_name, early_gate)
                for h in getattr(st, "handlers", None) or ():
                    _walk_block(h.body, scope_name, early_gate)

    _walk_block(tree.body, "<module>", None)
    return sorted(set(hits))


def scan_adhoc_thread_pool_executors(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str]]:
    """Rule 10L-c: forbid ad-hoc ``ThreadPoolExecutor(...)`` outside approved shared-pool singletons."""
    if relpath in _APPROVED_THREAD_POOL_FILES:
        return []
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "ThreadPoolExecutor":
            hits.append((
                int(node.lineno),
                "ad-hoc ThreadPoolExecutor(...) outside approved shared pools; "
                "use SerialLane(_get_shared_io_pool), _get_shared_stripe_pool(), or collectives._host_pool_map",
            ))
    return sorted(set(hits))


def scan_rank_local_scratch_explicit_dir(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str]]:
    """Rule 10L-d: require explicit ``scratch_dir=`` or ``explicit_path=`` on ``RankLocalScratchFile(...)``."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "RankLocalScratchFile":
            has_explicit = any(
                kw.arg in ("scratch_dir", "explicit_path")
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
            )
            if not has_explicit:
                hits.append((
                    int(node.lineno),
                    "RankLocalScratchFile(...) without explicit scratch_dir= or explicit_path= "
                    "(defaults to /tmp tmpfs and can crash on HPC nodes)",
                ))
    return sorted(set(hits))


def scan_slab_contig_handle_raw_open(
    source: str,
    relpath: str = "src/file_io/_slab_io_contig.py",
    *,
    _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10Jb: ban raw ``os.open(...)`` inside ``SlabContigHandle.__init__`` (use ``_open_fd_agreed``)."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != "SlabContigHandle":
            continue
        for m in node.body:
            if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) or m.name != "__init__":
                continue
            for sub in ast.walk(m):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "os"
                    and sub.func.attr == "open"
                ):
                    hits.append((
                        int(sub.lineno),
                        "SlabContigHandle.__init__",
                        "raw os.open(...) in SlabContigHandle.__init__ can diverge on 1-rank ENOENT/EIO; use _open_fd_agreed(...)",
                    ))
    return sorted(set(hits))


def test_rule_10j_slab_contig_handle_raw_open() -> None:
    contig_path = ROOT / "src/file_io/_slab_io_contig.py"
    assert contig_path.is_file(), f"missing {contig_path}"
    c_rel = "src/file_io/_slab_io_contig.py"
    c_txt, c_tr = _load_source_and_tree(contig_path, c_rel)
    assert any(isinstance(n, ast.ClassDef) and n.name == "SlabContigHandle" for n in ast.walk(c_tr)), (
        f"GATE wave33-10j: could not locate class SlabContigHandle in {c_rel}"
    )
    violations = [
        f"{c_rel}:{ln} ({fn}): {msg}"
        for ln, fn, msg in scan_slab_contig_handle_raw_open(c_txt, c_rel, _tree=c_tr)
    ]
    assert not violations, (
        "GATE wave33-10jb-contig-open: raw os.open in SlabContigHandle.__init__ ["
        + " | ".join(violations) + "]; want _open_fd_agreed(...)."
    )


def test_rule_10l_async_io_collective_guards() -> None:
    violations: list[str] = []
    files_with_tpe: set[str] = set()
    for path in _repo_sources(ROOT):
        rel = path.relative_to(ROOT).as_posix()
        txt, tr = _load_source_and_tree(path, rel)
        if any(isinstance(n, ast.Call) and _call_name(n) == "ThreadPoolExecutor" for n in ast.walk(tr)):
            files_with_tpe.add(rel)
        for ln, fn, msg in scan_asymmetric_context_exit(txt, rel, _tree=tr):
            violations.append(f"[10L-a] {rel}:{ln} ({fn}): {msg}")
        for ln, fn, msg in scan_rank_local_io_error_gating(txt, rel, _tree=tr):
            violations.append(f"[10L-b] {rel}:{ln} ({fn}): {msg}")
        for ln, msg in scan_adhoc_thread_pool_executors(txt, rel, _tree=tr):
            violations.append(f"[10L-c] {rel}:{ln}: {msg}")
        for ln, msg in scan_rank_local_scratch_explicit_dir(txt, rel, _tree=tr):
            violations.append(f"[10L-d] {rel}:{ln}: {msg}")
    stale_approved = sorted(_APPROVED_THREAD_POOL_FILES - files_with_tpe)
    assert not stale_approved, (
        "GATE wave34-10l-async-io-collective-guards: stale _APPROVED_THREAD_POOL_FILES "
        f"entries no longer instantiate ThreadPoolExecutor(: {stale_approved}; prune them."
    )
    assert not violations, (
        "GATE wave34-10l-async-io-collective-guards: repo-wide collective async-I/O violation ["
        + " | ".join(violations[:12]) + "]"
    )


# ---------------------------------------------------------------------------
# Rule 10K: Tangential budget baseline & peak.resident_increment accounting
# ---------------------------------------------------------------------------

def _unwrap_num_cast(expr: ast.AST) -> ast.AST:
    while (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in ("int", "float")
        and len(expr.args) == 1
    ):
        expr = expr.args[0]
    return expr


def _expr_references_key_sub(expr: ast.AST, key: str) -> bool:
    return any(
        isinstance(n, ast.Subscript)
        and isinstance(n.slice, ast.Constant)
        and n.slice.value == key
        for n in ast.walk(expr)
    )


def _expr_adds_baseline(expr: ast.AST) -> bool:
    for n in ast.walk(expr):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            sides = (ast.unparse(n.left), ast.unparse(n.right))
            has_avail = any("available_device_bytes_per_rank" in s for s in sides)
            has_base = any("baseline_bytes_per_rank" in s for s in sides)
            if has_avail and has_base:
                return True
    return False


def scan_tangential_recipe_admit_limit(
    source: str,
    relpath: str = "src/gw/tangential_recipe.py",
    *,
    _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10Ka: ban passing ``self.price(row)`` against bare ``row['available_device_bytes_per_rank']`` into ``memory.admit(...)``."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _is_self_price_call(expr: ast.AST) -> bool:
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and isinstance(expr.func.value, ast.Name)
            and expr.func.value.id == "self"
            and expr.func.attr == "price"
        )

    def _scan_scope(stmts: list[ast.stmt], scope_name: str, outer_assigns: dict[str, ast.expr]) -> None:
        local_assigns = dict(outer_assigns)
        for st in _iter_scope_stmts(stmts):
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
                if not isinstance(sub, ast.Call) or _call_name(sub) != "admit":
                    continue
                if len(sub.args) < 2:
                    continue
                price_expr = sub.args[1]
                if isinstance(price_expr, ast.Name) and price_expr.id in local_assigns:
                    price_expr = local_assigns[price_expr.id]
                if not _is_self_price_call(price_expr):
                    continue
                limit_expr = sub.args[2] if len(sub.args) >= 3 else next(
                    (kw.value for kw in sub.keywords if kw.arg in ("limit", "room", "budget")),
                    None,
                )
                if limit_expr is None:
                    continue
                if isinstance(limit_expr, ast.Name) and limit_expr.id in local_assigns:
                    limit_expr = local_assigns[limit_expr.id]
                if _expr_references_key_sub(limit_expr, "available_device_bytes_per_rank") and not _expr_adds_baseline(limit_expr):
                    hits.append((
                        int(sub.lineno),
                        scope_name,
                        "memory.admit(..., self.price(row), row['available_device_bytes_per_rank']) omits + self.baseline_bytes_per_rank (double-counts baseline)",
                    ))

    _scan_scope(tree.body, "<module>", {})
    return sorted(set(hits))


def scan_sigma_peak_total_minus_counted(
    source: str, relpath: str, *, _tree: ast.Module | None = None,
) -> list[tuple[int, str, str]]:
    """Rule 10Kb: ban ``int(peak.total) - counted`` in ``sigma_synthesis_tau.py`` / ``sigma_tangential.py``."""
    tree = _parse_or_use(source, relpath, _tree)
    hits: list[tuple[int, str, str]] = []

    def _is_peak_total(expr: ast.AST) -> bool:
        inner = _unwrap_num_cast(expr)
        return (
            isinstance(inner, ast.Attribute)
            and inner.attr == "total"
            and "peak" in ast.unparse(inner.value).lower()
        )

    def _is_counted(expr: ast.AST) -> bool:
        inner = _unwrap_num_cast(expr)
        return (
            (isinstance(inner, ast.Name) and inner.id == "counted")
            or (isinstance(inner, ast.Attribute) and inner.attr == "counted")
        )

    def _scan_scope(stmts: list[ast.stmt], scope_name: str) -> None:
        for st in _iter_scope_stmts(stmts):
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _scan_scope(st.body, st.name)
                continue
            if isinstance(st, ast.ClassDef):
                _scan_scope(st.body, st.name)
                continue
            for sub in _stmt_header_nodes(st):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Sub):
                    if _is_peak_total(sub.left) and _is_counted(sub.right):
                        hits.append((
                            int(sub.lineno),
                            scope_name,
                            f"banned `{ast.unparse(sub)}`; use peak.resident_increment instead of peak.total - counted",
                        ))

    _scan_scope(tree.body, "<module>")
    return sorted(set(hits))


def test_rule_10k_tangential_budget_and_peak_accounting() -> None:
    recipe_path = ROOT / "src/gw/tangential_recipe.py"
    synth_path = ROOT / "src/gw/mpa/sigma_synthesis_tau.py"
    stang_path = ROOT / "src/gw/mpa/sigma_tangential.py"
    for p in (recipe_path, synth_path, stang_path):
        assert p.is_file(), f"missing {p}"
    violations: list[str] = []
    r_txt, r_tr = _load_source_and_tree(recipe_path, "src/gw/tangential_recipe.py")
    for ln, fn, msg in scan_tangential_recipe_admit_limit(r_txt, _tree=r_tr):
        violations.append(f"src/gw/tangential_recipe.py:{ln} ({fn}): {msg}")
    for p in (synth_path, stang_path):
        rel = p.relative_to(ROOT).as_posix()
        txt, tr = _load_source_and_tree(p, rel)
        for ln, fn, msg in scan_sigma_peak_total_minus_counted(txt, rel, _tree=tr):
            violations.append(f"{rel}:{ln} ({fn}): {msg}")
    assert not violations, (
        "GATE wave33-10k-tangential-budget-and-peak: memory admission accounting drift ["
        + " | ".join(violations) + "]; "
        "want row['available_device_bytes_per_rank'] + self.baseline_bytes_per_rank with self.price(row) "
        "and peak.resident_increment instead of int(peak.total) - counted."
    )


# ===========================================================================
# Synthetic positive & negative controls for EVERY rule (10A–10K)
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
        "def bad_caller_room_or_none_default(x):\n"
        "    r = memory.room_or_none()\n"
        "    return _prog(x.shape, r)(x)\n"
        "def bad_caller_room_or_none_false(x):\n"
        "    r = memory.room_or_none(bucketed=False)\n"
        "    return _prog(x.shape, r)(x)\n"
        "def bad_caller_room_cap_unsnapped(x):\n"
        "    c = memory.room_cap_bytes(0.25, snap=False)\n"
        "    return _prog(x.shape, c)(x)\n"
    )
    hits = scan_unbucketed_room_in_cache_keys(bad, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [8, 11, 12, 15, 18, 21, 24], hits

    good = (
        "from functools import lru_cache\n"
        "import jax\n"
        "@lru_cache(maxsize=8)\n"
        "def _prog(shape, cap):\n"
        "    return jax.jit(lambda x: x)\n"
        "def good_caller(x):\n"
        "    r = memory.room(bucketed=False)\n"
        "    c1 = room_cap_bytes(0.25, room_bytes=r)\n"
        "    rb = memory.room_or_none(bucketed=True)\n"
        "    _prog(x.shape, rb)(x)\n"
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


def test_control_rule_10g_stderr_diagnostic_prints() -> None:
    bad_owned = (
        "import sys\n"
        "def wait_for_key():\n"
        "    print('[host control] still waiting', flush=True)\n"
        "    print('plain stdout', file=sys.stdout)\n"
    )
    hits_owned = scan_stderr_diagnostic_prints(bad_owned, "src/ffi/common/broadcast.py")
    assert [ln for ln, _, _ in hits_owned] == [3, 4], hits_owned

    bad_barrier = (
        "def barrier(name: str, *, print_fn=print):\n"
        "    print('raw in barrier')\n"
        "def agree_io_error(err):\n"
        "    print('raw in agree')\n"
    )
    hits_bar = scan_stderr_diagnostic_prints(bad_barrier, "src/common/collectives.py")
    assert [ln for ln, _, _ in hits_bar] == [1, 2, 4], hits_bar

    bad_banner = (
        "def demote(msg):\n"
        "    print(f'*** [kconv] DEMOTED: {msg} ***', flush=True)\n"
        "    print('  *** LORRAX SANITY FAILURE: bad ***')\n"
        "    print(f'WARNING [private_arity] {msg}')\n"
    )
    hits_ban = scan_stderr_diagnostic_prints(bad_banner, "src/ffi/fft.py")
    assert [ln for ln, _, _ in hits_ban] == [2, 3, 4], hits_ban

    good = (
        "import sys\n"
        "def _err_print(*a, **k):\n"
        "    print(*a, file=sys.stderr, **k)\n"
        "def barrier(name: str, *, print_fn=_err_print):\n"
        "    print('ok', file=sys.stderr, flush=True)\n"
        "def demote(msg):\n"
        "    print(f'*** [kconv] DEMOTED: {msg} ***', file=sys.stderr, flush=True)\n"
        "    print('normal user report')\n"
    )
    assert scan_stderr_diagnostic_prints(good, "src/common/collectives.py") == []
    assert scan_stderr_diagnostic_prints(
        "import sys\ndef f():\n    print('[host control] ok', file=sys.stderr, flush=True)\n",
        "src/ffi/common/broadcast.py",
    ) == []


def test_control_rule_10h_arbitrary_shard_var_and_addressable_data() -> None:
    bad = (
        "def bad_arbitrary(arr, dn, n):\n"
        "    for tile_item in arr.addressable_shards:\n"
        "        buf = tile_item.data\n"
        "        a = buf[:n]\n"
        "        b = tile_item.data[0:n]\n"
        "    c = np.asarray(dn.addressable_data(0)[0], dtype=np.float64)\n"
        "    d = arr.addressable_shards[0].data[:n]\n"
        "    return a, b, c, d\n"
    )
    hits = scan_shard_data_subscript(bad, "src/centroid/refine_face.py")
    assert [ln for ln, _, _ in hits] == [4, 5, 6, 7], hits

    good = (
        "def good_detach(arr, dn, n):\n"
        "    for tile_item in arr.addressable_shards:\n"
        "        a = np.asarray(tile_item.data)[:n]\n"
        "        b = detach_host_array(tile_item.data)[:n]\n"
        "        for _, _, _, _, chunk in iter_device_shard_strips(tile_item.data, strip_cap_bytes=1024):\n"
        "            _ = chunk[:n]\n"
        "    c = np.asarray(dn.addressable_data(0))[0]\n"
        "    d = detach_host_array(dn.addressable_data(0))[2]\n"
        "    e = dn.addressable_data(0).shape[0]\n"
        "    return a, b, c, d, e\n"
    )
    assert scan_shard_data_subscript(good, "src/centroid/refine_face.py") == []


def test_control_rule_10i_eager_jacobi_and_compile_ahead_safety() -> None:
    bad_eigh = (
        "def _retry_nonfinite_with_jacobi(b, w, v, *, leg):\n"
        "    if not isinstance(any_retry, jax.core.Tracer):\n"
        "        if not bool(any_retry):\n"
        "            return w, v\n"
        "        if b.ndim == 2:\n"
        "            return tuple(eigh_local_jacobi(b))\n"
        "        return _jacobi_repair_batch(b, w, v, need_retry)\n"
    )
    hits_eigh = scan_local_eigh_rank_conditional_jacobi(bad_eigh)
    assert [ln for ln, _, _ in hits_eigh] == [2, 3], hits_eigh

    good_eigh = (
        "def _retry_body(b, w, v, *, leg, jacobi_fn):\n"
        "    return jax.lax.cond(any_retry, lambda _: jacobi_fn(b), lambda _: (w, v), operand=None)\n"
        "def _retry_nonfinite_with_jacobi(b, w, v, *, leg):\n"
        "    if not isinstance(b, jax.core.Tracer):\n"
        "        return _eager_jacobi_retry_program(leg, b.ndim, eigh_local_jacobi)(b, w, v)\n"
        "    return _retry_body(b, w, v, leg=leg, jacobi_fn=eigh_local_jacobi)\n"
    )
    assert scan_local_eigh_rank_conditional_jacobi(good_eigh) == []

    bad_ahead = (
        "def compile_ahead(program, *args):\n"
        "    lowered = program.lower(*args)\n"
        "    if module is None:\n"
        "        return _pool().submit(lowered.compile)\n"
        "    return _pool().submit(_compile_in_slot, lowered, entry)\n"
    )
    hits_ahead = scan_compile_ahead_unslotted_submit(bad_ahead)
    assert [ln for ln, _, _ in hits_ahead] == [4], hits_ahead

    good_ahead = (
        "def compile_ahead(program, *args):\n"
        "    lowered = program.lower(*args)\n"
        "    if module is None:\n"
        "        fut = Future()\n"
        "        fut.set_result(lowered.compile())\n"
        "        return fut\n"
        "    return _pool().submit(_compile_in_slot, lowered, entry)\n"
    )
    assert scan_compile_ahead_unslotted_submit(good_ahead) == []


def test_control_rule_10j_collective_io_error_gating_and_contig_open() -> None:
    bad_scratch = (
        "class RankLocalScratchFile:\n"
        "    def close(self, *, suppress_error=False, agree=False, stage='close'):\n"
        "        if not suppress_error and not self._err_surfaced:\n"
        "            self.check_errors(agree=agree, stage=stage)\n"
    )
    hits_sc = scan_rank_local_io_error_gating(bad_scratch, "src/file_io/_rank_local_scratch.py")
    assert [ln for ln, _, _ in hits_sc] == [4], hits_sc

    good_scratch = (
        "class RankLocalScratchFile:\n"
        "    def close(self, *, suppress_error=False, agree=False, stage='close'):\n"
        "        if not suppress_error and (agree or not self._err_surfaced):\n"
        "            self.check_errors(agree=agree, stage=stage)\n"
        "    def close_alt(self, *, suppress_error=False, agree=False, stage='close'):\n"
        "        if not suppress_error:\n"
        "            if agree:\n"
        "                self.check_errors(agree=True, stage=stage)\n"
        "            elif not self._err_surfaced:\n"
        "                self.check_errors(agree=False, stage=stage)\n"
    )
    assert scan_rank_local_io_error_gating(good_scratch, "src/file_io/_rank_local_scratch.py") == []

    bad_tstore = (
        "class ResidentBank:\n"
        "    def _agree_reads(self):\n"
        "        if self._read:\n"
        "            self._read, error = False, None\n"
        "            agree_io_error(error, path=str(self.root), stage='resident_bank.read')\n"
        "    def _agree_reads_early(self):\n"
        "        if not self._read:\n"
        "            return\n"
        "        agree_io_error(None, path=str(self.root), stage='resident_bank.read')\n"
    )
    hits_ts = scan_rank_local_io_error_gating(bad_tstore, "src/file_io/tangential_store.py")
    assert [ln for ln, _, _ in hits_ts] == [5, 9], hits_ts

    good_tstore = (
        "class ResidentBank:\n"
        "    def _agree_reads(self):\n"
        "        error = None\n"
        "        if self._read:\n"
        "            self._read = False\n"
        "            error = self._collect()\n"
        "        agree_io_error(error, path=str(self.root), stage='resident_bank.read')\n"
    )
    assert scan_rank_local_io_error_gating(good_tstore, "src/file_io/tangential_store.py") == []

    bad_contig = (
        "class SlabContigHandle:\n"
        "    def __init__(self, path, flags):\n"
        "        self._fd = os.open(path, flags)\n"
    )
    hits_cg = scan_slab_contig_handle_raw_open(bad_contig)
    assert [ln for ln, _, _ in hits_cg] == [3], hits_cg

    good_contig = (
        "class SlabContigHandle:\n"
        "    def __init__(self, path, flags):\n"
        "        self._fd = _open_fd_agreed(path, flags, stage='slab_contig_handle.open')\n"
    )
    assert scan_slab_contig_handle_raw_open(good_contig) == []


def test_control_rule_10k_tangential_budget_and_peak_accounting() -> None:
    bad_recipe = (
        "class CapacityLedger:\n"
        "    def reserve(self, stage, row, runs_in=None):\n"
        "        memory.admit(f'tangential ledger {stage}', self.price(row),\n"
        "                     row['available_device_bytes_per_rank'], runs_in=runs_in)\n"
    )
    hits_rec = scan_tangential_recipe_admit_limit(bad_recipe)
    assert [ln for ln, _, _ in hits_rec] == [3], hits_rec

    good_recipe = (
        "class CapacityLedger:\n"
        "    def reserve(self, stage, row, runs_in=None):\n"
        "        memory.admit(f'tangential ledger {stage}', self.price(row),\n"
        "                     row['available_device_bytes_per_rank'] + self.baseline_bytes_per_rank,\n"
        "                     runs_in=runs_in)\n"
        "        limit = int(row['available_device_bytes_per_rank']) + int(self.baseline_bytes_per_rank)\n"
        "        memory.admit(f'tangential ledger {stage}', self.price(row), limit, runs_in=runs_in)\n"
    )
    assert scan_tangential_recipe_admit_limit(good_recipe) == []

    bad_sigma = (
        "def fits(self, compiled, counted):\n"
        "    peak = aot_kernel_peak_bytes(compiled)\n"
        "    ws = -agreed_chunk(-(max(0, int(peak.total) - counted) + int(self._native)))\n"
        "    return ws\n"
    )
    hits_sig = scan_sigma_peak_total_minus_counted(bad_sigma, "src/gw/mpa/sigma_synthesis_tau.py")
    assert [ln for ln, _, _ in hits_sig] == [3], hits_sig

    good_sigma = (
        "def fits(self, compiled, counted):\n"
        "    peak = aot_kernel_peak_bytes(compiled)\n"
        "    ws = -agreed_chunk(-(int(peak.resident_increment) + int(self._native)))\n"
        "    return ws\n"
    )
    assert scan_sigma_peak_total_minus_counted(good_sigma, "src/gw/mpa/sigma_synthesis_tau.py") == []


def test_control_rule_10l_async_io_collective_guards() -> None:
    # 10L-a: asymmetric __exit__ and @contextmanager finally blocks
    bad_exit = (
        "from contextlib import contextmanager\n"
        "class BadCtx:\n"
        "    def __exit__(self, exc_type, exc, tb):\n"
        "        self.close(agree=(exc_type is None))\n"
        "        self.close(suppress_error=(exc_type is not None))\n"
        "        if exc_type is None:\n"
        "            agree_io_error(None, path='p', stage='s')\n"
        "@contextmanager\n"
        "def bad_session(store):\n"
        "    exc_seen = False\n"
        "    try:\n"
        "        yield store\n"
        "    except BaseException:\n"
        "        exc_seen = True\n"
        "        raise\n"
        "    finally:\n"
        "        store.close(suppress_error=exc_seen)\n"
    )
    hits_a = scan_asymmetric_context_exit(bad_exit, "src/isdf/zstore.py")
    assert [ln for ln, _, _ in hits_a] == [4, 5, 7, 17], hits_a

    good_exit = (
        "from contextlib import contextmanager\n"
        "class GoodCtx:\n"
        "    def __exit__(self, exc_type, exc, tb):\n"
        "        self.close(context_error=exc)\n"
        "        return False\n"
        "@contextmanager\n"
        "def good_session(store):\n"
        "    ctx_err = None\n"
        "    try:\n"
        "        yield store\n"
        "    except BaseException as exc:\n"
        "        ctx_err = exc\n"
        "        raise\n"
        "    finally:\n"
        "        store.close(context_error=ctx_err)\n"
    )
    assert scan_asymmetric_context_exit(good_exit, "src/isdf/zstore.py") == []

    # 10L-b: repo-wide rank-local gating of collective agreement
    bad_gate = (
        "class BadStore:\n"
        "    def close_closed(self):\n"
        "        if self._closed:\n"
        "            return\n"
        "        self.agree_io('close')\n"
        "    def close_inside(self):\n"
        "        if not self._released:\n"
        "            self._released = True\n"
        "            agree_io_error(None, path='p', stage='s')\n"
        "    def close_local(self, already_agreed):\n"
        "        if not already_agreed:\n"
        "            self.check_errors(agree=True, stage='s')\n"
    )
    hits_b = scan_rank_local_io_error_gating(bad_gate, "src/gw/example.py")
    assert [ln for ln, _, _ in hits_b] == [5, 9, 12], hits_b

    good_gate = (
        "class GoodStore:\n"
        "    def close(self, *, context_error=None):\n"
        "        if not self._io_closed:\n"
        "            self._drain()\n"
        "            self._io_closed = True\n"
        "        self.agree_io('close', context_error=context_error)\n"
    )
    assert scan_rank_local_io_error_gating(good_gate, "src/gw/example.py") == []

    # 10L-c: ad-hoc ThreadPoolExecutor outside approved singletons
    bad_pool = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "def f():\n"
        "    return ThreadPoolExecutor(max_workers=2)\n"
    )
    hits_c = scan_adhoc_thread_pool_executors(bad_pool, "src/gw/ppm_sigma.py")
    assert [ln for ln, _ in hits_c] == [3], hits_c
    assert scan_adhoc_thread_pool_executors(bad_pool, "src/file_io/_rank_local_scratch.py") == []
    assert scan_adhoc_thread_pool_executors(bad_pool, "src/common/host_spill.py") == []
    assert [ln for ln, _ in scan_adhoc_thread_pool_executors(bad_pool, "src/common/collectives.py")] == [3]

    # 10L-d: RankLocalScratchFile requires explicit scratch_dir= or explicit_path=
    bad_sdir = (
        "def f(nb):\n"
        "    a = RankLocalScratchFile(nb, prefix='x')\n"
        "    b = RankLocalScratchFile(nb, prefix='y', scratch_dir=None)\n"
        "    return a, b\n"
    )
    hits_d = scan_rank_local_scratch_explicit_dir(bad_sdir, "src/bse/bsemat_export.py")
    assert [ln for ln, _ in hits_d] == [2, 3], hits_d

    good_sdir = (
        "def f(nb, sdir, p):\n"
        "    a = RankLocalScratchFile(nb, prefix='x', scratch_dir=sdir)\n"
        "    b = RankLocalScratchFile(nb, prefix='y', explicit_path=p)\n"
        "    return a, b\n"
    )
    assert scan_rank_local_scratch_explicit_dir(good_sdir, "src/bse/bsemat_export.py") == []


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
