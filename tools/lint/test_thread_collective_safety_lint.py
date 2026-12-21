"""AST lint gate (Wave 28E): thread / collective safety & executor hygiene (Bug Class #3).

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_thread_collective_safety_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces five structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 3A — No JAX / NCCL / MPI / collective SlabIO inside thread worker targets**:
   scans ``threading.Thread(target=fn)``, ``*.submit(fn, ...)``, and ``*.map(fn, ...)``
   on thread/worker pools (including 1-hop intra-module helpers) and forbids JAX device
   runtime ops, MPI/process collectives, and HDF5/SlabIO calls off the main thread.
2. **Rule 3B — No un-drained ``executor.submit(...)`` future collections or un-drained
   persistent-pool ``.map(...)``**:
   requires either a ``with ThreadPoolExecutor(...)`` / ``ExitStack`` scope or a paired
   ``try ... except/finally`` block in the same scope that drains/cancels/waits futures.
3. **Rule 3C — Reusable staging buffer lease & pool teardown hygiene**:
   forbids ``_get_reusable_stage_buf`` (un-leased staging buffer) and
   ``weakref.finalize(..., wait=False)`` on executors.
4. **Rule 3D — No ``dl_iterate_phdr`` or ``ctypes.CFUNCTYPE`` callbacks (AB-BA deadlock ban)**:
   forbids ``dl_iterate_phdr`` and ``ctypes.{C,PY,WIN}FUNCTYPE`` anywhere in ``src/`` or
   ``services/*/src/`` (0 budget). Calling Python bytecode inside ``dl_iterate_phdr()``
   inverts glibc's ``_dl_load_write_lock`` and the Python GIL against any background
   ``dlopen`` / ``import`` thread.
5. **Rule 3E — No ``import`` statements inside ``threading.Thread`` worker targets**:
   scans ``threading.Thread(target=fn)`` bodies (and 1-hop intra-module helpers) and
   forbids ``import`` / ``from ... import`` statements off the main thread (CPython's
   import machinery invokes ``dlopen`` while holding the GIL). Hoist imports onto the
   main thread before ``Thread.start()``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Sanctioned transport / runtime owners permitted to run bounded off-thread runtime work.
_RULE_3A_SANCTIONED = frozenset({
    "src/file_io/_slab_io_ffi.py",       # _CollectiveLane: main-thread compile + FIFO non-blocking D2H FFI
    "src/common/jax_compile_cache.py",   # compile-only lowered.compile(), never executes device kernels
    "services/lxkit/src/lxkit/memory.py",  # CALIBRATE-only device.memory_stats() diagnostic poller
})

#: Monotonic legacy ratchet for Rule 3A (0 across all non-sanctioned files).
_RULE_3A_RATCHET: dict[str, int] = {}

#: Exact bidirectional legacy ratchet for Rule 3B (pending-future drains; actual == budget).
_RULE_3B_RATCHET: dict[str, int] = {
    "src/ffi/fft.py": 2,
    "src/file_io/_slab_io_rank.py": 1,
}

#: Monotonic legacy ratchet for Rule 3C (0 across repo).
_RULE_3C_RATCHET: dict[str, int] = {}

#: Exact bidirectional legacy ratchet for Rule 3E (pre-existing Thread-target imports;
#: actual == budget; ``src/ffi/fft.py`` and all new code are held strictly at 0).
_RULE_3E_RATCHET: dict[str, int] = {
    "src/bse/exciton_bands.py": 4,
    "src/common/jax_compile_cache.py": 3,
    "src/gw/_bank_quadrature.py": 2,
    "src/runtime/xla_memory.py": 1,
}

_BANNED_CTYPES_CALLBACKS = frozenset({"CFUNCTYPE", "PYFUNCTYPE", "WINFUNCTYPE"})

_BANNED_THREAD_CALLS = frozenset({
    "device_put",
    "device_put_process_local",
    "device_put_process_local_async",
    "put_local_device_shards",
    "make_array_from_single_device_arrays",
    "make_array_from_process_local_data",
    "make_array_from_callback",
    "device_get",
    "block_until_ready",
    "shard_map",
    "jit",
    "all_gather_processes",
    "process_allgather",
    "barrier",
    "rank0_transaction",
    "rank0_read_payload",
    "agree_io_error",
    "agreed_chunk",
    "agreed_chunks",
    "SlabIO",
    "write_slab",
    "read_slab",
    "sync_writes",
})

_BANNED_THREAD_PREFIXES = ("jax.", "jnp.", "lax.", "mpi4py")
_BANNED_THREAD_ATTRS = frozenset({"addressable_shards", "addressable_data"})
_POOL_RECV_TOKENS = ("pool", "exec", "ex", "io", "drain", "worker", "lane")
_DRAIN_CALLS = frozenset({"wait", "cancel", "result", "shutdown", "as_completed"})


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


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _check_worker_body_3a(
    fn_node: ast.AST,
    all_defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]],
    visited: set[int] | None = None,
    depth: int = 0,
) -> list[tuple[int, str]]:
    if visited is None:
        visited = set()
    if id(fn_node) in visited or depth > 1:
        return []
    visited.add(id(fn_node))
    hits: list[tuple[int, str]] = []
    for n in ast.walk(fn_node):
        if isinstance(n, ast.Attribute) and n.attr in _BANNED_THREAD_ATTRS:
            hits.append((n.lineno, f".{n.attr}"))
        if isinstance(n, ast.Call):
            cn = _call_name(n)
            full = ast.unparse(n.func)
            if cn in _BANNED_THREAD_CALLS:
                hits.append((n.lineno, full))
            elif any(full.startswith(p) for p in _BANNED_THREAD_PREFIXES):
                hits.append((n.lineno, full))
            elif full in ("h5py.File", "h5.File"):
                hits.append((n.lineno, full))
            elif depth == 0 and cn in all_defs:
                for sub_fn in all_defs[cn]:
                    hits.extend(_check_worker_body_3a(sub_fn, all_defs, visited, depth + 1))
    return hits


def scan_thread_worker_collective_safety(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 3A: return ``[(lineno, detail)]`` for JAX/MPI/SlabIO ops inside thread worker targets."""
    tree = ast.parse(source, filename=relpath)
    all_defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_defs.setdefault(n.name, []).append(n)

    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        cn = _call_name(n)
        target_name: str | None = None
        target_node: ast.AST | None = None
        if cn == "Thread":
            for kw in n.keywords:
                if kw.arg == "target":
                    if isinstance(kw.value, ast.Name):
                        target_name = kw.value.id
                    elif isinstance(kw.value, ast.Attribute):
                        target_name = kw.value.attr
                    elif isinstance(kw.value, ast.Lambda):
                        target_node = kw.value
        elif cn == "submit" and n.args and isinstance(n.func, ast.Attribute):
            recv = ast.unparse(n.func.value).lower()
            if any(tok in recv for tok in _POOL_RECV_TOKENS):
                a0 = n.args[0]
                if isinstance(a0, ast.Name):
                    target_name = a0.id
                elif isinstance(a0, ast.Attribute):
                    target_name = a0.attr
                elif isinstance(a0, ast.Lambda):
                    target_node = a0
        elif cn == "map" and n.args and isinstance(n.func, ast.Attribute):
            recv = ast.unparse(n.func.value).lower()
            if any(tok in recv for tok in ("pool", "exec")):
                a0 = n.args[0]
                if isinstance(a0, ast.Name):
                    target_name = a0.id
                elif isinstance(a0, ast.Attribute):
                    target_name = a0.attr
                elif isinstance(a0, ast.Lambda):
                    target_node = a0

        if target_node is not None:
            for ln, detail in _check_worker_body_3a(target_node, all_defs):
                hits.append((n.lineno, f"lambda -> L{ln} {detail}"))
        elif target_name and target_name in all_defs:
            for defn in all_defs[target_name]:
                for ln, detail in _check_worker_body_3a(defn, all_defs):
                    hits.append((n.lineno, f"{target_name} -> L{ln} {detail}"))

    return sorted(set(hits))


def _has_drain_in_handler(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub) in _DRAIN_CALLS:
            return True
    return False


def _stmt_list_has_draining_try(stmts: list[ast.stmt]) -> bool:
    for s in stmts:
        if isinstance(s, ast.Try):
            handlers: list[ast.AST] = list(s.handlers)
            if s.finalbody:
                handlers.append(ast.Module(body=s.finalbody, type_ignores=[]))
            if any(_has_drain_in_handler(h) for h in handlers):
                return True
    return False


def scan_undrained_thread_futures(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule 3B: return ``[(lineno, fn_name, detail)]`` for un-drained submit() collections or pool.map()."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        def _walk_stmts(stmts: list[ast.stmt], safe: bool) -> None:
            scope_has_try_drain = _stmt_list_has_draining_try(stmts)
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(stmt, ast.With):
                    is_pool_ctx = any(
                        any(k in ast.unparse(item.context_expr)
                            for k in ("ThreadPoolExecutor", "ProcessPoolExecutor", "ExitStack"))
                        for item in stmt.items
                    )
                    _walk_stmts(stmt.body, safe or is_pool_ctx)
                    continue
                if isinstance(stmt, ast.Try):
                    handlers: list[ast.AST] = list(stmt.handlers)
                    if stmt.finalbody:
                        handlers.append(ast.Module(body=stmt.finalbody, type_ignores=[]))
                    try_safe = safe or any(_has_drain_in_handler(h) for h in handlers)
                    _walk_stmts(stmt.body, try_safe)
                    for h in stmt.handlers:
                        _walk_stmts(h.body, safe)
                    _walk_stmts(stmt.orelse, safe)
                    _walk_stmts(stmt.finalbody, safe)
                    continue
                if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    # Check header exprs for pool.map / listcomp submit
                    _check_exprs(stmt, safe or scope_has_try_drain)
                    _walk_stmts(stmt.body, safe or scope_has_try_drain)
                    if getattr(stmt, "orelse", None):
                        _walk_stmts(stmt.orelse, safe or scope_has_try_drain)
                    continue
                _check_exprs(stmt, safe or scope_has_try_drain)

        def _check_exprs(node: ast.AST, is_safe: bool) -> None:
            # Inspect expressions in this single statement (excluding child stmt suites)
            stack: list[ast.AST] = []
            for field, val in ast.iter_fields(node):
                if field in ("body", "orelse", "handlers", "finalbody"):
                    continue
                if isinstance(val, list):
                    stack.extend(v for v in val if isinstance(v, ast.AST))
                elif isinstance(val, ast.AST):
                    stack.append(val)
            while stack:
                cur = stack.pop()
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(cur, ast.ListComp) and not is_safe:
                    for sub in ast.walk(cur.elt):
                        if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                                and sub.func.attr == "submit"):
                            recv = ast.unparse(sub.func.value).lower()
                            if any(k in recv for k in _POOL_RECV_TOKENS):
                                hits.append((sub.lineno, fn.name, "undrained listcomp .submit()"))
                elif isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and not is_safe:
                    recv = ast.unparse(cur.func.value).lower()
                    if cur.func.attr == "map" and any(k in recv for k in ("pool", "exec")):
                        hits.append((cur.lineno, fn.name, f"undrained {ast.unparse(cur.func)}()"))
                    elif cur.func.attr in ("append", "extend") and cur.args:
                        for sub in ast.walk(cur.args[0]):
                            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                                    and sub.func.attr == "submit"):
                                srecv = ast.unparse(sub.func.value).lower()
                                if any(k in srecv for k in _POOL_RECV_TOKENS):
                                    hits.append((sub.lineno, fn.name, "undrained append(.submit())"))
                stack.extend(ast.iter_child_nodes(cur))

        _walk_stmts(fn.body, False)

    return sorted(set(hits))


def scan_stage_buf_and_finalizer_hygiene(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 3C: ban ``_get_reusable_stage_buf`` and ``weakref.finalize(..., wait=False)``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "_get_reusable_stage_buf":
            hits.append((n.lineno, "def _get_reusable_stage_buf"))
        elif isinstance(n, ast.Name) and n.id == "_get_reusable_stage_buf":
            hits.append((n.lineno, "ref _get_reusable_stage_buf"))
        elif isinstance(n, ast.Call) and _call_name(n) == "finalize":
            for kw in n.keywords:
                if kw.arg == "wait" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    hits.append((n.lineno, "weakref.finalize(..., wait=False)"))
    return sorted(set(hits))


def scan_dl_iterate_and_ctypes_callbacks(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 3D: ban ``dl_iterate_phdr`` and ``ctypes.{C,PY,WIN}FUNCTYPE`` callbacks."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            if n.attr == "dl_iterate_phdr":
                hits.append((n.lineno, ast.unparse(n)))
            elif n.attr in _BANNED_CTYPES_CALLBACKS:
                hits.append((n.lineno, ast.unparse(n)))
        elif isinstance(n, ast.Name):
            if n.id == "dl_iterate_phdr":
                hits.append((n.lineno, "dl_iterate_phdr"))
            elif n.id in _BANNED_CTYPES_CALLBACKS:
                hits.append((n.lineno, n.id))
        elif isinstance(n, ast.Call):
            for arg in n.args:
                if isinstance(arg, ast.Constant) and arg.value == "dl_iterate_phdr":
                    hits.append((n.lineno, f"{_call_name(n)}(..., 'dl_iterate_phdr')"))
            for kw in n.keywords:
                if isinstance(kw.value, ast.Constant) and kw.value.value == "dl_iterate_phdr":
                    hits.append((n.lineno, f"{_call_name(n)}(..., {kw.arg}='dl_iterate_phdr')"))
    return sorted(set(hits))


def _check_worker_imports_3e(
    fn_node: ast.AST,
    module_defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]],
    visited: set[int] | None = None,
    depth: int = 0,
) -> list[tuple[int, str]]:
    if visited is None:
        visited = set()
    if id(fn_node) in visited or depth > 1:
        return []
    visited.add(id(fn_node))
    hits: list[tuple[int, str]] = []
    for n in ast.walk(fn_node):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            hits.append((n.lineno, ast.unparse(n)))
        elif depth == 0 and isinstance(n, ast.Call):
            cn = _call_name(n)
            if cn in module_defs:
                for sub_fn in module_defs[cn]:
                    hits.extend(_check_worker_imports_3e(sub_fn, module_defs, visited, depth + 1))
    return hits


def scan_thread_worker_imports(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 3E: return ``[(lineno, detail)]`` for ``import`` statements inside ``Thread`` workers."""
    tree = ast.parse(source, filename=relpath)
    module_defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    all_defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module_defs.setdefault(stmt.name, []).append(stmt)
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_defs.setdefault(n.name, []).append(n)

    hits: list[tuple[int, str]] = []

    def _visit(node: ast.AST, scope_stack: list[dict[str, ast.FunctionDef | ast.AsyncFunctionDef]]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    local_defs[sub.name] = sub
            next_stack = [*scope_stack, local_defs]
            for child in ast.iter_child_nodes(node):
                _visit(child, next_stack)
            return

        if isinstance(node, ast.Call) and _call_name(node) == "Thread":
            target_expr: ast.AST | None = None
            for kw in node.keywords:
                if kw.arg == "target":
                    target_expr = kw.value
                    break
            if target_expr is None and len(node.args) >= 2:
                target_expr = node.args[1]

            resolved: list[tuple[str, ast.AST]] = []
            if isinstance(target_expr, ast.Lambda):
                resolved.append(("lambda", target_expr))
            elif isinstance(target_expr, ast.Name):
                name = target_expr.id
                found_local = None
                for env in reversed(scope_stack):
                    if name in env:
                        found_local = env[name]
                        break
                if found_local is not None:
                    resolved.append((name, found_local))
                elif name in module_defs:
                    for defn in module_defs[name]:
                        resolved.append((name, defn))
                elif name in all_defs:
                    for defn in all_defs[name]:
                        resolved.append((name, defn))
            elif isinstance(target_expr, ast.Attribute):
                attr = target_expr.attr
                found_method = None
                for env in reversed(scope_stack):
                    if attr in env:
                        found_method = env[attr]
                        break
                if found_method is not None:
                    resolved.append((attr, found_method))
                elif attr in all_defs:
                    for defn in all_defs[attr]:
                        resolved.append((attr, defn))

            for label, fn_node in resolved:
                for ln, detail in _check_worker_imports_3e(fn_node, module_defs):
                    hits.append((node.lineno, f"{label} -> L{ln} {detail}"))

        for child in ast.iter_child_nodes(node):
            _visit(child, scope_stack)

    _visit(tree, [])
    return sorted(set(hits))


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================


def test_no_jax_nccl_mpi_slabio_in_thread_workers():
    """Rule 3A: zero JAX/NCCL/MPI/SlabIO dispatches inside thread worker targets."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _RULE_3A_SANCTIONED or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if not any(k in text for k in ("Thread(", ".submit(", ".map(")):
            continue
        hits = scan_thread_worker_collective_safety(text, rel)
        budget = _RULE_3A_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE thread-collective-safety (Rule 3A off-thread JAX/MPI/SlabIO): got disallowed "
        "JAX/NCCL/MPI/SlabIO call inside thread worker target ["
        + " | ".join(violations)
        + "]; want pure POSIX/NumPy work on background threads and all JAX/collective/SlabIO "
        "dispatches on the main thread; why concurrent off-thread JAX/MPI/HDF5 calls race "
        "PJRT/BFC/NCCL and deadlock peers; fix move JAX/SlabIO calls to the main thread."
    )


def test_no_undrained_thread_futures():
    """Rule 3B: zero un-drained executor.submit() future collections or persistent-pool .map() calls."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if ".submit(" not in text and ".map(" not in text:
            continue
        hits = scan_undrained_thread_futures(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _RULE_3B_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE thread-collective-safety (Rule 3B un-drained futures): got un-drained "
        "executor.submit() collection or persistent-pool .map() without exception draining ["
        + " | ".join(violations)
        + "]; want `with ThreadPoolExecutor(...)` or `try ... except/finally: wait(futs)` "
        "in the same scope; why leaked worker futures keep mutating buffers or calling I/O "
        "during unwinding; fix drain/wait all submitted futures on exception."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_3B_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE thread-collective-safety (Rule 3B exact ratchet): stale _RULE_3B_RATCHET "
        "entries have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


def test_no_unleased_stage_buf_or_nowait_executor_finalizer():
    """Rule 3C: zero _get_reusable_stage_buf usage and zero wait=False executor finalizers."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "_get_reusable_stage_buf" not in text and "finalize" not in text:
            continue
        hits = scan_stage_buf_and_finalizer_hygiene(text, rel)
        budget = _RULE_3C_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE thread-collective-safety (Rule 3C stage buffer & finalizer hygiene): got "
        "_get_reusable_stage_buf or weakref.finalize(..., wait=False) ["
        + " | ".join(violations)
        + "]; want `with _checkout_reusable_stage_buf(...):` and `wait=True` / explicit "
        "close() teardown; why un-leased buffers alias live DMA and wait=False abandons live "
        "threads at interpreter exit; fix remove _get_reusable_stage_buf and use wait=True."
    )


def test_no_dl_iterate_phdr_or_ctypes_callbacks():
    """Rule 3D: zero dl_iterate_phdr or ctypes.{C,PY,WIN}FUNCTYPE callbacks in src/ and services/."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if not any(k in text for k in ("dl_iterate_phdr", "CFUNCTYPE", "PYFUNCTYPE", "WINFUNCTYPE")):
            continue
        hits = scan_dl_iterate_and_ctypes_callbacks(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s)): {detail}")

    assert not violations, (
        "GATE thread-collective-safety (Rule 3D dl_iterate_phdr / CFUNCTYPE AB-BA deadlock): "
        "got disallowed dl_iterate_phdr or ctypes callback ["
        + " | ".join(violations)
        + "]; want zero Python callbacks invoked from C dynamic-loader locks; why "
        "dl_iterate_phdr acquires glibc _dl_load_write_lock after ctypes drops the GIL and "
        "re-acquires the GIL inside the CFUNCTYPE callback, causing a fatal AB-BA deadlock "
        "against any background dlopen/import thread; fix use lock-free os.pread() ELF64 "
        "program-header inspection (lxkit.native_provider._elf_phdr_soname)."
    )


def test_no_imports_in_thread_workers():
    """Rule 3E: zero new import statements inside threading.Thread worker targets (exact ratchet)."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "Thread(" not in text:
            continue
        hits = scan_thread_worker_imports(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _RULE_3E_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE thread-collective-safety (Rule 3E off-thread imports): got disallowed import "
        "statement inside threading.Thread worker target ["
        + " | ".join(violations)
        + "]; want all imports hoisted onto the main thread before Thread.start(); why "
        "CPython's import machinery calls dlopen while holding the GIL (taking _dl_load_write_lock "
        "under the GIL and risking lock inversions / import-lock contention); fix hoist the "
        "import above threading.Thread(...).start()."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_3E_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE thread-collective-safety (Rule 3E exact ratchet): stale _RULE_3E_RATCHET "
        "entries have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


# ===========================================================================
# Negative & positive control self-tests
# ===========================================================================


def test_control_rule_3a_worker_safety():
    sample = (
        "import threading, jax\n"
        "def bad_worker(x):\n"
        "    return jax.device_put(x)\n"
        "def good_worker(fd, n, off):\n"
        "    return os.pread(fd, n, off)\n"
        "def launcher(pool, _lane, _write_lane, x, fd):\n"
        "    t = threading.Thread(target=bad_worker, args=(x,))\n"
        "    f1 = pool.submit(bad_worker, x)\n"
        "    f2 = pool.submit(good_worker, fd, 64, 0)\n"
        "    f3 = _lane.submit(bad_worker, x)\n"
        "    f4 = _write_lane.submit(good_worker, fd, 64, 0)\n"
        "    return t, f1, f2, f3, f4\n"
    )
    hits = scan_thread_worker_collective_safety(sample, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [7, 8, 10], hits


def test_control_rule_3b_undrained_futures():
    sample = (
        "from concurrent.futures import ThreadPoolExecutor, wait\n"
        "def bad_undrained(pool, items):\n"
        "    futs = [pool.submit(work, x) for x in items]\n"
        "    return [f.result() for f in futs]\n"
        "def bad_map(items):\n"
        "    return list(_row_pool().map(work, items))\n"
        "def bad_lane_undrained(_read_lane, items):\n"
        "    futs = [_read_lane.submit(work, x) for x in items]\n"
        "    return [f.result() for f in futs]\n"
        "def good_with_ctx(items):\n"
        "    with ThreadPoolExecutor(max_workers=2) as pool:\n"
        "        futs = [pool.submit(work, x) for x in items]\n"
        "        return [f.result() for f in futs]\n"
        "def good_try_wait(pool, items):\n"
        "    futs = [pool.submit(work, x) for x in items]\n"
        "    try:\n"
        "        return [f.result() for f in futs]\n"
        "    except BaseException:\n"
        "        wait(futs)\n"
        "        raise\n"
    )
    hits = scan_undrained_thread_futures(sample, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [3, 6, 8], hits


def test_control_rule_3c_stage_buf_and_finalizer():
    sample = (
        "import weakref\n"
        "def bad(obj, pool):\n"
        "    b = _get_reusable_stage_buf(64)\n"
        "    weakref.finalize(obj, pool.shutdown, wait=False)\n"
        "    return b\n"
        "def good(obj, pool):\n"
        "    weakref.finalize(obj, pool.shutdown, wait=True)\n"
        "    with _checkout_reusable_stage_buf(64) as b:\n"
        "        return bytes(b)\n"
    )
    hits = scan_stage_buf_and_finalizer_hygiene(sample, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [3, 4], hits


def test_control_rule_3d_dl_iterate_and_cfunc():
    sample = (
        "import ctypes\n"
        "def bad(libc):\n"
        "    cb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)\n"
        "    libc.dl_iterate_phdr(cb(lambda p: 0), None)\n"
        "    getattr(libc, 'dl_iterate_phdr')\n"
        "def good(fd):\n"
        "    return os.pread(fd, 64, 0)\n"
    )
    hits = scan_dl_iterate_and_ctypes_callbacks(sample, "services/lxkit/src/lxkit/example.py")
    assert [ln for ln, _ in hits] == [3, 4, 5], hits


def test_control_rule_3e_thread_worker_imports():
    sample = (
        "import threading\n"
        "def _helper_bad():\n"
        "    import shutil\n"
        "    return shutil\n"
        "def launcher_bad():\n"
        "    def _w1():\n"
        "        from foo import bar\n"
        "        return bar\n"
        "    def _w2():\n"
        "        return _helper_bad()\n"
        "    threading.Thread(target=_w1, daemon=True).start()\n"
        "    threading.Thread(target=_w2, daemon=True).start()\n"
        "def launcher_good():\n"
        "    from foo import bar\n"
        "    def _w():\n"
        "        return bar()\n"
        "    threading.Thread(target=_w, daemon=True).start()\n"
    )
    hits = scan_thread_worker_imports(sample, "src/ffi/example.py")
    assert [ln for ln, _ in hits] == [11, 12], hits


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
