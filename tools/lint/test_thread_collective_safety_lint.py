"""AST lint gate (Wave 28E): thread / collective safety & executor hygiene (Bug Class #3).

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_thread_collective_safety_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces three structural invariants across ``src/`` and ``services/*/src/``:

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

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_3A_RATCHET: dict[str, int] = {
    "src/file_io/_slab_io_rank.py": 3,   # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/isdf/zeta_mubatch.py": 2,       # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_3B_RATCHET: dict[str, int] = {
    "services/minimax/src/minimax/uniform_rule.py": 1,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/common/collectives.py": 1,                     # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/ffi/fft.py": 2,                                # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/_slab_io_rank.py": 4,                  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/ppm_sigma.py": 3,                           # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_3C_RATCHET: dict[str, int] = {
    "src/common/collectives.py": 1,      # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/isdf/zeta_mubatch.py": 1,       # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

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
_POOL_RECV_TOKENS = ("pool", "exec", "ex", "io", "drain", "worker")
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
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if ".submit(" not in text and ".map(" not in text:
            continue
        hits = scan_undrained_thread_futures(text, rel)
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
        "def launcher(pool, x, fd):\n"
        "    t = threading.Thread(target=bad_worker, args=(x,))\n"
        "    f1 = pool.submit(bad_worker, x)\n"
        "    f2 = pool.submit(good_worker, fd, 64, 0)\n"
        "    return t, f1, f2\n"
    )
    hits = scan_thread_worker_collective_safety(sample, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [7, 8], hits


def test_control_rule_3b_undrained_futures():
    sample = (
        "from concurrent.futures import ThreadPoolExecutor, wait\n"
        "def bad_undrained(pool, items):\n"
        "    futs = [pool.submit(work, x) for x in items]\n"
        "    return [f.result() for f in futs]\n"
        "def bad_map(items):\n"
        "    return list(_row_pool().map(work, items))\n"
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
    assert [ln for ln, _, _ in hits] == [3, 6], hits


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
