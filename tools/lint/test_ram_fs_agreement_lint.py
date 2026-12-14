"""AST lint gate (Wave 28E): host RAM / device memory / filesystem cross-rank agreement (Bug Class #4).

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_ram_fs_agreement_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces four structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 4A — Single owner for raw host RAM / cgroup / disk probes**:
   forbids ``/proc/meminfo``, ``/sys/fs/cgroup``, ``psutil.virtual_memory``,
   ``os.sysconf("SC_PHYS_PAGES"|"SC_AVPHYS_PAGES")``, and ``shutil.disk_usage``
   everywhere outside ``src/common/gpu_utils.py`` (and restricts ``os.statvfs``
   to ``src/file_io/_slab_io_rank.py``).
2. **Rule 4B — No branching on rank-local memory helpers & no un-agreed ``memory_stats()``
   budget helpers**:
   forbids ``if``/``while``/ternary branching on rank-local host memory helpers
   outside ``gpu_utils.py`` / ``production_report.py`` without process agreement,
   and forbids defining helpers that read ``bytes_limit`` / ``largest_free_block_bytes``
   from ``memory_stats()`` and return a budget without calling an agreement helper.
3. **Rule 4C — No dynamic memory probes directly inside ``@lru_cache`` / ``@cache`` / ``@cached_property``**:
   forbids calling ``memory.room``, ``shared_device_room``, ``host_bytes_per_process``,
   ``detect_host_ram_budget``, ``get_host_memory_available_gb``, or ``memory_stats``
   during cache population (nested closures returned by the cached factory are permitted).
4. **Rule 4D — No un-agreed filesystem existence checks inside collective functions**:
   forbids rank-local ``os.path.exists`` / ``isfile`` / ``lexists`` / ``getsize`` /
   ``Path.exists`` / ``Path.is_file`` inside functions containing collective markers
   unless wrapped in ``rank0_read_payload`` / ``rank0_read`` / ``rank0_transaction``,
   guarded by ``process_index() == 0`` / ``_rank0()``, or delegated to ``agreed_path_exists``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_RAW_RAM_OWNER = "src/common/gpu_utils.py"
_STATVFS_OWNERS = frozenset({
    "src/common/gpu_utils.py",
    "src/file_io/_slab_io_rank.py",
})

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_4A_RATCHET: dict[str, int] = {
    "src/file_io/qe2wfn.py": 2,          # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

_RANK_LOCAL_MEM_HELPERS = frozenset({
    "detect_host_ram_budget",
    "get_host_memory_available_gb",
    "get_host_memory_total_gb",
    "local_ranks_per_node",
})

_AGREEMENT_CALLS = frozenset({
    "all_gather_processes",
    "process_allgather",
    "agreed_chunk",
    "agreed_chunks",
    "minimum_process_budget_gb",
    "host_bytes_per_process",
})

_RULE_4B_EXEMPT = frozenset({
    "src/common/gpu_utils.py",
    "src/gw/production_report.py",
    "services/lxkit/src/lxkit/memory.py",
    "services/lxkit/src/lxkit/deck_doctor.py",  # pure diagnostic text formatter
})

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_4B_RATCHET: dict[str, int] = {
    "src/gw/gw_init.py": 1,              # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/isdf_fitting.py": 1,         # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

_DYNAMIC_MEM_PROBES = frozenset({
    "room",
    "shared_device_room",
    "host_bytes_per_process",
    "detect_host_ram_budget",
    "get_host_memory_available_gb",
    "memory_stats",
})

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_4C_RATCHET: dict[str, int] = {
    "src/gw/response_bank.py": 1,        # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}

_COLLECTIVE_MARKERS = frozenset({
    "SlabIO",
    "barrier",
    "all_gather_processes",
    "shard_map",
    "rank0_transaction",
    "host_bytes_per_process",
    "ZetaLoader",
    "shared_device_room",
})

_FS_CHECK_FUNCS = frozenset({"exists", "isfile", "is_file", "lexists", "getsize"})
_RANK0_GUARD_TOKENS = ("process_index", "process_rank", "_rank0", "is_rank0")
_RANK0_WRAPPERS = frozenset({"rank0_read_payload", "rank0_read", "rank0_transaction"})
_RULE_4D_EXEMPT = frozenset({
    "src/file_io/commit_state.py",
    "src/ffi/cpp/gate_one_odr.py",
})

#: W28E ratchet -> shrink to 0 after Builders 1 & 2 merge.
_RULE_4D_RATCHET: dict[str, int] = {
    "src/bse/bsemat_export.py": 2,       # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/_slab_io_ffi.py": 1,    # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/mpa_store.py": 1,       # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/qe2wfn.py": 1,          # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/restart_bundle.py": 3,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/sigma_checkpoint.py": 1,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/sigma_output.py": 1,    # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/static_gauge_head.py": 1,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/file_io/tangential_store.py": 3,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/downfold_run.py": 6,         # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/epsmat_export.py": 2,        # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/gw_init.py": 2,              # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/gw_output.py": 2,            # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/screening.py": 4,            # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/gw/tangential_screening.py": 1,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/isdf/galerkin.py": 4,           # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/psp/orbital_magnetization.py": 1,  # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
    "src/psp/run_nscf.py": 1,            # W28E ratchet -> shrink to 0 after Builders 1 & 2 merge
}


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


def _own_fn_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def scan_raw_host_ram_probes(source: str, relpath: str) -> list[tuple[int, str]]:
    """Rule 4A: return ``[(lineno, detail)]`` for raw host RAM / cgroup / disk probes."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if relpath != _RAW_RAM_OWNER:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for tok in ("/proc/meminfo", "/sys/fs/cgroup", "SC_PHYS_PAGES", "SC_AVPHYS_PAGES"):
                    if tok in node.value:
                        hits.append((node.lineno, f"raw {tok!r} probe outside {_RAW_RAM_OWNER}"))
                        break
            if isinstance(node, ast.Attribute) and node.attr in ("virtual_memory", "disk_usage"):
                hits.append((node.lineno, f"raw .{node.attr} probe outside {_RAW_RAM_OWNER}"))
        if relpath not in _STATVFS_OWNERS:
            if isinstance(node, ast.Attribute) and node.attr == "statvfs":
                hits.append((node.lineno, f"raw .statvfs outside {_STATVFS_OWNERS}"))
    hits.sort(key=lambda item: item[0])
    return hits


def scan_unagreed_memory_branch_and_helpers(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule 4B: detect un-agreed branching on rank-local memory helpers & un-agreed memory_stats budget helpers."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls_in_fn = {_call_name(n) for n in ast.walk(fn) if isinstance(n, ast.Call)}
        if calls_in_fn & _AGREEMENT_CALLS:
            continue

        # Part 1: if / while / ternary branching on rank-local host memory helpers
        tainted: set[str] = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                if _call_name(n.value) in _RANK_LOCAL_MEM_HELPERS:
                    for t in n.targets:
                        for sub in ast.walk(t):
                            if isinstance(sub, ast.Name):
                                tainted.add(sub.id)
            if isinstance(n, (ast.If, ast.While, ast.IfExp)):
                test = n.test
                hit = any(
                    (isinstance(sub, ast.Call) and _call_name(sub) in _RANK_LOCAL_MEM_HELPERS)
                    or (isinstance(sub, ast.Name) and sub.id in tainted)
                    for sub in ast.walk(test)
                )
                if hit:
                    hits.append((n.lineno, fn.name, f"branch on rank-local host RAM ({ast.unparse(test)[:60]})"))

        # Part 2: non-sanctioned helper reading bytes_limit / largest_free_block_bytes from memory_stats()
        has_mstats = any(
            isinstance(n, ast.Call) and _call_name(n) == "memory_stats"
            for n in ast.walk(fn)
        )
        if has_mstats:
            reads_budget_key = any(
                isinstance(n, ast.Constant) and isinstance(n.value, str)
                and n.value in ("bytes_limit", "largest_free_block_bytes")
                for n in ast.walk(fn)
            )
            returns_val = any(
                isinstance(n, ast.Return) and n.value is not None
                for n in _own_fn_nodes(fn)
            )
            if reads_budget_key and returns_val:
                hits.append((
                    fn.lineno,
                    fn.name,
                    "un-agreed memory_stats() bytes_limit/largest_free_block_bytes helper",
                ))

    hits.sort(key=lambda item: item[0])
    return hits


def _is_cache_decorator(dec: ast.expr) -> bool:
    src = ast.unparse(dec)
    return (
        any(tok in src for tok in ("lru_cache", "functools.cache", "cached_property"))
        or (isinstance(dec, ast.Name) and dec.id == "cache")
    )


def scan_dynamic_memory_probes_in_lru_cache(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule 4C: detect dynamic memory probes directly inside ``@lru_cache`` / ``@cache`` / ``@cached_property``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_is_cache_decorator(d) for d in fn.decorator_list):
            continue
        for n in _own_fn_nodes(fn):
            if isinstance(n, ast.Call):
                cn = _call_name(n)
                if cn not in _DYNAMIC_MEM_PROBES:
                    continue
                if cn == "room":
                    if not (isinstance(n.func, ast.Attribute) and "memory" in ast.unparse(n.func.value)):
                        continue
                hits.append((n.lineno, fn.name, ast.unparse(n.func)))
    hits.sort(key=lambda item: item[0])
    return hits


def _is_rank0_test(test: ast.expr) -> bool:
    s = ast.unparse(test)
    return (
        any(tok in s for tok in _RANK0_GUARD_TOKENS)
        and ("== 0" in s or "not " in s or "_rank0" in s or "is_rank0" in s)
    )


def scan_unagreed_fs_checks_in_collectives(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule 4D: detect un-agreed FS existence checks inside functions containing collective markers."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn_calls = {_call_name(n) for n in ast.walk(fn) if isinstance(n, ast.Call)}
        if not (fn_calls & _COLLECTIVE_MARKERS):
            continue
        r0_cbs: set[str] = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and _call_name(n) in _RANK0_WRAPPERS:
                for a in n.args:
                    if isinstance(a, ast.Name):
                        r0_cbs.add(a.id)

        def _walk_fs(node: ast.AST, under_r0: bool) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn:
                if node.name in r0_cbs:
                    return
            if isinstance(node, ast.Call):
                cn = _call_name(node)
                if cn in _RANK0_WRAPPERS or cn == "agreed_path_exists":
                    return
                if not under_r0 and isinstance(node.func, ast.Attribute) and node.func.attr in _FS_CHECK_FUNCS:
                    recv = ast.unparse(node.func.value)
                    recv_l = recv.lower()
                    if (
                        "os.path" in recv
                        or recv in ("path", "p", "Path")
                        or node.func.attr in ("is_file", "lexists", "getsize")
                        or any(tok in recv_l for tok in ("path", "file", "artifact", "source", "dir"))
                    ):
                        hits.append((node.lineno, fn.name, ast.unparse(node)[:60]))
            if isinstance(node, ast.If):
                if _is_rank0_test(node.test):
                    for s in node.body:
                        _walk_fs(s, True)
                    for s in node.orelse:
                        _walk_fs(s, under_r0)
                    return
            for ch in ast.iter_child_nodes(node):
                _walk_fs(ch, under_r0)

        _walk_fs(fn, False)

    return sorted(set(hits))


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================


def test_single_owner_raw_host_ram_probes():
    """Rule 4A: zero raw /proc/meminfo, /sys/fs/cgroup, SC_PHYS_PAGES, virtual_memory, disk_usage outside gpu_utils."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        hits = scan_raw_host_ram_probes(path.read_text(encoding="utf-8"), rel)
        budget = _RULE_4A_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE ram-fs-agreement (Rule 4A raw host RAM probe): got bespoke host memory/cgroup/disk "
        "probe outside src/common/gpu_utils.py [" + " | ".join(violations) + "]; "
        "want common.gpu_utils.host_bytes_per_process / get_host_memory_total_gb / "
        "get_host_memory_available_gb; why bespoke probes miss cgroup inactive_file reclaim, "
        "SLURM caps, and multi-rank agreement; fix delegate to common.gpu_utils."
    )


def test_no_unagreed_memory_branch_or_budget_helpers():
    """Rule 4B: zero un-agreed branches on rank-local memory helpers or un-agreed memory_stats() budget helpers."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _RULE_4B_EXEMPT or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if not (any(k in text for k in _RANK_LOCAL_MEM_HELPERS) or "memory_stats" in text):
            continue
        hits = scan_unagreed_memory_branch_and_helpers(text, rel)
        budget = _RULE_4B_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE ram-fs-agreement (Rule 4B un-agreed memory helper/branch): got rank-local host/device "
        "memory helper or branch without cross-rank agreement [" + " | ".join(violations) + "]; "
        "want common.gpu_utils.host_bytes_per_process() / device_budget_bytes() or "
        "all_gather_processes() + min; why heterogeneous rank memory causes divergent XLA "
        "compiles and silent NCCL deadlocks; fix agree the value across processes."
    )


def test_no_dynamic_memory_probes_inside_lru_cache():
    """Rule 4C: zero dynamic memory probes directly inside @lru_cache / @cache / @cached_property."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "cache" not in text:
            continue
        hits = scan_dynamic_memory_probes_in_lru_cache(text, rel)
        budget = _RULE_4C_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE ram-fs-agreement (Rule 4C memory probe in @lru_cache): got dynamic memory probe "
        "inside a cached factory [" + " | ".join(violations) + "]; "
        "want probing and quantizing memory outside the @lru_cache wrapper and passing it as an "
        "explicit cache key; why caching live room freezes stale HBM occupancy and can deadlock "
        "all_gather_processes on divergent LRU hits/misses; fix move probe outside @lru_cache."
    )


def test_no_unagreed_fs_existence_checks_in_collectives():
    """Rule 4D: zero un-agreed filesystem existence checks inside collective functions."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _RULE_4D_EXEMPT or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if not any(k in text for k in _FS_CHECK_FUNCS):
            continue
        hits = scan_unagreed_fs_checks_in_collectives(text, rel)
        budget = _RULE_4D_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE ram-fs-agreement (Rule 4D un-agreed FS check in collective): got rank-local "
        "exists/isfile/lexists/getsize check inside a collective function ["
        + " | ".join(violations)
        + "]; want agreed_path_exists(...) or rank0_read_payload(...) / process_index() == 0; "
        "why stale negative Lustre/DVS dentry caches diverge rank paths before barriers/SlabIO "
        "and deadlock; fix agree filesystem existence from rank 0."
    )


# ===========================================================================
# Negative & positive control self-tests
# ===========================================================================


def test_control_rule_4a_raw_ram():
    sample = (
        "import os, shutil, psutil\n"
        "def bad():\n"
        "    open('/proc/meminfo')\n"
        "    open('/sys/fs/cgroup/memory.max')\n"
        "    os.sysconf('SC_PHYS_PAGES')\n"
        "    psutil.virtual_memory()\n"
        "    shutil.disk_usage('.')\n"
        "    os.statvfs('.')\n"
    )
    hits = scan_raw_host_ram_probes(sample, "src/centroid/example.py")
    assert [ln for ln, _ in hits] == [3, 4, 5, 6, 7, 8], hits
    assert scan_raw_host_ram_probes(sample, "src/common/gpu_utils.py") == []


def test_control_rule_4b_unagreed_memory():
    sample = (
        "def bad_branch():\n"
        "    gb = get_host_memory_available_gb()\n"
        "    if gb > 16:\n"
        "        return True\n"
        "    return False\n"
        "def bad_budget(d):\n"
        "    st = d.memory_stats()\n"
        "    return int(st.get('bytes_limit', 0))\n"
        "def good_agreed_budget(d):\n"
        "    st = d.memory_stats()\n"
        "    lim = int(st.get('bytes_limit', 0))\n"
        "    return int(min(all_gather_processes([lim])))\n"
        "def good_peak_telemetry(d):\n"
        "    st = d.memory_stats()\n"
        "    return int(st.get('peak_bytes_in_use', 0))\n"
    )
    hits = scan_unagreed_memory_branch_and_helpers(sample, "src/centroid/example.py")
    assert [ln for ln, _, _ in hits] == [3, 6], hits


def test_control_rule_4c_lru_cache_memory():
    sample = (
        "from functools import lru_cache\n"
        "@lru_cache(maxsize=8)\n"
        "def bad_cached(n):\n"
        "    r = shared_device_room('stage')\n"
        "    return n + r\n"
        "@lru_cache(maxsize=8)\n"
        "def good_closure_factory(n):\n"
        "    def run(x):\n"
        "        r = memory.room()\n"
        "        return x + r\n"
        "    return run\n"
    )
    hits = scan_dynamic_memory_probes_in_lru_cache(sample, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [4], hits


def test_control_rule_4d_unagreed_fs_collective():
    sample = (
        "import os\n"
        "def bad_collective(path, mesh):\n"
        "    if not os.path.exists(path):\n"
        "        return None\n"
        "    barrier('sync')\n"
        "def good_collective_agreed(path, mesh):\n"
        "    if not agreed_path_exists(path):\n"
        "        return None\n"
        "    barrier('sync')\n"
        "def good_collective_rank0(path, mesh):\n"
        "    if jax.process_index() == 0:\n"
        "        ok = os.path.exists(path)\n"
        "    barrier('sync')\n"
    )
    hits = scan_unagreed_fs_checks_in_collectives(sample, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [3], hits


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
