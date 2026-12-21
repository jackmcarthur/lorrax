"""AST lint gate (Wave 40): cross-cluster portability & ROCm/JAX 0.9.1 invariants (Rules P-1 to P-6).

Pure-stdlib login-node gate (zero JAX, NumPy, or ``src`` imports) runnable with
plain ``python3 tools/lint/test_cluster_portability_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces six permanent cross-cluster portability rules derived from Frontier
MI250X / JAX 0.9.1 bring-up bugs (``docs/architecture/rocm_leg.md#portability``):

1. **Rule P-1 — Zero ``jnp.argsort`` permutation inversion (strict 0):**
   Forbids ``jnp.argsort(x)`` where ``x`` was produced by ``jnp.argsort(...)``
   in the same function (directly nested or via intra-function variable /
   wrapper propagation). Triggers upstream JAX 0.9.1 XLA ROCm
   ``permutation_sort_simplifier`` ``s32[] vs s64[]`` HLO verification crash;
   use $O(n)$ scatter ``.at[b_idx, order].set(...)`` instead.
2. **Rule P-2 — Dual ``.cubin`` + ``.hsaco`` RTC image checks in ``src/ffi/`` (strict 0):**
   Flags ``.endswith(".cubin")`` or literal ``".cubin"`` / ``"*.cubin"`` image
   filters in ``src/ffi/`` unless ``".hsaco"`` or ``RTC_IMAGE_EXTS`` is handled
   alongside it.
3. **Rule P-3 — No hardcoded ``build_ffi_cuda.sh`` on leg-neutral paths:**
   Flags hardcoded ``"build_ffi_cuda.sh"`` in ``src/`` and ``services/*/src/``
   outside canonical CUDA/leg tables (``legs.py``, ``_cusolvermp.py``,
   multi-leg ``{"CUDA": ..., "ROCM": ...}`` dicts, explicit multi-leg branches,
   or CUDA-only ``get_lib("CUDA")`` / ``loaded_lib("CUDA")`` error paths).
   Pinned with an exact bidirectional ratchet for remaining legacy sites.
4. **Rule P-4 — No bare ``PSCRATCH`` without generic ``SCRATCH`` / ``MEMBERWORK`` or ``node_local_nvme_dir``:**
   - ``P-4a`` (strict 0): every env lookup or env-key table referencing
     ``"PSCRATCH"`` must also handle generic ``"SCRATCH"`` / ``"MEMBERWORK"``
     or ``node_local_nvme_dir()``.
   - ``P-4b`` (exact bidirectional ratchet): non-docstring diagnostic hints
     naming ``PSCRATCH`` without generic ``SCRATCH`` / ``MEMBERWORK`` /
     ``/mnt/bb`` / ``Frontier``.
5. **Rule P-5 — No bare ``SLURM_NTASKS_PER_NODE`` without ``SLURM_TASKS_PER_NODE`` fallback (strict 0):**
   - Outside the three canonical owners (``src/common/gpu_utils.py``,
     ``src/common/jax_compile_cache.py``, ``src/ffi/fft.py``), forbids
     ``"SLURM_NTASKS_PER_NODE"`` lookups (use ``common.gpu_utils.local_ranks_per_node()``).
   - Inside those three owners, every scope referencing ``"SLURM_NTASKS_PER_NODE"``
     must also carry a ``"SLURM_TASKS_PER_NODE"`` fallback.
6. **Rule P-6 — ``config/frontier/rocm_env.sh`` multi-node safety (strict 0):**
   Asserts ``config/frontier/rocm_env.sh`` uses a shared/overridable
   ``$HOME/.cache`` (``LORRAX_ROCR_SHIM_DIR``) primary path for the
   ``rocr-hmem`` ``libhsa-runtime64.so`` symlink and confines any ``/tmp/``
   path strictly to a conditional fallback branch.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROCM_ENV_PATH = ROOT / "config" / "frontier" / "rocm_env.sh"

#: Canonical leg/CUDA modules permitted to name ``build_ffi_cuda.sh`` directly.
_CUDA_BUILD_SCRIPT_OWNERS = frozenset({
    "services/lxkit/src/lxkit/legs.py",
    "services/distrib_la/src/distrib_la/_cusolvermp.py",
})

#: Exact bidirectional ratchet for remaining leg-neutral ``build_ffi_cuda.sh`` hints.
#: Numbers may only shrink (an unexpected increase OR stale over-allowance fails).
_LEGACY_CUDA_BUILD_SCRIPT_RATCHET: dict[str, int] = {
    "src/file_io/_slab_io_ffi.py": 1,  # CUDA+CPU hint missing ROCm leg
}

#: Exact bidirectional ratchet for remaining Perlmutter-only ``$PSCRATCH`` hints.
#: Numbers may only shrink (an unexpected increase OR stale over-allowance fails).
_LEGACY_PSCRATCH_HINT_RATCHET: dict[str, int] = {
    "src/file_io/qe2wfn.py": 1,
    "src/file_io/restart_bundle.py": 1,
    "src/file_io/slab_io.py": 2,
    "src/gw/mpa/poles.py": 1,
}

#: Canonical owners permitted to inspect ``SLURM_NTASKS_PER_NODE`` (with mandatory
#: ``SLURM_TASKS_PER_NODE`` fallback in every scope).
_SLURM_TPN_OWNERS = frozenset({
    "src/common/gpu_utils.py",
    "src/common/jax_compile_cache.py",
    "src/ffi/fft.py",
})

_GENERIC_SCRATCH_RE = re.compile(
    r"(?:\bSCRATCH\b|\bMEMBERWORK\b|\bBBPATH\b|/mnt/bb|\b[Ff]rontier\b)",
)

_PERMUTATION_WRAPPER_METHODS = frozenset({
    "astype",
    "reshape",
    "squeeze",
    "ravel",
    "flatten",
    "copy",
    "transpose",
    "swapaxes",
})

_PERMUTATION_WRAPPER_FUNCS = frozenset({
    "asarray",
    "array",
    "reshape",
    "squeeze",
    "astype",
    "stop_gradient",
    "int32",
    "int64",
    "uint32",
    "uint64",
})


# ---------------------------------------------------------------------------
# Repo & AST helpers (pure stdlib)
# ---------------------------------------------------------------------------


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


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Return ``id(node)`` of every module/class/function docstring ``ast.Constant``."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _joined_str_text(node: ast.JoinedStr) -> str:
    """Reconstruct static text parts of an f-string for literal-token inspection."""
    parts: list[str] = []
    for val in node.values:
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            parts.append(val.value)
        else:
            parts.append("{}")
    return "".join(parts)


def _iter_non_doc_strings(node: ast.AST, doc_ids: set[int]):
    """Yield ``(ast_node, text)`` for non-docstring string expressions (collapsing f-strings)."""
    inside_joined: set[int] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.JoinedStr):
            for part in ast.walk(sub):
                if part is not sub and isinstance(part, ast.Constant):
                    inside_joined.add(id(part))
    for sub in ast.walk(node):
        if isinstance(sub, ast.JoinedStr):
            yield sub, _joined_str_text(sub)
        elif (
            isinstance(sub, ast.Constant)
            and isinstance(sub.value, str)
            and id(sub) not in doc_ids
            and id(sub) not in inside_joined
        ):
            yield sub, sub.value


def _check_exact_ratchet(
    rule_name: str,
    finder,
    ratchet: dict[str, int],
    sources: list[Path],
    root: Path = ROOT,
    *,
    fast_needle: str = "",
) -> list[str]:
    """Bidirectional exact ratchet: both excess hits AND stale/over-sized allowlist entries fail."""
    violations: list[str] = []
    seen_counts: dict[str, int] = {}
    needle_low = fast_needle.lower()
    for path in sources:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        if needle_low and needle_low not in text.lower():
            hits = []
        else:
            hits = finder(text, rel=rel)
        if hits:
            seen_counts[rel] = len(hits)
        allowed = int(ratchet.get(rel, 0))
        if len(hits) > allowed:
            details = "; ".join(f"L{ln}: {msg}" for ln, msg in hits[:5])
            if len(hits) > 5:
                details += f" (+{len(hits) - 5} more)"
            violations.append(
                f"[{rule_name}] {rel}: found {len(hits)} site(s), allowed={allowed}: {details}"
            )
        elif len(hits) < allowed:
            violations.append(
                f"[{rule_name}] {rel}: stale ratchet allowed={allowed}, actual={len(hits)} "
                f"— tighten ratchet to {len(hits)} (or delete entry if 0)"
            )
    for rel, allowed in sorted(ratchet.items()):
        if rel not in seen_counts and allowed > 0 and not (root / rel).is_file():
            violations.append(
                f"[{rule_name}] {rel}: stale ratchet entry for removed file (allowed={allowed})"
            )
    return violations


# ---------------------------------------------------------------------------
# Rule P-1: Zero jnp.argsort permutation inversion
# ---------------------------------------------------------------------------


def _collect_jax_argsort_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return ``(jax_mod_aliases, bare_argsort_names)`` for JAX numpy/lax imports."""
    mod_aliases: set[str] = {"jnp", "lax"}
    bare_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("jax.numpy", "jax.lax"):
                    if alias.asname:
                        mod_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                if mod == "jax" and alias.name in ("numpy", "lax"):
                    mod_aliases.add(local)
                elif mod in ("jax.numpy", "jax.lax") and alias.name == "argsort":
                    bare_names.add(local)
                elif mod in ("numpy",) and alias.name == "argsort":
                    bare_names.discard(local)
    return mod_aliases, bare_names


def _is_jax_argsort_call(
    node: ast.AST,
    mod_aliases: set[str],
    bare_names: set[str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id in bare_names
    if isinstance(fn, ast.Attribute) and fn.attr == "argsort":
        val = fn.value
        if isinstance(val, ast.Name) and val.id in mod_aliases:
            return True
        if (
            isinstance(val, ast.Attribute)
            and val.attr in ("numpy", "lax")
            and isinstance(val.value, ast.Name)
            and val.value.id == "jax"
        ):
            return True
    return False


def _argsort_input_expr(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg in ("a", "x", "operand"):
            return kw.value
    return None


def _expr_is_argsort_tainted(
    expr: ast.AST | None,
    tainted_vars: set[str],
    mod_aliases: set[str],
    bare_names: set[str],
) -> bool:
    """True when ``expr`` directly evaluates to a ``jnp.argsort`` result or wrapper around one."""
    if expr is None:
        return False
    if _is_jax_argsort_call(expr, mod_aliases, bare_names):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in tainted_vars
    if isinstance(expr, ast.Subscript):
        return _expr_is_argsort_tainted(expr.value, tainted_vars, mod_aliases, bare_names)
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Attribute) and fn.attr in _PERMUTATION_WRAPPER_METHODS:
            return _expr_is_argsort_tainted(fn.value, tainted_vars, mod_aliases, bare_names)
        if (
            (isinstance(fn, ast.Name) and fn.id in _PERMUTATION_WRAPPER_FUNCS)
            or (isinstance(fn, ast.Attribute) and fn.attr in _PERMUTATION_WRAPPER_FUNCS)
        ) and expr.args:
            return _expr_is_argsort_tainted(expr.args[0], tainted_vars, mod_aliases, bare_names)
    if isinstance(expr, ast.IfExp):
        return (
            _expr_is_argsort_tainted(expr.body, tainted_vars, mod_aliases, bare_names)
            or _expr_is_argsort_tainted(expr.orelse, tainted_vars, mod_aliases, bare_names)
        )
    if isinstance(expr, ast.NamedExpr):
        return _expr_is_argsort_tainted(expr.value, tainted_vars, mod_aliases, bare_names)
    return False


def _assign_target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_assign_target_names(elt))
        return out
    return []


def _scan_expr_for_argsort_inversion(
    expr: ast.AST,
    tainted_vars: set[str],
    mod_aliases: set[str],
    bare_names: set[str],
    hits: list[tuple[int, str]],
) -> None:
    """Walk an expression (excluding nested defs/lambdas) for ``jnp.argsort(<tainted>)``."""
    for sub in ast.walk(expr):
        if _is_jax_argsort_call(sub, mod_aliases, bare_names):
            inp = _argsort_input_expr(sub)
            if _expr_is_argsort_tainted(inp, tainted_vars, mod_aliases, bare_names):
                hits.append((
                    int(sub.lineno),
                    "jnp.argsort() inverting an argsort permutation triggers JAX 0.9.1 XLA ROCm "
                    "permutation_sort_simplifier crash — use O(n) scatter .at[b_idx, order].set(...)",
                ))


def _scan_stmt_block_p1(
    stmts: list[ast.stmt],
    inherited_taint: set[str],
    mod_aliases: set[str],
    bare_names: set[str],
    hits: list[tuple[int, str]],
    *,
    conditional: bool = False,
) -> set[str]:
    tainted = set(inherited_taint)
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Nested function inherits enclosing closure's tainted names, but does not mutate outer taint.
            for dec in stmt.decorator_list:
                _scan_expr_for_argsort_inversion(dec, tainted, mod_aliases, bare_names, hits)
            param_names = {
                a.arg for a in (
                    list(stmt.args.posonlyargs)
                    + list(stmt.args.args)
                    + list(stmt.args.kwonlyargs)
                )
            }
            if stmt.args.vararg:
                param_names.add(stmt.args.vararg.arg)
            if stmt.args.kwarg:
                param_names.add(stmt.args.kwarg.arg)
            inner_taint = tainted - param_names
            _scan_stmt_block_p1(stmt.body, inner_taint, mod_aliases, bare_names, hits)
            continue
        if isinstance(stmt, ast.ClassDef):
            _scan_stmt_block_p1(stmt.body, set(), mod_aliases, bare_names, hits)
            continue

        # Check all expressions belonging directly to this statement header (not sub-blocks).
        skip_fields = {"body", "orelse", "finalbody", "handlers"}
        for field, value in ast.iter_fields(stmt):
            if field in skip_fields:
                continue
            if isinstance(value, ast.AST):
                _scan_expr_for_argsort_inversion(value, tainted, mod_aliases, bare_names, hits)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        _scan_expr_for_argsort_inversion(item, tainted, mod_aliases, bare_names, hits)

        # Update taint on assignments.
        if isinstance(stmt, ast.Assign):
            rhs_tainted = _expr_is_argsort_tainted(stmt.value, tainted, mod_aliases, bare_names)
            for tgt in stmt.targets:
                for name in _assign_target_names(tgt):
                    if rhs_tainted:
                        tainted.add(name)
                    elif not conditional:
                        tainted.discard(name)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            rhs_tainted = _expr_is_argsort_tainted(stmt.value, tainted, mod_aliases, bare_names)
            for name in _assign_target_names(stmt.target):
                if rhs_tainted:
                    tainted.add(name)
                elif not conditional:
                    tainted.discard(name)

        # Recurse into compound sub-blocks conservatively unioning branch taints.
        if isinstance(stmt, ast.If):
            t_body = _scan_stmt_block_p1(
                stmt.body, tainted, mod_aliases, bare_names, hits, conditional=True,
            )
            t_else = _scan_stmt_block_p1(
                stmt.orelse, tainted, mod_aliases, bare_names, hits, conditional=True,
            )
            tainted = t_body | t_else
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            t_body = _scan_stmt_block_p1(
                stmt.body, tainted, mod_aliases, bare_names, hits, conditional=True,
            )
            t_else = _scan_stmt_block_p1(
                stmt.orelse, tainted, mod_aliases, bare_names, hits, conditional=True,
            )
            tainted = tainted | t_body | t_else
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            tainted = _scan_stmt_block_p1(
                stmt.body, tainted, mod_aliases, bare_names, hits, conditional=conditional,
            )
        elif isinstance(stmt, ast.Try):
            t_body = _scan_stmt_block_p1(
                stmt.body, tainted, mod_aliases, bare_names, hits, conditional=True,
            )
            t_out = tainted | t_body
            for h in stmt.handlers:
                t_out |= _scan_stmt_block_p1(
                    h.body, t_out, mod_aliases, bare_names, hits, conditional=True,
                )
            if stmt.orelse:
                t_out |= _scan_stmt_block_p1(
                    stmt.orelse, t_out, mod_aliases, bare_names, hits, conditional=True,
                )
            if stmt.finalbody:
                t_out = _scan_stmt_block_p1(
                    stmt.finalbody, t_out, mod_aliases, bare_names, hits, conditional=True,
                )
            tainted = t_out
    return tainted


def find_argsort_inversion_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Rule P-1: flag ``jnp.argsort(x)`` where ``x`` comes from ``jnp.argsort(...)``."""
    if "argsort" not in source:
        return []
    tree = ast.parse(source, filename=rel)
    mod_aliases, bare_names = _collect_jax_argsort_aliases(tree)
    hits: list[tuple[int, str]] = []
    _scan_stmt_block_p1(tree.body, set(), mod_aliases, bare_names, hits)
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule P-2: Dual .cubin + .hsaco RTC image checks in src/ffi/
# ---------------------------------------------------------------------------


def _expr_has_hsaco_or_exts(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ".hsaco" in sub.value.lower():
            return True
        if isinstance(sub, ast.Name) and sub.id == "RTC_IMAGE_EXTS":
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == "RTC_IMAGE_EXTS":
            return True
    return False


def _expr_has_cubin_filter_literal(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            low = sub.value.strip().lower()
            if low == ".cubin" or low.endswith(".cubin"):
                return True
    return False


def find_cubin_only_filters_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Rule P-2: flag ``.cubin``-only filters in ``src/ffi/`` without ``.hsaco`` / ``RTC_IMAGE_EXTS``."""
    if not rel.startswith("src/ffi/") or "cubin" not in source.lower():
        return []
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        # (a) .endswith(".cubin") or .endswith((".cubin",)) without ".hsaco"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "endswith"
            and node.args
        ):
            arg0 = node.args[0]
            if _expr_has_cubin_filter_literal(arg0) and not _expr_has_hsaco_or_exts(arg0):
                hits.append((
                    int(node.lineno),
                    ".endswith('.cubin') misses ROCm '.hsaco' images — use RTC_IMAGE_EXTS or ('.cubin', '.hsaco')",
                ))

        # (b) glob/rglob/fnmatch("*.cubin") without ".hsaco"
        if isinstance(node, ast.Call):
            fn = node.func
            fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fname in ("glob", "rglob", "fnmatch", "fnmatchcase", "filter"):
                if any(_expr_has_cubin_filter_literal(a) for a in node.args) and not _expr_has_hsaco_or_exts(node):
                    hits.append((
                        int(node.lineno),
                        f"{fname}('*.cubin') misses ROCm '.hsaco' images — handle RTC_IMAGE_EXTS / '.hsaco'",
                    ))

        # (c) == ".cubin" / in (".cubin",) without ".hsaco"
        if isinstance(node, ast.Compare):
            if _expr_has_cubin_filter_literal(node) and not _expr_has_hsaco_or_exts(node):
                hits.append((
                    int(node.lineno),
                    "literal '.cubin' comparison without '.hsaco' / RTC_IMAGE_EXTS",
                ))

    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule P-3: No hardcoded build_ffi_cuda.sh on leg-neutral paths
# ---------------------------------------------------------------------------


def _dict_is_multileg_cuda_entry(dct: ast.Dict, target_node: ast.AST) -> bool:
    """True when ``target_node`` is the value of ``'CUDA'`` in a dict that also has a ``'ROCM'`` key."""
    has_rocm = any(
        isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.upper() == "ROCM"
        for k in dct.keys
    )
    if not has_rocm:
        return False
    for k, v in zip(dct.keys, dct.values):
        if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.upper() == "CUDA":
            if any(sub is target_node for sub in ast.walk(v)):
                return True
    return False


def _scope_is_cuda_only_or_multileg(scope: ast.AST, doc_ids: set[int]) -> bool:
    """True when ``scope`` also mentions ``build_ffi_rocm.sh`` or is explicitly scoped to CUDA."""
    for _, txt in _iter_non_doc_strings(scope, doc_ids):
        if "build_ffi_rocm.sh" in txt:
            return True
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for sub in ast.walk(scope):
            if isinstance(sub, ast.Call):
                fn = sub.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fname in ("get_lib", "loaded_lib") and sub.args:
                    a0 = sub.args[0]
                    if isinstance(a0, ast.Constant) and a0.value == "CUDA":
                        return True
    return False


def find_hardcoded_cuda_build_script_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Rule P-3: flag hardcoded ``build_ffi_cuda.sh`` outside CUDA-only / multi-leg paths."""
    if rel in _CUDA_BUILD_SCRIPT_OWNERS or "build_ffi_cuda.sh" not in source:
        return []
    tree = ast.parse(source, filename=rel)
    doc_ids = _docstring_node_ids(tree)
    hits: list[tuple[int, str]] = []

    # Map each node to its enclosing function (if any) and enclosing Dicts.
    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    def _enclosing_fn(n: ast.AST) -> ast.AST | None:
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return cur
            cur = parent_map.get(id(cur))
        return None

    def _in_multileg_dict(n: ast.AST) -> bool:
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, ast.Dict) and _dict_is_multileg_cuda_entry(cur, n):
                return True
            cur = parent_map.get(id(cur))
        return False

    for node, txt in _iter_non_doc_strings(tree, doc_ids):
        if "build_ffi_cuda.sh" not in txt:
            continue
        if _in_multileg_dict(node):
            continue
        if "build_ffi_rocm.sh" in txt:
            continue
        fn = _enclosing_fn(node)
        if fn is not None and _scope_is_cuda_only_or_multileg(fn, doc_ids):
            continue
        hits.append((
            int(node.lineno),
            "hardcoded 'build_ffi_cuda.sh' on leg-neutral path — resolve via lxkit.LEGS[platform].build_script",
        ))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule P-4: No bare PSCRATCH without generic SCRATCH/MEMBERWORK or node_local_nvme_dir
# ---------------------------------------------------------------------------


def _scope_has_portable_scratch(scope: ast.AST, doc_ids: set[int]) -> bool:
    """True when ``scope`` handles generic SCRATCH/MEMBERWORK or calls node_local_nvme_dir."""
    for sub in ast.walk(scope):
        if isinstance(sub, ast.Name) and sub.id in ("node_local_nvme_dir", "_verified_local_nvme_dir"):
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in ("node_local_nvme_dir", "_verified_local_nvme_dir"):
            return True
    for _, txt in _iter_non_doc_strings(scope, doc_ids):
        if _GENERIC_SCRATCH_RE.search(txt):
            return True
    return False


def _is_env_key_pscratch_node(node: ast.AST, parent_map: dict[int, ast.AST]) -> bool:
    """True when string literal ``'PSCRATCH'`` is used as an env-lookup key (get/getenv/[]/tuple)."""
    if not (isinstance(node, ast.Constant) and node.value == "PSCRATCH"):
        return False
    par = parent_map.get(id(node))
    if isinstance(par, (ast.Tuple, ast.List, ast.Set)):
        return True
    if isinstance(par, ast.Subscript):
        return True
    if isinstance(par, ast.Call):
        fn = par.func
        fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if fname in ("get", "getenv", "pop"):
            return True
    return False


def find_bare_pscratch_env_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Rule P-4a (strict 0): flag bare ``PSCRATCH`` env lookups without generic SCRATCH/MEMBERWORK/NVMe."""
    if "PSCRATCH" not in source:
        return []
    tree = ast.parse(source, filename=rel)
    doc_ids = _docstring_node_ids(tree)
    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    def _enclosing_scope(n: ast.AST) -> ast.AST:
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return cur
            cur = parent_map.get(id(cur))
        # Module-level: use enclosing statement rather than whole module.
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, ast.stmt):
                return cur
            cur = parent_map.get(id(cur))
        return tree

    hits: list[tuple[int, str]] = []
    for node, txt in _iter_non_doc_strings(tree, doc_ids):
        if txt != "PSCRATCH" or not _is_env_key_pscratch_node(node, parent_map):
            continue
        scope = _enclosing_scope(node)
        if not _scope_has_portable_scratch(scope, doc_ids):
            hits.append((
                int(node.lineno),
                "bare 'PSCRATCH' env lookup without generic SCRATCH/MEMBERWORK or node_local_nvme_dir()",
            ))
    return sorted(set(hits))


def find_bare_pscratch_hints_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Rule P-4b (ratcheted): flag non-docstring diagnostic strings naming PSCRATCH without Frontier/generic scratch."""
    if "PSCRATCH" not in source:
        return []
    tree = ast.parse(source, filename=rel)
    doc_ids = _docstring_node_ids(tree)
    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    def _enclosing_stmt(n: ast.AST) -> ast.AST:
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, ast.stmt):
                return cur
            cur = parent_map.get(id(cur))
        return n

    seen_stmts: set[int] = set()
    hits: list[tuple[int, str]] = []
    for node, txt in _iter_non_doc_strings(tree, doc_ids):
        if "PSCRATCH" not in txt:
            continue
        if _is_env_key_pscratch_node(node, parent_map):
            continue
        stmt = _enclosing_stmt(node)
        if id(stmt) in seen_stmts:
            continue
        if not _scope_has_portable_scratch(stmt, doc_ids):
            seen_stmts.add(id(stmt))
            hits.append((
                int(node.lineno),
                "Perlmutter-only 'PSCRATCH' diagnostic string without Frontier/generic SCRATCH/MEMBERWORK/NVMe mention",
            ))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule P-5: No bare SLURM_NTASKS_PER_NODE without SLURM_TASKS_PER_NODE fallback
# ---------------------------------------------------------------------------


def find_bare_slurm_ntasks_per_node_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Rule P-5: ban ``SLURM_NTASKS_PER_NODE`` outside canonical owners, and require ``SLURM_TASKS_PER_NODE`` inside them."""
    if "SLURM_NTASKS_PER_NODE" not in source:
        return []
    tree = ast.parse(source, filename=rel)
    doc_ids = _docstring_node_ids(tree)
    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    def _enclosing_scope(n: ast.AST) -> ast.AST:
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return cur
            cur = parent_map.get(id(cur))
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, ast.stmt):
                return cur
            cur = parent_map.get(id(cur))
        return tree

    hits: list[tuple[int, str]] = []
    for node, txt in _iter_non_doc_strings(tree, doc_ids):
        if "SLURM_NTASKS_PER_NODE" not in txt:
            continue
        if rel not in _SLURM_TPN_OWNERS:
            hits.append((
                int(node.lineno),
                "SLURM_NTASKS_PER_NODE lookup outside canonical owners — use common.gpu_utils.local_ranks_per_node()",
            ))
            continue
        scope = _enclosing_scope(node)
        has_fallback = any(
            "SLURM_TASKS_PER_NODE" in s_txt
            for _, s_txt in _iter_non_doc_strings(scope, doc_ids)
        )
        if not has_fallback:
            hits.append((
                int(node.lineno),
                "SLURM_NTASKS_PER_NODE lookup missing SLURM_TASKS_PER_NODE fallback (unset under multi-node Frontier srun)",
            ))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Rule P-6: config/frontier/rocm_env.sh multi-node safety
# ---------------------------------------------------------------------------


def find_rocm_env_multinode_violations(text: str, rel: str = "config/frontier/rocm_env.sh") -> list[tuple[int, str]]:
    """Rule P-6: ``rocm_env.sh`` must default ``rocr-hmem`` to shared ``$HOME/.cache`` / ``LORRAX_ROCR_SHIM_DIR`` with guarded ``/tmp`` fallback."""
    hits: list[tuple[int, str]] = []
    shared_root_line: int | None = None
    first_tmp_line: int | None = None
    tmp_fallback_guarded = False
    if_depth = 0
    seen_shared_attempt_before_tmp = False

    for lineno, raw in enumerate(text.splitlines(), 1):
        # Strip full-line and trailing shell comments safely (ignoring # inside quotes/params).
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code = stripped

        # Track shell if/fi depth around executable lines.
        starts_if = bool(re.match(r"^if\b", code))
        ends_fi = bool(re.match(r"^fi\b", code))
        if ends_fi:
            if_depth = max(0, if_depth - 1)
            continue

        # Detect primary shared root using LORRAX_ROCR_SHIM_DIR / $HOME/.cache.
        if (
            ("LORRAX_ROCR_SHIM_DIR" in code or "$HOME/.cache" in code or "${HOME}/.cache" in code)
            and "rocr-hmem" in code
        ):
            if shared_root_line is None:
                shared_root_line = lineno
            if first_tmp_line is None:
                seen_shared_attempt_before_tmp = True

        # Detect any /tmp/ path assignment or use for rocr-hmem / shim.
        if "/tmp/" in code and ("rocr-hmem" in code or "_lorrax_base" in code or "_lorrax_shim" in code or "_lorrax_root" in code):
            if first_tmp_line is None:
                first_tmp_line = lineno
            if if_depth < 1:
                hits.append((
                    lineno,
                    f"{rel}: unconditional node-local '/tmp/' path for rocr-hmem breaks multi-node srun (-N >= 2)",
                ))
            elif shared_root_line is None:
                hits.append((
                    lineno,
                    f"{rel}: '/tmp/' path appears before shared $HOME/.cache / LORRAX_ROCR_SHIM_DIR primary root",
                ))
            else:
                tmp_fallback_guarded = True

        if starts_if:
            if_depth += 1

    if shared_root_line is None:
        hits.append((
            1,
            f"{rel}: missing shared primary root (${{LORRAX_ROCR_SHIM_DIR:-$HOME/.cache/lorrax/rocr-hmem}}) for multi-node rocr-hmem shim",
        ))
    elif first_tmp_line is not None and not seen_shared_attempt_before_tmp and not tmp_fallback_guarded:
        hits.append((
            first_tmp_line,
            f"{rel}: '/tmp/' must only be a guarded fallback after shared $HOME/.cache root",
        ))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Pytest & standalone test entry points
# ---------------------------------------------------------------------------


def test_rule_p1_no_jnp_argsort_permutation_inversion() -> None:
    sources = _repo_sources()
    violations = _check_exact_ratchet(
        "Rule P-1", find_argsort_inversion_in_source, {}, sources, fast_needle="argsort",
    )
    assert not violations, (
        "Rule P-1 violation — jnp.argsort() permutation inversion crashes JAX 0.9.1 XLA ROCm:\n  "
        + "\n  ".join(violations)
    )


def test_rule_p2_dual_cubin_hsaco_rtc_filters() -> None:
    sources = _repo_sources()
    violations = _check_exact_ratchet(
        "Rule P-2", find_cubin_only_filters_in_source, {}, sources, fast_needle="cubin",
    )
    assert not violations, (
        "Rule P-2 violation — '.cubin'-only RTC image filter misses ROCm '.hsaco':\n  "
        + "\n  ".join(violations)
    )


def test_rule_p3_no_hardcoded_cuda_build_script() -> None:
    sources = _repo_sources()
    violations = _check_exact_ratchet(
        "Rule P-3",
        find_hardcoded_cuda_build_script_in_source,
        _LEGACY_CUDA_BUILD_SCRIPT_RATCHET,
        sources,
        fast_needle="build_ffi_cuda.sh",
    )
    assert not violations, (
        "Rule P-3 violation — hardcoded build_ffi_cuda.sh on leg-neutral path:\n  "
        + "\n  ".join(violations)
    )


def test_rule_p4_no_bare_pscratch() -> None:
    sources = _repo_sources()
    env_violations = _check_exact_ratchet(
        "Rule P-4a", find_bare_pscratch_env_in_source, {}, sources, fast_needle="PSCRATCH",
    )
    hint_violations = _check_exact_ratchet(
        "Rule P-4b",
        find_bare_pscratch_hints_in_source,
        _LEGACY_PSCRATCH_HINT_RATCHET,
        sources,
        fast_needle="PSCRATCH",
    )
    violations = env_violations + hint_violations
    assert not violations, (
        "Rule P-4 violation — bare PSCRATCH without generic SCRATCH/MEMBERWORK or node_local_nvme_dir:\n  "
        + "\n  ".join(violations)
    )


def test_rule_p5_no_bare_slurm_ntasks_per_node() -> None:
    sources = _repo_sources()
    violations = _check_exact_ratchet(
        "Rule P-5",
        find_bare_slurm_ntasks_per_node_in_source,
        {},
        sources,
        fast_needle="SLURM_NTASKS_PER_NODE",
    )
    assert not violations, (
        "Rule P-5 violation — SLURM_NTASKS_PER_NODE without canonical owner / SLURM_TASKS_PER_NODE fallback:\n  "
        + "\n  ".join(violations)
    )


def test_rule_p6_rocm_env_multinode_safety() -> None:
    assert ROCM_ENV_PATH.is_file(), f"Missing {ROCM_ENV_PATH}"
    hits = find_rocm_env_multinode_violations(ROCM_ENV_PATH.read_text(encoding="utf-8"))
    assert not hits, (
        "Rule P-6 violation — config/frontier/rocm_env.sh multi-node rocr-hmem shim safety:\n  "
        + "\n  ".join(f"L{ln}: {msg}" for ln, msg in hits)
    )


def test_portability_lint_rules_catch_synthetic_regressions() -> None:
    # Rule P-1: nested and intra-function jnp.argsort inversion caught; O(n) scatter & host np.argsort allowed.
    assert find_argsort_inversion_in_source(
        "import jax.numpy as jnp\ndef f(v):\n    return jnp.argsort(jnp.argsort(v, axis=-1), axis=-1)\n",
        "src/isdf/foo.py",
    )
    assert find_argsort_inversion_in_source(
        "import jax.numpy as jnp\n"
        "def f(v):\n"
        "    order = jnp.argsort(-v, axis=-1).astype(jnp.int32)\n"
        "    return jnp.argsort(order, axis=-1)\n",
        "src/isdf/foo.py",
    )
    assert find_argsort_inversion_in_source(
        "from jax.numpy import argsort as jsort\n"
        "def f(v):\n"
        "    o = jsort(v)\n"
        "    o2 = o.reshape(-1)\n"
        "    return jsort(o2)\n",
        "src/isdf/foo.py",
    )
    assert not find_argsort_inversion_in_source(
        "import jax.numpy as jnp\n"
        "def f(v):\n"
        "    order = jnp.argsort(v, axis=-1).astype(jnp.int32)\n"
        "    return jnp.zeros_like(order).at[order].set(jnp.arange(order.shape[-1]))\n",
        "src/isdf/foo.py",
    )
    assert not find_argsort_inversion_in_source(
        "import numpy as np\ndef f(v):\n    order = np.argsort(v)\n    return np.argsort(order)\n",
        "src/tdagw/foo.py",
    )

    # Rule P-2: .cubin-only filters caught in src/ffi/; RTC_IMAGE_EXTS & dual tuples allowed.
    assert find_cubin_only_filters_in_source(
        "names = [e.name for e in entries if e.name.endswith('.cubin')]\n",
        "src/ffi/fft.py",
    )
    assert find_cubin_only_filters_in_source(
        "files = list(p.glob('*.cubin'))\n",
        "src/ffi/cache.py",
    )
    assert find_cubin_only_filters_in_source(
        "ok = ext == '.cubin'\n",
        "src/ffi/cache.py",
    )
    assert not find_cubin_only_filters_in_source(
        "names = [e.name for e in entries if e.name.endswith(RTC_IMAGE_EXTS)]\n",
        "src/ffi/fft.py",
    )
    assert not find_cubin_only_filters_in_source(
        "names = [e.name for e in entries if e.name.endswith(('.cubin', '.hsaco'))]\n",
        "src/ffi/fft.py",
    )

    # Rule P-3: hardcoded build_ffi_cuda.sh on leg-neutral path caught; legs.py / multi-leg dicts / CUDA probes allowed.
    assert find_hardcoded_cuda_build_script_in_source(
        "def err():\n    raise RuntimeError('rebuild with config/perlmutter/build_ffi_cuda.sh')\n",
        "src/gw/foo.py",
    )
    assert not find_hardcoded_cuda_build_script_in_source(
        "HINTS = {'CUDA': 'config/perlmutter/build_ffi_cuda.sh', 'ROCM': 'config/frontier/build_ffi_rocm.sh'}\n",
        "src/ffi/common/ffi_loader.py",
    )
    assert not find_hardcoded_cuda_build_script_in_source(
        "def probe():\n    lib = ffi_loader.get_lib('CUDA')\n    raise RuntimeError('config/perlmutter/build_ffi_cuda.sh')\n",
        "src/ffi/fft.py",
    )
    assert not find_hardcoded_cuda_build_script_in_source(
        "SCRIPT = 'config/perlmutter/build_ffi_cuda.sh'\n",
        "services/lxkit/src/lxkit/legs.py",
    )

    # Rule P-4: bare PSCRATCH env lookup and Perlmutter-only hint caught; portable scratch allowed.
    assert find_bare_pscratch_env_in_source(
        "import os\ndef f():\n    return os.environ.get('PSCRATCH')\n",
        "src/common/foo.py",
    )
    assert find_bare_pscratch_env_in_source(
        "import os\ndef f():\n    return os.environ['PSCRATCH']\n",
        "src/common/foo.py",
    )
    assert not find_bare_pscratch_env_in_source(
        "import os\ndef f():\n    for k in ('PSCRATCH', 'SCRATCH', 'MEMBERWORK'):\n        v = os.environ.get(k)\n",
        "src/common/foo.py",
    )
    assert not find_bare_pscratch_env_in_source(
        "import os\ndef f():\n    return node_local_nvme_dir() or os.environ.get('PSCRATCH')\n",
        "src/common/foo.py",
    )
    assert find_bare_pscratch_hints_in_source(
        "MSG = 'put tmp/ on striped scratch (Perlmutter: $PSCRATCH)'\n",
        "src/gw/foo.py",
    )
    assert not find_bare_pscratch_hints_in_source(
        "MSG = 'Perlmutter: $PSCRATCH; Frontier: /mnt/bb/$USER or $MEMBERWORK/$SLURM_JOB_ACCOUNT'\n",
        "src/gw/foo.py",
    )

    # Rule P-5: SLURM_NTASKS_PER_NODE outside canonical owners or missing SLURM_TASKS_PER_NODE caught.
    assert find_bare_slurm_ntasks_per_node_in_source(
        "import os\nn = os.environ.get('SLURM_NTASKS_PER_NODE')\n",
        "src/gw/foo.py",
    )
    assert find_bare_slurm_ntasks_per_node_in_source(
        "import os\ndef f():\n    return os.environ.get('SLURM_NTASKS_PER_NODE')\n",
        "src/common/gpu_utils.py",
    )
    assert not find_bare_slurm_ntasks_per_node_in_source(
        "import os\ndef f():\n    return os.environ.get('SLURM_NTASKS_PER_NODE') or os.environ.get('SLURM_TASKS_PER_NODE')\n",
        "src/common/gpu_utils.py",
    )

    # Rule P-6: unconditional /tmp/ rocr-hmem script caught; shared $HOME/.cache + guarded /tmp fallback allowed.
    bad_rocm_env = (
        '_lorrax_shim="/tmp/lorrax-${USER}/rocr-hmem/$_lorrax_id"\n'
        'mkdir -p "$_lorrax_shim"\n'
        'ln -sfn "$_lorrax_hsa" "$_lorrax_shim/libhsa-runtime64.so"\n'
    )
    assert find_rocm_env_multinode_violations(bad_rocm_env)
    good_rocm_env = (
        '_lorrax_root="${LORRAX_ROCR_SHIM_DIR:-$HOME/.cache/lorrax/rocr-hmem}"\n'
        '_lorrax_ok=0\n'
        'if mkdir -p "$_lorrax_root/$_lorrax_id" 2>/dev/null; then\n'
        '    _lorrax_ok=1\n'
        'fi\n'
        'if [ "$_lorrax_ok" -ne 1 ]; then\n'
        '    _lorrax_base="/tmp/lorrax-${USER:-$(id -un)}"\n'
        '    _lorrax_shim="$_lorrax_base/rocr-hmem/$_lorrax_id"\n'
        'fi\n'
    )
    assert not find_rocm_env_multinode_violations(good_rocm_env)


def main() -> int:
    tests = (
        test_rule_p1_no_jnp_argsort_permutation_inversion,
        test_rule_p2_dual_cubin_hsaco_rtc_filters,
        test_rule_p3_no_hardcoded_cuda_build_script,
        test_rule_p4_no_bare_pscratch,
        test_rule_p5_no_bare_slurm_ntasks_per_node,
        test_rule_p6_rocm_env_multinode_safety,
        test_portability_lint_rules_catch_synthetic_regressions,
    )
    for fn in tests:
        fn()
    print(f"test_cluster_portability_lint: PASS ({len(tests)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
