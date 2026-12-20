"""AST lint gate (Round 2): I/O substrate & kernel numerical/memory contracts.

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_io_and_kernel_contracts_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces six permanent structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule IO-1 — Shared pool refcounting**:
   forbids calling ``_get_shared_stripe_pool()``, ``_get_shared_io_pool()``, or
   ``_get_shared_io_pool_locked()`` outside ``src/file_io/_rank_local_scratch.py``
   (only sanctioned ``SerialLane(_get_shared_io_pool)`` factory references are
   permitted; stripe pool callers must use ``acquire_shared_stripe_pool()`` /
   ``release_shared_stripe_pool()``).
2. **Rule IO-2 — Lustre OST worker cap**:
   in ``src/file_io/`` and ``services/wfn_loader/``, every assignment to
   ``self._io_threads`` or ``self._stripe_workers`` (other than literal ``1`` or
   inheriting an already-capped ``._stripe_workers`` / ``._io_threads`` attribute)
   must route through ``capped_stripe_workers(...)`` (or a same-module helper
   delegating to ``capped_stripe_workers`` such as ``_contig_io_threads``).
3. **Rule IO-3 — Checked ``sync_file_range`` return codes**:
   forbids bare expression-statement calls (or ``_ = ...`` discards) to
   ``sync_file_range(...)`` / ``_LIBC_SYNC_FILE_RANGE(...)`` / local aliases so
   writeback errors (``ENOSPC`` / ``EDQUOT`` / ``EIO``) are never silently dropped.
4. **Rule K-1 — ``trs_measured`` fail-closed**:
   forbids ``getattr(..., "trs_measured", True)``, ``*.get("trs_measured", True)``,
   function/method parameters ``trs_measured=True``, and class/dataclass fields
   defaulting ``trs_measured = True`` across all of ``src/`` and ``services/``.
5. **Rule K-2 — No ``lax.cond`` carrying loop accumulators inside ``scan``/``fori_loop``/``while_loop``**:
   scans every ``jax.lax.scan``, ``jax.lax.fori_loop``, and ``jax.lax.while_loop``
   body and flags ``jax.lax.cond(pred, t_fn, f_fn, *operands)`` where an operand
   references a loop carry variable AND either branch is an identity pass-through.
   Zero allowed in ``chi0_kernels.py``, ``ppm_tau_kernel.py``, ``sigma_tangential.py``,
   and ``sigma_synthesis_tau.py``; exact bidirectional ratchet on audited small-buffer
   sites elsewhere.
6. **Rule K-3 — No constant/identical pad-diagonal sentinel stamping before ``eigh``**:
   flags ``jnp.where(<pad_diag_expr>, <const_or_index_invariant_scalar>, ...)`` and
   ``jnp.diag(jnp.where(<pad_expr>, <const_or_index_invariant_scalar>, ...))`` where
   the stamped pad-diagonal value does not depend on a row/column index (excluding
   non-``eigh`` Cholesky/LU/unitary identity-pad helpers).
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Rule IO-1 constants
# ---------------------------------------------------------------------------

_POOL_SINGLETON_OWNER = "src/file_io/_rank_local_scratch.py"
_BANNED_DIRECT_POOL_GETTERS = frozenset({
    "_get_shared_stripe_pool",
    "_get_shared_io_pool",
    "_get_shared_io_pool_locked",
})
_BANNED_ANY_REF_POOL_GETTERS = frozenset({
    "_get_shared_stripe_pool",
    "_get_shared_io_pool_locked",
})

# ---------------------------------------------------------------------------
# Rule IO-2 constants
# ---------------------------------------------------------------------------

_IO_WORKER_CAP_PREFIXES = (
    "src/file_io/",
    "services/wfn_loader/",
)
_CAPPED_WORKER_ATTRS = frozenset({"_io_threads", "_stripe_workers"})

# ---------------------------------------------------------------------------
# Rule K-2 constants & exact bidirectional ratchet
# ---------------------------------------------------------------------------

#: Zero-tolerance hot GW/ISDF kernel files — never permitted in the K-2 ratchet.
_RULE_K2_ZERO_TOLERANCE_FILES = frozenset({
    "src/gw/chi0_kernels.py",
    "src/gw/ppm_tau_kernel.py",
    "src/gw/mpa/sigma_tangential.py",
    "src/gw/mpa/sigma_synthesis_tau.py",
})

#: Exact bidirectional ratchet (actual == budget) for verified small-buffer /
#: non-accumulator loop ``lax.cond`` sites outside zero-tolerance GW kernels.
_RULE_K2_RATCHET: dict[str, int] = {
    "services/distrib_la/src/distrib_la/_native2d.py": 2,   # active-col / panel-pivot skip in native LU
    "services/lxkit/src/lxkit/collectives.py": 1,           # skip final ring ppermute step
    "src/centroid/face_gram.py": 1,                         # upper-triangle mirror write (i0 > j0)
    "src/centroid/refine_face.py": 1,                       # panel-bounded Gram TRS pair accumulation
    "src/centroid/sketch_select.py": 2,                     # pivoted Cholesky panel flush & slot accept
    "src/gw/static_gauge_response.py": 1,                   # 3x3 Cartesian static-gauge periodic flush
    "src/gw/tangential_directions.py": 2,                   # step-0 identity skip in subspace iter / CholQR2
    "src/psp/ionic_gspace.py": 1,                           # 1D structure-factor atom accumulation
    "src/tdagw/snapshot_screening.py": 1,                   # small-rank TD-aGW padded k-tail skip
}

# ---------------------------------------------------------------------------
# Rule K-3 constants & exact bidirectional ratchet
# ---------------------------------------------------------------------------

#: Non-eigh Cholesky/LU/unitary identity-pad helpers explicitly excluded from Rule K-3.
_RULE_K3_IDENTITY_PAD_HELPERS = frozenset({
    "_cholesky_pad_eye_fn",          # SPD Cholesky identity pad (distrib_la/_native2d.py)
    "_identity_pad_block_diagonal",  # LU/Cholesky identity pad (isdf/core.py)
    "_fill_unitary_pad_diag_kernel", # Unitary U_pad = diag(U, I) pad (file_io/qp_wfn.py)
})

#: Core GW/ISDF/bandstructure/BSE/distrib_la files strictly held at 0 (never ratchetable).
_RULE_K3_ZERO_TOLERANCE_PREFIXES = (
    "src/gw/",
    "src/isdf/",
    "src/bandstructure/",
    "src/bse/",
    "src/centroid/",
    "services/",
)

#: Exact bidirectional ratchet (actual == budget) for pre-existing unfixed legacy sites
#: (strictly 0 across the entire repository after W3-SideDrivers fixed dft_operators.py).
_RULE_K3_LEGACY_RATCHET: dict[str, int] = {}

#: Index-producing calls whose outputs carry distinct per-row/col indices.
_INDEX_PRODUCER_CALLS = frozenset({
    "arange",
    "cumsum",
    "linspace",
})

#: Scalar-reduction calls that collapse an indexed array back to an index-invariant scalar.
_SCALAR_REDUCTION_CALLS = frozenset({
    "max",
    "min",
    "sum",
    "mean",
    "pmax",
    "pmin",
    "psum",
    "ordered_psum",
    "amax",
    "amin",
    "norm",
})


# ---------------------------------------------------------------------------
# Shared AST utilities
# ---------------------------------------------------------------------------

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


def _extract_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_lax_call(node: ast.AST, names: tuple[str, ...]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Name) and fn.id in names:
        return True
    if isinstance(fn, ast.Attribute) and fn.attr in names:
        u = ast.unparse(fn.value)
        return u in ("lax", "jax.lax", "_lax") or u.endswith(".lax")
    return False


# ===========================================================================
# Rule IO-1: Shared pool refcounting
# ===========================================================================

def scan_direct_shared_pool_getters(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule IO-1: ban calling ``_get_shared_stripe_pool`` / ``_get_shared_io_pool`` outside owner."""
    if relpath == _POOL_SINGLETON_OWNER:
        return []
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    alias_to_orig: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for al in node.names:
                if al.name in _BANNED_DIRECT_POOL_GETTERS:
                    bound = al.asname or al.name
                    alias_to_orig[bound] = al.name
                    if al.name in _BANNED_ANY_REF_POOL_GETTERS:
                        hits.append((
                            int(node.lineno),
                            f"imports private {al.name}; use acquire_shared_stripe_pool() / release_shared_stripe_pool()",
                        ))

    # Build parent map so we can verify _get_shared_io_pool is ONLY passed directly to SerialLane(...).
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    def _canonical_getter(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name):
            if expr.id in _BANNED_DIRECT_POOL_GETTERS:
                return expr.id
            return alias_to_orig.get(expr.id)
        if isinstance(expr, ast.Attribute) and expr.attr in _BANNED_DIRECT_POOL_GETTERS:
            return expr.attr
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            orig = _canonical_getter(node.func)
            if orig is not None:
                hits.append((
                    int(node.lineno),
                    f"direct call to {orig}() bypasses refcounting; use acquire_shared_stripe_pool() or SerialLane(_get_shared_io_pool)",
                ))
        elif isinstance(node, (ast.Name, ast.Attribute)):
            orig = _canonical_getter(node)
            if orig is None:
                continue
            parent = parents.get(id(node))
            # Skip the call callee itself (already flagged above).
            if isinstance(parent, ast.Call) and parent.func is node:
                continue
            # For _get_shared_io_pool, permit ONLY as a direct arg/kwarg to SerialLane(...).
            if orig == "_get_shared_io_pool":
                if isinstance(parent, ast.Call) and _call_name(parent) == "SerialLane":
                    continue
                if isinstance(parent, ast.keyword):
                    gp = parents.get(id(parent))
                    if isinstance(gp, ast.Call) and _call_name(gp) == "SerialLane":
                        continue
                hits.append((
                    int(node.lineno),
                    f"unmanaged reference to {orig} outside SerialLane(...)",
                ))
            else:
                hits.append((
                    int(node.lineno),
                    f"reference to {orig}; use acquire_shared_stripe_pool()",
                ))

    return sorted(set(hits))


# ===========================================================================
# Rule IO-2: Lustre OST worker cap
# ===========================================================================

def _is_self_capped_worker_target(target: ast.AST) -> str | None:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
        and target.attr in _CAPPED_WORKER_ATTRS
    ):
        return f"self.{target.attr}"
    return None


def _is_literal_one_or_zero(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return expr.value in (0, 1)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "int"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        return _is_literal_one_or_zero(expr.args[0])
    return False


def _expr_is_capped_worker_value(
    expr: ast.AST,
    helper_names: set[str],
    capped_vars: set[str] | None = None,
) -> bool:
    if _is_literal_one_or_zero(expr):
        return True
    if capped_vars and isinstance(expr, ast.Name) and expr.id in capped_vars:
        return True
    # Direct inheritance of an already-capped attribute, e.g. self._scratch._stripe_workers
    if isinstance(expr, ast.Attribute) and expr.attr in _CAPPED_WORKER_ATTRS:
        return True
    if isinstance(expr, ast.IfExp):
        return (
            _expr_is_capped_worker_value(expr.body, helper_names, capped_vars)
            and _expr_is_capped_worker_value(expr.orelse, helper_names, capped_vars)
        )
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        if cn == "capped_stripe_workers" or cn in helper_names:
            return True
        if (
            isinstance(expr.func, ast.Name)
            and expr.func.id == "int"
            and len(expr.args) == 1
            and not expr.keywords
        ):
            return _expr_is_capped_worker_value(expr.args[0], helper_names, capped_vars)
        if isinstance(expr.func, ast.Name) and expr.func.id == "min" and expr.args and not expr.keywords:
            return any(_expr_is_capped_worker_value(a, helper_names, capped_vars) for a in expr.args)
        if isinstance(expr.func, ast.Name) and expr.func.id == "max" and expr.args and not expr.keywords:
            return all(_expr_is_capped_worker_value(a, helper_names, capped_vars) for a in expr.args)
    return False


def _expr_contains_capped_call(expr: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Call) and _call_name(sub) == "capped_stripe_workers"
        for sub in ast.walk(expr)
    )


def _is_delegating_capped_helper(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True if ``fn`` delegates directly to ``capped_stripe_workers(...)`` without scaling it up."""
    if not _expr_contains_capped_call(fn):
        return False
    returns: list[ast.Return] = []
    local_capped: set[str] = set()
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            if _expr_is_capped_worker_value(sub.value, set(), local_capped):
                local_capped.add(sub.targets[0].id)
            else:
                local_capped.discard(sub.targets[0].id)
        elif isinstance(sub, ast.Return) and sub.value is not None:
            returns.append(sub)
    if not returns:
        return False
    has_direct_capped_return = False
    for ret in returns:
        if _expr_is_capped_worker_value(ret.value, set(), local_capped):
            if _expr_contains_capped_call(ret.value) or (
                isinstance(ret.value, ast.Name) and ret.value.id in local_capped
            ):
                has_direct_capped_return = True
        elif _expr_contains_capped_call(ret.value):
            # Explicitly rejects helpers like ``return capped_stripe_workers(4) * 2``.
            return False
    return has_direct_capped_return


def _block_terminates(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise))


def scan_uncapped_ost_worker_assignments(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule IO-2: require ``capped_stripe_workers(...)`` on ``self._io_threads`` / ``self._stripe_workers``."""
    tree = ast.parse(source, filename=relpath)

    # Identify same-module helpers that delegate cleanly to capped_stripe_workers(...)
    helper_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_delegating_capped_helper(node):
                helper_names.add(node.name)

    hits: list[tuple[int, str]] = []

    def _scan_stmts(stmts: list[ast.stmt], in_capped: set[str], *, is_class_body: bool = False) -> set[str]:
        cur = set(in_capped)
        for st in stmts:
            if isinstance(st, ast.ClassDef):
                _scan_stmts(st.body, set(), is_class_body=True)
                continue
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                param_names = {
                    a.arg for a in (st.args.posonlyargs + st.args.args + st.args.kwonlyargs)
                }
                if st.args.vararg is not None:
                    param_names.add(st.args.vararg.arg)
                if st.args.kwarg is not None:
                    param_names.add(st.args.kwarg.arg)
                fn_in = set() if is_class_body else (cur - param_names)
                _scan_stmts(st.body, fn_in, is_class_body=False)
                continue

            if isinstance(st, ast.Assign):
                is_capped = _expr_is_capped_worker_value(st.value, helper_names, cur)
                for t in st.targets:
                    attr = _is_self_capped_worker_target(t)
                    if attr is not None:
                        if not is_capped:
                            hits.append((
                                int(st.lineno),
                                f"{attr} = {ast.unparse(st.value)[:70]} (must route through capped_stripe_workers)",
                            ))
                    elif isinstance(t, ast.Name):
                        if is_capped:
                            cur.add(t.id)
                        else:
                            cur.discard(t.id)
                    else:
                        cur -= _extract_names(t)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                is_capped = _expr_is_capped_worker_value(st.value, helper_names, cur)
                attr = _is_self_capped_worker_target(st.target)
                if attr is not None:
                    if not is_capped:
                        hits.append((
                            int(st.lineno),
                            f"{attr} = {ast.unparse(st.value)[:70]} (must route through capped_stripe_workers)",
                        ))
                elif isinstance(st.target, ast.Name):
                    if is_capped:
                        cur.add(st.target.id)
                    else:
                        cur.discard(st.target.id)
            elif isinstance(st, ast.AugAssign):
                attr = _is_self_capped_worker_target(st.target)
                if attr is not None:
                    hits.append((
                        int(st.lineno),
                        f"{attr} augmented assignment bypasses capped_stripe_workers",
                    ))
                elif isinstance(st.target, ast.Name):
                    cur.discard(st.target.id)
            elif isinstance(st, ast.If):
                b_out = _scan_stmts(st.body, set(cur))
                e_out = _scan_stmts(st.orelse, set(cur)) if st.orelse else set(cur)
                b_term = _block_terminates(st.body)
                e_term = _block_terminates(st.orelse) if st.orelse else False
                if b_term and not e_term:
                    cur = e_out
                elif e_term and not b_term:
                    cur = b_out
                else:
                    cur = b_out & e_out
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                b_out = _scan_stmts(st.body, set(cur))
                e_out = _scan_stmts(st.orelse, set(cur)) if st.orelse else set(cur)
                cur = cur & b_out & e_out
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                cur = _scan_stmts(st.body, cur)
            elif isinstance(st, ast.Try) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
                body_out = _scan_stmts(st.body, set(cur))
                orelse_out = _scan_stmts(st.orelse, set(body_out)) if st.orelse else body_out
                live_outs: list[set[str]] = []
                if not _block_terminates(st.body) and not (st.orelse and _block_terminates(st.orelse)):
                    live_outs.append(orelse_out)
                for h in st.handlers:
                    h_out = _scan_stmts(h.body, set(cur))
                    if not _block_terminates(h.body):
                        live_outs.append(h_out)
                if live_outs:
                    merged = set(live_outs[0])
                    for lo in live_outs[1:]:
                        merged &= lo
                    cur = merged
                if st.finalbody:
                    cur = _scan_stmts(st.finalbody, cur)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                case_outs = []
                for case in st.cases:
                    c_out = _scan_stmts(case.body, set(cur))
                    if not _block_terminates(case.body):
                        case_outs.append(c_out)
                if case_outs:
                    merged = set(case_outs[0])
                    for co in case_outs[1:]:
                        merged &= co
                    cur = merged
        return cur

    _scan_stmts(tree.body, set())
    return sorted(set(hits))


# ===========================================================================
# Rule IO-3: Checked sync_file_range return codes
# ===========================================================================

def _is_sync_file_range_source(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Name) and expr.id in ("sync_file_range", "_LIBC_SYNC_FILE_RANGE"):
        return True
    if isinstance(expr, ast.Attribute) and expr.attr in ("sync_file_range", "_LIBC_SYNC_FILE_RANGE"):
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "getattr"
        and len(expr.args) >= 2
        and isinstance(expr.args[1], ast.Constant)
        and expr.args[1].value == "sync_file_range"
    ):
        return True
    return False


def scan_unchecked_sync_file_range(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule IO-3: ban bare expression-statement (or ``_ =``) calls to ``sync_file_range(...)``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    def _scan_scope(stmts: list[ast.stmt], inherited_aliases: set[str]) -> None:
        aliases = set(inherited_aliases)
        # Collect aliases assigned in this scope
        def _collect_aliases(block: list[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, ast.Assign) and _is_sync_file_range_source(st.value):
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            aliases.add(t.id)
                elif isinstance(st, ast.AnnAssign) and st.value is not None and _is_sync_file_range_source(st.value):
                    if isinstance(st.target, ast.Name):
                        aliases.add(st.target.id)
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _collect_aliases(sub)
                for h in getattr(st, "handlers", None) or ():
                    _collect_aliases(h.body)

        _collect_aliases(stmts)

        def _is_sfr_call(expr: ast.AST) -> bool:
            if not isinstance(expr, ast.Call):
                return False
            fn = expr.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("sync_file_range", "_LIBC_SYNC_FILE_RANGE"):
                return True
            if isinstance(fn, ast.Name) and (
                fn.id in ("sync_file_range", "_LIBC_SYNC_FILE_RANGE") or fn.id in aliases
            ):
                return True
            return False

        def _walk(block: list[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_scope(st.body, aliases)
                    continue
                if isinstance(st, ast.ClassDef):
                    _scan_scope(st.body, aliases)
                    continue
                if isinstance(st, ast.Expr) and _is_sfr_call(st.value):
                    hits.append((
                        int(st.lineno),
                        f"discarded return code from bare `{ast.unparse(st.value)[:70]}`",
                    ))
                elif (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and st.targets[0].id == "_"
                    and _is_sfr_call(st.value)
                ):
                    hits.append((
                        int(st.lineno),
                        f"discarded return code via `_ = {ast.unparse(st.value)[:65]}`",
                    ))
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _walk(sub)
                for h in getattr(st, "handlers", None) or ():
                    _walk(h.body)

        _walk(stmts)

    _scan_scope(tree.body, set())
    return sorted(set(hits))


# ===========================================================================
# Rule K-1: trs_measured fail-closed
# ===========================================================================

def _is_const_true(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_fail_open_field_default(node: ast.AST | None) -> bool:
    if _is_const_true(node):
        return True
    if isinstance(node, ast.Call) and _call_name(node) == "field":
        for kw in node.keywords:
            if kw.arg == "default" and _is_const_true(kw.value):
                return True
            if (
                kw.arg == "default_factory"
                and isinstance(kw.value, ast.Lambda)
                and _is_const_true(kw.value.body)
            ):
                return True
    return False


def scan_trs_measured_fail_open(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule K-1: ban ``getattr(..., 'trs_measured', True)`` and ``trs_measured=True`` defaults."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        # 1. getattr(obj, "trs_measured", True) / mapping.get("trs_measured", True)
        if isinstance(node, ast.Call):
            cn = _call_name(node)
            if (
                cn == "getattr"
                and isinstance(node.func, ast.Name)
                and len(node.args) >= 3
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "trs_measured"
                and _is_const_true(node.args[2])
            ):
                hits.append((
                    int(node.lineno),
                    f"fail-open `{ast.unparse(node)[:75]}` (default must be False or None)",
                ))
            elif (
                cn == "get"
                and isinstance(node.func, ast.Attribute)
                and len(node.args) >= 1
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "trs_measured"
            ):
                default_arg = (
                    node.args[1]
                    if len(node.args) >= 2
                    else next((kw.value for kw in node.keywords if kw.arg == "default"), None)
                )
                if _is_const_true(default_arg):
                    hits.append((
                        int(node.lineno),
                        f"fail-open `{ast.unparse(node)[:75]}` (default must be False or None)",
                    ))

        # 2. Function/method parameters: def f(..., trs_measured=True)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pos_args = list(node.args.posonlyargs) + list(node.args.args)
            pos_defaults = list(node.args.defaults)
            offset = len(pos_args) - len(pos_defaults)
            for idx, default in enumerate(pos_defaults):
                arg = pos_args[offset + idx]
                if arg.arg == "trs_measured" and _is_const_true(default):
                    hits.append((
                        int(arg.lineno),
                        f"function `{node.name}` parameter `trs_measured` defaults to True (must fail closed)",
                    ))
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if arg.arg == "trs_measured" and _is_const_true(default):
                    hits.append((
                        int(arg.lineno),
                        f"function `{node.name}` kwonly parameter `trs_measured` defaults to True (must fail closed)",
                    ))

        # 3. Class / dataclass field defaults: trs_measured: bool = True / field(default=True)
        elif isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "trs_measured"
                    and _is_fail_open_field_default(stmt.value)
                ):
                    hits.append((
                        int(stmt.lineno),
                        f"class `{node.name}` field `trs_measured` defaults to True (must fail closed)",
                    ))
                elif isinstance(stmt, ast.Assign) and _is_fail_open_field_default(stmt.value):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name) and t.id == "trs_measured":
                            hits.append((
                                int(stmt.lineno),
                                f"class `{node.name}` attribute `trs_measured` defaults to True (must fail closed)",
                            ))

    return sorted(set(hits))


# ===========================================================================
# Rule K-2: No lax.cond carrying loop accumulators inside scan/fori_loop/while_loop
# ===========================================================================

def _is_identity_cond_branch(
    expr: ast.AST,
    local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> bool:
    """True if ``expr`` is an identity lambda/function returning its operand(s) unmodified."""
    if isinstance(expr, ast.Lambda):
        params = [a.arg for a in expr.args.posonlyargs + expr.args.args]
        if len(params) == 1 and isinstance(expr.body, ast.Name) and expr.body.id == params[0]:
            return True
        if len(params) >= 2 and isinstance(expr.body, ast.Tuple) and len(expr.body.elts) == len(params):
            if all(isinstance(e, ast.Name) and e.id == p for e, p in zip(expr.body.elts, params)):
                return True
        if expr.args.vararg and not params and isinstance(expr.body, ast.Name) and expr.body.id == expr.args.vararg.arg:
            return True
        return False

    if isinstance(expr, ast.Name) and expr.id in local_defs:
        fn = local_defs[expr.id]
        stmts = [
            s for s in fn.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        ]
        if len(stmts) == 1 and isinstance(stmts[0], ast.Return) and stmts[0].value is not None:
            params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
            ret = stmts[0].value
            if len(params) == 1 and isinstance(ret, ast.Name) and ret.id == params[0]:
                return True
            if len(params) >= 2 and isinstance(ret, ast.Tuple) and len(ret.elts) == len(params):
                if all(isinstance(e, ast.Name) and e.id == p for e, p in zip(ret.elts, params)):
                    return True
    return False


def _branch_returns_tainted_unchanged(
    expr: ast.AST,
    local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    tainted: set[str],
) -> list[str]:
    """Return captured tainted carry names returned unchanged by a 0-arg or dummy-arg branch."""
    params: set[str] = set()
    ret: ast.AST | None = None
    if isinstance(expr, ast.Lambda):
        params = {a.arg for a in (expr.args.posonlyargs + expr.args.args + expr.args.kwonlyargs)}
        if expr.args.vararg is not None:
            params.add(expr.args.vararg.arg)
        ret = expr.body
    elif isinstance(expr, ast.Name) and expr.id in local_defs:
        fn = local_defs[expr.id]
        stmts = [
            s for s in fn.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        ]
        if len(stmts) == 1 and isinstance(stmts[0], ast.Return) and stmts[0].value is not None:
            params = {a.arg for a in (fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs)}
            if fn.args.vararg is not None:
                params.add(fn.args.vararg.arg)
            ret = stmts[0].value
    if ret is None:
        return []
    if isinstance(ret, ast.Name) and ret.id in tainted and ret.id not in params:
        return [ret.id]
    if isinstance(ret, ast.Tuple) and ret.elts and all(isinstance(e, ast.Name) for e in ret.elts):
        captured = sorted({e.id for e in ret.elts if e.id in tainted and e.id not in params})
        if captured:
            return captured
    return []


def _resolve_loop_body(
    expr: ast.AST,
    local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | None, int]:
    """Return ``(fn_node, bound_pos_args)`` for a loop body argument (unwrapping ``partial``)."""
    if isinstance(expr, ast.Lambda):
        return expr, 0
    if isinstance(expr, ast.Name) and expr.id in local_defs:
        return local_defs[expr.id], 0
    if isinstance(expr, ast.Call) and _call_name(expr) == "partial" and expr.args:
        inner, n_bound = _resolve_loop_body(expr.args[0], local_defs)
        return inner, n_bound + (len(expr.args) - 1)
    return None, 0


def scan_loop_carry_identity_cond(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule K-2: flag ``lax.cond`` carrying loop carry vars with an identity branch inside ``scan``/``fori_loop``/``while_loop``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    def _collect_scope_defs(block: list[ast.stmt], out: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]) -> None:
        for st in block:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[st.name] = st
            elif not isinstance(st, ast.ClassDef):
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _collect_scope_defs(sub, out)
                for h in getattr(st, "handlers", None) or ():
                    _collect_scope_defs(h.body, out)

    def _walk_scope(
        stmts: list[ast.stmt],
        inherited_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        carry_vars: set[str],
        loop_tag: str | None,
    ) -> None:
        local_defs = dict(inherited_defs)
        _collect_scope_defs(stmts, local_defs)

        tainted = set(carry_vars)
        if carry_vars:
            for _ in range(4):
                changed = False
                for s in stmts:
                    for sub in ast.walk(s):
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            continue
                        if isinstance(sub, ast.Assign):
                            if _extract_names(sub.value) & tainted:
                                for t in sub.targets:
                                    new_n = _extract_names(t) - tainted
                                    if new_n:
                                        tainted |= new_n
                                        changed = True
                        elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                            if _extract_names(sub.value) & tainted:
                                new_n = _extract_names(sub.target) - tainted
                                if new_n:
                                    tainted |= new_n
                                    changed = True
                if not changed:
                    break

        def _inspect_stmts(block: list[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _walk_scope(st.body, local_defs, set(), None)
                    continue
                if isinstance(st, ast.ClassDef):
                    _walk_scope(st.body, local_defs, set(), None)
                    continue

                stack: list[ast.AST] = []
                for field, val in ast.iter_fields(st):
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
                    if isinstance(cur, ast.Call):
                        if _is_lax_call(cur, ("scan", "fori_loop", "while_loop")):
                            cn = _call_name(cur)
                            if cn == "scan":
                                body_arg = cur.args[0] if len(cur.args) >= 1 else next(
                                    (kw.value for kw in cur.keywords if kw.arg == "f"), None
                                )
                                carry_idx = 0
                            elif cn == "fori_loop":
                                body_arg = cur.args[2] if len(cur.args) >= 3 else next(
                                    (kw.value for kw in cur.keywords if kw.arg == "body_fun"), None
                                )
                                carry_idx = 1
                            else:  # while_loop
                                body_arg = cur.args[1] if len(cur.args) >= 2 else next(
                                    (kw.value for kw in cur.keywords if kw.arg == "body_fun"), None
                                )
                                carry_idx = 0
                            if body_arg is not None:
                                body_fn, n_bound = _resolve_loop_body(body_arg, local_defs)
                                if body_fn is not None:
                                    pnames = [a.arg for a in body_fn.args.posonlyargs + body_fn.args.args]
                                    eff_idx = carry_idx + n_bound
                                    if len(pnames) > eff_idx:
                                        cvar = pnames[eff_idx]
                                        body_stmts = (
                                            [ast.Expr(value=body_fn.body)]
                                            if isinstance(body_fn, ast.Lambda)
                                            else body_fn.body
                                        )
                                        _walk_scope(
                                            body_stmts,
                                            local_defs,
                                            {cvar},
                                            f"{cn}@L{cur.lineno}({cvar})",
                                        )

                        if tainted and _is_lax_call(cur, ("cond",)):
                            t_fn = cur.args[1] if len(cur.args) >= 2 else next(
                                (kw.value for kw in cur.keywords if kw.arg == "true_fun"), None
                            )
                            f_fn = cur.args[2] if len(cur.args) >= 3 else next(
                                (kw.value for kw in cur.keywords if kw.arg == "false_fun"), None
                            )
                            ops = list(cur.args[3:])
                            for kw in cur.keywords:
                                if kw.arg == "operand":
                                    ops.append(kw.value)
                            if t_fn is not None and f_fn is not None:
                                flagged = False
                                if ops:
                                    op_names: set[str] = set()
                                    for o in ops:
                                        op_names |= _extract_names(o)
                                    shared = sorted(op_names & tainted)
                                    if shared and (
                                        _is_identity_cond_branch(t_fn, local_defs)
                                        or _is_identity_cond_branch(f_fn, local_defs)
                                    ):
                                        hits.append((
                                            int(cur.lineno),
                                            loop_tag or "loop",
                                            f"lax.cond carries {shared} with identity branch: {ast.unparse(cur)[:80]}",
                                        ))
                                        flagged = True
                                if not flagged:
                                    captured = sorted(
                                        set(_branch_returns_tainted_unchanged(t_fn, local_defs, tainted))
                                        | set(_branch_returns_tainted_unchanged(f_fn, local_defs, tainted))
                                    )
                                    if captured:
                                        hits.append((
                                            int(cur.lineno),
                                            loop_tag or "loop",
                                            f"lax.cond captures {captured} with unchanged pass-through branch: {ast.unparse(cur)[:80]}",
                                        ))
                    stack.extend(ast.iter_child_nodes(cur))

                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _inspect_stmts(sub)
                for h in getattr(st, "handlers", None) or ():
                    _inspect_stmts(h.body)

        _inspect_stmts(stmts)

    _walk_scope(tree.body, {}, set(), None)
    return sorted(set(hits))


# ===========================================================================
# Rule K-3: No constant/identical pad-diagonal sentinel stamping before eigh
# ===========================================================================

def _expr_is_index_dependent(expr: ast.AST, index_vars: set[str]) -> bool:
    """True if ``expr`` carries a row/col index dependency (stopping at scalar reductions)."""
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        if cn in _SCALAR_REDUCTION_CALLS:
            return False
        if cn in _INDEX_PRODUCER_CALLS:
            return True
        if isinstance(expr.func, ast.Attribute) and _expr_is_index_dependent(expr.func.value, index_vars):
            return True
        return any(_expr_is_index_dependent(a, index_vars) for a in expr.args) or any(
            _expr_is_index_dependent(kw.value, index_vars) for kw in expr.keywords
        )
    if isinstance(expr, ast.Name):
        return expr.id in index_vars
    return any(_expr_is_index_dependent(ch, index_vars) for ch in ast.iter_child_nodes(expr))


def _is_pad_diag_cond(expr: ast.AST) -> bool:
    txt = ast.unparse(expr).lower()
    return ("pad" in txt and "diag" in txt)


def _is_pad_only_cond(expr: ast.AST) -> bool:
    txt = ast.unparse(expr).lower()
    return "pad" in txt


def scan_constant_pad_diag_sentinels(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule K-3: flag index-invariant constant pad-diagonal sentinel stamping."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []

    def _scan_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, outer_idx: set[str], excluded: bool) -> None:
        is_excluded = excluded or (fn.name in _RULE_K3_IDENTITY_PAD_HELPERS)
        if is_excluded:
            return

        # Compute variables inside this function derived from index producers (arange/cumsum/linspace),
        # without crossing scalar reductions (max/min/sum/pmax/ordered_psum).
        idx_vars = set(outer_idx)
        # Also include direct parameters explicitly named like index/spread vectors.
        for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            lo = a.arg.lower()
            if any(tok in lo for tok in ("pad_order", "spread", "g_idx", "rows", "cols")):
                idx_vars.add(a.arg)

        # Collect non-nested statements for fixed-point dataflow
        own_stmts: list[ast.stmt] = []

        def _gather(block: list[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                own_stmts.append(st)
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _gather(sub)
                for h in getattr(st, "handlers", None) or ():
                    _gather(h.body)

        _gather(fn.body)

        for _ in range(5):
            changed = False
            for st in own_stmts:
                if isinstance(st, ast.Assign):
                    if _expr_is_index_dependent(st.value, idx_vars):
                        for t in st.targets:
                            for nm in _extract_names(t):
                                if nm not in idx_vars:
                                    idx_vars.add(nm)
                                    changed = True
                elif isinstance(st, ast.AnnAssign) and st.value is not None:
                    if _expr_is_index_dependent(st.value, idx_vars):
                        for nm in _extract_names(st.target):
                            if nm not in idx_vars:
                                idx_vars.add(nm)
                                changed = True
            if not changed:
                break

        # Walk own expressions + recurse into nested defs
        def _walk_stmts(block: list[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_fn(st, idx_vars, is_excluded)
                    continue
                if isinstance(st, ast.ClassDef):
                    for m in st.body:
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            _scan_fn(m, idx_vars, is_excluded)
                    continue

                stack: list[ast.AST] = []
                for field, val in ast.iter_fields(st):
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
                    if isinstance(cur, ast.Call):
                        cn = _call_name(cur)
                        # Pattern A: jnp.where(<pad_diag_expr>, <stamped_val>, <other>)
                        if cn == "where" and len(cur.args) >= 3 and _is_pad_diag_cond(cur.args[0]):
                            val_expr = cur.args[1]
                            if not _expr_is_index_dependent(val_expr, idx_vars):
                                hits.append((
                                    int(cur.lineno),
                                    fn.name,
                                    f"index-invariant pad-diag sentinel `{ast.unparse(val_expr)}` in `{ast.unparse(cur)[:80]}`",
                                ))
                        # Pattern B: jnp.diag(jnp.where(<pad_expr>, <stamped_val>, <other>))
                        elif cn == "diag" and len(cur.args) >= 1 and isinstance(cur.args[0], ast.Call):
                            inner = cur.args[0]
                            if (
                                _call_name(inner) == "where"
                                and len(inner.args) >= 3
                                and _is_pad_only_cond(inner.args[0])
                                and not _is_pad_diag_cond(inner.args[0])
                            ):
                                val_expr = inner.args[1]
                                if not _expr_is_index_dependent(val_expr, idx_vars):
                                    hits.append((
                                        int(cur.lineno),
                                        fn.name,
                                        f"index-invariant diag(where(pad, `{ast.unparse(val_expr)}`, ...)) in `{ast.unparse(cur)[:80]}`",
                                    ))
                    stack.extend(ast.iter_child_nodes(cur))

                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _walk_stmts(sub)
                for h in getattr(st, "handlers", None) or ():
                    _walk_stmts(h.body)

        _walk_stmts(fn.body)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan_fn(node, set(), False)
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_fn(m, set(), False)

    return sorted(set(hits))


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================

def test_rule_io1_shared_pool_refcounting():
    """Rule IO-1: zero direct calls to _get_shared_stripe_pool() / _get_shared_io_pool() outside owner."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel == _POOL_SINGLETON_OWNER or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if not any(tok in text for tok in _BANNED_DIRECT_POOL_GETTERS):
            continue
        for ln, msg in scan_direct_shared_pool_getters(text, rel):
            violations.append(f"{rel}:{ln}: {msg}")

    assert not violations, (
        "GATE io-contracts (Rule IO-1 shared pool refcounting): got un-refcounted shared pool "
        "getter usage outside src/file_io/_rank_local_scratch.py [" + " | ".join(violations) + "]; "
        "want acquire_shared_stripe_pool()/release_shared_stripe_pool() or SerialLane(_get_shared_io_pool); "
        "why direct getter calls bypass _STRIPE_POOL_REFS/_IO_POOL_REFS and race stage-boundary pool teardown."
    )


def test_rule_io2_lustre_ost_worker_cap():
    """Rule IO-2: every self._io_threads / self._stripe_workers assignment in file_io & wfn_loader is capped."""
    files = [
        p for p in _repo_sources(ROOT)
        if p.relative_to(ROOT).as_posix().startswith(_IO_WORKER_CAP_PREFIXES)
    ]
    assert len(files) >= 5, f"expected >= 5 files under {_IO_WORKER_CAP_PREFIXES}, found {len(files)}"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "_io_threads" not in text and "_stripe_workers" not in text:
            continue
        for ln, msg in scan_uncapped_ost_worker_assignments(text, rel):
            violations.append(f"{rel}:{ln}: {msg}")

    # Also verify wfn_loader._contig_io_threads delegates to capped_stripe_workers.
    wfn_loader_path = ROOT / "services/wfn_loader/src/wfn_loader/loader.py"
    wfn_tree = ast.parse(wfn_loader_path.read_text(encoding="utf-8"), filename=str(wfn_loader_path))
    contig_fns = [
        n for n in ast.walk(wfn_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_contig_io_threads"
    ]
    assert contig_fns and any(
        isinstance(sub, ast.Call) and _call_name(sub) == "capped_stripe_workers"
        for sub in ast.walk(contig_fns[0])
    ), (
        "GATE io-contracts (Rule IO-2 Lustre OST worker cap): "
        "services/wfn_loader/src/wfn_loader/loader.py::_contig_io_threads must delegate to capped_stripe_workers()."
    )

    assert not violations, (
        "GATE io-contracts (Rule IO-2 Lustre OST worker cap): got uncapped self._io_threads / "
        "self._stripe_workers assignment [" + " | ".join(violations) + "]; "
        "want capped_stripe_workers(...) so multi-rank runs never oversubscribe Lustre OST locks."
    )


def test_rule_io3_checked_sync_file_range():
    """Rule IO-3: zero bare expression-statement calls discarding sync_file_range() return codes."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "sync_file_range" not in text and "_LIBC_SYNC_FILE_RANGE" not in text:
            continue
        for ln, msg in scan_unchecked_sync_file_range(text, rel):
            violations.append(f"{rel}:{ln}: {msg}")

    assert not violations, (
        "GATE io-contracts (Rule IO-3 checked sync_file_range): got sync_file_range() call "
        "with discarded return code [" + " | ".join(violations) + "]; "
        "want checked sync_file_range_flush()/sync_file_range_kick() or explicit rc == 0 check; "
        "why discarding sync_file_range(2) return code silently drops ENOSPC/EDQUOT/EIO writeback failures."
    )


def test_rule_k1_trs_measured_fail_closed():
    """Rule K-1: strictly zero fail-open trs_measured=True defaults or getattr(..., 'trs_measured', True)."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "trs_measured" not in text:
            continue
        for ln, msg in scan_trs_measured_fail_open(text, rel):
            violations.append(f"{rel}:{ln}: {msg}")

    assert not violations, (
        "GATE kernel-contracts (Rule K-1 trs_measured fail-closed): got fail-open trs_measured=True "
        "default [" + " | ".join(violations) + "]; "
        "want keyword-only required trs_measured (or fail-closed False/None default); "
        "why assuming TRS holds silently corrupts magnetic SOC / broken-TRS calculations."
    )


def test_rule_k2_no_loop_carry_identity_cond():
    """Rule K-2: zero lax.cond carrying loop accumulators with identity branches in GW kernels; exact ratchet elsewhere."""
    assert not (_RULE_K2_ZERO_TOLERANCE_FILES & set(_RULE_K2_RATCHET)), (
        "GATE kernel-contracts (Rule K-2): zero-tolerance GW kernel files must NEVER appear in _RULE_K2_RATCHET"
    )
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "cond(" not in text or not any(k in text for k in ("scan(", "fori_loop(", "while_loop(")):
            continue
        hits = scan_loop_carry_identity_cond(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = 0 if rel in _RULE_K2_ZERO_TOLERANCE_FILES else _RULE_K2_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} [{lt}]: {msg}" for ln, lt, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE kernel-contracts (Rule K-2 no loop-carry identity lax.cond): got lax.cond carrying "
        "loop accumulator with an identity branch [" + " | ".join(violations) + "]; "
        "want dynamic-bound fori_loop(0, n_live) or masking before updating the accumulator; "
        "why passing large loop carries through lax.cond forces XLA to duplicate carry buffers across both branches."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_K2_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE kernel-contracts (Rule K-2 exact ratchet): stale _RULE_K2_RATCHET entries "
        "have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


def test_rule_k3_no_constant_pad_diag_sentinels():
    """Rule K-3: zero constant/identical pad-diagonal sentinel stamping across GW/ISDF/BSE/bandstructure/services."""
    for rel in _RULE_K3_LEGACY_RATCHET:
        assert not rel.startswith(_RULE_K3_ZERO_TOLERANCE_PREFIXES), (
            f"GATE kernel-contracts (Rule K-3): {rel} is in a zero-tolerance subtree and may not be ratcheted"
        )
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "where(" not in text:
            continue
        hits = scan_constant_pad_diag_sentinels(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _RULE_K3_LEGACY_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE kernel-contracts (Rule K-3 distinct pad-diag sentinels): got constant/identical "
        "pad-diagonal sentinel stamping [" + " | ".join(violations) + "]; "
        "want strictly distinct index-dependent spread sentinels (e.g. bound * (1 + pad_order / n_pad)); "
        "why identical pad diagonals create a degenerate cluster that triggers rocSOLVER/cuSOLVERMp eigh failures."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_K3_LEGACY_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE kernel-contracts (Rule K-3 exact ratchet): stale _RULE_K3_LEGACY_RATCHET entries "
        "have slack [" + " | ".join(stale) + "]; delete entries once fixed to lock entire repo at 0."
    )


# ===========================================================================
# Synthetic positive & negative control self-tests (prove every rule fires)
# ===========================================================================

def test_control_rule_io1_shared_pool_refcounting():
    bad = (
        "from file_io._rank_local_scratch import _get_shared_stripe_pool, _get_shared_io_pool, SerialLane\n"
        "def bad_callers():\n"
        "    p1 = _get_shared_stripe_pool()\n"
        "    p2 = _get_shared_io_pool()\n"
        "    fn = _get_shared_io_pool\n"
        "    return p1, p2, fn\n"
    )
    hits = scan_direct_shared_pool_getters(bad, "src/file_io/_slab_io_contig.py")
    assert [ln for ln, _ in hits] == [1, 3, 4, 5], hits
    assert scan_direct_shared_pool_getters(bad, _POOL_SINGLETON_OWNER) == []

    good = (
        "from file_io._rank_local_scratch import SerialLane, _get_shared_io_pool, acquire_shared_stripe_pool\n"
        "def good_callers():\n"
        "    lane = SerialLane(_get_shared_io_pool)\n"
        "    pool = acquire_shared_stripe_pool()\n"
        "    return lane, pool\n"
    )
    assert scan_direct_shared_pool_getters(good, "src/file_io/_slab_io_contig.py") == []


def test_control_rule_io2_lustre_ost_worker_cap():
    bad = (
        "def _bad_scaled_helper():\n"
        "    return capped_stripe_workers(4) * 2\n"
        "class Writer:\n"
        "    def __init__(self, io_threads, workers):\n"
        "        self._io_threads = max(1, int(io_threads))\n"
        "        self._stripe_workers = min(4, int(workers))\n"
        "        self._io_threads = capped_stripe_workers(4) * 2\n"
        "        self._stripe_workers = max(8, capped_stripe_workers(4))\n"
        "        self._io_threads = _bad_scaled_helper()\n"
        "        w = capped_stripe_workers(io_threads)\n"
        "        w = w * 2\n"
        "        self._io_threads = w\n"
    )
    hits = scan_uncapped_ost_worker_assignments(bad, "src/file_io/example.py")
    assert [ln for ln, _ in hits] == [5, 6, 7, 8, 9, 12], hits

    good = (
        "def _contig_io_threads():\n"
        "    return capped_stripe_workers(4)\n"
        "class Writer:\n"
        "    def __init__(self, scratch, io_threads, flag):\n"
        "        self._io_threads = capped_stripe_workers(io_threads)\n"
        "        self._stripe_workers = scratch._stripe_workers\n"
        "        self._io_threads = _contig_io_threads()\n"
        "        self._stripe_workers = 1\n"
        "        self._io_threads = min(2, capped_stripe_workers(io_threads))\n"
        "        self._stripe_workers = max(1, capped_stripe_workers(io_threads))\n"
        "        w = capped_stripe_workers(io_threads)\n"
        "        self._io_threads = w\n"
        "        if flag:\n"
        "            w2 = capped_stripe_workers(io_threads)\n"
        "        else:\n"
        "            w2 = 1\n"
        "        self._stripe_workers = w2\n"
    )
    assert scan_uncapped_ost_worker_assignments(good, "src/file_io/example.py") == []


def test_control_rule_io3_checked_sync_file_range():
    bad = (
        "def bad_flush(libc, fd, off, nb):\n"
        "    libc.sync_file_range(fd, off, nb, 7)\n"
        "    _ = libc.sync_file_range(fd, off, nb, 7)\n"
        "    fn = getattr(libc, 'sync_file_range', None)\n"
        "    fn(fd, off, nb, 7)\n"
    )
    hits = scan_unchecked_sync_file_range(bad, "src/file_io/example.py")
    assert [ln for ln, _ in hits] == [2, 3, 5], hits

    good = (
        "def good_flush(libc, fd, off, nb):\n"
        "    rc = libc.sync_file_range(fd, off, nb, 7)\n"
        "    if rc != 0:\n"
        "        raise OSError('writeback failed')\n"
        "    sync_file_range_flush(fd, off, nb)\n"
        "    sync_file_range_kick(fd, off, nb)\n"
    )
    assert scan_unchecked_sync_file_range(good, "src/file_io/example.py") == []


def test_control_rule_k1_trs_measured_fail_closed():
    bad = (
        "from dataclasses import dataclass, field\n"
        "@dataclass\n"
        "class Policy:\n"
        "    trs_measured: bool = True\n"
        "@dataclass\n"
        "class PolicyField:\n"
        "    trs_measured: bool = field(default=True)\n"
        "def f1(policy, trs_measured=True):\n"
        "    a = getattr(policy, 'trs_measured', True)\n"
        "    b = cfg.get('trs_measured', True)\n"
        "    return a, b\n"
        "def f2(*, trs_measured: bool = True):\n"
        "    return trs_measured\n"
    )
    hits = scan_trs_measured_fail_open(bad, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [4, 7, 8, 9, 10, 12], hits

    good = (
        "from dataclasses import dataclass, field\n"
        "@dataclass\n"
        "class Policy:\n"
        "    trs_measured: bool\n"
        "@dataclass\n"
        "class PolicyField:\n"
        "    trs_measured: bool = field(default=False)\n"
        "def f1(policy, *, trs_measured: bool = False):\n"
        "    a = getattr(policy, 'trs_measured', False)\n"
        "    b = cfg.get('trs_measured', None)\n"
        "    return f_call(trs_measured=True), a, b\n"
    )
    assert scan_trs_measured_fail_open(good, "src/gw/example.py") == []


def test_control_rule_k2_loop_carry_identity_cond():
    bad = (
        "import jax\n"
        "from jax import lax\n"
        "def run_scan(xs, init, n_live):\n"
        "    def step(acc, i):\n"
        "        acc = lax.cond(i < n_live, lambda a: a + 1, lambda a: a, acc)\n"
        "        return acc, None\n"
        "    return lax.scan(step, init, xs)[0]\n"
        "def run_fori(init, n_live):\n"
        "    def body(i, carry):\n"
        "        a, b = carry\n"
        "        a = jax.lax.cond(i < n_live, lambda x: x + 1, lambda x: x, a)\n"
        "        a = lax.cond(i < n_live, lambda: a + 1, lambda: a)\n"
        "        a = lax.cond(i < n_live, lambda _: a + 1, lambda _: a, None)\n"
        "        return (a, b)\n"
        "    return jax.lax.fori_loop(0, 8, body, init)\n"
    )
    hits = scan_loop_carry_identity_cond(bad, "src/gw/chi0_kernels.py")
    assert [ln for ln, _, _ in hits] == [5, 11, 12, 13], hits

    good = (
        "import jax\n"
        "from jax import lax\n"
        "def run_dynamic(init, n_live):\n"
        "    def body(i, acc):\n"
        "        return acc + i\n"
        "    return lax.fori_loop(0, n_live, body, init)\n"
        "def run_outside_loop(acc, n_live):\n"
        "    return lax.cond(n_live > 0, lambda a: a + 1, lambda a: a, acc)\n"
        "def run_non_identity_closure(init, n_live):\n"
        "    def body(i, acc):\n"
        "        return lax.cond(i < n_live, lambda: acc + 1, lambda: acc - 1)\n"
        "    return lax.fori_loop(0, 8, body, init)\n"
    )
    assert scan_loop_carry_identity_cond(good, "src/gw/chi0_kernels.py") == []


def test_control_rule_k3_constant_pad_diag_sentinels():
    bad = (
        "import jax, jax.numpy as jnp\n"
        "def bad_stamp(h_loc, nb, ml):\n"
        "    r = jnp.arange(ml)\n"
        "    c = jnp.arange(ml)\n"
        "    sent = jax.lax.pmax(jnp.max(jnp.abs(h_loc)), 'x') + 1.0\n"
        "    is_pad_diag = (r[:, None] == c[None, :]) & (r[:, None] >= nb)\n"
        "    h1 = jnp.where(is_pad_diag, sent, h_loc)\n"
        "    h2 = jnp.where(is_pad_diag, 1.0, h_loc)\n"
        "    pad = r >= nb\n"
        "    h3 = h_loc + jnp.diag(jnp.where(pad, sent, 0.0))\n"
        "    return h1, h2, h3\n"
    )
    hits = scan_constant_pad_diag_sentinels(bad, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [7, 8, 10], hits

    good = (
        "import jax, jax.numpy as jnp\n"
        "def good_spread(h_loc, nb, ml, n_pad):\n"
        "    r = jnp.arange(ml)\n"
        "    c = jnp.arange(ml)\n"
        "    sent = jax.lax.pmax(jnp.max(jnp.abs(h_loc)), 'x') + 1.0\n"
        "    is_pad_diag = (r[:, None] == c[None, :]) & (r[:, None] >= nb)\n"
        "    spread = 1.0 + jnp.maximum(0, r - nb + 1).astype(sent.dtype) / float(n_pad)\n"
        "    pad_vals = (sent * spread[:, None]).astype(h_loc.dtype)\n"
        "    return jnp.where(is_pad_diag, pad_vals, h_loc)\n"
        "def _cholesky_pad_eye_fn(a_loc, nb, ml):\n"
        "    r = jnp.arange(ml)\n"
        "    is_pad_diag = (r[:, None] == r[None, :]) & (r[:, None] >= nb)\n"
        "    return jnp.where(is_pad_diag, 1.0, a_loc)\n"
    )
    assert scan_constant_pad_diag_sentinels(good, "src/gw/example.py") == []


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
