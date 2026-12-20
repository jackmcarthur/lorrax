"""AST & C++ source lint gate (Wave 28F): solver info-check, silent-except, and cold-compile hygiene (Bug Classes #7 & #8).

Pure-stdlib login-node gate (no JAX, no numpy, no ``src`` imports) runnable with
plain ``python3 tools/lint/test_solver_and_error_hygiene_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces five structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 7A — No discarded ``_info`` from dense linear-algebra FFI calls**:
   forbids unpacking an info return slot into ``_`` / ``_info`` / ``_infos`` (or
   leaving an unpacked info slot unchecked) on ``jax.ffi.ffi_call`` invocations
   targeting ``distrib_la`` / ``rocsolver`` / ``cusolvermp`` / ``scalapack`` /
   ``elpa`` (strictly 0 across the entire repo).
2. **Rule 7B — No silent bare ``except Exception: pass`` / ``except: pass``**:
   forbids swallowing broad exceptions via bare ``pass`` in
   ``src/{gw,bse,centroid,isdf,file_io}/`` and ``services/*/src/`` (0 across all
   core BSE and non-F-A GW/distrib_la modules; tight exact empirical ceiling on
   audited teardown/cleanup legacy sites).
3. **Rule 7C — Explicit ``.success`` check on ``scipy.optimize.least_squares``**:
   requires every ``least_squares(...)`` call in ``services/minimax/`` to check
   ``.success`` on the returned result (strictly 0 unchecked sites).
4. **Rule 8A — Zero module-level ``jax.jit(...)`` wrappers**:
   forbids eager import-time ``name = jax.jit(...)`` / ``partial(jax.jit, ...)(...)``
   assignments across ``src/`` and ``services/*/src/`` (strictly 0 across the repo).
5. **Rule 8B — C++ NVRTC compile-flag & lock-wait accounting**:
   requires ``-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY`` on every ``cufftdx`` NVRTC
   compile list (``kconv_mathdx_cuda_ffi.cc`` and both kernels in
   ``kconv_outer_cuda_ffi.cc``), and requires separate ``lock_wait_ms`` tracking
   in ``src/ffi/cpp/common/rtc_build.{cc,h}``.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Target name / call markers identifying dense-LA FFI invocations subject to Rule 7A.
_LA_FFI_MARKERS = (
    "distrib_la",
    "rocsolver",
    "cusolvermp",
    "scalapack",
    "elpa",
    "syevd",
    "heevd",
    "getrf",
    "getrs",
    "potrf",
    "potrs",
    "lu_solve",
    "eigh",
)

#: Scope prefixes enforced by Rule 7B.
_RULE_7B_PREFIXES = (
    "src/gw/",
    "src/bse/",
    "src/centroid/",
    "src/isdf/",
    "src/file_io/",
    "services/",
)

#: Exact bidirectional legacy ratchet (actual == budget) for benign teardown/cleanup
#: ``except ...: pass`` sites. Core BSE and non-F-A GW/distrib_la files are held at 0.
_RULE_7B_RATCHET: dict[str, int] = {
    "services/distrib_la/src/distrib_la/loader.py": 1,
    "services/lxkit/src/lxkit/collectives.py": 1,
    "services/lxkit/src/lxkit/legs.py": 1,
    "services/lxkit/src/lxkit/memory.py": 5,
    "services/lxkit/src/lxkit/native_provider.py": 1,
    "services/symmetry_maps/src/symmetry_maps/density_symmetry_check.py": 1,
    "services/wfn_loader/src/wfn_loader/loader.py": 1,
    "src/file_io/_slab_io_contig.py": 1,
    "src/file_io/_slab_io_rank.py": 1,
    "src/file_io/epsreader.py": 1,
    "src/file_io/restart_bundle.py": 1,
    "src/isdf/core.py": 1,
}

#: Info-slot discard names forbidden in dense-LA FFI tuple unpacks (Rule 7A).
_DISCARDED_INFO_NAMES = frozenset({"_info", "_infos", "_status", "_stat"})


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


def _is_ffi_call_expr(node: ast.AST) -> ast.Call | None:
    """Return the inner ``ffi_call(...)`` Call node if ``node`` invokes ``ffi_call(...)(...)``."""
    if not isinstance(node, ast.Call):
        return None
    inner = node.func
    if isinstance(inner, ast.Call):
        fn = inner.func
        if (isinstance(fn, ast.Attribute) and fn.attr == "ffi_call") or (
            isinstance(fn, ast.Name) and fn.id == "ffi_call"
        ):
            return inner
    return None


def _is_la_ffi_site(relpath: str, ffi_call: ast.Call) -> bool:
    if relpath.startswith("services/distrib_la/"):
        return True
    txt = ast.unparse(ffi_call).lower()
    return any(tok in txt for tok in _LA_FFI_MARKERS)


def _var_checked_or_returned(
    fn_node: ast.AST, var_name: str, assign_lineno: int,
) -> bool:
    """True if ``var_name`` is compared, passed to a reduction/mask, or returned after ``assign_lineno``."""
    for n in ast.walk(fn_node):
        lineno = getattr(n, "lineno", 0)
        if lineno <= assign_lineno:
            continue
        if isinstance(n, ast.Compare):
            if any(isinstance(ch, ast.Name) and ch.id == var_name for ch in ast.walk(n)):
                return True
        elif isinstance(n, ast.Return):
            if n.value is not None and any(
                isinstance(ch, ast.Name) and ch.id == var_name for ch in ast.walk(n.value)
            ):
                return True
        elif isinstance(n, ast.Call):
            if any(isinstance(ch, ast.Name) and ch.id == var_name for ch in ast.walk(n)):
                return True
    return False


def scan_discarded_la_ffi_info(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 7A: return ``[(lineno, detail)]`` for discarded or unchecked ``info`` from LA ``ffi_call``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    def _scan_scope(scope: ast.AST) -> None:
        for node in ast.walk(scope):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, (ast.Tuple, ast.List)):
                continue
            ffi_inner = _is_ffi_call_expr(node.value)
            if ffi_inner is None or not _is_la_ffi_site(relpath, ffi_inner):
                continue

            # Identify explicit info output indices from out_types tuple (arg 1).
            info_slots: set[int] = set()
            if len(ffi_inner.args) >= 2 and isinstance(ffi_inner.args[1], (ast.Tuple, ast.List)):
                for idx, spec_elt in enumerate(ffi_inner.args[1].elts):
                    if "info" in ast.unparse(spec_elt).lower():
                        info_slots.add(idx)

            for idx, elt in enumerate(target.elts):
                if not isinstance(elt, ast.Name):
                    continue
                name = elt.id
                if name in _DISCARDED_INFO_NAMES:
                    hits.append((
                        node.lineno,
                        f"discarded LA FFI info slot into {name!r}",
                    ))
                elif idx in info_slots:
                    if name == "_" or name.startswith("_"):
                        hits.append((
                            node.lineno,
                            f"discarded LA FFI info slot #{idx} into {name!r}",
                        ))
                    elif not _var_checked_or_returned(scope, name, node.lineno):
                        hits.append((
                            node.lineno,
                            f"LA FFI info slot {name!r} never checked for != 0",
                        ))

    # Scan inside each function/method separately so liveness checks stay function-scoped.
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for fn in fns:
        _scan_scope(fn)
    # Deduplicate (nested functions are walked by enclosing functions too).
    return sorted(set(hits))


def scan_bare_except_pass(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 7B: return ``[(lineno, detail)]`` for bare ``except [Exception|BaseException]: pass``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        is_broad = (node.type is None) or (
            isinstance(node.type, ast.Name)
            and node.type.id in ("Exception", "BaseException")
        )
        if not is_broad:
            continue
        if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            kind = "except:" if node.type is None else f"except {node.type.id}:"
            hits.append((node.lineno, f"silent `{kind} pass`"))
    return sorted(set(hits))


def scan_unchecked_minimax_least_squares(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 7C: require ``.success`` check on every ``least_squares(...)`` call."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    def _is_ls_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        fn = node.func
        return (isinstance(fn, ast.Name) and fn.id == "least_squares") or (
            isinstance(fn, ast.Attribute) and fn.attr == "least_squares"
        )

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        bound_vars: list[tuple[int, str]] = []
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and _is_ls_call(n.value):
                if len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                    bound_vars.append((n.lineno, n.targets[0].id))
                else:
                    hits.append((n.lineno, "least_squares() result not bound to named variable"))
            elif isinstance(n, ast.Expr) and _is_ls_call(n.value):
                hits.append((n.lineno, "least_squares() return value discarded"))
        if not bound_vars:
            continue
        success_checked: set[str] = set()
        for n in ast.walk(fn):
            if (
                isinstance(n, ast.Attribute)
                and n.attr == "success"
                and isinstance(n.value, ast.Name)
            ):
                success_checked.add(n.value.id)
        for lineno, var in bound_vars:
            if var not in success_checked:
                hits.append((lineno, f"least_squares() result {var!r} missing `.success` check"))

    return sorted(set(hits))


def _is_jit_ref(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "jit") or (
        isinstance(node, ast.Name) and node.id == "jit"
    )


def _is_jit_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if _is_jit_ref(node.func):
        return True
    if isinstance(node.func, ast.Call) and isinstance(node.func.func, ast.Name):
        if node.func.func.id == "partial" and node.func.args and _is_jit_ref(node.func.args[0]):
            return True
    if isinstance(node.func, ast.Name) and node.func.id == "partial":
        if node.args and _is_jit_ref(node.args[0]):
            return True
    return False


def scan_module_level_jax_jit(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule 8A: return ``[(lineno, snippet)]`` for module-level ``name = jax.jit(...)`` assignments."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    def _walk_top_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                if _is_jit_call(stmt.value):
                    hits.append((stmt.lineno, ast.unparse(stmt)[:80]))
            elif isinstance(stmt, ast.If):
                _walk_top_stmts(stmt.body)
                _walk_top_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _walk_top_stmts(stmt.body)
                for h in stmt.handlers:
                    _walk_top_stmts(h.body)
                _walk_top_stmts(stmt.orelse)
                _walk_top_stmts(stmt.finalbody)

    _walk_top_stmts(tree.body)
    return sorted(set(hits))


def scan_cpp_nvrtc_and_lock_wait(root: Path = ROOT) -> list[str]:
    """Rule 8B: verify C++ cuFFTDx CUTLASS disable flag and separate ``lock_wait_ms`` tracking."""
    errors: list[str] = []

    mathdx = root / "src/ffi/cpp/cufft/kconv_mathdx_cuda_ffi.cc"
    outer = root / "src/ffi/cpp/cufft/kconv_outer_cuda_ffi.cc"
    rtc_cc = root / "src/ffi/cpp/common/rtc_build.cc"
    rtc_h = root / "src/ffi/cpp/common/rtc_build.h"

    flag = "-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY"
    if not mathdx.is_file():
        errors.append(f"missing {mathdx.relative_to(root)}")
    else:
        txt = mathdx.read_text(encoding="utf-8")
        if txt.count(flag) < 1:
            errors.append(
                f"{mathdx.relative_to(root)}: missing {flag} in cuFFTDx NVRTC compile options"
            )

    if not outer.is_file():
        errors.append(f"missing {outer.relative_to(root)}")
    else:
        txt = outer.read_text(encoding="utf-8")
        # Both kconv_outer and kconv_outer_decode build lists must carry the flag.
        n_flag = txt.count(flag)
        if n_flag < 2:
            errors.append(
                f"{outer.relative_to(root)}: expected >= 2 {flag} entries "
                f"(kconv_outer + kconv_outer_decode), found {n_flag}"
            )

    if not rtc_h.is_file():
        errors.append(f"missing {rtc_h.relative_to(root)}")
    else:
        txt_h = rtc_h.read_text(encoding="utf-8")
        if not re.search(r"\bdouble\s+lock_wait_ms\b", txt_h):
            errors.append(
                f"{rtc_h.relative_to(root)}: BuiltImage missing `double lock_wait_ms` field"
            )

    if not rtc_cc.is_file():
        errors.append(f"missing {rtc_cc.relative_to(root)}")
    else:
        txt_cc = rtc_cc.read_text(encoding="utf-8")
        if "out->lock_wait_ms" not in txt_cc or not re.search(r"\block_wait_ms\s*=", txt_cc):
            errors.append(
                f"{rtc_cc.relative_to(root)}: missing separate `lock_wait_ms` accounting "
                "and `out->lock_wait_ms` assignment"
            )

    return errors


# ===========================================================================
# Repository-wide AST & C++ hygiene tests
# ===========================================================================


def test_rule_7a_no_discarded_la_ffi_info():
    """Rule 7A: strictly zero discarded or unchecked info slots from dense-LA FFI calls."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "ffi_call" not in text:
            continue
        hits = scan_discarded_la_ffi_info(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE solver-hygiene (Rule 7A discarded LA FFI info): found unchecked/discarded "
        "dense-LA FFI info slot [" + " | ".join(violations) + "]; "
        "want explicit `info != 0` NaN poisoning (e.g. `jnp.where(info[..., None, None] != 0, jnp.nan, out)`); "
        "why rocSOLVER/cuSOLVERMp return status=0 with singular-pivot info != 0."
    )


def test_rule_7b_no_silent_bare_except_pass():
    """Rule 7B: zero new bare `except Exception: pass` / `except: pass` in core packages."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if not rel.startswith(_RULE_7B_PREFIXES) or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "except" not in text:
            continue
        hits = scan_bare_except_pass(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _RULE_7B_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE solver-hygiene (Rule 7B silent bare except:pass): got broad exception "
        "silently swallowed with `pass` [" + " | ".join(violations) + "]; "
        "want narrow exception types or explicit debug/warning logging; "
        "why silent `except Exception: pass` hides solver, budget, and prewarm failures."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_7B_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE solver-hygiene (Rule 7B exact ratchet): stale _RULE_7B_RATCHET entries "
        "have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


def test_rule_7c_minimax_least_squares_checks_success():
    """Rule 7C: every scipy.optimize.least_squares in services/minimax/ must check `.success`."""
    files = [
        p for p in _repo_sources(ROOT)
        if p.relative_to(ROOT).as_posix().startswith("services/minimax/")
    ]
    assert files, "expected services/minimax/ sources"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "least_squares" not in text:
            continue
        hits = scan_unchecked_minimax_least_squares(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE solver-hygiene (Rule 7C minimax least_squares): unchecked optimizer result "
        "[" + " | ".join(violations) + "]; want explicit `res.success` and finiteness verification."
    )


def test_rule_8a_no_module_level_jax_jit():
    """Rule 8A: strictly zero module-level `name = jax.jit(...)` wrappers across src/ and services/."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "jit" not in text:
            continue
        hits = scan_module_level_jax_jit(text, rel)
        if hits:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE compile-hygiene (Rule 8A import-time jax.jit): found module-level `jax.jit(...)` "
        "assignment [" + " | ".join(violations) + "]; want lazy `@lru_cache` / first-call builder "
        "so importing modules does not eagerly trigger JAX/XLA wrapper creation."
    )


def test_rule_8b_cpp_nvrtc_cutlass_disable_and_lock_wait():
    """Rule 8B: C++ cuFFTDx NVRTC option lists disable CUTLASS and rtc_build tracks lock_wait_ms."""
    errors = scan_cpp_nvrtc_and_lock_wait(ROOT)
    assert not errors, (
        "GATE compile-hygiene (Rule 8B C++ NVRTC/lock-wait): "
        + " | ".join(errors)
    )


# ===========================================================================
# Synthetic positive & negative self-tests for every rule
# ===========================================================================


def test_self_rule_7a_positive_and_negative():
    bad_discard = """
import jax
def solve(a, b):
    _lu, xt, _info, _ws = jax.ffi.ffi_call("rocsolver_lu", (a, b, info_t, ws_t))(a, b)
    return xt
"""
    hits = scan_discarded_la_ffi_info(bad_discard, "services/distrib_la/src/distrib_la/local_lu.py")
    assert len(hits) == 1 and "_info" in hits[0][1]

    bad_unchecked = """
import jax
def solve(a, b):
    lu, xt, info, ws = jax.ffi.ffi_call("rocsolver_lu", (a, b, info_spec, ws_spec))(a, b)
    return xt
"""
    hits_u = scan_discarded_la_ffi_info(bad_unchecked, "services/distrib_la/src/distrib_la/local_lu.py")
    assert len(hits_u) == 1 and "never checked" in hits_u[0][1]

    good_checked = """
import jax, jax.numpy as jnp
def solve(a, b):
    _, xt, info, _ = jax.ffi.ffi_call("rocsolver_lu", (a, b, info_spec, ws_spec))(a, b)
    return jnp.where(info[..., None, None] != 0, jnp.nan, xt)
"""
    assert scan_discarded_la_ffi_info(good_checked, "services/distrib_la/src/distrib_la/local_lu.py") == []


def test_self_rule_7b_positive_and_negative():
    bad = """
def f():
    try:
        work()
    except Exception:
        pass
    try:
        work2()
    except:
        pass
"""
    hits = scan_bare_except_pass(bad, "src/bse/sample.py")
    assert len(hits) == 2

    good = """
def f(log):
    try:
        work()
    except ValueError:
        pass
    try:
        work2()
    except Exception as exc:
        log.debug("ignored: %s", exc)
"""
    assert scan_bare_except_pass(good, "src/bse/sample.py") == []


def test_self_rule_7c_positive_and_negative():
    bad = """
from scipy.optimize import least_squares
def fit(x0):
    res = least_squares(fn, x0)
    return res.x
"""
    hits = scan_unchecked_minimax_least_squares(bad, "services/minimax/src/minimax/solver.py")
    assert len(hits) == 1 and ".success" in hits[0][1]

    good = """
from scipy.optimize import least_squares
def fit(x0):
    res = least_squares(fn, x0)
    if not res.success:
        raise RuntimeError("failed")
    return res.x
"""
    assert scan_unchecked_minimax_least_squares(good, "services/minimax/src/minimax/solver.py") == []


def test_self_rule_8a_positive_and_negative():
    bad = """
import jax
from functools import partial
f1 = jax.jit(lambda x: x + 1)
f2 = partial(jax.jit, donate_argnums=(0,))(lambda x: x)
"""
    hits = scan_module_level_jax_jit(bad, "src/gw/sample.py")
    assert len(hits) == 2

    good = """
from functools import lru_cache
import jax
@lru_cache(maxsize=1)
def _get_f():
    return jax.jit(lambda x: x + 1)
"""
    assert scan_module_level_jax_jit(good, "src/gw/sample.py") == []


def main() -> int:
    tests = [
        test_rule_7a_no_discarded_la_ffi_info,
        test_rule_7b_no_silent_bare_except_pass,
        test_rule_7c_minimax_least_squares_checks_success,
        test_rule_8a_no_module_level_jax_jit,
        test_rule_8b_cpp_nvrtc_cutlass_disable_and_lock_wait,
        test_self_rule_7a_positive_and_negative,
        test_self_rule_7b_positive_and_negative,
        test_self_rule_7c_positive_and_negative,
        test_self_rule_8a_positive_and_negative,
    ]
    for fn in tests:
        fn()
    print(f"PASS: {len(tests)} solver/error/compile-hygiene checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
