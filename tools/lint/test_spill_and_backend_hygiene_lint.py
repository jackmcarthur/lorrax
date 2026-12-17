"""AST lint gate (Wave 29H + Wave 30F): spill duck-typing, backend hygiene, PHDF5 FFI side-effects, and SlabWriter/amortization seals (Rules 9A–9E).

Pure-stdlib login-node gate (no JAX, no numpy, no ``src`` imports) runnable with
plain ``python3 tools/lint/test_spill_and_backend_hygiene_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces five structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 9A — No unguarded ``isinstance(..., QHostSpill)`` outside ``collectives.py``**:
   ``QDiskSpill`` intentionally does NOT subclass ``QHostSpill`` (both share
   :class:`common.collectives.QSpillBase`), so generic callers must use
   ``is_q_spill(...)``, ``is_host_spill(...)``, or ``view_q_spill_rows(...)``.
   Only canonical ``src/common/collectives.py`` and tightly capped RAM-only
   fast paths with verified ``QDiskSpill`` fallbacks may check ``QHostSpill``.
2. **Rule 9B — No unguarded direct ``.q_shards`` access outside ``collectives.py``**:
   Direct ``.q_shards`` indexing crashes with ``AttributeError`` on
   ``QDiskSpill`` and ``QDiskSpillRowView``. Only ``src/common/collectives.py``
   and tightly capped RAM-only fast paths (each paired with a ``QDiskSpill``
   branch or local-only ``QHostSpill`` allocation) are permitted.
3. **Rule 9C — No broken backend/platform string checks**:
   - Never compare JAX ``device.platform`` (or ``getattr(..., "platform", ...)``)
     against ``"cuda"``, ``"rocm"``, ``"nvidia"``, ``"amd"``, or ``"hip"`` (JAX
     always reports ``"gpu"`` on both CUDA and ROCm!).
   - Never compare ``device_vendor(...)`` against ``"nvidia"``, ``"amd"``,
     ``"hip"``, or ``"gpu"`` (canonical returns are ``"cuda"``, ``"rocm"``,
     ``"cpu"``).
   - Never conflate ``"gpu"`` with ``"cuda"`` or match ``"nvidia"`` in
     membership tests (e.g. ``in ("cuda", "gpu", "nvidia")`` or
     ``not in ("cpu", "gpu", "cuda")`` omitting ``"rocm"``).
4. **Rule 9D — PHDF5 ``jax.ffi.ffi_call`` must set ``has_side_effect=True``**:
   Every ``ffi_call`` referencing a PHDF5 target (``_TARGET_READ``,
   ``_TARGET_READ_MULTI``, ``_TARGET_READ_KCHUNK_UNION``, ``_TARGET_WRITE``)
   must explicitly pass ``has_side_effect=True`` so XLA cannot DCE or reorder
   collective MPI-IO / PHDF5 calls across ranks.
5. **Rule 9E — ``DirectW0SlabWriter`` / ``stamp_w0_route`` / atomic slab amortization seals**:
   - Outside ``src/gw/ppm_accumulators.py``, callers in ``src/gw/`` must use
     :func:`gw.ppm_accumulators.amortized_slab_accumulation` rather than calling
     ``.begin_slab_accumulation(...)`` directly.
   - ``DirectW0SlabWriter.__exit__`` in ``src/gw/gw_output.py`` must guard
     ``_drain_pending_slab()`` with ``exc_type is None`` and propagate
     ``_context_error`` onto the underlying ``SlabIO`` / ``_backend`` on failure.
   - ``stamp_w0_route`` in ``src/gw/gw_output.py`` must check
     ``restart_tensor_writes_enabled(...)`` before opening HDF5 in ``"a"`` mode.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Canonical spill dispatchers — allowed to inspect concrete spill classes & ``.q_shards``.
_CANONICAL_SPILL_OWNER = "src/common/collectives.py"
_CANONICAL_SPILL_OWNERS = frozenset({
    "src/common/collectives.py",
    "src/common/q_store.py",
    "src/common/q_sweep.py",
})

_CONCRETE_QSPILL_TYPES = frozenset({
    "QHostSpill",
    "_QHostSpill",
    "QDiskSpill",
    "_QDiskSpill",
    "QDiskSpillRowView",
})

#: Audited RAM-only fast paths / read-only row-view write-eligibility checks with
#: verified ``QDiskSpill`` fallbacks (or empty-shell reuse that must NOT reuse a
#: closed ``QDiskSpill``). Upper-bound ratchet: counts may only shrink.
_AUDITED_RAM_FASTPATH_ISINSTANCE: dict[str, int] = {
    "src/centroid/refine_face.py": 1,        # L3289 _stage_L_from_host (local FP32 L_q dict/QHostSpill)
    "src/gw/gw_jax.py": 1,                   # L2577 (empty QHostSpill shell reuse)
    "src/gw/mpa/sigma_pole_source.py": 3,    # L877-878 (read-only QDiskSpillRowView in-place write guard)
    "src/gw/ppm_sigma.py": 1,                # L2775 (read-only QDiskSpillRowView in-place write guard)
    "src/gw/screening.py": 2,                # _resident_host_spill_bytes_per_rank + empty shell reuse
}

#: Audited RAM-only ``.q_shards`` access inside verified fast paths / local-only QHostSpills.
#: Upper-bound ratchet: counts may only shrink.
_AUDITED_RAM_FASTPATH_Q_SHARDS: dict[str, int] = {
    "src/centroid/refine_face.py": 1,        # _stage_L_from_host (local FP32 L_q cache)
    "src/gw/minimax_screening.py": 15,       # local RAM-only QHostSpill scratch buffers
    "src/gw/screening.py": 1,                # _resident_host_spill_bytes_per_rank (after is_disk_spill)
    "src/isdf/core.py": 1,                   # local RAM-only QHostSpill unvisited-column mask
}

#: Hard-excluded build harness outside Python runtime scope (``src/ffi/cpp/**``).
_PENDING_W29H_ALLOWLIST: dict[str, dict[str, int]] = {
    "rule_9a_isinstance": {},
    "rule_9b_q_shards": {},
    "rule_9c_backend": {
        "src/ffi/cpp/gate_one_odr.py": 1,  # frozen src/ffi/cpp/** build harness
    },
    "rule_9d_phdf5_side_effect": {},
}

_FORBIDDEN_PLATFORM_STRINGS = frozenset({"cuda", "rocm", "nvidia", "amd", "hip"})
_FORBIDDEN_VENDOR_STRINGS = frozenset({"nvidia", "amd", "hip", "gpu"})
_PHDF5_FFI_TARGET_NAMES = frozenset({
    "_TARGET_READ",
    "_TARGET_READ_MULTI",
    "_TARGET_READ_KCHUNK_UNION",
    "_TARGET_WRITE",
})
_CANONICAL_AMORTIZATION_OWNER = "src/gw/ppm_accumulators.py"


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
        and "/tests/" not in rel
        and "/bench/" not in rel
        and (root / rel).is_file()
    ]


def _is_qhostspill_type_expr(node: ast.AST) -> bool:
    """True when ``node`` names a concrete Q-spill class (or tuple/list containing one)."""
    if isinstance(node, ast.Name) and node.id in _CONCRETE_QSPILL_TYPES:
        return True
    if isinstance(node, ast.Attribute) and node.attr in _CONCRETE_QSPILL_TYPES:
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_is_qhostspill_type_expr(elt) for elt in node.elts)
    return False


def _extract_string_literals(node: ast.AST) -> set[str]:
    """Return lowercased stripped string constants in a literal or literal container."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value.strip().lower()}
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        vals: set[str] = set()
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                vals.add(elt.value.strip().lower())
        return vals
    return set()


def _has_platform_attr(node: ast.AST) -> bool:
    """True when ``node`` accesses ``.platform`` or ``getattr(..., 'platform', ...)``."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == "platform":
            return True
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == "getattr"
            and len(sub.args) >= 2
            and isinstance(sub.args[1], ast.Constant)
            and sub.args[1].value == "platform"
        ):
            return True
    return False


def _has_device_vendor_call(node: ast.AST) -> bool:
    """True when ``node`` calls ``device_vendor(...)``."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if (isinstance(fn, ast.Name) and fn.id == "device_vendor") or (
                isinstance(fn, ast.Attribute) and fn.attr == "device_vendor"
            ):
                return True
    return False


def find_isinstance_qhostspill_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Return ``(lineno, detail)`` for every ``isinstance(..., QHostSpill|QDiskSpill|QDiskSpillRowView)`` call."""
    if rel in _CANONICAL_SPILL_OWNERS:
        return []
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance"
            and len(node.args) >= 2
            and _is_qhostspill_type_expr(node.args[1])
        ):
            hits.append((
                int(node.lineno),
                "raw isinstance(..., QHostSpill/QDiskSpill/QDiskSpillRowView) — use is_q_spill()/is_disk_spill()/is_host_spill() or QSpillBase",
            ))
    return sorted(hits)


def find_q_shards_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Return ``(lineno, detail)`` for every direct ``.q_shards`` attribute access."""
    if rel in _CANONICAL_SPILL_OWNERS:
        return []
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "q_shards":
            hits.append((
                int(node.lineno),
                "direct .q_shards access — use collectives helpers (slice_host_spill/view_q_spill_rows/q_host_spill_nbytes)",
            ))
    return sorted(hits)


def find_broken_backend_checks_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Return ``(lineno, detail)`` for broken backend/platform string comparisons."""
    if rel.startswith("services/lxkit/"):
        return []
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left] + list(node.comparators)

        # 9C.1: .platform compared against vendor-specific strings.
        # Exception: ``d.platform in ("gpu", "cuda", "rocm")`` ("is any GPU") is safe on JAX.
        if any(_has_platform_attr(s) for s in sides):
            for op, comp in zip(node.ops, node.comparators):
                sv = _extract_string_literals(comp)
                bad = sv & _FORBIDDEN_PLATFORM_STRINGS
                if not bad:
                    continue
                if (
                    isinstance(op, (ast.In, ast.NotIn))
                    and {"gpu", "cuda", "rocm"}.issubset(sv)
                    and "nvidia" not in sv
                ):
                    continue
                hits.append((
                    int(node.lineno),
                    f"broken .platform comparison against {sorted(bad)} — JAX Device.platform is 'gpu' on both CUDA and ROCm; use distrib_la.mesh_platform / lxkit.device_vendor",
                ))
            # Also handle reversed comparison: "cuda" == d.platform
            left_sv = _extract_string_literals(node.left)
            left_bad = left_sv & _FORBIDDEN_PLATFORM_STRINGS
            if left_bad and any(_has_platform_attr(c) for c in node.comparators):
                hits.append((
                    int(node.lineno),
                    f"broken .platform comparison against {sorted(left_bad)} — use distrib_la.mesh_platform / lxkit.device_vendor",
                ))

        # 9C.2: device_vendor(...) compared against non-canonical strings.
        if any(_has_device_vendor_call(s) for s in sides):
            for s in sides:
                sv = _extract_string_literals(s)
                bad_v = sv & _FORBIDDEN_VENDOR_STRINGS
                if bad_v:
                    hits.append((
                        int(node.lineno),
                        f"broken device_vendor() comparison against {sorted(bad_v)} — canonical returns are 'cuda', 'rocm', 'cpu'",
                    ))

        # 9C.3: Conflating "gpu" with "cuda" (or checking "nvidia") without "rocm".
        for op, comp in zip(node.ops, node.comparators):
            if isinstance(op, (ast.In, ast.NotIn)):
                sv = _extract_string_literals(comp)
                if "nvidia" in sv:
                    hits.append((
                        int(node.lineno),
                        f"forbidden 'nvidia' backend literal in {sorted(sv)} — use canonical 'cuda'",
                    ))
                elif "cuda" in sv and "gpu" in sv and "rocm" not in sv:
                    hits.append((
                        int(node.lineno),
                        f"conflates 'gpu' with 'cuda' (missing 'rocm') in {sorted(sv)} — breaks ROCm/Frontier detection",
                    ))
    # Deduplicate by (lineno, detail)
    return sorted(set(hits))


def _is_phdf5_target_expr(node: ast.AST) -> bool:
    """True when ``node`` names a PHDF5 FFI target symbol or ``phdf5`` string literal."""
    if isinstance(node, ast.Name) and node.id in _PHDF5_FFI_TARGET_NAMES:
        return True
    if isinstance(node, ast.Attribute) and node.attr in _PHDF5_FFI_TARGET_NAMES:
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip().lower()
        if "phdf5" in val:
            return True
    return False


def find_phdf5_ffi_missing_side_effect_in_source(
    source: str, rel: str = "<mem>",
) -> list[tuple[int, str]]:
    """Return ``(lineno, detail)`` for PHDF5 ``ffi_call`` sites missing ``has_side_effect=True``."""
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_ffi_call = (
            (isinstance(fn, ast.Name) and fn.id == "ffi_call")
            or (isinstance(fn, ast.Attribute) and fn.attr == "ffi_call")
        )
        if not is_ffi_call:
            continue
        target_arg = node.args[0] if node.args else None
        if target_arg is None:
            for kw in node.keywords:
                if kw.arg == "target_name":
                    target_arg = kw.value
                    break
        if target_arg is None or not _is_phdf5_target_expr(target_arg):
            continue
        has_side_effect_true = any(
            kw.arg == "has_side_effect"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in node.keywords
        )
        if not has_side_effect_true:
            hits.append((
                int(node.lineno),
                "PHDF5 ffi_call missing has_side_effect=True — XLA may DCE/reorder collective MPI-IO",
            ))
    return sorted(hits)


def _expr_checks_exc_type_is_none(test: ast.AST) -> bool:
    """True when ``test`` contains an ``exc_type is None`` (or ``None is exc_type``) check."""
    for sub in ast.walk(test):
        if not isinstance(sub, ast.Compare) or len(sub.ops) != 1:
            continue
        if not isinstance(sub.ops[0], ast.Is):
            continue
        left, right = sub.left, sub.comparators[0]
        if (
            isinstance(left, ast.Name) and left.id == "exc_type"
            and isinstance(right, ast.Constant) and right.value is None
        ) or (
            isinstance(right, ast.Name) and right.id == "exc_type"
            and isinstance(left, ast.Constant) and left.value is None
        ):
            return True
    return False


def _stmt_contains_drain_pending_call(stmts: list[ast.stmt]) -> list[int]:
    lines: list[int] = []
    for st in stmts:
        for sub in ast.walk(st):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "_drain_pending_slab"
            ):
                lines.append(int(sub.lineno))
    return lines


def find_slab_writer_and_amortization_violations_in_source(
    source: str, rel: str = "<mem>",
) -> list[tuple[int, str]]:
    """Enforce Wave 30F Rule 9E: atomic slab amortization, DirectW0SlabWriter.__exit__, stamp_w0_route."""
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []

    # 9E.1: Outside src/gw/ppm_accumulators.py, no direct .begin_slab_accumulation(...) in src/gw/.
    if rel.startswith("src/gw/") and rel != _CANONICAL_AMORTIZATION_OWNER:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "begin_slab_accumulation"
            ):
                hits.append((
                    int(node.lineno),
                    "direct .begin_slab_accumulation() outside ppm_accumulators.py — use amortized_slab_accumulation()",
                ))

    # 9E.2: DirectW0SlabWriter.__exit__ collective safety & _context_error propagation.
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DirectW0SlabWriter":
            exit_fn = next(
                (m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "__exit__"),
                None,
            )
            if exit_fn is None:
                hits.append((int(node.lineno), "DirectW0SlabWriter missing __exit__"))
            else:
                # Check every _drain_pending_slab() call is inside an `if ... exc_type is None:` branch.
                guarded_lines: set[int] = set()
                for sub in ast.walk(exit_fn):
                    if isinstance(sub, ast.If) and _expr_checks_exc_type_is_none(sub.test):
                        guarded_lines.update(_stmt_contains_drain_pending_call(sub.body))
                for ln in _stmt_contains_drain_pending_call(exit_fn.body):
                    if ln not in guarded_lines:
                        hits.append((
                            ln,
                            "DirectW0SlabWriter.__exit__ calls _drain_pending_slab() without `exc_type is None` guard",
                        ))
                # Check _context_error assignment on both io and _backend before closing.
                ctx_targets: set[str] = set()
                for sub in ast.walk(exit_fn):
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Attribute) and tgt.attr == "_context_error":
                                if isinstance(tgt.value, ast.Name):
                                    ctx_targets.add(tgt.value.id)
                                else:
                                    ctx_targets.add(ast.dump(tgt.value))
                if len(ctx_targets) < 2:
                    hits.append((
                        int(exit_fn.lineno),
                        "DirectW0SlabWriter.__exit__ must propagate _context_error onto both io and io._backend",
                    ))

        # 9E.3: stamp_w0_route must check restart_tensor_writes_enabled before open_h5_settled.
        if isinstance(node, ast.FunctionDef) and node.name == "stamp_w0_route":
            guard_lines: list[int] = []
            open_lines: list[int] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    fn = sub.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname == "restart_tensor_writes_enabled":
                        guard_lines.append(int(sub.lineno))
                    elif fname == "open_h5_settled":
                        open_lines.append(int(sub.lineno))
            if open_lines and (not guard_lines or min(guard_lines) > min(open_lines)):
                hits.append((
                    min(open_lines),
                    "stamp_w0_route opens HDF5 without checking restart_tensor_writes_enabled() first",
                ))

    return sorted(set(hits))


def _check_rule(
    name: str,
    finder,
    permanent_caps: dict[str, int],
    pending_caps: dict[str, int],
    sources: list[Path],
    root: Path = ROOT,
) -> list[str]:
    violations: list[str] = []
    for path in sources:
        rel = path.relative_to(root).as_posix()
        hits = finder(path.read_text(encoding="utf-8"), rel=rel)
        allowed = int(permanent_caps.get(rel, 0)) + int(pending_caps.get(rel, 0))
        if len(hits) > allowed:
            details = "; ".join(f"L{ln}: {msg}" for ln, msg in hits[:5])
            if len(hits) > 5:
                details += f" (+{len(hits) - 5} more)"
            violations.append(
                f"[{name}] {rel}: found {len(hits)} site(s), allowed={allowed}: {details}"
            )
    return violations


def test_rule_9a_no_unguarded_isinstance_qhostspill() -> None:
    sources = _repo_sources()
    violations = _check_rule(
        "Rule 9A",
        find_isinstance_qhostspill_in_source,
        _AUDITED_RAM_FASTPATH_ISINSTANCE,
        _PENDING_W29H_ALLOWLIST["rule_9a_isinstance"],
        sources,
    )
    assert not violations, (
        "Rule 9A violation — unguarded isinstance(..., QHostSpill) breaks QDiskSpill:\n  "
        + "\n  ".join(violations)
    )


def test_rule_9b_no_unguarded_q_shards() -> None:
    sources = _repo_sources()
    violations = _check_rule(
        "Rule 9B",
        find_q_shards_in_source,
        _AUDITED_RAM_FASTPATH_Q_SHARDS,
        _PENDING_W29H_ALLOWLIST["rule_9b_q_shards"],
        sources,
    )
    assert not violations, (
        "Rule 9B violation — unguarded .q_shards access crashes on QDiskSpill:\n  "
        + "\n  ".join(violations)
    )


def test_rule_9c_no_broken_backend_checks() -> None:
    sources = _repo_sources()
    violations = _check_rule(
        "Rule 9C",
        find_broken_backend_checks_in_source,
        {},
        _PENDING_W29H_ALLOWLIST["rule_9c_backend"],
        sources,
    )
    assert not violations, (
        "Rule 9C violation — broken CUDA/ROCm backend string check:\n  "
        + "\n  ".join(violations)
    )


def test_rule_9d_phdf5_ffi_has_side_effect() -> None:
    sources = _repo_sources()
    violations = _check_rule(
        "Rule 9D",
        find_phdf5_ffi_missing_side_effect_in_source,
        {},
        _PENDING_W29H_ALLOWLIST["rule_9d_phdf5_side_effect"],
        sources,
    )
    assert not violations, (
        "Rule 9D violation — PHDF5 ffi_call missing has_side_effect=True:\n  "
        + "\n  ".join(violations)
    )


def test_rule_9e_slab_writer_and_amortization_seals() -> None:
    sources = _repo_sources()
    violations = _check_rule(
        "Rule 9E",
        find_slab_writer_and_amortization_violations_in_source,
        {},
        {},
        sources,
    )
    assert not violations, (
        "Rule 9E violation — DirectW0SlabWriter / stamp_w0_route / slab amortization seal:\n  "
        + "\n  ".join(violations)
    )


def test_lint_rules_catch_synthetic_regressions() -> None:
    # Rule 9A / 10C.3 catches raw concrete spill isinstance checks, allows is_q_spill/is_disk_spill/is_host_spill.
    assert find_isinstance_qhostspill_in_source("isinstance(x, QHostSpill)", "src/gw/foo.py")
    assert find_isinstance_qhostspill_in_source("isinstance(x, (HostSpill, _coll.QHostSpill))", "src/gw/foo.py")
    assert find_isinstance_qhostspill_in_source("isinstance(x, QDiskSpill)", "src/gw/foo.py")
    assert find_isinstance_qhostspill_in_source("isinstance(x, _coll.QDiskSpillRowView)", "src/gw/foo.py")
    assert not find_isinstance_qhostspill_in_source("is_q_spill(x) or is_host_spill(x) or is_disk_spill(x)", "src/gw/foo.py")
    assert not find_isinstance_qhostspill_in_source("isinstance(x, QHostSpill)", _CANONICAL_SPILL_OWNER)
    assert not find_isinstance_qhostspill_in_source("isinstance(x, QDiskSpill)", "src/common/q_sweep.py")

    # Rule 9B catches .q_shards outside collectives.py and q_sweep.py.
    assert find_q_shards_in_source("s = x.q_shards[0]", "src/gw/foo.py")
    assert not find_q_shards_in_source("s = view_q_spill_rows(x, [0])", "src/gw/foo.py")
    assert not find_q_shards_in_source("s = x.q_shards[0]", _CANONICAL_SPILL_OWNER)
    assert not find_q_shards_in_source("s = x.q_shards[0]", "src/common/q_sweep.py")

    # Rule 9C catches every broken backend check and allows canonical checks.
    assert find_broken_backend_checks_in_source("d.platform == 'cuda'", "src/gw/foo.py")
    assert find_broken_backend_checks_in_source("getattr(d, 'platform', 'cpu').lower() == 'cuda'", "src/gw/foo.py")
    assert find_broken_backend_checks_in_source("device_vendor(d) != 'nvidia'", "src/gw/foo.py")
    assert find_broken_backend_checks_in_source("backend in ('cuda', 'gpu', 'nvidia')", "src/gw/foo.py")
    assert find_broken_backend_checks_in_source("platform not in ('cpu', 'gpu', 'cuda')", "src/gw/foo.py")
    assert not find_broken_backend_checks_in_source("device_vendor(d) == 'cuda'", "src/gw/foo.py")
    assert not find_broken_backend_checks_in_source("mesh_platform(mesh) == 'CUDA'", "src/gw/foo.py")
    assert not find_broken_backend_checks_in_source("platform not in ('cpu', 'gpu', 'cuda', 'rocm')", "src/gw/foo.py")
    assert not find_broken_backend_checks_in_source("d.platform in ('gpu', 'cuda', 'rocm')", "src/runtime/__init__.py")

    # Rule 9D catches PHDF5 ffi_call without has_side_effect=True, allows has_side_effect=True.
    assert find_phdf5_ffi_missing_side_effect_in_source(
        "jax.ffi.ffi_call(_TARGET_READ, out_type)(x)", "src/ffi/io.py",
    )
    assert find_phdf5_ffi_missing_side_effect_in_source(
        "jax.ffi.ffi_call(_TARGET_WRITE, out_type, has_side_effect=False)(x)", "src/ffi/io.py",
    )
    assert find_phdf5_ffi_missing_side_effect_in_source(
        "ffi_call(_TARGET_READ_KCHUNK_UNION, out_type)(x)", "src/ffi/io.py",
    )
    assert not find_phdf5_ffi_missing_side_effect_in_source(
        "jax.ffi.ffi_call(_TARGET_READ, out_type, has_side_effect=True)(x)", "src/ffi/io.py",
    )
    assert not find_phdf5_ffi_missing_side_effect_in_source(
        "jax.ffi.ffi_call(_OTHER_TARGET, out_type)(x)", "src/ffi/other.py",
    )

    # Rule 9E catches direct .begin_slab_accumulation(), unguarded DirectW0SlabWriter.__exit__,
    # missing _context_error propagation, and unguarded stamp_w0_route.
    assert find_slab_writer_and_amortization_violations_in_source(
        "acc.begin_slab_accumulation()", "src/gw/mpa/sigma.py",
    )
    assert not find_slab_writer_and_amortization_violations_in_source(
        "acc.begin_slab_accumulation()", _CANONICAL_AMORTIZATION_OWNER,
    )
    bad_writer = (
        "class DirectW0SlabWriter:\n"
        "    def __exit__(self, exc_type, exc, tb):\n"
        "        self._drain_pending_slab()\n"
        "        self._io.close()\n"
    )
    bad_hits = find_slab_writer_and_amortization_violations_in_source(bad_writer, "src/gw/gw_output.py")
    assert len(bad_hits) == 2, f"Expected drain + _context_error hits, got {bad_hits}"
    good_writer = (
        "class DirectW0SlabWriter:\n"
        "    def __exit__(self, exc_type, exc, tb):\n"
        "        if not self._failed and exc_type is None:\n"
        "            self._drain_pending_slab()\n"
        "        io._context_error = err\n"
        "        _backend._context_error = err\n"
    )
    assert not find_slab_writer_and_amortization_violations_in_source(good_writer, "src/gw/gw_output.py")
    bad_stamp = (
        "def stamp_w0_route(fn, cfg):\n"
        "    with open_h5_settled(fn, 'a') as f:\n"
        "        pass\n"
    )
    assert find_slab_writer_and_amortization_violations_in_source(bad_stamp, "src/gw/gw_output.py")
    good_stamp = (
        "def stamp_w0_route(fn, cfg):\n"
        "    if not restart_tensor_writes_enabled(cfg, fn):\n"
        "        return\n"
        "    with open_h5_settled(fn, 'a') as f:\n"
        "        pass\n"
    )
    assert not find_slab_writer_and_amortization_violations_in_source(good_stamp, "src/gw/gw_output.py")


def main() -> int:
    tests = (
        test_rule_9a_no_unguarded_isinstance_qhostspill,
        test_rule_9b_no_unguarded_q_shards,
        test_rule_9c_no_broken_backend_checks,
        test_rule_9d_phdf5_ffi_has_side_effect,
        test_rule_9e_slab_writer_and_amortization_seals,
        test_lint_rules_catch_synthetic_regressions,
    )
    for fn in tests:
        fn()
    print(f"test_spill_and_backend_hygiene_lint: PASS ({len(tests)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
