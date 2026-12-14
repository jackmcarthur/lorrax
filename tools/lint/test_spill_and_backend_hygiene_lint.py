"""AST lint gate (Wave 29H): spill duck-typing & cross-platform backend hygiene (Rules 9A, 9B, 9C).

Pure-stdlib login-node gate (no JAX, no numpy, no ``src`` imports) runnable with
plain ``python3 tools/lint/test_spill_and_backend_hygiene_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces three structural invariants across ``src/`` and ``services/*/src/``:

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
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Canonical spill dispatcher — allowed to inspect ``QHostSpill`` / ``.q_shards``.
_CANONICAL_SPILL_OWNER = "src/common/collectives.py"

#: Audited RAM-only fast paths with verified ``QDiskSpill`` branch/fallback
#: (or intentional empty-shell reuse that must NOT reuse a closed ``QDiskSpill``).
#: Upper-bound ratchet: counts may only shrink.
_AUDITED_RAM_FASTPATH_ISINSTANCE: dict[str, int] = {
    "src/gw/gw_init.py": 1,       # L2772 (after is_disk_spill at L2737)
    "src/gw/gw_jax.py": 1,        # L2541 (empty QHostSpill shell reuse)
    "src/gw/mpa/sigma.py": 6,     # _can_cpu_mask / _can_cpu_census (1-q QDiskSpill fallback)
    "src/gw/ppm_sigma.py": 9,     # _InvalidStaticSubtileSource / _cpu_count_disjoint / _cpu_mask_qhost
    "src/gw/screening.py": 3,     # _resident_host_spill_bytes_per_rank + empty shell reuse
    "src/gw/v_q_g_flat.py": 3,    # _measure_covariance_host_spill / _project_fixed_q_host_spill (after is_disk_spill)
}

#: Audited RAM-only ``.q_shards`` access inside verified fast paths / local-only QHostSpills.
#: Upper-bound ratchet: counts may only shrink.
_AUDITED_RAM_FASTPATH_Q_SHARDS: dict[str, int] = {
    "src/gw/minimax_screening.py": 15,  # local RAM-only QHostSpill scratch buffers
    "src/gw/mpa/sigma.py": 12,          # _can_cpu_mask / _can_cpu_census RAM fast path
    "src/gw/ppm_sigma.py": 20,          # RAM fast paths with 1-q QDiskSpill fallback
    "src/gw/screening.py": 1,           # _resident_host_spill_bytes_per_rank (after is_disk_spill)
    "src/gw/v_q_g_flat.py": 3,          # RAM fast paths right after is_disk_spill branch
    "src/isdf/core.py": 11,             # local RAM-only QHostSpill scratch buffers
}

#: Temporary Wave 29H shrinking allowlist for files owned by parallel builders
#: H1 (``src/ffi/fft.py``, ``src/ffi/cpp/gate_one_odr.py``),
#: H3 (``src/centroid/refine_face.py``), and
#: H5 (``src/gw/gw_init.py``, ``src/gw/isdf_fitting.py``, ``src/gw/downfold_run.py``).
#: ZERO entries are permitted for files owned by Builder H2.
#: Burn every entry below to 0 once H1/H3/H5 merge!
_PENDING_W29H_ALLOWLIST: dict[str, dict[str, int]] = {
    "rule_9a_isinstance": {
        "src/centroid/refine_face.py": 7,  # H3
        "src/gw/downfold_run.py": 5,       # H5
    },
    "rule_9b_q_shards": {
        "src/centroid/refine_face.py": 5,  # H3
        "src/gw/gw_init.py": 5,            # H5 (L3101/3198/3202 + L2777/2798)
    },
    "rule_9c_backend": {
        "src/ffi/cpp/gate_one_odr.py": 1,  # H1 (L81 backend in ("gpu", "cuda"))
        "src/ffi/fft.py": 1,               # H1 (L1641 device_vendor != "nvidia")
        "src/gw/gw_init.py": 1,            # H5 (L1730 .platform == "cuda")
        "src/gw/isdf_fitting.py": 2,       # H5 (L883, L1453 .platform == "cuda")
    },
}

_FORBIDDEN_PLATFORM_STRINGS = frozenset({"cuda", "rocm", "nvidia", "amd", "hip"})
_FORBIDDEN_VENDOR_STRINGS = frozenset({"nvidia", "amd", "hip", "gpu"})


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
    """True when ``node`` names ``QHostSpill`` (or tuple/list containing it)."""
    if isinstance(node, ast.Name) and node.id in ("QHostSpill", "_QHostSpill"):
        return True
    if isinstance(node, ast.Attribute) and node.attr in ("QHostSpill", "_QHostSpill"):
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
    """Return ``(lineno, detail)`` for every ``isinstance(..., QHostSpill)`` call."""
    if rel == _CANONICAL_SPILL_OWNER:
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
                "raw isinstance(..., QHostSpill) — use is_q_spill()/is_host_spill() or document RAM fast path",
            ))
    return sorted(hits)


def find_q_shards_in_source(source: str, rel: str = "<mem>") -> list[tuple[int, str]]:
    """Return ``(lineno, detail)`` for every direct ``.q_shards`` attribute access."""
    if rel == _CANONICAL_SPILL_OWNER:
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


def test_lint_rules_catch_synthetic_regressions() -> None:
    # Rule 9A catches raw QHostSpill checks, allows is_q_spill/is_host_spill.
    assert find_isinstance_qhostspill_in_source("isinstance(x, QHostSpill)", "src/gw/foo.py")
    assert find_isinstance_qhostspill_in_source("isinstance(x, (HostSpill, _coll.QHostSpill))", "src/gw/foo.py")
    assert not find_isinstance_qhostspill_in_source("is_q_spill(x) or is_host_spill(x)", "src/gw/foo.py")
    assert not find_isinstance_qhostspill_in_source("isinstance(x, QHostSpill)", _CANONICAL_SPILL_OWNER)

    # Rule 9B catches .q_shards outside collectives.py.
    assert find_q_shards_in_source("s = x.q_shards[0]", "src/gw/foo.py")
    assert not find_q_shards_in_source("s = view_q_spill_rows(x, [0])", "src/gw/foo.py")
    assert not find_q_shards_in_source("s = x.q_shards[0]", _CANONICAL_SPILL_OWNER)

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


def main() -> int:
    tests = (
        test_rule_9a_no_unguarded_isinstance_qhostspill,
        test_rule_9b_no_unguarded_q_shards,
        test_rule_9c_no_broken_backend_checks,
        test_lint_rules_catch_synthetic_regressions,
    )
    for fn in tests:
        fn()
    print(f"test_spill_and_backend_hygiene_lint: PASS ({len(tests)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
