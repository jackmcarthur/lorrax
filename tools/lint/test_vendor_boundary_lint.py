"""AST lint gate (Wave 45): vendor boundary isolation across physics & reporting layers (Rules V-1 to V-3).

Pure-stdlib login-node gate (zero JAX, NumPy, or ``src`` imports) runnable with
plain ``python3 tools/lint/test_vendor_boundary_lint.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces three architectural isolation rules preventing vendor-specific platform
names, libraries, and FFI internals from leaking into physics and reporting code:

1. **Rule V-1 — No vendor/library comparisons, dispatch dicts, or hardcoded backend tuples
   in governed physics & common planner/reporter modules:**
   Flags ``ast.Compare`` against platform/library literals (``"CUDA"``, ``"ROCM"``,
   ``"cuda"``, ``"rocm"``, ``"cusolvermp"``, ``"scalapack"``, ``"elpa"``, ``"mathdx"``,
   ``"kdft"``), ``ast.Dict`` keyed by any of those literals, and tuple/list/set
   literals enumerating >= 2 vendor LA/FFT libraries (use ``lxkit.leg_for_platform`` /
   ``lxkit.normalize_platform``, ``distrib_la.EIGH_BACKENDS`` / ``LU_BACKENDS`` /
   ``VENDOR_DISTRIBUTED_BACKENDS``, ``distrib_la.supports_donated_distributed_la``,
   ``distrib_la.distributed_tile_multiplier``, and ``ffi.common.families`` labels).
2. **Rule V-2 — No direct vendor FFI/service symbol imports, attribute accesses,
   private provider imports, or vendor env-var reads in governed physics modules:**
   Forbids importing or referencing internal/vendor-specific symbols such as
   ``_MATHDX_DOWN``, ``_KDFT_DOWN``, ``kdft_*``, ``rocm_kbox_*``, ``rocm_outer_*``,
   ``stage_nvrtc_headers``, ``chi_unfold_scratch_bytes``, ``klead_unfold_scratch_bytes``,
   ``backend_module("cusolvermp"|"scalapack"|"elpa")``, private provider submodules
   (``._cusolvermp``/``._elpa``/``._scalapack``), vendor ``lorrax_<vendor>_*`` targets,
   and raw ``LORRAX_KDFT_OUTER`` env lookups.
3. **Rule V-3 — No hardcoded ``"nvidia-smi"`` or bare ``"NCCL"`` in ``src/common/`` and ``src/gw/``:**
   Flags non-docstring string literals containing ``nvidia-smi`` (without ``rocm-smi``)
   or word-bounded ``NCCL`` (without ``RCCL``) in ``src/common/`` (excluding the L3
   monitor substrate ``src/common/gpu_utils.py``) and ``src/gw/``.  Use
   ``PlatformLeg.gpu_monitor_tool`` and ``PlatformLeg.collective_library``.

All pre-existing legacy sites outside Wave 45-A ownership are pinned with an exact
bidirectional ratchet (:data:`_VENDOR_BOUNDARY_RATCHET`): any new leak OR stale
over-allowance fails with ``GATE vendor-boundary-leak``.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Platform and vendor-library tokens forbidden in governed physics branching/tables.
_VENDOR_PLATFORM_TOKENS = frozenset({"CUDA", "ROCM", "cuda", "rocm"})
_VENDOR_LIBRARY_TOKENS = frozenset({"cusolvermp", "scalapack", "elpa", "mathdx", "kdft"})
_V1_TOKENS = _VENDOR_PLATFORM_TOKENS | _VENDOR_LIBRARY_TOKENS

#: Vendor-specific FFI/service symbols forbidden in governed physics modules (Rule V-2).
_V2_FORBIDDEN_SYMBOLS = frozenset({
    "_MATHDX_DOWN",
    "_KDFT_DOWN",
    "mathdx_refusal",
    "kdft_refusal",
    "kdft_kbox_refusal",
    "kdft_kbox_chi_refusal",
    "kdft_kbox_wparent_refusal",
    "kdft_kbox_m7_scratch_bytes",
    "kdft_kbox_chi_scratch_bytes",
    "kdft_kbox_wparent_scratch_bytes",
    "kdft_outer_refusal",
    "kdft_outer_decode_refusal",
    "rocm_kbox_target",
    "rocm_kbox_wparent_target",
    "rocm_klead_target",
    "rocm_outer_refusal",
    "rocm_outer_target",
    "rocm_plane_fft_target",
    "release_cusolvermp_workspace",
    "stage_nvrtc_headers",
    "chi_unfold_scratch_bytes",
    "klead_unfold_scratch_bytes",
})

_V2_PRIVATE_PROVIDER_SUFFIXES = (
    "._cusolvermp",
    "._elpa",
    "._scalapack",
    "._native2d",
    "._rocsolver",
)
_V2_VENDOR_TARGET_PREFIXES = (
    "lorrax_cusolvermp_",
    "lorrax_elpa_",
    "lorrax_scalapack_",
    "lorrax_mathdx_",
    "lorrax_kdft_",
)

#: Governed directories for Rules V-1 and V-2.
_GOVERNED_PHYSICS_DIRS = (
    "src/gw/",
    "src/bse/",
    "src/isdf/",
    "src/centroid/",
    "src/bandstructure/",
    "src/psp/",
    "src/postprocess/",
    "src/tdagw/",
    "src/solvers/",
)

#: Audited L3 substrate modules explicitly exempt from Rules V-1 and V-2.
_L3_PHYSICS_EXEMPT = frozenset({
    "src/centroid/es_nufft.py",
    "src/common/fft_helpers.py",
    "src/common/gpu_utils.py",
})

#: L3 GPU monitoring substrate exempt from Rule V-3 (invokes nvidia-smi / rocm-smi directly).
_L3_V3_EXEMPT = frozenset({
    "src/common/gpu_utils.py",
})

_NCCL_RE = re.compile(r"\bNCCL\b")
_RCCL_RE = re.compile(r"\bRCCL\b")

#: Exact bidirectional ratchet for remaining pre-existing vendor-boundary hits outside
#: cleaned Wave 45-A modules.  Counts may only shrink (strictly 0 for every cleaned file).
_VENDOR_BOUNDARY_RATCHET: dict[str, int] = {
    "src/gw/gw_config.py": 1,  # _input_backend runtime_platform vocabulary validation
}


def _repo_src_files(root: Path = ROOT) -> list[tuple[str, Path]]:
    """Tracked + untracked non-ignored Python files under ``src/`` via ``git ls-files``."""
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
        text=True,
    ).splitlines()
    files: list[tuple[str, Path]] = []
    for rel in sorted(set(out)):
        if rel.startswith("src/") and rel.endswith(".py"):
            path = root / rel
            if path.is_file():
                files.append((rel, path))
    return files


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Return ``id(node)`` for every module/class/function docstring ``ast.Constant``."""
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


def _str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_governed_v1_v2(relpath: str) -> bool:
    if relpath in _L3_PHYSICS_EXEMPT:
        return False
    return relpath.startswith(_GOVERNED_PHYSICS_DIRS) or relpath.startswith("src/common/")


def _is_governed_v3(relpath: str) -> bool:
    if relpath in _L3_V3_EXEMPT:
        return False
    return relpath.startswith(_GOVERNED_PHYSICS_DIRS) or relpath.startswith("src/common/")


def scan_vendor_boundary_source(source: str, relpath: str) -> list[tuple[int, str, str]]:
    """Scan Python ``source`` at repo-relative ``relpath``; return sorted ``(lineno, rule, detail)``."""
    tree = ast.parse(source, filename=relpath)
    doc_ids = _docstring_node_ids(tree)
    hits: list[tuple[int, str, str]] = []

    if _is_governed_v1_v2(relpath):
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                vals: list[str] = []
                lv = _str_const(node.left)
                if lv in _V1_TOKENS:
                    vals.append(lv)
                for comp in node.comparators:
                    cv = _str_const(comp)
                    if cv in _V1_TOKENS:
                        vals.append(cv)
                    elif isinstance(comp, (ast.Tuple, ast.List, ast.Set)):
                        for elt in comp.elts:
                            ev = _str_const(elt)
                            if ev in _V1_TOKENS:
                                vals.append(ev)
                if vals:
                    hits.append((node.lineno, "V-1", f"vendor/library comparison {sorted(set(vals))}"))
            elif isinstance(node, ast.Dict):
                keys = [k for k in (_str_const(key) for key in node.keys) if k in _V1_TOKENS]
                if keys:
                    hits.append((node.lineno, "V-1", f"vendor dispatch dict {sorted(set(keys))}"))
            elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                libs = [v for v in (_str_const(e) for e in node.elts) if v in _VENDOR_LIBRARY_TOKENS]
                if len(set(libs)) >= 2:
                    hits.append((node.lineno, "V-1", f"hardcoded vendor backend sequence {sorted(set(libs))}"))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.endswith(_V2_PRIVATE_PROVIDER_SUFFIXES):
                        hits.append((node.lineno, "V-2", f"private provider import {alias.name!r}"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.endswith(_V2_PRIVATE_PROVIDER_SUFFIXES):
                    hits.append((node.lineno, "V-2", f"private provider import {mod!r}"))
                for alias in node.names:
                    if alias.name in _V2_FORBIDDEN_SYMBOLS:
                        hits.append((node.lineno, "V-2", f"direct vendor symbol import {alias.name!r}"))
            elif isinstance(node, ast.Attribute) and node.attr in _V2_FORBIDDEN_SYMBOLS:
                hits.append((node.lineno, "V-2", f"direct vendor attribute .{node.attr}"))
            elif isinstance(node, ast.Call):
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                str_args = [
                    v for v in (
                        *(_str_const(a) for a in node.args),
                        *(_str_const(kw.value) for kw in node.keywords),
                    )
                    if v is not None
                ]
                if fname == "backend_module":
                    for arg in str_args:
                        if arg in _VENDOR_LIBRARY_TOKENS:
                            hits.append((node.lineno, "V-2", f"direct backend_module({arg!r})"))
                if fname in ("has_target", "probe_target"):
                    for arg in str_args:
                        if arg.startswith(_V2_VENDOR_TARGET_PREFIXES):
                            hits.append((node.lineno, "V-2", f"direct vendor target check {fname}({arg!r})"))
                if fname in ("get", "getenv") and "LORRAX_KDFT_OUTER" in str_args:
                    hits.append((node.lineno, "V-2", "direct LORRAX_KDFT_OUTER env read"))
            elif isinstance(node, ast.Subscript):
                if _str_const(node.slice) == "LORRAX_KDFT_OUTER":
                    hits.append((node.lineno, "V-2", "direct LORRAX_KDFT_OUTER env subscript"))

    if _is_governed_v3(relpath):
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
                text = node.value
                low = text.lower()
                if "nvidia-smi" in low and "rocm-smi" not in low:
                    hits.append((node.lineno, "V-3", "hardcoded 'nvidia-smi' string literal"))
                if _NCCL_RE.search(text) and not _RCCL_RE.search(text):
                    hits.append((node.lineno, "V-3", "hardcoded bare 'NCCL' string literal"))

    return sorted(set(hits))


def scan_repo_vendor_boundary(root: Path = ROOT) -> dict[str, list[tuple[int, str, str]]]:
    """Scan all governed ``src/`` modules and return ``{relpath: hits}`` for files with >= 1 hit."""
    found: dict[str, list[tuple[int, str, str]]] = {}
    for rel, path in _repo_src_files(root):
        if not (_is_governed_v1_v2(rel) or _is_governed_v3(rel)):
            continue
        hits = scan_vendor_boundary_source(path.read_text(encoding="utf-8"), rel)
        if hits:
            found[rel] = hits
    return found


def test_vendor_boundary_ratchet():
    """Enforce exact bidirectional vendor-boundary ratchet across all governed ``src/`` files."""
    found = scan_repo_vendor_boundary(ROOT)
    failures: list[str] = []

    for rel, hits in sorted(found.items()):
        allowed = _VENDOR_BOUNDARY_RATCHET.get(rel, 0)
        if len(hits) != allowed:
            details = "; ".join(f"L{ln}[{rule}] {msg}" for ln, rule, msg in hits)
            failures.append(
                f"{rel}: got {len(hits)} hit(s) ({details}); want {allowed}"
            )

    for rel, allowed in sorted(_VENDOR_BOUNDARY_RATCHET.items()):
        if rel not in found and allowed != 0:
            failures.append(
                f"{rel}: got 0 hit(s); want {allowed} (stale ratchet — shrink _VENDOR_BOUNDARY_RATCHET)"
            )

    assert not failures, (
        "GATE vendor-boundary-leak: got: "
        + " | ".join(failures)
        + "; want: exact match with _VENDOR_BOUNDARY_RATCHET (0 on all cleaned physics/common files); "
        + "why: vendor/platform/library branching belongs in lxkit, distrib_la, and ffi capability APIs; "
        + "fix: replace vendor checks with lxkit/distrib_la/ffi capability helpers or update the ratchet."
    )


def test_vendor_boundary_scan_can_fail():
    """RED synthetic control: scanner must catch every V-1, V-2, and V-3 violation pattern."""
    cases = [
        ("src/gw/fake.py", 'if plat == "CUDA":\n    pass\n', "V-1"),
        ("src/bse/fake.py", 'if plat != "ROCM":\n    pass\n', "V-1"),
        ("src/isdf/fake.py", 'if eig.backend == "cusolvermp":\n    pass\n', "V-1"),
        ("src/gw/fake.py", 'if bk in ("cusolvermp", "scalapack", "elpa"):\n    pass\n', "V-1"),
        ("src/gw/fake.py", 'kconv = {"CUDA": "mathdx", "ROCM": "kdft"}\n', "V-1"),
        ("src/psp/fake.py", 'choices = ("auto", "cusolvermp", "elpa", "scalapack")\n', "V-1"),
        ("src/common/runtime_health.py", 'x = fft_mod._MATHDX_DOWN\n', "V-2"),
        ("src/common/runtime_health.py", 'x = fft_mod._KDFT_DOWN\n', "V-2"),
        ("src/gw/fake.py", 'from ffi.fft import kdft_kbox_m7_scratch_bytes\n', "V-2"),
        ("src/gw/fake.py", 'from ffi.fft import stage_nvrtc_headers\n', "V-2"),
        ("src/gw/fake.py", 'from common.fft_helpers import klead_unfold_scratch_bytes\n', "V-2"),
        ("src/gw/fake.py", 'from distrib_la import backend_module\nbackend_module("cusolvermp")\n', "V-2"),
        ("src/gw/fake.py", 'from distrib_la import backend_module\nbackend_module(name="cusolvermp")\n', "V-2"),
        ("src/gw/fake.py", 'import distrib_la._cusolvermp as cm\n', "V-2"),
        ("src/gw/fake.py", 'from distrib_la._cusolvermp import release_cusolvermp_workspace\n', "V-2"),
        ("src/gw/fake.py", 'has_target("lorrax_cusolvermp_batched_solve_lu_rm_donated", p)\n', "V-2"),
        ("src/bse/fake.py", 'import os\nv = os.environ.get("LORRAX_KDFT_OUTER", "measured")\n', "V-2"),
        ("src/bse/fake.py", 'import os\nv = os.environ.get(key="LORRAX_KDFT_OUTER")\n', "V-2"),
        ("src/gw/fake.py", 'msg = "nvidia-smi whole-GPU sample"\n', "V-3"),
        ("src/common/report_blocks.py", 'collectives = "NCCL"\n', "V-3"),
    ]
    for rel, code, expected_rule in cases:
        hits = scan_vendor_boundary_source(code, rel)
        assert any(rule == expected_rule for _, rule, _ in hits), (
            f"RED control failed: expected {expected_rule} on {rel!r} snippet {code!r}, got {hits}"
        )


def test_vendor_boundary_scan_does_not_cry_wolf():
    """GREEN synthetic control: capability-driven code, docstrings, defaults, and L3 substrates pass cleanly."""
    clean_cases = [
        (
            "src/gw/clean.py",
            '"""Docstring mentioning CUDA, ROCM, NCCL, and nvidia-smi is fine."""\n'
            'def plan(platform: str = "CUDA"):\n'
            '    from lxkit import leg_for_platform, normalize_platform\n'
            '    from distrib_la import distributed_tile_multiplier, supports_donated_distributed_la\n'
            '    from ffi.fft import sigma_kconv_scratch_bytes, stage_rtc_headers\n'
            '    leg = leg_for_platform(normalize_platform(platform))\n'
            '    tool = leg.gpu_monitor_tool\n'
            '    col = leg.collective_library.upper()\n'
            '    return leg.accelerator, distributed_tile_multiplier(leg, "eigh"), tool, col\n',
        ),
        (
            "src/common/report_blocks.py",
            'msg = "Supports both NCCL and RCCL collectives"\n'
            'mon = "Uses nvidia-smi or rocm-smi depending on PlatformLeg"\n',
        ),
        (
            "src/centroid/es_nufft.py",
            'if plat == "CUDA":\n    pass\n',
        ),
        (
            "src/common/gpu_utils.py",
            'cmd = ["nvidia-smi", "--query-gpu=memory.used"]\n',
        ),
    ]
    for rel, code in clean_cases:
        hits = scan_vendor_boundary_source(code, rel)
        assert hits == [], f"GREEN control cried wolf on {rel!r}: {hits}"


def main() -> int:
    tests = (
        test_vendor_boundary_ratchet,
        test_vendor_boundary_scan_can_fail,
        test_vendor_boundary_scan_does_not_cry_wolf,
    )
    for fn in tests:
        fn()
    print(
        f"test_vendor_boundary_lint: PASS ({len(tests)} checks, "
        f"ratchet={dict(_VENDOR_BOUNDARY_RATCHET)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
