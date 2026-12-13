"""AST lint gate (Wave 27F Phase A): HDF5 & SlabIO single-owner hygiene.

Pure-stdlib login-node AST gate (no JAX, no numpy, no ``src`` imports) runnable
with plain ``python3 tools/lint/test_hdf5_slab_io_hygiene.py``, under
``pytest tools/lint/``, and automatically discovered by ``tools/release_check.sh``.

Enforces three structural invariants across ``src/`` and ``services/*/src/``:

1. **No attribute access on ``probe_availability()`` / ``probe_read_availability()``**:
   both functions return plain tuples (``(ok, stage, reason)`` / ``(ok, reason)``);
   writing ``probe_availability().ok`` crashes unconditionally with
   ``AttributeError`` on every non-emulated GPU run (the ``bse_io.py:415`` bug).
2. **No new raw ``h5py.File(...)`` opens outside sanctioned owners**:
   distributed tensor I/O must go through :class:`file_io.slab_io.SlabIO` and
   settled metadata opens through :func:`file_io.commit_state.open_h5_settled`.
   Only sanctioned IO/transport owners and audited legacy single-rank/metadata
   ratchet sites are permitted; every other module is held strictly at ZERO.
3. **No monolithic ``[:]`` / ``[()]`` / ``[...]`` reads of known huge datasets**:
   reading multi-GB distributed tensors (``eigenvectors``, ``V_qmunu``,
   ``W0_qmunu``, ``zeta_q``, ``zeta_q_G``, ``psi_parent_y``, ``wfns/coeffs``,
   ``wavefunctions``, ``dipole_cart``, ``Omega_p``, ``B_p``, ``U_mnk``, ...)
   monolithically triggers multi-GB/rank host OOM (the ``absorption_common.py``
   21 GB/rank eigenvector bomb).
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Sanctioned transport / metadata / exporter owners permitted to invoke raw ``h5py.File``.
SANCTIONED_H5PY_OWNERS = frozenset({
    "services/symmetry_maps/src/symmetry_maps/qirr_store.py",
    "services/zeta_loader/src/zeta_loader/format.py",
    "src/file_io/bgw_bsemat.py",
    "src/file_io/bgw_epsmat.py",
    "src/file_io/commit_state.py",
    "src/file_io/qe2wfn.py",
    "src/file_io/sigma_checkpoint.py",
    "src/file_io/sigma_output.py",
    "src/file_io/static_gauge_head.py",
    "src/file_io/wfn_writer.py",
})

#: Monotonic ratchet for existing small/legacy rank-0 or single-rank ``h5py.File(..., 'w')``
#: creators. Counts may only shrink toward 0 as callers consolidate onto ``SlabIO`` /
#: atomic small-file helpers. Every unlisted file in ``src/`` and ``services/*/src/``
#: is held strictly at ZERO.
_LEGACY_H5PY_OPEN_RATCHET: dict[str, int] = {
    "src/bandstructure/htransform.py": 1,
    "src/bse/absorption_common.py": 1,
    "src/bse/bse_io.py": 1,
    "src/bse/bse_w_exact.py": 1,
    "src/bse/dump_window_dipoles.py": 1,
    "src/file_io/qp_wfn.py": 1,
    "src/gw/downfold_run.py": 1,
    "src/gw/ppm_pipeline.py": 1,
    "src/psp/run_sternheimer.py": 1,
    "src/tdagw/kernel_export.py": 1,
    "src/tdagw/tdgw_io.py": 1,
}

#: Known huge / distributed HDF5 dataset names (exact path or leaf name) that
#: must NEVER be read monolithically via ``ds[:]``, ``ds[()]``, or ``ds[...]``.
HUGE_DATASET_NAMES = frozenset({
    "eigenvectors",
    "eigenvectors_left",
    "eigenvectors_deexcitation",
    "eigenvectors_deexcitation_left",
    "exciton_data/eigenvectors",
    "V_qmunu",
    "W0_qmunu",
    "S_qmunu",
    "V0_noG0_munu",
    "psi_parent_y",
    "zeta_q_G",
    "zeta_q",
    "dipole_cart",
    "Omega_p",
    "B_p",
    "B_odd_p",
    "wfns/coeffs",
    "wavefunctions",
    "U_mnk",
})

#: Modules exempt from the monolithic-read check (emulated-CPU serial transport).
_MONOLITHIC_READ_ALLOWLIST = frozenset({
    "src/file_io/_slab_io_serial.py",
})

_PROBE_FUNCTIONS = frozenset({
    "probe_availability",
    "probe_read_availability",
})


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


def _call_func_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def scan_probe_availability_attr_access(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, fn_chain, detail)]`` for attribute access on ``probe_*availability()``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.probe_vars: list[dict[str, str]] = [{}]

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.probe_vars.append({})
            self.generic_visit(node)
            self.probe_vars.pop()
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Assign(self, node: ast.Assign) -> None:
            if isinstance(node.value, ast.Call):
                cname = _call_func_name(node.value)
                if cname in _PROBE_FUNCTIONS:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            self.probe_vars[-1][tgt.id] = cname
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            chain = ">".join(self.fn_stack) or "<module>"
            if isinstance(node.value, ast.Call):
                cname = _call_func_name(node.value)
                if cname in _PROBE_FUNCTIONS:
                    hits.append((
                        node.lineno,
                        chain,
                        f"{cname}().{node.attr} ({lines[node.lineno - 1].strip()})",
                    ))
            elif isinstance(node.value, ast.Name):
                cname = self.probe_vars[-1].get(node.value.id)
                if cname is not None:
                    hits.append((
                        node.lineno,
                        chain,
                        f"{node.value.id}.{node.attr} from {cname}() "
                        f"({lines[node.lineno - 1].strip()})",
                    ))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


def scan_raw_h5py_file_opens(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, fn_chain, snippet)]`` for direct ``h5py.File(...)`` calls."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    modules: set[str] = {"h5py", "h5"}
    file_syms: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "h5py":
                    modules.add(alias.asname or "h5py")
        elif isinstance(node, ast.ImportFrom) and node.module == "h5py":
            for alias in node.names:
                if alias.name == "File":
                    file_syms.add(alias.asname or "File")

    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Call(self, node: ast.Call) -> None:
            fn = node.func
            is_open = (
                (isinstance(fn, ast.Attribute) and fn.attr == "File"
                 and isinstance(fn.value, ast.Name) and fn.value.id in modules)
                or (isinstance(fn, ast.Name) and fn.id in file_syms)
            )
            if is_open:
                chain = ">".join(self.fn_stack) or "<module>"
                hits.append((node.lineno, chain, lines[node.lineno - 1].strip()))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


_MONOLITHIC_ARRAY_FUNCS = frozenset({
    "asarray",
    "array",
    "ascontiguousarray",
    "asanyarray",
})


def _is_unbounded_slice_or_ellipsis(node: ast.AST) -> bool:
    if isinstance(node, ast.Slice):
        return node.lower is None and node.upper is None and node.step is None
    if isinstance(node, ast.Constant) and node.value is Ellipsis:
        return True
    return False


def _is_full_slice(node: ast.AST) -> bool:
    """True for monolithic ``[:]``, ``[()]``, ``[...]``, or multi-axis ``[:, :, :]`` / ``[:, ...]``."""
    if _is_unbounded_slice_or_ellipsis(node):
        return True
    if isinstance(node, ast.Tuple):
        return len(node.elts) == 0 or all(_is_unbounded_slice_or_ellipsis(e) for e in node.elts)
    return False


def _is_huge_dataset_key(key: str) -> bool:
    leaf = key.rsplit("/", 1)[-1]
    return key in HUGE_DATASET_NAMES or leaf in HUGE_DATASET_NAMES


def _is_dict_annotation(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Name):
        return ann.id in ("dict", "Dict", "Mapping", "MutableMapping")
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        tok = ann.value.strip().split("[", 1)[0].rsplit(".", 1)[-1]
        return tok in ("dict", "Dict", "Mapping", "MutableMapping")
    if isinstance(ann, ast.Subscript):
        return _is_dict_annotation(ann.value)
    if isinstance(ann, ast.Attribute):
        return ann.attr in ("dict", "Dict", "Mapping", "MutableMapping")
    return False


def _collect_known_dict_vars(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Identify local/parameter variables statically known to be in-memory Python dicts."""
    known: set[str] = set()
    args = fn_node.args
    for arg in args.posonlyargs + args.args + args.kwonlyargs:
        if _is_dict_annotation(arg.annotation):
            known.add(arg.arg)

    def _walk_body(stmts: list[ast.stmt]) -> None:
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
                if _is_dict_annotation(s.annotation) or isinstance(s.value, ast.Dict):
                    known.add(s.target.id)
            elif isinstance(s, ast.Assign):
                if isinstance(s.value, ast.Dict) or (
                    isinstance(s.value, ast.Call) and _call_func_name(s.value) == "dict"
                ):
                    for tgt in s.targets:
                        if isinstance(tgt, ast.Name):
                            known.add(tgt.id)
            for sub in ast.walk(s):
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name) and sub.func.id == "dict"
                        and len(sub.args) == 1 and isinstance(sub.args[0], ast.Name)):
                    known.add(sub.args[0].id)

    _walk_body(fn_node.body)
    return known


def scan_monolithic_huge_dataset_reads(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, fn_chain, detail)]`` for monolithic reads of known huge datasets."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
    hits: list[tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.ds_vars: list[dict[str, str]] = [{}]
            self.dict_vars: list[set[str]] = [set()]

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.ds_vars.append({})
            self.dict_vars.append(_collect_known_dict_vars(node))
            self.generic_visit(node)
            self.dict_vars.pop()
            self.ds_vars.pop()
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def _huge_dataset_key(self, expr: ast.AST) -> str | None:
            if (isinstance(expr, ast.Subscript)
                    and isinstance(expr.slice, ast.Constant)
                    and isinstance(expr.slice.value, str)
                    and _is_huge_dataset_key(expr.slice.value)):
                if isinstance(expr.value, ast.Name) and expr.value.id in self.dict_vars[-1]:
                    return None
                return expr.slice.value
            if isinstance(expr, ast.Name) and expr.id in self.ds_vars[-1]:
                return self.ds_vars[-1][expr.id]
            return None

        def visit_Assign(self, node: ast.Assign) -> None:
            key = self._huge_dataset_key(node.value) if isinstance(node.value, ast.Subscript) else None
            if key is not None:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        self.ds_vars[-1][tgt.id] = key
            else:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        self.ds_vars[-1].pop(tgt.id, None)
            self.generic_visit(node)

        def visit_Subscript(self, node: ast.Subscript) -> None:
            if isinstance(node.ctx, ast.Load) and _is_full_slice(node.slice):
                key = self._huge_dataset_key(node.value)
                if key is not None:
                    chain = ">".join(self.fn_stack) or "<module>"
                    hits.append((
                        node.lineno,
                        chain,
                        f"dataset {key!r} ({lines[node.lineno - 1].strip()})",
                    ))
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            cname = _call_func_name(node)
            if cname in _MONOLITHIC_ARRAY_FUNCS and node.args:
                key = self._huge_dataset_key(node.args[0])
                if key is not None:
                    chain = ">".join(self.fn_stack) or "<module>"
                    hits.append((
                        node.lineno,
                        chain,
                        f"dataset {key!r} via {cname}() ({lines[node.lineno - 1].strip()})",
                    ))
            self.generic_visit(node)

    _Visitor().visit(tree)
    hits.sort(key=lambda item: item[0])
    return hits


# ===========================================================================
# Repository-wide AST hygiene tests
# ===========================================================================


def test_no_probe_availability_attribute_access():
    """Zero ``probe_availability().<attr>`` / ``probe_read_availability().<attr>`` bugs."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "probe_availability" not in text and "probe_read_availability" not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        hits = scan_probe_availability_attr_access(text, rel)
        if hits:
            detail = "; ".join(f"L{ln} ({ch}): {msg}" for ln, ch, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE hdf5-slabio-hygiene (probe_availability): got attribute access on "
        "tuple-returning probe_availability()/probe_read_availability() ["
        + " | ".join(violations)
        + "]; want tuple unpacking or [0] indexing (probe_availability()[0]); "
        "why probe_availability() returns (ok, stage, reason), so .ok raises "
        "AttributeError unconditionally on multi-GPU runs."
    )


def test_no_new_raw_h5py_file_opens():
    """Zero new raw ``h5py.File(...)`` opens outside sanctioned owners and monotonic ratchet."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in SANCTIONED_H5PY_OWNERS or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "h5py" not in text:
            continue
        hits = scan_raw_h5py_file_opens(text, rel)
        budget = _LEGACY_H5PY_OPEN_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({ch}): {s}" for ln, ch, s in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE hdf5-slabio-hygiene (raw h5py.File): got new raw h5py.File(...) opens "
        "outside sanctioned owners [" + " | ".join(violations) + "]; "
        "want SlabIO for distributed/large tensors and commit_state.open_h5_settled "
        "(wrapped in rank0_read_payload on multi-rank reads) for metadata; "
        "why raw h5py.File opens bypass Lustre prestriping, commit-state checks, "
        "settled-open retries, and cause all-rank MDS storms."
    )


def test_no_monolithic_reads_of_huge_datasets():
    """Zero monolithic ``[:]`` / ``[()]`` / ``[...]`` reads on known huge HDF5 datasets."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _MONOLITHIC_READ_ALLOWLIST or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        hits = scan_monolithic_huge_dataset_reads(text, rel)
        if hits:
            detail = "; ".join(f"L{ln} ({ch}): {msg}" for ln, ch, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE hdf5-slabio-hygiene (monolithic read): got full-slice [:] / [()] / [...] "
        "reads of huge distributed datasets [" + " | ".join(violations) + "]; "
        "want SlabIO or adaptive_chunk_bytes()-bounded chunked reads (<= 256 MiB/chunk, "
        "descending to inner axes if a single object exceeds 512 MiB); "
        "why monolithic reads blow past host RAM on supercell / fine-grid runs."
    )


# ===========================================================================
# Negative & positive control self-tests (prove every rule actually fires)
# ===========================================================================


def test_control_probe_availability_scanner():
    sample = (
        "def bad_direct():\n"
        "    return probe_availability().ok\n"
        "def bad_bound():\n"
        "    res = probe_read_availability()\n"
        "    return res.ok\n"
        "def good_indexed():\n"
        "    ok, stage, reason = probe_availability()\n"
        "    return ok and probe_availability()[0] and probe_read_availability()[0]\n"
    )
    hits = scan_probe_availability_attr_access(sample, "src/bse/bse_io.py")
    assert [ln for ln, _, _ in hits] == [2, 5], hits


def test_control_raw_h5py_file_scanner():
    sample = (
        "import h5py as hp\n"
        "from h5py import File as H5F\n"
        "def bad_opens(p):\n"
        "    with hp.File(p, 'w') as f1:\n"
        "        pass\n"
        "    with H5F(p, 'r') as f2:\n"
        "        pass\n"
        "def good_opens(p, mesh):\n"
        "    with open_h5_settled(p, 'r') as f3:\n"
        "        pass\n"
        "    with SlabIO(p, mode='w', mesh=mesh) as io:\n"
        "        pass\n"
    )
    hits = scan_raw_h5py_file_opens(sample, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [4, 6], hits


def test_control_monolithic_huge_dataset_read_scanner():
    sample = (
        "import numpy as np\n"
        "def bad_reads(f):\n"
        "    a = f['exciton_data/eigenvectors'][:]\n"
        "    b = f['V_qmunu'][()]\n"
        "    c = f['W0_qmunu'][...]\n"
        "    ds = f['zeta_q']\n"
        "    d = ds[:]\n"
        "    w = f['wavefunctions']\n"
        "    e = w[()]\n"
        "    g = f['V_qmunu'][:, :, :]\n"
        "    h = ds[:, ...]\n"
        "    m = np.asarray(f['W0_qmunu'])\n"
        "    n = np.array(ds)\n"
        "    p = np.ascontiguousarray(w)\n"
        "    return a, b, c, d, e, g, h, m, n, p\n"
        "def good_reads(f, s0, s1, payload: dict, fitted):\n"
        "    ev = f['exciton_data/eigenvalues'][:]\n"
        "    ds = f['exciton_data/eigenvectors']\n"
        "    chunk = ds[0, s0:s1, :, :, :, 0, :]\n"
        "    arr = np.asarray(ds[0, s0:s1, :, :, :, 0, :])\n"
        "    u = np.asarray(payload['U_mnk'])\n"
        "    om = np.asarray(fitted['Omega_p'])\n"
        "    out = dict(fitted)\n"
        "    ds[:] = chunk\n"
        "    return ev, chunk, arr, u, om, out\n"
    )
    hits = scan_monolithic_huge_dataset_reads(sample, "src/bse/absorption_common.py")
    assert [ln for ln, _, _ in hits] == [3, 4, 5, 7, 9, 10, 11, 12, 13, 14], hits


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
