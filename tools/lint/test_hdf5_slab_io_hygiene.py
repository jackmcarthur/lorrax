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

#: Exact bidirectional ratchet (actual == budget) for existing small/legacy rank-0 or
#: single-rank ``h5py.File(..., 'w')`` creators. Every unlisted file in ``src/`` and
#: ``services/*/src/`` is held strictly at ZERO; stale entries fail the test.
_LEGACY_H5PY_OPEN_RATCHET: dict[str, int] = {
    "src/bandstructure/htransform.py": 1,
    "src/bse/absorption_common.py": 1,
    "src/bse/bse_io.py": 1,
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

# ===========================================================================
# Wave 28E Rules A, B, C constants & monotonic ratchets
# ===========================================================================

#: Rule A: single-owner allowlist for POSIX pread/pwrite & low-level HDF5 layout/offset ops.
_POSIX_H5_ALLOWED = frozenset({
    "src/file_io/_disk_spill.py",       # canonical QDiskSpill engine owned by file_io
    "src/file_io/_rank_local_scratch.py",  # canonical rank-local scratch primitive + shared POSIX loops
    "src/file_io/_slab_io_contig.py",   # single authoritative async contiguous engine owned by SlabIO
    "src/file_io/_slab_io_rank.py",     # StreamedBank rank-local O_DIRECT tier owned by SlabIO
    "src/file_io/qe2wfn.py",            # sanctioned O_DIRECT WFN converter
})
_PRIVATE_SLAB_IO_ALLOWED_PREFIX = "src/file_io/"
_BANNED_POSIX_FUNCS = frozenset({"pread", "pwrite", "preadv", "pwritev"})
_BANNED_H5_LOWLEVEL = frozenset({"get_offset", "set_alloc_time"})
_BANNED_H5_ATTRS = frozenset({"ALLOC_TIME_EARLY", "H5P_ALLOC_TIME_EARLY"})

#: Exact bidirectional legacy ratchet (actual == budget) for Rule A (private _slab_io_ffi imports).
_RULE_A_POSIX_PRIVATE_RATCHET: dict[str, int] = {
    "services/wfn_loader/src/wfn_loader/loader.py": 2,
    "services/zeta_loader/src/zeta_loader/loader.py": 1,
    "src/ffi/io.py": 1,
}

#: Rule B: single-threaded NumPy full-array scan/alloc ops banned in QHostSpill/HostSpill functions.
_SINGLE_THREAD_NP_BOMB_OPS = frozenset({
    "max", "min", "abs", "sum", "isfinite", "isnan", "isinf",
    "any", "all", "conj", "conjugate", "where", "flatnonzero",
    "copy", "concatenate", "stack", "argmax", "argmin", "sort", "argsort",
})
#: Chunked/threaded helpers explicitly allowed to operate on <=32 MiB host-spill strips.
_HOST_SPILL_SCAN_ALLOWLIST = frozenset({
    ("src/common/host_spill.py", "_parallel_copy_2d"),
    ("src/gw/minimax_screening.py", "_map_host_chunks"),
    ("src/gw/minimax_screening.py", "_inplace_b_odd_cpu_host"),
})
#: Exact empirical legacy ceiling for Rule B (HostSpill/QHostSpill single-thread NumPy ops).
_RULE_B_HOST_SPILL_NP_RATCHET: dict[str, int] = {}

#: Rule C: HDF5 provenance/restart readers audited for silent OSError/KeyError -> return None drops.
_RULE_C_HDF5_READER_FILES = frozenset({
    "src/file_io/restart_bundle.py",
    "src/gw/gw_init.py",
    "src/gw/gw_output.py",
    "src/gw/downfold_run.py",
    "src/bse/bse_loading.py",
    "src/gw/lr_channels.py",
})
#: Strictly zero across repo for Rule C (zero silent OSError/KeyError -> return None in HDF5 readers).
_RULE_C_SILENT_EXCEPT_RATCHET: dict[str, int] = {}

#: Rule D: tiny test/ODR helpers exempt from ``SlabIO(..., mode="w", expected_bytes=...)``.
_SLAB_IO_WRITE_STRIPING_ALLOWLIST = frozenset({
    "src/ffi/cpp/gate_one_odr.py",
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


def scan_bespoke_posix_and_private_slab_io(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule A: return ``[(lineno, detail)]`` for raw POSIX offset I/O, low-level H5 layout, or private ``_slab_io_*``."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in _BANNED_POSIX_FUNCS
                and relpath not in _POSIX_H5_ALLOWED):
            hits.append((node.lineno, f"raw .{node.func.attr}() outside SlabIO"))
        if (isinstance(node, ast.Attribute)
                and (node.attr in _BANNED_H5_LOWLEVEL or node.attr in _BANNED_H5_ATTRS)
                and relpath not in _POSIX_H5_ALLOWED):
            hits.append((node.lineno, f"low-level HDF5 .{node.attr} outside SlabIO"))
        if (isinstance(node, ast.ImportFrom) and node.module and "_slab_io_" in node.module
                and not relpath.startswith(_PRIVATE_SLAB_IO_ALLOWED_PREFIX)):
            hits.append((node.lineno, f"private import from {node.module}"))
    hits.sort(key=lambda item: item[0])
    return hits


def _own_fn_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    """All AST nodes in ``fn.body`` without descending into nested defs/classes."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def scan_single_threaded_numpy_on_host_spills(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule B: return ``[(lineno, fn_name, detail)]`` for unchunked 1-core NumPy ops in spill functions."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str, str]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if (relpath, fn.name) in _HOST_SPILL_SCAN_ALLOWLIST:
            continue
        nodes = _own_fn_nodes(fn)
        has_q_shards = any(isinstance(n, ast.Attribute) and n.attr == "q_shards" for n in nodes)
        has_host_shards = (
            any(isinstance(n, ast.Attribute) and n.attr == "shards" for n in nodes)
            and any(
                (isinstance(n, ast.Name) and "Spill" in n.id)
                or (isinstance(n, ast.arg) and "spill" in n.arg.lower())
                for n in list(ast.walk(fn.args)) + nodes
            )
        )
        if not (has_q_shards or has_host_shards):
            continue
        for n in nodes:
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if (isinstance(n.func.value, ast.Name) and n.func.value.id in ("np", "numpy")
                        and n.func.attr in _SINGLE_THREAD_NP_BOMB_OPS):
                    hits.append((n.lineno, fn.name, f"np.{n.func.attr}() in host-spill function"))
                elif (isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "linalg"
                        and n.func.attr == "norm"):
                    hits.append((n.lineno, fn.name, "np.linalg.norm() in host-spill function"))
            if (isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Attribute) and t.attr in ("real", "imag") for t in n.targets)):
                hits.append((n.lineno, fn.name, "strided .real/.imag host assignment"))
    hits.sort(key=lambda item: item[0])
    return hits


def scan_bare_oserror_return_none_hdf5(
    source: str, relpath: str,
) -> list[tuple[int, str]]:
    """Rule C: return ``[(lineno, detail)]`` for bare ``except (...OSError...): return None`` handlers."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is not None:
            t_src = ast.unparse(node.type)
            if "OSError" not in t_src:
                continue
            if (len(node.body) == 1
                    and isinstance(node.body[0], ast.Return)
                    and isinstance(node.body[0].value, ast.Constant)
                    and node.body[0].value.value is None):
                hits.append((node.lineno, f"except {t_src}: return None"))
    hits.sort(key=lambda item: item[0])
    return hits


def _is_zero_or_none_literal(node: ast.AST) -> bool:
    """True when ``node`` is an unconditional literal ``None``, ``False``, or numeric ``<= 0``."""
    if isinstance(node, ast.Constant):
        val = node.value
        if val is None or val is False:
            return True
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return val <= 0
        return False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = node.operand
        if (isinstance(operand, ast.Constant)
                and isinstance(operand.value, (int, float))
                and not isinstance(operand.value, bool)):
            signed = -operand.value if isinstance(node.op, ast.USub) else operand.value
            return signed <= 0
    return False


def scan_slab_io_write_expected_bytes(
    source: str, relpath: str,
) -> list[tuple[int, str, str]]:
    """Rule D: return ``[(lineno, fn_chain, detail)]`` for ``SlabIO(..., mode='w')`` or ``open_contig_writer(..., mode='w')`` lacking positive ``expected_bytes=``."""
    tree = ast.parse(source, filename=relpath)
    lines = source.splitlines()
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
            cname = _call_func_name(node)
            if cname in ("SlabIO", "open_contig_writer"):
                label = "SlabIO" if cname == "SlabIO" else "SlabIO.open_contig_writer"
                has_kw_unpack = any(kw.arg is None for kw in node.keywords)
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                mode_node = kw_map.get("mode")
                is_write_lit = isinstance(mode_node, ast.Constant) and mode_node.value == "w"
                is_read_or_append = (
                    isinstance(mode_node, ast.Constant) and mode_node.value in ("r", "a")
                )
                chain = ">".join(self.fn_stack) or "<module>"
                snippet = lines[node.lineno - 1].strip()
                if is_write_lit:
                    if "expected_bytes" not in kw_map and not has_kw_unpack:
                        hits.append((
                            node.lineno,
                            chain,
                            f"{label}(..., mode='w') missing expected_bytes= ({snippet})",
                        ))
                    elif "expected_bytes" in kw_map and _is_zero_or_none_literal(kw_map["expected_bytes"]):
                        val_src = ast.unparse(kw_map["expected_bytes"])
                        hits.append((
                            node.lineno,
                            chain,
                            f"{label}(..., mode='w', expected_bytes={val_src}) passes literal None/<=0 ({snippet})",
                        ))
                elif mode_node is not None and not is_read_or_append:
                    if "expected_bytes" in kw_map and _is_zero_or_none_literal(kw_map["expected_bytes"]):
                        val_src = ast.unparse(kw_map["expected_bytes"])
                        mode_src = ast.unparse(mode_node)
                        hits.append((
                            node.lineno,
                            chain,
                            f"{label}(..., mode={mode_src}, expected_bytes={val_src}) passes literal None/<=0 unconditionally ({snippet})",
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
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in SANCTIONED_H5PY_OWNERS or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "h5py" not in text:
            continue
        hits = scan_raw_h5py_file_opens(text, rel)
        if hits:
            actual_counts[rel] = len(hits)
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

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_LEGACY_H5PY_OPEN_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE hdf5-slabio-hygiene (raw h5py.File exact ratchet): stale "
        "_LEGACY_H5PY_OPEN_RATCHET entries have slack [" + " | ".join(stale) + "]; "
        "shrink or delete entries to lock in."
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


def test_no_bespoke_posix_or_private_slab_io_outside_file_io():
    """Rule A: ban raw os.pread/pwrite, H5Dget_offset/ALLOC_TIME_EARLY, and private _slab_io_* outside SlabIO."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        hits = scan_bespoke_posix_and_private_slab_io(path.read_text(encoding="utf-8"), rel)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _RULE_A_POSIX_PRIVATE_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE hdf5-slabio-hygiene (Rule A bespoke POSIX/private _slab_io_): got raw POSIX offset "
        "I/O, low-level HDF5 layout/offset access, or private _slab_io_* import outside SlabIO ["
        + " | ".join(violations)
        + "]; want public file_io.slab_io.SlabIO (open_prefetch / create_dataset(early_alloc=True) "
        "/ write_slab(async_contig=True)); why bypassing SlabIO breaks same-file synchronization, "
        "Lustre prestriping, and error agreement; fix route through SlabIO."
    )

    stale = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_RULE_A_POSIX_PRIVATE_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not stale, (
        "GATE hdf5-slabio-hygiene (Rule A exact ratchet): stale _RULE_A_POSIX_PRIVATE_RATCHET "
        "entries have slack [" + " | ".join(stale) + "]; shrink or delete entries to lock in."
    )


def test_no_single_threaded_numpy_scans_on_host_spills():
    """Rule B: ban unchunked single-threaded np.<scan/alloc> or .real/.imag= inside QHostSpill/HostSpill functions."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "q_shards" not in text and "shards" not in text:
            continue
        hits = scan_single_threaded_numpy_on_host_spills(text, rel)
        budget = _RULE_B_HOST_SPILL_NP_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln} ({fn}): {msg}" for ln, fn, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE hdf5-slabio-hygiene (Rule B single-threaded host-spill NumPy): got unchunked "
        "single-threaded NumPy scan/alloc or strided .real/.imag assignment in QHostSpill/HostSpill "
        "function [" + " | ".join(violations) + "]; want GPU reduction before D2H or chunked "
        "threaded helper (_parallel_copy_2d / _map_host_chunks); why 1-core host scans over 37-94 GB "
        "spills stall GPUs for 15-270 s; fix compute on GPU or use a threaded chunk helper."
    )


def test_no_bare_oserror_return_none_on_hdf5_readers():
    """Rule C: ban bare ``except (OSError, KeyError): return None`` on HDF5 provenance/restart readers."""
    violations: list[str] = []
    for rel in sorted(_RULE_C_HDF5_READER_FILES):
        path = ROOT / rel
        if not path.is_file():
            continue
        hits = scan_bare_oserror_return_none_hdf5(path.read_text(encoding="utf-8"), rel)
        budget = _RULE_C_SILENT_EXCEPT_RATCHET.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} site(s), budget {budget}): {detail}")

    assert not violations, (
        "GATE hdf5-slabio-hygiene (Rule C silent HDF5 OSError drop): got bare "
        "`except (...OSError...): return None` in HDF5 provenance/restart reader ["
        + " | ".join(violations)
        + "]; want explicit absence check (`if group not in f: return None`) and propagating "
        "OSError / raising ValueError on corrupt metadata; why silent OSError drops misclassify "
        "downfolded or truncated bundles on transient Lustre errors; fix check group presence "
        "explicitly and let OSError propagate."
    )


def test_slab_io_write_passes_expected_bytes():
    """Rule D: every ``SlabIO(..., mode='w')`` / ``open_contig_writer(..., mode='w')`` passes positive ``expected_bytes=``."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel in _SLAB_IO_WRITE_STRIPING_ALLOWLIST or "/bench/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "SlabIO" not in text and "open_contig_writer" not in text:
            continue
        hits = scan_slab_io_write_expected_bytes(text, rel)
        if hits:
            detail = "; ".join(f"L{ln} ({ch}): {msg}" for ln, ch, msg in hits)
            violations.append(f"{rel}: {detail}")

    assert not violations, (
        "GATE hdf5-slabio-hygiene (Rule D SlabIO write expected_bytes): got SlabIO/open_contig_writer(..., mode='w') "
        "missing expected_bytes= or passing literal None/<=0 ["
        + " | ".join(violations)
        + "]; want explicit positive expected_bytes=<estimated_file_bytes> so Lustre "
        "size_aware_stripe_policy stripes multi-GB artifacts across OSTs instead of landing on "
        "1-stripe defaults; fix compute expected_bytes from logical dataset extents and pass it to SlabIO."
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


def test_control_rule_a_posix_and_private_slab_io():
    bad = (
        "import os\n"
        "from file_io._slab_io_ffi import _FfiBackend\n"
        "def bad_io(fd, ds, plist):\n"
        "    os.pread(fd, 64, 0)\n"
        "    os.pwrite(fd, b'x', 0)\n"
        "    off = ds.id.get_offset()\n"
        "    plist.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)\n"
        "    return off\n"
    )
    hits = scan_bespoke_posix_and_private_slab_io(bad, "src/gw/example.py")
    assert [ln for ln, _ in hits] == [2, 4, 5, 6, 7, 7], hits
    allowed_hits = scan_bespoke_posix_and_private_slab_io(bad, "src/file_io/_slab_io_contig.py")
    assert allowed_hits == [], allowed_hits


def test_control_rule_b_host_spill_numpy_scans():
    bad = (
        "import numpy as np\n"
        "def bad_scan(v_host):\n"
        "    for dev, buf in v_host.q_shards[0].items():\n"
        "        m = np.max(np.abs(buf))\n"
        "        buf.imag = 0.0\n"
        "        nrm = np.linalg.norm(buf)\n"
        "    return m, nrm\n"
        "def good_plain_fn(arr):\n"
        "    return np.max(np.abs(arr))\n"
    )
    hits = scan_single_threaded_numpy_on_host_spills(bad, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [4, 4, 5, 6], hits


def test_control_rule_c_bare_oserror_return_none():
    sample = (
        "def bad_reader(f):\n"
        "    try:\n"
        "        return f['meta'][()]\n"
        "    except (OSError, KeyError):\n"
        "        return None\n"
        "def good_reader(f):\n"
        "    if 'meta' not in f:\n"
        "        return None\n"
        "    return f['meta'][()]\n"
    )
    hits = scan_bare_oserror_return_none_hdf5(sample, "src/file_io/restart_bundle.py")
    assert [ln for ln, _ in hits] == [4], hits


def test_control_rule_d_slab_io_write_expected_bytes():
    sample = (
        "def bad_writes(p, m, specs, mode_var):\n"
        "    with SlabIO(p, mode='w', mesh=m) as io:\n"
        "        pass\n"
        "    with SlabIO(p, mode='w', mesh=m, expected_bytes=None) as io:\n"
        "        pass\n"
        "    with SlabIO(p, mode='w', mesh=m, expected_bytes=0) as io:\n"
        "        pass\n"
        "    with SlabIO(p, mode='w', mesh=m, expected_bytes=-1) as io:\n"
        "        pass\n"
        "    with SlabIO(p, mode=mode_var, mesh=m, expected_bytes=None) as io:\n"
        "        pass\n"
        "    with SlabIO.open_contig_writer(p, specs, mode='w', mesh=m) as cw:\n"
        "        pass\n"
        "    with SlabIO.open_contig_writer(p, specs, mode='w', mesh=m, expected_bytes=0) as cw:\n"
        "        pass\n"
        "def good_writes(p, m, specs, est_bytes, mode_var):\n"
        "    with SlabIO(p, mode='w', mesh=m, expected_bytes=est_bytes) as io:\n"
        "        pass\n"
        "    with SlabIO(p, mode='w', mesh=m, expected_bytes=4096) as io:\n"
        "        pass\n"
        "    with SlabIO(p, mode=mode_var, mesh=m, expected_bytes=est_bytes if mode_var == 'w' else None) as io:\n"
        "        pass\n"
        "    with SlabIO.open_contig_writer(p, specs, mode='w', mesh=m, expected_bytes=est_bytes) as cw:\n"
        "        pass\n"
        "    with SlabIO.open_contig_writer(p, specs, mode='a', mesh=m) as cw:\n"
        "        pass\n"
        "    with SlabIO(p, mode='a', mesh=m) as io:\n"
        "        pass\n"
        "    with SlabIO(p, mode='r', mesh=m) as io:\n"
        "        pass\n"
    )
    hits = scan_slab_io_write_expected_bytes(sample, "src/gw/example.py")
    assert [ln for ln, _, _ in hits] == [2, 4, 6, 8, 10, 12, 14], hits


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
