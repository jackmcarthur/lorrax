"""Permanent AST lint gate (Wave 29 Round-2B): Wavefunction Sphere-FFT Centralization Seal.

Pure-stdlib login-node AST gate (zero JAX, zero numpy, zero ``src`` imports) runnable
standalone (``python3 tools/lint/test_wfn_fft_centralization_lint.py``), under ``pytest``,
and auto-discovered by ``tools/release_check.sh``.

Enforces three structural invariants across ``src/`` and ``services/*/src/``:

1. **Rule 1 — No raw 3D FFT or direct ``LocalFourierPlan`` outside sanctioned owners**:
   Forbids ``{jnp,jax.numpy,np,numpy,scipy}.fft.{fftn,ifftn,rfftn,irfftn}`` and direct
   ``LocalFourierPlan(...)`` instantiation outside the four sanctioned owners
   (``common/fft_helpers.py``, ``common/fourier_plan.py``, ``common/sphere_fft.py``,
   ``ffi/fft.py``; cylinder-plane ``in_gather=`` calls in ``isdf/zeta_mubatch.py`` are
   permitted).  All wavefunction sphere<->box transforms must route through
   :class:`common.sphere_fft.SphereBoxPlan`.
2. **Rule 2 — No complex ``.at[...].add`` / ``.at[...].set`` G-to-box scatter**:
   Scattering complex wavefunction coefficients directly with ``.at[...].add`` was
   measured 14,600x slower on XLA/GPU than zero-sentinel gather.  All sphere-to-box
   scatters must use :meth:`SphereBoxPlan.scatter_to_compact` /
   :meth:`SphereBoxPlan.scatter_gvecs` (zero-sentinel gather).
3. **Rule 3 — No rogue direct-DFT phase GEMMs ``exp(2j*pi*(k+G).r_mu)`` on G-spheres**:
   Forbids materializing ``O(n_G * n_mu)`` direct-DFT phase matrices on wavefunction
   G-spheres; point evaluations must route through :meth:`SphereBoxPlan.to_points`
   (pruned 3D IFFT + gather on-grid, Barnett ES Type-2 NUFFT off-grid).

All legacy ratchets below are **exact monotonic ratchets**: going above fails, and
shrinking below fails until the ratchet entry is lowered to lock in the win.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Sanctioned owners of low-level FFT / LocalFourierPlan primitives (exempt from Rule 1).
_SANCTIONED_FFT_OWNERS = frozenset({
    "src/common/fft_helpers.py",
    "src/common/fourier_plan.py",
    "src/common/sphere_fft.py",
    "src/ffi/fft.py",
})

#: Raw FFT function names banned outside sanctioned owners.
_RAW_FFT_NAMES = frozenset({"fftn", "ifftn", "rfftn", "irfftn"})

#: FFT module prefixes recognized for Rule 1 raw FFT calls.
_FFT_MODULE_PREFIXES = (
    "jax.numpy.fft",
    "numpy.fft",
    "scipy.fft",
    "scipy.fftpack",
)
_ARRAY_ROOT_MODULES = frozenset({"jax.numpy", "numpy", "scipy"})

#: Exact monotonic ratchet for Rule 1 (raw 3D FFT / direct LocalFourierPlan).
_RULE1_LEGACY_RATCHET: dict[str, int] = {
    # Hard-excluded / non-wavefunction / diagnostic legacy sites:
    "services/vcoul/src/vcoul/box_fft.py": 1,
    "src/bse/vq_interp.py": 2,
    "src/common/ws_images.py": 2,
    "src/file_io/qe_save_reader.py": 2,
    "src/isdf/zeta_mubatch.py": 1,       # 2D adjoint plane FFT (in_gather= call is exempted)
    "src/psp/run_sternheimer.py": 4,
    # Temporary entries — burn to 0 after Wave 29 Lane 4 merges:
    "src/centroid/es_nufft.py": 1,
    "src/centroid/refine_objective.py": 1,
    "src/centroid/refine_probes.py": 6,
    "src/common/psi_G_store.py": 1,      # Wave 29G Lane 3 direct LocalFourierPlan -> H5 migrates to SphereBoxPlan
}

#: Exact monotonic ratchet for Rule 2 (complex .at[...].add/.set G-to-box scatter).
_RULE2_LEGACY_RATCHET: dict[str, int] = {
    # Hard-excluded driver (outside Round-2B scope):
    "src/psp/run_sternheimer.py": 2,
    # Temporary entries — burn to 0 after Wave 29 Lane 4 merges:
    "src/centroid/es_nufft.py": 2,
    "src/centroid/refine_objective.py": 2,
    "src/centroid/refine_probes.py": 5,
}

#: Exact monotonic ratchet for Rule 3 (rogue direct-DFT phase GEMMs on G-spheres).
_RULE3_LEGACY_RATCHET: dict[str, int] = {
    # Temporary entries — burn to 0 after Wave 29H H3/H5 merge:
    "src/centroid/refine_face.py": 3,
    "src/common/psi_G_store.py": 2,
    "src/isdf/zeta_mubatch.py": 2,
}

#: Non-wavefunction-sphere legacy reference retained solely for unit tests.
_RULE3_EXEMPT_FUNCTIONS = frozenset({
    ("src/common/gvec_fft_box.py", "lattice_phase_tile"),
})


def _repo_sources(root: Path = ROOT) -> list[Path]:
    """List tracked + untracked non-ignored Python sources under ``src/`` and ``services/*/src``."""
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
        text=True,
    ).splitlines()
    return [
        root / rel
        for rel in sorted(set(out))
        if rel.endswith(".py")
        and (rel.startswith("src/") or (rel.startswith("services/") and "/src/" in rel))
        and "/bench/" not in rel
        and (root / rel).is_file()
    ]


def _attr_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _attr_chain(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _resolve_import_aliases(tree: ast.AST) -> dict[str, str]:
    """Map local imported aliases to their dotted module/symbol targets."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                local = a.asname or a.name.split(".")[0]
                aliases[local] = a.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for a in node.names:
                local = a.asname or a.name
                aliases[local] = f"{mod}.{a.name}" if mod else a.name
    return aliases


def _resolve_dotted(expr: ast.AST, aliases: dict[str, str]) -> str:
    raw = _attr_chain(expr)
    if not raw:
        return ""
    parts = raw.split(".")
    head = aliases.get(parts[0], parts[0])
    return ".".join([head, *parts[1:]])


# ===========================================================================
# Rule 1 scanner: raw 3D FFT and direct LocalFourierPlan calls
# ===========================================================================

def scan_rogue_fft_and_plan_calls(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, detail)]`` for banned raw FFT or direct ``LocalFourierPlan`` calls."""
    if relpath in _SANCTIONED_FFT_OWNERS:
        return []
    tree = ast.parse(source, filename=relpath)
    aliases = _resolve_import_aliases(tree)
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = _resolve_dotted(node.func, aliases)
        if not target:
            continue
        leaf = target.rsplit(".", 1)[-1]
        if leaf == "LocalFourierPlan":
            # Allow cylinder-plane in_gather= calls in zeta_mubatch.py.
            has_in_gather = any(kw.arg == "in_gather" for kw in node.keywords)
            if relpath == "src/isdf/zeta_mubatch.py" and has_in_gather:
                continue
            hits.append((node.lineno, f"direct {leaf}(...)"))
            continue
        if leaf in _RAW_FFT_NAMES:
            prefix = target.rsplit(".", 1)[0] if "." in target else ""
            if any(prefix == p or prefix.startswith(p + ".") for p in _FFT_MODULE_PREFIXES):
                hits.append((node.lineno, f"raw FFT {target}(...)"))
            elif prefix in _ARRAY_ROOT_MODULES:
                hits.append((node.lineno, f"raw FFT {target}(...)"))
    hits.sort(key=lambda item: (item[0], item[1]))
    return hits


# ===========================================================================
# Rule 2 scanner: complex .at[...].add/.set G-to-box scatters
# ===========================================================================

_NON_COMPLEX_DTYPE_TOKENS = frozenset({
    "bool", "bool_", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
})

_BOX_NAME_TOKENS = ("box", "grid", "fft", "cube")
_G_INDEX_TOKENS = ("gx", "gy", "gz", "ix", "iy", "iz", "cx", "cy", "cz",
                   "flat_idx", "fl_k", "fl_kp", "il_k", "g_idx", "gidx", "sphere")


def _is_non_complex_init(expr: ast.AST) -> bool:
    """True when ``expr`` is a ``zeros``/``full`` call with an int/bool dtype."""
    if not isinstance(expr, ast.Call):
        return False
    leaf = _attr_chain(expr.func).rsplit(".", 1)[-1]
    if leaf not in ("zeros", "full", "ones", "empty"):
        return False
    for kw in expr.keywords:
        if kw.arg == "dtype":
            dt = _attr_chain(kw.value).rsplit(".", 1)[-1]
            if dt in _NON_COMPLEX_DTYPE_TOKENS:
                return True
    # Positional dtype arg (zeros(shape, dtype) or full(shape, val, dtype))
    pos_idx = 2 if leaf == "full" else 1
    if len(expr.args) > pos_idx:
        dt = _attr_chain(expr.args[pos_idx]).rsplit(".", 1)[-1]
        if dt in _NON_COMPLEX_DTYPE_TOKENS:
            return True
    return False


def _is_constant_scalar(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float, bool, complex))


def _slice_elements(sl: ast.AST) -> list[ast.AST]:
    if isinstance(sl, ast.Tuple):
        return list(sl.elts)
    return [sl]


def _is_non_slice_index(elt: ast.AST) -> bool:
    if isinstance(elt, ast.Slice):
        return False
    if isinstance(elt, ast.Constant) and elt.value is Ellipsis:
        return False
    return True


def _names_in(node: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id.lower())
        elif isinstance(n, ast.Attribute):
            out.add(n.attr.lower())
    return out


def scan_complex_box_scatter(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, detail)]`` for complex ``.at[...].add/.set`` G-to-box scatters."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    class _V(ast.NodeVisitor):
        def __init__(self):
            self.fn_stack: list[tuple[str, bool]] = []
            self.non_complex_vars: set[str] = set()

        def _visit_fn(self, node):
            # Track whether this function is an FFT / box-scatter routine.
            fn_names = _names_in(node)
            is_fft_ctx = bool(fn_names & {
                "local_ifftn3", "local_fftn3", "localfourierplan",
                "sphereboxplan", "compactspheretransform",
                "fplan", "plan_w", "plan_ul", "plan_r",
                "apply_h_k", "scatter_gvecs", "scatter_to_compact",
                "fftn", "ifftn",
            })
            saved = set(self.non_complex_vars)
            self.fn_stack.append((node.name, is_fft_ctx))
            self.generic_visit(node)
            self.fn_stack.pop()
            self.non_complex_vars = saved

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Assign(self, node):
            if _is_non_complex_init(node.value):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        self.non_complex_vars.add(t.id)
            self.generic_visit(node)

        def visit_Call(self, node):
            if (isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("add", "set")
                    and isinstance(node.func.value, ast.Subscript)
                    and isinstance(node.func.value.value, ast.Attribute)
                    and node.func.value.value.attr == "at"):
                op = node.func.attr
                base = node.func.value.value.value
                sl = node.func.value.slice
                val_arg = node.args[0] if node.args else None
                has_unique = any(
                    kw.arg == "unique_indices"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                # Ignore 1D int32 inverse builders and bool/int occupancy masks.
                if (has_unique
                        or _is_non_complex_init(base)
                        or (isinstance(base, ast.Name) and base.id in self.non_complex_vars)
                        or (val_arg is not None and _is_constant_scalar(val_arg))):
                    self.generic_visit(node)
                    return

                elts = _slice_elements(sl)
                non_slices = [e for e in elts if _is_non_slice_index(e)]
                idx_names = _names_in(sl)
                base_names = _names_in(base)
                in_fft_ctx = any(flag for _, flag in self.fn_stack)

                # Pattern A: 3-coordinate G-to-box scatter .at[..., gx, gy, gz].add/set(val)
                if len(non_slices) >= 3 and any(
                    any(tok in nm for tok in _G_INDEX_TOKENS) for nm in idx_names
                ):
                    hits.append((node.lineno, f"3D G-to-box scatter .at[...].{op}(...)"))
                # Pattern B: flat-index zeros(...).at[..., flat_idx].add(val) inside FFT/box context
                elif (op == "add" and in_fft_ctx
                      and (isinstance(base, ast.Call) and _attr_chain(base.func).rsplit(".", 1)[-1] == "zeros"
                           or any(any(tok in nm for tok in _BOX_NAME_TOKENS) for nm in base_names))
                      and any(any(tok in nm for tok in _G_INDEX_TOKENS) for nm in idx_names)):
                    hits.append((node.lineno, f"flat G-to-box scatter .at[...].{op}(...)"))
            self.generic_visit(node)

    _V().visit(tree)
    hits.sort(key=lambda item: (item[0], item[1]))
    return hits


# ===========================================================================
# Rule 3 scanner: rogue direct-DFT phase GEMMs exp(2j*pi*(k+G).r_mu)
# ===========================================================================

_G_SPHERE_NAMES = frozenset({
    "gk", "kg", "gvec", "gvecs", "g3", "miller", "g_int", "g_k", "g_signed",
    "gvals_x", "gx",
})
_POINT_NAMES = frozenset({
    "r_mu", "rmu", "xmu", "u_c", "u_mu", "u_frac", "r_frac", "pts", "rows", "rx", "r",
})
_ATOM_TAU_NAMES = frozenset({"tau", "taus", "tau_frac", "row_tau", "wrap"})


def _has_2pi_imag(node: ast.AST) -> bool:
    """True if AST subtree contains an imaginary literal (e.g. ``2j`` / ``1j``) and ``pi``."""
    has_j = False
    has_pi = False
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, complex) and n.value.imag != 0:
            has_j = True
        elif isinstance(n, ast.Name) and n.id == "pi":
            has_pi = True
        elif isinstance(n, ast.Attribute) and n.attr == "pi":
            has_pi = True
    return has_j and has_pi


def _has_matrix_dot(node: ast.AST) -> bool:
    """True if AST subtree forms a matrix/outer product (``@`` or ``einsum``)."""
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult):
            return True
        if isinstance(n, ast.Call) and _attr_chain(n.func).rsplit(".", 1)[-1] == "einsum":
            return True
    return False


def _own_body_names(fn_node: ast.AST) -> set[str]:
    """Identifier/attribute names directly inside ``fn_node`` (not inside nested defs)."""
    out: set[str] = set()

    def _walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, ast.Name):
                out.add(child.id.lower())
            elif isinstance(child, ast.Attribute):
                out.add(child.attr.lower())
            _walk(child)

    _walk(fn_node)
    return out


def _own_body_has_matmul(fn_node: ast.AST) -> bool:
    """True if ``fn_node``'s own body (excluding nested defs) contains a ``@`` matmul."""
    found = False

    def _walk(node: ast.AST) -> None:
        nonlocal found
        if found:
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, ast.BinOp) and isinstance(child.op, ast.MatMult):
                found = True
                return
            _walk(child)

    _walk(fn_node)
    return found


def scan_rogue_direct_dft_phase_gemm(source: str, relpath: str) -> list[tuple[int, str]]:
    """Return ``[(lineno, detail)]`` for rogue direct-DFT ``exp(2j*pi*(k+G).r_mu)`` on G-spheres."""
    tree = ast.parse(source, filename=relpath)
    hits: list[tuple[int, str]] = []

    class _V(ast.NodeVisitor):
        def __init__(self):
            self.fn_stack: list[str] = []

        def _visit_fn(self, node):
            self.fn_stack.append(node.name)
            if (relpath, node.name) not in _RULE3_EXEMPT_FUNCTIONS:
                # Detect separable 1D-table direct-DFT phase tile builders like
                # _separable_lattice_phase_tile (gvals_x * rx + gvals_y * ry + gvals_z * rz -> tx[gx]*ty[gy]*tz[gz])
                # and explicit G-slot twiddle GEMMs (_a @ E with E = where(vk, ex * ey * ez, 0)).
                names = _own_body_names(node)
                if ({"gvals_x", "gvals_y", "gvals_z"} <= names
                        and {"rx", "ry", "rz"} <= names
                        and "exp" in names):
                    hits.append((node.lineno, f"separable direct-DFT phase tile in {node.name}()"))
                elif ({"ex", "ey", "ez"} <= names
                      and "gx" in names
                      and _own_body_has_matmul(node)):
                    hits.append((node.lineno, f"twiddle direct-DFT phase GEMM in {node.name}()"))
                self.generic_visit(node)
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Call(self, node):
            leaf = _attr_chain(node.func).rsplit(".", 1)[-1]
            if leaf == "exp" and node.args and _has_2pi_imag(node.args[0]) and _has_matrix_dot(node.args[0]):
                arg_names = _names_in(node.args[0])
                # Skip atomic-position structure factors (tau) and LR Ewald qG channels.
                if (arg_names & _G_SPHERE_NAMES) and (arg_names & _POINT_NAMES) and not (arg_names & _ATOM_TAU_NAMES):
                    fn_ctx = self.fn_stack[-1] if self.fn_stack else "<module>"
                    hits.append((node.lineno, f"direct-DFT phase exp(2j*pi*G.r) in {fn_ctx}()"))
            self.generic_visit(node)

    _V().visit(tree)
    hits.sort(key=lambda item: (item[0], item[1]))
    return hits


# ===========================================================================
# Gates (exact monotonic ratchets)
# ===========================================================================

def _assert_exact_ratchet(
    rule_name: str,
    scanner,
    ratchet: dict[str, int],
    remediation: str,
) -> None:
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    counts: dict[str, int] = {}
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        hits = scanner(path.read_text(encoding="utf-8", errors="replace"), rel)
        if hits:
            counts[rel] = len(hits)
        budget = ratchet.get(rel, 0)
        if len(hits) > budget:
            detail = "; ".join(f"L{ln}: {msg}" for ln, msg in hits)
            violations.append(f"{rel} ({len(hits)} hit(s), budget {budget}): {detail}")

    assert not violations, (
        f"GATE wfn-fft-centralization ({rule_name}): violations found:\n  "
        + "\n  ".join(violations)
        + f"\nFix: {remediation}"
    )

    stale = [
        f"{rel}: expected {want}, found {counts.get(rel, 0)}"
        for rel, want in sorted(ratchet.items())
        if counts.get(rel, 0) != want
    ]
    assert not stale, (
        f"GATE wfn-fft-centralization ({rule_name}): monotonic ratchet no longer matches "
        "the tree (shrink or remove resolved entries to lock in the win):\n  "
        + "\n  ".join(stale)
    )


def test_rule1_no_raw_3d_fft_or_direct_local_fourier_plan():
    """Rule 1: all 3D sphere<->box transforms route through SphereBoxPlan / sanctioned owners."""
    _assert_exact_ratchet(
        "Rule 1 (raw 3D FFT / direct LocalFourierPlan)",
        scan_rogue_fft_and_plan_calls,
        _RULE1_LEGACY_RATCHET,
        "route wavefunction sphere<->box FFTs through common.sphere_fft.SphereBoxPlan "
        "(re-exported in common.fft_helpers).",
    )


def test_rule2_no_complex_box_at_add_scatter():
    """Rule 2: zero new complex .at[...].add/.set G-to-box scatters."""
    _assert_exact_ratchet(
        "Rule 2 (complex .at.add/.set G-to-box scatter)",
        scan_complex_box_scatter,
        _RULE2_LEGACY_RATCHET,
        "use SphereBoxPlan.scatter_to_compact / SphereBoxPlan.scatter_gvecs "
        "(zero-sentinel gather, 14,600x faster than complex .at.add on XLA/GPU).",
    )


def test_rule3_no_rogue_direct_dft_phase_gemm():
    """Rule 3: zero new direct-DFT exp(2j*pi*(k+G).r_mu) phase GEMMs on G-spheres."""
    _assert_exact_ratchet(
        "Rule 3 (direct-DFT phase GEMM on G-spheres)",
        scan_rogue_direct_dft_phase_gemm,
        _RULE3_LEGACY_RATCHET,
        "route wavefunction point evaluations through SphereBoxPlan.to_points "
        "(pruned 3D IFFT on-grid or Barnett ES Type-2 NUFFT off-grid).",
    )


# ===========================================================================
# Red & green control twins (prove every scanner actually catches regressions)
# ===========================================================================

def test_control_rule1_red_and_green():
    red_raw_jnp = (
        "import jax.numpy as jnp\n"
        "def bad(box):\n"
        "    return jnp.fft.ifftn(box, axes=(-3, -2, -1))\n"
    )
    red_raw_np = (
        "from numpy.fft import rfftn as _rf\n"
        "def bad(box):\n"
        "    return _rf(box)\n"
    )
    red_plan = (
        "from common.fourier_plan import LocalFourierPlan\n"
        "def bad(box):\n"
        "    return LocalFourierPlan((8, 8, 8), (-3, -2, -1), sign=+1)(box)\n"
    )
    green_owner = (
        "from common.fft_helpers import SphereBoxPlan, make_sharded_fftn_3d\n"
        "def ok(psi, bidx, mesh):\n"
        "    plan = SphereBoxPlan.full((8, 8, 8))\n"
        "    fftn = make_sharded_fftn_3d(mesh, None, None)\n"
        "    return plan.to_rbox(psi, bidx), fftn(psi)\n"
    )
    green_in_gather = (
        "from common.fourier_plan import LocalFourierPlan\n"
        "def ok(pfc, n_col, mesh):\n"
        "    return LocalFourierPlan((8, 8), (-2, -1), sign=-1, in_gather=(pfc, n_col), mesh=mesh)\n"
    )
    assert len(scan_rogue_fft_and_plan_calls(red_raw_jnp, "src/gw/fake.py")) == 1
    assert len(scan_rogue_fft_and_plan_calls(red_raw_np, "src/gw/fake.py")) == 1
    assert len(scan_rogue_fft_and_plan_calls(red_plan, "src/gw/fake.py")) == 1
    assert scan_rogue_fft_and_plan_calls(red_plan, "src/common/sphere_fft.py") == []
    assert scan_rogue_fft_and_plan_calls(green_owner, "src/gw/fake.py") == []
    assert scan_rogue_fft_and_plan_calls(green_in_gather, "src/isdf/zeta_mubatch.py") == []


def test_control_rule2_red_and_green():
    red_3d = (
        "import jax.numpy as jnp\n"
        "def scatter_gvecs(coeff, cx_drop, cy, cz):\n"
        "    out = jnp.zeros((4, 8, 8, 8), dtype=coeff.dtype)\n"
        "    return out.at[..., cx_drop, cy, cz].add(coeff, mode='drop')\n"
    )
    red_flat = (
        "import jax.numpy as jnp\n"
        "def build(cl_b, fl_k, fplan):\n"
        "    ul_box = jnp.zeros((2, 2, 64), jnp.complex128).at[:, :, fl_k].add(cl_b)\n"
        "    return fplan(ul_box)\n"
    )
    green_int_inv = (
        "import jax.numpy as jnp\n"
        "def _sphere_inverse(sphere_index, n_rtot):\n"
        "    ngk = int(sphere_index.shape[-1])\n"
        "    slots = jnp.arange(ngk, dtype=jnp.int32)\n"
        "    return jnp.full((n_rtot,), ngk, jnp.int32).at[sphere_index].set(slots, mode='drop', unique_indices=True)\n"
    )
    green_bool_mask = (
        "import jax.numpy as jnp\n"
        "def masks(gx, nx):\n"
        "    return jnp.zeros((nx,), dtype=bool).at[gx].set(True, mode='drop')\n"
    )
    green_g0_zero = (
        "def poisson(V_G):\n"
        "    return V_G.at[..., 0, 0, 0].set(0.0)\n"
    )
    assert len(scan_complex_box_scatter(red_3d, "src/common/fake.py")) == 1
    assert len(scan_complex_box_scatter(red_flat, "src/centroid/fake.py")) == 1
    assert scan_complex_box_scatter(green_int_inv, "src/common/fake.py") == []
    assert scan_complex_box_scatter(green_bool_mask, "src/common/fake.py") == []
    assert scan_complex_box_scatter(green_g0_zero, "src/psp/fake.py") == []


def test_control_rule3_red_and_green():
    red_matmul = (
        "import jax.numpy as jnp\n"
        "def bad(c2, gk, u_c):\n"
        "    return c2 @ jnp.exp((2j * jnp.pi) * (gk @ u_c.T))\n"
    )
    red_einsum = (
        "import jax.numpy as jnp\n"
        "def bad(kg, xmu):\n"
        "    return jnp.exp(2j * jnp.pi * jnp.einsum('kgd,md->kgm', kg, xmu))\n"
    )
    green_bloch = (
        "import jax.numpy as jnp\n"
        "def ok(pts, kvec):\n"
        "    return jnp.exp((2j * jnp.pi) * (pts @ kvec))\n"
    )
    green_tau = (
        "import jax.numpy as jnp\n"
        "def ok(gk, taus):\n"
        "    return jnp.exp((-2j * jnp.pi) * (gk @ taus))\n"
    )
    red_twiddle = (
        "import jax.numpy as jnp\n"
        "def one_tile(a, tw, Gx, Gy, Gz, r, vk, m):\n"
        "    ex, ey, ez = tw[0][Gx * r[:, 0]], tw[1][Gy * r[:, 1]], tw[2][Gz * r[:, 2]]\n"
        "    E = jnp.where(vk[:, None], (ex * ey) * ez, 0.0)\n"
        "    return a @ E\n"
    )
    assert len(scan_rogue_direct_dft_phase_gemm(red_matmul, "src/centroid/fake.py")) == 1
    assert len(scan_rogue_direct_dft_phase_gemm(red_einsum, "src/isdf/fake.py")) == 1
    assert len(scan_rogue_direct_dft_phase_gemm(red_twiddle, "src/common/fake.py")) == 1
    assert scan_rogue_direct_dft_phase_gemm(green_bloch, "src/centroid/fake.py") == []
    assert scan_rogue_direct_dft_phase_gemm(green_tau, "src/psp/fake.py") == []


# ===========================================================================
# Login-node runner (no pytest needed)
# ===========================================================================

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
            failures.append(f"FAIL {name} — {type(exc).__name__}: {msg}")
            print(failures[-1])
        else:
            print(f"ok   {name}")
    print(f"\n{n_run - len(failures)}/{n_run} passed, {len(failures)} failed")
    for line in failures:
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
