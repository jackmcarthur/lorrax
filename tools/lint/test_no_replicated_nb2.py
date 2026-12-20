"""AST lint enforcing Invariant #8: no replicated O(N_k * N_b^2) / O(N_mu^2) matrices.

LORRAX's 2-D square-mesh scaling doctrine (Invariant #8) forbids materializing
O(N_k * N_b^2) band matrices (``U_qp``, ``H_qp``, ``kin_ion``, ``sigma_kij``,
``sigma_basis_U``, ...) or O(N_mu^2) centroid matrices (``W_q``, ``V_q``,
``chi0``, ``S_SS``, ``C_log``, ...) replicated across every rank or gathered
whole onto the host.  At 10k bands / 1k atoms a single replicated complex128
``(nk, nb, nb)`` tensor is hundreds of GiB per rank and OOMs immediately.

Three static antipattern families are checked across ``src/`` and
``services/*/src/``:

(a) **Replicated sharding or whole-matrix host gathers** on known
    ``O(nk * nb^2)`` / ``O(nmu^2)`` matrix names:
    - ``NamedSharding(mesh, P())`` / ``P(None, ...)`` assigned to a matrix
      sharding variable or passed to ``with_sharding_constraint``,
      ``device_put*``, ``replicate_to_mesh``, or ``jit(..., out_shardings=...)``
      for a large-matrix operand/target;
    - ``gather_to_host(...)``, ``jax.device_get(...)``, or ``np.asarray(...)``
      directly on a band/centroid matrix variable or slice (excluding scalar/1-D
      reductions like ``gather_to_host(jnp.max(jnp.abs(W_q)))``).

(b) **Pickling sharded ``jax.Array``s or large-matrix keys**:
    - ``pickle.dumps(...)`` / ``pickle.dump(...)`` on dicts/containers holding
      large-matrix keys (such as ``"u_tracked"``, ``"U_qp"``, ``"sigma_kij"``)
      or sharded ``jax.Array`` values.  Popping ``"u_tracked"`` out into HDF5
      cubes before pickling metadata cleanly satisfies the rule.

(c) **Unsharded ``O(nb^2)`` / ``O(nmu^2)`` JAX matrix allocations**:
    - ``jnp.eye(nb)``, ``jnp.zeros((..., nb, nb))``, ``jnp.ones((..., nb, nb))``
      (and centroid ``n_mu``/``n_rmu``/``n_pad``/``mu_pad`` equivalents) outside a
      ``shard_map`` body, a sanctioned ``P(..., 'x', 'y')`` ``jit`` factory, an
      explicit non-replicated ``device=...`` placement, or a non-replicated
      ``with_sharding_constraint(...)`` inside a traced ``@jax.jit`` / ``shard_map``
      body (eager host-Python ``with_sharding_constraint(jnp.zeros(...), sh)``
      materializes the full unsharded buffer on device 0 before sharding and is
      forbidden).

Existing legacy small-matrix / non-divisible fallback sites carry a tight,
zero-growth upper-bound ratchet (:data:`_LEGACY_RATCHET`).  Every other module
in ``src/`` and ``services/*/src/`` (415+ files) is held at ZERO violations;
ratcheted files may only shrink toward 0.

Runs standalone on login nodes with plain
``python3 tools/lint/test_no_replicated_nb2.py`` (pure stdlib, no JAX/numpy)
as well as under ``pytest``.
"""
from __future__ import annotations

import ast
import collections
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Case-insensitive identifiers/keys denoting O(nk * nb^2) or O(nmu^2) matrices.
_LARGE_MATRIX_CI = frozenset({
    # Band-basis rotations, QP Hamiltonians, overlaps: O(nk * nb^2)
    "u_qp",
    "u_rot",
    "u_tracked",
    "u_in",
    "u_out",
    "u_placed",
    "u_full",
    "u_sh",
    "u_sharded",
    "sigma_basis_u",
    "current_u",
    "reference_u",
    "h_qp",
    "h_qp_dft",
    "h_eff",
    "h_k",
    "h_full",
    "h_mat",
    "h_bse",
    "kin_ion",
    "v_xc",
    "vxc",
    "f_h",
    "fh_r",
    "holonomy",
    "overlap_mat",
    "sigma_kij",
    "sigma_x",
    "sigma_c",
    "sigma_sx",
    "sigma_coh",
    "sigma_cohsex",
    "sigma_tot",
    "sigma_total",
    "sigma_mn",
    "sigma_mnk",
    "sigma_omega",
    "sigma_full",
    "sigma_mat",
    "sigma_qp",
    "sigma_static",
    "sigma_dyn",
    # Centroid / response / Coulomb matrices: O(nmu^2) / O(nq * nmu^2)
    "chi0",
    "chi_0",
    "chi_q",
    "chi_r",
    "chi_full",
    "chi_mat",
    "w_q",
    "w_r",
    "w_c",
    "w_full",
    "w_screen",
    "v_q_full",
    "v_q0",
    "v_coul",
    "vqmunu",
    "g_mat",
    "g_q",
    "g_r",
    "s_ss",
    "c_log",
    "c_q",
    "c_r",
    "gram_mat",
    "m_mat",
    "d_mat",
})

#: Case-sensitive matrix names (excludes lowercase ``fh`` file handles and
#: lowercase 1-D plane-wave ``v_q = v(q+G)`` vectors).
_LARGE_MATRIX_CS = frozenset({"fH", "fH_R", "V_q"})

#: Dict keys/variables forbidden inside ``pickle.dumps`` / ``pickle.dump``.
_PICKLE_LARGE_KEYS = _LARGE_MATRIX_CI | frozenset({
    "v_q",
    "psi_nmu",
    "psi_mun",
    "u_band",
    "u_bands",
    "w_q_full",
})

#: Dimension identifiers corresponding to N_b or N_mu matrix extents.
_MAT_DIM_RE = re.compile(
    r"\b("
    r"nb|n_b|n_band|n_bands|nband|nbands|nb_pad|n_b_pad|nb_sigma|nb_full|"
    r"nb_active|nb_solve|nb_tot|n_pad|"
    r"nmu|n_mu|n_cent|n_centroids|n_mu_pad|nmu_pad|mu_pad|n_rmu|nrmu|"
    r"n_basis|nbasis|n_orb|norb"
    r")\b"
)

#: Collective axis primitives that can only execute inside ``shard_map``.
_SHARDMAP_COLLECTIVES = frozenset({
    "axis_index",
    "all_gather",
    "all_to_all",
    "ppermute",
    "psum",
    "pmax",
    "pmin",
    "pmean",
    "psum_scatter",
    "ordered_psum",
    "ordered_psum_scatter",
})

#: Exact bidirectional ratchet (actual == budget) for existing legacy small-matrix
#: and non-divisible-mesh fallback sites.  Every unlisted module in ``src/`` and
#: ``services/*/src/`` has budget 0; stale entries fail the test so cleanups lock in.
_LEGACY_RATCHET: dict[str, int] = {
    "src/bse/vq_interp.py": 1,
    "src/gw/cohsex_sigma.py": 1,
    "src/gw/gw_output.py": 1,
    "src/gw/sc_iteration.py": 7,
    "src/gw/sc_state_identity.py": 2,
    "src/gw/sigma_x_bispinor.py": 1,
    "src/gw/v_q_bispinor.py": 1,
    "src/gw/wavefunction_bundle.py": 1,
    "src/tdagw/dynsig.py": 1,
    "src/tdagw/eom.py": 1,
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


def _node_text(node: ast.AST) -> str:
    """Render an AST expression into compact source text (Python 3.8+ safe)."""
    if hasattr(ast, "unparse"):
        return ast.unparse(node)
    # Fallback for Python < 3.9: collect identifiers/constants.
    parts: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            parts.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            parts.append(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            parts.append(sub.value)
    return " ".join(parts)


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _is_jnp_call(node: ast.Call, attrs: tuple[str, ...]) -> bool:
    fn = node.func
    if not (isinstance(fn, ast.Attribute) and fn.attr in attrs):
        return False
    val = fn.value
    if isinstance(val, ast.Name) and val.id == "jnp":
        return True
    if (isinstance(val, ast.Attribute) and val.attr == "numpy"
            and isinstance(val.value, ast.Name) and val.value.id == "jax"):
        return True
    return False


def _is_large_matrix_name(name: str) -> bool:
    if not name:
        return False
    return name in _LARGE_MATRIX_CS or name.lower() in _LARGE_MATRIX_CI


def _is_large_matrix_sharding_name(name: str) -> bool:
    low = name.lower()
    for suf in ("_sharding", "_shard", "_sh"):
        if low.endswith(suf):
            stem = name[: -len(suf)]
            if _is_large_matrix_name(stem):
                return True
    return False


def _is_replicated_pspec(node: ast.AST, rep_specs: set[str]) -> bool:
    """True iff ``node`` is ``P()`` / ``P(None, ...)`` / ``PartitionSpec(...)``."""
    if isinstance(node, ast.Name):
        return node.id in rep_specs
    if isinstance(node, ast.Call) and _call_name(node) in ("P", "PartitionSpec"):
        if node.keywords:
            return False
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                return False
            if not (isinstance(arg, ast.Constant) and arg.value is None):
                return False
        return True
    return False


def _is_replicated_sharding(
    node: ast.AST,
    rep_vars: set[str],
    rep_specs: set[str],
) -> bool:
    """True iff ``node`` is a replicated ``NamedSharding(..., P())`` or alias."""
    if isinstance(node, ast.Name):
        return node.id in rep_vars
    if isinstance(node, ast.Call) and _call_name(node) == "NamedSharding":
        spec = (
            node.args[1]
            if len(node.args) >= 2
            else next((kw.value for kw in node.keywords if kw.arg == "spec"), None)
        )
        if spec is not None:
            return _is_replicated_pspec(spec, rep_specs)
    return False


def _direct_matrix_names(node: ast.AST) -> list[str]:
    """Return large-matrix names directly represented by ``node`` (not inside reductions)."""
    found: list[str] = []
    if isinstance(node, ast.Name):
        if _is_large_matrix_name(node.id):
            found.append(node.id)
    elif isinstance(node, ast.Attribute):
        if _is_large_matrix_name(node.attr):
            found.append(node.attr)
    elif isinstance(node, ast.Subscript):
        found.extend(_direct_matrix_names(node.value))
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            if _is_large_matrix_name(node.slice.value):
                found.append(node.slice.value)
    elif isinstance(node, ast.IfExp):
        found.extend(_direct_matrix_names(node.body))
        found.extend(_direct_matrix_names(node.orelse))
    elif isinstance(node, ast.Call):
        cn = _call_name(node)
        if cn in ("asarray", "array", "take", "reshape", "astype", "copy", "broadcast_to"):
            if node.args:
                found.extend(_direct_matrix_names(node.args[0]))
    return found


def _contains_host_gather_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub) in ("gather_to_host", "device_get"):
            return True
    return False


def _expr_has_mat_dim(node: ast.AST) -> bool:
    return bool(_MAT_DIM_RE.search(_node_text(node)))


def _is_jit_call_name(cn: str) -> bool:
    """True for ``jit`` and project JIT wrapper factories ending in ``_jit``."""
    return cn == "jit" or cn.endswith("_jit")


def _decorator_is_jit(dec: ast.AST) -> bool:
    """True when ``dec`` is ``@jax.jit``, ``@jit(...)``, or ``@partial(*jit, ...)``."""
    if isinstance(dec, ast.Name):
        return _is_jit_call_name(dec.id)
    if isinstance(dec, ast.Attribute):
        return _is_jit_call_name(dec.attr)
    if isinstance(dec, ast.Call):
        cn = _call_name(dec)
        if _is_jit_call_name(cn):
            return True
        if cn == "partial" and dec.args:
            return _decorator_is_jit(dec.args[0])
    return False


def _shape_has_zero_extent(node: ast.AST) -> bool:
    """True when a literal shape tuple/list contains an explicit 0 extent (0 bytes)."""
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(
            isinstance(elt, ast.Constant)
            and not isinstance(elt.value, bool)
            and elt.value == 0
            for elt in node.elts
        )
    return False


def _fn_uses_shardmap_collectives(fn_node: ast.AST) -> bool:
    """True iff the function's own body (excluding nested defs) invokes shard_map collectives."""
    body = getattr(fn_node, "body", None)
    if not body:
        return False
    stack: list[ast.AST] = list(body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Call) and _call_name(cur) in _SHARDMAP_COLLECTIVES:
            return True
        for child in ast.iter_child_nodes(cur):
            stack.append(child)
    return False


def _annotation_is_jax_array(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    txt = _node_text(ann)
    return any(tok in txt for tok in ("jax.Array", "jnp.ndarray", "jnp.Array", "Array"))


def _replicated_nb2_hits(path: Path, *, root: Path = ROOT) -> list[str]:
    """Return formatted ``relpath:lineno [rule]: ...`` strings for Invariant #8 hits."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    lines = text.splitlines()
    rel = path.relative_to(root).as_posix()
    hits: list[tuple[int, str, str]] = []
    seen_line_rule: set[tuple[int, str]] = set()

    # Track direct imports of pickle.dumps / pickle.dump so bare calls are caught too.
    pickle_fn_aliases: set[str] = set()
    pickle_mod_aliases: set[str] = {"pickle", "_pickle", "cloudpickle"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("pickle", "_pickle", "cloudpickle"):
                    pickle_mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module in ("pickle", "_pickle", "cloudpickle"):
            for alias in node.names:
                if alias.name in ("dumps", "dump"):
                    pickle_fn_aliases.add(alias.asname or alias.name)

    def add_hit(lineno: int, rule: str, detail: str) -> None:
        key = (lineno, rule)
        if key in seen_line_rule:
            return
        seen_line_rule.add(key)
        src_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
        hits.append((lineno, rule, f"{rel}:{lineno} [{rule}]: {detail} | {src_line}"))

    def analyze_scope(
        stmts: list[ast.stmt],
        outer_rep_vars: set[str],
        outer_rep_specs: set[str],
        outer_jax_vars: set[str],
        in_shard_map: bool,
        in_sharded_jit: bool,
        in_jit: bool = False,
        fn_args: ast.arguments | None = None,
    ) -> None:
        rep_vars = set(outer_rep_vars)
        rep_specs = set(outer_rep_specs)
        jax_vars = set(outer_jax_vars)
        dict_taint: dict[str, set[str]] = collections.defaultdict(set)

        if fn_args is not None:
            all_args = list(fn_args.posonlyargs) + list(fn_args.args) + list(fn_args.kwonlyargs)
            if fn_args.vararg is not None:
                all_args.append(fn_args.vararg)
            if fn_args.kwarg is not None:
                all_args.append(fn_args.kwarg)
            for arg in all_args:
                if _annotation_is_jax_array(arg.annotation):
                    jax_vars.add(arg.arg)

        # Pre-pass in this lexical scope (not descending into nested defs):
        #   - identify local replicated P() / NamedSharding(..., P()) aliases,
        #   - identify partial(...) wrappers,
        #   - identify nested functions passed to shard_map(...) or
        #     jax.jit(...) (with or without non-replicated out_shardings).
        partial_of: dict[str, str] = {}
        shard_map_fns: set[str] = set()
        sharded_jit_fns: set[str] = set()
        jit_fns: set[str] = set()

        def walk_shallow(nodes: list[ast.AST]) -> list[ast.AST]:
            out: list[ast.AST] = []
            stack = list(nodes)
            while stack:
                cur = stack.pop()
                out.append(cur)
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                for child in ast.iter_child_nodes(cur):
                    stack.append(child)
            return out

        shallow_nodes = walk_shallow(list(stmts))
        for n in shallow_nodes:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                tname = n.targets[0].id
                if _is_replicated_pspec(n.value, rep_specs):
                    rep_specs.add(tname)
                elif _is_replicated_sharding(n.value, rep_vars, rep_specs):
                    rep_vars.add(tname)
                elif isinstance(n.value, ast.Call) and _call_name(n.value) == "partial":
                    if n.value.args and isinstance(n.value.args[0], ast.Name):
                        partial_of[tname] = n.value.args[0].id

        # Collect partial(fn, ...) aliases across this scope (including sibling
        # wrapper helpers like ``body = partial(accumulate_body, ...); shard_map(body)``).
        for st in stmts:
            for n in ast.walk(st):
                if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                    if isinstance(n.value, ast.Call) and _call_name(n.value) == "partial":
                        if n.value.args and isinstance(n.value.args[0], ast.Name):
                            partial_of[n.targets[0].id] = n.value.args[0].id

        def resolve_fn_name(expr: ast.AST) -> set[str]:
            names: set[str] = set()
            if isinstance(expr, ast.Name):
                names.add(expr.id)
                if expr.id in partial_of:
                    names.add(partial_of[expr.id])
            elif isinstance(expr, ast.Call) and _call_name(expr) == "partial" and expr.args:
                names |= resolve_fn_name(expr.args[0])
            elif isinstance(expr, ast.Lambda):
                for sub in ast.walk(expr.body):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        names.add(sub.func.id)
                        if sub.func.id in partial_of:
                            names.add(partial_of[sub.func.id])
            return names

        # Also inspect inner functions (one level) for shard_map(body) and jit(fn) patterns
        # like contract_bands.py where `accumulate` wraps sibling `accumulate_body`.
        for st in stmts:
            for n in ast.walk(st):
                if isinstance(n, ast.Call):
                    cn = _call_name(n)
                    if "shard_map" in cn:
                        for arg in n.args:
                            shard_map_fns |= resolve_fn_name(arg)
                        for kw in n.keywords:
                            if kw.arg == "f":
                                shard_map_fns |= resolve_fn_name(kw.value)
                    elif _is_jit_call_name(cn):
                        if n.args:
                            jit_fns |= resolve_fn_name(n.args[0])
                        os_kw = next((kw.value for kw in n.keywords if kw.arg == "out_shardings"), None)
                        if os_kw is not None and not _is_replicated_sharding(os_kw, rep_vars, rep_specs):
                            if n.args:
                                sharded_jit_fns |= resolve_fn_name(n.args[0])

        # Propagate traced context into private helpers in this scope that are ONLY
        # invoked from inside traced (jit / shard_map) functions in the same scope.
        scope_fn_defs = {
            st.name: st for st in stmts
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if scope_fn_defs:
            traced_names = {
                name for name, fdef in scope_fn_defs.items()
                if (
                    in_shard_map
                    or in_jit
                    or name in shard_map_fns
                    or name in jit_fns
                    or _fn_uses_shardmap_collectives(fdef)
                    or any(
                        "shard_map" in _node_text(dec) or _decorator_is_jit(dec)
                        for dec in fdef.decorator_list
                    )
                )
            }
            for _ in range(3):
                called_traced: set[str] = set()
                called_eager: set[str] = set()

                def _scan_calls(nodes: list[ast.AST], cur_traced: bool) -> None:
                    for item in nodes:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            sub_traced = cur_traced or (item.name in traced_names) or any(
                                "shard_map" in _node_text(dec) or _decorator_is_jit(dec)
                                for dec in item.decorator_list
                            ) or _fn_uses_shardmap_collectives(item)
                            _scan_calls(item.body, sub_traced)
                        elif isinstance(item, ast.ClassDef):
                            _scan_calls(item.body, False)
                        else:
                            if isinstance(item, ast.Call) and isinstance(item.func, ast.Name):
                                nm = item.func.id
                                if nm in scope_fn_defs:
                                    (called_traced if cur_traced else called_eager).add(nm)
                            _scan_calls(list(ast.iter_child_nodes(item)), cur_traced)

                _scan_calls(stmts, in_shard_map or in_jit)
                newly_traced = {
                    nm for nm in (called_traced - called_eager)
                    if nm not in traced_names and (nm.startswith("_") or fn_args is not None)
                }
                if not newly_traced:
                    break
                traced_names |= newly_traced
                jit_fns |= newly_traced

        def is_jax_sharded_expr(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Name):
                return (
                    expr.id in jax_vars
                    or expr.id.lower().endswith("_sharded")
                    or _is_large_matrix_name(expr.id)
                )
            if isinstance(expr, ast.Call):
                cn = _call_name(expr)
                if cn in (
                    "shard_map",
                    "device_put",
                    "device_put_process_local",
                    "device_put_process_local_cached",
                    "with_sharding_constraint",
                    "replicate_to_mesh",
                    "slice_tracked_columns_sharded",
                    "make_array_from_callback",
                    "make_array_from_process_local_data",
                ):
                    return True
                if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name):
                    if expr.func.value.id == "jnp":
                        return True
                    if expr.func.value.id == "jax" and cn in ("device_put", "shard_map", "jit"):
                        return True
            return False

        def collect_pickle_taint(expr: ast.AST) -> set[str]:
            found: set[str] = set()
            if isinstance(expr, ast.Dict):
                for k, v in zip(expr.keys, expr.values):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        if k.value.lower() in _PICKLE_LARGE_KEYS:
                            found.add(f"key:{k.value}")
                    if v is not None:
                        found |= collect_pickle_taint(v)
            elif isinstance(expr, ast.Call) and _call_name(expr) == "dict":
                for arg in expr.args:
                    found |= collect_pickle_taint(arg)
                for kw in expr.keywords:
                    if kw.arg and kw.arg.lower() in _PICKLE_LARGE_KEYS:
                        found.add(f"key:{kw.arg}")
                    found |= collect_pickle_taint(kw.value)
            elif (isinstance(expr, ast.Call) and _call_name(expr) == "copy"
                  and isinstance(expr.func, ast.Attribute)):
                found |= collect_pickle_taint(expr.func.value)
            elif isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
                for elt in expr.elts:
                    found |= collect_pickle_taint(elt)
            elif isinstance(expr, ast.Name):
                if expr.id in dict_taint:
                    found |= dict_taint[expr.id]
                if expr.id in jax_vars or expr.id.lower() in _PICKLE_LARGE_KEYS or expr.id.lower().endswith("_sharded"):
                    found.add(f"var:{expr.id}")
            elif is_jax_sharded_expr(expr):
                found.add("expr:jax_sharded")
            return found

        def is_pickle_call(node: ast.Call) -> bool:
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("dumps", "dump"):
                if isinstance(fn.value, ast.Name) and fn.value.id in pickle_mod_aliases:
                    return True
            elif isinstance(fn, ast.Name) and fn.id in pickle_fn_aliases:
                return True
            return False

        class _ScopeVisitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.parents: list[ast.AST] = []
                self.assign_targets: list[list[str]] = []

            def visit(self, node: ast.AST):
                self.parents.append(node)
                try:
                    return super().visit(node)
                finally:
                    self.parents.pop()

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                analyze_scope(node.body, rep_vars, rep_specs, jax_vars, False, False, False)

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                fn_in_sm = (
                    in_shard_map
                    or (node.name in shard_map_fns)
                    or _fn_uses_shardmap_collectives(node)
                )
                fn_in_sj = in_sharded_jit or (node.name in sharded_jit_fns)
                fn_in_jit = in_jit or fn_in_sj or (node.name in jit_fns)
                for dec in node.decorator_list:
                    dec_txt = _node_text(dec)
                    if "shard_map" in dec_txt:
                        fn_in_sm = True
                    if _decorator_is_jit(dec):
                        fn_in_jit = True
                    if isinstance(dec, ast.Call):
                        os_kw = next((kw.value for kw in dec.keywords if kw.arg == "out_shardings"), None)
                        if os_kw is not None:
                            if _is_replicated_sharding(os_kw, rep_vars, rep_specs):
                                if _is_large_matrix_name(node.name):
                                    add_hit(
                                        dec.lineno,
                                        "a:replicated-sharding",
                                        f"replicated out_shardings on {node.name}",
                                    )
                            else:
                                fn_in_sj = True
                                fn_in_jit = True
                analyze_scope(
                    node.body,
                    rep_vars,
                    rep_specs,
                    jax_vars,
                    fn_in_sm,
                    fn_in_sj,
                    in_jit=fn_in_jit,
                    fn_args=node.args,
                )

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_Lambda(self, node: ast.Lambda) -> None:
                parent = self.parents[-2] if len(self.parents) >= 2 else None
                lam_sm = in_shard_map
                lam_sj = in_sharded_jit
                lam_jit = in_jit
                if isinstance(parent, ast.Call):
                    cn = _call_name(parent)
                    if "shard_map" in cn:
                        lam_sm = True
                    elif _is_jit_call_name(cn):
                        lam_jit = True
                        os_kw = next((kw.value for kw in parent.keywords if kw.arg == "out_shardings"), None)
                        if os_kw is not None and not _is_replicated_sharding(os_kw, rep_vars, rep_specs):
                            lam_sj = True
                analyze_scope(
                    [ast.Expr(value=node.body)],
                    rep_vars,
                    rep_specs,
                    jax_vars,
                    lam_sm,
                    lam_sj,
                    in_jit=lam_jit,
                    fn_args=node.args,
                )

            def _record_assign(self, targets: list[ast.AST], value: ast.AST | None, lineno: int) -> list[str]:
                t_names: list[str] = []
                if value is None:
                    return t_names
                for tgt in targets:
                    if isinstance(tgt, ast.Name):
                        t_names.append(tgt.id)
                        if _is_replicated_pspec(value, rep_specs):
                            rep_specs.add(tgt.id)
                        elif _is_replicated_sharding(value, rep_vars, rep_specs):
                            rep_vars.add(tgt.id)
                            if _is_large_matrix_sharding_name(tgt.id):
                                add_hit(
                                    lineno,
                                    "a:replicated-sharding",
                                    f"replicated NamedSharding assigned to {tgt.id}",
                                )
                        if is_jax_sharded_expr(value):
                            jax_vars.add(tgt.id)
                        taint = collect_pickle_taint(value)
                        if taint:
                            dict_taint[tgt.id] = set(taint)
                        else:
                            dict_taint.pop(tgt.id, None)
                    elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                        if isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str):
                            if tgt.slice.value.lower() in _PICKLE_LARGE_KEYS:
                                dict_taint[tgt.value.id].add(f"key:{tgt.slice.value}")
                        val_taint = collect_pickle_taint(value)
                        if val_taint:
                            dict_taint[tgt.value.id] |= val_taint
                return t_names

            def visit_Assign(self, node: ast.Assign) -> None:
                t_names = self._record_assign(node.targets, node.value, node.lineno)
                self.assign_targets.append(t_names)
                try:
                    self.visit(node.value)
                finally:
                    self.assign_targets.pop()

            def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
                if isinstance(node.target, ast.Name) and _annotation_is_jax_array(node.annotation):
                    jax_vars.add(node.target.id)
                t_names = self._record_assign([node.target], node.value, node.lineno)
                if node.value is not None:
                    self.assign_targets.append(t_names)
                    try:
                        self.visit(node.value)
                    finally:
                        self.assign_targets.pop()

            def visit_Delete(self, node: ast.Delete) -> None:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                        if isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str):
                            dict_taint[tgt.value.id].discard(f"key:{tgt.slice.value}")
                self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                cn = _call_name(node)
                cur_targets = self.assign_targets[-1] if self.assign_targets else []

                # Track dict.pop("u_tracked", ...) and dict.update(...)
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    vname = node.func.value.id
                    if cn == "pop" and node.args:
                        k0 = node.args[0]
                        if isinstance(k0, ast.Constant) and isinstance(k0.value, str):
                            dict_taint[vname].discard(f"key:{k0.value}")
                    elif cn == "update":
                        for arg in node.args:
                            dict_taint[vname] |= collect_pickle_taint(arg)
                        for kw in node.keywords:
                            if kw.arg and kw.arg.lower() in _PICKLE_LARGE_KEYS:
                                dict_taint[vname].add(f"key:{kw.arg}")
                            dict_taint[vname] |= collect_pickle_taint(kw.value)

                # --- Rule (a): replicated sharding or whole-matrix host gather ---
                if cn == "with_sharding_constraint" and len(node.args) >= 2:
                    if _is_replicated_sharding(node.args[1], rep_vars, rep_specs):
                        mnames = _direct_matrix_names(node.args[0])
                        tmat = [t for t in cur_targets if _is_large_matrix_name(t)]
                        if mnames or tmat:
                            add_hit(
                                node.lineno,
                                "a:replicated-wsc",
                                f"replicated with_sharding_constraint on {mnames or tmat}",
                            )

                if cn in ("device_put", "device_put_process_local", "device_put_process_local_cached"):
                    sh_arg = (
                        node.args[1]
                        if len(node.args) >= 2
                        else next((kw.value for kw in node.keywords if kw.arg in ("device", "sharding")), None)
                    )
                    if sh_arg is not None and node.args and _is_replicated_sharding(sh_arg, rep_vars, rep_specs):
                        mnames = _direct_matrix_names(node.args[0])
                        tmat = [t for t in cur_targets if _is_large_matrix_name(t)]
                        if mnames or tmat:
                            add_hit(
                                node.lineno,
                                "a:replicated-sharding",
                                f"replicated {cn} on {mnames or tmat}",
                            )

                if cn == "replicate_to_mesh" and node.args:
                    mnames = _direct_matrix_names(node.args[0])
                    tmat = [t for t in cur_targets if _is_large_matrix_name(t)]
                    if mnames or tmat:
                        add_hit(
                            node.lineno,
                            "a:replicated-sharding",
                            f"replicate_to_mesh on {mnames or tmat}",
                        )

                if cn == "jit":
                    os_kw = next((kw.value for kw in node.keywords if kw.arg == "out_shardings"), None)
                    if os_kw is not None and _is_replicated_sharding(os_kw, rep_vars, rep_specs):
                        tmat = [t for t in cur_targets if _is_large_matrix_name(t)]
                        if tmat:
                            add_hit(
                                node.lineno,
                                "a:replicated-sharding",
                                f"replicated jit out_shardings assigned to {tmat}",
                            )

                if cn in ("gather_to_host", "device_get") and node.args:
                    mnames = _direct_matrix_names(node.args[0])
                    if mnames:
                        add_hit(
                            node.lineno,
                            "a:host-gather",
                            f"{cn} on large matrix {mnames}",
                        )
                elif (cn == "asarray"
                      and isinstance(node.func, ast.Attribute)
                      and isinstance(node.func.value, ast.Name)
                      and node.func.value.id == "np"
                      and node.args):
                    arg0 = node.args[0]
                    if not _contains_host_gather_call(arg0):
                        mnames = _direct_matrix_names(arg0)
                        if mnames:
                            add_hit(
                                node.lineno,
                                "a:np-asarray",
                                f"np.asarray on large matrix {mnames}",
                            )

                # --- Rule (b): pickle.dumps / pickle.dump on sharded/matrix state ---
                if is_pickle_call(node) and node.args:
                    taint = collect_pickle_taint(node.args[0])
                    if taint:
                        add_hit(
                            node.lineno,
                            "b:pickle-large",
                            f"pickle.{cn} on sharded/large-matrix state ({', '.join(sorted(taint))})",
                        )

                # --- Rule (c): unsharded jnp.eye(nb) / jnp.zeros/ones((..., nb, nb)) ---
                if _is_jnp_call(node, ("eye", "zeros", "ones")):
                    is_mat_alloc = False
                    if cn == "eye":
                        arg0 = (
                            node.args[0]
                            if node.args
                            else next((kw.value for kw in node.keywords if kw.arg == "N"), None)
                        )
                        if arg0 is not None and _expr_has_mat_dim(arg0):
                            is_mat_alloc = True
                    else:
                        arg0 = (
                            node.args[0]
                            if node.args
                            else next((kw.value for kw in node.keywords if kw.arg == "shape"), None)
                        )
                        if (isinstance(arg0, (ast.Tuple, ast.List))
                                and len(arg0.elts) >= 2
                                and not _shape_has_zero_extent(arg0)):
                            if sum(1 for elt in arg0.elts if _expr_has_mat_dim(elt)) >= 2:
                                is_mat_alloc = True
                    if is_mat_alloc:
                        exempt = False
                        if in_shard_map or in_sharded_jit:
                            exempt = True
                        dev_kw = next((kw.value for kw in node.keywords if kw.arg == "device"), None)
                        if dev_kw is not None and not (
                            isinstance(dev_kw, ast.Constant) and dev_kw.value is None
                        ):
                            if not _is_replicated_sharding(dev_kw, rep_vars, rep_specs):
                                exempt = True
                        for anc in reversed(self.parents[:-1]):
                            if (isinstance(anc, ast.Call)
                                    and _call_name(anc) == "with_sharding_constraint"
                                    and len(anc.args) >= 2):
                                if (in_shard_map or in_jit) and not _is_replicated_sharding(
                                    anc.args[1], rep_vars, rep_specs
                                ):
                                    exempt = True
                                break
                        if not exempt:
                            add_hit(
                                node.lineno,
                                "c:unsharded-alloc",
                                f"jnp.{cn} of O(nb^2)/O(nmu^2) matrix outside shard_map or P(...,'x','y') sharding",
                            )

                self.generic_visit(node)

        visitor = _ScopeVisitor()
        for stmt in stmts:
            visitor.visit(stmt)

    analyze_scope(tree.body, set(), set(), set(), False, False)
    hits.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, _, msg in hits]


def test_no_new_replicated_nb2_antipatterns():
    """Zero Invariant #8 violations in non-ratcheted modules; ratcheted counts never grow."""
    files = _repo_sources(ROOT)
    assert len(files) > 200, f"scanned only {len(files)} files: is ROOT right ({ROOT})?"

    tracked = {p.relative_to(ROOT).as_posix() for p in files}
    stale = sorted(rel for rel in _LEGACY_RATCHET if rel not in tracked)
    assert not stale, f"Stale _LEGACY_RATCHET entries (files missing): {stale}"

    violations: list[str] = []
    actual_counts: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        hits = _replicated_nb2_hits(path, root=ROOT)
        if hits:
            actual_counts[rel] = len(hits)
        budget = _LEGACY_RATCHET.get(rel, 0)
        if len(hits) > budget:
            violations.append(
                f"{rel}: found {len(hits)} Invariant #8 hit(s) (budget {budget}):\n    "
                + "\n    ".join(hits)
            )
    assert not violations, (
        "Invariant #8 replicated O(nk*nb^2)/O(nmu^2) antipattern(s) exceed budget:\n  "
        + "\n  ".join(violations)
    )

    slack = [
        f"{rel} (actual={actual_counts.get(rel, 0)}, budget={budget})"
        for rel, budget in sorted(_LEGACY_RATCHET.items())
        if actual_counts.get(rel, 0) != budget
    ]
    assert not slack, (
        "Invariant #8 exact ratchet: stale _LEGACY_RATCHET entries have slack ["
        + " | ".join(slack) + "]; shrink or delete entries to lock in."
    )


def test_lint_catches_replicated_nb2_patterns():
    """Control variant: verifies all 3 antipattern classes fail and clean code passes."""
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        bad = tmp_dir / "bad_sample.py"
        bad.write_text(
            "import pickle\n"
            "import numpy as np\n"
            "import jax\n"
            "import jax.numpy as jnp\n"
            "from jax.sharding import NamedSharding, PartitionSpec as P\n"
            "\n"
            "def bad_replicated(mesh, H_qp, sigma_kij, U_qp, W_q, u_tr, nb, nk, n_mu, mu_pad):\n"
            "    a = jax.lax.with_sharding_constraint(H_qp, NamedSharding(mesh, P()))\n"  # L8 (a)
            "    rep = NamedSharding(mesh, P(None, None, None))\n"
            "    b = jax.lax.with_sharding_constraint(sigma_kij, rep)\n"                 # L10 (a)
            "    U_qp_sh = NamedSharding(mesh, P())\n"                                   # L11 (a)
            "    c = device_put_process_local(W_q, NamedSharding(mesh, P()))\n"          # L12 (a)
            "    d = gather_to_host(U_qp)\n"                                             # L13 (a)
            "    e = np.asarray(W_q)\n"                                                  # L14 (a)
            "    p1 = pickle.dumps({'u_tracked': u_tr, 'step': 1})\n"                    # L15 (b)
            "    state = dict(identity={'u_tracked': u_tr})\n"
            "    p2 = pickle.dumps(state)\n"                                             # L17 (b)
            "    sh_arr = jax.lax.with_sharding_constraint(a, NamedSharding(mesh, P(None, 'x', 'y')))\n"
            "    p3 = pickle.dumps({'arr': sh_arr})\n"                                   # L19 (b)
            "    eye = jnp.eye(nb, dtype=jnp.complex128)\n"                              # L20 (c)
            "    z = jnp.zeros((nk, nb, nb), dtype=jnp.complex128)\n"                    # L21 (c)
            "    o = jnp.ones((nk, n_mu, n_mu), dtype=jnp.float64)\n"                    # L22 (c)
            "    z_rep = jnp.zeros((nk, nb, nb), device=NamedSharding(mesh, P()))\n"     # L23 (c)
            "    def _sm_helper():\n"
            "        idx = jax.lax.axis_index('x')\n"
            "        return idx + jnp.eye(nb)\n"                                         # clean (inside shard_map body)
            "    eye_after_helper = jnp.eye(nb)\n"                                       # L27 (c) sibling outside helper
            "    face = NamedSharding(mesh, P(None, 'x', 'y'))\n"
            "    z_eager_wsc = jax.lax.with_sharding_constraint(jnp.zeros((nk, nb, nb)), face)\n"       # L29 (c) eager host O(P)
            "    z_eager_mupad = jax.lax.with_sharding_constraint(jnp.zeros((nk, mu_pad, mu_pad)), face)\n"  # L30 (c) eager host O(P)
            "    return a, b, U_qp_sh, c, d, e, p1, p2, p3, eye, z, o, z_rep, eye_after_helper, z_eager_wsc, z_eager_mupad\n",
            encoding="utf-8",
        )
        bad_hits = _replicated_nb2_hits(bad, root=tmp_dir)
        hit_lines = sorted(int(h.split(":")[1].split()[0]) for h in bad_hits)
        expected_lines = [8, 10, 11, 12, 13, 14, 15, 17, 19, 20, 21, 22, 23, 27, 29, 30]
        assert hit_lines == expected_lines, f"expected lines {expected_lines}, got {hit_lines}\n{bad_hits}"

        clean = tmp_dir / "clean_sample.py"
        clean.write_text(
            "from functools import partial\n"
            "import pickle\n"
            "import numpy as np\n"
            "import jax\n"
            "import jax.numpy as jnp\n"
            "from jax.sharding import NamedSharding, PartitionSpec as P\n"
            "\n"
            "def clean_code(mesh, W_q, evals, cols, history, nb, nk, n_mu, mu_pad):\n"
            "    rep = NamedSharding(mesh, P())\n"
            "    face = NamedSharding(mesh, P(None, 'x', 'y'))\n"
            "    cols_dev = device_put_process_local(cols, rep)\n"
            "    max_w = float(gather_to_host(jnp.max(jnp.abs(W_q))))\n"
            "    ev_host = np.asarray(gather_to_host(evals))\n"
            "    identity_state = dict(history)\n"
            "    identity_state.pop('u_tracked', None)\n"
            "    blob = pickle.dumps({'step': 1, 'rms': [0.1], 'identity': identity_state})\n"
            "    rot3 = jnp.eye(3, dtype=jnp.int64)\n"
            "    z_dev = jnp.zeros((nk, n_mu, n_mu), jnp.complex128, device=face)\n"
            "    @jax.jit\n"
            "    def _traced_wsc():\n"
            "        return jax.lax.with_sharding_constraint(jnp.zeros((nk, nb, nb)), face)\n"
            "    z_wsc = _traced_wsc()\n"
            "    @partial(jax.jit, out_shardings=face)\n"
            "    def _traced_mupad():\n"
            "        return jnp.zeros((nk, mu_pad, mu_pad), dtype=jnp.complex128)\n"
            "    z_jit = jax.jit(lambda: jnp.broadcast_to(jnp.eye(nb), (nk, nb, nb)), out_shardings=face)()\n"
            "    @partial(jax.shard_map, mesh=mesh, in_specs=(), out_specs=P(None, 'x', 'y'))\n"
            "    def _sm_body():\n"
            "        return jnp.eye(nb) + jnp.ones((nb, nb))\n"
            "    return cols_dev, max_w, ev_host, blob, rot3, z_dev, z_wsc, _traced_mupad(), z_jit, _sm_body()\n",
            encoding="utf-8",
        )
        clean_hits = _replicated_nb2_hits(clean, root=tmp_dir)
        assert clean_hits == [], f"Unexpected false positives on clean code:\n{clean_hits}"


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
