"""THE layering gate: every module in the tree has a level, and the levels hold.

Three levels, assigned by *what a module is allowed to know about*:

===  =====================  ==================================================
L1   physics                knows about bands, q-points, ζ, Σ, decks.  The
                            drivers and the physics kernels.
L2   numerical routines     knows about matrices, quadrature nodes, residuals
                            and convergence — and **nothing physical**.
                            Davidson, Lanczos, MINRES, minimax quadrature,
                            Anderson/CROP mixing, blocked Cholesky.
L3   substrate              knows about devices, meshes, processes, native
                            libraries and files — and **nothing mathematical**.
                            ``runtime``, ``ffi``, ``common.collectives``, the
                            FFT kernels, the sharded-HDF5 transport.
===  =====================  ==================================================

Imports run **downhill only**: L1 → L2 → L3.  ``docs/architecture/layers.md``
states the rules in prose and lists every sanctioned exception with its
reason; this file is the same content in a form that fails.

WHAT "THE TREE" MEANS SINCE THE SERVICE PHASE.  The scan covers ``src/``
**and every ``services/*/src``** (:data:`ROOTS`).  A one-root scan would not
have failed when the linalg stack moved out of ``src/ffi/linalg`` (now
deleted) — it would
have gone on passing while measuring 37 fewer files, which is coverage
evaporating silently, the exact shape this file exists to prevent.  Module
names are root-RELATIVE, so ``services/lxkit/src/lxkit/gate.py`` is
``lxkit.gate``, which is what it is called at an import site.

Services get one extra rule of their own (§8): lorrax may import a service's
TOP-LEVEL package and nothing else.  That is the charter's measurable
criterion — "direct-dependency import edges from lorrax → 0 outside public APIs" —
and until this edit nothing counted them.

WHY A TEST AND NOT A CONVENTION.  Every finding this file pins was found by
hand at least twice: five hand-rolled host gathers each documenting that they
were copied from another; twenty-one mesh constructors in five mutually
incompatible dialects; ``jax.devices()[:1]`` — process 0's device on every
rank — propagating to three more files after being written down as a hazard
in two.  A layering rule nobody can check decays inside a week.

WHY IT IS PURE AST.  Nothing here imports jax, or any module under ``src``.
That is deliberate: this suite must run on a login node, in a container, and
in CI, on any Python that can parse the tree — so there is never a reason not
to run it.  All 241 files under ``src/`` parse under Python 3.7 through 3.13
(checked).

EVERY SCANNER HAS A CONTROL VARIANT.  Each ``test_*_can_fail`` feeds the SAME
scanner function a synthetic source that does contain the banned construct
and asserts it is flagged.  Re-implementing the scan inside the twin would
test the twin, not the instrument, which is standing lesson #1 in
``wk_REL/README.md``: six checks in one 2026-07-30 session were void, four of
them cheerfully green.

THE ALLOWLISTS ARE RATCHETS, NOT ESCAPE HATCHES.  Every sanctioned exception
below is asserted to be *still needed*.  A stale entry fails the suite, so an
exception cannot outlive the violation it excuses, and the numbers in
``_DRIVER_PLUMBING_BUDGET`` can only go down.
"""
import ast
import os
import pathlib

try:
    import pytest
except ImportError:                   # plain ``python3`` on the login node
    import types as _types

    def _fixture(*_a, **_kw):
        return (lambda fn: fn) if not (_a and callable(_a[0])) else _a[0]

    def _parametrize(argname, values):
        def _dec(fn):
            marks = list(getattr(fn, "pytestmark", []))
            marks.append(_types.SimpleNamespace(name="parametrize", args=(argname, values)))
            fn.pytestmark = marks
            return fn
        return _dec

    pytest = _types.SimpleNamespace(
        fixture=_fixture,
        mark=_types.SimpleNamespace(parametrize=_parametrize),
    )


_REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = _REPO / "src"
_SERVICES = _REPO / "services"


def _roots():
    """``[src/, services/*/src/, …]`` — every source root in this monorepo.

    Discovered, not listed: a service added next week is scanned the day it
    lands, which is the only way an allowlist-free rule stays true.
    """
    out = [SRC]
    if _SERVICES.is_dir():
        out += [p / "src" for p in sorted(_SERVICES.iterdir())
                if (p / "src").is_dir()]
    return out


ROOTS = _roots()


# ===========================================================================
# 0.  The map
# ===========================================================================
#
# Everything under ``src/`` that is not named here, and is not a bench/test
# driver, is L1.  Physics is the default because physics is the bulk; a new
# module has to ARGUE its way down, not drift down.

#: L3 by module.  Whole packages are in ``_L3_PACKAGES``.
_L3_MODULES = frozenset({
    # process bootstrap, and the shape arithmetic that exists only because a
    # mesh has to divide.  ``runtime.jax_support`` is the startup version /
    # jax._src-arity gate; it moved here from ``common/`` on 2026-08-06 for
    # the reason ``runtime.xla_memory`` did on 2026-07-31 (numbered request
    # R9) -- ``runtime`` was reaching UP into it through a function-local
    # import, and a startup fact that only ``runtime`` consumes is a sibling
    # of ``runtime``, not something above it.
    "runtime", "runtime.aot_memory", "runtime.padding", "runtime.tiles",
    "common.grouped_layout",
    "runtime.production_stream", "runtime.xla_memory",
    # the one driver session (report, stdout, timing, refusal, file table);
    # it imports no report class, only ``common.timing``, ``common.log`` and
    # the stream.
    "runtime.run_session",
    "runtime.jax_support", "runtime.pjrt_log_filter",
    # stdlib-only package-origin sealing at the first runtime boundary
    "runtime.source_closure",
    # the renamed-names table (old deck keys, values, CLI flags, names on disk);
    # stdlib-only, read by ``runtime``'s start-up argv hook before any parser
    "runtime.renames",
    # stdlib-only site network policy resolved before backend initialization
    "runtime.network_env",
    # the leg's vendor first-use policy (kernel stores, BLAS warm-up), armed
    # by runtime step 7b; it imports jax and lxkit only
    "runtime.vendor_kernels",
    # the process-environment freeze armed by runtime step 7b (before the
    # first native worker thread); stdlib-only, consumed only by ``runtime``
    "runtime.env_guard",
    # ``runtime.env_flags`` — THE boolean-env grammar, and its level is the
    # whole reason it is here rather than in ``gw.gw_config``.  The parsers
    # that still swallowed an unrecognised token silently
    # (``file_io._slab_io_ffi._env_flag``, ``runtime._env_falsy``) are L3
    # and may not import an L1 module, so a grammar owned at L1 is a
    # grammar the substrate re-invents -- which is exactly what those two
    # were.  It knows about ``os.environ`` and nothing else: no jax, no
    # config, no physics.
    "runtime.env_flags",
    # stdlib-only OpenBLAS spin tuning, run as the first statement of
    # ``runtime`` (before numpy maps a library) and gated in bootstrap
    "runtime.blas_env",
    # the ordered process end every P > 1 entry point gets (threading shutdown
    # hook + sys.monitoring exit status); stdlib-only, consumed only by ``runtime``
    "runtime.ordered_exit",
    # stdlib-only per-rank launch environment (line buffering, GPU/core binding,
    # MPICH_GPU_SUPPORT_ENABLED=0, CUDA_CACHE_PATH, cudart shim); consumed by
    # ``cli`` and ``runtime.bootstrap`` before any JAX/MPI/GPU init
    "runtime.launch_env",
    # the cross-process service and its one policy client
    "common.collectives", "common.host_spill", "centroid.distribution",
    # unified 3-tier q-store, Hermitian face packing & static up-front stage planner (L3 substrate)
    "common.hermitian_pack", "common.q_store", "common.stage_plan",
    # movement primitives.  Named, owned patterns — NOT generic ``shard_map``
    # wrappers, which is a refusal recorded in docs/architecture/layers.md.
    "common.contract_bands", "common.staged_reshard", "common.sharding_fit",
    # jax glue and instrumentation.
    "common.jax_compile_cache", "common.jax_profile", "common.timing",
    "common.progress", "common.gpu_utils", "common.async_io", "common.sanity",
    # the ``lorrax`` loggers and their three handlers: streams, processes and
    # one sidecar file; a report reaches it only through callables it is handed
    "common.log",
    # FFT kernels and sphere<->box / NUFFT transform substrate (pure math/FFT, zero physics)
    "common.fft_helpers",
    "common.fourier_plan",
    "common.sphere_fft",
    "centroid.es_nufft",
    # the sharded-HDF5 transport (NOT the format readers above it).
    # ``file_io.hdf5_owner`` is at the transport's level and not above it:
    # its whole subject is which NATIVE LIBRARY INSTANCE, in this PROCESS,
    # holds a file open — the same class of fact ``_slab_io_ffi`` is made
    # of, and one no format reader is allowed to reason about.  It imports
    # ``file_io.h5_journal`` and nothing else from ``src/``.
    #
    # ``file_io.h5_journal`` is the same level for the same reason: it is
    # the per-rank text log of HDF5 handles, offsets and ctx pointers
    # (SLAB_IO_ROOT_CAUSE_AUDIT.md §C), i.e. transport facts, and the two
    # modules journal through each other — the registry writes the lines,
    # the journal asks the registry who holds the file.  Both imports are
    # function-local for that cycle.  Its only other ``src/`` import is
    # ``common.collectives.process_rank`` (L3), for the rank in the
    # filename.
    #
    # ``file_io._slab_io_serial`` is the transport's emulated-mesh tier
    # (``P == 1`` with more mesh cells than processes).  Its whole subject
    # is which devices a single process owns and which hyperslab each of
    # them holds — process/device/file facts, the same ones
    # ``_slab_io_ffi`` is made of — so it sits beside it and not above it.
    "file_io.slab_io", "file_io._slab_io_ffi",
    "file_io.commit_state", "file_io._slab_io_serial", "file_io._slab_io_rank",
    "file_io._slab_io_contig", "file_io._rank_local_scratch", "file_io._disk_spill",
    "file_io._collective_io_guard",
    "file_io.paths", "file_io.hdf5_owner", "file_io.h5_journal",
    "file_io.io_timing",
})
#: Whole packages at L3.  Two of the three services are here for the same
#: reason ``ffi`` is: their entire subject is devices, meshes, processes,
#: native libraries and files.  ``lxkit`` owns capability gates and the probe
#: vocabulary; ``distrib_la`` owns distributed dense linalg over a device
#: mesh, and the mathematics inside it (a blocked Cholesky) is the same
#: mathematics ``ffi.linalg`` always carried at L3 — the level is decided by
#: what a module is allowed to KNOW ABOUT, and both know about ranks.
#:
#: ``zeta_loader`` is DELIBERATELY NOT HERE.  Being a service says nothing
#: about a level; it knows about q-points, centroids and ζ, which is physics,
#: so it takes the L1 default that ``file_io.zeta_loader`` always had
#: (docs/architecture/layers.md §1 and §4 — format readers are L1, only the
#: transport ``slab_io``/``_slab_io_ffi``/``paths`` below them is L3).  The
#: default is silent, so this note is where the decision is recorded.
#:
#: ``ffi`` stays only while ``src/ffi`` does;
#: :func:`test_every_package_in_the_map_exists` is what forces its removal
#: at the right moment instead of leaving a dead no-op entry.
#:
#: ``vcoul`` IS A SERVICE AND IS DELIBERATELY NOT HERE.  Being extracted is
#: not a level: the level is decided by what a module may KNOW ABOUT, and
#: vcoul's whole subject is q-points, reciprocal lattices and the Coulomb
#: interaction — physics, so L1 by the default, which is a decision and not
#: an oversight.  It owns no ``.so``, probes no device and counts no
#: processes; there is nothing at L3 for it to be.  It gets the §8 public-API rule
#: (``_SERVICE_APIS``) like every service, and no level entry.
_L3_PACKAGES = ("ffi", "lxkit", "distrib_la")

#: Physics-facing service entry points which deliberately sit above their
#: package's substrate default.  ``deck_doctor`` parses the GW deck and reads
#: its WFN/centroid headers in order to preflight a concrete calculation; its
#: address under ``lxkit`` does not turn those application-level imports into
#: substrate dependencies.
_L1_MODULES = frozenset({"lxkit.deck_doctor"})

#: L2 by module.  Whole packages are in ``_L2_PACKAGES``.
_L2_MODULES = frozenset({
    "common.rank_criterion",   # the pseudo-inverse truncation criterion
    "common.spectral_closure",  # where that truncation is allowed to land
    "common.pivoted_cholesky",  # row selection + numerical certificates
    "centroid.kmeans_isdf",    # density-weighted Lloyd loop under a metric
    "centroid.face_grid",      # FACE NUFFT sampling/pullback & agreed-room helpers
    "centroid.face_gram",      # FACE tiled TRS + Hermitian owner Gram
    "centroid.face_split",     # FACE load-balanced owner Cholesky & probe split
    "centroid.face_projection",  # FACE band-parallel probe projection
})
# ``common.minimax`` was here ("minimax quadrature: a Remez problem").  It is
# the ``minimax`` SERVICE now — ``services/minimax/src/minimax/solver.py`` —
# and the row had to go the moment the file did, because
# ``test_every_module_in_the_map_exists`` refuses a map entry for a module
# that is not there.  Same mechanism that deleted ``common.cholesky_2d``
# below, and same reason: the level conflict dissolved by extraction rather
# than by a ruling.
#
# NO SHIM AT THE OLD PATH, deliberately, and the ratchet is
# ``tests/test_service_path_bootstrap.py::test_the_retired_shim_files_are_gone``.
# The phase-wide cleanup (`029da824`) deleted the five wave-1 shims and
# pinned them gone; re-creating ``src/common/minimax.py`` to green a branch
# would be that decision silently un-happening.  The module had exactly ONE
# production importer — ``gw.minimax_screening`` — and it is repointed at the
# public API in the same commit, so there was nothing for a shim to bridge.
# ``common.cholesky_2d`` was here.  It is ``distrib_la``'s ``native2d``
# backend now, so the L2-vs-L3 conflict layers.md once recorded
# (blocked Cholesky is mathematics, but it is distributed mathematics)
# dissolved by extraction rather than by a ruling: it left src/ entirely,
# and inside the service it is L3 like the rest of the package.
# ``test_every_module_in_the_map_exists`` is what forced this line to be
# deleted at the right moment instead of rotting into a phantom.
_L2_PACKAGES = ("solvers", "mixing")


def _is_standalone_driver(mod: str) -> bool:
    """True for a bench / smoke-test driver shape inside ``src/``.

    There are ZERO of them: the 26 exempt drivers moved to ``tests/bench/``
    (2026-07-31), where the exemption is structural instead of a rule
    carve-out.  The classifier stays so that
    :func:`test_the_src_tree_grows_no_new_bench_drivers` can keep the count
    at 0 — a new driver shape under ``src/`` belongs in ``services/<svc>/bench/``.
    """
    last = mod.split(".")[-1]
    return (last.endswith("_test") or last.startswith("test_")
            or last.endswith("_bench") or "benchmark" in last
            or last.startswith("profile_")
            or ".tests." in mod or ".archive." in mod)


_RANK = {"L1": 1, "L2": 2, "L3": 3}


def layer_of(mod: str) -> str:
    """``"L1"``/``"L2"``/``"L3"``, or ``"X"`` for an exempt bench driver."""
    if _is_standalone_driver(mod):
        return "X"
    if mod in _L1_MODULES:
        return "L1"
    if mod in _L3_MODULES or mod.split(".")[0] in _L3_PACKAGES:
        return "L3"
    if mod in _L2_MODULES or mod.split(".")[0] in _L2_PACKAGES:
        return "L2"
    return "L1"


# ===========================================================================
# 1.  The scanners.  Each is used by a rule AND by that rule's control variant.
# ===========================================================================

#: What "reaching under jax" means for a driver.  Import spellings, not
#: identifier uses: a driver may pass a mesh around, it may not build one or
#: name a partition.  ``jax.shard_map`` is the new canonical location and
#: ``jax.experimental.shard_map`` the legacy one; both are banned, because a
#: driver that says either is doing distribution, not physics.
_PLUMBING_MODULES = (
    "jax.sharding",
    "jax.experimental.shard_map",
    "jax.experimental.multihost_utils",
    "jax.experimental.mesh_utils",
    "jax._src",
)
#: Names that mean the same thing when pulled off ``jax`` / ``jax.experimental``
#: directly, e.g. ``from jax import shard_map``.
_PLUMBING_NAMES = ("shard_map", "Mesh", "NamedSharding", "PartitionSpec",
                   "multihost_utils", "mesh_utils", "make_mesh")


def module_name(path: pathlib.Path, root: pathlib.Path = SRC) -> str:
    """The dotted name ``path`` is imported by, RELATIVE to its source root.

    Root-relative is what makes multi-root scanning meaningful:
    ``services/lxkit/src/lxkit/gate.py`` is ``lxkit.gate``, which is the
    name an import site writes and the name the layer map has to key on.
    """
    parts = list(path.relative_to(root).parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts)


def _modules_under(root: pathlib.Path):
    """``{module name: source text}`` for every ``.py`` under one root."""
    out = {}
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs
                   if d not in ("__pycache__", ".ipynb_checkpoints")]
        for fn in sorted(files):
            if fn.endswith(".py"):
                p = pathlib.Path(base) / fn
                out[module_name(p, root)] = p.read_text()
    return out


def all_modules():
    """``{module name: source text}`` for every ``.py`` under :data:`ROOTS`.

    A name collision between two roots would silently drop one of them, so
    it raises instead: two files claiming one import name is a defect
    whatever the layer rules say about them.
    """
    out = {}
    for root in ROOTS:
        for mod, text in _modules_under(root).items():
            if mod in out:
                raise AssertionError(
                    f"two source roots both define module {mod!r}; one of "
                    f"them would be invisible to every rule in this file")
            out[mod] = text
    return out


def modules_under_src(sources):
    """The subset of ``sources`` that lives in ``src/`` (i.e. is lorrax).

    Rule 8 is about what LORRAX may import, so it needs the split; nothing
    else does, and computing it from the filesystem once keeps the rule
    from having to guess from a name.
    """
    return set(_modules_under(SRC))


def packages_in(sources):
    """The module names in ``sources`` that are packages (an ``__init__.py``).

    ``all_modules`` maps ``runtime/__init__.py`` to ``"runtime"``, so a name is
    a package exactly when some other name is under it.  Needed by
    :func:`_absolute_target`; see the note there.
    """
    return {m for m in sources if any(k.startswith(m + ".") for k in sources)}


def _absolute_target(node: ast.ImportFrom, mod: str, is_pkg: bool = False) -> str:
    """Resolve a possibly-relative ``from ... import`` to an absolute name.

    ``is_pkg`` says whether ``mod`` is a package (i.e. came from an
    ``__init__.py``), and it is not a detail: for a plain module ``pkg.m``,
    ``from .x import y`` means ``pkg.x``, so one component is dropped — but for
    a PACKAGE ``pkg`` it means ``pkg.x``, and dropping a component yields a
    bare ``x`` that matches no module in the tree, so the edge is silently
    SKIPPED.  There are 24 package ``__init__.py`` files under ``src/`` and 34
    such imports among them, ``runtime/__init__.py``'s two startup siblings
    included; every one of them was exempt from rule 3.  Nothing was hiding
    there when this was fixed (2026-08-06) — the scan reports the same two
    excused edges before and after — but "the rule did not apply to a whole
    file shape" is the kind of hole that only stays empty by luck, and the
    default level is L1, so an unmapped ``runtime/<new>.py`` reached by
    ``from .<new> import …`` was invisible by construction.
    """
    if node.level == 0:
        return node.module or ""
    base = mod.split(".") if is_pkg else mod.split(".")[:-1]
    for _ in range(node.level - 1):
        base = base[:-1]
    if node.module:
        base = base + node.module.split(".")
    return ".".join(base)


def scan_plumbing_imports(source: str, mod: str = "m", is_pkg: bool = False):
    """Every import of a jax distribution/plumbing module. ``[(spelling, line)]``.

    Walks the WHOLE tree, so a lazy import inside a function is caught too —
    a module-scope-only walk missed exactly those in an earlier version of
    the ``kin_ion_io`` census.
    """
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(_PLUMBING_MODULES):
                    hits.append((a.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            tgt = _absolute_target(node, mod, is_pkg)
            if tgt.startswith(_PLUMBING_MODULES):
                hits.append((tgt, node.lineno))
            elif tgt in ("jax", "jax.experimental"):
                for a in node.names:
                    if a.name in _PLUMBING_NAMES:
                        hits.append((tgt + "." + a.name, node.lineno))
    return sorted(hits, key=lambda h: h[1])


def scan_imports(source: str, mod: str, is_pkg: bool = False):
    """Every imported dotted name. ``[(target, line, is_lazy)]``."""
    hits = []

    class V(ast.NodeVisitor):
        def __init__(self):
            self.depth = 0

        def visit_FunctionDef(self, node):
            self.depth += 1
            self.generic_visit(node)
            self.depth -= 1

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Import(self, node):
            for a in node.names:
                hits.append((a.name, node.lineno, self.depth > 0))
            self.generic_visit(node)

        def visit_ImportFrom(self, node):
            tgt = _absolute_target(node, mod, is_pkg)
            for a in node.names:
                hits.append(((tgt + "." + a.name) if tgt else a.name,
                             node.lineno, self.depth > 0))
            self.generic_visit(node)

    V().visit(ast.parse(source))
    return hits


def _literal(node):
    """``ast.literal_eval`` of a subscript key, across ast versions."""
    if node.__class__.__name__ == "Index":          # Python <= 3.8
        node = node.value
    try:
        return ast.literal_eval(node)
    except Exception:                                # noqa: BLE001
        return "<dynamic>"


def scan_env(source: str):
    """Every ``os.environ`` touch. ``[(kind, key, line)]``.

    ``kind`` is ``"read"`` or ``"write"``.  Covers ``os.environ.get``,
    ``os.getenv``, ``os.environ[...]`` on both sides of an assignment,
    ``setdefault`` and ``pop``.
    """
    hits = []
    tree = ast.parse(source)
    written = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and "environ" in ast.dump(t.value):
                    written.add(id(t))
                    hits.append(("write", _literal(t.slice), node.lineno))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr, val = node.func.attr, node.func.value
            dumped = ast.dump(val)
            if attr in ("setdefault", "pop") and "environ" in dumped:
                key = _literal(node.args[0]) if node.args else "<none>"
                hits.append(("write", key, node.lineno))
            elif attr in ("get", "getenv") and (
                    "environ" in dumped
                    or (isinstance(val, ast.Name) and val.id == "os")):
                key = _literal(node.args[0]) if node.args else "<none>"
                hits.append(("read", key, node.lineno))

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and id(node) not in written:
            if "environ" in ast.dump(node.value):
                hits.append(("read", _literal(node.slice), node.lineno))
    return sorted(hits, key=lambda h: h[2])


def scan_module_scope_env_writes(source: str):
    """Env WRITES that execute at import time. ``[(key, line)]``.

    Import-time only: a write inside a function is a runtime choice a caller
    made, but a write at module scope happens to anyone who so much as names
    the module, and jax reads its environment at ITS import — which is the
    whole reason the ordering matters.
    """
    hits = []

    class V(ast.NodeVisitor):
        """Visits module scope only: recursion stops at any ``def``/``class``.

        Deliberately does NOT stop at ``if``/``try``/``with``/``for`` — the
        real sites include ``if "--cpu" in sys.argv: os.environ[...] = ...``
        (``psp.orbital_magnetization``) and a ``try`` around an optional
        import.  Those run at import time and so are in scope.
        """

        def visit_FunctionDef(self, node):
            return

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

        def visit_Assign(self, node):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and "environ" in ast.dump(t.value):
                    hits.append((_literal(t.slice), node.lineno))
            self.generic_visit(node)

        def visit_Call(self, node):
            fn = node.func
            if isinstance(fn, ast.Attribute) and \
                    fn.attr in ("setdefault", "pop") and \
                    "environ" in ast.dump(fn.value):
                key = _literal(node.args[0]) if node.args else "<none>"
                hits.append((key, node.lineno))
            self.generic_visit(node)

    V().visit(ast.parse(source))
    return sorted(set(hits), key=lambda h: (h[1], str(h[0])))


def scan_mesh_construction(source: str):
    """Every call to a name/attribute ``Mesh``. ``[line, ...]``.

    Also counts calls through an alias bound by ``from <any module> import
    Mesh as X`` (module- or function-level).  The origin module is
    deliberately not checked: ``jax._src.mesh.Mesh is jax.sharding.Mesh``
    (measured, jax 0.9.1), so filtering on ``jax.sharding`` left the same
    class open through the private path, and no module under src/ imports a
    Mesh of any other origin under an alias — so the wider net flags nothing
    extra today.  Rebinding by assignment (``M2 = Mesh``) and dynamic forms
    (getattr, importlib) are outside AST scope and are not chased here.
    """
    tree = ast.parse(source)
    aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "Mesh" and a.asname:
                    aliases.add(a.asname)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else None)
            if name == "Mesh" or (isinstance(fn, ast.Name) and
                                  fn.id in aliases):
                out.append(node.lineno)
    return sorted(out)


def has_main_block(source: str) -> bool:
    """True when the module declares itself an entry point."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.If) and "'__main__'" in ast.dump(node.test):
            return True
    return False


# ===========================================================================
# 2.  RULE 1 — an L1 driver names no jax plumbing
# ===========================================================================
#
# The owner's goal in one sentence: "gw_jax, bse_jax, kin_ion_io and the
# kmeans drivers should appear to contain only physics on inspection".  A
# physicist reading a driver should not have to know what a ``Mesh`` is, what
# ``in_specs`` means, or that ``jax.devices()`` is the GLOBAL list.
#
# THE NUMBERS ARE A RATCHET.  Each budget is what that file carries TODAY.
# Going over fails; so does coming under without editing this table, which is
# what stops a budget from quietly becoming a licence.

_DRIVER_PLUMBING_BUDGET = {
    # --- clean.  These are the proof the target shape is reachable. -------
    "gw.gw_jax": 0,
    "bse.bse_jax": 0,
    "gw.kin_ion_io": 0,
    "centroid.kmeans_cli": 0,
    "psp.run_nscf": 0,
    "psp.get_dipole_mtxels": 0,
    "psp.run_sternheimer": 0,
    "psp.orbital_magnetization": 0,
    "gw.eqp_bgw": 0,
    "postprocess.rotate_wfn_to_qp": 0,
    "gw.downfold_cli": 0,
    "tdagw.tdgw_jax": 0,

    # --- not clean, with the reason ---------------------------------------
    # ``from jax.sharding import Mesh, NamedSharding, PartitionSpec`` at :90.
    # exciton_bands is a driver AND a library: it owns the interpolated-band
    # assembly its own CLI consumes.  Splitting it is the same operation that
    # freed ``kin_ion_io``, and it is a physics decision about where the
    # exciton-band assembly lives.  Numbered request.
    "bse.exciton_bands": 1,
    # htransform is the CLI only since ARCH M7 (2026-09-25); the fH library
    # half, and its ``jax.sharding`` import, is ``bandstructure.fh_interp``.
    "bandstructure.htransform": 0,
    # One ``from jax.sharding import ...`` each (a ``mesh_xy: Mesh``
    # annotation in every one).  The separate DEFAULTS bug these
    # carried — ``--px/--py`` defaulting to 1, so on 16 devices with no flags
    # they ran a 1x1 mesh with no warning — is fixed (2026-08-27) and is now
    # gated in section 5b, not described here.
    "bse.bse_gmres": 1,
}


@pytest.fixture(scope="module")
def sources():
    return all_modules()


def test_every_budgeted_driver_exists(sources):
    """A renamed driver must not silently drop out of the gate."""
    missing = sorted(set(_DRIVER_PLUMBING_BUDGET) - set(sources))
    assert not missing, (
        f"{missing} are budgeted here but no longer exist under src/; the "
        f"budget stopped guarding anything the moment they were renamed")


@pytest.mark.parametrize("mod", sorted(_DRIVER_PLUMBING_BUDGET))
def test_driver_stays_within_its_plumbing_budget(sources, mod):
    hits = scan_plumbing_imports(sources[mod], mod)
    budget = _DRIVER_PLUMBING_BUDGET[mod]
    assert len(hits) <= budget, (
        f"{mod} reaches under jax at {len(hits)} sites, budget {budget}: "
        f"{hits}.  A driver should read as physics — route this through "
        f"common.collectives (mesh, gather, barrier) or a named kernel.")


@pytest.mark.parametrize("mod", sorted(_DRIVER_PLUMBING_BUDGET))
def test_the_plumbing_budget_is_tight(sources, mod):
    """The ratchet.  A budget above the real count is a licence to regress."""
    hits = scan_plumbing_imports(sources[mod], mod)
    budget = _DRIVER_PLUMBING_BUDGET[mod]
    assert len(hits) == budget, (
        f"{mod} now has {len(hits)} plumbing imports but is budgeted "
        f"{budget}.  Lower the budget in this file to {len(hits)} and keep "
        f"the win.")


def test_the_plumbing_scan_can_fail():
    """CONTROL VARIANT for rule 1 — the same scanner, on sources that violate it.

    Five spellings, because the tree contains five.  A scan that catches
    only ``from jax.sharding import Mesh`` would have passed
    ``bse.bse_ring_comm``, which reaches its ``shard_map`` through a
    ``try: from jax import shard_map / except ImportError`` shim.
    """
    cases = [
        ("from jax.sharding import Mesh, NamedSharding\n", "jax.sharding"),
        ("from jax.experimental.shard_map import shard_map\n",
         "jax.experimental.shard_map"),
        ("from jax import shard_map as _sm\n", "jax.shard_map"),
        ("import jax.experimental.multihost_utils\n",
         "jax.experimental.multihost_utils"),
        ("def f():\n    from jax.sharding import PartitionSpec\n",
         "jax.sharding"),
    ]
    for src, expected in cases:
        hits = scan_plumbing_imports(src)
        assert hits and hits[0][0] == expected, (
            f"the plumbing scan does not detect {expected!r} in {src!r} — "
            f"it found {hits}")


def test_the_plumbing_scan_does_not_cry_wolf():
    """...and it must stay quiet on what a driver IS allowed to say."""
    ok = ("import jax\n"
          "import jax.numpy as jnp\n"
          "from jax import lax\n"
          "from common.collectives import prepare_mesh, gather_to_host\n"
          "mesh = prepare_mesh()\n")
    assert scan_plumbing_imports(ok) == [], (
        "the plumbing scan flags the sanctioned spelling; it would make the "
        "gate unusable and it would be turned off")


# ===========================================================================
# 2b.  The driver-length ratchet — a core driver's main reads as its physics
# ===========================================================================
#
# Rule 1 counts jax imports, so a 1,110-line ``main`` of report, timing and
# writer plumbing passed it as "clean" (ARCH audit H6).  This table counts
# the statements of each core driver's entry function, nested blocks
# included.  Same ratchet rules as the plumbing budget: over fails, and so
# does under until the number here is lowered.  gw_jax's ``main`` hands off
# to ``_run_gw_stages``, so both are counted.

_DRIVER_MAIN_STATEMENTS = {
    "gw.gw_jax": (("main", "_run_gw_stages"), 53),
    "bse.bse_jax": (("main",), 15),
    "bse.exciton_bands": (("main",), 280),
    "bandstructure.htransform": (("main",), 91),
    "gw.kin_ion_io": (("main",), 95),
    "psp.get_dipole_mtxels": (("main",), 130),
    "tdagw.tdgw_jax": (("main",), 12),
}


def main_statement_count(source: str, names=("main",)) -> int:
    """Statements inside the named module-level functions, nested included."""
    found = {node.name: node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names}
    missing = sorted(set(names) - set(found))
    assert not missing, f"no module-level function(s) {missing}"
    return sum(sum(isinstance(n, ast.stmt) for n in ast.walk(fn)) - 1
               for fn in found.values())


@pytest.mark.parametrize("mod", sorted(_DRIVER_MAIN_STATEMENTS))
def test_driver_main_statement_ratchet(sources, mod):
    names, budget = _DRIVER_MAIN_STATEMENTS[mod]
    count = main_statement_count(sources[mod], names)
    assert count <= budget, (
        f"{mod}.{'+'.join(names)} has {count} statements, budget {budget}.  "
        f"Move report, timing or writer plumbing to its owner "
        f"(runtime.run_session, file_io) instead of growing the driver.")
    assert count == budget, (
        f"{mod}.{'+'.join(names)} now has {count} statements but is budgeted "
        f"{budget}.  Lower the budget in this file to {count} and keep the win.")


def test_the_main_statement_scan_can_fail():
    """CONTROL VARIANT: the same counter on a source whose count is known."""
    src = ("def main(argv=None):\n"
           "    x = 1\n"
           "    if x:\n"
           "        y = 2\n"
           "        return y\n"
           "def other():\n"
           "    pass\n")
    assert main_statement_count(src) == 4
    assert main_statement_count(src, ("main", "other")) == 5


# ===========================================================================
# 3.  RULE 2 — an L2 module reads no environment
# ===========================================================================
#
# L2 is physics-agnostic mathematics.  A Davidson solve that behaves
# differently because of an exported variable is not a function of its
# arguments, and the caller cannot see why.  Every dial an L2 routine needs
# is a PARAMETER; if it must come from the environment, the driver reads it
# and passes it.
#
# The model already exists one layer down: ``common.contract_bands`` makes no
# ``os.environ`` call at all — it consumes ``ffi.gemm.GATE``, a typed
# capability object.  A kernel taking a ``Gate`` rather than a string is the
# target state.

_L2_ENV_EXCEPTIONS = {
    # ``os.environ.setdefault("JAX_ENABLE_X64", "1")`` at module scope: a
    # LIBRARY mutating global jax configuration for whoever imports it.  Same
    # class as ``centroid.kmeans_isdf``'s ``config.update`` at module scope,
    # which was removed on 2026-07-30 once ``kmeans_cli.bootstrap()`` owned
    # it.  Deleting it here is NOT free: the sole consumer
    # (``gw.sc_iteration:577``) is lazy and always post-bootstrap, but a
    # bare ``import mixing.acceleration`` in a fresh process would then run
    # Anderson/CROP in f32 silently.  Physics decision.  Numbered request.
    "mixing.acceleration": {"JAX_ENABLE_X64"},
}


def test_no_l2_module_reads_the_environment(sources):
    offenders = {}
    for mod, src in sources.items():
        if layer_of(mod) != "L2":
            continue
        keys = {k for _, k, _ in scan_env(src)}
        keys -= _L2_ENV_EXCEPTIONS.get(mod, set())
        if keys:
            offenders[mod] = sorted(keys)
    assert not offenders, (
        f"L2 is physics-agnostic mathematics and must be a function of its "
        f"arguments; these read the environment: {offenders}.  Pass the dial "
        f"in, or take a typed capability object the way "
        f"common.contract_bands takes ffi.gemm.GATE.")


def test_the_l2_env_exceptions_are_all_still_needed(sources):
    """The ratchet.  An exception that outlives its violation is a lie."""
    stale = {}
    for mod, keys in _L2_ENV_EXCEPTIONS.items():
        assert mod in sources, f"{mod} is excepted here but does not exist"
        assert layer_of(mod) == "L2", (
            f"{mod} is excepted from an L2 rule but is classified "
            f"{layer_of(mod)}")
        live = {k for _, k, _ in scan_env(sources[mod])}
        gone = sorted(keys - live)
        if gone:
            stale[mod] = gone
    assert not stale, (
        f"these env exceptions no longer describe anything real — delete "
        f"them: {stale}")


def test_the_env_scan_can_fail():
    """CONTROL VARIANT for rule 2, over all five spellings the tree actually uses."""
    cases = [
        ("x = os.environ.get('A')\n", "read", "A"),
        ("x = os.getenv('B')\n", "read", "B"),
        ("x = os.environ['C']\n", "read", "C"),
        ("os.environ['D'] = '1'\n", "write", "D"),
        ("os.environ.setdefault('E', '1')\n", "write", "E"),
    ]
    for src, kind, key in cases:
        hits = scan_env(src)
        assert (kind, key) in [(k, n) for k, n, _ in hits], (
            f"the env scan missed {kind} of {key} in {src!r}: {hits}")


def test_the_env_scan_separates_reads_from_writes():
    """``os.environ['X']`` on the LEFT of ``=`` is a write, not a read.

    Without this the write rule below double-counts and the read rule fires
    on a module that only ever sets.
    """
    hits = scan_env("os.environ['X'] = '1'\n")
    assert hits == [("write", "X", 1)], hits


# ===========================================================================
# 3b.  RULE 2b — a budgeted L1 LIBRARY's env reads are pinned + resolver-scoped
# ===========================================================================
#
# layers.md's acceptance test for a driver says "no ``os.environ``", and L2
# is covered by rule 2 above — but the L1 *libraries* (htransform,
# bse_setup) had no ratchet at all, and grew three env reads in one wave
# (P1.4), one of them a MODULE-SCOPE ``float(os.environ.get(...))`` whose
# malformed export crashed ``import bandstructure.htransform`` itself.
#
# THE TABLE IS A RATCHET, same rules as _DRIVER_PLUMBING_BUDGET: what each
# file reads TODAY, by name.  A new env read fails; removing one without
# editing the table fails; and every read must live inside a module-level
# ``resolve*`` function (the named-resolver pattern: blank→default,
# announce-or-refuse, callable from the entry layer so a driver can pass
# the value DOWN instead) — module scope is the import-time-crash class and
# is banned outright.

#: Empty since the 2026-10 env prune: no L1 library reads the environment.
_L1_LIBRARY_ENV_READS: dict = {
}


#: Grammar helpers that read the environment on the caller's behalf — an
#: ``env_float("LORRAX_X", ...)`` call is an env read exactly as much as
#: ``os.environ.get`` is, and the P1.3 funnelling of raw reads through
#: these is precisely what blinded the raw-read-only audit (the
#: false-clean sweep tools/env_audit.py documents).
_ENV_HELPER_NAMES = {"env_bool", "env_float"}


def _helper_env_reads(tree):
    """``[(node, key, line)]`` for grammar-helper calls with a literal key."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else None)
            if name in _ENV_HELPER_NAMES and node.args:
                out.append((node, _literal(node.args[0]), node.lineno))
    return out


def scan_l1_env_reads(source: str):
    """Every env read in an L1 library, raw OR helper-mediated.

    ``[(key, line)]`` — the union rule 2b's pinned sets are compared
    against.
    """
    tree = ast.parse(source)
    out = [(k, ln) for kind, k, ln in scan_env(source) if kind == "read"]
    out.extend((k, ln) for _, k, ln in _helper_env_reads(tree))
    return sorted(out, key=lambda h: h[1])


def scan_env_reads_outside_resolvers(source: str):
    """Env READS (raw or helper-mediated) not inside a ``resolve*`` function.

    ``[(key, line)]``.  Reads inside any function whose name starts with
    ``resolve`` (public or ``_resolve``-private) are the sanctioned
    pattern; everything else — module scope included — is reported.
    py3.7-safe: membership is computed by walking each resolver's SUBTREE
    (no ``end_lineno`` on that interpreter).
    """
    tree = ast.parse(source)
    sanctioned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and \
                node.name.lstrip("_").startswith("resolve"):
            for sub in ast.walk(node):
                sanctioned.add(id(sub))
    out = []
    for node in ast.walk(tree):
        if id(node) in sanctioned:
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr, val = node.func.attr, node.func.value
            if attr in ("get", "getenv") and (
                    "environ" in ast.dump(val)
                    or (isinstance(val, ast.Name) and val.id == "os")):
                key = _literal(node.args[0]) if node.args else "<none>"
                out.append((key, node.lineno))
        elif isinstance(node, ast.Subscript) and \
                "environ" in ast.dump(node.value):
            out.append((_literal(node.slice), node.lineno))
    for node, key, line in _helper_env_reads(tree):
        if id(node) not in sanctioned:
            out.append((key, line))
    return sorted(out, key=lambda h: h[1])


@pytest.mark.parametrize("mod", sorted(_L1_LIBRARY_ENV_READS))
def test_l1_library_env_reads_are_pinned(sources, mod):
    """Exact-set ratchet, both directions."""
    assert mod in sources, f"{mod} is budgeted here but no longer exists"
    live = {k for k, _ in scan_l1_env_reads(sources[mod])}
    pinned = _L1_LIBRARY_ENV_READS[mod]
    new = sorted(live - pinned)
    assert not new, (
        f"{mod} grew env reads {new}.  An L1 library dial is a PARAMETER; "
        f"read it in the entry layer and pass it down, or add a resolve* "
        f"function AND this table entry in the same commit (layers.md "
        f"acceptance test).")
    gone = sorted(pinned - live)
    assert not gone, (
        f"{mod} no longer reads {gone} — lower the table here and keep the "
        f"win.")


@pytest.mark.parametrize("mod", sorted(_L1_LIBRARY_ENV_READS))
def test_l1_library_env_reads_live_in_resolvers(sources, mod):
    """No module-scope read (import-time crash class), no scattered reads."""
    stray = scan_env_reads_outside_resolvers(sources[mod])
    assert not stray, (
        f"{mod} reads the environment outside a resolve* function at "
        f"{stray}.  A module-scope parse crashes the IMPORT on a malformed "
        f"export (the LORRAX_GALERKIN_CHUNK_GIB defect, P1.4); move the "
        f"read into a named resolver with refuse-on-garbage.")


def test_the_resolver_scan_can_fail():
    """CONTROL VARIANT for rule 2b — module scope, in-function, and subscript."""
    bad_module_scope = "import os\nX = float(os.environ.get('A', '6'))\n"
    assert scan_env_reads_outside_resolvers(bad_module_scope) == [("A", 2)]
    bad_fn = "import os\ndef work():\n    return os.getenv('B')\n"
    assert scan_env_reads_outside_resolvers(bad_fn) == [("B", 3)]
    bad_sub = "import os\ndef work():\n    return os.environ['C']\n"
    assert scan_env_reads_outside_resolvers(bad_sub) == [("C", 3)]
    bad_helper = ("def work():\n"
                  "    return env_float('E', 1e-6, refuse=True)\n")
    assert scan_env_reads_outside_resolvers(bad_helper) == [("E", 2)], (
        "a helper-mediated read outside a resolver must be reported — the "
        "helper funnel is how the raw-read audit went blind")
    ok = ("import os\ndef resolve_thing():\n"
          "    a = os.environ.get('D', '1')\n"
          "    return a, env_bool('D2', False)\n")
    assert scan_env_reads_outside_resolvers(ok) == [], (
        "the scan flags the sanctioned resolver pattern; the gate would be "
        "turned off")


def test_the_l1_env_read_ratchet_rejects_a_new_unregistered_policy(sources):
    """CONTROL VARIANT: a resolver alone does not register a new policy read."""
    mod = "gw.sigma_box_plan"
    injected = (
        sources[mod]
        + "\ndef resolve_audit_negative_control():\n"
        + "    return os.environ.get('LORRAX_UNREGISTERED_POLICY', '')\n")
    live = {key for key, _line in scan_l1_env_reads(injected)}
    assert live - _L1_LIBRARY_ENV_READS.get(mod, set()) == {
        "LORRAX_UNREGISTERED_POLICY"
    }, "the exact-set ratchet failed to detect a newly introduced policy read"


# ===========================================================================
# 4.  RULE 3 — imports run downhill
# ===========================================================================
#
# L3 must not import L1; L2 must not import L1.  This is the rule that makes
# the levels mean anything: a substrate module that reaches up into the GW
# driver is not a substrate, it is part of GW with a misleading address.

# EMPTY since 2026-08-06.  The one entry was ``SlabIOBackend`` — the enum
# that typed the file-IO service's OWN backend parameter, defined in the GW
# driver's 2.3 kLoC deck parser, which the transport imported lazily at two
# sites with the comment "avoid circular import at module load".  The
# numbered request asked where the enum should live, given that ``file_io``
# imports jax and h5py at package scope while ``gw_config`` is (nearly)
# jax-free.  The answer turned out to be nowhere: with one transport there
# is no enum, so the uphill import is deleted rather than rehomed.
_L3_UPWARD_EXCEPTIONS = {}

_L2_UPWARD_EXCEPTIONS = {
    # ``from psp.dft_operators import apply_H_k_from_G``, module scope, used
    # at :143.  A solver that applies a specific DFT Hamiltonian is not
    # physics-agnostic: the CG core is L2, this file is L1 wrapped around it.
    # Either split ``SternheimerOp``'s operator out, or move the file to
    # ``psp/``.  Physics decision.  Numbered request.
    ("solvers.sternheimer_solve", "psp.dft_operators"): 1,
}
# R3 -- ``centroid.kmeans_isdf`` -> ``centroid.orbit_syms``, 1 lazy site --
# was the second entry.  DELETED, not moved: ``centroid/orbit_syms.py`` left
# ``src/`` for ``services/symmetry_maps/``, and ``kmeans_isdf.py:583`` now
# takes ``canonicalize_orbit`` from the ``symmetry_maps`` PUBLIC API, where §8's
# rule 6 governs it.  See :func:`upward_edges` for why an edge into a
# service API is not ranked, and ``docs/architecture/layers.md`` §5.
# The prescribed fix (inject the orbit map; a signature change) is
# unaffected and stays registered -- extraction changed the module's
# address, not its argument list.


def upward_edges(sources):
    """Every import that goes UP a level. ``[(from_layer, to_layer, mod, target, line, lazy)]``.

    A SERVICE API IS NOT RANKED, and that carve-out is measured, not
    assumed.  Levels order modules within ONE distribution unit; a service
    under ``services/`` is a separate installable package reached through a
    declared public API, and §8's rule 6 is what governs an edge into it.
    Ranking one anyway forces a false choice, which ``symmetry_maps`` is
    the first service to expose because it is the first that is not
    substrate.  MEASURED at the extraction commit, both ways::

        symmetry_maps at the L1 default (honest: it is crystal physics)
            L2->L1 centroid.kmeans_isdf:583 (lazy) imports symmetry_maps

    The package stays at the L1 default, which is what it is, and an edge
    INTO its public API is not a within-distribution level question.  The
    former symmetry-service edge back to ``psp.get_DFT_mtxels`` disappeared
    when the 2c reference check moved from FFT densities to G-space occupied
    subspaces.

    NOTHING IS LEFT UNWATCHED BY THIS.  Reaching past a public API still counts
    (rule 6, and the shims' budgets below are the checklist).  A service
    reaching back into ``src/`` still ranks -- the psp edges above are
    real, they are ``symmetry_maps``'s one remaining lorrax dependency,
    and the instrument that owns them is the mandatory import-isolation
    test (import the service with lorrax off ``sys.path``) plus the
    ``dependencies`` list in its ``pyproject.toml``, neither of which a
    level assignment could have replaced.
    """
    mods = set(sources)
    pkgs = packages_in(sources)
    out = []
    for mod, src in sources.items():
        here = layer_of(mod)
        if here == "X":
            continue
        for target, line, lazy in scan_imports(src, mod, mod in pkgs):
            parts = target.split(".")
            resolved = None
            for i in range(len(parts), 0, -1):
                cand = ".".join(parts[:i])
                if cand in mods:
                    resolved = cand
                    break
            if resolved is None or resolved == mod:
                continue
            if resolved in _SERVICE_APIS and mod.split(".")[0] != resolved:
                continue                      # rule 6's business; see above
            there = layer_of(resolved)
            if there == "X" or _RANK[there] < _RANK[here]:
                out.append((here, there, mod, resolved, line, lazy))
    return out


def test_no_module_imports_a_lower_numbered_layer(sources):
    excused = dict(_L3_UPWARD_EXCEPTIONS)
    excused.update(_L2_UPWARD_EXCEPTIONS)
    bad = []
    seen = {}
    for here, there, mod, target, line, lazy in upward_edges(sources):
        key = (mod, target)
        seen[key] = seen.get(key, 0) + 1
        if key in excused:
            continue
        bad.append(f"{here}->{there} {mod}:{line}"
                   f"{' (lazy)' if lazy else ''} imports {target}")
    assert not bad, (
        "imports must run downhill (L1 -> L2 -> L3); these go up:\n  "
        + "\n  ".join(sorted(bad)))
    over = {k: (n, excused[k]) for k, n in seen.items()
            if k in excused and n > excused[k]}
    assert not over, (
        f"an excused upward edge grew new sites — the exception was for the "
        f"count on the left, not for the direction: {over}")


def test_pivoted_cholesky_selection_has_one_l2_owner(sources):
    """Downfold selects through the one numerical implementation."""
    selector_names = {
        "make_sharded_pivoted_cholesky_select",
    }
    owners = {name: [] for name in selector_names}
    for mod, source in sources.items():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in owners:
                    owners[node.name].append(mod)
    assert owners == {
        "make_sharded_pivoted_cholesky_select": ["common.pivoted_cholesky"],
    }

    for caller in ("gw.downfold",):
        imports = {
            alias.name
            for node in ast.walk(ast.parse(sources[caller]))
            if isinstance(node, ast.ImportFrom)
            and node.module == "common.pivoted_cholesky"
            for alias in node.names
        }
        assert "make_sharded_pivoted_cholesky_select" in imports, (
            f"{caller} bypasses the common pivoted-Cholesky owner"
        )


def test_the_upward_exceptions_are_all_still_needed(sources):
    """The ratchet again: no exception outlives the edge it excuses."""
    live = {(m, t) for _, _, m, t, _, _ in upward_edges(sources)}
    excused = set(_L3_UPWARD_EXCEPTIONS) | set(_L2_UPWARD_EXCEPTIONS)
    stale = sorted(excused - live)
    assert not stale, (
        f"these upward-import exceptions describe edges that no longer "
        f"exist — delete them: {stale}")


def test_the_upward_edge_scan_can_fail(sources):
    """CONTROL VARIANT for rule 3.

    Seeded with a REAL pair from this tree, so it cannot pass by testing a
    fiction: ``common.collectives`` is L3 and ``gw.gw_config`` is L1, and the
    scanner must call that an upward edge from a lazy, function-scope import
    — which is how every one of the four live ones is written.
    """
    assert layer_of("common.collectives") == "L3"
    assert layer_of("gw.gw_config") == "L1"
    fake = dict(sources)
    fake["common.collectives"] = (
        "def f():\n    from gw.gw_config import read_lorrax_input\n")
    edges = [(m, t) for _, _, m, t, _, _ in upward_edges(fake)]
    assert ("common.collectives", "gw.gw_config") in edges, (
        f"the upward-edge scan does not see an L3 module importing an L1 "
        f"one from inside a function: {edges}")


def test_the_service_api_carve_out_is_narrow(sources):
    """CONTROL VARIANT for the carve-out in :func:`upward_edges`.

    A skip is a hole until something proves where its edges are.  Three
    facts, on the REAL modules the extraction created:

    1. ``centroid.kmeans_isdf`` (L2) importing the ``symmetry_maps`` PUBLIC API
       (L1 by the default, and correctly so) is not an upward edge.
    2. The SUBMODULE spelling of the same import IS still seen — by rule 6,
       which is the rule that owns it.  So the carve-out forgives reaching
       the public API, never reaching past it.
    3. An in-tree L2->L1 edge in the same file is still flagged, so the
       carve-out is a service-API exemption and not a kmeans_isdf one.
    """
    assert layer_of("symmetry_maps") == "L1"       # physics, not substrate
    assert layer_of("centroid.kmeans_isdf") == "L2"
    assert "symmetry_maps" in _SERVICE_APIS

    live = [(m, t) for _, _, m, t, _, _ in upward_edges(sources)]
    assert ("centroid.kmeans_isdf", "symmetry_maps") not in live

    # Visited by the 2026-08-08 rename sweep and deliberately unchanged:
    # ``canonicalize_orbit`` is one of the thirteen names the survey ruled
    # KEEP (pure mathematics, correctly named), so the literal below still
    # names a live export.  It is recorded here because the name appears
    # as SOURCE TEXT the ratchet parses, where a rename tool would not
    # have seen it — the next sweep should re-check it rather than assume.
    past = scan_service_api(
        "def f():\n    from symmetry_maps.orbit_syms import "
        "canonicalize_orbit\n",
        "centroid.kmeans_isdf", "symmetry_maps",
        service_submodules(sources, "symmetry_maps"),
        api_names(sources, "symmetry_maps"))
    assert past == [("symmetry_maps.orbit_syms", 2)], past

    fake = dict(sources)
    fake["centroid.kmeans_isdf"] = (
        "def f():\n    from psp.dft_operators import apply_H_k_from_G\n")
    edges = [(m, t) for _, _, m, t, _, _ in upward_edges(fake)]
    assert ("centroid.kmeans_isdf", "psp.dft_operators") in edges, edges


def test_the_upward_edge_scan_sees_package_relative_imports(sources):
    """CONTROL VARIANT for :func:`_absolute_target`'s package case.

    ``from .x import y`` inside a package ``__init__.py`` means ``pkg.x``.  A
    resolver that drops a component instead yields a bare ``x``, which matches
    no module in the tree, so :func:`upward_edges` skips the edge ENTIRELY.
    That was true here until 2026-08-06 for all 34 such imports in the 24
    package ``__init__.py`` files under ``src/`` — ``runtime/__init__.py``'s
    two startup siblings among them.

    The seed is the shape that actually happens, not a fiction: a new file
    under ``runtime/`` that nobody added to the map DEFAULTS TO L1 (§0), and
    ``runtime`` reaches its siblings relatively.  Both of the upward edges
    fixed on 2026-08-06 arose exactly this way.
    """
    assert layer_of("runtime") == "L3"
    assert layer_of("runtime.deck_reader") == "L1", (
        "an unmapped runtime submodule must default to L1, or this twin is "
        "asserting nothing")
    fake = dict(sources)
    fake["runtime"] = "from .deck_reader import read_deck\n"
    fake["runtime.deck_reader"] = "read_deck = None\n"
    edges = [(m, t) for _, _, m, t, _, _ in upward_edges(fake)]
    assert ("runtime", "runtime.deck_reader") in edges, (
        f"a package-relative import inside an __init__.py is invisible to "
        f"rule 3: {edges}")


def test_the_upward_edge_scan_ignores_downhill_imports(sources):
    """...and a downhill import must not be reported, or nobody reads it."""
    fake = dict(sources)
    fake["gw.gw_jax"] = (
        "from common.collectives import prepare_mesh\n"
        "from solvers.davidson import davidson\n"
        "from runtime import bootstrap\n")
    edges = [(m, t) for _, _, m, t, _, _ in upward_edges(fake)
             if m == "gw.gw_jax"]
    assert edges == [], f"downhill imports reported as violations: {edges}"


# ===========================================================================
# 5.  RULE 4 — only the substrate builds a mesh
# ===========================================================================
#
# 21 production ``Mesh(`` sites in five mutually incompatible dialects, as of
# 2026-07-30.  Three of them built ``Mesh(jax.devices()[:1].reshape(1,1))`` —
# process 0's device on EVERY rank — which the addressability guard in
# ``collectives`` now names as "the usual cause" of a bare ``StopIteration``
# at P>1.  The hazard had been written down twice before it propagated to
# three more files.  This is the rule that stops the sixth dialect.

_MESH_OWNERS = {
    "common.collectives",     # resolve_mesh + single_device_mesh: THE two
    "runtime",                # RuntimeStack.reshape, which then calls
                              # prepare_mesh on the result
    # ``create_mesh_xy`` — the ONLY other one left, and it is not a dialect,
    # it is a contract: it builds the mesh AND warms the impl=mpi
    # communicator cliques, without which the TDA Lanczos dies on every rank
    # at P=16 (32 refusals, job 7881216; 0 with it), plus the
    # process_allgather clique (4 of 4 cells at P=16, job 7882523).  Folding
    # it into ``prepare_mesh`` is the open warm-up-contract decision, and
    # doing it by deleting the call site is how the refusals come back.
    # That deferral is now load-bearing, not merely postponed (owner ruling
    # wanted): it is the whole reason ``create_mesh_xy_from_flags``'s omitted
    # arm must route through ``create_mesh_2d()`` rather than a bare
    # ``resolve_mesh()`` — a bare resolve returns the right object with
    # neither warm-up — and it is why the BSE family cannot adopt
    # ``gw/downfold_cli.py``'s ``RUNTIME.reshape`` shape instead.
    # Since 2026-08-27 the direct-construction arm is reachable only when a
    # caller hands it an explicit device list: a shape must consume the list
    # it is given, so the default path (devices=None) always lands on the
    # canonical-mesh branch.  ``_BSE_MESH_OWNER`` in section 5b asserts the
    # same fact for src/bse/ against a literal rather than against this
    # editable set.
    "bse.bse_ring_comm",
    # GATE 10 must build a 1x1 mesh over ``jax.devices("cpu")`` INSIDE a
    # process whose default backend is CUDA — that inversion is the thing the
    # gate exists to probe (a CUDA process doing host phdf5 IO).  Both
    # sanctioned constructors resolve the DEFAULT backend, so each would hand
    # this process its GPU: ``single_device_mesh()`` is
    # ``jax.local_devices()[:1]`` and ``resolve_mesh`` squares over
    # ``jax.devices()``.  A build gate is also not runtime code — it runs
    # single-process under ``verify_ffi_build``, so the one-object-per-process
    # jit-cache contract those helpers protect is not in play.
    "ffi.cpp.gate_one_odr",
    # The deck doctor is another live-provider probe, not a science mesh.  It
    # intentionally builds a one-device mesh so ``distrib_la`` can validate
    # the requested handlers before the real P=4 launch; the production mesh
    # helpers would resolve the launch's default science topology instead.
    "lxkit.deck_doctor",
}


def test_only_the_substrate_constructs_a_mesh(sources):
    offenders = {}
    for mod, src in sources.items():
        if layer_of(mod) == "X" or mod in _MESH_OWNERS:
            continue
        lines = scan_mesh_construction(src)
        if lines:
            offenders[mod] = lines
    assert not offenders, (
        f"these build their own Mesh: {offenders}.  Call "
        f"common.collectives.prepare_mesh (mesh + warm-up) or resolve_mesh "
        f"(mesh only).  ``jax.devices()[:1]`` is process 0's device on every "
        f"rank; ``single_device_mesh()`` is the one you want.")


def test_the_mesh_owners_all_still_build_one(sources):
    """The ratchet: an owner that stopped constructing is no longer an owner."""
    idle = sorted(m for m in _MESH_OWNERS
                  if not scan_mesh_construction(sources[m]))
    assert not idle, (
        f"{idle} are sanctioned mesh owners but construct none — remove them "
        f"from _MESH_OWNERS so the next module cannot inherit the licence")


def test_the_mesh_scan_can_fail():
    """CONTROL VARIANT for rule 4, including the attribute and asname spellings.

    The asname snippets scanned CLEAN before their fixes (measured: the
    ``jax.sharding`` pair returned ``[]`` on the pre-fix checker at a6c57166,
    and the ``jax._src.mesh`` one still returned ``[]`` after the first fix,
    which filtered on the module string).  Renaming at import was not the
    only static spelling the scan missed: assignment rebinding
    (``M2 = Mesh; M2(d, ())``) also scans clean, and still does — it is
    documented as out of scope in :func:`scan_mesh_construction`, not
    covered here.
    """
    for src in ("m = Mesh(devs.reshape(2, 2), ('x', 'y'))\n",
                "m = jax.sharding.Mesh(d, ('x','y'))\n",
                "def f():\n    return Mesh(np.asarray(jax.devices()[:1]), ())\n",
                "from jax.sharding import Mesh as _M\nm = _M(d, ('x','y'))\n",
                "from jax._src.mesh import Mesh as _M\nm = _M(d, ('x','y'))\n",
                "def f(d):\n"
                "    from jax.sharding import Mesh as MM\n"
                "    return MM(d, ('x','y'))\n"):
        assert scan_mesh_construction(src), (
            f"the mesh scan does not detect a construction in {src!r}")
    assert scan_mesh_construction("mesh = prepare_mesh()\nx = mesh.shape\n") == [], (
        "the mesh scan flags a mesh USE; only construction is banned")
    assert scan_mesh_construction(
        "from jax.sharding import NamedSharding as _M\ns = _M(m, spec)\n"
    ) == [], (
        "the mesh scan flags an alias of a DIFFERENT jax.sharding name; "
        "only Mesh aliases count")


# ===========================================================================
# 5b.  RULE 4, sharpened for the BSE family — one mesh, and no 1x1 default
# ===========================================================================
#
# Rule 4 above is enforced against ``_MESH_OWNERS``, an editable set: adding a
# module to it is a two-line change that makes the gate pass.  For the BSE
# family the owner is a fact, not a licence — ``bse_ring_comm`` is the only
# module in ``src/bse/`` that may construct a Mesh — so it is asserted here
# against a literal, where widening it means editing the assertion itself.
#
# The second rule below is the one this bundle exists for, and rule 4 cannot
# see it: a driver does not need to say ``Mesh(`` to end up on the wrong mesh.
# Until 2026-08-27 the bse-family drivers declared ``--px``/``--py`` with
# ``default=1`` — ``bse_jax``, ``bse_gmres``, ``bse_w_exact``,
# ``exciton_bands`` and a since-deleted pseudopole driver, two each —
# so a run with no flags asked the (correct, shared) factory for
# a 1x1 — the whole BSE on one device of a four-GPU node, while the startup
# report announced 2x2; at P>1 the same default builds over
# ``jax.devices()[:1]``, process 0's device on every rank.  Measured on the
# pre-fix tree in a four-device process (``JAX_PLATFORMS=cpu
# XLA_FLAGS=--xla_force_host_platform_device_count=4``): startup mesh (2, 2),
# ``create_mesh_xy(1, 1)`` -> shape (1, 1) over device [0], ``is
# RUNTIME.mesh`` False, every ``make_bse_shardings`` entry embedding the twin.
# The fix makes omission mean "the run's mesh"
# (``bse_ring_comm.create_mesh_xy_from_flags``), so the argparse default is the
# thing that has to stay right — and the default is therefore what this gate
# reads.  ``default=None`` is the spelling ``gw/downfold_cli.py`` already uses.

#: The one module in ``src/bse/`` allowed to construct a ``Mesh``.
_BSE_MESH_OWNER = "bse.bse_ring_comm"


def scan_px_py_defaults(source: str):
    """Every ``add_argument("--px"/"--py", ...)``. ``[(line, flag, default)]``.

    ``default`` is the unparsed source of the ``default=`` keyword, or
    ``"<absent>"`` when there is none (argparse's own default is ``None``,
    which is the wanted behaviour, so absence passes).  AST, not prose: a
    comment arguing about the default is not the default.
    """
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else (
            fn.id if isinstance(fn, ast.Name) else None)
        if name != "add_argument":
            continue
        flags = [a.value for a in node.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        flag = next((f for f in flags if f in ("--px", "--py")), None)
        if flag is None:
            continue
        default = "<absent>"
        for kw in node.keywords:
            if kw.arg == "default":
                default = ast.unparse(kw.value)
                break
        out.append((node.lineno, flag, default))
    return sorted(out)


def _bse_modules(sources):
    return sorted(m for m in sources if m.split(".")[0] == "bse")


def test_the_bse_family_builds_no_second_mesh(sources):
    """``src/bse/`` constructs a ``Mesh`` in exactly one file."""
    mods = _bse_modules(sources)
    assert len(mods) >= 10 and _BSE_MESH_OWNER in mods, (
        f"the scan saw {len(mods)} bse modules ({mods}) — it must see the "
        f"package, or this gate passes vacuously")
    offenders = {m: scan_mesh_construction(sources[m])
                 for m in mods if m != _BSE_MESH_OWNER
                 and scan_mesh_construction(sources[m])}
    assert not offenders, (
        f"these build their own Mesh inside src/bse/: {offenders}.  The BSE "
        f"mesh has ONE factory ({_BSE_MESH_OWNER}.create_mesh_xy) because it "
        f"is also where the impl=mpi clique warm-up and the process_allgather "
        f"warm-up live; a second Mesh is a second set of communicators, a "
        f"second copy of every shape-keyed jit cache, and — measured — 32 "
        f"refusals at P=16 (job 7881216).  Call create_mesh_xy_from_flags "
        f"(--px/--py), create_mesh_2d (the run's mesh) or "
        f"collectives.single_device_mesh (process-local 1x1).")


def test_the_bse_mesh_owner_still_owns_one(sources):
    """Control: if the factory moved, the gate above would pass on an empty
    scan and nobody would notice."""
    assert scan_mesh_construction(sources[_BSE_MESH_OWNER]), (
        f"{_BSE_MESH_OWNER} constructs no Mesh — the factory moved, and the "
        f"gate above is now asserting nothing about the file that matters")


def test_no_bse_driver_defaults_its_mesh_shape(sources):
    """``--px``/``--py`` omitted must mean the run's mesh, never 1x1."""
    seen, bad = [], []
    for mod in _bse_modules(sources):
        for line, flag, default in scan_px_py_defaults(sources[mod]):
            seen.append((mod, flag))
            if default not in ("None", "<absent>"):
                bad.append((mod, line, flag, default))
    # Exact, not a floor.  At ``>= 4`` two declarations could vanish with the
    # gate still green — a driver losing its --px/--py silently reverts to
    # whatever its main() does with the missing attribute, which is the class
    # of defect this section exists for.  Two drivers x two flags = 4
    # (``bse_feast`` retired 2026-11-27, ``bse_kpm`` 2026-12-01, and
    # ``bse_w_exact`` unregistered CLI tail removed 2026-12-15); if another
    # driver is added, edit this literal deliberately (rule: prefer
    # the sufficient check over the merely necessary one).
    assert len(seen) == 4, (
        f"{len(seen)} --px/--py declarations found in src/bse/, expected 4 "
        f"(two drivers x two flags): {seen}.  Either a driver stopped "
        f"declaring its mesh flags, or one was added and this literal is "
        f"stale — both need a human, neither is a pass")
    assert not bad, (
        f"these give --px/--py a shape default: {bad}.  Omitted means the "
        f"job's canonical square mesh (bse_ring_comm.create_mesh_xy_from_"
        f"flags); a numeric default silently runs a four-GPU node on one "
        f"device and strands every rank >= 1 at P>1.  Use default=None, as "
        f"gw/downfold_cli.py does.")


def test_the_px_py_default_scan_can_fail():
    """CONTROL VARIANT for both spellings of the defect it exists to catch."""
    bad = ('p.add_argument("--px", type=int, default=1)\n'
           'p.add_argument("--py", type=int, default=1)\n')
    assert [d for _, _, d in scan_px_py_defaults(bad)] == ["1", "1"], (
        "the scan does not read a numeric --px/--py default")
    ok = ('ap.add_argument("--px", type=int, default=None, help="rows")\n'
          'ap.add_argument("--py", type=int)\n')
    assert [d for _, _, d in scan_px_py_defaults(ok)] == ["None", "<absent>"], (
        "the scan misreads an explicit None or an absent default")
    assert scan_px_py_defaults('p.add_argument("--pxx", default=1)\n') == [], (
        "the scan matches a flag that merely starts with --px")
    assert scan_px_py_defaults('# px defaults to 1 here\nx = 1\n') == [], (
        "the scan reads prose: a comment about a default is not a default")


# ===========================================================================
# 6.  RULE 5 — only an entry point writes the environment at import time
# ===========================================================================
#
# jax reads its environment when IT is imported, so a ``setdefault`` is only
# meaningful before that — which is exactly why it keeps being written at the
# top of files.  ``runtime.set_default_env`` is the one place that is allowed
# to make that choice, plus the CLIs that are also standalone scripts and say
# so.  A LIBRARY doing it changes the run for anyone who merely names it.

_MODULE_SCOPE_ENV_WRITE_EXCEPTIONS = {
    # A package ``__init__`` setting jax x64 for ``import gw.<anything>``.
    # Argued in place at :5-18 and shown to be inert for both drivers (they
    # call bootstrap() and then jax.config.update explicitly); kept for the
    # import paths with no bootstrap at all.  Low value to remove, nonzero
    # risk, and the reasoning is already written down.
    "gw": {"JAX_ENABLE_X64"},
    # ``MPLBACKEND=Agg`` before any matplotlib import, because the container
    # has no interactive backend.  Not a compute knob and not jax; a plotting
    # helper choosing a headless renderer is the correct owner of that.
    "centroid.kmeans_plot": {"MPLBACKEND"},
    # See _L2_ENV_EXCEPTIONS: same line, and it fails rule 2 as well.
    "mixing.acceleration": {"JAX_ENABLE_X64"},
}


def test_only_entry_points_write_the_environment_at_import(sources):
    offenders = {}
    for mod, src in sources.items():
        if layer_of(mod) == "X":
            continue
        if mod == "runtime" or mod.startswith("runtime."):
            continue                      # the module whose job this is
        if has_main_block(src):
            continue                      # a declared entry point
        keys = {k for k, _ in scan_module_scope_env_writes(src)}
        keys -= _MODULE_SCOPE_ENV_WRITE_EXCEPTIONS.get(mod, set())
        if keys:
            offenders[mod] = sorted(keys)
    assert not offenders, (
        f"these set environment variables just by being imported, and are "
        f"not entry points: {offenders}.  runtime.set_default_env is the one "
        f"place that decides which variables LORRAX ships.")


def test_the_module_scope_env_write_exceptions_are_still_needed(sources):
    stale = {}
    for mod, keys in _MODULE_SCOPE_ENV_WRITE_EXCEPTIONS.items():
        assert mod in sources, f"{mod} is excepted here but does not exist"
        live = {k for k, _ in scan_module_scope_env_writes(sources[mod])}
        gone = sorted(keys - live)
        if gone:
            stale[mod] = gone
    assert not stale, f"delete these dead exceptions: {stale}"


def test_the_module_scope_env_write_scan_can_fail():
    """CONTROL VARIANT for rule 5 — and it must NOT fire on a write inside a def."""
    assert scan_module_scope_env_writes(
        "import os\nos.environ.setdefault('X', '1')\n") == [("X", 2)]
    assert scan_module_scope_env_writes(
        "import os\nif True:\n    os.environ['Y'] = '2'\n") == [("Y", 3)]
    assert scan_module_scope_env_writes(
        "import os\ndef f():\n    os.environ['Z'] = '3'\n") == [], (
        "a write inside a function is a caller's runtime choice and must not "
        "be reported; reporting it would make the rule unenforceable")


# ===========================================================================
# 7.  Map hygiene — the classification itself cannot rot
# ===========================================================================

def test_every_module_in_the_map_exists(sources):
    """A renamed module must not leave a phantom assignment behind."""
    named = set(_L3_MODULES) | set(_L2_MODULES)
    missing = sorted(named - set(sources))
    assert not missing, (
        f"the layer map names modules that no longer exist: {missing}")


def test_every_package_in_the_map_exists(sources):
    """The PACKAGE half of the same ratchet, which did not exist.

    ``test_every_module_in_the_map_exists`` checks ``_L*_MODULES`` only, so
    ``_L3_PACKAGES = ("ffi",)`` could go dead-no-op the day ``src/ffi``
    leaves and nothing would say so — a whole level's worth of files
    silently reverting to the L1 default, which is the most permissive
    level there is.  A package entry is a claim that the package is there.
    """
    pkgs = packages_in(sources)
    for level, names in (("L3", _L3_PACKAGES), ("L2", _L2_PACKAGES)):
        missing = sorted(n for n in names if n not in pkgs)
        assert not missing, (
            f"{level} names package(s) {missing} that are not packages in "
            f"this tree.  Either the package moved (update the entry) or it "
            f"is gone (delete it) — leaving it makes the level a no-op.")


# ===========================================================================
# 8.  RULE 6 — lorrax imports a service through its PUBLIC API (its top-level package), and nothing else
# ===========================================================================
#
# The charter's standalone criterion, made measurable: "Lorrax imports a
# service ONLY through its public API module.  Measurable criterion per service:
# direct-dependency import edges from lorrax -> 0 outside public APIs."  Nothing
# counted them before this rule.
#
# The public API of a service is its TOP-LEVEL package.  ``import distrib_la`` and
# ``from distrib_la import plan`` are the contract; ``import
# distrib_la.plan``, ``from distrib_la.plan import plan`` and ``from
# distrib_la import loader`` reach past it — and a reach past the public API is
# how a service stops being replaceable, because the thing on the other side
# is no longer the API anybody agreed to.
#
# THE EXEMPTIONS ARE THE REPLUMB CHECKLIST.  Every entry is a module that
# exists only to be deleted; the count can go down and the ratchet below
# fails if an entry stops describing something real.

#: Service top-level package -> the name its public API is spelled.  (Identity
#: today; a service whose public API is a submodule would say so here.)
#:
#: ``zeta_loader`` joined on 2026-08-07 with its extraction.  Its shim,
#: ``src/file_io/zeta_loader.py``, does NOT appear in the exception table
#: below and must not: it re-exports ``ZetaLoader`` off the top-level
#: package, which is the public API, so it is not a past-the-API edge and
#: ``test_the_service_api_exceptions_are_all_still_needed`` would fail on
#: an entry claiming otherwise.
#:
#: ``vcoul`` joined 2026-08-07.  Its shims — ``gw.compute_vcoul``,
#: ``gw.coulomb.*``, ``gw.vcoul``,
#: ``file_io.read_bgw_vcoul``, ``common.coulomb_sphere`` — all say ``import
#: vcoul`` / ``from vcoul import <public name>`` and none reaches a
#: submodule, so vcoul needs NO row in ``_SERVICE_API_EXCEPTIONS`` below.
#: That is the point of putting ``_minibz_kernel_bare`` on the public API despite
#: the underscore: it has real cross-package consumers, and a shim reaching ``vcoul.minibz`` for one of
#: them would have been this rule's first new violation since the replumb.
#: ``minimax`` joined 2026-08-08 with the sixth extraction, and it joined
#: with NO shim and NO row below.  ``gw.minimax_screening`` — the module's
#: one production importer, then and now — says ``import minimax as _mm``
#: and reaches only ``serve`` / ``Quadrature`` / the refusal types, all of
#: which are top-level names.  The offline solver half (``G_hgl``,
#: ``crossing_grids``, …) is on the public API too, behind a PEP-562 lazy
#: ``__getattr__``, precisely so that the generator tool and the
#: certification tier can have those names without anybody writing
#: ``from minimax.solver import ...`` — which would have been this rule's
#: first new violation since the replumb.
_SERVICE_APIS = {"lxkit": "lxkit", "distrib_la": "distrib_la",
                  "wfn_loader": "wfn_loader", "zeta_loader": "zeta_loader",
                  "symmetry_maps": "symmetry_maps", "vcoul": "vcoul",
                  "minimax": "minimax"}

#: ``src/`` module -> how many past-the-API edges it is allowed.  These are
#: the transitional re-export shims.
#:
#: WAS 45 EDGES ACROSS 9 MODULES before the replumb (step 3).  Six of the
#: nine are deleted: ``ffi.linalg.{plan,resolve,dispatch,_slate,_scalapack}``
#: (3 + 12 + 2 + 12 + 6) and ``common.cholesky_2d`` (3), with the
#: ``ffi.slate`` and ``ffi.scalapack`` re-export PACKAGES that reached them.
#: Every consumer imports the top-level ``distrib_la`` public API now, which this
#: rule does not count because it is not a violation.
#:
#: THE LAST SEVEN ARE GONE.  ``ffi.cusolvermp`` (a re-export shim) and
#: ``ffi.cublasmp`` (its one reacher) were deleted on 2026-09-30 once the
#: distrib_la benches imported ``distrib_la._cusolvermp`` directly and no
#: caller remained.
#:
#: 7 -> 10 AT THE symmetry_maps EXTRACTION.  Three forwarding shims, one
#: past-the-API edge each: ``from symmetry_maps import <submodule> as
#: _impl``, which is what makes their PEP 562 ``__getattr__`` able to
#: forward the PRIVATE names (``_I_SIGMA_Y``, ``_star_conj_flags``,
#: ``TOL_TRS``, ``_CACHE``, …) that tests, ``misc/`` and uncollected gates
#: still take from the old paths.  Their public re-exports come through the
#: public API and are not counted, because they are not violations.
#:
#: THE GATE, NAMED: all three are deleted by the phase-wide cleanup commit
#: after all four wave-1 branches land (WAVE1_BRIEF ruling 2).  Unlike
#: distrib_la, whose own replumb deleted its shims, wave-1 services are
#: cross-consumed by files on sibling branches, so the deletion is one
#: commit after the owner merges all four.  Until then these three budgets
#: are 1 apiece and cannot grow: a shim's job is to forward, not to
#: acquire reasons to exist.
#: THE THREE symmetry_maps ROWS ARE GONE, and their absence is the record
#: that the phase-wide shim deletion actually happened.  ``common.symmetry_maps``,
#: ``common.density_symmetry_check`` and ``centroid.orbit_syms`` were
#: ``__getattr__``-forwarding shims that reached past the public API to keep the
#: service's private names resolving at the old paths; all three were
#: deleted at the 2026-08-08 landing and this ratchet is what noticed --
#: it failed with "these modules no longer reach past a service API --
#: delete the exception, and probably the module" the moment they went.
#: An exception table that outlives its shims is how a replumb gets
#: declared finished while the old paths are still there.
_SERVICE_API_EXCEPTIONS: dict = {}


def service_submodules(sources, service: str) -> set:
    """Leaf names directly under ``service`` that are MODULES.

    Needed because ``from distrib_la import plan`` is ambiguous in the AST:
    ``plan`` is both a submodule and a name the public API re-exports, and the
    public API's binding is what an importer actually gets.  So a name is a
    past-the-API reach only if it is a submodule the public API does NOT
    re-export.
    """
    n = len(service) + 1
    return {m[n:] for m in sources
            if m.startswith(service + ".") and "." not in m[n:]}


def api_names(sources, service: str) -> set:
    """The strings in the service API's ``__all__``.

    Read from the AST, not by importing: this suite must keep running on
    any interpreter that can parse the tree, with no jax and no service
    installed.
    """
    src = sources.get(service)
    if src is None:
        return set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__"
                for t in node.targets):
            try:
                return set(ast.literal_eval(node.value))
            except Exception:                                # noqa: BLE001
                return set()
    return set()


def scan_service_api(source: str, mod: str, service: str,
                      submodules, api, is_pkg: bool = False):
    """Imports of ``service`` that go PAST its public API. ``[(spelling, line)]``.

    Three spellings, because the tree can write three:
    ``import svc.sub`` / ``from svc.sub import x`` / ``from svc import
    <submodule>``.  The last one is the one a hurried replumb writes.
    """
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(service + "."):
                    hits.append((a.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            tgt = _absolute_target(node, mod, is_pkg)
            if tgt.startswith(service + "."):
                hits.append((tgt, node.lineno))
            elif tgt == service:
                for a in node.names:
                    if a.name in submodules and a.name not in api:
                        hits.append((service + "." + a.name, node.lineno))
    return sorted(hits, key=lambda h: h[1])


def _api_violations(sources):
    """``{src module: [(spelling, line), …]}`` for every past-the-API edge."""
    pkgs = packages_in(sources)
    lorrax = modules_under_src(sources)
    per_service = {svc: (service_submodules(sources, svc),
                         api_names(sources, api))
                   for svc, api in _SERVICE_APIS.items()}
    out = {}
    for mod in sorted(lorrax):
        hits = []
        for svc, (subs, api) in per_service.items():
            hits += scan_service_api(sources[mod], mod, svc, subs, api,
                                      mod in pkgs)
        if hits:
            out[mod] = sorted(hits, key=lambda h: h[1])
    return out


def test_lorrax_reaches_a_service_only_through_its_api(sources):
    bad = {m: h for m, h in _api_violations(sources).items()
           if m not in _SERVICE_API_EXCEPTIONS}
    assert not bad, (
        f"these src/ modules import past a service's public API: {bad}.  A service "
        f"is imported by its TOP-LEVEL package only ("
        f"{', '.join(sorted(_SERVICE_APIS))}); reaching a submodule is what "
        f"stops it being replaceable.")
    over = {m: (len(h), _SERVICE_API_EXCEPTIONS[m])
            for m, h in _api_violations(sources).items()
            if m in _SERVICE_API_EXCEPTIONS
            and len(h) > _SERVICE_API_EXCEPTIONS[m]}
    assert not over, (
        f"a transitional shim grew new past-the-API edges — the exception "
        f"was for the count on the left, not for the direction: {over}")


def test_the_service_api_exceptions_are_all_still_needed(sources):
    """The ratchet.  A shim that stopped reaching past the public API is a shim
    that can be deleted, and this is where that is noticed."""
    live = _api_violations(sources)
    stale = sorted(set(_SERVICE_API_EXCEPTIONS) - set(live))
    assert not stale, (
        f"these modules no longer reach past a service API — delete the "
        f"exception, and probably the module: {stale}")
    loose = {m: (len(live[m]), n) for m, n in _SERVICE_API_EXCEPTIONS.items()
             if m in live and len(live[m]) < n}
    assert not loose, (
        f"budgets above the real count are a licence to regress; lower them "
        f"and keep the win: {loose}")


def test_the_retired_shim_modules_are_gone(sources):
    """DELETED, not merely unreachable.

    The replumb's own gate, in the form its subjects asked for: every one
    of these modules carried "DELETING THIS PACKAGE IS THE REPLUMB-COMPLETE
    GATE" or "Deletion is the replumb-complete gate" in its docstring.  A
    re-export shim that nothing imports is not harmless -- it is a second
    spelling of the public API that still works, so the next call site can be
    written against it and the layering rule above will not fire, because
    a shim importing past the public API is exactly what the exception list
    forgives.  The only enforceable end state is absence.

    Checked against the AST source map rather than by importing, so this
    stays runnable with no jax and no service installed.

    RED ARM: ``test_the_service_api_exceptions_are_all_still_needed`` is
    the other direction -- it fails if one of the three SURVIVING
    exceptions stops describing something real.  Between them a module
    cannot be quietly resurrected or quietly abandoned.
    """
    retired = (
        "ffi.linalg", "ffi.linalg.plan", "ffi.linalg.resolve",
        "ffi.linalg.dispatch", "ffi.linalg._slate", "ffi.linalg._scalapack",
        "ffi.slate", "ffi.slate.batched", "ffi.slate.cholesky",
        "ffi.slate.context", "ffi.slate.eigh", "ffi.slate.trsm",
        "ffi.scalapack", "ffi.scalapack.eigh", "ffi.scalapack.solve_lu",
        "common.cholesky_2d",
    )
    alive = sorted(m for m in retired if m in sources)
    assert not alive, (
        f"these re-export shims were deleted by the replumb and are back: "
        f"{alive}.  Each one is a second spelling of a service API; the "
        f"public API is the package (import distrib_la), and nothing else.")


def test_the_service_api_scan_can_fail(sources):
    """CONTROL VARIANT for rule 6, over all three spellings the tree can write —
    seeded with REAL names, so it cannot pass by testing a fiction."""
    subs = service_submodules(sources, "distrib_la")
    api = api_names(sources, "distrib_la")
    assert "loader" in subs and "loader" not in api, (
        "this twin needs a real distrib_la submodule that the public API does NOT "
        "re-export; 'loader' stopped being one")
    assert "plan" in subs and "plan" in api, (
        "this twin needs a name that is BOTH a submodule and a public API export, "
        "or the third spelling's carve-out is untested")
    cases = [
        ("import distrib_la.loader\n",                "distrib_la.loader"),
        ("from distrib_la.plan import plan\n",        "distrib_la.plan"),
        ("from distrib_la import loader\n",           "distrib_la.loader"),
        ("def f():\n    from distrib_la import _scalapack\n", "distrib_la._scalapack"),
    ]
    for src, expected in cases:
        hits = scan_service_api(src, "m", "distrib_la", subs, api)
        assert hits and hits[0][0] == expected, (
            f"the service-API scan does not detect {expected!r} in {src!r} "
            f"— it found {hits}")


def test_the_service_api_scan_does_not_cry_wolf(sources):
    """...and the PUBLIC API itself must stay quiet, or the rule is unusable."""
    subs = service_submodules(sources, "distrib_la")
    api = api_names(sources, "distrib_la")
    ok = ("import distrib_la\n"
          "from distrib_la import plan, Plan, factor, solve, BACKEND_CHOICES\n"
          "p = plan('eigh', mesh)\n")
    assert scan_service_api(ok, "m", "distrib_la", subs, api) == [], (
        "the service-API scan flags the public API itself; the gate would be "
        "turned off")


def test_the_wfn_loader_api_scan_can_fail(sources):
    """CONTROL VARIANT for rule 6 over the SECOND extracted service.

    A per-service twin, not a second copy of the same one: the rule is
    parameterized by ``_SERVICE_APIS`` and each service supplies its own
    real submodule names, so a twin seeded from distrib_la says nothing
    about whether ``wfn_loader`` was wired into the map at all.  The
    ``subs`` assertion below is what makes that concrete — it fails if the
    service is absent, renamed, or reduced to a single-module package with
    nothing behind its public API.

    ``wfn_loader`` has no name that is BOTH a submodule and a public API export
    (distrib_la's ``plan`` is), so the third spelling is seeded with a
    plain submodule and the ambiguous case stays covered by the
    distrib_la twin above, which is the one that has it.
    """
    subs = service_submodules(sources, "wfn_loader")
    api = api_names(sources, "wfn_loader")
    assert "loader" in subs and "loader" not in api, (
        "this twin needs a real wfn_loader submodule that the public API does "
        "NOT re-export; 'loader' stopped being one")
    assert "WfnLoader" in api, (
        "the wfn_loader public API exports no WfnLoader — either the service is "
        "gone or its __all__ stopped being readable from the AST, and in "
        "both cases the carve-out below tests nothing")
    cases = [
        ("import wfn_loader.loader\n",                    "wfn_loader.loader"),
        ("from wfn_loader.loader import WfnLoader\n",     "wfn_loader.loader"),
        ("from wfn_loader import loader\n",               "wfn_loader.loader"),
        ("def f():\n    from wfn_loader import _collectives\n",
         "wfn_loader._collectives"),
    ]
    for src, expected in cases:
        hits = scan_service_api(src, "m", "wfn_loader", subs, api)
        assert hits and hits[0][0] == expected, (
            f"the service-API scan does not detect {expected!r} in {src!r} "
            f"— it found {hits}")


def test_the_wfn_loader_api_scan_does_not_cry_wolf(sources):
    """...and the shim that KEEPS the old spelling alive must stay quiet.

    ``src/file_io/wfn_loader.py`` is a transitional re-export shim whose
    whole body is the second line below, underscored helper names
    included.  If those read as past-the-API reaches the rule fires on
    the one module written specifically to obey it, and the gate gets an
    exception entry it does not need — which is how ``_SERVICE_API_
    EXCEPTIONS`` stops being a replumb checklist.
    """
    subs = service_submodules(sources, "wfn_loader")
    api = api_names(sources, "wfn_loader")
    ok = ("import wfn_loader\n"
          "from wfn_loader import WfnLoader, KSpec, "
          "_phdf5_unfold_kernel\n"
          "w = WfnLoader(path)\n")
    assert scan_service_api(ok, "m", "wfn_loader", subs, api) == [], (
        "the service-API scan flags the public API itself; the gate would be "
        "turned off")


def test_no_module_is_in_two_levels():
    both = sorted(_L3_MODULES & _L2_MODULES)
    assert not both, both
    for pkg in _L3_PACKAGES:
        assert pkg not in _L2_PACKAGES
    for mod in _L3_MODULES:
        assert mod.split(".")[0] not in _L2_PACKAGES, mod
    for mod in _L2_MODULES:
        assert mod.split(".")[0] not in _L3_PACKAGES, mod


def test_every_module_gets_a_level(sources):
    """No module may be unclassified — the default is L1 and that is a
    decision, not an accident."""
    for mod in sources:
        assert layer_of(mod) in ("L1", "L2", "L3", "X"), mod


def test_the_src_tree_grows_no_new_bench_drivers(sources):
    """The 26 exempt bench/smoke drivers moved to ``tests/bench/``
    (2026-07-31), taking their copy-pasted jax preambles — 104 of
    ``common/``'s 121 environment-read matches — with them.  This pins the
    exemption count at ZERO: a module under ``src/`` whose name has a bench
    shape would be exempt from every rule above, so none may exist.
    """
    found = sorted(m for m in sources if _is_standalone_driver(m))
    assert not found, (
        f"{len(found)} bench/test driver(s) under src/, must be 0: "
        f"{found}.  Bench drivers live in services/<svc>/bench/.")


def test_the_bench_driver_classifier_can_fail():
    """CONTROL VARIANT: the classifier must actually recognise the shapes it lists."""
    for name in ("common.slate_eigh_test", "common.eigh_benchmark",
                 "common.slate_chol_trsm_bench", "psp.tests.test_x",
                 "ffi.cusolvermp.profile_batched"):
        assert _is_standalone_driver(name), name
    for name in ("gw.gw_jax", "common.collectives", "solvers.davidson",
                 "bse.bse_jax", "common.contract_bands"):
        assert not _is_standalone_driver(name), (
            f"{name} would be exempted from every layering rule")


def test_the_three_levels_are_each_populated(sources):
    """A level with nothing in it means the map stopped being maintained."""
    counts = {}
    for mod in sources:
        counts[layer_of(mod)] = counts.get(layer_of(mod), 0) + 1
    for level in ("L1", "L2", "L3"):
        assert counts.get(level, 0) >= 4, (level, counts)


# ===========================================================================
# Standalone runner — ``python3 tools/lint/test_layering.py`` on any interpreter
# that can parse the tree (the point of a pure-AST suite).  pytest collection
# is unaffected: nothing below starts with ``test_``.
# ===========================================================================

def scan_refit_host_replication(source, mod):
    """Known production refit, LR and export fields retain device ownership.

    This is a focused ownership ratchet, not a general array type checker.
    Small q/energy/index metadata remains legal; the independent runtime
    controls also forbid host conversions while the real refit executes.
    """
    scopes = {
        "bse.vq_interp": {"refit_vq", "refit_ongrid_null"},
        "bse.exchange_path": {"exchange_tiles", "_host_tile"},
        "file_io.restart_bundle": {"read_coarse_interactions", "read_vq_payload"},
        "gw.v_q_g_flat": {"coulomb_gram_gflat", "_gflat_gram_program"},
        "gw.lr_channels": {"read_channel_rows", "begin", "finish", "_lr_programs"},
        "bse.bse_densify": {"_srlr_terms", "_unfold_lr_channels", "_add_rank_lr"},
        "bse.bsemat_export": {
            "_canonical_psi", "_psi_views", "_band_face", "_rotate_psi",
            "_gauge_unitaries", "htransform_window", "_parent_columns",
            "_unfold_to_keys", "head_columns", "head_split_keys", "gauge_map",
            "_direct_row", "_downfold_stage", "_export_context", "_write_output",
            "_q0_dipole_rows", "_row_programs"},
    }
    scopes["file_io.restart_bundle"].add("read_lr_channels")
    if mod not in scopes:
        return []
    tree = ast.parse(source)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update((a.asname or a.name.split('.')[0], a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            aliases.update((a.asname or a.name, (node.module or '')+'.'+a.name)
                           for a in node.names)

    def name(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return name(node.value)+'.'+node.attr
        return ''

    refit = {"full", "psi", "host", "replicate", "gflat_acc", "zt", "zeta_G",
             "Z", "ZG", "V", "V_ref", "V_new", "V_np", "pad", "A"}
    fields = {
        "gw.lr_channels": {"F", "F_run", "Fchi", "chiFh", "FchiW", "Ft", "chi0_q", "W_q"},
        "bse.bse_densify": {"Ft", "A", "A_c", "A_f", "W_q", "rows_full"},
        "bse.bsemat_export": {
            "psi", "psi_win", "psi_1", "psi_2", "psi_v", "psi_c", "psi_v_b", "psi_c_b",
            "psi_v_X", "psi_v_Y", "psi_c_X", "psi_c_Y", "psi_rmu_Y", "src_v", "src_c",
            "U", "Uc", "Uv", "U_file", "U_all", "T_x", "T_y", "T_h", "V_flat", "W_flat",
            "V_Sq", "W_Sq", "V_h", "W_h", "Vbar", "Wbar", "z_keys", "y_keys", "a_keys",
            "cols", "columns", "a_parent", "Lp", "Rp"},
    }
    conversions = {"numpy.asarray", "numpy.array", "numpy.zeros", "numpy.empty",
                   "numpy.ones", "numpy.full", "numpy.copy"}
    gathers = {'_to_host', 'gather_to_host', 'process_allgather', 'device_get', '_host_tile'}
    hits = []
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name not in scopes[mod]:
            continue
        if fn.name == '_host_tile':
            hits.append((fn.lineno, 'replicated host tile owner'))
        large = set(fields.get(mod, refit))
        if fn.name == 'read_lr_channels':
            large = {'Ft'}  # P, gvec, v and q_frac are small channel metadata.
        if mod == 'bse.bsemat_export' and fn.name in {'_parent_columns', 'gauge_map', '_unfold_to_keys'}:
            large.update({'c', 'u', 'out'})
        if mod == 'gw.lr_channels' and fn.name == '_lr_programs':
            large.update({'f', 'c', 'w', 'G', 'chiFh'})

        def owned_shard(expr):
            return (isinstance(expr, ast.Subscript)
                    and isinstance(expr.value, ast.Attribute)
                    and expr.value.attr == 'addressable_shards')

        def payload(expr, *, geometry=False):
            if isinstance(expr, ast.Name):
                return expr.id in large
            if isinstance(expr, ast.Attribute):
                if expr.attr == 'data' and owned_shard(expr.value):
                    return False
                # A shape/dtype is metadata, but allocating its full shape
                # still creates a field and is checked with geometry=True.
                return (geometry or expr.attr not in {'shape', 'dtype', 'ndim', 'size'}) and (expr.attr in large or payload(expr.value, geometry=geometry))
            if isinstance(expr, ast.Subscript) and _literal(expr.slice) in large:
                return True
            return any(payload(child, geometry=geometry) for child in ast.iter_child_nodes(expr))

        # Follow plain aliases of a known field. Do not taint derived scalar
        # receipts or owned shard.data: their ownership is a different seam.
        for assignment in ast.walk(fn):
            if isinstance(assignment, ast.Assign) and isinstance(assignment.value, (ast.Name, ast.Attribute, ast.Subscript)):
                if not owned_shard(assignment.value) and payload(assignment.value):
                    large.update(t.id for t in assignment.targets if isinstance(t, ast.Name))
        assigned_fields = {id(parent.value) for parent in ast.walk(fn)
                           if isinstance(parent, ast.Assign)
                           and any(payload(t) for t in parent.targets)}
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                target = name(node.func)
                leaf = target.rsplit('.', 1)[-1]
                args = list(node.args)+[k.value for k in node.keywords]
                is_refit = mod not in fields and fn.name != 'read_lr_channels'
                if leaf in gathers and (is_refit or any(payload(a) for a in args)):
                    hits.append((node.lineno, target))
                elif leaf in {'rep', 'replicate', 'to_host', 'pack_host', 'unpack_host'} and any(payload(a) for a in args):
                    hits.append((node.lineno, target+' on global field'))
                elif ((target in conversions or target.startswith('numpy.'))
                      and target not in {'numpy.shape', 'numpy.ndim', 'numpy.size', 'numpy.result_type'}
                      and (any(payload(a, geometry=target in conversions-{'numpy.asarray', 'numpy.array', 'numpy.copy'}) for a in args)
                           or (target in conversions and id(node) in assigned_fields))):
                    hits.append((node.lineno, target+' on global field'))
                elif leaf == 'read_zeta_G_local' and node.args and isinstance(node.args[0], ast.Tuple):
                    index = node.args[0].elts
                    if (len(index) > 1 and isinstance(index[1], ast.Call)
                            and name(index[1].func) == 'slice'
                            and all(_literal(a) is None for a in index[1].args)):
                        hits.append((node.lineno, 'full-centroid host channel read'))
                elif (fn.name == 'read_vq_payload' and target == 'numpy.meshgrid'
                      and any(isinstance(n, ast.Name) and n.id in {'rx', 'ry', 'rz'}
                              for a in node.args for n in ast.walk(a))):
                    hits.append((node.lineno, 'full-r coordinate mirror'))
            elif (fn.name == 'read_vq_payload' and isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                          and t.value.id == 'zx' and _literal(t.slice) == 'rfrac'
                          for t in node.targets)):
                hits.append((node.lineno, 'retained full-r coordinate mirror'))
            elif (fn.name == 'read_lr_channels' and isinstance(node, ast.DictComp)
                  and any(isinstance(n, ast.Constant) and n.value == 'Ft'
                          for g in node.generators for n in ast.walk(g.iter))):
                hits.append((node.lineno, 'global LR form-factor host read'))
            elif (fn.name == 'read_lr_channels' and isinstance(node, ast.Subscript)
                  and isinstance(node.value, ast.Subscript) and _literal(node.value.slice) == 'Ft'
                  and isinstance(node.slice, ast.Tuple) and not node.slice.elts):
                hits.append((node.lineno, 'global LR form-factor host read'))
    return hits


def test_production_refit_keeps_tensor_transport_on_the_mesh(sources):
    hits = [(mod, *hit) for mod, src in sources.items()
            for hit in scan_refit_host_replication(src, mod)]
    assert not hits, (
        f"refit/LR/export ψ/ζ/V/W fields must keep canonical mesh ownership; no large host "
        f"mirror or fallback is allowed: {hits}")


def test_the_refit_host_replication_scan_can_fail():
    cases = (
        ('bse.vq_interp', 'def refit_vq():\n    zt = _to_host(gflat_acc[0])\n'),
        ('bse.vq_interp', 'from common.collectives import gather_to_host as hostcopy\n'
         'def refit_vq():\n    return hostcopy(zeta_G)\n'),
        ('bse.vq_interp', 'import numpy as np\ndef refit_ongrid_null():\n'
         '    pad = np.zeros(V_ref.shape)\n'),
        ('bse.exchange_path', 'def _host_tile(V_np):\n    return V_np\n'),
        ('file_io.restart_bundle', 'import numpy as np\ndef read_coarse_interactions():\n'
         '    host = np.zeros(full.shape)\n    return np.asarray(replicate(full))\n'),
        ('file_io.restart_bundle', 'import numpy as np\ndef read_vq_payload():\n'
         '    RX, RY, RZ = np.meshgrid(rx, ry, rz)\n'),
    )
    for mod, src in cases:
        assert scan_refit_host_replication(src, mod), (mod, src)
    safe = ('import numpy as np\ndef refit_vq():\n'
            '    q = np.asarray(q_tile_frac)\n'
            '    return coulomb_gram_gflat(gflat_acc, v)\n')
    assert scan_refit_host_replication(safe, 'bse.vq_interp') == []
    q_metadata = ('import numpy as np\ndef read_vq_payload():\n'
                  '    labels = np.meshgrid(*[np.arange(k) for k in kgrid])\n')
    assert scan_refit_host_replication(q_metadata, 'file_io.restart_bundle') == []


def test_the_lr_and_export_host_field_ratchet_rejects_historical_production():
    # Exact retired production expressions from 0c93540d. Keeping the
    # examples here makes the required RED controls work in shallow clones.
    retired = (
        ('gw.lr_channels', 'def read_channel_rows():\n'
         '    F = np.empty((len(q_frac), ch.gvec.shape[1], n_rmu), np.complex128)\n'),
        ('gw.lr_channels', 'def begin():\n    F_run = basis.pack_host(F, axis=2)\n'),
        ('gw.lr_channels', 'def begin():\n    Fchi = pref * np.asarray(fchi(F_x, chi0_q))\n'),
        ('gw.lr_channels', 'def finish():\n    Ft = basis.unpack_host(Ft, axis=2)\n'),
        ('gw.lr_channels', 'def _lr_programs():\n'
         '    def left(f, c, p):\n        return np.asarray(c)\n'),
        ('bse.bse_densify', 'def _srlr_terms():\n'
         '    A = np.zeros((n, n_L, int(n_rmu_pad)), np.complex128)\n'),
        ('bse.bse_densify', 'def _unfold_lr_channels():\n'
         '    rows_full.append(np.asarray(to_host(out)))\n'
         '    Ft = np.stack(rows_full, axis=1)\n'),
        ('file_io.restart_bundle', 'def read_lr_channels():\n'
         '    out = {k: g[k][()] for k in ("Ft", "P", "gvec", "v", "q_frac")}\n'),
        ('bse.bsemat_export', 'def htransform_window():\n'
         '    psi, enk = np.asarray(rep(bundle.psi_rmu_Y)), np.asarray(rep(bundle.enk_full))\n'),
        ('bse.bsemat_export', 'def _parent_columns():\n'
         '    c = np.zeros(int(n_rmu_pad), np.complex128)\n'
         '    c[:n_rmu] = np.asarray(zl.read_zeta_G_local((p, slice(None), lut[g])))\n'),
        ('bse.bsemat_export', 'def gauge_map():\n    u = np.asarray(rep(u))\n'),
        ('bse.bsemat_export', 'def head_split_keys():\n'
         '    y_keys[kk] = np.asarray(rep(sp.y))\n'),
        ('bse.bsemat_export', 'def _downfold_stage():\n'
         '    V_h, W_h = np.asarray(rep(V_Sq)), np.asarray(rep(W_Sq))\n'),
        ('bse.bsemat_export', 'def _export_context():\n'
         '    psi_v = np.asarray(rep(data["psi_v_X"]))\n'),
        ('bse.bsemat_export', 'def _write_output():\n'
         '    psi_1 = np.concatenate([psi_v_b, psi_c_b], axis=1)\n'),
    )
    for mod, body in retired:
        assert scan_refit_host_replication('import numpy as np\n'+body, mod), (mod, body)
    # Aliasing/import spelling cannot hide a known field conversion.
    alias = ('from common.collectives import gather_to_host as copy\n'
             'def finish(Ft):\n    rows = Ft\n    return copy(rows)\n')
    assert scan_refit_host_replication(alias, 'gw.lr_channels')


def test_the_host_field_ratchet_allows_owned_staging_and_small_metadata():
    safe = {
        'gw.lr_channels': ('def finish():\n'
            '    Pm = np.asarray(P_device.addressable_data(0))\n'
            '    return np.linalg.eigvalsh(Pm)\n'),
        'bse.bse_densify': ('def _srlr_terms(Ft):\n'
            '    owned = Ft.addressable_shards[0]\n'
            '    tile = np.asarray(owned.data)\n'
            '    tile = np.asarray(Ft.addressable_shards[0].data)\n'
            '    for shard in Ft.addressable_shards:\n'
            '        local = np.asarray(shard.data)\n'
            '        residual = np.linalg.norm(local)\n'
            '        block = np.zeros((n, n_L, hi-lo), np.complex128)\n'
            '    D = np.zeros((n, n_L, n_L), np.complex128)\n'),
        'file_io.restart_bundle': ('def read_lr_channels():\n'
            '    out = {k: g[k][()] for k in ("P", "gvec", "v", "q_frac")}\n'
            '    shape = tuple(g["Ft"].shape)\n'),
        'bse.bsemat_export': ('def gauge_map(psi):\n'
            '    r_mu = np.asarray(centroid_frac)\n'
            '    el = np.asarray(header["energies"])\n'
            '    dimensions = np.asarray(psi.shape)\n'
            '    for shard in psi.addressable_shards:\n'
            '        tile = np.asarray(shard.data)\n'
            '    q = np.zeros(3)\n'),
    }
    for mod, body in safe.items():
        assert scan_refit_host_replication('import numpy as np\n'+body, mod) == [], (mod, body)


def test_no_runtime_to_cli_imports():
    """Runtime library modules must not import standalone CLI entrypoints."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "test_runtime_cli_imports",
        pathlib.Path(__file__).with_name("test_runtime_cli_imports.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    mod.test_no_runtime_to_cli_imports()
    mod.test_scanner_catches_banned_and_top_level_cli_imports()


def _main():
    import inspect

    srcs = all_modules()
    n_run, failures = 0, []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        cases = [("", {})]
        for mark in getattr(fn, "pytestmark", []):
            if getattr(mark, "name", "") == "parametrize":
                argname, values = mark.args[0], mark.args[1]
                cases = [("[%s]" % v, {argname: v}) for v in values]
        needs_sources = "sources" in inspect.signature(fn).parameters
        for suffix, kw in cases:
            if needs_sources:
                kw = dict(kw, sources=srcs)
            n_run += 1
            try:
                fn(**kw)
            except Exception as exc:        # noqa: BLE001 — this IS the tally
                msg = (str(exc).splitlines() or [""])[0]
                failures.append("FAIL %s%s — %s: %s"
                                % (name, suffix, type(exc).__name__, msg))
                print(failures[-1])
            else:
                print("ok   %s%s" % (name, suffix))
    print("\n%d/%d passed, %d failed"
          % (n_run - len(failures), n_run, len(failures)))
    for line in failures:
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
