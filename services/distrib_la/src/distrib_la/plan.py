"""Resolved linalg PLANS — resolve once, then just call.

A :class:`Plan` is the answer to "what will this op actually run, where
does its input have to live, and where does its output come out?",
computed ONCE::

    p = distrib_la.plan("eigh", mesh_xy, backend=cfg.eigh_backend, n=rank)
    if p.is_native:
        lam, R = jnp.linalg.eigh(A_batch)      # caller owns the fast path
    else:
        lam, R = p(A_tile)                     # or p.batched(A_stack)

Why this exists
---------------
Every FFI-linalg call site grew the same five lines around the one that
matters: ``resolve_backend(...)`` → compare against ``NATIVE`` → build a
``NamedSharding(mesh, P('x','y'))`` → ``device_put`` /
``with_sharding_constraint`` the operand into it → loop the batch axis and
``jnp.stack`` the results because this particular backend has no batched
entry point.  Five copies of that is five places for the FFI-adjacent
resharding to drift, and resharding around an FFI call is where this code
base has lost the most time (silent NaNs, a per-call recompile, a deleted
``_reshard_z``).

So the plan owns them.  :attr:`Plan.in_sharding` is the contract, written
down instead of re-derived; ``p(A)`` puts ``A`` there before calling;
``p.batched(A)`` is the SAME call for every backend whether or not the
library underneath happens to have a batched entry point.

What "batched" MEANS here
-------------------------
The batched surface is a ``lax.scan`` over this package's own single-matrix
operation.  That is the definition, not an implementation detail that
happens to be true today: ``p.batched`` is ``p`` under a scan, and a
backend that owns a stacked FFI entry point gets to substitute it
*underneath* that definition (:attr:`Plan.batched_route`), never beside it.
There is exactly one public batched surface and there will not be a second.

The reason to insist on it is that a scan is a place where a decision can
live.  A Python loop over ``nb`` matrices is ``nb`` separate calls the
compiler never sees together, and there is nowhere in it to put "run this
batch some other way".  A scan is one node, so the choice of HOW a batch
executes collapses to :attr:`Plan.batched_route`: the distributed scan, a
backend's stacked entry, or staged batch-axis movement around a device-local
native kernel.

TWO PHASES, and they stay two
-----------------------------
:func:`plan` is EAGER: it dlopens the library and calls
``jax.process_count()``.  What it returns is TRACE-SAFE.  A single-phase
API would have to lie about when it checked — only the platform and
handler guards can fire at resolve time, while operand dtype/rank/extent
are trace-time facts.  :attr:`Plan.native_fn` is the pure end of that
split: a closure containing no ``process_count``, no ``device_put`` and no
``dlopen``, so it can be built once and called inside somebody else's
``jit``.

What it deliberately does NOT do
--------------------------------
* **It does not change resolution.**  :func:`plan` calls
  :func:`distrib_la.resolve.resolve_backend` with the caller's arguments and
  stores the answer.  Route strings, ``auto`` policy and every guard are
  byte-identical to calling the resolver directly.
* **It does not own the caller's fused math.**  ``native`` cholesky /
  solve_lu are channel-policy routes (replicated dense factor, per-q ridged
  solve) that are not one call at all; ``p.is_native`` says "you own this
  one" and ``p(...)`` raises rather than pretending.  ``eigh`` is the
  exception — its native path IS one call, and the plan runs it.

Layout contract (the same for all three ops, and the reason one class
covers them): the FFI backends take **one tile spread over the whole
mesh**, ``P('x','y')``, and return their matrix-shaped outputs in that
same layout.  Stacked/batched forms carry a leading, unsharded batch
axis: ``P(None,'x','y')``.  Vector-shaped outputs (eigenvalues) are
REPLICATED.  Eigenvectors are COLUMNS.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import logging
import math
import threading
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

_LOG = logging.getLogger("lorrax.distrib_la")

from distrib_la._batch_reshard import batch_reshard_underfilled
from distrib_la._result_check import (_flag, _notices, deflate_zero_rows, in_checked_retry, native_eigh,
                                      traced_phase)
from distrib_la.resolve import (NATIVE, NATIVE2D, ONE_DEVICE, OPS, backend_module,
                                mesh_key, mesh_platform, resolve_backend,
                                resolve_eigh_capacity, size_route_note)

__all__ = ["Plan", "plan", "eigh", "StackRoute", "RouteDecision", "RoutingDecision",
           "ANALYTIC_TILE_BYTES", "SINGLE_MATRIX_DISTRIBUTE_BYTES",
           "BATCH_EIGH_TILES", "BATCH_EIGH_BASE_TILES", "ONE_DEVICE_LU_TILES", "CHOLESKY_LOCAL_TILES",
           "analytic_op_bytes", "analytic_single_matrix_bytes", "decide_route", "mesh_is_faster",
           "record_routing_decision", "routing_decisions", "reset_routing_decisions",
           "ensure_sharding", "BATCHED_SCAN_UNROLL",
           "BATCHED_ROUTES", "BATCHED_ROUTE_CHOICES",
           "BATCHED_ROUTE_DEFAULT", "ROUTE_SCAN",
           "ROUTE_BACKEND_BATCHED", "ROUTE_BATCH_RESHARD"]

#: Analytic per-rank workspace tile target (1 GiB; matches runtime.tiles.TILE_BYTES
#: without crossing the L3 service boundary).
ANALYTIC_TILE_BYTES = 1 << 30
#: Pure byte-driven threshold above which an under-subscribed FP64 batch (nb < P)
#: prefers a whole-mesh distributed provider when available and within room
#: (1.5 GiB = 1.5 * ANALYTIC_TILE_BYTES; zero hardcoded matrix dimensions, uniform
#: across CUDA, ROCm, and CPU).
SINGLE_MATRIX_DISTRIBUTE_BYTES = (3 * ANALYTIC_TILE_BYTES) // 2
#: Whole n^2 tiles a rank holds per local matrix across ops (single source of truth):
#: eigh = 8 tiles (6 base XLA/buffer tiles + 2 solver work tiles),
#: solve_lu = 3 n^2 + 2 n*width (= 5 n^2 when width == n),
#: cholesky = 4 tiles (A, factor L, working pair).
BATCH_EIGH_TILES = 8
#: Base XLA/buffer tiles for local eigh when explicit ``local_eigh_workspace`` is added separately.
BATCH_EIGH_BASE_TILES = 6
ONE_DEVICE_LU_TILES = 5
CHOLESKY_LOCAL_TILES = 4


#: ``unroll=`` for the batched scan — route ``ROUTE_SCAN`` below.
#:
#: ONE means the compiled module holds exactly ONE copy of the single-matrix
#: op and the XLA while loop runs it ``nb`` times.  That is the point of
#: making the batched surface a scan: a Python loop hands the compiler
#: ``nb`` separate calls (and, on a wrapper that builds its ``shard_map``
#: eagerly with no ``jax.jit`` around it, ``nb`` traces), while the scan
#: compiles once whatever ``nb`` is.
#:
#: It is a named constant and not a literal because raising it is the
#: obvious first thing to try if a backend's per-matrix launch latency ever
#: dominates its arithmetic: ``unroll=k`` buys ``nb/k`` loop trips for ``k``
#: copies of the op in the module.  Nobody has measured a shape where that
#: wins, so it stays 1 — changing it is a measurement, not a preference.
BATCHED_SCAN_UNROLL = 1

#: (a) ``lax.scan`` over this package's own single-matrix op. Selected by
#: explicit ``auto`` when the backend has no stacked entry.
ROUTE_SCAN = "scan"
#: (b) the backend's own stacked FFI entry point, where the library has one.
ROUTE_BACKEND_BATCHED = "backend_batched"
#: (c) staged batch-axis reshard + a device-local native JAX kernel.
ROUTE_BATCH_RESHARD = "batch_reshard"

#: Every route the toggle can name.  A vocabulary, like the backend names:
#: importable with no FFI ``.so``, so configuration code can enumerate the
#: routes without probing a vendor library or constructing a mesh.
BATCHED_ROUTES = (ROUTE_SCAN, ROUTE_BACKEND_BATCHED, ROUTE_BATCH_RESHARD)

#: Public construction-time grammar.  ``scan`` and ``backend_batched`` stay
#: implementation details selected by ``auto``; route (c) is the shipping
#: default and changes the memory/capacity tradeoff deliberately.
BATCHED_ROUTE_CHOICES = ("auto", ROUTE_BATCH_RESHARD)
#: Shipping route for array-returning batched operations. ``auto`` remains
#: a public explicit choice for the face-sharded provider/scan path.
BATCHED_ROUTE_DEFAULT = ROUTE_BATCH_RESHARD

#: ``jit``-compiled batched scans, one per (op, backend, mesh, signature).
#:
#: NOT an optimization to taste — a MEASURED requirement, and the same one
#: every FFI wrapper in this package already answers with a ``_JIT_CACHE``.
#: An eager ``shard_map`` re-traces on every call, and an eager ``lax.scan``
#: around one re-traces AND re-lowers the whole loop on every call.  Without
#: this cache the scan is CORRECT and SLOWER: Perlmutter CPU 2x2, nq=8 n=64,
#: the serial eigh route measured cold 0.106 s / warm 0.080 s eager against
#: the same scan as a compiled executable at 0.011 s, i.e. ~69 ms of pure
#: per-call retrace — worse than the Python loop it replaced (warm 0.024 s),
#: which paid nothing per call because each backend call hit the wrapper's
#: own cache.
#:
#: Keyed on :func:`distrib_la.mesh_key`, which is STRICTLY finer than the
#: ``(Px, Py)`` the backends key their MPI/NCCL contexts on, so this cache
#: cannot hold an executable whose baked-in context handle has moved on.
#: Finer than necessary can only cost an extra compile; coarser is the one
#: failure mode a cache key must not have.
_SCAN_CACHE: dict = {}


def scan_signature(op: str, backend: str, mesh: Mesh, ops, kwargs,
                   extra=()) -> tuple | None:
    """A hashable identity for a compiled batched scan, or ``None``.

    ``None`` means "this call cannot be keyed" — an unhashable keyword — and
    the caller then builds the scan without caching it.  Refusing to cache
    is always safe; guessing a key is not.
    """
    try:
        key = (
            op, backend, mesh_key(mesh), BATCHED_SCAN_UNROLL, extra,
            tuple((tuple(x.shape), str(x.dtype)) for x in ops),
            tuple(sorted((k, v if isinstance(v, (bool, int, float, str, type(None))) else repr(v))
                         for k, v in kwargs.items())))
        hash(key)
        return key
    except TypeError:
        return None


def cached_scan(key, build):
    """The compiled scan for ``key``, built once.  ``key=None`` skips the
    cache entirely and builds every time."""
    if key is None:
        return build()
    fn = _SCAN_CACHE.get(key)
    if fn is None:
        fn = _SCAN_CACHE[key] = build()
    return fn


class RoomExhausted(NamedTuple):
    """A room of 0 that a caller KNOWS: its stage was admitted over budget.

    The tangential ledger warns and continues (owner ruling 2026-10-01), so an eigh
    inside such a stage has no budgeted room. The whole mesh is then the
    minimum-footprint route: :meth:`Plan.stack_route` takes it and prints one
    warning line, and route (c) stays fail-closed. A plan given room 0 WITHOUT
    this (a missing room) is refused when it is built (``GATE distrib_la_room``).
    Pass it as ``budget_bytes``; it counts as 0 bytes.
    """
    stage: str             #: the admitted stage that left no room
    priced_bytes: int      #: its admitted aggregate per rank
    available_bytes: int   #: the device budget per rank it was admitted against

    def __index__(self):
        return 0


def room_or_exhausted(room, *, stage, priced_bytes, available_bytes):
    """``room`` when positive, else :class:`RoomExhausted` naming ``stage``."""
    room = int(room)
    if room > 0:
        return room
    return RoomExhausted(str(stage), int(priced_bytes), int(available_bytes))


def _plan_caller(depth=3):
    """The first frames outside distrib_la that built a plan: 'file:line function' <- ..."""
    import inspect
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out = []
    for frame in inspect.stack()[2:]:
        path = os.path.abspath(frame.filename)
        if path.startswith(here) or os.path.basename(path) in ("dataclasses.py", "functools.py", "<string>"):
            continue
        out.append(f"{os.path.relpath(path)}:{frame.lineno} {frame.function}")
        if len(out) == depth:
            break
    return " <- ".join(out) or "?"


class StackRoute(NamedTuple):
    """How :meth:`Plan.batched` runs one eigh stack ``(B, n, n)``.

    ``route`` is route (c) or the provider route; on route (c) every rank
    holds ``per_rank`` whole matrices at a time, over ``rounds`` slices of
    the stack, and the program that runs it needs ``program_bytes`` per rank
    (from the analytic byte model) against the caller's ``room``.
    """
    route: str
    per_rank: int = 0
    rounds: int = 1
    program_bytes: int | None = None
    room: int | None = None


class RoutingDecision(NamedTuple):
    """Structured LA or synthesis routing decision recorded for gwjax.out tables."""
    stage: str
    op: str
    shape: str
    workspace_bytes: int
    room_bytes: int | None
    route: str
    reason: str
    platform: str = ""


#: Realized routing decisions in execution order, deduplicated by (stage, op, shape).
_ROUTING_DECISIONS: dict[tuple[str, str, str], RoutingDecision] = {}


def record_routing_decision(
    *,
    stage: str,
    op: str,
    shape: str,
    workspace_bytes: int,
    room_bytes: int | None,
    route: str,
    reason: str,
    platform: str = "",
) -> RoutingDecision:
    """Record one LA/synthesis routing decision for structured end-of-run reporting."""
    dec = RoutingDecision(
        stage=str(stage),
        op=str(op),
        shape=str(shape),
        workspace_bytes=int(workspace_bytes),
        room_bytes=None if room_bytes is None else int(room_bytes),
        route=str(route),
        reason=str(reason),
        platform=str(platform),
    )
    _ROUTING_DECISIONS[(dec.stage, dec.op, dec.shape)] = dec
    return dec


def routing_decisions() -> list[RoutingDecision]:
    """Return all recorded routing decisions in deterministic insertion order."""
    return list(_ROUTING_DECISIONS.values())


def reset_routing_decisions() -> None:
    """Clear recorded routing decisions (for fresh runs and unit tests)."""
    _ROUTING_DECISIONS.clear()


#: Decided stack routes, one per (mesh, op, B, n, dtype, room, phase, backend,
#: route), and the keys
#: :func:`new_stack_routes` has already reported.
_STACK_ROUTES: dict = {}
_REPORTED: set = set()


def new_stack_routes() -> list[str]:
    """One line per eigh-stack decision made since the last call, for a driver log.

    The service decides (:meth:`Plan.stack_route`); a driver prints these
    lines through its own reporter, once per (op, B, n, dtype, room).  The
    ``distributed`` size route's decisions (resolve guard 1b) ride the same
    channel, once per (op, leg, mesh, n), as ``"<what>: <backend>, <reason>"``.
    """
    from distrib_la import resolve as _resolve
    lines = []
    for key, line in _resolve._SIZE_DECISIONS.items():
        if ("size",) + key not in _REPORTED:
            _REPORTED.add(("size",) + key)
            lines.append(line)
    for key, route in _STACK_ROUTES.items():
        if key not in _REPORTED:
            _REPORTED.add(key)
            where = "first attempt" if key[6] == "first" else "whole chain"
            lines.append(f"{key[1]} stack {key[2]} x {key[3]}^2 {key[4]} ({where}): "
                         f"{_describe_stack(route)}")
    return lines


#: What a route-(c) program reserves, by caller. An eager call's first program,
#: and a traced one inside distrib_la.checked_program's first program, holds
#: the first attempt and its check ("first"); an eager call's retries run as a
#: separate program ("retry") only when that check failed. Any other traced
#: caller's program holds the whole checked chain ("all": first attempt,
#: retries, refusal); a checked_program's own whole-chain program runs every
#: stack on the whole mesh (Plan.stack_route).
PHASES = ("all", "first", "retry")


def compiled_bytes(program, mesh, shape, dtype) -> int:
    """Per-rank bytes ``program`` allocates beside its operand, one face stack ``shape``
    (``P(None,'x','y')``; a matrix ``P('x','y')``; replicated where it does not tile the
    mesh, which changes only the argument): ``memory_analysis`` temp + output - alias of
    ``lower().compile()`` at the abstract operand, never run; cached per program, mesh, shape
    and dtype.  The same on every rank."""
    key = (program, mesh_key(mesh), tuple(int(v) for v in shape), np.dtype(dtype).name)
    if key not in _COMPILED:
        tiles = key[2][-2] % int(mesh.shape["x"]) == 0 and key[2][-1] % int(mesh.shape["y"]) == 0
        spec = P() if not tiles else P(None, "x", "y") if len(shape) == 3 else P("x", "y")
        operand = jax.ShapeDtypeStruct(key[2], np.dtype(dtype), sharding=NamedSharding(mesh, spec))
        _COMPILED[key] = int(_program_bytes(program, (operand,)) or 0)
    return _COMPILED[key]


_COMPILED: dict = {}


class RouteDecision(NamedTuple):
    """Unified analytic byte-driven routing verdict returned by :func:`decide_route`."""
    route: str
    local_batch: bool
    rounds: int
    per_rank: int
    workspace_bytes: int | None
    room_bytes: int | None
    reason: str
    platform: str = ""


def analytic_op_bytes(
    op: str,
    n: int,
    dtype=np.complex128,
    *,
    nb: int = 1,
    ranks: int = 1,
    rounds: int = 1,
    width: int | None = None,
    mesh: Mesh | None = None,
    include_face: bool = False,
    phase: str = "all",
    gathered: bool = False,
    itemsize: int | None = None,
) -> int:
    """Single source of truth for closed-form per-rank local working-set bytes.

    Pure closed-form byte arithmetic driven by exact element size (ZERO hardcoded
    matrix extents, ZERO throwaway XLA compiles, ZERO cross-rank exchanges; uniform
    across CUDA, ROCm, and CPU).

    - Single-matrix query (``nb=1, ranks=1, rounds=1, include_face=False``):
      * ``eigh`` / ``normal_eigh`` / ``checked_eigh``: ``BATCH_EIGH_TILES * n^2 * item`` (8 tiles)
      * ``solve_lu``: ``(3 * n^2 + 2 * n * width) * item`` (= ``5 * n^2 * item`` when ``width == n``)
      * ``cholesky``: ``CHOLESKY_LOCAL_TILES * n^2 * item`` (4 tiles)
    - Stack query (``include_face=True``): adds the face-sharded output tile
      ``ceil(nb * n_pad * w_eff * item / ranks)`` plus optional gathered-retry scratch.
    """
    n = int(n)
    if n < 0:
        raise ValueError(f"analytic_op_bytes: n must be non-negative, got {n}")
    item = int(np.dtype(dtype).itemsize) if itemsize is None else int(itemsize)
    op_key = str(op).strip().lower()
    if op_key not in ("eigh", "normal_eigh", "checked_eigh", "solve_lu", "cholesky", "matmul"):
        raise ValueError(f"analytic_op_bytes: unsupported op {op!r}")

    if mesh is not None:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        ranks_eff = px * py
        tile = math.lcm(px, py)
        n_pad = -(-n // tile) * tile if (include_face and op_key not in ("solve_lu", "matmul")) else n
    else:
        ranks_eff = max(1, int(ranks))
        n_pad = n

    w_eff = n_pad if width is None else int(width)
    if op_key == "solve_lu":
        single_ws = (3 * n_pad * n_pad + 2 * n_pad * w_eff) * item
    elif op_key in ("cholesky", "matmul"):
        single_ws = CHOLESKY_LOCAL_TILES * n_pad * w_eff * item
    else:
        single_ws = BATCH_EIGH_TILES * n_pad * n_pad * item

    nb_eff = max(1, int(nb))
    rounds_eff = max(1, int(rounds))
    share = max(1, -(-(-(-nb_eff // rounds_eff)) // ranks_eff))
    local_ws = share * single_ws
    if not include_face:
        return int(local_ws)

    face_out = -(-(nb_eff * n_pad * w_eff * item) // ranks_eff)
    retry_extra = (2 * n_pad * n_pad * item) if (gathered and phase != "first") else 0
    return int(local_ws + face_out + retry_extra)


def analytic_single_matrix_bytes(op: str, n: int, dtype, *, width: int | None = None) -> int:
    """Closed-form per-rank working set for one whole ``n x n`` matrix on one device.

    Delegates directly to :func:`analytic_op_bytes`.
    """
    return analytic_op_bytes(op, n, dtype, width=width)


def _stack_bytes(op, mesh, nb, n, dtype, rounds, phase="all", gathered=False) -> int:
    """Analytic per-rank bytes for a route-(c) ``(nb, n, n)`` stack in ``rounds`` slices.

    Delegates directly to :func:`analytic_op_bytes`.
    """
    return analytic_op_bytes(
        op, n, dtype, nb=nb, mesh=mesh, rounds=rounds,
        include_face=True, phase=phase, gathered=gathered,
    )


#: Route (c)'s executables, one per program and operand signature: the compile a price reads is
#: the one an eager call runs (:meth:`Plan._checked_reshard`).
_EXECUTABLES: dict = {}


def _executable(program, args):
    """``program`` (one of :func:`_reshard_stack_program`'s) compiled at ``args``, once per
    operand shape, dtype, mesh and spec."""
    key = (program, tuple((tuple(a.shape), str(a.dtype), getattr(a.sharding, "mesh", None),
                           getattr(a.sharding, "spec", a.sharding)) for a in jax.tree.leaves(args)))
    if key not in _EXECUTABLES:
        _EXECUTABLES[key] = program.lower(*args).compile()
    return _EXECUTABLES[key]


_STACK_CLASSES: dict = {}     # stack decisions by room class (Plan.stack_route)
_ROOM_TESTS_LOCK = threading.RLock()
_ROOM_TESTS: dict[int, list] = {}   # thread_id -> open recorders: [[(test, outcome, room), ...], ...]


def room_test(test, room):
    """``test(room)``, recorded for every open :func:`room_class` build on this thread:
    a room enters a program or a price only through such tests (each a compiled figure
    against the room)."""
    out = test(room)
    tid = threading.get_ident()
    with _ROOM_TESTS_LOCK:
        for rec in _ROOM_TESTS.get(tid, ()):
            rec.append((test, out, room))
    return out


def room_class(cache, key, room, build):
    """``build()`` once per class of rooms that decide alike: an entry built at room r0 serves a
    room r when every test the build made of r0 (:func:`room_test`) comes out the same at r (a
    test of another room: r == r0 only).  A hit replays its tests to any enclosing build.  The
    programs and prices it caches carry the room only through those decisions, so rounds that
    repeat a shape in another room reuse them (decided, as response_bank's ``_Decided``)."""
    tid = threading.get_ident()
    with _ROOM_TESTS_LOCK:
        entries = tuple(cache.setdefault(key, []))
    for r0, tests, value in entries:
        if all(test(room) == out if r == r0 else room == r0 for test, out, r in tests):
            with _ROOM_TESTS_LOCK:
                for rec in _ROOM_TESTS.get(tid, ()):
                    rec.extend(tests)
            return value
    rec = []
    with _ROOM_TESTS_LOCK:
        _ROOM_TESTS.setdefault(tid, []).append(rec)
    try:
        value = build()
    finally:
        # By identity: nested builds' recorders compare equal while empty.
        with _ROOM_TESTS_LOCK:
            stack = _ROOM_TESTS.get(tid)
            if stack is not None:
                del stack[next(i for i, r in enumerate(stack) if r is rec)]
                if not stack:
                    del _ROOM_TESTS[tid]
    with _ROOM_TESTS_LOCK:
        for outer in _ROOM_TESTS.get(tid, ()):
            outer.extend(rec)
        cache.setdefault(key, []).append((room, tuple(rec), value))
    return value


def _platform_leg(platform: str | None):
    """Resolve the :class:`lxkit.PlatformLeg` for a platform key (case-insensitive)."""
    from lxkit import LEGS, leg_for_platform
    key = str(platform or "").strip()
    up = key.upper()
    if up in LEGS:
        return LEGS[up]
    return leg_for_platform(key.lower() if up == "CPU" else key)


def _effective_per_node(platform: str = "") -> int:
    """Resolve GPUs/node for intra- vs multi-node routing without breaking CPU/test mocks."""
    from lxkit import memory
    leg = _platform_leg(platform)
    default_pn = int(getattr(leg, "node_devices", 4)) if getattr(leg, "accelerator", False) else 4
    run_info = memory.run()
    run_pn = run_info.get("per_node")
    if run_pn is not None:
        pn_i = int(run_pn)
        if pn_i > 1:
            return pn_i
        if run_info.get("platform", "") not in ("", "test", "cpu"):
            return max(1, pn_i)
    return default_pn


def _speed_prefers_distributed(
    nb: int,
    n: int,
    ranks: int,
    dtype,
    op: str = "eigh",
    backend: str | None = None,
    per_node: int | None = None,
) -> tuple[bool, float, float]:
    """Op-, backend-, and interconnect-aware 2D Amdahl-bandwidth-latency crossover.

    Returns ``(prefer_dist, u_local, eta_mp)`` where ``u_local = Q / (ceil(Q / P) * P)``
    and ``eta_mp = 1 / (1 / eta0 + L_bw / L + (L_lat / L)^2)`` with local effective tile
    ``L = n * f_dt / sqrt(P)``. When ``Q >= P`` or ``u_local >= eta_mp``, ``local-batch``
    wins; when ``Q < P`` and ``u_local < eta_mp``, ``distributed-face`` wins on speed.
    """
    dt = np.dtype(dtype)
    nb_i, ranks_i = max(1, int(nb)), max(1, int(ranks))
    u_local = nb_i / (-(-nb_i // ranks_i) * ranks_i)
    if ranks_i <= 1 or nb_i >= ranks_i or dt not in (np.dtype("float64"), np.dtype("complex128")):
        return False, u_local, 0.0
    op_k = str(op or "eigh").strip().lower()
    be_k = "" if backend is None else str(backend).strip().lower()
    if dt.itemsize == 16:
        f_dt = 1.0
    elif op_k in ("eigh", "normal_eigh", "checked_eigh"):
        f_dt = 0.5 ** (2.0 / 3.0)
    else:
        f_dt = 0.5
    p = math.sqrt(ranks_i)
    L = float(n) * f_dt / p
    pn = _effective_per_node() if per_node is None else max(1, int(per_node))
    multi = ranks_i > max(1, pn)
    # Single-node small-matrix work floor: keep n <= 4096 on local-batch at P <= 4
    # when it fits room, avoiding cold cuSOLVERMp init (~2 s + 1.65 GB) for ~1 ms solves.
    if not multi and ranks_i <= 4 and int(n) <= 4096:
        return False, u_local, 0.0
    if op_k in ("eigh", "normal_eigh", "checked_eigh") and be_k == "elpa":
        # ELPA 1-stage ROCm profile against fast single-GCD rocSOLVER: keeps nb=1
        # on local rocSOLVER up to n=11264 (P=4) / n=13312 (P=16) for complex128
        # and n=16384 (P=4) for float64, while nb >= 2 at P=4 stays local in HBM.
        eta0 = 0.45
        L_bw = 5000.0 if multi else 3000.0
        L_lat = (6000.0 if multi else 4500.0) * math.sqrt(p)
    elif op_k in ("eigh", "normal_eigh", "checked_eigh"):
        eta0 = 0.50
        L_bw = 4500.0 if multi else 1500.0
        L_lat = (4800.0 if multi else 2000.0) * math.sqrt(p)
        if multi and be_k == "cusolvermp" and dt.itemsize == 8:
            # Seconds for one float64 matrix, cuSOLVERMp 0.9.1 on 16 A100 (4 nodes) against one of
            # them with the way there and back: side 10240 2.4 and 2.0, 12800 3.2 and 3.5, 15360 4.0
            # and 5.6, 17920 5.0 and 8.6. The mesh wins from about 12,000 on. complex128: not measured.
            L_lat = 3250.0 * math.sqrt(p)
    elif op_k == "solve_lu" and be_k == NATIVE2D:
        eta0 = 0.25
        L_bw = 6000.0 if multi else 2500.0
        L_lat = (8000.0 if multi else 3500.0) * math.sqrt(p)
    elif op_k == "solve_lu":
        eta0 = 0.65
        L_bw = 2500.0 if multi else 800.0
        L_lat = (1200.0 if multi else 500.0) * math.sqrt(p)
    elif op_k in ("cholesky", "potrf"):
        eta0 = 0.55
        L_bw = 3000.0 if multi else 1000.0
        L_lat = (1800.0 if multi else 700.0) * math.sqrt(p)
    elif op_k == "matmul":
        eta0 = 0.80
        L_bw = 1200.0 if multi else 400.0
        L_lat = (400.0 if multi else 200.0) * math.sqrt(max(1.0, math.log2(ranks_i)))
    else:
        eta0 = 0.50
        L_bw = 3000.0 if multi else 1200.0
        L_lat = (2000.0 if multi else 800.0) * math.sqrt(p)
    L_safe = max(L, 1.0)
    eta_mp = 1.0 / (1.0 / eta0 + L_bw / L_safe + (L_lat / L_safe) ** 2)
    return u_local < eta_mp, u_local, eta_mp


def mesh_is_faster(
    op: str,
    nb: int,
    n: int,
    mesh: Mesh,
    dtype=np.complex128,
    *,
    backend: str = "auto",
) -> bool:
    """Whether ``nb`` matrices of side ``n`` are done sooner one after another on the whole mesh
    than one per rank, where the ranks beyond ``nb`` stand idle: the speed half of
    :func:`decide_route` for a compound stage that prices its own memory. ``op`` takes its time."""
    nb_i, n_i = int(nb), int(n)
    if nb_i <= 0 or n_i <= 0:
        return False
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ranks = px * py
    if ranks <= 1:
        return False
    op_k = str(op or "").strip().lower()
    be_req = "auto" if backend is None else str(backend).strip().lower()
    if be_req in ("off", ONE_DEVICE, NATIVE):
        return False
    if n_i % px != 0 or n_i % py != 0:
        return False
    if op_k == "matmul" and px != py:
        return False
    from distrib_la.resolve import _DISTRIBUTED_DEFAULT, distributed_backend_available
    platform = mesh_platform(mesh)
    op_def = "eigh" if op_k in ("eigh", "normal_eigh", "checked_eigh") else op_k
    if op_def != "matmul":
        be_eff = (
            _DISTRIBUTED_DEFAULT.get((op_def, platform))
            if be_req in ("auto", "distributed")
            else be_req
        )
        if not distributed_backend_available(op_def, mesh, n=n_i, backend=be_eff):
            return False
    else:
        be_eff = None
    return _speed_prefers_distributed(
        nb_i, n_i, ranks, dtype, op=op_k,
        backend=be_eff, per_node=_effective_per_node(platform))[0]


def decide_route(
    op: str,
    *,
    nb: int,
    n: int,
    dtype=np.complex128,
    mesh: Mesh | None = None,
    ranks: int | None = None,
    room: int | None = None,
    width: int | None = None,
    workspace_bytes: int | None = None,
    whole_mesh_available: bool = True,
    provider_bytes: int | Callable[[], int | None] | None = None,
    local_price_fn: Callable[[int, int], int] | None = None,
    phase: str = "all",
    gathered: bool = False,
    requested: str | None = None,
    backend: str | None = None,
    platform: str | None = None,
    per_node: int | None = None,
    stage: str | None = None,
    record: bool = False,
) -> RouteDecision:
    """Single source of truth for local-batch vs distributed-face dense-LA routing.

    Models BOTH the hard HBM capacity wall (staged ``local-batch`` vs ``room``) AND
    the 2D communication/utilization speed crossover (:func:`_speed_prefers_distributed`),
    uniformly across CUDA, ROCm, and CPU (zero hardcoded matrix extents, zero throwaway
    XLA compiles, zero cross-rank exchanges).
    """
    nb_i, n_i = int(nb), int(n)
    dt = np.dtype(dtype)
    if mesh is not None:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        ranks_eff = px * py
        plat = mesh_platform(mesh) if platform is None else str(platform)
        tiles_mesh = (n_i > 0 and n_i % px == 0 and n_i % py == 0)
        whole_mesh_ok = bool(whole_mesh_available) and tiles_mesh and (op != "matmul" or px == py)
    else:
        px = py = 1
        ranks_eff = max(1, int(ranks) if ranks is not None else 1)
        plat = "" if platform is None else str(platform)
        tiles_mesh = True
        whole_mesh_ok = bool(whole_mesh_available)

    single_ws = (int(workspace_bytes) if (op == "matmul" and workspace_bytes is not None)
                 else analytic_op_bytes(op, n_i, dt, width=width))
    shape_str = (f"({nb_i}, {n_i}, {n_i}) {dt.name}" if width is None
                 else f"({nb_i}, {n_i}, {int(width)}) {dt.name}")
    stage_name = f"distrib_la.{op}" if stage is None else str(stage)

    def _finish(route: str, local_batch: bool, rounds: int, per_rank: int,
                ws: int | None, reason: str) -> RouteDecision:
        if record:
            record_routing_decision(
                stage=stage_name, op=op, shape=shape_str,
                workspace_bytes=int(single_ws if ws is None else ws),
                room_bytes=None if room is None else int(room),
                route=route, reason=reason, platform=plat,
            )
        return RouteDecision(
            route=route, local_batch=local_batch, rounds=int(rounds), per_rank=int(per_rank),
            workspace_bytes=None if ws is None else int(ws),
            room_bytes=None if room is None else int(room), reason=reason, platform=plat,
        )

    def _eval_provider() -> int | None:
        return provider_bytes() if callable(provider_bytes) else provider_bytes

    req_norm = "" if requested is None else str(requested).strip().lower()
    if req_norm in ("cusolvermp", "scalapack", "elpa") and backend == req_norm:
        return _finish("distributed-face", False, 1, 0,
                       workspace_bytes if workspace_bytes is not None else _eval_provider(),
                       f"explicit vendor backend {backend!r}")
    if in_checked_retry():
        return _finish("distributed-face", False, 1, 0,
                       workspace_bytes if workspace_bytes is not None else _eval_provider(),
                       "checked retry stays on whole mesh")
    from lxkit import memory as _lx_memory
    if _lx_memory.force_distributed_la() and whole_mesh_ok and ranks_eff > 1:
        return _finish("distributed-face", False, 1, 0,
                       workspace_bytes if workspace_bytes is not None else _eval_provider(),
                       "LORRAX_FORCE_DISTRIBUTED_LA=1")
    if whole_mesh_ok and batch_reshard_underfilled(nb_i, ranks_eff):
        return _finish(
            "distributed-face", False, 1, 0,
            workspace_bytes if workspace_bytes is not None else _eval_provider(),
            f"batch_reshard underfilled at P={ranks_eff}: nb={nb_i} < {max(1, ranks_eff // 4)}",
        )

    per_node_eff = _effective_per_node(plat) if per_node is None else max(1, int(per_node))
    speed_backend = backend
    if not speed_backend or str(speed_backend).strip().lower() in (NATIVE, ONE_DEVICE, "auto", "distributed"):
        from distrib_la.resolve import _DISTRIBUTED_DEFAULT
        op_def = (
            "eigh"
            if str(op or "").strip().lower() in ("eigh", "normal_eigh", "checked_eigh")
            else str(op or "").strip().lower()
        )
        speed_backend = _DISTRIBUTED_DEFAULT.get((op_def, plat), speed_backend)
    speed_dist, u_local, eta_mp = _speed_prefers_distributed(
        nb_i, n_i, ranks_eff, dt, op=op, backend=speed_backend, per_node=per_node_eff,
    )
    prefer_mesh = bool(whole_mesh_ok) and speed_dist
    speed_why = (f"speed crossover: u={u_local:.2f} < eta_mp={eta_mp:.2f} "
                 f"(nb={nb_i}, P={ranks_eff}, n={n_i})")

    def _price(rounds: int, tried: int) -> int:
        if workspace_bytes is not None:
            return int(workspace_bytes)
        if local_price_fn is not None:
            return int(local_price_fn(rounds, tried))
        return analytic_op_bytes(
            op, n_i, dt, nb=nb_i, ranks=ranks_eff, rounds=rounds, width=width,
            mesh=mesh, include_face=True, phase=phase, gathered=gathered,
        )

    def _unopened_ctx_bytes() -> int:
        if mesh is None:
            return 0
        leg = _platform_leg(plat)
        if not getattr(leg, "accelerator", False):
            return 0
        leg_ctx = float(getattr(leg, "distributed_context", (0.0, ""))[0] or 0.0)
        if leg_ctx <= 0.0 or getattr(leg, "xla_allocator", "") == "bfc":
            return 0
        if str(op or "").strip().lower() == "matmul":
            return 0
        if backend in (NATIVE, ONE_DEVICE, NATIVE2D):
            return 0
        if _lx_memory.run().get("distributed_context_open", False):
            return 0
        if getattr(leg, "has_distributed_cholesky", leg.key == "CUDA"):
            from distrib_la import _cusolvermp
            if _cusolvermp.has_context(mesh):
                return 0
        return int(_lx_memory.contexts().at(ranks_eff))

    def _choose_when_fits(rounds: int, tried: int, price: int, fit_why: str) -> RouteDecision:
        if not prefer_mesh:
            return _finish("local-batch", True, rounds, tried, price, fit_why)
        ctx_extra = _unopened_ctx_bytes()
        if provider_bytes is None:
            dist_ws = price if workspace_bytes is not None else (single_ws // max(1, ranks_eff))
            dist_total = int(dist_ws) + ctx_extra
            if ctx_extra > 0 and room is not None and not room_test(lambda r, c=dist_total: c <= r, int(room)):
                return _finish("local-batch", True, rounds, tried, price,
                               "unopened distributed context exceeds room; local-batch fits")
            return _finish("distributed-face", False, 1, 0, dist_total, speed_why)
        mp = _eval_provider()
        if mp is not None:
            mp_total = int(mp) + ctx_extra
            if room is None or room_test(lambda r, p=mp_total: p <= r, int(room)):
                return _finish("distributed-face", False, 1, 0, mp_total, speed_why)
        return _finish("local-batch", True, rounds, tried, price,
                       "mesh provider exceeds room; local-batch fits")

    tried1 = -(-nb_i // ranks_eff)
    if room is None:
        ws1 = _price(1, tried1)
        allow_no_room = (workspace_bytes is None or backend in (NATIVE, ONE_DEVICE, None))
        if tiles_mesh and allow_no_room and ws1 <= ANALYTIC_TILE_BYTES and not prefer_mesh:
            return _finish("local-batch", True, 1, tried1, ws1,
                           f"ws {ws1 / (1 << 20):.1f} MiB <= tile target")
        if whole_mesh_ok:
            mp = ws1 if workspace_bytes is not None else _eval_provider()
            return _finish("distributed-face", False, 1, 0, mp,
                           speed_why if prefer_mesh else "no room budget on distributed plan")
        if not tiles_mesh:
            return _finish("local-batch", True, 1, tried1, ws1, f"n={n_i} does not tile mesh")
        if op == "matmul" and mesh is not None and px != py:
            return _finish("local-batch", True, 1, tried1, ws1,
                           f"matmul requires square mesh ({px}x{py})")
        return _finish("local-batch", True, 1, tried1, ws1, "local-only (no whole-mesh provider)")

    eff_room = int(room)
    if workspace_bytes is not None:
        ws = int(workspace_bytes)
        if eff_room <= 0 or not room_test(lambda r, w=ws: w <= r, eff_room):
            return _finish("distributed-face", False, 1, 0, ws,
                           f"ws {ws / (1 << 20):.1f} MiB > room {eff_room / (1 << 20):.1f} MiB")
        if not tiles_mesh:
            fit_note = f"n={n_i} does not tile mesh"
        elif op == "matmul" and mesh is not None and px != py:
            fit_note = f"matmul requires square mesh ({px}x{py})"
        elif not whole_mesh_available:
            fit_note = "local-only"
        else:
            fit_note = f"u={u_local:.2f} >= eta_mp={eta_mp:.2f}"
        return _choose_when_fits(
            1, tried1, ws,
            f"ws {ws / (1 << 20):.1f} MiB <= room {eff_room / (1 << 20):.1f} MiB ({fit_note})")

    if tiles_mesh and eff_room > 0 and room_test(lambda r, s=single_ws: s <= r, eff_room):
        per_rank = tried1
        while per_rank >= 1:
            rounds = -(-tried1 // per_rank)
            tried = -(-(-(-nb_i // rounds)) // ranks_eff)
            price = _price(rounds, tried)
            if room_test(lambda r, p=price: p <= r, eff_room):
                return _choose_when_fits(
                    rounds, tried, price,
                    f"fits room ({rounds} rd, {tried}/rank; "
                    f"{'full batch' if nb_i >= ranks_eff else f'u={u_local:.2f} >= eta_mp={eta_mp:.2f}'})")
            per_rank = room_test(
                lambda r, k=per_rank, p=price: min(k - 1, max(1, k * r // p)), eff_room)

    mesh_price = _eval_provider()
    reason = (f"n={n_i} does not tile mesh" if not tiles_mesh
              else f"local single-mat ws {single_ws / (1 << 30):.2f} GiB > room {eff_room / (1 << 30):.2f} GiB")
    return _finish("distributed-face", False, 1, 0, mesh_price, reason)


def place(op, mesh, nb, n, dtype, room, provider, mesh_bytes, phase="all", *,
          whole_mesh_available=True, backend: str | None = None) -> StackRoute:
    """Unified byte-driven analytic placement of an eigh stack ``(nb, n, n)`` in ``room`` bytes/rank.

    Thin wrapper over :func:`decide_route` returning a :class:`StackRoute` for
    :meth:`Plan.stack_route`.
    """
    dt = np.dtype(dtype)
    gathered_box: list[bool] = []
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    tile = math.lcm(px, py)
    n_pad = -(-int(n) // tile) * tile

    def _local_price(rounds: int, tried: int) -> int:
        if not gathered_box:
            gathered_box.append(
                False if (phase == "first" or op == "normal_eigh")
                else _gathered_admitted(mesh, (int(n), int(n)), dt, room)
            )
        from distrib_la.workspace import local_eigh_workspace
        local_ws = int(local_eigh_workspace(mesh, tried, int(n), dt, batched=True))
        base = int(_stack_bytes(op, mesh, nb, n, dt, rounds, phase, gathered_box[0]))
        if local_ws > 0 and op in ("eigh", "normal_eigh", "checked_eigh"):
            solver_tiles = (BATCH_EIGH_TILES - BATCH_EIGH_BASE_TILES) * tried * n_pad * n_pad * dt.itemsize
            base = max(0, base - solver_tiles)
        return base + local_ws

    dec = decide_route(
        op,
        nb=nb,
        n=n,
        dtype=dt,
        mesh=mesh,
        room=room,
        whole_mesh_available=whole_mesh_available,
        provider_bytes=mesh_bytes,
        local_price_fn=_local_price,
        phase=phase,
        backend=backend,
        stage=f"distrib_la.{op}",
        record=True,
    )
    if dec.local_batch:
        return StackRoute(ROUTE_BATCH_RESHARD, dec.per_rank, dec.rounds, dec.workspace_bytes, room)
    return StackRoute(provider, 0, 1, dec.workspace_bytes, room)


def _gathered_admitted(mesh, shape, dtype, room=None) -> bool:
    """Whether an eigh's gathered retry joins its chain: the gathered solve's compiled figure
    (the whole matrix, its vectors and the local solve's workspace on every rank) within
    GATHERED_EIGH_BYTES (capped at ``min(GATHERED_EIGH_BYTES, int(0.25 * room))`` on
    multi-rank meshes when ``room > 0`` so gathered retries never consume unbounded HBM).
    """
    from distrib_la.workspace import local_eigh_workspace
    n = int(shape[-1])
    item = np.dtype(dtype).itemsize
    extra = int(local_eigh_workspace(mesh, 1, n, dtype))
    # Sound analytical brackets around compiled_bytes(_gathered_program(mesh), ...) + extra:
    # avoids a ~0.84 s cold XLA compile when the decision is unambiguous, while falling
    # through to exact compiled pricing inside the boundary band (preserving 1-byte exactness).
    multi_rank = int(mesh.size) > 1
    lower = (2 if multi_rank else 1) * n * n * item + extra
    upper = 8 * n * n * item + (32 << 20) + extra
    if multi_rank:
        if room is None:
            if upper <= GATHERED_EIGH_BYTES:
                return True
            if lower > GATHERED_EIGH_BYTES:
                return False
            need = (compiled_bytes(_gathered_program(mesh), mesh, tuple(int(v) for v in shape), dtype)
                    + extra)
            return need <= GATHERED_EIGH_BYTES

        def _cap(r: int) -> int:
            return 0 if r <= 0 else min(GATHERED_EIGH_BYTES, int(0.25 * r))

        if room_test(lambda r, ub=upper: r is not None and ub <= _cap(int(r)), room):
            return True
        if room_test(lambda r, lb=lower: r is None or lb > _cap(int(r)), room):
            return False
        need = (compiled_bytes(_gathered_program(mesh), mesh, tuple(int(v) for v in shape), dtype)
                + extra)
        return bool(room_test(lambda r, nd=need: r is not None and nd <= _cap(int(r)), room))

    if upper <= GATHERED_EIGH_BYTES:
        return True
    if room is None:
        if lower > GATHERED_EIGH_BYTES:
            return False
    else:
        if room_test(lambda r, ub=upper: r is not None and ub <= r, room):
            return True
        if lower > GATHERED_EIGH_BYTES and not room_test(lambda r, lb=lower: r is not None and lb <= r, room):
            return False
    need = (compiled_bytes(_gathered_program(mesh), mesh, tuple(int(v) for v in shape), dtype)
            + extra)
    return need <= GATHERED_EIGH_BYTES or room_test(lambda r, nd=need: r is not None and nd <= r, room)


def _reshard_stack_program(op: str, mesh: Mesh, shape: tuple, dtype: str, rounds: int, phase: str, cut=None,
                           gathered=False):
    """The jitted route-(c) program for one face stack and ``phase`` (:data:`PHASES`).

    ``rounds`` slices (:func:`distrib_la._batch_reshard.reshard_rounds_call`),
    and for an eigh the service's probe check on the Hermitian part of the
    input (:func:`_local_eigh_errors`) with the distributed eigh's chain:
    the first attempt, then shifted slice by slice (vectors
    re-orthonormalized by each slice's GEMMs), then gathered when admitted. Returns
    ``((values, vectors), failed)``; a result no attempt repairs is
    NaN-poisoned, ``failed`` set and, outside ``"first"``, named (GATE
    distrib_la_result_check). ``normal_eigh`` (polar's right singular
    vectors) returns ``(values, vectors)`` and is not probe-checked here.
    """
    canon_gathered = False if (phase == "first" or op == "normal_eigh") else bool(gathered)
    return _reshard_stack_program_cached(
        op, mesh, tuple(shape), str(dtype), int(rounds), phase, cut, canon_gathered)


@lru_cache(maxsize=None)
def _reshard_stack_program_cached(op: str, mesh: Mesh, shape: tuple, dtype: str, rounds: int,
                                  phase: str, cut, gathered: bool):
    from distrib_la._batch_reshard import reshard_rounds_call
    from distrib_la._result_check import checked, eigh_layout
    solve = partial(reshard_rounds_call, op, mesh, rounds=int(rounds))
    replicated = NamedSharding(mesh, P())
    out = (replicated, NamedSharding(mesh, P(None, "x", "y")))
    if op == "normal_eigh":
        return jax.jit(solve, out_shardings=out)
    attempts = [solve, partial(reshard_rounds_call, op, mesh, rounds=int(rounds), shifted=True)]
    if gathered:
        attempts.append(partial(_gathered_eigh, mesh=mesh))
    attempts = {"first": attempts[:1], "retry": attempts[1:], "all": attempts}[phase]
    def _run_checked(a):
        return checked("eigh", tuple(attempts), lambda r: _local_eigh_errors(a, *r, mesh=mesh, cut=cut),
                       (a,), constrain=eigh_layout(mesh, 3),
                       final=phase != "first", mesh=mesh)
    return jax.jit(_run_checked, out_shardings=(out, replicated))


def _local_eigh_errors(a, values, vectors, *, mesh=None, cut=None):
    """:func:`distrib_la._result_check.eigh_errors` against Herm(a) = (a + a^H)/2,
    the matrix the local solver diagonalizes (``jnp.linalg.eigh`` symmetrizes
    its input). a^H V X is read as (X^H V^H a)^H, so the face-tiled stack is
    never transposed."""
    from distrib_la._result_check import _all_ranks, _face, _norm, _rows, safe_residual_ratio, used_probes
    x, used = used_probes(values, vectors.dtype, cut)
    vx = vectors @ x
    left = jnp.conj(jnp.swapaxes(jnp.conj(jnp.swapaxes(vx, -1, -2)) @ a, -1, -2))
    nd = a.ndim
    norm_x = _norm(x)
    gram = jnp.conj(jnp.swapaxes(vectors, -1, -2)) @ vx - x
    residual = safe_residual_ratio(
        _norm(0.5 * (a @ vx + left) - vectors @ (values[..., :, None] * x), mesh, _rows(nd)),
        _norm(a, mesh, _face(nd)),
        norm_x,
        dtype=values.dtype,
    )
    orthogonality = safe_residual_ratio(
        _norm(gram if used is None else jnp.where(used, gram, 0), mesh, _rows(nd)),
        norm_x,
        dtype=values.dtype,
    )
    finite = _all_ranks(jnp.all(jnp.isfinite(values)), mesh)
    return (jnp.where(finite, jnp.max(residual), jnp.inf),
            jnp.where(finite, jnp.max(orthogonality), jnp.inf))


def ensure_sharding(x, sharding: NamedSharding):
    """Put ``x`` on ``sharding`` — THE one FFI-adjacent reshard helper.

    Traced (inside a ``jit``) → ``with_sharding_constraint``.  Concrete and
    already there → returned untouched, so a caller that already built the
    operand in the contract layout pays nothing.  Concrete and elsewhere →
    ``device_put``.

    Every FFI call site used to spell one of those three by hand and got to
    pick a different one; picking wrong is either a silent extra copy of an
    ``(n, n)`` c128 tile or, at P > 1, an operand-sharding error minutes
    into a run.
    """
    if isinstance(x, jax.core.Tracer):
        return jax.lax.with_sharding_constraint(x, sharding)
    have = getattr(x, "sharding", None)
    # Compare (mesh, spec), not the sharding objects: a jit output and a
    # hand-built NamedSharding of the same layout can differ in
    # ``memory_kind`` and compare unequal, which would turn "already in the
    # contract" into a pointless device_put of an (n, n) c128 tile.
    if (getattr(have, "spec", None) == sharding.spec
            and getattr(have, "mesh", None) == sharding.mesh):
        return x
    # Process-local for host/uncommitted operands (a global jax.Array is
    # handed straight to ``device_put`` inside the helper — a genuine
    # reshard).  Plain ``device_put`` of host numpy onto a multi-process
    # sharding fires JAX's hidden ``assert_equal`` all-gather at
    # P × x.nbytes — for an (n, n) c128 FFI operand, exactly the class of
    # silent cost this helper exists to prevent.
    from distrib_la._collectives import device_put_process_local
    return device_put_process_local(x, sharding)


def _is_batch_layout(A, mesh) -> bool:
    """A rank-3 stack at P(('x','y'), None, None) on a mesh with more than one rank."""
    if getattr(A, "ndim", 0) != 3 or int(mesh.shape["x"]) * int(mesh.shape["y"]) == 1:
        return False
    have = getattr(A, "sharding", None)
    return have is not None and have.is_equivalent_to(
        NamedSharding(mesh, P(("x", "y"), None, None)), 3)


def _eigh_columns(backend: str, lam, Q):
    """Normalise an FFI eigh result to TRUE column eigenvectors.

    ``A @ Q == Q @ diag(lam)``.  cuSOLVERMp's wrapper returns the raw
    device buffer, whose documented layout is the conjugate transpose of
    that; ELPA and ScaLAPACK already return columns.  This is the ONE
    place the difference is known — it used to live inside ``dispatch_eigh``
    only, so anything reaching a backend module directly had to remember it
    independently, and the serial dispatch path silently returned ROWS on
    the only platform that took it.

    RANK-AGNOSTIC: the transpose is on the LAST TWO axes, so one normaliser
    serves an ``(n, n)`` tile and a ``(nq, n, n)`` stack alike.  It has to
    be, because the SAME normaliser is the ``post`` of both routes in
    :attr:`Plan.batched_route`: the scan hands it one tile per iteration
    and a stacked entry hands it the whole stack.  The day cuSOLVERMp
    grows a ``batched_distributed_eigh``, one ``_IMPL`` row flips this
    function's operand from ``(n, n)`` to ``(nq, n, n)`` with no other
    edit, and the old ``.T`` (reverse ALL axes) would have silently
    returned ``(n, n, nq)``.
    """
    if backend == "cusolvermp":
        return lam, jnp.conj(jnp.swapaxes(Q, -1, -2))
    return lam, Q


#: The compiled bytes a gathered retry may take when the plan has no room (a cap on a
#: compiled figure: XLA reserves the retry in every program that contains the eigh).
GATHERED_EIGH_BYTES = 64 << 20


@lru_cache(maxsize=None)
def _gathered_program(mesh):
    return jax.jit(partial(_gathered_eigh, mesh=mesh))


def _gathered_eigh(A, *, mesh):
    """Eigh of the whole matrix on every rank: the last retry of a checked distributed eigh."""
    whole = jax.lax.with_sharding_constraint(A, NamedSharding(mesh, P()))
    values, vectors = native_eigh(whole)
    face = NamedSharding(mesh, P(*([None] * (A.ndim - 2)), "x", "y"))
    return values, jax.lax.with_sharding_constraint(vectors, face)


#: (op, backend) → how to call it.
#:
#:   one         attribute implementing the SINGLE-tile form, or None
#:   many        attribute implementing the STACKED form, or None
#:   post        result normaliser, applied to both forms
#:
#: A missing ``many`` is filled in by scanning ``one`` — that is what
#: :meth:`Plan.batched` IS.  A missing ``one`` means the library only ever
#: factors a whole stack (one descriptor, one workspace), so there is no
#: single-tile call to scan and the stacked entry is the only route.
#:
#: ``cholesky``'s one library entry (cuSOLVERMp's batched potrf) returns a HANDLE
#: object carrying the block-cyclic geometry; :func:`distrib_la.factor` is where
#: it is handled.
#: The agreed size-route costs of a ``distributed`` plan resolved to ``one_device``, one per
#: room-free call signature (:func:`_measured_rounds`' on-disk key; None where no library
#: resolves).  The room is applied per call: a new room is arithmetic, with no exchange, no
#: disk read and no compile.
_MEASURED: dict = {}
#: Library plans of :meth:`Plan._library_plan`, one per (op, mesh, n, route, library).
_LIBRARY_PLANS: dict = {}


def _program_bytes(fn, abstract) -> int | None:
    """Per-device bytes a compiled program allocates beside its arguments: XLA's
    ``memory_analysis`` temp + output, less the outputs aliased to arguments.  None where the
    backend reports no analysis.

    Runs inside :func:`distrib_la._cusolvermp.pricing_only` so abstract pricing compiles
    never bootstrap a live NCCL/cuSOLVERMp context; reuses :func:`_executable` when ``fn``
    is already a canonical ``jax.jit`` program.
    """
    from distrib_la._cusolvermp import pricing_only
    with pricing_only():
        if hasattr(fn, "lower"):
            return _analysis_bytes(_executable(fn, abstract))
        return _analysis_bytes(jax.jit(fn).lower(*abstract).compile())


def workspace_bytes_per_rank(plan, op, shapes, dtype, *, checked=False) -> int:
    """Dense-plan scratch allocated outside compiled buffers.

    Delegates to :func:`distrib_la.workspace.workspace_bytes_per_rank` (which
    guards unopened CUDA cuSOLVERMp contexts with the sound distributed upper
    bound so workspace pricing never bootstraps a live cuSOLVERMp NCCL context).
    """
    from distrib_la import workspace as _ws
    return _ws.workspace_bytes_per_rank(
        plan, op, shapes, dtype, checked=checked, _platform=mesh_platform(plan.mesh),
    )


def _analysis_bytes(executable) -> int | None:
    """An executable's ``memory_analysis`` temp + output less aliased outputs, or None."""
    stats = executable.memory_analysis()
    if stats is None:
        return None
    return (int(stats.temp_size_in_bytes) + int(stats.output_size_in_bytes)
            - int(getattr(stats, "alias_size_in_bytes", 0) or 0))


def _route_c_round_floor_bytes(
    mesh, nb: int, n: int, dtype, r: int, share: int, *, phase: str = "first",
) -> int:
    """Zero-compile analytic lower bound on route-(c) ``Plan._admitted`` bytes/rank."""
    from distrib_la.workspace import local_eigh_workspace
    ranks = max(1, int(mesh.size))
    dt = np.dtype(dtype)
    item = int(dt.itemsize)
    real_item = int(np.empty((), dt).real.dtype.itemsize)
    mat_bytes = int(n) * int(n) * item
    out_lb = (int(nb) * mat_bytes) // ranks + int(nb) * int(n) * real_item
    if ranks > 1:
        active_mats = (
            int(share) if (int(r) == 1 or phase == "retry")
            else (max(1, 2 * (int(share) // 2)) if int(share) >= 2 else 1)
        )
    else:
        active_mats = 0
    return out_lb + active_mats * mat_bytes + int(
        local_eigh_workspace(mesh, int(share), int(n), dt, batched=True)
    )


def eigh_rounds(nb: int, ranks: int, start: int = 1) -> tuple:
    """Route-(c) ``(rounds, local_share)`` candidates, doubling while the share shrinks."""
    nb, ranks, start = int(nb), int(ranks), int(start)
    if min(nb, ranks, start) < 1:
        raise ValueError('eigh rounds need positive batch, ranks and start')
    share = lambda r: -(-(-(-nb // r)) // ranks)
    tries = [start]
    while tries[-1] < nb and share(min(nb, 2 * tries[-1])) < share(tries[-1]):
        tries.append(min(nb, 2 * tries[-1]))
    return tuple((r, share(r)) for r in tries)


#: Agreements per signature hash in this process (used by distrib_la.nonnegative).
_AGREE_GEN: dict = {}


def _exchange(tag: str, payload: dict) -> list:
    """Every process's ``payload`` (JSON), in process order, through host MPI or the
    coordination service's key-value store: no device work and no device sync.

    For large meshes (``P >= 64``), prefers an already-initialized host MPI
    ``COMM_WORLD.allgather`` (O(log P)) and otherwise aggregates via rank 0
    (O(P) total KV pulls instead of O(P^2)). Deletes KV keys after all ranks
    have consumed the exchange when the client supports ``key_value_delete``.
    """
    import json
    import sys
    count = int(jax.process_count())
    if count == 1:
        return [payload]
    me = int(jax.process_index())
    if count >= 64:
        try:
            mpi_live = "mpi4py.MPI" in sys.modules
            if not mpi_live:
                import ctypes
                fn = getattr(ctypes.CDLL(None), "MPI_Initialized", None)
                if fn is not None:
                    flag = ctypes.c_int(0)
                    mpi_live = (int(fn(ctypes.byref(flag))) == 0 and int(flag.value) != 0)
            if mpi_live:
                import mpi4py
                saved_rc = None
                if "mpi4py.MPI" not in sys.modules:
                    saved_rc = (mpi4py.rc.initialize, mpi4py.rc.finalize)
                    mpi4py.rc.initialize = False
                    mpi4py.rc.finalize = False
                try:
                    from mpi4py import MPI as _MPI
                finally:
                    if saved_rc is not None:
                        mpi4py.rc.initialize, mpi4py.rc.finalize = saved_rc
                if _MPI.Is_initialized() and not _MPI.Is_finalized():
                    _comm = _MPI.COMM_WORLD
                    if int(_comm.Get_size()) == count:
                        pairs = _comm.allgather((me, payload))
                        by_rank = {int(r): p for r, p in pairs}
                        if len(by_rank) == count and set(by_rank) == set(range(count)):
                            return [by_rank[r] for r in range(count)]
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("distrib_la._exchange MPI fast-path unavailable: %s", exc)
    from jax._src.distributed import global_state
    from distrib_la._collectives import _wait_for_bootstrap
    client = global_state.client
    gen = _AGREE_GEN[tag] = _AGREE_GEN.get(tag, -1) + 1
    base = f"distrib_la/measured/{tag}/{gen}"
    client.key_value_set_bytes(f"{base}/rank/{me}", json.dumps(payload).encode())
    if client.key_value_increment(f"{base}/arrived", 1) == count:
        client.key_value_set_bytes(f"{base}/complete", b"1")
    if count >= 64:
        if me == 0:
            _wait_for_bootstrap(client, f"{base}/complete", me, "every rank's measured route costs")
            rows = {int(key.rsplit('/', 1)[-1]): value
                    for key, value in client.key_value_dir_get_bytes(f"{base}/rank")}
            if set(rows) != set(range(count)):
                client.key_value_set_bytes(f"{base}/packed", b"ERR:missing_ranks")
                raise RuntimeError('distrib_la measured route costs: completed directory has missing ranks')
            result = [json.loads(rows[r]) for r in range(count)]
            client.key_value_set_bytes(f"{base}/packed", json.dumps(result).encode())
        else:
            packed = _wait_for_bootstrap(client, f"{base}/packed", me, "rank 0's packed measured route costs")
            packed_str = packed.decode("utf-8", errors="replace") if isinstance(packed, (bytes, bytearray)) else str(packed)
            if packed_str == "ERR:missing_ranks":
                raise RuntimeError('distrib_la measured route costs: completed directory has missing ranks')
            result = json.loads(packed_str)
    else:
        _wait_for_bootstrap(client, f"{base}/complete", me, "every rank's measured route costs")
        rows = {int(key.rsplit('/', 1)[-1]): value
                for key, value in client.key_value_dir_get_bytes(f"{base}/rank")}
        if set(rows) != set(range(count)):
            raise RuntimeError('distrib_la measured route costs: completed directory has missing ranks')
        result = [json.loads(rows[r]) for r in range(count)]
    kv_delete = getattr(client, "key_value_delete", None)
    if callable(kv_delete):
        if client.key_value_increment(f"{base}/done", 1) == count:
            try:
                kv_delete(base)
            except (AttributeError, RuntimeError) as exc:
                _LOG.debug("distrib_la._exchange KV cleanup for %s skipped: %s", base, exc)
    return result


def _measured_rounds(p, A, args, single: bool = False):
    """Round selector for ``distributed`` plans resolved to ``one_device`` via :func:`decide_route`.

    Admits analytic fit / 2D speed crossover with zero XLA compiles; only inside the
    boundary band (``single_ws <= room < stack_ws``) verifies actual compiled footprint.
    """
    from distrib_la import loader as _dla_loader, resolve as _resolve
    dtypes = (A.dtype,) + tuple(x.dtype for x in args)
    shapes = (tuple(int(s) for s in A.shape),) + tuple(tuple(int(s) for s in x.shape) for x in args)
    room = None if p.budget_bytes is None else int(p.budget_bytes)
    if room is None:
        return 1 if single else None
    platform = _resolve.mesh_platform(p.mesh)
    library = _resolve._DISTRIBUTED_DEFAULT.get((p.op, platform))
    px, py = int(p.mesh.shape["x"]), int(p.mesh.shape["y"])
    ranks = px * py
    nb, n = (1 if single else int(shapes[0][0])), int(shapes[0][-1])
    width_eff = int(shapes[1][-1]) if p.op == "solve_lu" and len(shapes) > 1 else n
    whole_avail = (
        bool(p._whole_mesh_usable(n=n, backend=library))
        if hasattr(p, "_whole_mesh_usable")
        else True
    )
    dec = decide_route(
        p.op, nb=nb, n=n, dtype=dtypes[0], mesh=p.mesh, room=room,
        width=width_eff, whole_mesh_available=whole_avail, backend=library,
        platform=platform, stage=f"distrib_la.{p.op}", record=True,
    )
    if dec.local_batch:
        key = (p.op, _resolve.mesh_key(p.mesh), shapes, tuple(str(d) for d in dtypes),
               room, p.requested_batched_route, bool(single))
        ws = int(dec.workspace_bytes or 0)
        line = (f"{p.op} 'distributed' {'x'.join(map(str, shapes[0]))} on the "
                f"{px}x{py} {platform} mesh: analytic "
                f"({ws / 1e9:.4f} GB <= room {room / 1e9:.2f} GB) "
                f"-> one_device in {dec.rounds} round(s)")
        _resolve._SIZE_DECISIONS.setdefault(("measured",) + key, line)
        _resolve.announce_once(("distrib_la.plan", "measured", key),
                               f"  [distrib_la.plan] {line}", scope="rank0")
        return dec.rounds

    from lxkit import memory as _lx_memory
    tiles_mesh = (n > 0 and n % px == 0 and n % py == 0)
    prefer_speed, _, _ = _speed_prefers_distributed(
        nb, n, ranks, dtypes[0], op=p.op, backend=library,
        per_node=_effective_per_node(platform),
    )
    policy_handoff = whole_avail and (
        in_checked_retry()
        or (tiles_mesh and ranks > 1 and _lx_memory.force_distributed_la())
        or (tiles_mesh and batch_reshard_underfilled(nb, ranks))
        or (tiles_mesh and prefer_speed and room_test(
            lambda rr, s=analytic_op_bytes(p.op, n, dtypes[0], width=width_eff): s <= rr, room))
    )
    if policy_handoff:
        try:
            p._library_plan()
        except (RuntimeError, ValueError, _dla_loader.LibraryNotBuilt) as exc:
            if "GATE " in str(exc):
                raise
            note = (f"  [distrib_la.plan] {p.op} distributed library plan probe fell back "
                    f"({type(exc).__name__}: {exc})")
            if _resolve.announce_once(
                ("distrib_la.plan", "lib_probe_fallback", p.op, type(exc).__name__, str(exc)),
                note, scope="rank0",
            ):
                _LOG.warning("%s", note.strip())
            return decide_route(
                p.op, nb=nb, n=n, dtype=dtypes[0], mesh=p.mesh, room=room,
                width=width_eff, whole_mesh_available=False, platform=platform,
            ).rounds
        return 0

    candidates = [1] if single else [r for r, _ in eigh_rounds(nb, ranks)]
    costs: dict[int, int] = {}
    for r in candidates:
        c_r = analytic_op_bytes(
            p.op, n, dtypes[0],
            nb=nb, ranks=ranks, rounds=r, width=width_eff,
            mesh=p.mesh, include_face=not single, phase="first",
        )
        leg = _platform_leg(platform)
        if getattr(leg, "eigh_workspace_external", leg.key == "CUDA"):
            from distrib_la import workspace as _ws
            if p.op == "solve_lu":
                c_r += int(_ws.local_lu_workspace(p.mesh, n, dtypes[0]))
            elif p.op == "eigh":
                sh_r = 1 if single else max(1, -(-(-(-nb // r)) // ranks))
                c_r += int(_ws.local_eigh_workspace(p.mesh, sh_r, n, dtypes[0], batched=not single))
        costs[r] = int(c_r)

    if not costs or all(c is None for c in costs.values()):
        return None
    fits = [r for r in candidates
            if costs.get(r) is not None and room_test(lambda rr, c=costs[r]: c <= rr, room)]
    if fits:
        chosen = fits[0]
        record_routing_decision(
            stage=f"distrib_la.{p.op}", op=p.op,
            shape=f"{shapes[0]} {np.dtype(dtypes[0]).name}",
            workspace_bytes=int(costs[chosen]), room_bytes=int(room),
            route="local-batch", reason=f"boundary check fits in {chosen} round(s)",
            platform=platform,
        )
        return chosen
    try:
        p._library_plan()
    except (RuntimeError, ValueError, _dla_loader.LibraryNotBuilt) as exc:
        if "GATE " in str(exc):
            raise
        note = (f"  [distrib_la.plan] {p.op} distributed library plan fallback "
                f"({type(exc).__name__}: {exc})")
        if _resolve.announce_once(
            ("distrib_la.plan", "lib_fallback", p.op, type(exc).__name__, str(exc)),
            note, scope="rank0",
        ):
            _LOG.warning("%s", note.strip())
        return None
    record_routing_decision(
        stage=f"distrib_la.{p.op}", op=p.op,
        shape=f"{shapes[0]} {np.dtype(dtypes[0]).name}",
        workspace_bytes=min(c for c in costs.values() if c is not None),
        room_bytes=int(room), route="distributed-face",
        reason=f"one_device exceeds room {room / (1 << 30):.2f} GiB -> {library}",
        platform=platform,
    )
    return 0


_IMPL: dict[tuple[str, str], dict[str, Any]] = {
    ("eigh", "cusolvermp"):     dict(one="distributed_eigh",
                                     many="batched_distributed_eigh",
                                     post=_eigh_columns),
    ("eigh", "elpa"):           dict(one="distributed_eigh",
                                     many="batched_distributed_eigh",
                                     post=_eigh_columns),
    ("eigh", "scalapack"):      dict(one="distributed_eigh",
                                     many="batched_distributed_eigh",
                                     post=_eigh_columns),
    ("cholesky", "cusolvermp"): dict(one=None,
                                     many="batched_distributed_cholesky",
                                     post=None),
    ("solve_lu", "cusolvermp"): dict(one=None,
                                     many="batched_distributed_solve_lu",
                                     post=None),
    ("solve_lu", "scalapack"):  dict(one=None,
                                     many="batched_distributed_solve_lu",
                                     post=None),
    # one_device (the size route of ``distributed``): pure JAX with the FFI
    # operand contract, so the checked chain and every route apply to it as
    # to a library.  Its stacked entry is route (c) in bounded rounds.
    ("eigh", ONE_DEVICE):       dict(one="distributed_eigh",
                                     many="batched_distributed_eigh",
                                     post=_eigh_columns),
    ("solve_lu", ONE_DEVICE):   dict(one=None,
                                     many="batched_distributed_solve_lu",
                                     post=None),
    # native2d is pure JAX, but it routes through the same table: its
    # kernel is a single lax.map over the whole q axis, so it has a
    # stacked entry and no single-tile one, exactly like cuSOLVERMp's
    # batched potrf.  Nothing about calling it is special-cased.
    ("cholesky", NATIVE2D):     dict(one=None, many="cholesky", post=None),
    ("solve_lu", NATIVE2D):     dict(one=None, many="batched_distributed_solve_lu", post=None),
}

#: Ops whose ``native`` path is a single JAX call the plan can run itself.
#: ``cholesky``/``solve_lu`` are not: their native routes are the
#: replicated dense factor / per-q ridged solve chosen by a channel policy
#: this module has no business duplicating.
_NATIVE_CALLABLE = {"eigh": lambda A, *a, **k: native_eigh(A)}

#: Which operands an op donates BY DEFAULT (``donate=False``).  Explicit
#: opt-in donation is declared in :data:`DONATABLE` — callers that want buffer
#: donation pass ``donate=True`` to :meth:`Plan.__call__` or
#: :meth:`Plan.batched`; under the default ``donate=False``, every backend
#: preserves all input operands live and valid after the call.
DONATES: dict[str, tuple[int, ...]] = {
    "eigh":     (),
    "cholesky": (),
    "solve_lu": (),
}

#: Which positional operands an op CAN donate when called with ``donate=True``.
DONATABLE: dict[str, tuple[int, ...]] = {
    "eigh":     (0,),
    "cholesky": (0,),
    "solve_lu": (0, 1),
}


@lru_cache(maxsize=None)
def _native2d_trace_fn(impl: Callable, mesh: Mesh) -> Callable:
    """Keep one trace-safe callable for equivalent native2d plans.

    Only the implementation and mesh are captured; extent and numerical
    operands remain traced. Reusing this callable lets outer cached kernels
    retain their identity across newly resolved plans.
    """
    return lambda *args, **kw: impl(*args, mesh=mesh, **kw)


def _describe_stack(route: StackRoute) -> str:
    """One phrase for a decided stack route (log line and :meth:`Plan.describe`)."""
    gb = lambda v: "n/a" if v is None else f"{v / 1e9:.2f} GB"
    sized = ", compiled, never run" if route.program_bytes is not None else ""
    if route.route == ROUTE_BATCH_RESHARD:
        return (f"{route.route}, {route.per_rank} whole matrix(es) per rank, "
                f"{route.rounds} round(s), {gb(route.program_bytes)}/rank of room "
                f"{gb(route.room)}{sized}")
    if route.program_bytes is None:
        return f"{route.route} on the whole mesh (unpriced on this host; room {gb(route.room)})"
    return f"{route.route} on the whole mesh ({gb(route.program_bytes)}/rank of room {gb(route.room)}{sized})"


def _eigh_sketch(a, mesh=None):
    """Pre-solve Hermitian sketch ``(A^H W, ||A||_F)`` so donated eigh never reads ``A`` post-solve."""
    from distrib_la._result_check import matrix_sketch
    return matrix_sketch(a, mesh=mesh)


def _eigh_errors_from_sketch(sketch, values, vectors, *, mesh=None, cut=None):
    """Largest probe residual and orthogonality error using pre-solve ``(A^H W, ||A||_F)`` only."""
    from lxkit import ordered_psum
    from distrib_la._result_check import (
        PROBES,
        _all_ranks,
        _face_probe_product,
        _norm,
        _probe_rows,
        _rows,
        probes,
        safe_residual_ratio,
        used_probes,
    )

    ahw, norm_a = sketch
    nd = vectors.ndim
    n = int(vectors.shape[-2])          # the matrix's side; ``vectors`` may hold fewer columns
    x, used = used_probes(values, vectors.dtype, cut)
    vx = _face_probe_product(vectors, x, mesh=mesh)
    vwx = _face_probe_product(vectors, values[..., :, None] * x, mesh=mesh)
    gram = _face_probe_product(vectors, vx, mesh=mesh, adjoint=True) - x
    norm_probes = x if mesh is None else jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P()))
    norm_x = _norm(norm_probes)
    w = probes(n, vectors.dtype, salt=1)
    if mesh is None:
        proj_lhs = jnp.conj(jnp.swapaxes(ahw, -1, -2)) @ vx
        proj_rhs = jnp.conj(w.T) @ vwx
    else:
        ahw_x = _probe_rows(ahw, mesh=mesh, source="y", target="x")
        w_x = jax.lax.with_sharding_constraint(w, NamedSharding(mesh, P("x", None)))

        @jax.shard_map(
            mesh=mesh,
            in_specs=(_rows(nd, "x"), _rows(nd, "x"), _rows(nd, "x"), P("x", None)),
            out_specs=(P(), P()),
            check_vma=False,
        )
        def _proj(ahw_loc, vx_loc, vwx_loc, w_loc):
            lhs = ordered_psum(jnp.einsum("...ik,...ij->...kj", jnp.conj(ahw_loc), vx_loc), "x")
            rhs = ordered_psum(jnp.einsum("ik,...ij->...kj", jnp.conj(w_loc), vwx_loc), "x")
            return lhs, rhs

        proj_lhs, proj_rhs = _proj(ahw_x, vx, vwx, w_x)
    diff = proj_lhs - proj_rhs
    residual = safe_residual_ratio(
        _norm(diff),
        norm_a,
        norm_x,
        scale=np.sqrt(PROBES),
        dtype=values.dtype,
    )
    orthogonality = safe_residual_ratio(
        _norm(
            gram if used is None else jnp.where(used, gram, 0),
            mesh,
            _rows(nd, "y" if mesh is not None else "x"),
        ),
        norm_x,
        dtype=values.dtype,
    )
    finite = _all_ranks(jnp.all(jnp.isfinite(values)), mesh)
    return (
        jnp.where(finite, jnp.max(residual), jnp.inf),
        jnp.where(finite, jnp.max(orthogonality), jnp.inf),
    )


@dataclass(frozen=True)
class Plan:
    """A resolved linear-algebra call: backend + layout contract + call.

    Construct with :func:`plan`; never instantiate directly (the
    constructor does no guard checking, :func:`plan` does).

    Attributes
    ----------
    op, requested, backend
        The op, what the caller asked for, and what
        :func:`~distrib_la.resolve.resolve_backend` returned.  ``backend``
        is ``'native'`` or a concrete backend name.
    mesh, n
        The ``('x','y')`` mesh, and the matrix extent if the caller pinned
        one (which also runs the divisibility guard at resolve time).
    in_sharding, batch_in_sharding
        WHERE an operand has to live for this plan: ``P('x','y')`` for a
        single tile, ``P(None,'x','y')`` for a stack.  ``None`` on an
        automatic native plan, which accepts any layout; an explicit
        batch-reshard native plan exposes the face shardings because staged
        movement starts from that contract.
    requested_batched_route
        The construction-time public selection, ``'auto'`` or
        ``'batch_reshard'``. :attr:`batched_route` is the resolved route.
    donates
        Which positional operands this OP donates — see :data:`DONATES`.
    budget_bytes
        The caller's room per rank beside its own live set, or ``None``. With
        ``'auto'`` requested and a budget given, each eigh stack's route is
        the service's capacity decision (:meth:`stack_route`): route (c) when
        the compiled program that runs it fits, otherwise the provider.
    capacity_refusal
        ``None``, or why an ``auto`` eigh plan with a room has no capacity
        route on this mesh (:func:`~distrib_la.resolve.resolve_eigh_capacity`).
        Such a plan is native: it runs route (c) wherever a stack fits the
        room and refuses by name where one does not (:meth:`require_capacity`).
    """

    op: str
    requested: str
    backend: str
    mesh: Mesh
    n: int | None
    in_sharding: NamedSharding | None
    batch_in_sharding: NamedSharding | None
    requested_batched_route: str = BATCHED_ROUTE_DEFAULT
    # A decision input, never program identity: plans that differ only by
    # room are equal, so every program cached on a plan is shared across
    # rooms (the room enters no HLO; the decided route does, per shape).
    budget_bytes: int | None = field(default=None, compare=False)
    capacity_refusal: str | None = None
    #: What the ``distributed`` size route decided (resolve guard 1b), or None.
    size_route: str | None = field(default=None, compare=False)
    #: Set when the room is 0 because an admitted over-budget stage exhausted it
    #: (:class:`RoomExhausted`): the whole mesh with a warning, not a refusal.
    room_exhausted: RoomExhausted | None = field(default=None, compare=False)
    #: A plan for pricing only (``distrib_la.workspace`` queries, ``known_route``):
    #: built with no room, it may never decide or run a stack (:meth:`stack_route`).
    price_only: bool = False

    def __post_init__(self):
        # Plan construction (plan() and every dataclasses.replace) is where a missing room
        # is refused: a room-0 plan whose stacks the room decides would refuse every one,
        # far from the caller that forgot it.
        if self.price_only or not self.room_decides:
            return
        if int(self.budget_bytes) > 0 or self.room_exhausted is not None:
            return
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        raise RuntimeError(
            f"GATE distrib_la_room: got: an executing {self.op} plan (n={self.n}) on the {px}x{py} "
            f"mesh with room 0 and no stage that exhausted it; want: the caller's room per rank "
            f"(> 0), RoomExhausted(stage, ...) where an admitted over-budget stage leaves none, "
            f"or plan(..., price_only=True) to price; why: room 0 refuses every stack; "
            f"caller: {_plan_caller()}")

    @property
    def room_decides(self) -> bool:
        """True when :meth:`stack_route` decides this plan's eigh stacks from its room."""
        if (self.op != "eigh" or self.requested_batched_route != "auto" or self.budget_bytes is None
                or (self.is_native and self.capacity_refusal is None)
                or self.batched_route == ROUTE_BATCH_RESHARD):
            return False
        return int(self.mesh.shape["x"]) * int(self.mesh.shape["y"]) > 1

    # ---- introspection -------------------------------------------------
    @property
    def is_native(self) -> bool:
        """True when the resolved backend is the native JAX path."""
        return self.backend == NATIVE

    @property
    def supports_donated_first(self) -> bool:
        """True when first-phase in-place donation is supported by this plan's provider (cuSOLVERMp only, never ELPA)."""
        return self.backend == "cusolvermp"

    def solves_in_place(self, shape, dtype) -> bool:
        """Whether an eager ``batched(A, donate=True)`` of the eigh stack ``shape`` consumes ``A``:
        the whole-mesh cuSOLVERMp solve in the operand's own tiles."""
        lib_be = self._whole_mesh_backend() if self._whole_mesh_usable() else self.backend
        if self.op != "eigh" or lib_be != "cusolvermp" or self.route_for(
                shape, dtype, False) != ROUTE_BACKEND_BATCHED:
            return False
        from distrib_la._cusolvermp import solves_in_place
        return (self._whole_mesh_eigh_route(
                    int(shape[0]), int(shape[-1]), dtype,
                    _static=ROUTE_BACKEND_BATCHED, _backend=lib_be,
                ) == ROUTE_BACKEND_BATCHED
                and solves_in_place())

    @property
    def supports_chunk_room(self) -> bool:
        """True when this plan accepts dynamic runtime chunk-room hints (:meth:`chunk_room`)."""
        return self.op == "solve_lu" and self.backend == "cusolvermp"

    @property
    def supports_donated_lu(self) -> bool:
        """True when the native donated row-major LU kernel is compiled and active for this plan."""
        if self.op != "solve_lu" or self.backend != "cusolvermp":
            return False
        from distrib_la.loader import has_target
        return bool(has_target("lorrax_cusolvermp_batched_solve_lu_rm_donated", "CUDA"))

    @property
    def uses_provider_context(self) -> bool:
        """True when this plan's resolved backend is a vendor distributed provider."""
        from distrib_la.resolve import VENDOR_DISTRIBUTED_BACKENDS
        return self.backend in VENDOR_DISTRIBUTED_BACKENDS

    def external_lu_workspace(
        self,
        n: int,
        dtype,
        *,
        nrhs: int | None = None,
        cap: int | None = None,
        room: int | None = None,
    ) -> int:
        """Per-rank external LU workspace bytes for this plan (0 when no external workspace applies)."""
        if self.op != "solve_lu":
            return 0
        eff_room = self.budget_bytes if room is None else room
        if self.backend == "cusolvermp":
            from distrib_la.workspace import lu_workspace_bytes, lu_workspace_query
            if cap is not None:
                rhs_n = int(n) if nrhs is None else int(nrhs)
                return int(lu_workspace_query(self.mesh, int(n), rhs_n, dtype, int(cap), eff_room))
            return int(lu_workspace_bytes(self.mesh, int(n), dtype, eff_room))
        if self.backend == ONE_DEVICE:
            from distrib_la.workspace import local_lu_workspace
            return int(local_lu_workspace(self.mesh, int(n), dtype))
        return 0

    def require_capacity(self, what: str) -> None:
        """Refuse by name when ``what`` needs the whole-mesh eigh and this plan has none.

        A no-op on every plan except an ``auto`` eigh plan whose capacity
        route did not resolve (:attr:`capacity_refusal`).  Called by
        :meth:`stack_route` for each stack it sends to the whole mesh, and by
        a caller that decides the whole mesh itself before any work.
        """
        if self.capacity_refusal is None:
            return
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        raise RuntimeError(
            f"GATE eigh_capacity_route: {what} needs the whole-mesh (capacity) "
            f"eigh, and the {px}x{py} {mesh_platform(self.mesh)} mesh has none "
            f"({self.capacity_refusal}).  The 'auto' eigh runs whole matrices "
            f"per rank (route (c)) only where they fit the room.  More ranks "
            f"can reduce the batch per rank, but not one whole matrix's memory floor.  "
            f"Fix: fewer states per matrix, a larger memory_per_device_gb, or a "
            f"leg that carries the platform's distributed eigh.")

    @property
    def donates(self) -> tuple[int, ...]:
        """Positional operands this call donates by default (empty; see :data:`DONATES`)."""
        return DONATES[self.op]

    @property
    def donatable(self) -> tuple[int, ...]:
        """Positional operands this call can donate with explicit ``donate=True``."""
        return DONATABLE[self.op]

    @property
    def module(self):
        """The backend module.  Raises for a native plan — it has none."""
        return backend_module(self.backend)

    @property
    def batched_route(self) -> str:
        """HOW :meth:`batched` will execute a stack.  THE toggle.

        This property is the one place in the package that decides how a
        batch runs, and the only place a new way of running one may be
        added.  Everything else — :meth:`batched`, the dispatchers, every
        caller — reads the answer or ignores it; nothing re-derives it.

        (a) ``ROUTE_SCAN`` — ``lax.scan`` (:data:`BATCHED_SCAN_UNROLL`) over
            this plan's own single-matrix op. The fallback selected by an
            explicit ``auto`` request when no stacked entry exists.

        (b) ``ROUTE_BACKEND_BATCHED`` — the backend's own stacked FFI entry
            point, taken whenever the library has one.  ScaLAPACK's eigh
            loops ``q`` in C++ around ONE descriptor and ONE workspace, so
            an ``Nq``-matrix stack costs one collective-serialisation round
            instead of ``Nq``; cuSOLVERMp's potrf and both solve_lu entries
            are the same bargain.  That saving lives in C++ and no scan can
            recover it, which is why the route exists — but it is a
            backend-internal optimization BEHIND this interface, never a
            second surface a caller can see or has to know about.

        (c) ``ROUTE_BATCH_RESHARD`` — move the batch axis onto the mesh
            (the service-private staged exchange, kept inside this package
            so an installed service has no upward dependency:
            ``P(None,'x','y') → P(('x','y'),None,None)``, two single-mesh-
            axis ``all_to_all``s, because the one-step move is not a tile
            permutation and GSPMD silently degrades it to
            replicate-then-partition) and run the LOCAL jax kernel on each
            rank's own matrices, then move back through the literal inverse
            pair of ``all_to_all``s.  Eigh eigenvalues use a device
            ``all_gather`` to recover this service's replicated-vector
            contract; no output is gathered through the host.

            The reason it is worth a named route: for every matrix that
            fits on one device, the distributed libraries' cost IS their
            fixed per-call charge, which the native replicated eigh does
            not pay (the per-call rule: § "Distributed is a capacity route" in
            ``docs/services/distrib_la.md``).
            Route (c) serves that whole regime with no distributed-library
            call at all, and it is how small-system linalg happens without
            a second, parallel API.

        ``plan(..., batched_route=...)`` is the one caller-facing selection:
        ``'batch_reshard'`` is the shipping default, while ``'auto'``
        preserves the historical provider/scan route. ``batched()`` also
        keeps a private ``_route``
        override solely for route-comparison gates.
        """
        if self.requested_batched_route not in BATCHED_ROUTE_CHOICES:
            raise ValueError(
                f"unknown requested batched route "
                f"{self.requested_batched_route!r} (known: "
                f"{'|'.join(BATCHED_ROUTE_CHOICES)})")
        if self.requested_batched_route == ROUTE_BATCH_RESHARD:
            return ROUTE_BATCH_RESHARD
        if self.is_native:
            # jnp.linalg.eigh owns a true stacked entry; the native
            # cholesky/solve plans reach Plan.batched only under explicit
            # route (c), because their auto implementation is caller-owned.
            return ROUTE_BACKEND_BATCHED
        if _IMPL[(self.op, self.backend)]["many"] is not None:
            return ROUTE_BACKEND_BATCHED
        return ROUTE_SCAN

    def route_for(self, shape, dtype, traced: bool = True) -> str:
        """The route :meth:`batched` takes for one operand stack (:meth:`stack_route`)."""
        return self.stack_route(shape, dtype, traced=traced).route

    def decision(self, A, *args) -> tuple:
        """What :meth:`batched` traces for this call signature, without the room.

        ``(backend, route, rounds)`` (:meth:`_decide`): everything a plan's room decides in
        the program :meth:`batched` traces for ``A`` and ``args``, so a caller's program cache
        keys on this tuple and never on the room (COMPILEAUDIT 2026-10-05 rule 4).  Host-side,
        on arrays or ``jax.ShapeDtypeStruct`` (only shape and dtype are read).  An eigh plan
        with a room decides per stack in :meth:`stack_route` and is not covered.
        """
        if self.op == "eigh" and self.budget_bytes is not None:
            raise NotImplementedError("Plan.decision: an eigh plan with a room decides per "
                                      "stack (stack_route); not covered")
        return self._decide(A, args)

    def _decide(self, A, args, traced: bool = True, route: str | None = None) -> tuple:
        """``(backend, route, rounds)`` :meth:`batched` runs ``A``, ``args`` with: the one place
        it is decided.  ``rounds`` is set on ``one_device``'s stacked entry only: the measured
        size route's (:func:`_measured_rounds`; 0 the leg library), else one_device's own round
        rule (:func:`distrib_la._one_device.rounds_for` against
        :func:`distrib_la.resolve.one_device_round_n` of the bound: the leg row, or on a room leg
        the room this plan was resolved against, capped by the leg's round row).  ``route`` is the gates' override."""
        route = self.route_for(A.shape, A.dtype, traced) if route is None else route
        rounds = None
        if self.backend == ONE_DEVICE and (
            route == ROUTE_BACKEND_BATCHED
            or (route == ROUTE_SCAN and self._measured_applies())
        ):
            if self._measured_applies():
                rounds = _measured_rounds(self, A, args)
            if rounds is None and route == ROUTE_BACKEND_BATCHED:
                from distrib_la import _one_device as od, resolve as _resolve
                n = int(A.shape[-1])
                nb_m = int(A.shape[0])
                ranks_m = od._ranks(self.mesh)
                bound = od._bound(self.op, self.mesh, n, _resolve.one_device_max_n(
                    self.op, _resolve.mesh_platform(self.mesh), self.budget_bytes,
                    ranks=ranks_m, nb=nb_m))
                # one_device's own round rule: against the leg's round row (ONE_DEVICE_ROUND_N,
                # resolve.one_device_round_n), exactly as _one_device computes it without rounds=.
                rounds = od.rounds_for(int(A.shape[0]), n, ranks_m,
                                       _resolve.one_device_round_n(
                                           self.op, _resolve.mesh_platform(self.mesh), bound),
                                       int(args[0].shape[-1]) if self.op == "solve_lu" else None)
        return (self.backend, route, rounds)

    def stack_route(self, shape, dtype, op: str = "eigh", traced: bool = True) -> StackRoute:
        """How :meth:`batched` runs one operand stack: the service's decision.

        :attr:`batched_route` is the answer for every stack except one case:
        an eigh plan built with ``budget_bytes`` (the caller's room per rank,
        beside its own live set) and no explicit route. Then capacity decides:
        the stack runs route (c), one or more whole matrices per rank, when
        the program that runs it, priced from the shapes (:func:`_stack_price`),
        fits the room; the stack is cut into as many equal slices (rounds) as
        that needs. When not even one whole matrix per rank fits, it runs on the
        whole mesh. The room is a caller value every rank shares and the price
        is a shape formula, so every rank takes the same route and rounds with
        no exchange. ``traced`` says what the program reserves
        (:data:`PHASES`). Every decision is listed by
        :meth:`describe`, and :func:`new_stack_routes` hands each to a driver
        log once.
        """
        if self.price_only:
            raise RuntimeError(
                f"GATE distrib_la_price_only: got: a stack {tuple(shape)} decided on a price-only "
                f"{self.op} plan; want: an executing plan with the caller's room; why: a pricing "
                f"plan has no room; caller: {_plan_caller()}")
        static = self.batched_route
        shape = tuple(int(v) for v in shape)
        nb = shape[0] if len(shape) == 3 else 1
        ranks = int(self.mesh.shape["x"]) * int(self.mesh.shape["y"])
        if static == ROUTE_BATCH_RESHARD:
            px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
            if (
                batch_reshard_underfilled(nb, ranks)
                and self._whole_mesh_usable()
                and shape[-1] % px == 0
                and shape[-1] % py == 0
            ):
                lib_be = self._whole_mesh_backend()
                whole_static = (
                    ROUTE_BACKEND_BATCHED
                    if _IMPL[(self.op, lib_be)]["many"] is not None
                    else ROUTE_SCAN
                )
                if self.op == "eigh":
                    whole_static = self._whole_mesh_eigh_route(
                        nb, shape[-1], dtype, _static=whole_static, _backend=lib_be,
                    )
                return StackRoute(whole_static)
            return StackRoute(static, -(-nb // ranks))
        capacity = self.capacity_refusal is None
        if (self.requested_batched_route != "auto" or self.budget_bytes is None
                or (self.is_native and capacity) or self.op != "eigh"):
            return StackRoute(self._whole_mesh_eigh_route(nb, shape[-1], dtype))
        if capacity and in_checked_retry():
            # A checked program's retry is the whole-mesh program its caller
            # sized; a plan with no whole mesh retries on its decided route.
            self.require_capacity(f"an eigh stack {shape} with no room")
            return StackRoute(self._whole_mesh_route(nb, shape[-1], dtype), room=0)
        key = self._stack_key(op, nb, shape[-1], dtype, traced)

        def decide():
            decided = self._decide_stack(op, nb, key[3], key[4], key[6], traced)
            if decided.route == ROUTE_BATCH_RESHARD and self.capacity_refusal is not None:
                from lxkit import memory                  # route (c) with no mesh beside it
                memory.require_backup(f"distrib_la {op} stack {shape} (no distributed eigh on "
                                      f"this mesh: {self.capacity_refusal})", [key[3]], False)
            if decided.route != ROUTE_BATCH_RESHARD:
                self.require_capacity(
                    f"the eigh stack {shape} ({_describe_stack(decided)})")
                if decided.program_bytes is None:
                    # place() fell to the whole mesh (no route (c) fit) and its program did not
                    # lower (mesh_bytes None): nothing prices it, so it is never run unadmitted.
                    raise RuntimeError(
                        f"GATE distrib_la_unpriced: got: the eigh stack {shape} "
                        f"{np.dtype(dtype).name} on the whole {self.backend} mesh, whose program "
                        f"did not lower on this host (no price); want: its compiled price against "
                        f"the room {int(self.budget_bytes) / 1e9:.2f} GB/rank; why: route (c) does "
                        f"not fit and an unpriced stack would run unadmitted; caller: {_plan_caller()}")
                if room_test(
                        lambda r, p=decided.program_bytes: p > r, decided.room):
                    # Over the room (an over-budget stage exhausted it, or the mesh is over it):
                    # the whole mesh is the smallest route; the one policy warns.  Its bytes are
                    # a part of the stage it runs in (sizing and the banner read that stage).
                    from lxkit import memory
                    stack = f"distrib_la {op} stack {shape} {np.dtype(dtype).name} on the whole mesh"
                    memory.admit(stack,
                                 memory.Price(xla=memory.Term(
                                     spread=float(decided.program_bytes) * self.mesh.size,
                                     source="the plan's program, compiled (+ provider workspace "
                                            "query), face-sharded"), ranks=self.mesh.size),
                                 decided.room, runs_in=stack, device=False)
            return decided
        # Once per class of rooms that decide it alike: a hit replays its room tests to every
        # open build (room_class), as place() records them when it decides.
        decided = room_class(_STACK_CLASSES, key[:5] + key[6:], int(self.budget_bytes),
                             decide)._replace(room=int(self.budget_bytes))
        _STACK_ROUTES[key] = decided
        return decided

    def _gathered(self, ops) -> bool:
        """Whether this plan's eigh chain holds the gathered attempt (it reads ``budget_bytes``,
        which plan equality ignores): part of every program cache key, so a program built in
        one room never runs, or is priced, in another."""
        return self.op == "eigh" and bool(ops) and _gathered_admitted(
            self.mesh, tuple(ops[0].shape[-2:]), ops[0].dtype, self.budget_bytes)

    def _stack_key(self, op, nb, n, dtype, traced):
        phase = "all" if op == "normal_eigh" else traced_phase() if traced else "first"
        return (mesh_key(self.mesh), op, int(nb), int(n), np.dtype(dtype).name,
                self.budget_bytes, phase, self.backend, self.batched_route,
                self._whole_mesh_usable())

    def known_route(self, shape, dtype) -> str:
        """The route a stack takes when :meth:`stack_route` already decided it,
        else this plan's provider route: a pure query, with no compile and no
        exchange, for pricing (``distrib_la.workspace``)."""
        static = self.batched_route
        shape = tuple(int(v) for v in shape)
        nb = shape[0] if len(shape) == 3 else 1
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        if static == ROUTE_BATCH_RESHARD:
            if (
                batch_reshard_underfilled(nb, px * py)
                and self._whole_mesh_usable()
                and shape[-1] % px == 0
                and shape[-1] % py == 0
            ):
                lib_be = self._whole_mesh_backend()
                whole_static = (
                    ROUTE_BACKEND_BATCHED
                    if _IMPL[(self.op, lib_be)]["many"] is not None
                    else ROUTE_SCAN
                )
                if self.op == "eigh":
                    whole_static = self._whole_mesh_eigh_route(
                        nb, shape[-1], dtype, _static=whole_static, _backend=lib_be,
                    )
                return whole_static
            return static
        if self.budget_bytes is None or (self.is_native and self.capacity_refusal is None):
            return static
        for traced in (True, False):
            decided = _STACK_ROUTES.get(self._stack_key("eigh", nb, shape[-1], dtype, traced))
            if decided is not None:
                return decided.route
        return static

    def _whole_mesh_usable(self, *, n: int | None = None, backend: str | None = None) -> bool:
        """True when this plan can actually run a matrix across the whole mesh.

        Covers direct distributed plans (``cusolvermp`` / ``elpa`` / ``scalapack`` /
        ``native2d``) and size-routed ``distributed -> one_device`` plans whose room-driven
        dispatch (:func:`_measured_rounds`) can hand off to :meth:`_library_plan` on a
        square multi-rank mesh with a runnable distributed library backend (guards 2–5,
        without opening a cuSOLVERMp/NCCL/MPI handle prematurely).
        """
        if self.capacity_refusal is not None:
            return False
        if self.backend not in (NATIVE, ONE_DEVICE):
            if n is not None:
                px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
                return int(n) > 0 and int(n) % px == 0 and int(n) % py == 0
            return True
        if not self._measured_applies() or self.budget_bytes is None:
            return False
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        if px != py or px * py <= 1:
            return False
        from distrib_la.resolve import distributed_backend_available
        return distributed_backend_available(self.op, self.mesh, n=n, backend=backend)

    def _whole_mesh_backend(self) -> str:
        """Concrete whole-mesh backend used when :meth:`_whole_mesh_usable` is True."""
        if self.backend not in (NATIVE, ONE_DEVICE):
            return self.backend
        if self._measured_applies():
            from distrib_la.resolve import _DISTRIBUTED_DEFAULT
            lib_be = _DISTRIBUTED_DEFAULT.get((self.op, mesh_platform(self.mesh)))
            if lib_be is not None:
                return lib_be
        return self.backend

    def _whole_mesh_route(self, nb: int, n: int, dtype) -> str:
        """Whole-mesh route for ``(nb, n, n)`` using :meth:`_whole_mesh_backend`."""
        whole_usable = self._whole_mesh_usable()
        lib_be = self._whole_mesh_backend() if whole_usable else self.backend
        if lib_be in (NATIVE, ONE_DEVICE):
            return self._whole_mesh_eigh_route(nb, n, dtype)
        lib_static = (
            ROUTE_BACKEND_BATCHED
            if _IMPL[(self.op, lib_be)]["many"] is not None
            else ROUTE_SCAN
        )
        if self.op == "eigh":
            return self._whole_mesh_eigh_route(
                nb, n, dtype, _static=lib_static, _backend=lib_be,
            )
        return lib_static

    def _decide_stack(self, op, nb, n, dtype, phase, traced=True) -> StackRoute:
        whole_usable = self._whole_mesh_usable()
        lib_be = self._whole_mesh_backend() if whole_usable else self.backend
        whole_route = self._whole_mesh_route(nb, n, dtype)
        return place(op, self.mesh, nb, n, dtype, int(self.budget_bytes), whole_route,
                     lambda: self.mesh_bytes(op, nb, n, dtype, phase), phase,
                     whole_mesh_available=whole_usable,
                     backend=lib_be)

    @staticmethod
    def record_routing_decision(
        *,
        stage: str,
        op: str,
        shape: str,
        workspace_bytes: int,
        room_bytes: int | None,
        route: str,
        reason: str,
        platform: str = "",
    ) -> RoutingDecision:
        return record_routing_decision(
            stage=stage, op=op, shape=shape, workspace_bytes=workspace_bytes,
            room_bytes=room_bytes, route=route, reason=reason, platform=platform,
        )

    @staticmethod
    def routing_decisions() -> list[RoutingDecision]:
        return routing_decisions()

    @staticmethod
    def reset_routing_decisions() -> None:
        reset_routing_decisions()

    def admits_local_batch(
        self,
        workspace_bytes: int,
        *,
        nb: int,
        n: int,
        dtype=np.complex128,
        room: int | None = None,
    ) -> tuple[bool, str]:
        """Pure byte-driven check whether a face-sharded compound stage may run local-batch.

        Delegates directly to :func:`decide_route` so ``response_bank`` (Dyson + Coulomb
        algebra), ``tangential_reduction`` (Gram/pencil reduction), and ``Plan.stack_route``
        share ONE single analytic byte rule across CUDA, ROCm, and CPU (ZERO hardcoded
        matrix extents).
        """
        eff_room = self.budget_bytes if room is None else int(room)
        whole_usable = self._whole_mesh_usable()
        dec = decide_route(
            self.op,
            nb=nb,
            n=n,
            dtype=dtype,
            mesh=self.mesh,
            room=eff_room,
            workspace_bytes=int(workspace_bytes),
            whole_mesh_available=whole_usable,
            requested=self.requested,
            backend=self._whole_mesh_backend() if whole_usable else self.backend,
            record=False,
        )
        return dec.local_batch, dec.reason

    def _whole_mesh_eigh_route(
        self, nb: int, n: int, dtype, *, _static: str | None = None, _backend: str | None = None,
    ) -> str:
        """Whole-mesh route for an ``eigh`` stack ``(nb, n, n)``: ``ROUTE_BACKEND_BATCHED``
        for small stacks vs ``ROUTE_SCAN`` (O(1) single-matrix scratch) for large multi-matrix
        stacks where whole-stack wrapper copies would bloat HBM.

        Pure, deterministic, cross-rank agreed from ``(op, backend, mesh, nb, n, dtype,
        budget_bytes)`` with zero live room reads and zero host exchanges.
        """
        static = self.batched_route if _static is None else _static
        be = self.backend if _backend is None else _backend
        nb_i, n_i = int(nb), int(n)
        if (
            self.op != "eigh"
            or static != ROUTE_BACKEND_BATCHED
            or be in (NATIVE, ONE_DEVICE)
            or nb_i <= 1
            or _IMPL[(self.op, be)]["one"] is None
        ):
            return static
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        ranks = max(1, px * py)
        item = int(np.dtype(dtype).itemsize)
        tile = -(-(n_i * n_i * item) // ranks)
        if be == "elpa":
            extra = 3 * (nb_i - 1) * tile
            if extra > (128 << 20):
                return ROUTE_SCAN
        elif be == "cusolvermp":
            extra = (nb_i - 1) * tile
            if extra > (512 << 20):
                return ROUTE_SCAN
        if self.budget_bytes is not None:
            batched_bytes = self._mesh_bytes_for_route(
                "eigh", nb_i, n_i, dtype, ROUTE_BACKEND_BATCHED, _backend=be,
            )
            if batched_bytes is not None and room_test(
                lambda r, b=batched_bytes: b > r, int(self.budget_bytes),
            ):
                return ROUTE_SCAN
        return ROUTE_BACKEND_BATCHED

    def _mesh_bytes_for_route(
        self, op, nb, n, dtype, route: str, *, _backend: str | None = None,
    ) -> int:
        """Analytic per-rank bytes of this plan's whole-mesh program for an explicit ``route``."""
        be = self.backend if _backend is None else _backend
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        ranks = px * py
        nb, n = int(nb), int(n)
        item = int(np.dtype(dtype).itemsize)
        face_out = -(-(nb * n * n * item) // ranks)
        tile = -(-(n * n * item) // ranks)
        evals_and_fixed = nb * n * 8 + (32 << 20)
        if route == ROUTE_BACKEND_BATCHED and nb > 1 and be == "elpa":
            # ELPA batched wrapper holds _last_row_coupled swaps, A_io transpose,
            # deflate_zero_rows, and Q_T over the full stack.
            compiled = int(4 * face_out + evals_and_fixed)
        elif route == ROUTE_BACKEND_BATCHED and nb > 1 and be == "cusolvermp":
            # cuSOLVERMp batched wrapper holds deflate_zero_rows + Q_out + 2-tile scratch.
            compiled = int(2 * face_out + 2 * tile + evals_and_fixed)
        else:
            # ROUTE_SCAN (or nb == 1): 1 output stack + 3 single-matrix scratch tiles.
            compiled = int(face_out + 3 * tile + evals_and_fixed)
        import distrib_la
        vendor = 0
        if be == "cusolvermp" and n % px == 0 and n % py == 0:
            # Strip budget_bytes so workspace_bytes_per_rank never mistakes a prior
            # ROUTE_BATCH_RESHARD _STACK_ROUTES hit for local cusolverDn pricing.
            sized = (
                self
                if (self.backend == be and self.n in (None, n) and self.budget_bytes is None)
                else replace(self, backend=be, n=n, budget_bytes=None)
            )
            vendor = int(distrib_la.workspace_bytes_per_rank(
                sized, "eigh", ((nb, n, n),), dtype))
        elif be == "elpa" and px == py and n % px == 0:
            from distrib_la import _elpa
            dt = np.dtype(dtype)
            if dt in (np.dtype("float64"), np.dtype("complex128")):
                side, _ = _elpa.eigh_layout(n, px, dt)
                omp_threads = (
                    1 if not _elpa._elpa_uses_openmp()
                    else (
                        int(_elpa._AGREED_ELPA_THREADS)
                        if _elpa._AGREED_ELPA_THREADS is not None
                        else int(_elpa._local_elpa_threads())
                    )
                )
                vendor = int(
                    _elpa.pool_bytes(side, px, dt)
                    + _elpa.rocblas_bytes(side, px, dt, threads=omp_threads)
                )
        elif be == "scalapack" and ranks > 1 and n % px == 0 and n % py == 0:
            # ScaLAPACK pzheevd_/pdsyevd_ host workspace (lwork+lrwork+liwork + eigenvector staging).
            vendor = int(3.5 * tile)
        return compiled + vendor

    def _in_place_bytes(self, nb, n, dtype) -> int:
        """Per-rank bytes an eager donated eigh (:meth:`solves_in_place`) adds beside its operand: the
        eigenvectors and the solver's workspace. It works in the operand's own tiles, and puts the
        vectors in order once operand and workspace are gone."""
        from distrib_la._cusolvermp import solve_layout
        from distrib_la.workspace import _workspace_details
        p, item = int(self.mesh.shape["x"]), int(np.dtype(dtype).itemsize)
        side = solve_layout(n, p)[0]
        lib_be = self._whole_mesh_backend() if self._whole_mesh_usable() else self.backend
        sized = (
            self
            if self.n in (None, n) and self.budget_bytes is None and self.backend == lib_be
            else replace(self, n=n, budget_bytes=None, backend=lib_be)
        )
        workspace = int(_workspace_details(sized, "eigh", ((nb, n, n),), dtype)["native_device_bytes"])
        padded = nb * ((side // p) ** 2 - (n // p) ** 2) * item
        return nb * (side // p) ** 2 * item + padded + workspace + nb * n * 8 + (32 << 20)

    def mesh_bytes(self, op, nb, n, dtype, phase="all") -> int | None:
        """Analytic per-rank bytes of this plan's whole-mesh program for an ``(nb, n, n)`` stack.

        Pure closed-form byte arithmetic plus the provider's native workspace query
        (ZERO throwaway XLA compiles, ZERO host exchanges; CUDA, ROCm, and CPU).
        ``phase="in_place"`` prices the eager donated eigh (:meth:`_in_place_bytes`).
        """
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        ranks = px * py
        nb, n = int(nb), int(n)
        if phase == "in_place":
            return self._in_place_bytes(nb, n, dtype)
        if self.backend == ONE_DEVICE:
            if self._measured_applies() and self._whole_mesh_usable():
                lib_be = self._whole_mesh_backend()
                if lib_be not in (NATIVE, ONE_DEVICE):
                    lib_static = (
                        ROUTE_BACKEND_BATCHED
                        if _IMPL[(self.op, lib_be)]["many"] is not None
                        else ROUTE_SCAN
                    )
                    lib_route = self._whole_mesh_eigh_route(
                        nb, n, dtype, _static=lib_static, _backend=lib_be,
                    )
                    return self._mesh_bytes_for_route(
                        op, nb, n, dtype, lib_route, _backend=lib_be,
                    )
            from distrib_la import _one_device as od, resolve as _resolve
            platform = _resolve.mesh_platform(self.mesh)
            bound = _resolve.one_device_max_n(op, platform, self.budget_bytes, ranks=ranks, nb=nb) or n
            return od.held_per_rank(nb, n, ranks, _resolve.one_device_round_n(
                op, platform, bound)) * analytic_op_bytes("eigh", n, dtype)
        static_route = self.batched_route
        if static_route == ROUTE_BATCH_RESHARD and batch_reshard_underfilled(nb, ranks):
            static_route = ROUTE_BACKEND_BATCHED
        route = (
            self._whole_mesh_eigh_route(nb, n, dtype, _static=static_route)
            if static_route != self.batched_route
            else self._whole_mesh_eigh_route(nb, n, dtype)
        )
        return self._mesh_bytes_for_route(op, nb, n, dtype, route)

    @property
    def native_fn(self) -> Callable:
        """A PURE, TRACE-SAFE closure for this plan's math.

        Available on the pure-JAX backends only, and that restriction is
        the point:
        the FFI wrappers must call ``jax.process_count()`` and dlopen a
        library, so they cannot live inside somebody else's trace.  This
        closure contains none of those, so it can be built once at plan
        time and called inside a ``jit``/``shard_map``/``scan`` body.

        It exists for NEW code and for any existing site that measures
        neutral-or-better.  The eight fusion-critical sites in LORRAX keep
        their inlined ``jnp`` math: pure ``jnp``/``lax`` calls with no
        vendor dependency are not a quarantine violation, and splitting one
        of them once cost 10.1 GiB/device and killed a 16×A100 run.
        """
        if self.is_native:
            fn = _NATIVE_CALLABLE.get(self.op)
            if fn is not None:
                return fn
        elif self.backend == NATIVE2D:
            impl = getattr(self.module, _IMPL[(self.op, self.backend)]["many"])
            return _native2d_trace_fn(impl, self.mesh)
        raise NotImplementedError(
            f"native_fn is defined for the pure-JAX backends only; this "
            f"plan is {self.op}/{self.backend}.  An FFI backend's wrapper "
            f"is eager by construction (it dlopens a library and reads "
            f"jax.process_count()), so there is no trace-safe closure to "
            f"hand out — call the plan itself.")

    def describe(self) -> str:
        """One line for a run banner: what resolved, and to what geometry."""
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        where = ("route (c) only; no whole-mesh eigh on this mesh"
                 if self.capacity_refusal is not None else
                 "native JAX, any layout" if self.is_native else
                 f"each matrix whole on one device, face layout P('x','y') on the {px}x{py} mesh"
                 if self.backend == ONE_DEVICE else
                 f"ONE tile over the {px}x{py} mesh at P('x','y')")
        if self.size_route is not None:
            where += f"; {self.size_route}"
        n = "" if self.n is None else f", n={self.n}"
        line = (f"{self.op}: {self.requested!r} -> {self.backend} "
                f"({where}{n}); batched "
                f"{self.requested_batched_route!r} -> {self.batched_route}")
        if self.budget_bytes is None:
            return line
        stacks = [f"B={key[2]} n={key[3]}: {_describe_stack(route)}"
                  for key, route in _STACK_ROUTES.items()
                  if key[0] == mesh_key(self.mesh) and key[5] == self.budget_bytes
                  and self.n in (None, key[3])]
        return line + f"; room {self.budget_bytes / 1e9:.2f} GB/rank" + (
            "; stacks " + "; ".join(stacks) if stacks else "")

    # ---- calling -------------------------------------------------------
    def _measured_applies(self) -> bool:
        """A plan the size route resolved from ``distributed`` to ``one_device``: each call
        shape is decided by measured cost (:func:`_measured_rounds`)."""
        return (self.backend == ONE_DEVICE
                and str(self.requested).strip().lower() == "distributed")

    def _library_plan(self):
        """The leg library plan ``distributed`` names on this mesh (built once)."""
        from distrib_la import resolve as _resolve
        library = _resolve._DISTRIBUTED_DEFAULT[(self.op, _resolve.mesh_platform(self.mesh))]
        lib_route = (
            "auto"
            if self.requested_batched_route == ROUTE_BATCH_RESHARD
            else self.requested_batched_route
        )
        eff_budget = self.room_exhausted if self.room_exhausted is not None else self.budget_bytes
        key = (
            self.op,
            _resolve.mesh_key(self.mesh),
            self.n,
            lib_route,
            library,
            self.budget_bytes,
            self.room_exhausted is not None,
        )
        lib = _LIBRARY_PLANS.get(key)
        if lib is None:
            lib = _LIBRARY_PLANS[key] = plan(
                self.op, self.mesh, backend=library, n=self.n,
                batched_route=lib_route, budget_bytes=eff_budget,
            )
        return lib

    def _entry(self, key: str, rounds: int | None = None, nb: int | None = None):
        """The backend's ``one`` or ``many`` call and its result normaliser.

        An FFI eigh or LU solve comes back checked (:mod:`distrib_la._result_check`,
        ``post`` None), because the libraries fail silently: eigh with its zero
        rows deflated, retried shifted, in another layout and gathered, and
        refused by name if no attempt passes; an LU solve refused by name (its
        operands are consumed).
        """
        spec = _IMPL[(self.op, self.backend)]
        name = spec[key]
        call = None if name is None else getattr(self.module, name)
        if call is not None and self.backend == ONE_DEVICE:
            # The bound that plans the rounds: the leg row, or on a room leg the room this
            # plan was resolved against (resolve.one_device_max_n), so both agree.
            import functools
            from distrib_la import resolve as _resolve
            ranks_m = int(self.mesh.shape["x"]) * int(self.mesh.shape["y"])
            call = functools.partial(call, max_n=_resolve.one_device_max_n(
                self.op, _resolve.mesh_platform(self.mesh), self.budget_bytes,
                ranks=ranks_m, nb=nb))
            if rounds is not None and key == "many":
                call = functools.partial(call, rounds=int(rounds))      # Plan._decide's
        if call is not None and self.op == "eigh" and self.backend == "cusolvermp" and key in ("one", "many"):
            # Row-major unified context: ask distributed_eigh / batched_distributed_eigh for true
            # column eigenvectors directly (local transpose only, skipping distributed transpose).
            call = partial(call, _columns=True)
            post = lambda _b, lam, Q: (lam, Q)
        else:
            post = spec["post"]
        if call is None or self.op not in ("eigh", "solve_lu"):
            return call, post
        if self.op == "solve_lu":
            return self._checked_solve(call), None
        return self._checked_eigh(call, post), None

    def _is_checked(self):
        """An FFI eigh or LU solve: its result comes back checked, with a failure flag."""
        return self.op in ("eigh", "solve_lu") and not self.is_native

    def _finish(self, out, A, site):
        """Split a checked call's replicated failure flag off; an eager call raises on it."""
        from distrib_la._result_check import raise_if_failed
        *result, failed = out
        raise_if_failed(failed, self.op, int(A.shape[-1]), A.dtype, site)
        return tuple(result) if len(result) > 1 else result[0]

    def _run_eager_donated_solve_lu(self, raw_call, ops, kwargs, tag):
        """3-stage eager donated LU solve: read-only sketch -> eager backend -> postcheck.

        Keeps ``A`` and ``B`` concrete (``is_traced=False``) across the solver boundary so
        ``_cusolvermp.batched_distributed_solve_lu`` runs ``staged_pad`` and
        ``_solve_rm_donated_core`` (+ immediate ``a_dead.delete()``) at true ``3M + lu_ws`` peak,
        and ``_scalapack.batched_distributed_solve_lu`` donates with zero nested ``donate_argnums``.
        """
        from distrib_la._result_check import checked, matrix_sketch, rhs_sketch, solve_errors

        A, B = ops
        mesh = self.mesh
        n_side = int(A.shape[-1])
        a_dtype = A.dtype

        sk_key = scan_signature(self.op, self.backend, mesh, (A, B), {}, extra=(tag, "lu_sketch"))
        jit_sketch = cached_scan(
            sk_key,
            lambda: jax.jit(lambda a, b: (*matrix_sketch(a, mesh), *rhs_sketch(b, mesh))),
        )
        sketch = jit_sketch(A, B)

        X = raw_call(A, B, mesh=mesh, **kwargs)

        post_key = scan_signature(
            self.op, self.backend, mesh, (X,), {},
            extra=(tag, "lu_postcheck", n_side, str(a_dtype)),
        )
        jit_post = cached_scan(
            post_key,
            lambda: jax.jit(
                lambda sk, x: checked(
                    "solve_lu", (lambda y: y,), lambda y: solve_errors(sk, y, mesh),
                    (x,), n=n_side, dtype=a_dtype, mesh=mesh,
                ),
                donate_argnums=(1,),
            ),
        )
        return jit_post(sketch, X)

    def _run_eager_donated_eigh(self, raw_call, raw_post, ops, kwargs, tag, site="unknown caller"):
        """Eager donated eigh: sketch of A -> deflate, solve and restore in A's tiles -> check on the sketch.

        Keeps ``A`` concrete (``is_traced=False``) across the solver boundary, so ``_cusolvermp``
        runs its in-place solve in programs of its own (``_cusolvermp._donated_eigh``) with zero
        nested ``donate_argnums``.  ``last`` returns the eigenvectors of at least the ``last``
        largest eigenvalues, and the check reads those.  The solve consumes ``A``: with ``reload``
        (a callable returning the operand again) a failed check solves again as the checked chain
        does, at the smaller block, then shifted, then both; without it the failure is returned.
        """
        kwargs = dict(kwargs)
        reload = kwargs.pop("reload", None)
        (A,) = ops
        n, dtype = int(A.shape[-1]), A.dtype
        out = self._donated_eigh_attempt(raw_call, raw_post, A, kwargs, tag, shift=False)
        if reload is None or not _flag(out[-1], n, dtype):
            return out
        from distrib_la._cusolvermp import retry_block
        block = retry_block(n, int(self.mesh.shape["x"]))
        for extra, shift in (() if block is None else ((dict(block=block), False),)) + (({}, True),) + (
                () if block is None else ((dict(block=block), True),)):
            _notices(out[-1], self.op, n, dtype, site, final=False)
            del out
            out = self._donated_eigh_attempt(raw_call, raw_post, reload(), {**kwargs, **extra}, tag, shift=shift)
            if not _flag(out[-1], n, dtype):
                break
        return out

    def _donated_eigh_attempt(self, raw_call, raw_post, A, kwargs, tag, *, shift):
        """One attempt of :meth:`_run_eager_donated_eigh`; ``shift`` as in ``deflate_zero_rows``."""
        from lxkit import ordered_sum, permute_rows_local
        from distrib_la._result_check import (
            _add_diagonal,
            _any_rank,
            _face,
            _live_norm,
            checked,
            eigh_layout,
        )

        mesh = self.mesh
        n_side = int(A.shape[-1])
        a_dtype = A.dtype
        ndim = A.ndim
        call_kwargs = dict(kwargs)
        cut = call_kwargs.pop("cut", None)
        partial_vectors = call_kwargs.get("last") is not None
        if not partial_vectors:
            call_kwargs.pop("last", None)
        pin = eigh_layout(mesh, ndim)
        diag_sharding = NamedSharding(mesh, P(*((None,) * (ndim - 2)), "x"))

        # Stage 1: read-only pre-solve sketch + zero-row mask in one pass over A.
        pre_key = scan_signature(self.op, self.backend, mesh, (A,), {}, extra=(tag, "eigh_presketch"))

        def _build_presketch():
            def _presketch(a):
                sk = _eigh_sketch(a, mesh=mesh)
                row_max = jnp.max(jnp.abs(a), axis=-1)
                mat_max = jnp.max(row_max, axis=-1, keepdims=True)
                row_tol = (float(n_side) * float(np.finfo(a.real.dtype).eps)) * mat_max
                dead = jax.lax.with_sharding_constraint(
                    jnp.where(
                        (mat_max > 0) & jnp.isfinite(mat_max),
                        row_max <= row_tol,
                        jnp.all(a == 0, axis=-1),
                    ),
                    diag_sharding,
                )
                has_dead = _any_rank(jnp.any(dead), mesh)
                has_dead_row = jnp.any(dead, axis=-1, keepdims=True)
                return sk, dead, has_dead, has_dead_row
            return jax.jit(_presketch)

        sketch, dead_mask, has_dead, has_dead_row = cached_scan(pre_key, _build_presketch)(A)

        # Stage 2a: if any exact-zero rows exist, stamp distinct diagonal sentinels in place.
        any_dead = bool(np.asarray(has_dead.addressable_data(0)))
        bound = moved = None
        if any_dead or shift:
            def_key = scan_signature(self.op, self.backend, mesh, (A,), {},
                                     extra=(tag, "eigh_deflate_inplace", bool(shift)))

            def _build_deflate():
                def _deflate(mat, dead_rows):
                    rows = ordered_sum(jnp.abs(mat), axis=-1, mesh=mesh, spec=_face(mat.ndim))
                    bnd = jnp.max(rows, axis=-1)
                    bnd = jnp.where(bnd > 0, bnd, 1)
                    s = _live_norm(mat, mesh) if shift else jnp.zeros_like(bnd)
                    sentinel = -2 * bnd[..., None] * (1 + jnp.arange(n_side, dtype=bnd.dtype) / n_side)
                    diagonal = jax.lax.with_sharding_constraint(
                        jnp.where(dead_rows, sentinel, s[..., None]).astype(mat.dtype), diag_sharding,
                    )
                    return _add_diagonal(mat, diagonal, mesh), bnd, s
                return jax.jit(_deflate, donate_argnums=(0,))

            A, bound, moved = cached_scan(def_key, _build_deflate)(A, dead_mask)

        # Stage 2b: eager backend call (is_traced=False), in A's tiles.
        W, Q = raw_call(A, mesh=mesh, **call_kwargs)
        if raw_post is not None:
            W, Q = raw_post(self.backend, W, Q)

        # Stage 2c: if deflated, restore zero eigenvalues and reorder negative live modes in place.
        if bound is not None:
            k_kept = int(Q.shape[-1])
            is_partial = k_kept < n_side
            res_key = scan_signature(self.op, self.backend, mesh, (W, Q), {},
                                     extra=(tag, "eigh_restore_deflated", is_partial, k_kept))

            def _build_restore():
                axes = tuple(mesh.axis_names)
                px = int(mesh.shape["x"])
                py = int(mesh.shape["y"])

                @jax.shard_map(mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False)
                def _agree_order(w_loc):
                    ord_loc = jnp.argsort(w_loc, axis=-1, stable=True).astype(jnp.int32)
                    is_r0 = jnp.bool_(True)
                    for ax in axes:
                        is_r0 = is_r0 & (jax.lax.axis_index(ax) == 0)
                    return jax.lax.psum(jnp.where(is_r0, ord_loc, jnp.int32(0)), axes)  # exact-reduce: rank-0 int32 broadcast

                def _restore(values, vectors, bnd, s, dead_row_flag, dead_rows):
                    restored = jnp.where(values < -1.5 * bnd[..., None], 0, values - s[..., None])
                    if is_partial:
                        start = n_side - k_kept
                        tail_needs_reorder = _any_rank(
                            jnp.any(
                                ((values[..., start:] < -1.5 * bnd[..., None])
                                 | (restored[..., start:] < 0))
                                & dead_row_flag
                            ),
                            mesh,
                        )

                        def _sort_values_only(operands):
                            w_in, v_in, _ = operands
                            return pin((jnp.sort(w_in, axis=-1), v_in))

                        def _reorder_partial(operands):
                            w_in, v_in, d_rows = operands
                            order = _agree_order(w_in)
                            w_sorted = jnp.take_along_axis(w_in, order, axis=-1)
                            d_spec = P(*((None,) * (v_in.ndim - 2)), "x")

                            @jax.shard_map(mesh=mesh, in_specs=(_face(v_in.ndim), P(), d_spec),
                                           out_specs=_face(v_in.ndim), check_vma=False)
                            def _columns_partial(q_loc, source, d_loc):
                                shape = q_loc.shape
                                rx = jax.lax.axis_index("x")
                                ry = jax.lax.axis_index("y")
                                my_cnt = jnp.sum(d_loc.astype(jnp.int32), axis=-1)
                                all_cnts = jax.lax.all_gather(my_cnt[None, ...], "x", axis=0, tiled=True)
                                rx_mask = (jnp.arange(px, dtype=jnp.int32) > rx).reshape(
                                    (px,) + (1,) * my_cnt.ndim
                                )
                                after_cnt = jnp.sum(jnp.where(rx_mask, all_cnts, 0), axis=0)
                                local_rev = jnp.cumsum(
                                    d_loc[..., ::-1].astype(jnp.int32), axis=-1
                                )[..., ::-1] - 1
                                dead_rank_loc = jnp.where(d_loc, after_cnt[..., None] + local_rev, -1)

                                tail_src = source[..., start:]
                                clamped_idx = jnp.where(tail_src >= start, tail_src - start, 0)
                                rows_v = jnp.swapaxes(q_loc, -1, -2).reshape(-1, shape[-1], shape[-2])
                                rows_v = permute_rows_local(
                                    rows_v, clamped_idx.reshape(-1, k_kept), mesh_axis="y",
                                    parts=py, is_local=py == 1,
                                )
                                q_perm = jnp.swapaxes(
                                    rows_v.reshape(shape[:-2] + (shape[-1], shape[-2])), -1, -2
                                )
                                col_src = jax.lax.dynamic_slice_in_dim(
                                    tail_src, ry * shape[-1], shape[-1], axis=-1
                                )
                                dead_basis = (
                                    dead_rank_loc[..., :, None] == col_src[..., None, :]
                                ).astype(q_loc.dtype)
                                return jnp.where((col_src >= start)[..., None, :], q_perm, dead_basis)

                            return pin((w_sorted, _columns_partial(v_in, order, d_rows)))

                        return pin(
                            jax.lax.cond(
                                tail_needs_reorder,
                                _reorder_partial,
                                _sort_values_only,
                                (restored, vectors, dead_rows),
                            )
                        )
                    neg_tol = 100.0 * float(n_side) * float(np.finfo(values.dtype).eps) * bnd[..., None]
                    live_negative = _any_rank(jnp.any((restored < -neg_tol) & dead_row_flag), mesh)

                    def _reorder(operands):
                        w_in, v_in = operands
                        order = _agree_order(w_in)

                        @jax.shard_map(mesh=mesh, in_specs=(_face(v_in.ndim), P()),
                                       out_specs=_face(v_in.ndim), check_vma=False)
                        def _columns(q_loc, source):
                            shape = q_loc.shape
                            rows_v = jnp.swapaxes(q_loc, -1, -2).reshape(-1, shape[-1], shape[-2])
                            rows_v = permute_rows_local(
                                rows_v, source.reshape(-1, source.shape[-1]), mesh_axis="y",
                                parts=py, is_local=py == 1,
                            )
                            return jnp.swapaxes(rows_v.reshape(
                                shape[:-2] + (shape[-1], shape[-2])), -1, -2)

                        return pin((jnp.take_along_axis(w_in, order, axis=-1), _columns(v_in, order)))

                    return pin(jax.lax.cond(live_negative, _reorder, pin, (restored, vectors)))

                return jax.jit(_restore, donate_argnums=(0, 1))

            W, Q = cached_scan(res_key, _build_restore)(W, Q, bound, moved, has_dead_row, dead_mask)

        # Stage 3: post-solve backward-error check against the original pre-deflation sketch.
        post_key = scan_signature(
            self.op, self.backend, mesh, (W, Q), {"cut": cut},
            extra=(tag, "eigh_postcheck", n_side, str(a_dtype)),
        )

        def _build_postcheck():
            def _post(sk, w, q):
                (w_out, q_out), failed = checked(
                    "eigh",
                    (lambda w_i, q_i: (w_i, q_i),),
                    lambda r: _eigh_errors_from_sketch(
                        sk, r[0][..., r[0].shape[-1] - r[1].shape[-1]:], r[1], mesh=mesh, cut=cut),
                    (w, q),
                    n=n_side,
                    dtype=a_dtype,
                    constrain=pin,
                    final=True,
                    mesh=mesh,
                )
                return w_out, q_out, failed
            return jax.jit(_post, donate_argnums=(1, 2))

        return cached_scan(post_key, _build_postcheck)(sketch, W, Q)

    def _program(self, fn, ops, kwargs, tag, site):
        """A checked entry as one cached program for an eager call; a traced caller inlines it.

        Keyed by the call's signature only (the refusal names its site on the
        host), so a repeated eager call compiles once from every call site.
        """
        if any(isinstance(o, jax.core.Tracer) for o in ops):
            return fn(*ops, mesh=self.mesh, _phase=traced_phase(), **kwargs)
        mesh = self.mesh
        req_donate = bool(kwargs.get("donate", False))
        raw_call = getattr(fn, "_raw_call", None)
        if req_donate and raw_call is not None:
            if self.op == "solve_lu" and self.backend in ("cusolvermp", "scalapack"):
                return self._run_eager_donated_solve_lu(raw_call, ops, kwargs, tag)
            if self.op == "eigh" and self.backend == "cusolvermp":
                return self._run_eager_donated_eigh(
                    raw_call, getattr(fn, "_raw_post", None), ops, kwargs, tag, site,
                )

        def program(phase, donate):
            gathered = False if phase == "first" else self._gathered(ops)
            key = scan_signature(self.op, self.backend, mesh, ops, kwargs,
                                 extra=(tag, phase, gathered, tuple(donate)))
            return cached_scan(key, lambda: jax.jit(
                lambda *o: fn(*o, mesh=mesh, _phase=phase, **kwargs),
                donate_argnums=donate))
        if self.op != "eigh":
            donate_args = (
                self.donatable
                if (req_donate and self.backend in ("cusolvermp", "scalapack"))
                else ()
            )
            call_ops = ops
            if len(call_ops) == 2 and donate_args:
                from distrib_la._cusolvermp import _shares_buffer
                if _shares_buffer(call_ops[0], call_ops[1]):
                    import lxkit
                    call_ops = (call_ops[0], lxkit.device_copy(call_ops[1]))
            return program("all", donate_args)(*call_ops)
        # An eager eigh runs its first attempt and check alone; the retries
        # are a separate program, compiled and run only on the reduced
        # failure flag, so their buffers are never reserved beside the first
        # attempt's (EIGHSTACK: n 18304, P4, 80 GB).
        donate_first = (0,) if (req_donate and self.backend == "cusolvermp") else ()
        out = program("first", donate_first)(*ops)
        if not _flag(out[-1], int(ops[0].shape[-1]), ops[0].dtype):
            return out
        if donate_first:
            # Operand ops[0] was donated/consumed by the first attempt; cannot
            # re-read it for retry, so return the failed result for raise_if_failed.
            return out
        _notices(out[-1], self.op, int(ops[0].shape[-1]), ops[0].dtype, site, final=False)
        del out
        retry = program("retry", ())
        # The fallback runs: its program, compiled at the operands, is a part of the open stage.
        from lxkit import memory
        executable = _executable(retry, ops)
        m = executable.memory_analysis()
        memory.book(memory.priced(m.temp_size_in_bytes + m.output_size_in_bytes - m.alias_size_in_bytes,
                                  f"distrib_la {self.op} retry program (compiled)", increment=True))
        return executable(*ops)

    def _checked_eigh(self, call, post):
        from distrib_la._result_check import _all_ranks, checked, checked_eigh, eigh_layout, shifted
        from distrib_la.matmul import matmul
        backend = self.backend

        def safe(A, *, mesh, _phase="all", cut=None, **kwargs):
            # ``cut``: check what you use (checked_eigh), on every attempt of the chain.
            req_donate = bool(kwargs.pop("donate", False))
            compute_evecs = bool(kwargs.pop("compute_evecs", True))
            if not compute_evecs and backend == "elpa":
                pin = eigh_layout(mesh, A.ndim)
                deflate = partial(deflate_zero_rows, constrain=pin, mesh=mesh)

                def solve_vals(a, **extra):
                    return post(backend, *call(a, mesh=mesh, compute_evecs=False, **kwargs, **extra))

                def solve_full(a, **extra):
                    return post(backend, *call(a, mesh=mesh, compute_evecs=True, **kwargs, **extra))

                def _vals_only_errors(r):
                    w_val = r[0]
                    finite = _all_ranks(jnp.all(jnp.isfinite(w_val)), mesh)
                    zero = jnp.zeros((), dtype=w_val.dtype)
                    return (jnp.where(finite, zero, jnp.inf), zero)

                attempts = [deflate(solve_vals), deflate(solve_full)]
                if _phase != "first" and _gathered_admitted(mesh, A.shape[-2:], A.dtype, self.budget_bytes):
                    attempts.append(partial(_gathered_eigh, mesh=mesh))
                attempts = {"first": attempts[:1], "retry": attempts[1:], "all": attempts}[_phase]
                (values, vectors), failed = checked(
                    "eigh",
                    attempts,
                    _vals_only_errors,
                    (A,),
                    constrain=pin,
                    final=_phase != "first",
                    mesh=mesh,
                )
                return values, vectors, failed

            use_donate = bool(req_donate and backend == "cusolvermp" and _phase == "first")
            if use_donate:
                def solve_don(a, **extra):
                    return post(backend, *call(a, mesh=mesh, donate=True, **kwargs, **extra))

                pin = eigh_layout(mesh, A.ndim)
                deflate = partial(deflate_zero_rows, constrain=pin, mesh=mesh)
                sketch = _eigh_sketch(A, mesh=mesh)
                sketch, A = jax.lax.optimization_barrier((sketch, A))
                (values, vectors), failed = checked(
                    "eigh",
                    [deflate(solve_don)],
                    lambda r: _eigh_errors_from_sketch(sketch, *r, mesh=mesh, cut=cut),
                    (A,),
                    constrain=pin,
                    final=False,
                    mesh=mesh,
                )
                return values, vectors, failed

            def solve(a, **extra):
                return post(backend, *call(a, mesh=mesh, **kwargs, **extra))
            # Zero rows leave the solver as distinct sentinels (deflate_zero_rows),
            # on every attempt. A failed check solves again: shifted (a near-zero
            # cluster moved off the origin, the vectors re-orthonormalized), then
            # gathered.
            # The face SUMMA (panel_matmul): a single matrix never batch-reshards onto one device.
            gemm = partial(matmul, mesh=mesh, backend="distributed", batched_route="auto")
            pin = eigh_layout(mesh, A.ndim)
            deflate = partial(deflate_zero_rows, constrain=pin, mesh=mesh)
            attempts = [deflate(solve), deflate(shifted(solve, matmul=gemm, mesh=mesh))]
            n = int(A.shape[-1])
            if backend == "cusolvermp":
                # cuSOLVERMp 0.9.1 syevd returns vectors that are not orthonormal
                # inside a near-zero cluster, with status 0 and info 0, at some
                # (matrix, layout, shift) and not others; no one of them is safe
                # (EIGHOOM, n 7908 and 11776-15872, P4). The retries change one
                # at a time: the layout first (retry_block, a smaller block on the
                # same side: no more workspace), then the shift with
                # re-orthonormalization, then the shift at the smaller block.
                from distrib_la._cusolvermp import retry_block
                block = retry_block(n, int(mesh.shape["x"]))
                if block is not None:
                    attempts = [attempts[0], deflate(partial(solve, block=block)), attempts[1],
                                deflate(partial(solve, block=block), shift=True)]
            # A gathered local solve, where the whole matrix, its vectors and the
            # solver's copy fit GATHERED_EIGH_BYTES, or with its workspace the plan's
            # room, on every rank (_gathered_admitted; priced in the same room).
            if _phase != "first" and _gathered_admitted(mesh, A.shape[-2:], A.dtype, self.budget_bytes):
                attempts.append(partial(_gathered_eigh, mesh=mesh))
            # An eager call's first program holds the first attempt; its retry
            # program the rest (Plan._program). A traced call holds them all.
            attempts = {"first": attempts[:1], "retry": attempts[1:], "all": attempts}[_phase]
            (values, vectors), failed = checked_eigh(attempts, A, mesh=mesh, final=_phase != "first", cut=cut)
            return values, vectors, failed
        safe._raw_call = call
        safe._raw_post = post
        return safe

    def chunk_room(self, n: int, nrhs: int, nbytes) -> None:
        """Post ``nbytes`` per rank (``None`` withdraws it) as the room this plan's next fused
        ``n x nrhs`` LU solves may give getrs chunks beside everything else their program holds
        (:func:`distrib_la._cusolvermp.post_getrs_room`); a no-op off cuSOLVERMp.  Run-time
        state, never in the program: the caller posts before the dispatch and withdraws after."""
        if self.op == "solve_lu" and self.backend == "cusolvermp":
            from distrib_la._cusolvermp import post_getrs_room
            post_getrs_room(n, nrhs, nbytes, mesh=self.mesh, room=self.budget_bytes)

    def lu_one_tile(self, n: int) -> bool:
        """Whether this cuSOLVERMp plan's ``n x n`` solves keep one tile per rank: their priced
        workspace and tiles within its room (:func:`distrib_la._cusolvermp.lu_one_tile`; no
        room, the 2 GiB getrs room), recorded as a room test (:func:`room_test`).  A non-square
        mesh it does not fit is refused there, by name."""
        from distrib_la._cusolvermp import lu_one_tile
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        if self.budget_bytes is None:
            return lu_one_tile(int(n), px, py)
        return bool(room_test(lambda r: lu_one_tile(int(n), px, py, r), int(self.budget_bytes)))

    def _checked_solve(self, call):
        from distrib_la._result_check import checked, matrix_sketch, rhs_sketch, solve_errors

        def safe(A, B, *, mesh, _phase="all", **kwargs):
            # The sketch is taken before the call, which consumes A and B: the LU
            # factors are an output aliased to A and X one aliased to B.  The
            # barrier keeps XLA from scheduling the sketch after the call.
            sketch = (*matrix_sketch(A, mesh), *rhs_sketch(B, mesh))
            sketch, A, B = jax.lax.optimization_barrier((sketch, A, B))
            X = call(A, B, mesh=mesh, **kwargs)
            return checked("solve_lu", (lambda x: x,), lambda x: solve_errors(sketch, x, mesh),
                           (X,), n=A.shape[-1], dtype=A.dtype, mesh=mesh)
        safe._raw_call = call
        return safe

    def __call__(self, A, *args, _rounds: int | None = None, donate: bool = False,
                 compute_evecs: bool = True, **kwargs):
        """Run the op on ONE tile (no batch axis).

        ``A`` (and any further matrix operands, e.g. ``solve_lu``'s RHS)
        are moved to :attr:`in_sharding` first — see
        :func:`ensure_sharding`.  A native plan runs the in-tree JAX call
        where one exists (``eigh``) and raises otherwise, naming what owns
        that route.  ``donate=True`` enables in-place CUDA cuSOLVERMp buffer
        donation when supported and gracefully falls back on all other backends.
        ``compute_evecs=False`` skips eigenvector back-transformation on ELPA
        while preserving the ``(W, Q)`` return contract.
        """
        if not compute_evecs and self.op != "eigh":
            raise TypeError(f"compute_evecs is only supported for op='eigh', got op={self.op!r}")
        if self.is_native:
            fn = _NATIVE_CALLABLE.get(self.op)
            if fn is None:
                raise NotImplementedError(
                    f"{self.op} resolved to the NATIVE backend, whose "
                    f"implementation is the caller's own channel-policy "
                    f"route (in LORRAX: the replicated dense factor / 2-D "
                    f"blocked shard_map / per-q ridged solve in "
                    f"isdf/core), not a single call.  Branch on "
                    f"plan.is_native and run it there.")
            return fn(A, *args, **kwargs)
        if (_rounds is None and self.op == "eigh" and self._measured_applies()
                and _measured_rounds(self, A, args, True) == 0):
            return self._library_plan()(A, *args, donate=donate, compute_evecs=compute_evecs, **kwargs)
        one, post = self._entry("one")
        if one is None:
            raise NotImplementedError(
                f"{self.op} backend {self.backend!r} has no single-tile "
                f"entry point — its FFI call factors a whole stack in one "
                f"go (one descriptor, one workspace).  Use plan.batched(); "
                f"a stack of one is a legal stack.")
        ops = [ensure_sharding(x, self.in_sharding) for x in (A, *args)]
        if bool(donate) and (
            (self.backend == "cusolvermp" and self.op in ("eigh", "solve_lu", "cholesky"))
            or (self.backend == "scalapack" and self.op == "solve_lu")
        ):
            kwargs = {**kwargs, "donate": True}
        if self.op == "eigh" and not compute_evecs and self.backend == "elpa":
            kwargs = {**kwargs, "compute_evecs": False}
        if self._is_checked():
            from distrib_la._result_check import call_site
            site = call_site()
            return self._finish(self._program(one, ops, kwargs, "one", site), A, site)
        out = one(*ops, mesh=self.mesh, **kwargs)
        return post(self.backend, *out) if post is not None else out

    def eigh(self, A, *, compute_evecs: bool = True, donate: bool = False, **kwargs):
        """Solve a 2D ``(n, n)`` or 3D ``(nb, n, n)`` Hermitian eigenproblem on this plan.

        Set ``compute_evecs=False`` for spectrum-only solves (skips eigenvector
        back-transformation on ELPA while preserving the ``(W, Q)`` return contract).
        """
        if self.op != "eigh":
            raise ValueError(f"Plan.eigh requires an 'eigh' plan, got op={self.op!r}")
        if A.ndim == 3:
            return self.batched(A, donate=donate, compute_evecs=compute_evecs, **kwargs)
        return self(A, donate=donate, compute_evecs=compute_evecs, **kwargs)

    def batched(self, A, *args, _route: str | None = None, _rounds: int | None = None,
                donate: bool = False, compute_evecs: bool = True, last: int | None = None,
                reload: Callable | None = None, **kwargs):
        """Run the op on a STACK ``(nb, n, n)`` — uniform across backends.

        The same call for every backend, whatever the library underneath
        can and cannot do with a stack.  Operands are moved to
        :attr:`batch_in_sharding` first; :attr:`batched_route` decides how
        the batch executes and is the only thing that decides.

        The native ``eigh`` plan just forwards to ``jnp.linalg.eigh``,
        which is natively batched (and is why ``auto`` picks it).

        ``_route`` is a PRIVATE override, for the batched-vs-serial gate
        that has to run two routes over one set of operands and compare
        them.  Production code passes nothing.  It is private because a
        caller that picks a route has taken back the decision this whole
        module exists to make once — the same reason there is no
        ``backend=`` on a call and only on :func:`plan`.

        ``last`` and ``reload`` concern an eager ``donate=True`` eigh that solves in its operand's
        tiles (:meth:`solves_in_place`); every other route ignores them and returns all vectors.
        ``last``: the caller reads the ``last`` largest eigenvalues' vectors only; at least those
        columns come back, the last ones, beside every eigenvalue.  ``reload``: a callable that
        returns the operand again, for the retries of a failed check.
        """
        if not compute_evecs and self.op != "eigh":
            raise TypeError(f"compute_evecs is only supported for op='eigh', got op={self.op!r}")
        if (self.op == "eigh" and _route is None and not isinstance(A, jax.core.Tracer)
                and _is_batch_layout(A, self.mesh)):
            # Whole matrices already live on their ranks: only the local kernel can
            # serve them, whatever the plan's route (no movement, one batched solve).
            # Checked as polar's batch route is: a non-Hermitian member skips the solver and
            # comes back as a NaN spectrum, refused here by name (the replicated values, every
            # rank reads its own copy).  The face chain's residual probes and retries are not run.
            from distrib_la._batch_reshard import batch_layout_eigh_call
            from distrib_la._result_check import call_site
            W, Z = batch_layout_eigh_call("checked_eigh", self.mesh, A)
            if not (bool(jnp.all(jnp.isfinite(W))) and bool(jnp.all(jnp.isfinite(Z)))):
                raise RuntimeError(
                    f"distrib_la eigh (batch layout): a member of the {tuple(A.shape)} stack is "
                    f"not Hermitian to roundoff or not finite; refused (caller {call_site()})")
            return W, Z
        traced = isinstance(A, jax.core.Tracer)
        if self.op == "eigh" and _route is None and in_checked_retry():
            _rounds = None       # an outer first-route choice never changes its checked backup
        route = self.route_for(A.shape, A.dtype, traced) if _route is None else _route
        if _route is None and self.op == "eigh" and route == ROUTE_BACKEND_BATCHED and A.ndim == 3:
            route = (
                self._whole_mesh_eigh_route(int(A.shape[0]), int(A.shape[-1]), A.dtype, _static=route)
                if route != self.batched_route
                else self._whole_mesh_eigh_route(int(A.shape[0]), int(A.shape[-1]), A.dtype)
            )
        if route not in BATCHED_ROUTES:
            raise ValueError(
                f"unknown batched route {route!r} "
                f"(known: {'|'.join(BATCHED_ROUTES)})")

        # Route (c) deliberately runs the pure-JAX operation even when the
        # plan resolved an FFI backend.  Its layout contract still starts at
        # the same face sharding, including on an explicit native plan.
        if route == ROUTE_BATCH_RESHARD:
            if self.op == "eigh":
                cut = kwargs.pop("cut", None)
                self._reshard_options(kwargs)
                rounds = (int(_rounds) if _rounds is not None else 1 if _route is not None else
                          self.stack_route(A.shape, A.dtype, traced=traced).rounds)
                return self._checked_reshard("eigh", A, rounds, cut)
            return self._batch_reshard((A, *args), kwargs)

        if self.is_native:
            if route != ROUTE_BACKEND_BATCHED:
                raise NotImplementedError(
                    f"native {self.op} has no route {route!r}; its automatic "
                    f"batched entry is {ROUTE_BACKEND_BATCHED!r}, and the "
                    f"only public alternative is "
                    f"{ROUTE_BATCH_RESHARD!r}.")
            return self(A, *args, compute_evecs=compute_evecs, **kwargs)

        rounds = _rounds if _rounds is not None else self._decide(A, args, traced, route)[2]
        if rounds == 0:
            return self._library_plan().batched(
                A, *args, donate=donate, compute_evecs=compute_evecs,
                last=last, reload=reload, **kwargs,
            )
        ops = tuple(ensure_sharding(x, self.batch_in_sharding)
                    for x in (A, *args))
        if self.op == "solve_lu" and self.backend == "cusolvermp":
            # The layout the room admits, as a keyword: the program caches key on it.
            kwargs = {**kwargs, "one_tile": self.lu_one_tile(int(A.shape[-1]))}
        if bool(donate) and route == ROUTE_BACKEND_BATCHED and (
            (self.backend == "cusolvermp" and self.op in ("eigh", "solve_lu", "cholesky"))
            or (self.backend == "scalapack" and self.op == "solve_lu")
        ):
            kwargs = {**kwargs, "donate": True}
            if self.op == "eigh" and not traced:
                kwargs.update({k: v for k, v in (("last", last), ("reload", reload)) if v is not None})
        if self.op == "eigh" and not compute_evecs and self.backend == "elpa":
            kwargs = {**kwargs, "compute_evecs": False}
        if route == ROUTE_BACKEND_BATCHED:
            many, post = self._entry("many", rounds=rounds, nb=int(A.shape[0]))
            if many is None:
                raise NotImplementedError(
                    f"{self.op} backend {self.backend!r} has no stacked FFI "
                    f"entry point, so route {ROUTE_BACKEND_BATCHED!r} does "
                    f"not exist for it.  Its batched route is "
                    f"{self.batched_route!r}.")
            if self._is_checked():
                from distrib_la._result_check import call_site
                site = call_site()
                return self._finish(self._program(many, ops, kwargs, "many", site), A, site)
            out = many(*ops, mesh=self.mesh, **kwargs)
            return post(self.backend, *out) if post is not None else out
        if route == ROUTE_SCAN:
            if self._is_checked():
                from distrib_la._result_check import call_site
                site = call_site()
                if self.op != "eigh" or isinstance(A, jax.core.Tracer):
                    phase = traced_phase() if isinstance(A, jax.core.Tracer) else "all"
                    return self._finish(self._scan_over_single(ops, kwargs, phase=phase), A, site)
                # Eager: the retries run as a second scan only when a matrix failed.
                out = self._scan_over_single(ops, kwargs, phase="first")
                if _flag(out[-1], int(A.shape[-1]), A.dtype):
                    _notices(out[-1], self.op, int(A.shape[-1]), A.dtype, site, final=False)
                    del out
                    out = self._scan_over_single(ops, kwargs, phase="retry")
                return self._finish(out, A, site)
            return self._scan_over_single(ops, kwargs)
        raise AssertionError(f"unhandled batched route {route!r}")

    def reshard_stack(self, op: str, A):
        """Route (c) for a face stack: ``op`` is ``eigh``, ``checked_eigh`` or
        ``normal_eigh`` (polar's right singular vectors), in this plan's
        decided rounds (:meth:`stack_route`), checked as :meth:`_checked_reshard`."""
        traced = isinstance(A, jax.core.Tracer)
        return self._checked_reshard(op, A, self.stack_route(A.shape, A.dtype, op, traced).rounds)

    def _checked_reshard(self, op: str, A, rounds: int, cut=None):
        """Route (c) in ``rounds`` slices, checked (:func:`_reshard_stack_program`).

        A traced caller inlines its phase of the chain (:data:`PHASES`). An eager call runs
        its first attempt alone and the retries as a second program only when the
        first check failed; a result no attempt repairs refuses by name.
        """
        from distrib_la._batch_reshard import validate_batch_reshard_operands
        from distrib_la._result_check import call_site, raise_if_failed
        validate_batch_reshard_operands(op if op != "normal_eigh" else "eigh", self.mesh, (A,))
        face = NamedSharding(self.mesh, P(None, "x", "y"))
        A = ensure_sharding(A, face)
        shape, dtype, site = tuple(int(v) for v in A.shape), str(A.dtype), call_site()

        def program(phase, r=rounds):
            gathered = (False if (phase == "first" or op == "normal_eigh")
                        else _gathered_admitted(self.mesh, shape[-2:], dtype, self.budget_bytes))
            return _reshard_stack_program(op, self.mesh, shape, dtype, int(r), phase,
                                          cut if cut is None or callable(cut) else float(cut),
                                          gathered)
        if op == "normal_eigh":
            return program("all")(A)
        if isinstance(A, jax.core.Tracer):
            values_vectors, failed = program(traced_phase())(A)
            raise_if_failed(failed, "eigh", shape[-1], A.dtype, site)
            return values_vectors
        from lxkit import memory as _plan_mem
        _admit_room = (
            int(self.budget_bytes)
            if isinstance(self.budget_bytes, (int, np.integer))
            else (_plan_mem.room(bucketed=False) if "budget" in _plan_mem.run() else None)
        )
        rounds, first = self._admitted(program, A, int(rounds), room_bytes=_admit_room)
        values_vectors, failed = first(A)
        if _flag(failed, shape[-1], A.dtype):
            _notices(failed, "eigh", shape[-1], A.dtype, site, final=False)
            del values_vectors
            values_vectors, failed = self._admitted(
                program, A, rounds, "retry", room_bytes=_admit_room)[1](A)
            raise_if_failed(failed, "eigh", shape[-1], A.dtype, site)
        return values_vectors

    def _admitted(self, program, A, rounds, phase="first", *, room_bytes: int | None = None):
        """``(rounds, executable)`` of an eager route-(c) attempt (``phase``), admitted at the
        executable that runs: its ``memory_analysis`` plus the solver workspace outside it
        (``local_eigh_workspace``) against the agreed room (``lxkit.memory.room``, every rank
        enters).  Over the room, twice the rounds while a rank's share of a slice still shrinks,
        each compiled only when the one before is over; none fits, the smallest runs under
        ``lxkit.memory.admit``'s warning.  Every rank runs the largest choice any rank made.
        Without a run budget (a bare library call) the decided rounds run."""
        from lxkit import memory
        if int(rounds) < 1:
            raise ValueError(f"route (c) rounds must be >= 1, got {rounds}")
        run = lambda r: _executable(program(phase, r), (A,))
        if "budget" not in memory.run():
            return rounds, run(rounds)
        from distrib_la.workspace import local_eigh_workspace
        nb, n, ranks = int(A.shape[0]), int(A.shape[-1]), int(self.mesh.size)
        candidates = eigh_rounds(nb, ranks, rounds)
        tries = [r for r, share in candidates]
        shares = dict(candidates)

        def price(r):
            return memory.priced((_analysis_bytes(run(r)) or 0) + local_eigh_workspace(
                self.mesh, shares[r], n, A.dtype, batched=True), f"distrib_la route (c) {phase} program, {r} round(s) (compiled)")
        admit_room = int(room_bytes) if room_bytes is not None else memory.room(bucketed=False)
        if len(tries) > 1:
            agreed_room = int(memory._agree(float(admit_room)))
            if agreed_room >= 0:
                kept = [
                    r for r in tries[:-1]
                    if _route_c_round_floor_bytes(
                        self.mesh, nb, n, A.dtype, r, shares[r], phase=phase,
                    ) <= agreed_room
                ]
                kept.append(tries[-1])
                tries = kept
        chosen = memory.admit(f"distrib_la route (c) stack {nb} x {n}^2",
                              tuple((f"{r} round(s)", lambda r=r: price(r)) for r in tries),
                              admit_room, device=False)
        idx = [f"{t} round(s)" for t in tries].index(chosen)
        hi = len(tries) - 1
        i = hi - int(round(memory._agree(float(hi - idx))))
        return tries[i], run(tries[i])

    def make_donated_first_jit(
        self, fn, *, in_shardings, out_shardings, donate_argnums=(0,),
        with_reporter: bool = False,
    ):
        """Build a donating first-phase checked JIT for callers that can supply a fresh retry input."""
        from distrib_la._result_check import _DeferredContextJit, _in_phase, _notices, _signature
        rep = NamedSharding(self.mesh, P())
        phased = _in_phase(fn, "first")
        jitted = _DeferredContextJit(jax.jit(
            phased,
            in_shardings=in_shardings,
            out_shardings=(out_shardings, rep),
            donate_argnums=tuple(donate_argnums),
        ))
        if not with_reporter:
            return jitted

        def report_first(args, status, *, final: bool = False):
            if not status:
                return
            for (op, n, dtype, site), table in zip(
                phased.infos.get(_signature(args), ()), status[1],
            ):
                _notices((status[0], table), op, n, dtype, site, final=final)

        return jitted, report_first

    @staticmethod
    def status_failed(status) -> bool:
        """Return whether a first-phase ``checked_program`` status tuple indicates retry is needed."""
        if not status:
            return False
        from distrib_la._result_check import _flag
        return bool(_flag(status))

    def _reshard_options(self, kwargs: dict):
        """Refuse keywords route (c) cannot honour.

        A block size configures a distributed library descriptor the local
        JAX kernel lacks, so it is dropped rather than failing a universal
        route flag at call time; eigh's vectors hint is moot, because the
        public contract returns (W, Z) on every route. Any other keyword has
        no native-JAX meaning.
        """
        options = {k for k in kwargs
                   if k != "block_size" and not (self.op == "eigh" and k == "compute_evecs")}
        if options:
            raise TypeError(
                f"batch_reshard {self.op}: keyword(s) "
                f"{', '.join(sorted(options))} have no native-JAX meaning")

    def _batch_reshard(self, ops: tuple, kwargs: dict):
        """Route (c) for a factor or solve: staged movement, local native op, staged inverse."""
        self._reshard_options(kwargs)
        from distrib_la._batch_reshard import (
            batch_reshard_call, validate_batch_reshard_operands,
        )
        # Shape refusals precede even the face placement, and therefore
        # precede every collective in the route.
        validate_batch_reshard_operands(self.op, self.mesh, ops)
        ops = tuple(ensure_sharding(x, self.batch_in_sharding) for x in ops)
        return batch_reshard_call(self.op, self.mesh, ops)

    def _scan_over_single(self, ops: tuple, kwargs: dict, *, phase=None):
        """Route (a): ``lax.scan`` over this plan's own single-matrix call.

        The body is exactly what :meth:`__call__` does to one tile —
        :func:`ensure_sharding` onto :attr:`in_sharding`, the backend's
        single-matrix entry, then the per-backend result normaliser — so
        the two surfaces cannot drift apart by construction.  ``lax.scan``
        stacks the per-matrix outputs itself, preserving whatever pytree
        the single-matrix call returns (a bare array, or eigh's
        ``(W, Z)``).

        The scan is ``jax.jit``-ed and cached per signature.  That is not
        decoration: see :data:`_SCAN_CACHE` for the measurement that says
        an uncached eager scan is slower than the Python loop it replaces.
        """
        one, post = self._entry("one")
        if one is None:
            raise NotImplementedError(
                f"{self.op} backend {self.backend!r} has neither a stacked "
                f"FFI entry point nor a single-tile one to scan, which "
                f"should be unreachable: every row of the impl table has at "
                f"least one of them.")

        mesh, backend, tile = self.mesh, self.backend, self.in_sharding

        def _build():
            def _one_matrix(carry, tiles):
                # A checked entry returns its failure flag too; the scan stacks it.
                extra = {} if phase is None else {"_phase": phase}
                out = one(*(ensure_sharding(t, tile) for t in tiles),
                          mesh=mesh, **extra, **kwargs)
                return carry, (post(backend, *out) if post is not None
                               else out)

            def _scanned(*stacks):
                # An EMPTY carry: nothing crosses from matrix q to matrix
                # q+1, and writing that down is the claim that the batch
                # axis is independent.
                _, stacked = jax.lax.scan(_one_matrix, None, stacks,
                                          unroll=BATCHED_SCAN_UNROLL)
                return stacked

            return jax.jit(_scanned)

        gathered = False if phase == "first" else self._gathered(ops)
        key = scan_signature(self.op, self.backend, mesh, ops, kwargs,
                             extra=(phase, gathered))
        return cached_scan(key, _build)(*ops)


def _size_routed_library(
    op: str, requested: str, mesh_xy: Mesh, n, resolved: str, *, nb: int | None = None,
) -> bool:
    """True when ``distributed`` exceeded the one-device bound via :func:`decide_route`."""
    from distrib_la import resolve as _resolve
    if (str(requested).strip().lower() != "distributed" or n is None
            or resolved in (NATIVE, ONE_DEVICE)):
        return False
    from lxkit import memory
    platform = _resolve.mesh_platform(mesh_xy)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    budget = memory.run().get("budget")
    bound = _resolve.one_device_max_n(
        op, platform, None if budget is None else int(budget), ranks=px * py, nb=nb)
    if bound is None:
        return False
    n_i = int(n)
    dec = decide_route(
        op, nb=(px * py if nb is None else max(1, int(nb))), n=n_i, mesh=mesh_xy,
        room=analytic_op_bytes(op, int(bound)),
        workspace_bytes=analytic_op_bytes(op, n_i), platform=platform,
        stage=f"distrib_la.resolve.{op}", record=False,
    )
    if dec.local_batch:
        return False
    _resolve._SIZE_DECISIONS.setdefault(
        ("batched-route", op, platform, px, py, n_i),
        f"{op} 'distributed' n={n_i} on the {px}x{py} {platform} mesh: batched route "
        f"'auto' -> {resolved}'s own entry (n > {bound}: the size route chose {resolved})")
    record_routing_decision(
        stage=f"distrib_la.resolve.{op}", op=op, shape=f"n={n_i} ({px}x{py})",
        workspace_bytes=int(dec.workspace_bytes or 0), room_bytes=None,
        route="distributed-face", reason=f"n={n_i} > {bound} -> {resolved} (batched_route='auto')",
        platform=platform,
    )
    return True


def _cpu_absent_fallback_allowed(
    op: str, mesh_xy: Mesh, exc: Exception, *, backend: str = "distributed",
) -> bool:
    """True ONLY on CPU meshes when ``backend='distributed'`` fails because host FFI is
    absent (``LibraryNotBuilt``) or emulated (``ndev != nproc``).

    Never allows fallback on CUDA/ROCm, never demotes explicit vendor backends
    (e.g. ``backend='scalapack'``), and never masks a broken built ``.so``
    (``LibraryUnusable`` / ``AbiMismatch`` / missing symbol / unrecognized ``RuntimeError``).
    """
    if str(backend).strip().lower() != "distributed":
        return False
    from distrib_la import loader, resolve as _res
    if not _res.mesh_is_cpu(mesh_xy):
        return False
    if NATIVE2D not in _res.BACKEND_CHOICES.get(op, ()):
        return False
    if isinstance(exc, loader.LibraryUnusable):
        return False
    if isinstance(exc, loader.LibraryNotBuilt):
        return True
    if isinstance(exc, ValueError):
        ndev = int(mesh_xy.devices.size)
        nproc = _res._process_count()
        return ndev != nproc and "ONE JAX process per mesh device" in str(exc)
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        if any(tok in msg for tok in ("LibraryUnusable", "AbiMismatch", "NativeAbiMismatch", "does not export")):
            return False
        return "LibraryNotBuilt" in msg
    return False


def plan(op: str, mesh_xy: Mesh, *, backend: str = "auto",
         n: int | None = None,
         nb: int | None = None,
         batched_route: str | None = None,
         budget_bytes: int | RoomExhausted | None = None,
         price_only: bool = False,
         cpu_absent_fallback: bool = False) -> Plan:
    """Resolve ``op`` on ``mesh_xy`` ONCE and return the callable plan.

    Every guard (vocabulary, platform, known-broken combinations,
    compiled-capability probe, process coverage, mesh geometry,
    divisibility when ``n`` is given) fires HERE, before any work — this is
    exactly :func:`distrib_la.resolve.resolve_backend`, so the resolution is
    identical to calling it directly and the same ``ValueError`` /
    ``RuntimeError`` messages come out.

    Hoist the plan out of loops.  Resolution loads the FFI library and
    calls ``jax.process_count``; the first FFI call additionally builds a
    BLACS / cuSOLVERMp context and compiles an XLA module (1.4–2.7 s
    measured), and both are per-plan, amortised from call 2.

    Parameters
    ----------
    op
        One of :data:`distrib_la.resolve.OPS`.
    mesh_xy
        The ``('x','y')`` device mesh the op runs on.
    backend
        A name from ``BACKEND_CHOICES[op]``; ``'auto'`` by default.
    n
        Matrix extent, when known.  Passing it turns the divisibility rule
        into a resolve-time error instead of a call-time one.
    batched_route
        ``'batch_reshard'`` (the default without a budget) stages the batch
        over the mesh and runs the device-local native JAX operation.
        ``'auto'`` explicitly requests the backend-batched/scan choice. See
        :attr:`Plan.batched_route`. Leave it out with ``budget_bytes``.
    budget_bytes
        The caller's room per rank beside its own live set, the same on every
        rank (0: no room). Given without a route, the service decides each
        eigh stack by capacity (:meth:`Plan.stack_route`): whole matrices per
        rank (route (c), in rounds) when the compiled program that runs it
        fits the room, else the whole-mesh provider.  With ``backend='auto'``
        (eigh) the whole-mesh provider is the platform's ``distributed``
        backend when it resolves on this mesh, so the plan equals the one an
        explicit ``distributed`` request builds; when it does not, the plan is
        native, runs route (c), and refuses by name at the first stack that
        needs the whole mesh (:func:`~distrib_la.resolve.resolve_eigh_capacity`).
        This is how a ``linalg = local`` deck asks for the capacity route.
        The room also caps an explicit ``distributed`` request's size route
        (resolve guard 1b): ``one_device`` only where one whole matrix fits it.

    ``budget_bytes`` may be :class:`RoomExhausted` (0 bytes, a stage admitted over
    budget: the whole mesh with a warning). An ``auto`` eigh plan that its room
    decides refuses room 0 otherwise (``GATE distrib_la_room``, naming the caller)
    unless ``price_only=True``: a plan for pricing queries that never decides or
    runs a stack (``GATE distrib_la_price_only``).

    There is deliberately NO ``batched=`` flag.  The design sketch carried
    one; it would have changed nothing about resolution (both shardings are
    on every plan and :meth:`Plan.batched` is always available), so it could
    only be a second way to say what the call already says — which is the
    kind of concept this extraction exists to remove, not add.
    """
    # A room exhausted by an admitted over-budget stage counts as 0 bytes (RoomExhausted).
    exhausted = budget_bytes if isinstance(budget_bytes, RoomExhausted) else None
    if exhausted is not None:
        budget_bytes = 0
    if op not in OPS:
        raise ValueError(f"unknown linalg op {op!r} (known: {'|'.join(OPS)})")
    route_defaulted = batched_route is None and budget_bytes is None
    if batched_route is None:
        batched_route = "auto" if budget_bytes is not None else BATCHED_ROUTE_DEFAULT
    batched_route = str(batched_route).strip().lower()
    if batched_route not in BATCHED_ROUTE_CHOICES:
        raise ValueError(
            f"unknown batched route {batched_route!r} (known: "
            f"{'|'.join(BATCHED_ROUTE_CHOICES)})")
    capacity_refusal = None
    if op == "eigh" and budget_bytes is not None and str(backend).strip().lower() == "auto":
        # Local where a stack fits the room, the platform's whole-mesh eigh
        # where it does not (resolve_eigh_capacity; refused by name at that
        # stack when this mesh has none).
        resolved, capacity_refusal = resolve_eigh_capacity(mesh_xy, n=n)
    else:
        # A room caps the size route of ``distributed`` as well (guard 1b): one
        # whole matrix per rank must fit it, or the leg's library runs.
        from distrib_la import loader as _dla_loader
        try:
            resolved = resolve_backend(op, backend, mesh_xy, n=n, room=budget_bytes, nb=nb)
        except (RuntimeError, ValueError, _dla_loader.LibraryNotBuilt) as exc:
            if not (cpu_absent_fallback and _cpu_absent_fallback_allowed(op, mesh_xy, exc, backend=backend)):
                raise
            from lxkit import announce_once
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            resolved = resolve_backend(op, NATIVE2D, mesh_xy, n=n, room=budget_bytes, nb=nb)
            announce_once(
                ("distrib_la.plan", "cpu_absent_fallback", op, px, py),
                f"  [distrib_la.plan] {op} backend {backend!r} on CPU {px}x{py} mesh: "
                f"host FFI library absent or emulated multi-device mesh — falling back to {NATIVE2D!r}.",
                scope="rank0",
            )
    from lxkit import memory as _lx_memory
    if (route_defaulted and batched_route == ROUTE_BATCH_RESHARD
            and ((op == "solve_lu" and resolved == NATIVE2D)
                 or _size_routed_library(op, backend, mesh_xy, n, resolved, nb=nb)
                 or (_lx_memory.force_distributed_la()
                     and resolved not in (NATIVE, ONE_DEVICE)
                     and int(mesh_xy.size) > 1))):
        # Route (c) solves each matrix WHOLE on one device: exactly what the size
        # route just ruled out for this n.  Left as the default it ran a 20480
        # complex LU on one GCD of a plan that reports the leg library (MI250X P4,
        # dlascale probe1); the leg library's own route runs instead.  An
        # explicit batched_route is honoured as named.
        batched_route = "auto"
    ffi = resolved != NATIVE
    if budget_bytes is not None:
        import operator
        budget_bytes = operator.index(budget_bytes)
        if budget_bytes < 0:
            raise ValueError(f"budget_bytes must be non-negative, got {budget_bytes}")
    face = ffi or batched_route == ROUTE_BATCH_RESHARD or capacity_refusal is not None
    tile = NamedSharding(mesh_xy, P("x", "y")) if face else None
    stack = NamedSharding(mesh_xy, P(None, "x", "y")) if face else None
    if batched_route == ROUTE_BATCH_RESHARD or budget_bytes is not None:
        # Eager plan construction is the legal place for runtime setup; the
        # returned Plan.batched remains trace-safe.
        from distrib_la._collectives import warm_mesh_cliques
        warm_mesh_cliques(mesh_xy)
    return Plan(op=op, requested=str(backend), backend=resolved,
                mesh=mesh_xy, n=None if n is None else int(n),
                in_sharding=tile, batch_in_sharding=stack,
                requested_batched_route=batched_route,
                budget_bytes=budget_bytes, capacity_refusal=capacity_refusal,
                size_route=size_route_note(op, backend, mesh_xy, n, resolved, budget_bytes, nb=nb),
                room_exhausted=exhausted, price_only=bool(price_only))


def eigh(
    A,
    *,
    mesh: Mesh,
    backend: str = "auto",
    batched_route: str | None = None,
    budget_bytes: int | RoomExhausted | None = None,
    compute_evecs: bool = True,
    donate: bool = False,
    **kwargs,
):
    """Solve a 2D ``(n, n)`` or 3D ``(nb, n, n)`` Hermitian eigenproblem via :func:`plan`.

    Set ``compute_evecs=False`` for spectrum-only solves (skips eigenvector
    back-transformation on ELPA while preserving the ``(W, Q)`` return contract).
    """
    p = plan(
        "eigh",
        mesh,
        backend=backend,
        n=int(A.shape[-1]),
        batched_route=batched_route,
        budget_bytes=budget_bytes,
    )
    return p.eigh(A, compute_evecs=compute_evecs, donate=donate, **kwargs)
