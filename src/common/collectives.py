"""THE cross-process layer: one wrapped API for everything that spans ranks.

A driver that needs another process's data — or needs to agree with it —
calls this module and nothing below it.  Nothing here requires the caller to
know what a ``Mesh``, a ``NamedSharding``, a ``shard_map`` or
``multihost_utils`` is; that is the point.  Every function imports jax
*inside its body*, so importing this module costs nothing and is safe before
``jax.distributed.initialize``.

In the order a driver meets it: **topology** (:func:`process_rank_world`,
:func:`device_count`); **the mesh and its warm-up** (:func:`prepare_mesh`,
:func:`resolve_mesh`, :func:`single_device_mesh`); **staging onto a mesh
without a collective** (:func:`device_put_process_local`,
:func:`replicate_to_mesh`, :func:`shard_over_k`); **vacating a mesh without
a collective** (:func:`spill_to_host`, :func:`restore_from_host` — the
same anti-collective idiom run in the other direction, for bounding a
multi-stage driver's live set rather than for placement); **reductions and gathers**
(:func:`psum_replicate`, :func:`all_gather_processes`,
:func:`gather_to_host`, :func:`gather_indexed_blocks`,
:func:`psum_scatter_checked`); **the k-partitioned sweep**
(:func:`local_share`, :func:`sweep_local_k`, :func:`gather_k_blocks`); and
**barriers** (:func:`barrier`, :func:`warm_mesh_cliques`).

Two of these are the ones a physics driver actually wants:
:func:`prepare_mesh` (*"give me the run's mesh, with every communicator it
will need already created"*) and :func:`gather_k_blocks` (*"run this per-k
block on every k and hand me all of them"*), with the partition, the
pipelining, the warm-up and the gather inside.

Two pairs here look interchangeable and are not — read their docstrings
before choosing.  :func:`all_gather_processes` vs :func:`gather_to_host`
(different-value-per-process vs one-global-array; the wrong branch silently
multiplies the leading axis by P), and ``warm_mesh_cliques`` vs
``runtime.nccl_warmup`` (only :func:`prepare_mesh`'s CALL SITE unifies them;
their bodies must stay separate).

Why the barrier is the module's founding member
-----------------------------------------------
The codebase had seven copies of this shape, wrapped around the barrier
that follows a rank-0-only HDF5 write::

    try:
        from jax.experimental import multihost_utils as _mh
        _mh.sync_global_devices("restart_head_scalars")
    except Exception:
        pass

The intent was benign — "don't blow up in a single-process run" — but the
handler catches far more than that.  ``sync_global_devices`` raises when
the distributed client is *broken*: a peer has died, a timeout expired, a
rank reached a barrier its peers never will.  Swallowing that is the worst
possible response, because the surviving rank then sails past a barrier
its peers are still blocked in.  The result is the campaign's signature
failure: the job hangs or half-completes, srun reaps it, and the exit code
at the sbatch level is **0**.

The correct split is:

* **single process** → the barrier is genuinely a no-op; skip it, silently.
* **``multihost_utils`` unavailable** → ditto (there is nothing to sync).
* **anything else** → fatal.  Let it propagate so the rank dies loudly and
  takes the job's exit code with it.

That is what :func:`barrier` implements, and it is the *only* thing it
does differently from the code it replaces.

The module's second job — :func:`device_put_process_local` — is the
mirror image: a cross-process placement that must NOT become a
collective.  See its docstring for the JAX behaviour it works around.

Its third job — :func:`spill_to_host` / :func:`restore_from_host` — runs
that mirror image in the OTHER direction: moving an already-sharded
``jax.Array`` off-device and back, touching only shards a process already
owns, so a driver holding several large sharded results across stages
(``gw.screening.compute_screening``'s per-role W is the motivating
caller) can bound how many are resident on-device at once without a
second chi0/W implementation or a disk round-trip.
"""
from __future__ import annotations

import abc
import atexit
import concurrent.futures
import contextlib
import functools
import itertools
import logging
import math
import os
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

from ffi import _services

_services.ensure_on_path()
from lxkit import (device_put_process_local, device_put_process_local_cached,
                   device_put_process_tiles, placement_cache_stats)
from lxkit import ordered_psum, ordered_psum_scatter


__all__ = [
    # topology
    "process_count",
    "process_rank",
    "process_rank_world",
    "device_count",
    # barriers
    "barrier",
    "agree_io_error",
    "xor_to_all",
    "rank0_transaction",
    "in_rank_local_io",
    "rank0_atomic_file_transaction",
    "collective_atomic_file_transaction",
    # mesh construction (and the warm-up that must accompany it)
    "resolve_mesh",
    "single_device_mesh",
    "mesh_is_emulated",
    "prepare_mesh",
    # staging a host table onto a mesh, without a collective
    "device_put_process_local",
    "device_put_process_local_cached",
    "device_put_process_tiles",
    "placement_cache_stats",
    "replicate_to_mesh",
    "shard_over_k",
    # host staging without a collective
    "HostSpill",
    "is_host_spill",
    "is_ram_q_host_spill",
    "is_disk_spill",
    "is_q_spill",
    "q_host_spill_slot",
    "init_q_host_spill_slot",
    "set_q_host_spill_shard",
    "disk_q_spill_policy",
    "tier_pin_policy",
    "should_use_disk_q_spill",
    "allocate_q_disk_spill",
    "spill_to_q_disk",
    "ensure_q_host_spill",
    "restore_any_host_spill",
    "release_host_spill",
    "spill_to_host",
    "restore_from_host",
    "QSpillBase",
    "QHostSpill",
    "QDiskSpillRowView",
    "view_q_spill_rows",
    "AsyncQHostWriter",
    "spill_to_q_host",
    "allocate_q_host_spill",
    "write_q_host_slice",
    "slice_host_spill",
    "release_q_slice",
    "restore_q_host_spill",
    "restore_q_host_spill_streaming",
    "stream_q_host_row_slab_4d",
    "stream_q_host_subtile_4d",
    "write_q_host_subtile",
    "q_host_spill_nbytes",
    "put_local_device_shards",
    "prefetch_small_shards_to_host_async",
    "PINNED_BURST_FLUSH_BYTES",
    "clear_collectives_staging_cache",
    # reductions and gathers
    "psum_replicate",
    "transpose_xy",
    "to_transpose_partner",
    "xy_tile_mesh",
    "all_gather_processes",
    "broadcast_from_process",
    "gather_contiguous_processes",
    "gather_to_host",
    "gather_indexed_blocks",
    "gather_indexed_blocks_to_owner",
    "psum_scatter_checked",
    "COLLECTIVE_RTOL",
    # the k-partitioned sweep
    "local_share",
    "sweep_local_k",
    "gather_k_blocks",
    "sweep_lookahead",
    # impl=mpi clique warm-up
    "warm_mesh_cliques",
]


def _jax_int(attr: str, default: int) -> int:
    """``int(jax.<attr>())``, or ``default`` when jax is absent OR its backend
    is not initialised yet — both of which mean "treat this as local"."""
    try:
        import jax
        return int(getattr(jax, attr)())
    except Exception:                                          # noqa: BLE001
        return default


def process_count() -> int:
    """Number of participating processes (1 when JAX is not distributed)."""
    return _jax_int("process_count", 1)


def process_rank() -> int:
    """This process's index in the world (0 when JAX is not distributed)."""
    return _jax_int("process_index", 0)


def process_rank_world() -> tuple[int, int]:
    """``(rank, world)`` for a work partition — PROCESS granularity.

    The unit of parallelism for every sweep in this module is the process
    (one full CPU socket on Frontera, one device), not the device, because
    the sweeps run on process-local single-device arrays.  A build with
    more than one addressable device per process would break that
    identity; :func:`psum_replicate` asserts it rather than silently
    mis-assembling.
    """
    return process_rank(), process_count()


def device_count() -> int:
    """Global device count — what a run should print, not ``len(local)``."""
    import jax
    return int(jax.device_count())


#: Seconds a rank waits at a :func:`barrier` for its peers before the barrier fails
#: (the coordination service's deadline; a rank that never arrives -- a mismatched
#: name, a dead peer -- surfaces as this error instead of a hang).
BARRIER_TIMEOUT_S = 1800
_BARRIER_SERIAL: dict = {}


def _coordination_barrier(name, _mh):
    """Host barrier through the distributed runtime's coordination service.

    No device work: ``multihost_utils.sync_global_devices`` all-gathers a name hash
    through the devices (an H2D put, a collective and a D2H read per barrier).  Every
    caller here orders HOST work (a rank-0 HDF5 write, a file closed before another
    rank opens it, a timing band), which the coordination barrier orders without
    touching a device.  Each use of a name gets its own barrier id (the n-th use on
    every rank, in program order), so a name can recur.  Without a distributed client
    (a multi-process run started outside ``jax.distributed``) the device barrier is
    used, with one notice (GATE barrier_coordination).
    """
    from jax._src import distributed as _dist
    client = getattr(_dist.global_state, "client", None)
    if client is None:
        if "notice" not in _BARRIER_SERIAL:
            _BARRIER_SERIAL["notice"] = True
            logging.getLogger("lorrax.collectives").debug(
                "  GATE barrier_coordination: no distributed runtime client; "
                "collectives.barrier uses the device barrier (sync_global_devices)")
        _mh.sync_global_devices(name)
        return
    n = _BARRIER_SERIAL[name] = _BARRIER_SERIAL.get(name, 0) + 1
    client.wait_at_barrier(f"lorrax.barrier:{name}:{n}", int(BARRIER_TIMEOUT_S * 1000))


def barrier(name: str, *, print_fn: Callable[..., Any] = print) -> bool:
    """Synchronize all processes at ``name``; fatal if the collective fails.

    Returns True when a real barrier was executed, False when it was
    correctly skipped as a single-process no-op.  Never returns after a
    *failed* barrier — that raises.

    Parameters
    ----------
    name
        Barrier label.  Must be identical on every rank; JAX uses it as
        the collective key, so a typo on one rank is itself a hang.
    print_fn
        Used only to annotate the failure before re-raising, so the log
        names the barrier that broke rather than just the traceback.
    """
    try:
        from jax.experimental import multihost_utils as _mh
    except ImportError:
        # No multihost support compiled in: nothing to synchronize.
        return False
    if process_count() <= 1:
        return False
    try:
        _coordination_barrier(name, _mh)
    except Exception as exc:
        # Do NOT swallow.  A broken barrier in a multi-process run means
        # this rank is about to diverge from its peers; continuing turns a
        # crash into a hang-then-rc-0.
        print_fn(
            f"  *** LORRAX SANITY FAILURE: collective barrier {name!r} failed "
            f"across {process_count()} processes ({type(exc).__name__}: "
            f"{exc}).  This rank is now out of step with its peers — "
            f"aborting rather than continuing into an undefined collective "
            f"state. ***"
        )
        raise
    return True


# ---------------------------------------------------------------------------
# Mesh construction
# ---------------------------------------------------------------------------


def _require_addressable(mesh, *, origin: str):
    """Refuse a mesh in which THIS process owns no device.

    21 production sites build their own ``Mesh`` (enumerated in
    ``wk_REL/API_LINKAGE_AUDIT.md`` §B.1, plus 19 more in ``common/*_test.py``);
    five build the 1x1 one as
    ``Mesh(jax.devices()[:1].reshape(1,1), …)``, which is the standing bug —
    ``jax.devices()`` is the GLOBAL list, so every rank builds a mesh over
    *process 0's* device and every rank >= 1 gets a mesh with ZERO
    addressable devices.  Nothing complains until the first array is placed
    on it, at which point ``jax.make_array_from_process_local_data`` runs
    ``next(iter(addressable_shards.values()))`` (jax/_src/array.py:1017) over
    an empty map and raises a BARE ``StopIteration`` — no message, no rank,
    no mention of a mesh.

    ``Mesh.local_devices`` (jax/_src/mesh.py:425) keeps only devices whose
    ``process_index`` matches this client's, so an empty list is exactly that
    case.  Refusing here names the caller, which is the only place the mesh's
    provenance is still known.
    """
    if not list(mesh.local_devices):
        raise RuntimeError(
            f"{origin}: the mesh over devices "
            f"{[int(d.id) for d in mesh.devices.flat]} contains NO device "
            f"addressable by process {process_rank()} of {process_count()}.  "
            f"Nothing can be computed on it, and the first array placed on it "
            f"would raise a bare StopIteration from "
            f"jax.make_array_from_process_local_data.  The usual cause is "
            f"``jax.devices()[:1]`` (the GLOBAL list — process 0's device on "
            f"every rank) where ``collectives.single_device_mesh()`` was "
            f"meant.")
    return mesh


#: The one canonical SQUARE mesh per axis-name tuple, cached on first
#: resolution.  Same identity contract as ``_PROCESS_LOCAL_MESH`` below and
#: for the same reason: shape-keyed jit caches key on the output
#: ``NamedSharding``, which embeds the mesh OBJECT, so a library that
#: re-resolves after ``runtime.initialize_communicator_stack`` built the
#: run's mesh must get THE mesh back, not an equal-but-distinct twin
#: (``centroid.distribution.build_mesh`` and the BSE factory both re-resolve).
_CANONICAL_MESHES: dict = {}


def resolve_mesh(mesh=None, *, axis_names=("x", "y")):
    """THE run's device mesh: pass your own, or get the canonical SQUARE one.

    Callers that already hold the run's mesh (the GW driver) pass it, so no
    second mesh — and no second communicator — is created.  A CLI has none
    and gets the s x s mesh over ``jax.devices()`` (s = sqrt of the device
    count), degenerating to 1x1 on a single device so every code path is
    identical at P=1.

    ONLY SQUARE 2-D MESHES ARE SUPPORTED (owner ruling, repo
    ``docs/architecture/decisions.md`` 2026-08-01): rectangular meshes
    complicate ScaLAPACK grid geometry and the divisibility contracts for no
    measured benefit at our scales.  A device count that is not a perfect
    square REFUSES here, naming the square counts to request.  The ruling's
    stated safety net — build s x s and idle the surplus ranks — is
    deliberately NOT implemented on this stack, because idle ranks cannot be
    made deadlock-free without deep surgery: (a) under the production
    transport ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi``, communicator
    creation is ``MPI_Comm_split`` — collective over ``MPI_COMM_WORLD`` (see
    :func:`warm_mesh_cliques`) — so a rank outside the mesh that never
    executes the warm-up jits leaves every in-mesh rank blocked in the split;
    (b) :func:`psum_replicate` and the k-sweep gathers assume mesh size ==
    process count; (c) ``multihost_utils`` barriers span the WORLD, so idle
    ranks would have to replay the entire driver control flow in lockstep
    while skipping every mesh-touching jit.  A refusal that names the square
    count is the deadlock-free form of the same rule.

    The mesh is built ONCE per process per axis-name tuple and cached
    (``_CANONICAL_MESHES``): ``runtime.initialize_communicator_stack``
    resolves it at driver import, and every later no-argument call — a
    library helper resolving "the run's mesh" for itself — gets the same
    object rather than an equal-but-distinct twin that would double every
    shape-keyed jit cache.

    Either way the result is checked with :func:`_require_addressable`, so a
    mesh this process cannot compute on is refused here rather than
    manifesting as a bare ``StopIteration`` several layers down.
    """
    import math

    import jax
    import numpy as np
    from jax.sharding import Mesh

    if mesh is not None:
        return _require_addressable(mesh, origin="resolve_mesh(caller's mesh)")
    key = tuple(axis_names)
    cached = _CANONICAL_MESHES.get(key)
    if cached is not None:
        return _require_addressable(cached, origin="resolve_mesh(canonical)")
    devices = jax.devices()
    total = len(devices)
    s = math.isqrt(total)
    if s * s != total:
        raise RuntimeError(
            f"resolve_mesh: this run has {total} devices over "
            f"{process_count()} process(es), and {total} is not a perfect "
            f"square.  Only square 2-D meshes are supported (repo "
            f"docs/architecture/decisions.md, 2026-08-01) — request "
            f"{s * s} processes (a {s}x{s} mesh) or {(s + 1) * (s + 1)} "
            f"(a {s + 1}x{s + 1} mesh).  Idle-rank truncation to {s}x{s} is "
            f"not implemented: under JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi, "
            f"communicator creation is collective over MPI_COMM_WORLD, so "
            f"the {total - s * s} out-of-mesh rank(s) would deadlock the "
            f"in-mesh ranks at their first collective (see the resolve_mesh "
            f"docstring for the full argument).")
    built = _require_addressable(
        Mesh(np.asarray(devices).reshape(s, s), axis_names=key),
        origin="resolve_mesh")
    _CANONICAL_MESHES[key] = built
    return built


#: The one cached process-local mesh.  A module global, not a
#: ``functools.lru_cache``, so it is greppable and so the identity contract
#: below is visible at the point it is enforced.
_PROCESS_LOCAL_MESH = None


def single_device_mesh():
    """THE 1x1 ``('x','y')`` mesh over **this process's own** device.

    Use wherever a jit must run process-locally: every rank gets a different
    mesh holding a different device, so the program compiles and runs with no
    collective and no cross-rank agreement on shapes.  Safe at any P — which
    is what distinguishes it from a same-named helper that means "collapse to
    ONE device for the whole run" and must refuse at P>1.

    **There must be exactly one of these objects per process, and this module
    owns it.**  That is a correctness requirement, not tidiness: the
    shape-keyed jit caches in ``common.wfn_transforms`` (``to_box`` and
    friends) key on the output ``NamedSharding``, which embeds the mesh
    OBJECT, so a second equal-but-distinct 1x1 ``Mesh`` doubles every one of
    them.  ``common.wfn_transforms.process_local_mesh`` is an alias for this
    function — the same object, not a second implementation.

    It was defined there until 2026-07-31, and this module reached *up* into
    that ψ-transform kernel to borrow it: the cross-process service importing
    a physics module to learn where its own device is.  The identity contract
    is unchanged; only the direction of the import is.

    NOTE the difference from ``jax.devices()[:1]``, the spelling this helper
    replaces at its call sites: ``jax.devices()`` is the GLOBAL device list,
    so ``jax.devices()[0]`` is process 0's device on every rank — a mesh no
    rank but 0 can compute on.
    """
    global _PROCESS_LOCAL_MESH
    if _PROCESS_LOCAL_MESH is None:
        import jax
        import numpy as np
        from jax.sharding import Mesh
        _PROCESS_LOCAL_MESH = Mesh(
            np.asarray(jax.local_devices()[:1]).reshape(1, 1),
            axis_names=('x', 'y'))
    return _PROCESS_LOCAL_MESH


def mesh_is_emulated(mesh) -> bool:
    """True when ``mesh`` spans more devices than this run has processes.

    ``mesh.devices.size > 1 and process_count() == 1`` — one process
    owning every cell of a multi-device mesh, which is what
    ``--xla_force_host_platform_device_count=N`` produces and what a real
    ``srun -n N`` never does.

    The predicate reads ``process_count()``, not the XLA flag, and that is
    load-bearing in both directions: a real ``-n 4`` leg sets no flag and
    must never be labelled emulated, and a flagged single-process run must
    never be labelled real.

    It is also platform-blind, which is the third direction and the one
    that bites.  It reads ``devices.size`` and ``process_count()`` and
    nothing else, so it is equally true of a single-process multi-GPU mesh
    — ``resolve_mesh()`` on a 4-GPU box, or a test harness child handed all
    four GPUs.  That geometry is not an emulation; it is the arm deleted
    with the cuSOLVERMg backend (``docs/architecture/slab_io.md``: one
    process per device), and every FFI
    transport refuses it.  So a consumer that tiers down on this predicate
    must add its own platform guard, or it will serve a deleted geometry
    through a path nobody chose.  ``file_io._slab_io_serial`` does exactly
    that (``ffi.gate.mesh_ffi_platform(mesh) != "cpu"`` → refuse), and
    ``tests/test_slab_io_emulated_mesh.py`` has the false case.  Widening
    this predicate to read the platform itself would be wrong: "more
    devices than processes" is a true statement about that mesh, and the
    consumers that only ask the question (rather than tiering down on it)
    want the honest answer.

    What it is for.  A mesh cell is a per-device thing; an MPI/NCCL/HDF5
    context is a per-process thing.  Every transport that bootstraps one
    context per mesh cell (``ffi.io.open_file``,
    ``distrib_la._scalapack``) therefore requires ``p*q == process_count()`` and
    refuses an emulated mesh — correctly, since all N devices would share
    rank 0's hyperslab or communicator.  A component with a serial tier
    (``wfn_loader``'s ``eager``, ``file_io._slab_io_serial``) asks this
    instead, and selects the tier that needs no per-cell context.  It is a
    tier predicate, never a fallback trigger: nothing may call it after a
    transport has failed.

    ``False`` at ``P=1/D=1`` (nothing to emulate) and at every ``P>1``,
    including the misconfiguration where one of several processes was
    handed extra devices — that one is a refusal at the transport, not a
    tier-down here.
    """
    try:
        size = int(mesh.devices.size)
    except AttributeError as exc:
        raise TypeError(
            f"mesh_is_emulated: expected a jax.sharding.Mesh, got "
            f"{type(mesh).__name__} — the predicate reads mesh.devices.size "
            f"against process_count()") from exc
    return size > 1 and process_count() == 1


def prepare_mesh(mesh=None, *, axis_names=("x", "y"), print_fn=print):
    """:func:`resolve_mesh`, then warm every communicator the run will need.

    THE call a driver should make once, before any jit.  Nobody owned
    collective warm-up, so it was happening by luck: ``gw.gw_jax`` calls only
    ``runtime.nccl_warmup``, and under
    ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`` its mesh gets clique-warmed
    *incidentally*, by whichever physics kernel fires a collective first
    (``common/zeta_projection.py``, ``common/contract_bands.py``).  That works only while those early
    programs stay small enough for XLA's SEQUENTIAL thunk executor; a larger
    one takes the parallel executor and lands on the very refusal that killed
    the BSE TDA Lanczos outright (32 refusals at P=16, gate 7881216).  A
    physics kernel performing distributed-runtime initialisation is the
    layering inverted; this function is where it belongs.

    THE TWO WARM-UPS ARE NOT MERGED, AND MUST NOT BE.  Only the CALL SITE is
    unified here.

    * :func:`warm_mesh_cliques` (CPU/MPI) is correct *because* its jit is
      small enough that XLA takes ``ThunkExecutor::ExecuteSequential`` and
      runs the thunk inline on the calling thread — that inlining IS the
      mechanism, not an implementation detail.
    * ``runtime.nccl_warmup`` (GPU/NCCL) deliberately routes through
      ``jax.jit(jnp.sum)`` on a sharded array, because ``lax.psum`` is not
      callable from a top-level jit, and its purpose is to force
      ``ncclCommInitRank`` topology discovery, which has no thread constraint.

    A merged body would have to satisfy both, and the CPU constraint bounds
    program size in a way the GPU one does not need.

    Both are no-ops off their platform, at P=1, and on an already-warmed mesh,
    so this is safe to call unconditionally.  It IS a collective: call it
    synchronously on every rank.
    """
    from common import timing

    mesh = resolve_mesh(mesh, axis_names=axis_names)
    if process_count() > 1:
        with timing.section("collective_warmup"):
            warm_mesh_cliques(mesh, print_fn=print_fn)
            from runtime import nccl_warmup
            nccl_warmup(mesh)
    return mesh


def shard_over_k(arr, mesh, *, axes=None):
    """Constrain ``arr`` to be split along its LEADING axis over the mesh.

    The k-major sharding constraint every ψ consumer applies:  ``arr`` is
    ``(nk, …)``, the k axis rides the flattened mesh axes and every other axis
    is replicated.  ``P(('x','y'), …)`` flattens row-major, so the mesh's
    factorisation changes only how a 2-D spec would split — not which device
    holds which k.

    Exists so a physics driver never has to name ``NamedSharding`` or
    ``PartitionSpec`` to say "one k per device" (request R2 from
    ``psp/_dist.py``).
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    ax = tuple(mesh.axis_names) if axes is None else tuple(axes)
    spec = P(ax, *((None,) * (int(arr.ndim) - 1)))
    return jax.lax.with_sharding_constraint(arr, NamedSharding(mesh, spec))


# ---------------------------------------------------------------------------
# The anti-collective: staging a host table onto a multi-process sharding
# ---------------------------------------------------------------------------
#
# ``jax.device_put(host_numpy, NamedSharding(multi_process_mesh, spec))``
# LOOKS like a pure local placement — every rank already holds the same
# host table, each rank owns one device, so nothing needs to move.  It is
# not.  ``jax/_src/dispatch.py::_device_put_sharding_impl`` takes this
# branch whenever the target sharding is not fully addressable AND the
# operand is a numpy array (or an *uncommitted* ``jax.Array``)::
#
#     if xla_bridge.process_count() == len(s. ... .process_indices):
#         multihost_utils.assert_equal(x, fail_message=...)
#
# and ``assert_equal`` is ``process_allgather(x, tiled=True)`` — a REAL
# all-gather that concatenates every process's copy and materialises
# ``P × x.nbytes`` on **every** rank, on device AND (via the closing
# ``np.asarray``) on the host.  It is a debug assertion, it is silent, it
# is P-LINEAR, and it is charged to whatever stage happened to call
# ``device_put``.
#
# MEASURED (wk_Y probe, MoS2 12x12, rank-0 optimized HLO — scorecard Y.3):
# the WFN loader's two big tables did exactly this inside the
# ``A_centroid_load`` stage:
#
#     jit(_identity_fn)  s32[P*nk, 36,36,135]  =  P*nk*n_rtot*4
#                        1.61 GB @P=16 | 6.45 GB @P=64 | 14.5 GB @P=144
#     jit(_identity_fn)  c128[P*nk, ngkmax]    =  P*nk*ngkmax*16
#                        0.32 GB @P=16 | 1.27 GB @P=64 |  2.85 GB @P=144
#
# i.e. 17.4 GB/rank of pure assertion traffic at the production mesh, and
# the reason the planner "under-predicted" A_centroid_load by ~2x at
# 606c/P=64 (scorecard Y.5 / anomaly 5) — nothing in the memory model
# knows about a debug all-gather.
#
# The cure is the idiom the codebase already uses in three other places
# (``WfnLoader._assemble_process_local``, ``kin_ion_io.replicate_to_mesh``,
# the slab-io process-local writers): declare each rank's own shard with
# ``jax.make_array_from_single_device_arrays``.  Zero collectives, zero
# transient, and identical semantics for the values this is used on.

class HostSpill(NamedTuple):
    """A ``jax.Array``'s LOCAL shards, moved to host RAM by
    :func:`spill_to_host`.  Opaque outside this module — hand it straight
    to :func:`restore_from_host`.  A caller juggling several of these
    beside real arrays (e.g. a ``{role: W_q}`` dict where every role but
    the one about to be used stays spilled) only ever needs
    ``isinstance(v, HostSpill)`` to tell the two apart.
    """
    shape: tuple[int, ...]
    sharding: Any
    shards: list          # [(device, numpy shard), ...], one per local shard

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(math.prod(int(s) for s in self.shape))

    def is_deleted(self) -> bool:
        return (not bool(self.shards)) or all(buf is None for _, buf in self.shards)

    def delete(self) -> None:
        release_host_spill(self)

    def release(self) -> None:
        """Clear host shard buffers held by this spill."""
        if isinstance(self.shards, list):
            self.shards.clear()


def _is_cpu_array(arr) -> bool:
    """Whether every local shard of ``arr`` already lives on the CPU platform."""
    shards = getattr(arr, "addressable_shards", None)
    return bool(shards) and all(
        getattr(s.device, "platform", "") == "cpu" for s in shards)


def _is_cpu_devices(devices) -> bool:
    """Whether every device in ``devices`` runs on the CPU platform."""
    devs = tuple(devices)
    return bool(devs) and all(getattr(d, "platform", "cpu") == "cpu" for d in devs)


#: Cap on a single host-to-device ``jax.device_put`` transfer inside streaming
#: QHostSpill restores.  Keeps PJRT's non-shrinking ``host_memory_allocator_``
#: pinned BFC pool bounded at ``<= 512 MiB`` per rank instead of extending to
#: ``16 GiB`` on large monolithic restores.
_H2D_CHUNK_BYTES = 512 * 1024 * 1024

#: Shared threshold above which 1-q streaming loops flush ``q - 1`` async D2H
#: before issuing ``q`` H2D so multi-GB D2H and H2D bursts never overlap inside
#: PJRT's non-shrinking pinned host BFC pool.
PINNED_BURST_FLUSH_BYTES = int(_H2D_CHUNK_BYTES)

#: Upper bound on total reusable host staging buffer memory cached in
#: :data:`_REUSABLE_STAGE_BUF` (plain ``np.ndarray`` host bytes, never device arrays).
_REUSABLE_STAGE_MAX_BYTES = 512 * 1024 * 1024
_REUSABLE_STAGE_BUF: dict[int, Any] = {}
_REUSABLE_STAGE_CHECKED_OUT: dict[int, int] = {}
_REUSABLE_STAGE_EPOCH = 0
_REUSABLE_STAGE_LOCK = threading.Lock()
_REUSABLE_STAGE_HOOK_REGISTERED = False

_LIBC_MADVISE: Any = None
_LIBC_MADVISE_INIT = False
_LIBC_MADVISE_LOCK = threading.Lock()
_MADV_HUGEPAGE = 14
_HUGEPAGE_MIN_BYTES = 64 * 1024 * 1024

_HOST_COPY_POOL_LOCK = threading.Lock()
_HOST_COPY_POOL: ThreadPoolExecutor | None = None
_HOST_COPY_POOL_WORKERS: int = 0

_DYNAMIC_SLICE_1Q_FN: Any = None
_DYNAMIC_SLICE_SUBTILE_CACHE: dict[tuple[int, int], Any] = {}
_DYNAMIC_SLICE_DIM_CACHE: dict[tuple[int, int], Any] = {}
_DYNAMIC_UPDATE_DIM_CACHE: dict[int, Any] = {}
_SINGLE_DEV_ZEROS_CACHE: dict[tuple, Any] = {}


def _pinned_burst_cap() -> int:
    """Effective pinned-pool burst ceiling respecting either threshold knob."""
    return max(1, min(int(_H2D_CHUNK_BYTES), int(PINNED_BURST_FLUSH_BYTES)))


def _double_buf_strip_cap(cap: int | None = None) -> int:
    """Per-strip ceiling for 2-strip double-buffered transfers (``2 * strip <= cap``)."""
    eff = _pinned_burst_cap() if cap is None else max(1, int(cap))
    return max(1, min(eff // 2, 256 * 1024 * 1024))


def prefetch_small_shards_to_host_async(arr) -> bool:
    """Kick off non-blocking PJRT D2H on ``arr`` only when local shards fit ``<= 512 MiB``.

    Single sanctioned owner for small-chunk async D2H prefetching (e.g.
    overlapping Tier-3 WFN band-chunk conjugation/D2H behind the next main-thread
    ``wfn.load``).  Refuses to issue unchunked ``copy_to_host_async()`` when the
    local shard bytes exceed :func:`_pinned_burst_cap` so PJRT's non-shrinking
    pinned host pool can never balloon.
    """
    shards = getattr(arr, "addressable_shards", None)
    if not shards:
        return False
    total_bytes = 0
    for sh in shards:
        data = getattr(sh, "data", None)
        if data is None:
            return False
        total_bytes += int(getattr(data, "nbytes", 0))
    if total_bytes <= 0 or total_bytes > _pinned_burst_cap():
        return False
    started = False
    for sh in shards:
        data = sh.data
        if hasattr(data, "copy_to_host_async"):
            data.copy_to_host_async()
            started = True
    return started


def _advise_hugepage(arr) -> bool:
    """Best-effort Linux ``madvise(MADV_HUGEPAGE)`` on a large host ``np.ndarray``.

    No-op on non-Linux platforms, when ``LORRAX_HOST_HUGEPAGE=0`` is set, or
    on buffers smaller than 64 MiB (ensuring buffers are strictly ``mmap``-backed);
    page-aligns the advised interior range so glibc's 16-byte mmap chunk header
    never triggers ``EINVAL``.  Never raises.
    """
    global _LIBC_MADVISE, _LIBC_MADVISE_INIT
    if sys.platform != "linux":
        return False
    if os.environ.get("LORRAX_HOST_HUGEPAGE", "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        if not arr.flags.c_contiguous:
            return False
        nbytes = int(arr.nbytes)
        if nbytes < _HUGEPAGE_MIN_BYTES:
            return False
        if not _LIBC_MADVISE_INIT:
            with _LIBC_MADVISE_LOCK:
                if not _LIBC_MADVISE_INIT:
                    import ctypes
                    try:
                        libc = ctypes.CDLL(None)
                        mfn = libc.madvise
                        mfn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                        mfn.restype = ctypes.c_int
                        _LIBC_MADVISE = mfn
                    except (OSError, AttributeError):
                        _LIBC_MADVISE = None
                    _LIBC_MADVISE_INIT = True
        fn = _LIBC_MADVISE
        if fn is None:
            return False
        import ctypes
        page = 4096
        try:
            page = int(os.sysconf("SC_PAGE_SIZE")) or 4096
        except (AttributeError, OSError, ValueError):
            page = 4096
        addr = int(arr.ctypes.data)
        start = (addr + page - 1) & ~(page - 1)
        end = (addr + nbytes) & ~(page - 1)
        if end <= start:
            return False
        rc = int(fn(
            ctypes.c_void_p(start), ctypes.c_size_t(end - start), ctypes.c_int(_MADV_HUGEPAGE),
        ))
        return rc == 0
    except (OSError, AttributeError, ValueError, TypeError):
        return False


def _shutdown_host_copy_pool() -> None:
    """Cleanly shut down the shared host-copy thread pool."""
    global _HOST_COPY_POOL, _HOST_COPY_POOL_WORKERS
    with _HOST_COPY_POOL_LOCK:
        pool = _HOST_COPY_POOL
        _HOST_COPY_POOL = None
        _HOST_COPY_POOL_WORKERS = 0
    if pool is not None:
        pool.shutdown(wait=True)


atexit.register(_shutdown_host_copy_pool)


def clear_collectives_staging_cache() -> None:
    """Release reusable host staging buffers and shut down the shared host-copy pool."""
    global _REUSABLE_STAGE_EPOCH
    with _REUSABLE_STAGE_LOCK:
        _REUSABLE_STAGE_EPOCH += 1
        _REUSABLE_STAGE_BUF.clear()
    _shutdown_host_copy_pool()


def _ensure_staging_cache_hook_registered() -> None:
    """Lazily register :func:`clear_collectives_staging_cache` with ``runtime`` if loaded."""
    global _REUSABLE_STAGE_HOOK_REGISTERED
    if _REUSABLE_STAGE_HOOK_REGISTERED:
        return
    rt = sys.modules.get("runtime")
    if rt is not None and hasattr(rt, "register_stage_cache_hook"):
        try:
            rt.register_stage_cache_hook(
                "common.collectives.clear_collectives_staging_cache",
                clear_collectives_staging_cache,
            )
            _REUSABLE_STAGE_HOOK_REGISTERED = True
        except Exception:  # noqa: BLE001
            pass


@contextlib.contextmanager
def _checkout_reusable_stage_buf(shape: tuple[int, ...], dtype, *, slot: int = 0):
    """Lease a writable C-contiguous host ``np.ndarray`` from the reusable staging cache.

    Pops ``slot`` under :data:`_REUSABLE_STAGE_LOCK` for exclusive ownership by the
    caller.  If another thread (or nested call) currently holds ``slot``, allocates
    an uncached fallback buffer so concurrent callers never alias the same backing
    memory.  Returns the backing buffer to :data:`_REUSABLE_STAGE_BUF` on exit only
    if :func:`clear_collectives_staging_cache` did not run while leased and total
    cached + leased bytes remain ``<= _REUSABLE_STAGE_MAX_BYTES`` (512 MiB).
    """
    import numpy as np

    _ensure_staging_cache_hook_registered()
    dt = np.dtype(dtype)
    shape_t = tuple(int(s) for s in shape)
    n_elem = 1
    for s in shape_t:
        n_elem *= s
    nbytes = int(n_elem) * int(dt.itemsize)
    if nbytes <= 0:
        yield np.empty(shape_t, dtype=dt, order="C")
        return
    if nbytes > _REUSABLE_STAGE_MAX_BYTES:
        arr = np.empty(shape_t, dtype=dt, order="C")
        _advise_hugepage(arr)
        yield arr
        return

    slot_i = int(slot)
    raw = None
    leased = False
    need_alloc_c128 = 0
    with _REUSABLE_STAGE_LOCK:
        epoch = _REUSABLE_STAGE_EPOCH
        if slot_i not in _REUSABLE_STAGE_CHECKED_OUT:
            cand = _REUSABLE_STAGE_BUF.pop(slot_i, None)
            if cand is not None and int(cand.nbytes) >= nbytes:
                raw = cand
                _REUSABLE_STAGE_CHECKED_OUT[slot_i] = int(raw.nbytes)
                leased = True
            else:
                n_c128 = (nbytes + 15) // 16
                alloc_bytes = int(n_c128) * 16
                idle_bytes = sum(int(b.nbytes) for b in _REUSABLE_STAGE_BUF.values())
                out_bytes = sum(_REUSABLE_STAGE_CHECKED_OUT.values())
                if idle_bytes + out_bytes + alloc_bytes > _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_BUF.clear()
                    idle_bytes = 0
                if out_bytes + alloc_bytes <= _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_CHECKED_OUT[slot_i] = alloc_bytes
                    leased = True
                    need_alloc_c128 = n_c128

    if not leased:
        arr = np.empty(shape_t, dtype=dt, order="C")
        _advise_hugepage(arr)
        yield arr
        return

    try:
        if raw is None:
            # Allocate as 16-byte aligned complex128 chunks viewed as uint8.
            aligned = np.empty((need_alloc_c128,), dtype=np.complex128)
            _advise_hugepage(aligned)
            raw = aligned.view(np.uint8)
        yield raw[:nbytes].view(dt).reshape(shape_t)
    finally:
        with _REUSABLE_STAGE_LOCK:
            _REUSABLE_STAGE_CHECKED_OUT.pop(slot_i, None)
            if raw is not None and _REUSABLE_STAGE_EPOCH == epoch:
                cached_bytes = sum(int(b.nbytes) for b in _REUSABLE_STAGE_BUF.values())
                out_bytes = sum(_REUSABLE_STAGE_CHECKED_OUT.values())
                if cached_bytes + out_bytes + int(raw.nbytes) <= _REUSABLE_STAGE_MAX_BYTES:
                    _REUSABLE_STAGE_BUF[slot_i] = raw



def _host_copy_workers(max_workers: int | None = None) -> int:
    """Thread count for parallel GIL-free NumPy host copies/scatters."""
    if max_workers is not None:
        return max(1, int(max_workers))
    n_cpu = os.cpu_count() or 1
    try:
        aff = len(os.sched_getaffinity(0))
        if aff > 0:
            n_cpu = min(n_cpu, aff)
    except (AttributeError, OSError):
        pass
    n_loc = 1
    if "jax" in sys.modules:
        try:
            import jax
            n_loc = max(1, int(jax.local_device_count()))
        except Exception:  # noqa: BLE001
            n_loc = 1
    return min(8, max(1, n_cpu // n_loc))


def _get_host_copy_pool(workers: int) -> ThreadPoolExecutor:
    """Return a shared thread pool with at least ``workers`` threads."""
    global _HOST_COPY_POOL, _HOST_COPY_POOL_WORKERS
    with _HOST_COPY_POOL_LOCK:
        if _HOST_COPY_POOL is None or _HOST_COPY_POOL_WORKERS < workers:
            old = _HOST_COPY_POOL
            _HOST_COPY_POOL = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="lorrax_hcopy",
            )
            _HOST_COPY_POOL_WORKERS = workers
            if old is not None:
                old.shutdown(wait=False)
        return _HOST_COPY_POOL


def _contiguous_col_runs(src_cols, dst_cols) -> list[tuple[int, int, int, int]]:
    """Decompose ``(src_cols, dst_cols)`` index pairs into maximal contiguous ``+1`` runs."""
    import numpy as np

    sc = np.asarray(src_cols, dtype=np.int64)
    dc = np.asarray(dst_cols, dtype=np.int64)
    n = int(sc.size)
    if n == 0:
        return []
    if n == 1:
        s0, d0 = int(sc[0]), int(dc[0])
        return [(s0, s0 + 1, d0, d0 + 1)]
    breaks = np.flatnonzero((np.diff(sc) != 1) | (np.diff(dc) != 1)) + 1
    edges = np.concatenate(([0], breaks, [n]))
    runs: list[tuple[int, int, int, int]] = []
    for i in range(edges.size - 1):
        a, b = int(edges[i]), int(edges[i + 1])
        s0 = int(sc[a])
        d0 = int(dc[a])
        ln = b - a
        runs.append((s0, s0 + ln, d0, d0 + ln))
    return runs


def _parallel_copy_2d(
    dst,
    src,
    *,
    conj: bool = False,
    src_cols=None,
    dst_cols=None,
    min_bytes: int = 16 * 1024 * 1024,
    max_workers: int | None = None,
) -> None:
    """Multi-threaded GIL-free NumPy copy / conjugate / 2D column scatter for large host arrays.

    Splits contiguous row blocks across up to 8 worker threads when payload bytes
    ``>= min_bytes``.  Supports:
    - Direct N-D contiguous or strided block copies (``src_cols=None, dst_cols=None``)
      with optional in-place conjugation (``conj=True``).
    - 2D column scatters ``dst[:, dst_cols] = src[:, src_cols]`` (decomposing into
      GIL-free slice runs whenever columns form contiguous orbit blocks, and
      cache-blocked row strips for fully scattered indices).
    """
    import numpy as np

    if dst.size == 0 or src.size == 0:
        return

    # 2D column-indexed scatter path: dst[:, dst_cols] = src[:, src_cols] (optionally conj)
    if src_cols is not None or dst_cols is not None:
        if dst.ndim != 2 or src.ndim != 2:
            raise ValueError(
                f"_parallel_copy_2d column scatter requires 2D arrays; got {dst.shape} and {src.shape}"
            )
        nrows = int(dst.shape[0])
        n_src_cols = int(src.shape[1])
        n_dst_cols = int(dst.shape[1])
        sc = np.arange(n_src_cols, dtype=np.int64) if src_cols is None else np.asarray(src_cols, dtype=np.int64).reshape(-1)
        dc = np.arange(n_dst_cols, dtype=np.int64) if dst_cols is None else np.asarray(dst_cols, dtype=np.int64).reshape(-1)
        if sc.size == 0 or dc.size == 0:
            return
        if sc.size != dc.size:
            raise ValueError(f"_parallel_copy_2d column count mismatch: {sc.size} != {dc.size}")
        if (sc < 0).any():
            if int(sc.min()) < -n_src_cols:
                raise IndexError(f"_parallel_copy_2d src_cols {int(sc.min())} out of bounds for {n_src_cols}")
            sc = np.where(sc < 0, sc + n_src_cols, sc)
        if (dc < 0).any():
            if int(dc.min()) < -n_dst_cols:
                raise IndexError(f"_parallel_copy_2d dst_cols {int(dc.min())} out of bounds for {n_dst_cols}")
            dc = np.where(dc < 0, dc + n_dst_cols, dc)
        if int(sc.max()) >= n_src_cols:
            raise IndexError(f"_parallel_copy_2d src_cols {int(sc.max())} out of bounds for {n_src_cols}")
        if int(dc.max()) >= n_dst_cols:
            raise IndexError(f"_parallel_copy_2d dst_cols {int(dc.max())} out of bounds for {n_dst_cols}")
        nbytes = nrows * int(sc.size) * int(dst.dtype.itemsize)
        runs = _contiguous_col_runs(sc, dc)
        use_runs = (len(runs) <= max(64, int(sc.size) // 4))
        src_is_contig = (
            (int(sc[-1]) - int(sc[0])) == (int(sc.size) - 1)
            and bool(np.all(np.diff(sc) == 1))
        ) if sc.size > 1 else True
        s_contig_slice = slice(int(sc[0]), int(sc[0]) + int(sc.size)) if src_is_contig else None

        def _scatter_rows(r0: int, r1: int) -> None:
            if use_runs:
                for s0, s1, d0, d1 in runs:
                    if conj:
                        np.conjugate(src[r0:r1, s0:s1], out=dst[r0:r1, d0:d1])
                    else:
                        np.copyto(dst[r0:r1, d0:d1], src[r0:r1, s0:s1])
            else:
                # Row-strip in L2-friendly blocks to avoid a full-height temp allocation.
                step_r = max(1, min(64, r1 - r0))
                for rb0 in range(r0, r1, step_r):
                    rb1 = min(r1, rb0 + step_r)
                    blk = src[rb0:rb1, s_contig_slice] if s_contig_slice is not None else src[rb0:rb1, sc]
                    if conj:
                        blk = np.conjugate(blk)
                    dst[rb0:rb1, dc] = blk

        workers = _host_copy_workers(max_workers)
        if workers <= 1 or nbytes < int(min_bytes) or nrows < 2:
            _scatter_rows(0, nrows)
            return
        n_tasks = min(workers, nrows)
        edges = np.linspace(0, nrows, n_tasks + 1, dtype=np.int64)
        pool = _get_host_copy_pool(n_tasks)
        futs = [
            pool.submit(_scatter_rows, int(edges[i]), int(edges[i + 1]))
            for i in range(n_tasks)
            if int(edges[i + 1]) > int(edges[i])
        ]
        try:
            for f in futs:
                f.result()
        except BaseException:
            concurrent.futures.wait(futs)
            raise
        return

    # Direct N-D copy / conjugate path (fall back to NumPy for broadcastable shapes)
    nbytes = max(int(dst.nbytes), int(src.nbytes))
    workers = _host_copy_workers(max_workers)
    if workers <= 1 or nbytes < int(min_bytes) or tuple(dst.shape) != tuple(src.shape):
        if conj:
            np.conjugate(src, out=dst)
        else:
            np.copyto(dst, src)
        return

    n0 = int(dst.shape[0])
    tasks: list[tuple[Any, Any]] = []
    if n0 >= workers:
        edges = np.linspace(0, n0, workers + 1, dtype=np.int64)
        for i in range(workers):
            r0, r1 = int(edges[i]), int(edges[i + 1])
            if r1 > r0:
                tasks.append((dst[r0:r1], src[r0:r1]))
    elif dst.ndim >= 2 and int(dst.shape[1]) >= 2:
        n1 = int(dst.shape[1])
        per_i = max(1, min(n1, (workers + n0 - 1) // max(1, n0)))
        edges1 = np.linspace(0, n1, per_i + 1, dtype=np.int64)
        for i0 in range(n0):
            for j in range(per_i):
                c0, c1 = int(edges1[j]), int(edges1[j + 1])
                if c1 > c0:
                    tasks.append((dst[i0, c0:c1], src[i0, c0:c1]))
    elif n0 >= 2:
        for i0 in range(n0):
            tasks.append((dst[i0:i0 + 1], src[i0:i0 + 1]))
    else:
        if conj:
            np.conjugate(src, out=dst)
        else:
            np.copyto(dst, src)
        return

    def _copy_chunk(d_view, s_view) -> None:
        if conj:
            np.conjugate(s_view, out=d_view)
        else:
            np.copyto(d_view, s_view)

    pool = _get_host_copy_pool(min(workers, len(tasks)))
    futs = [pool.submit(_copy_chunk, d_v, s_v) for d_v, s_v in tasks]
    try:
        for f in futs:
            f.result()
    except BaseException:
        concurrent.futures.wait(futs)
        raise


def _parallel_add_2d(
    dst,
    src,
    *,
    min_bytes: int = 32 * 1024 * 1024,
    max_workers: int | None = None,
) -> None:
    """Multi-threaded GIL-free in-place ``dst += src`` for large host arrays.

    Splits contiguous leading-axis row blocks across ``_get_host_copy_pool``
    threads when ``dst.nbytes >= min_bytes`` (default 32 MiB) and ``nrows >= 4``,
    falling back to direct ``dst += src`` otherwise.
    """
    import numpy as np

    if dst.size == 0 or src.size == 0:
        return
    if dst.shape != src.shape:
        raise ValueError(
            f"_parallel_add_2d shape mismatch: {dst.shape} != {src.shape}"
        )
    nbytes = int(dst.nbytes)
    workers = _host_copy_workers(max_workers)
    nrows = int(dst.shape[0]) if dst.ndim >= 1 else 0
    if workers <= 1 or nbytes < int(min_bytes) or nrows < 4:
        dst += src
        return

    n_tasks = min(workers, nrows)
    edges = np.linspace(0, nrows, n_tasks + 1, dtype=np.int64)
    tasks: list[tuple[Any, Any]] = []
    for i in range(n_tasks):
        r0, r1 = int(edges[i]), int(edges[i + 1])
        if r1 > r0:
            tasks.append((dst[r0:r1], src[r0:r1]))
    if len(tasks) <= 1:
        dst += src
        return

    def _add_chunk(d_view, s_view) -> None:
        np.add(d_view, s_view, out=d_view)

    pool = _get_host_copy_pool(min(workers, len(tasks)))
    futs = [pool.submit(_add_chunk, d_v, s_v) for d_v, s_v in tasks]
    try:
        for f in futs:
            f.result()
    except BaseException:
        concurrent.futures.wait(futs)
        raise


def _choose_strip_axis(
    local_shape: tuple[int, ...],
    itemsize: int,
    strip_cap: int,
    *,
    min_axis: int = 0,
) -> tuple[int, int] | None:
    """Select ``(split_axis, strip_len)`` keeping each strip ``<= strip_cap`` bytes.

    Prefers the leading eligible axis (keeps strips C-contiguous for zero-copy
    views), then the outermost non-trailing axis whose 1-slice fits
    ``strip_cap``, then the trailing axis, falling back to the widest axis with
    ``strip_len = 1`` if every single slice exceeds ``strip_cap``.
    """
    ndim = len(local_shape)
    if ndim == 0 or min_axis >= ndim:
        return None
    n_elem = 1
    for s in local_shape:
        n_elem *= int(s)
    total_bytes = n_elem * max(1, int(itemsize))
    if total_bytes <= 0:
        return None
    cap = max(1, int(strip_cap))

    # 1. Prefer outermost non-trailing axis whose 1-slice fits strip_cap.
    non_trailing_end = max(min_axis + 1, ndim - 1)
    for ax in range(min_axis, non_trailing_end):
        ax_len = int(local_shape[ax])
        if ax_len <= 1:
            continue
        slice_bytes = max(1, total_bytes // ax_len)
        if slice_bytes <= cap:
            strip_len = max(1, min(ax_len, cap // slice_bytes))
            if strip_len < ax_len:
                return ax, strip_len

    # 2. Check trailing axis if not already covered.
    if ndim - 1 >= non_trailing_end:
        ax = ndim - 1
        ax_len = int(local_shape[ax])
        if ax_len > 1:
            slice_bytes = max(1, total_bytes // ax_len)
            if slice_bytes <= cap:
                strip_len = max(1, min(ax_len, cap // slice_bytes))
                if strip_len < ax_len:
                    return ax, strip_len

    # 3. Fallback: split largest eligible axis into 1-element strips.
    best_ax = max(range(min_axis, ndim), key=lambda a: int(local_shape[a]))
    if int(local_shape[best_ax]) > 1:
        return best_ax, 1
    return None


def _strip_schedule(axis_len: int, strip_len: int) -> list[tuple[int, int, int]]:
    """Return ``[(src_start, keep_from, dst_start), ...]`` of fixed width ``strip_len``.

    When ``strip_len`` does not divide ``axis_len``, the final strip overlaps
    from ``axis_len - strip_len`` so every strip has identical static width
    ``strip_len`` (strictly 1 XLA compile per ``(axis, strip_len)`` even on
    prime axis extents).
    """
    n = int(axis_len)
    w = max(1, min(int(strip_len), n))
    sched: list[tuple[int, int, int]] = []
    pos = 0
    while pos < n:
        rem = n - pos
        if rem >= w:
            sched.append((pos, 0, pos))
            pos += w
        else:
            s0 = n - w
            sched.append((s0, w - rem, pos))
            break
    return sched


def _dynamic_slice_dim(arr, axis: int, start: int, length: int):
    """Slice ``arr`` along ``axis`` for ``length`` elements at ``start`` via one cached JIT."""
    import jax
    import numpy as np

    ax_i = int(axis)
    len_i = int(length)
    if not isinstance(arr, jax.Array):
        sl = [slice(None)] * int(arr.ndim)
        sl[ax_i] = slice(int(start), int(start) + len_i)
        return arr[tuple(sl)]
    key = (ax_i, len_i)
    fn = _DYNAMIC_SLICE_DIM_CACHE.get(key)
    if fn is None:
        @jax.jit
        def _slice_dim(a, idx):
            return jax.lax.dynamic_slice_in_dim(a, idx, len_i, axis=ax_i)
        fn = _DYNAMIC_SLICE_DIM_CACHE[key] = _slice_dim
    return fn(arr, np.int32(start))


def _get_single_dev_update_dim_fn(axis: int):
    """Cached donated single-device ``dynamic_update_slice_in_dim`` updater."""
    from functools import partial
    import jax

    ax_i = int(axis)
    fn = _DYNAMIC_UPDATE_DIM_CACHE.get(ax_i)
    if fn is None:
        @partial(jax.jit, donate_argnums=(0,))
        def _upd_dim(dst, strip, idx):
            return jax.lax.dynamic_update_slice_in_dim(dst, strip, idx, axis=ax_i)
        fn = _DYNAMIC_UPDATE_DIM_CACHE[ax_i] = _upd_dim
    return fn


def _alloc_single_dev_zeros(dev, shape: tuple[int, ...], dtype):
    """Allocate a single-device zero buffer on ``dev`` with zero H2D transfer."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import SingleDeviceSharding

    j_dt = jnp.dtype(dtype)
    sh_t = tuple(int(s) for s in shape)
    key = (id(dev), sh_t, str(j_dt))
    fn = _SINGLE_DEV_ZEROS_CACHE.get(key)
    if fn is None:
        sds = SingleDeviceSharding(dev)

        def _mk_zeros():
            return jnp.zeros(sh_t, dtype=j_dt)

        fn = jax.jit(_mk_zeros, out_shardings=sds)
        _SINGLE_DEV_ZEROS_CACHE[key] = fn
    return fn()


def _spill_shard_strip_chunked(
    data,
    *,
    strip_cap: int,
    min_axis: int = 0,
    dst=None,
):
    """D2H-copy one local shard in 2-strip double-buffered chunks ``<= strip_cap``.

    Peak pinned host memory stays strictly ``<= 2 * strip_cap <= PINNED_BURST_FLUSH_BYTES``.
    Writes into writable ``MADV_HUGEPAGE``-advised host memory (reusing ``dst`` if
    provided and writable/C-contiguous/matching).
    """
    import numpy as np

    local_shape = tuple(int(s) for s in data.shape)
    dt = np.dtype(data.dtype)
    if (dst is not None and isinstance(dst, np.ndarray)
            and dst.flags.writeable and dst.flags.c_contiguous
            and dst.shape == local_shape and dst.dtype == dt):
        host_arr = dst
    else:
        host_arr = np.empty(local_shape, dtype=dt, order="C")
        _advise_hugepage(host_arr)

    choice = _choose_strip_axis(local_shape, int(dt.itemsize), strip_cap, min_axis=min_axis)
    if choice is None:
        raw = np.asarray(data)
        _parallel_copy_2d(host_arr, raw)
        return host_arr

    split_axis, strip_len = choice
    ndim = len(local_shape)
    sched = _strip_schedule(local_shape[split_axis], strip_len)

    def _launch(s0: int):
        sub = _dynamic_slice_dim(data, split_axis, s0, strip_len)
        if hasattr(sub, "copy_to_host_async"):
            sub.copy_to_host_async()
        return sub

    sub_cur = None
    sub_nxt = None
    try:
        sub_cur = _launch(sched[0][0])
        for idx, (_s0, keep_from, dst_start) in enumerate(sched):
            if idx + 1 < len(sched):
                sub_nxt = _launch(sched[idx + 1][0])
            else:
                sub_nxt = None
            raw_strip = np.asarray(sub_cur)
            if keep_from > 0:
                src_sl = tuple(
                    slice(keep_from, strip_len) if ax == split_axis else slice(None)
                    for ax in range(ndim)
                )
                src_view = raw_strip[src_sl]
            else:
                src_view = raw_strip
            out_len = strip_len - keep_from
            dst_sl = tuple(
                slice(dst_start, dst_start + out_len) if ax == split_axis else slice(None)
                for ax in range(ndim)
            )
            _parallel_copy_2d(host_arr[dst_sl], src_view)
            del raw_strip, src_view
            if hasattr(sub_cur, "delete") and not sub_cur.is_deleted():
                sub_cur.delete()
            sub_cur = sub_nxt
            sub_nxt = None
    finally:
        for _sub in (sub_cur, sub_nxt):
            if _sub is not None and hasattr(_sub, "delete") and not _sub.is_deleted():
                _sub.delete()
    return host_arr


def _restore_shard_strip_chunked(dev, buf_np, *, strip_cap: int):
    """H2D-copy one host ``np.ndarray`` shard onto ``dev`` in 2-strip chunks ``<= strip_cap``."""
    import jax
    import numpy as np

    local_shape = tuple(int(s) for s in buf_np.shape)
    dt = np.dtype(buf_np.dtype)
    choice = _choose_strip_axis(local_shape, int(dt.itemsize), strip_cap, min_axis=0)
    if choice is None:
        arr_c = buf_np if buf_np.flags.c_contiguous else np.ascontiguousarray(buf_np)
        return jax.device_put(arr_c, dev)

    split_axis, strip_len = choice
    ndim = len(local_shape)
    sched = _strip_schedule(local_shape[split_axis], strip_len)
    dev_arr = _alloc_single_dev_zeros(dev, local_shape, dt)
    upd_fn = _get_single_dev_update_dim_fn(split_axis)

    prev_strip = None
    prev_stage_stack = None
    cur_stage_stack = None
    strip_dev = None
    try:
        for step, (s0, _keep_from, _dst_start) in enumerate(sched):
            sl = tuple(
                slice(s0, s0 + strip_len) if ax == split_axis else slice(None)
                for ax in range(ndim)
            )
            view = buf_np[sl]
            cur_stage_stack = contextlib.ExitStack()
            if view.flags.c_contiguous:
                stage = view
            else:
                stage = cur_stage_stack.enter_context(
                    _checkout_reusable_stage_buf(view.shape, dt, slot=(step & 1))
                )
                _parallel_copy_2d(stage, view)
            strip_dev = jax.device_put(stage, dev)
            idx_dev = jax.device_put(np.int32(s0), dev)
            if prev_strip is not None:
                jax.block_until_ready(dev_arr)
                if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                    prev_strip.delete()
                prev_strip = None
                if prev_stage_stack is not None:
                    prev_stage_stack.close()
                    prev_stage_stack = None
            dev_arr = upd_fn(dev_arr, strip_dev, idx_dev)
            prev_strip = strip_dev
            prev_stage_stack = cur_stage_stack
            strip_dev = None
            cur_stage_stack = None
        if prev_strip is not None:
            jax.block_until_ready(dev_arr)
            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                prev_strip.delete()
            prev_strip = None
        if prev_stage_stack is not None:
            prev_stage_stack.close()
            prev_stage_stack = None
    except BaseException:
        for _arr in (strip_dev, prev_strip, dev_arr):
            if _arr is not None and isinstance(_arr, jax.Array) and not _arr.is_deleted():
                _arr.delete()
        if cur_stage_stack is not None:
            cur_stage_stack.close()
        if prev_stage_stack is not None:
            prev_stage_stack.close()
        raise
    return dev_arr


def _dynamic_slice_1q(arr, q_idx: int):
    """Slice ``arr[q_idx:q_idx + 1]`` on device via one cached dynamic kernel."""
    import jax
    import numpy as np

    global _DYNAMIC_SLICE_1Q_FN
    if not isinstance(arr, jax.Array):
        return arr[int(q_idx):int(q_idx) + 1]
    if _DYNAMIC_SLICE_1Q_FN is None:
        @jax.jit
        def _slice_1q(a, idx):
            return jax.lax.dynamic_slice_in_dim(a, idx, 1, axis=0)
        _DYNAMIC_SLICE_1Q_FN = _slice_1q
    return _DYNAMIC_SLICE_1Q_FN(arr, np.int32(q_idx))


def _dynamic_slice_subtile_3d(arr, q_idx: int, r0: int, h: int, c0: int, w: int):
    """Slice ``arr[q_idx:q_idx+1, r0:r0+h, c0:c0+w]`` on device via cached dynamic kernel."""
    import jax
    import numpy as np

    if not isinstance(arr, jax.Array):
        return arr[int(q_idx):int(q_idx) + 1, int(r0):int(r0) + int(h), int(c0):int(c0) + int(w)]
    key = (int(h), int(w))
    fn = _DYNAMIC_SLICE_SUBTILE_CACHE.get(key)
    if fn is None:
        h_i, w_i = key

        @jax.jit
        def _slice_3d(a, qi, ri, ci):
            return jax.lax.dynamic_slice(a, (qi, ri, ci), (1, h_i, w_i))
        fn = _DYNAMIC_SLICE_SUBTILE_CACHE[key] = _slice_3d
    return fn(arr, np.int32(q_idx), np.int32(r0), np.int32(c0))


def _spec_axis_factor(mesh, spec, axis: int) -> int:
    """Number of mesh devices sharding ``axis`` under ``PartitionSpec`` ``spec``."""
    if spec is None or axis >= len(spec):
        return 1
    entry = spec[axis]
    if entry is None:
        return 1
    if isinstance(entry, tuple):
        prod = 1
        for name in entry:
            if name is not None:
                prod *= int(mesh.shape[name])
        return prod
    return int(mesh.shape[entry])


def spill_to_host(arr, *, delete: bool = True) -> "HostSpill":
    """Pull every LOCAL shard of ``arr`` to host RAM and DELETE ``arr``.

    The anti-collective's other direction (see :func:`device_put_process_local`
    above, and the module docstring): each process touches only shards it
    already owns (``arr.addressable_shards``), so nothing crosses a process
    boundary — restoring is the ``jax.make_array_from_single_device_arrays``
    idiom this module already uses in three other places, run on data that
    came from THIS process's own shards rather than a host table every
    process already agrees on.

    On accelerators (CUDA/ROCm), when any local shard exceeds
    :data:`PINNED_BURST_FLUSH_BYTES` (512 MiB), the shard is transparently
    strip-chunked in 2-strip double-buffered D2H transfers ``<= 256 MiB``
    (``2 * 256 MiB <= 512 MiB``) into a preallocated writable
    ``MADV_HUGEPAGE`` host array so PJRT's non-shrinking pinned host BFC pool
    never OOMs on multi-GB tensors.  When ``delete=True`` (default), ``arr`` is
    explicitly ``.delete()``-d before return.  On the CPU backend, host RAM
    *is* device RAM, so CPU shards are wrapped as a zero-copy pass-through
    without deleting the underlying buffer.  Round-trips bit-exactly.
    """
    import jax
    import numpy as np

    if _is_cpu_array(arr):
        shards = [(shard.device, shard.data) for shard in arr.addressable_shards]
        return HostSpill(shape=tuple(int(s) for s in arr.shape),
                         sharding=arr.sharding, shards=shards)

    cap = _pinned_burst_cap()
    strip_cap = _double_buf_strip_cap(cap)
    shards = []
    for shard in arr.addressable_shards:
        data = shard.data
        if int(data.nbytes) > cap:
            host_arr = _spill_shard_strip_chunked(data, strip_cap=strip_cap, min_axis=0)
        else:
            host_arr = np.asarray(jax.device_get(data))
        shards.append((shard.device, host_arr))
    spill = HostSpill(shape=tuple(int(s) for s in arr.shape),
                      sharding=arr.sharding, shards=shards)
    if delete and hasattr(arr, "delete") and not arr.is_deleted():
        arr.delete()
    return spill


def restore_from_host(spill: "HostSpill", *, consume: bool = False):
    """Reconstruct the ``jax.Array`` :func:`spill_to_host` took apart.

    Zero collectives, mirroring ``spill_to_host``: each process re-places
    only the shards it contributed, on the same devices, via the same
    ``jax.make_array_from_single_device_arrays`` idiom
    :func:`device_put_process_local` uses above.  CPU zero-copy spills
    reassemble directly without duplicating RAM.  When a host NumPy shard
    exceeds :data:`PINNED_BURST_FLUSH_BYTES` (512 MiB), it is transparently
    streamed onto device in 2-strip double-buffered ``<= 256 MiB`` chunks so
    PJRT's pinned host BFC pool never spikes past 512 MiB.  Pass
    ``consume=True`` for one-shot restores so the host shards are released
    immediately.
    """
    import jax
    import numpy as np

    cap = _pinned_burst_cap()
    strip_cap = _double_buf_strip_cap(cap)
    arrays = []
    try:
        for idx, (device, buf) in enumerate(spill.shards):
            if isinstance(buf, jax.Array):
                arrays.append(buf if consume else buf.copy())
                continue
            buf_np = np.asarray(buf)
            if int(buf_np.nbytes) > cap:
                dev_arr = _restore_shard_strip_chunked(device, buf_np, strip_cap=strip_cap)
            else:
                arr_c = buf_np if buf_np.flags.c_contiguous else np.ascontiguousarray(buf_np)
                dev_arr = jax.device_put(arr_c, device)
            arrays.append(dev_arr)
            if consume and isinstance(spill.shards, list):
                jax.block_until_ready(dev_arr)
                spill.shards[idx] = (device, None)
    except BaseException:
        for a in arrays:
            if isinstance(a, jax.Array) and not a.is_deleted():
                # Only delete freshly created device arrays, not borrowed CPU pass-throughs.
                if not any(a is orig_buf for _, orig_buf in spill.shards):
                    a.delete()
        raise
    if consume and isinstance(spill.shards, list):
        spill.shards.clear()
    return jax.make_array_from_single_device_arrays(
        spill.shape, spill.sharding, arrays)


def _assert_leading_q_unsharded(sharding) -> None:
    """Guard that axis 0 is unsharded so per-q host staging is purely local."""
    spec = getattr(sharding, "spec", None)
    if spec is not None and len(spec) > 0 and spec[0] is not None:
        raise ValueError(
            f"QHostSpill requires an unsharded leading q axis (spec[0] is None), "
            f"got PartitionSpec {spec!r}")


_ENV_DISK_Q_SPILL = "LORRAX_DISK_Q_SPILL"
_ENV_TIER_PIN = "LORRAX_TIER_PIN"


def __getattr__(name: str):
    if name == "QDiskSpill":
        from file_io.slab_io import QDiskSpill
        return QDiskSpill
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def disk_q_spill_policy(*, print_fn=print) -> str:
    """Resolve ``LORRAX_DISK_Q_SPILL`` tri-state override: ``'auto'``, ``'on'``, or ``'off'``."""
    from runtime.env_flags import ANNOUNCED as _ENV_ANNOUNCED, ENV_FALSE, ENV_TRUE

    raw = os.environ.get(_ENV_DISK_Q_SPILL)
    if raw is None or not raw.strip():
        return "auto"
    tok = raw.strip().lower()
    if tok == "auto":
        return "auto"
    if tok in ENV_TRUE:
        return "on"
    if tok in ENV_FALSE:
        return "off"
    key = (_ENV_DISK_Q_SPILL, raw)
    if key not in _ENV_ANNOUNCED:
        _ENV_ANNOUNCED.add(key)
        print_fn(
            f"  *** LORRAX SANITY: {_ENV_DISK_Q_SPILL}={raw!r} is not recognised.  "
            f"Accepted: auto, {'/'.join(ENV_TRUE)} (on), {'/'.join(ENV_FALSE)} (off).  "
            "Treating it as 'auto'. ***"
        )
    return "auto"


def tier_pin_policy(*, print_fn=print) -> str:
    """Resolve ``LORRAX_TIER_PIN`` override: ``'auto'``, ``'gpu'``, or ``'host'``."""
    from runtime.env_flags import ANNOUNCED as _ENV_ANNOUNCED

    raw = os.environ.get(_ENV_TIER_PIN)
    if raw is None or not raw.strip():
        return "auto"
    tok = raw.strip().lower()
    if tok in ("auto", "gpu", "host"):
        return tok
    key = (_ENV_TIER_PIN, raw)
    if key not in _ENV_ANNOUNCED:
        _ENV_ANNOUNCED.add(key)
        print_fn(
            f"  *** LORRAX SANITY: {_ENV_TIER_PIN}={raw!r} is not recognised.  "
            "Accepted: auto, gpu, host.  Treating it as 'auto'. ***"
        )
    return "auto"


def should_use_disk_q_spill(
    *,
    qm_bytes: float,
    host_budget_bytes: float | None,
    live_host_bytes: float = 0.0,
    is_cpu: bool = False,
    force: bool | None = None,
) -> bool:
    """Strict 3-tier decision for activating single-file rank-local :class:`QDiskSpill`.

    - Explicit ``force=True/False`` wins (for tests).
    - ``LORRAX_DISK_Q_SPILL=1`` forces activation on any eligible spill.
    - ``LORRAX_DISK_Q_SPILL=0`` disables activation.
    - ``LORRAX_TIER_PIN=gpu`` or ``host`` disables automatic disk spill (Tier 1 / Tier 2 pin).
    - In ``auto`` mode, activates ONLY on non-CPU accelerators when holding ``qm_bytes``
      alongside ``live_host_bytes`` would exceed ``host_budget_bytes`` so Tier-1 GPU-resident
      and Tier-2 Host-resident runs pay ZERO disk I/O.
    """
    if force is True:
        return True
    if force is False:
        return False
    pol = disk_q_spill_policy()
    if pol == "on":
        return True
    if pol == "off":
        return False
    if is_cpu:
        return False
    tpin = tier_pin_policy()
    if tpin in ("gpu", "host"):
        return False
    if host_budget_bytes is None or float(qm_bytes) <= 0.0:
        return False
    return bool(float(live_host_bytes) + float(qm_bytes) > float(host_budget_bytes))


def is_disk_spill(obj) -> bool:
    """Return whether ``obj`` is a rank-local :class:`QDiskSpill`."""
    return bool(getattr(obj, "is_disk_spill", False))


def is_q_spill(obj) -> bool:
    """Return whether ``obj`` is a per-q :class:`QSpillBase` (:class:`QHostSpill`, :class:`QDiskSpill`, or :class:`QDiskSpillRowView`)."""
    return isinstance(obj, QSpillBase) or is_disk_spill(obj)


def allocate_q_disk_spill(
    shape: tuple[int, ...],
    dtype,
    sharding,
    *,
    scratch_dir: str | None = None,
    tag: str = "qspill",
    max_stage_bytes: int | None = None,
    unlink_on_open: bool = True,
):
    """Allocate a single reusable rank-local :class:`QDiskSpill` scratch container."""
    from file_io.slab_io import QDiskSpill

    _assert_leading_q_unsharded(sharding)
    kw: dict[str, Any] = dict(
        scratch_dir=scratch_dir, tag=tag, unlink_on_open=bool(unlink_on_open),
    )
    if max_stage_bytes is not None:
        kw["max_stage_bytes"] = int(max_stage_bytes)
    return QDiskSpill(shape, dtype, sharding, **kw)


def spill_to_q_disk(
    arr,
    *,
    delete: bool = True,
    scratch_dir: str | None = None,
    tag: str = "qspill",
    max_stage_bytes: int | None = None,
    unlink_on_open: bool = True,
):
    """Stream a leading-q sharded ``jax.Array`` into a rank-local :class:`QDiskSpill`."""
    import numpy as np

    _assert_leading_q_unsharded(arr.sharding)
    spill = allocate_q_disk_spill(
        tuple(int(s) for s in arr.shape),
        np.dtype(arr.dtype),
        arr.sharding,
        scratch_dir=scratch_dir,
        tag=tag,
        max_stage_bytes=max_stage_bytes,
        unlink_on_open=unlink_on_open,
    )
    try:
        write_q_host_slice(spill, 0, arr, delete=delete)
    except BaseException:
        spill.close(suppress_error=True, agree=False)
        raise
    return spill


class QSpillBase(abc.ABC):
    """Abstract base for per-q spill containers (:class:`QHostSpill`, :class:`QDiskSpill`, :class:`QDiskSpillRowView`).

    Unifies the per-q spill read/lifecycle surface without making
    ``QDiskSpill`` subclass ``QHostSpill`` (which would route disk-backed
    containers into RAM-only ``.q_shards`` fast paths).
    """

    shape: tuple[int, ...]
    dtype: Any
    sharding: Any

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(math.prod(int(s) for s in self.shape))

    @property
    def n_q(self) -> int:
        return int(self.shape[0]) if self.shape else 0

    @property
    def q_shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.shape[1:])

    @abc.abstractmethod
    def is_deleted(self) -> bool:
        """Return whether all slots are released or the backing store is closed."""

    @abc.abstractmethod
    def delete(self) -> None:
        """Release the spill container (idempotent)."""

    @classmethod
    def __subclasshook__(cls, subclass: type) -> Any:
        if cls is QSpillBase and bool(getattr(subclass, "is_disk_spill", False)):
            return True
        return NotImplemented


@dataclass
class QHostSpill(QSpillBase):
    """Per-q host-staged shards of a leading-q unsharded array (e.g. ``P(None, 'x', 'y')``).

    Each entry ``q_shards[q]`` is either ``None`` (unallocated or already
    released via :func:`release_q_slice`) or a ``dict[Device, np.ndarray]``
    mapping each local device to its independent C-contiguous ``(1, *tail)``
    NumPy array for index ``q``.  On accelerators, buffers may be read-only
    views over PJRT's owned host literal; callers that mutate in place must
    check ``buf.flags.writeable`` and copy first.  Every operation is purely
    process-local (zero collectives) and supports progressive per-q allocation
    and release so host RAM stays bounded during 1-q streaming pipelines.
    """
    shape: tuple[int, ...]
    dtype: Any
    sharding: Any
    q_shards: list[dict[Any, Any] | None]

    def is_deleted(self) -> bool:
        return (not self.q_shards) or all(slot is None for slot in self.q_shards)

    def delete(self) -> None:
        release_host_spill(self)


class QDiskSpillRowView(QSpillBase):
    """Zero-copy read-only logical row-subset view over a :class:`QDiskSpill`.

    Delegates the full ``QDiskSpill`` read contract (including ``closed``,
    ``nbytes_host``, ``nbytes_disk``, ``slot_valid``, ``path``, ``_agree_path``,
    ``_scratch_dir``, ``dev_stride_bytes``, ``slot_stride_bytes``,
    ``read_diag_sum``, and context-manager protocol) to its backing store
    without taking ownership of the underlying scratch file descriptor.
    """

    is_disk_spill: bool = True

    def __init__(self, backing, rows: list[int] | tuple[int, ...]) -> None:
        import numpy as np

        self._backing = backing
        self._rows = tuple(int(r) for r in rows)
        n_backing = int(backing.shape[0]) if getattr(backing, "shape", ()) else 0
        for r in self._rows:
            if r < 0 or r >= n_backing:
                raise IndexError(
                    f"QDiskSpillRowView row index {r} out of bounds for backing n_q={n_backing}"
                )
        self.shape = (len(self._rows), *tuple(int(s) for s in backing.shape[1:]))
        self.dtype = np.dtype(backing.dtype)
        self.sharding = backing.sharding
        self.local_devices = backing.local_devices
        self.local_shape = backing.local_shape
        self.dev_slot_bytes = backing.dev_slot_bytes
        self.dev_stride_bytes = getattr(backing, "dev_stride_bytes", backing.dev_slot_bytes)
        self.slot_stride_bytes = getattr(
            backing,
            "slot_stride_bytes",
            int(self.dev_stride_bytes) * max(1, len(self.local_devices)),
        )
        self.max_stage_bytes = backing.max_stage_bytes

    @property
    def closed(self) -> bool:
        return bool(getattr(self._backing, "closed", False))

    @property
    def nbytes_host(self) -> int:
        return int(getattr(self._backing, "nbytes_host", 0))

    @property
    def nbytes_disk(self) -> int:
        return int(getattr(self._backing, "nbytes_disk", 0))

    @property
    def path(self):
        return getattr(self._backing, "path", None)

    @property
    def _agree_path(self):
        return getattr(self._backing, "_agree_path", None)

    @property
    def _scratch_dir(self):
        return getattr(self._backing, "_scratch_dir", None)

    def _map_q(self, q_idx: int) -> int:
        q_i = int(q_idx)
        if q_i < 0 or q_i >= len(self._rows):
            raise IndexError(
                f"QDiskSpillRowView q={q_i} out of bounds for n_q={len(self._rows)}"
            )
        return self._rows[q_i]

    def slot_valid(self, q_idx: int) -> bool:
        mapped = self._map_q(q_idx)
        fn = getattr(self._backing, "slot_valid", None)
        if callable(fn):
            return bool(fn(mapped))
        slots = getattr(self._backing, "_slot_valid", None)
        if slots is not None:
            return bool(slots[mapped])
        return not self.is_deleted()

    def is_deleted(self) -> bool:
        if bool(getattr(self._backing, "closed", False)) or not self._rows:
            return True
        slots = getattr(self._backing, "_slot_valid", None)
        if slots is not None:
            return not any(bool(slots[r]) for r in self._rows)
        fn = getattr(self._backing, "is_deleted", None)
        return bool(fn()) if callable(fn) else False

    def _refuse_write(self, op: str) -> None:
        raise TypeError(
            f"QDiskSpillRowView is a read-only view; {op}() is not permitted"
        )

    def put_async(self, *args, **kwargs) -> None:
        self._refuse_write("put_async")

    def put_strip_async(self, *args, **kwargs) -> None:
        self._refuse_write("put_strip_async")

    def put_subtile_async(self, *args, **kwargs) -> None:
        self._refuse_write("put_subtile_async")

    def put_cols_async(self, *args, **kwargs) -> None:
        self._refuse_write("put_cols_async")

    def add_diag_elements(self, *args, **kwargs) -> None:
        self._refuse_write("add_diag_elements")

    def reset_for_reuse(self, *args, **kwargs) -> None:
        self._refuse_write("reset_for_reuse")

    def get_slot_host(self, q_idx: int, *, agree: bool = True):
        return self._backing.get_slot_host(self._map_q(q_idx), agree=agree)

    def prefetch(self, q_idx: int) -> None:
        self._backing.prefetch(self._map_q(q_idx))

    def submit_read_strip(self, q_idx: int, byte_off: int, shape: tuple[int, ...]):
        return self._backing.submit_read_strip(self._map_q(q_idx), byte_off, shape)

    def finish_read_strip(self, tok, *, agree: bool = False, raise_err: bool = True):
        return self._backing.finish_read_strip(tok, agree=agree, raise_err=raise_err)

    def read_diag_sum(
        self,
        q_idx: int,
        dev,
        r_idx,
        c_idx,
        *,
        agree: bool = False,
    ) -> float:
        return float(
            self._backing.read_diag_sum(
                self._map_q(q_idx), dev, r_idx, c_idx, agree=agree,
            )
        )

    def check_errors(self, *, agree: bool = True, stage: str = "q_disk_spill") -> None:
        self._backing.check_errors(agree=agree, stage=stage)

    def flush(self, *, agree: bool = False) -> None:
        self._backing.flush(agree=agree)

    def release_slot(self, q_idx: int) -> None:
        del q_idx  # Read-only view does not own backing slots.

    def close(self, *, suppress_error: bool = False, agree: bool = False) -> None:
        del suppress_error, agree  # Read-only view does not own backing scratch file.

    def delete(self) -> None:
        return None

    def release(self) -> None:
        return None

    def __enter__(self) -> "QDiskSpillRowView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        return None


def view_q_spill_rows(qspill, row_indices):
    """Zero-copy row-subset view of a ``QHostSpill``, ``QDiskSpill``, ``QDiskSpillRowView``, or ``HostSpill`` along axis 0."""
    import numpy as np

    rows = [int(r) for r in np.asarray(row_indices).reshape(-1)]
    if isinstance(qspill, (QHostSpill, QDiskSpillRowView, HostSpill)) or is_disk_spill(qspill):
        n_q_avail = int(qspill.shape[0]) if getattr(qspill, "shape", ()) else 0
        for r in rows:
            if r < 0 or r >= n_q_avail:
                raise IndexError(
                    f"view_q_spill_rows: row index {r} out of bounds for n_q={n_q_avail}"
                )
    if isinstance(qspill, QHostSpill):
        return QHostSpill(
            shape=(len(rows), *qspill.shape[1:]),
            dtype=qspill.dtype,
            sharding=qspill.sharding,
            q_shards=[
                None if qspill.q_shards[r] is None else dict(qspill.q_shards[r])
                for r in rows
            ],
        )
    if isinstance(qspill, QDiskSpillRowView):
        return QDiskSpillRowView(qspill._backing, [qspill._rows[r] for r in rows])
    if is_disk_spill(qspill):
        return QDiskSpillRowView(qspill, rows)
    if isinstance(qspill, HostSpill):
        if not qspill.shards:
            raise RuntimeError("view_q_spill_rows: HostSpill has no shards (already released)")
        dt = np.dtype(qspill.shards[0][1].dtype)
        q_shards = [
            {dev: buf[r : r + 1] for dev, buf in qspill.shards}
            for r in rows
        ]
        return QHostSpill(
            shape=(len(rows), *tuple(int(s) for s in qspill.shape[1:])),
            dtype=dt,
            sharding=qspill.sharding,
            q_shards=q_shards,
        )
    raise TypeError(
        f"view_q_spill_rows expects QHostSpill, QDiskSpill, QDiskSpillRowView, or HostSpill; "
        f"got {type(qspill).__name__}"
    )


def _store_writable_q_shard(spill: QHostSpill, q_idx: int, dev, buf, *, is_cpu: bool) -> None:
    """Materialize one ``(1, *tail)`` shard into a writable C-contiguous slot of ``spill``.

    Reuses any preallocated writable buffer already present in
    ``spill.q_shards[q_idx][dev]`` (zero allocation / zero page faults);
    otherwise allocates a writable ``MADV_HUGEPAGE``-advised host array so
    callers never inherit read-only PJRT host views.
    """
    import numpy as np

    slot = spill.q_shards[q_idx]
    if slot is None:
        slot = spill.q_shards[q_idx] = {}
    src_np = np.asarray(buf)
    existing = slot.get(dev)
    if (existing is not None and isinstance(existing, np.ndarray)
            and existing.flags.writeable and existing.flags.c_contiguous
            and existing.shape == src_np.shape and existing.dtype == src_np.dtype):
        _parallel_copy_2d(existing, src_np)
        return
    if (not is_cpu) and src_np.flags.writeable and src_np.flags.c_contiguous:
        slot[dev] = src_np
        return
    dst = np.empty(src_np.shape, dtype=src_np.dtype, order="C")
    _advise_hugepage(dst)
    _parallel_copy_2d(dst, src_np)
    slot[dev] = dst


def _validate_q_host_write(spill: QHostSpill, q0: int, arr) -> tuple[int, int]:
    """Validate ``(spill, q0, arr)`` for a ``write_q_host_slice`` / async submit."""
    import numpy as np

    w = int(arr.shape[0])
    q0_i = int(q0)
    if q0_i < 0 or q0_i + w > spill.shape[0]:
        raise IndexError(
            f"write_q_host_slice [{q0_i}:{q0_i + w}) out of bounds for nq={spill.shape[0]}")
    if tuple(int(s) for s in arr.shape[1:]) != spill.shape[1:]:
        raise ValueError(
            f"write_q_host_slice tail shape {tuple(arr.shape[1:])} != {spill.shape[1:]}")
    if np.dtype(arr.dtype) != np.dtype(spill.dtype):
        raise ValueError(
            f"write_q_host_slice dtype {np.dtype(arr.dtype)} != {np.dtype(spill.dtype)}")
    if arr.sharding != spill.sharding:
        raise ValueError(
            f"write_q_host_slice sharding {arr.sharding!r} != {spill.sharding!r}")
    return q0_i, w


def allocate_q_host_spill(
    shape: tuple[int, ...], dtype, sharding, *, preallocate: bool = False,
) -> QHostSpill:
    """Allocate a per-q host container (slots lazy by default; writable ``np.empty`` when ``preallocate=True``)."""
    import numpy as np

    _assert_leading_q_unsharded(sharding)
    shape_t = tuple(int(s) for s in shape)
    if len(shape_t) < 1:
        raise ValueError(f"QHostSpill requires rank >= 1, got shape {shape_t!r}")
    dt = np.dtype(dtype)
    q_shards: list[dict[Any, Any] | None] = [None] * shape_t[0]
    if preallocate:
        if hasattr(sharding, "shard_shape"):
            local_shape = tuple(int(s) for s in sharding.shard_shape(shape_t))
        else:
            mesh = getattr(sharding, "mesh", None)
            spec = getattr(sharding, "spec", None)
            local_shape = tuple(
                shape_t[ax] // (_spec_axis_factor(mesh, spec, ax) if mesh is not None else 1)
                for ax in range(len(shape_t))
            )
        local_devices = list(getattr(sharding, "addressable_devices", ()))
        if local_devices:
            buf_shape = (1, *local_shape[1:])
            for q in range(shape_t[0]):
                slot = {}
                for dev in local_devices:
                    buf = np.empty(buf_shape, dtype=dt, order="C")
                    _advise_hugepage(buf)
                    slot[dev] = buf
                q_shards[q] = slot
    return QHostSpill(
        shape=shape_t,
        dtype=dt,
        sharding=sharding,
        q_shards=q_shards,
    )


def spill_to_q_host(arr, *, delete: bool = True) -> QHostSpill:
    """Pull each ``q`` row of ``arr`` into independent writable per-q host buffers.

    Slices 1 ``q`` at a time on each local shard so neither GPU HBM nor host
    RAM spikes by ``2 * QM`` during the spill, enforces ``<= PINNED_BURST_FLUSH_BYTES``
    strip chunking whenever any per-``q`` shard exceeds the pinned ceiling, and
    guarantees :func:`release_q_slice` truly returns each ``q``'s memory to
    the OS allocator.  Zero collectives.
    """
    import numpy as np

    _assert_leading_q_unsharded(arr.sharding)
    shape_t = tuple(int(s) for s in arr.shape)
    nq = shape_t[0]
    shards = arr.addressable_shards
    cap = _pinned_burst_cap()
    per_q_bytes = (int(shards[0].data.nbytes) // max(1, nq)) if shards else 0
    if shards and per_q_bytes > cap:
        spill = allocate_q_host_spill(
            shape_t, np.dtype(arr.dtype), arr.sharding, preallocate=False,
        )
        write_q_host_slice(spill, 0, arr, delete=delete)
        return spill

    spill = allocate_q_host_spill(
        shape_t, np.dtype(arr.dtype), arr.sharding, preallocate=False,
    )
    for q in range(nq):
        spill.q_shards[q] = {}
    is_cpu = _is_cpu_array(arr)
    if is_cpu:
        for shard in shards:
            dev = shard.device
            raw = np.asarray(shard.data)
            for q in range(nq):
                _store_writable_q_shard(spill, q, dev, raw[q:q + 1], is_cpu=True)
    elif nq == 1:
        for shard in shards:
            if hasattr(shard.data, "copy_to_host_async"):
                shard.data.copy_to_host_async()
        for shard in shards:
            _store_writable_q_shard(spill, 0, shard.device, shard.data, is_cpu=False)
    else:
        for q in range(nq):
            subs = []
            try:
                for shard in shards:
                    sub = _dynamic_slice_1q(shard.data, q)
                    if hasattr(sub, "copy_to_host_async"):
                        sub.copy_to_host_async()
                    subs.append((shard.device, sub))
                for dev, sub in subs:
                    _store_writable_q_shard(spill, q, dev, sub, is_cpu=False)
            finally:
                for _, sub in subs:
                    if hasattr(sub, "delete") and not sub.is_deleted():
                        sub.delete()
    if delete:
        arr.delete()
    return spill


def _stream_disk_nd_slot(
    spill,
    q_idx: int,
    subs: list[tuple[Any, Any]],
    *,
    strip_cap: int,
    is_cpu: bool,
) -> None:
    """Stream a non-3D slot into ``QDiskSpill`` strictly capped at ``<= min(strip_cap, 512 MiB)``."""
    import numpy as np
    from file_io.slab_io import detach_host_array

    dt = np.dtype(spill.dtype)
    itemsize = int(dt.itemsize)
    local_shape = tuple(int(s) for s in spill.local_shape)
    ndim = len(local_shape)
    eff_strip_cap = max(itemsize, min(int(strip_cap), 512 * 1024 * 1024))
    choice = _choose_strip_axis(local_shape, itemsize, eff_strip_cap, min_axis=1)
    if choice is not None:
        split_axis, strip_len = choice
    else:
        split_axis = next((d for d in range(1, ndim) if local_shape[d] > 1), ndim - 1)
        inner_b = max(itemsize, int(math.prod(local_shape[split_axis + 1:])) * itemsize)
        strip_len = max(1, min(local_shape[split_axis], eff_strip_cap // inner_b))

    inner_stride = int(math.prod(local_shape[split_axis + 1:])) * itemsize
    outer_dims = local_shape[1:split_axis]
    outer_prod = int(math.prod(outer_dims)) if outer_dims else 1
    axis_len = int(local_shape[split_axis])

    if outer_prod == 1:
        for pos in range(0, axis_len, strip_len):
            cnt = min(strip_len, axis_len - pos)
            byte_off = pos * inner_stride
            for dev, sub in subs:
                st_sub = _dynamic_slice_dim(sub, split_axis, pos, cnt)
                try:
                    st_np = detach_host_array(st_sub, dt, is_cpu=is_cpu)
                finally:
                    if hasattr(st_sub, "delete") and not st_sub.is_deleted():
                        st_sub.delete()
                spill.put_strip_async(q_idx, dev, byte_off, st_np)
        return

    outer_strides = [0] * len(outer_dims)
    acc = axis_len * inner_stride
    for k in range(len(outer_dims) - 1, -1, -1):
        outer_strides[k] = acc
        acc *= int(outer_dims[k])

    for outer_idx in itertools.product(*(range(d) for d in outer_dims)):
        outer_off = sum(int(outer_idx[k]) * outer_strides[k] for k in range(len(outer_dims)))
        for pos in range(0, axis_len, strip_len):
            cnt = min(strip_len, axis_len - pos)
            byte_off = outer_off + pos * inner_stride
            sl = (
                slice(0, 1),
                *(slice(ix, ix + 1) for ix in outer_idx),
                slice(pos, pos + cnt),
                *(slice(None) for _ in range(ndim - split_axis - 1)),
            )
            for dev, sub in subs:
                st_sub = sub[sl]
                try:
                    st_np = detach_host_array(st_sub, dt, is_cpu=is_cpu)
                finally:
                    if hasattr(st_sub, "delete") and not st_sub.is_deleted():
                        st_sub.delete()
                spill.put_strip_async(q_idx, dev, byte_off, st_np)


def write_q_host_slice(spill: QHostSpill, q0: int, arr, *, delete: bool = True) -> None:
    """Write ``arr`` of shape ``(w, *tail)`` into writable ``spill`` slots ``[q0:q0 + w]``."""
    import numpy as np
    from file_io.slab_io import detach_host_array

    q0_i, w = _validate_q_host_write(spill, q0, arr)
    is_cpu = _is_cpu_array(arr)
    shards = arr.addressable_shards
    cap = _pinned_burst_cap()
    per_q_bytes = (int(shards[0].data.nbytes) // max(1, w)) if shards else 0
    if is_disk_spill(spill):
        eff_cap = min(cap, int(spill.max_stage_bytes))
        n_loc = max(1, len(shards))
        if shards and (per_q_bytes * n_loc) > eff_cap:
            if len(spill.shape) == 3:
                mu_loc = int(shards[0].data.shape[1])
                nu_loc = int(shards[0].data.shape[2])
                write_q_host_subtile(
                    spill, arr, rs=0, rlo=0, rhi=mu_loc, cs=0, clo=0, chi=nu_loc,
                    q0=q0_i, delete=delete,
                )
                return
            strip_cap = max(
                int(np.dtype(spill.dtype).itemsize),
                _double_buf_strip_cap(eff_cap) // n_loc,
            )
            for i in range(w):
                q_idx = q0_i + i
                subs = []
                try:
                    for shard in shards:
                        sub = shard.data if w == 1 else _dynamic_slice_1q(shard.data, i)
                        subs.append((shard.device, sub))
                    _stream_disk_nd_slot(
                        spill, q_idx, subs, strip_cap=strip_cap, is_cpu=is_cpu,
                    )
                finally:
                    if w > 1:
                        for _, sub in subs:
                            if hasattr(sub, "delete") and not sub.is_deleted():
                                sub.delete()
            if delete and hasattr(arr, "delete") and not arr.is_deleted():
                arr.delete()
            return
        if is_cpu:
            raw_by_dev = {sh.device: np.asarray(sh.data) for sh in shards}
            for i in range(w):
                slot_map = {
                    dev: detach_host_array(raw[i:i + 1], spill.dtype, is_cpu=True)
                    for dev, raw in raw_by_dev.items()
                }
                spill.put_async(q0_i + i, slot_map)
        elif w == 1:
            for shard in shards:
                if hasattr(shard.data, "copy_to_host_async"):
                    shard.data.copy_to_host_async()
            slot_map = {
                sh.device: detach_host_array(sh.data, spill.dtype, is_cpu=False)
                for sh in shards
            }
            spill.put_async(q0_i, slot_map)
        else:
            for i in range(w):
                subs = []
                try:
                    for shard in shards:
                        sub = _dynamic_slice_1q(shard.data, i)
                        if hasattr(sub, "copy_to_host_async"):
                            sub.copy_to_host_async()
                        subs.append((shard.device, sub))
                    slot_map = {
                        dev: detach_host_array(sub, spill.dtype, is_cpu=False)
                        for dev, sub in subs
                    }
                    spill.put_async(q0_i + i, slot_map)
                finally:
                    for _, sub in subs:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()
        if delete and hasattr(arr, "delete") and not arr.is_deleted():
            arr.delete()
        return
    if shards and per_q_bytes > cap:
        if len(spill.shape) == 3:
            mu_loc = int(shards[0].data.shape[1])
            nu_loc = int(shards[0].data.shape[2])
            write_q_host_subtile(
                spill, arr, rs=0, rlo=0, rhi=mu_loc, cs=0, clo=0, chi=nu_loc,
                q0=q0_i, delete=delete,
            )
            return
        strip_cap = _double_buf_strip_cap(cap)
        for i in range(w):
            q_idx = q0_i + i
            slot = spill.q_shards[q_idx]
            if slot is None:
                slot = spill.q_shards[q_idx] = {}
            subs = []
            try:
                for shard in shards:
                    sub = shard.data if w == 1 else _dynamic_slice_1q(shard.data, i)
                    subs.append((shard.device, sub))
                for dev, sub in subs:
                    slot[dev] = _spill_shard_strip_chunked(
                        sub, strip_cap=strip_cap, min_axis=1, dst=slot.get(dev),
                    )
            finally:
                if w > 1:
                    for _, sub in subs:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()
        if delete and hasattr(arr, "delete") and not arr.is_deleted():
            arr.delete()
        return

    for i in range(w):
        if spill.q_shards[q0_i + i] is None:
            spill.q_shards[q0_i + i] = {}
    if is_cpu:
        for shard in shards:
            dev = shard.device
            raw = np.asarray(shard.data)
            for i in range(w):
                _store_writable_q_shard(spill, q0_i + i, dev, raw[i:i + 1], is_cpu=True)
    elif w == 1:
        for shard in shards:
            if hasattr(shard.data, "copy_to_host_async"):
                shard.data.copy_to_host_async()
        for shard in shards:
            _store_writable_q_shard(spill, q0_i, shard.device, shard.data, is_cpu=False)
    else:
        for i in range(w):
            subs = []
            try:
                for shard in shards:
                    sub = _dynamic_slice_1q(shard.data, i)
                    if hasattr(sub, "copy_to_host_async"):
                        sub.copy_to_host_async()
                    subs.append((shard.device, sub))
                for dev, sub in subs:
                    _store_writable_q_shard(spill, q0_i + i, dev, sub, is_cpu=False)
            finally:
                for _, sub in subs:
                    if hasattr(sub, "delete") and not sub.is_deleted():
                        sub.delete()
    if delete:
        arr.delete()


def _shutdown_async_qhost_exec_state(state: list) -> None:
    """GC finalizer for :class:`AsyncQHostWriter` holding ONLY ``[exec_ref]`` (never ``self``)."""
    ex = state[0]
    state[0] = None
    if ex is not None:
        try:
            ex.shutdown(wait=True)
        except (OSError, RuntimeError):
            pass


class AsyncQHostWriter:
    """Asynchronous pipelined D2H writer into :class:`QHostSpill` containers.

    Uses PJRT's per-shard ``copy_to_host_async()`` so GPU->host transfers of
    iteration ``q`` overlap with host->GPU transfers and compute of iteration
    ``q + 1`` while keeping PJRT's pinned ``host_memory_allocator_`` strictly
    bounded ``<= PINNED_BURST_FLUSH_BYTES`` (512 MiB).

    * When ``shard_bytes <= cap`` (and cumulative pending bytes stay ``<= cap``),
      enqueues per-shard ``copy_to_host_async()`` directly into ``_pending``.
    * When ``shard_bytes > cap`` with ``overlap=True`` (production 60k/86.9k
      faces), pipelines bounded ``<= 256 MiB`` (``<= cap // 2``) double-buffered
      D2H strips with pure-NumPy background host copies (ZERO JAX / MPI / HDF5
      on worker threads), frees the full source GPU array immediately, and parks
      only the final ``<= 256 MiB`` strip in ``_pending_strips`` for zero-bubble
      handoff to the next tensor or ``q + 1`` until :meth:`flush`.
    * On CPU or when ``overlap=False`` / ``w != 1``, falls back transparently to
      :func:`write_q_host_slice`.
    """

    d2h_done_on_submit: bool = False
    supports_strip_overlap: bool = True

    def __init__(self, *, disk_spills: Sequence[Any] | None = None) -> None:
        self._pending: list[tuple[Any, int, Any, list[tuple[Any, Any]], bool]] = []
        self._pending_strips: list[tuple[Any, int, int, tuple, list[tuple[Any, Any]]]] = []
        self._copy_futs: list[Any] = []
        self._copy_exec: ThreadPoolExecutor | None = None
        self._exec_state: list = [None]
        self._finalizer = weakref.finalize(self, _shutdown_async_qhost_exec_state, self._exec_state)
        self._disk_spills: list[Any] = []
        if disk_spills is not None:
            for sp in disk_spills:
                self.register_disk_spill(sp)

    def register_disk_spill(self, spill: Any) -> None:
        """Pre-register a :class:`QDiskSpill` so all ranks agree even on early failure before ``submit``."""
        if spill is not None and is_disk_spill(spill) and not any(s is spill for s in self._disk_spills):
            self._disk_spills.append(spill)

    @property
    def has_pending(self) -> bool:
        """True while any async D2H transfer or pure-NumPy host copy is still in flight."""
        return bool(self._pending or self._pending_strips or self._copy_futs)

    def _pending_per_dev_bytes(self) -> int:
        total = 0
        for _, _, _, pending_shards, _ in self._pending:
            if pending_shards:
                total += int(pending_shards[0][1].nbytes)
        for _, _, strip_bytes, _, _ in self._pending_strips:
            total += int(strip_bytes)
        return total

    def _enqueue_host_copy(self, copy_pairs: list[tuple[Any, Any]], *, async_copy: bool) -> None:
        """Copy already-detached host NumPy strips into writable destination slots (pure host)."""
        if not copy_pairs:
            return
        if not async_copy:
            for dst_view, src_view in copy_pairs:
                _parallel_copy_2d(dst_view, src_view)
            return
        if self._copy_exec is None:
            self._copy_exec = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lorrax-qhost-copy",
            )
            self._exec_state[0] = self._copy_exec
        # Bound live detached host staging strips to <= 2 (<= 512 MiB host staging).
        while len(self._copy_futs) >= 2:
            self._copy_futs.pop(0).result()

        def _do_copy(pairs: list[tuple[Any, Any]]) -> None:
            for dst_view, src_view in pairs:
                _parallel_copy_2d(dst_view, src_view)

        self._copy_futs.append(self._copy_exec.submit(_do_copy, copy_pairs))

    def _drain_copy_futs(self, *, suppress_err: bool = False) -> None:
        futs = self._copy_futs
        self._copy_futs = []
        first_err = None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = exc
        if first_err is not None and not suppress_err:
            raise first_err

    def _drain_strip_pkg(
        self,
        pkg: tuple[Any, int, int, tuple, list[tuple[Any, Any]]],
        *,
        async_copy: bool,
    ) -> None:
        """Materialize one bounded GPU strip on the main thread, free GPU strip, and copy to host/disk slot."""
        import numpy as np

        spill, q0_i, _sb, desc, subs = pkg
        if is_disk_spill(spill):
            from file_io.slab_io import detach_host_array

            disk_writes: list[tuple] = []
            try:
                kind = desc[0]
                if kind == "3d":
                    _, tr0, tr1, tc0, tc1 = desc
                    for dev, sub in subs:
                        raw_c = detach_host_array(
                            np.asarray(sub)[0], spill.dtype, is_cpu=_is_cpu_array(sub),
                        )
                        disk_writes.append(("box", dev, tr0, tc0, raw_c))
                else:
                    _, split_axis, keep_from, dst_start, strip_len, ndim = desc
                    src_sl = (
                        tuple(
                            slice(keep_from, strip_len) if ax == split_axis else slice(None)
                            for ax in range(ndim)
                        )
                        if keep_from > 0 else None
                    )
                    axis_stride_bytes = int(
                        math.prod(int(s) for s in spill.local_shape[split_axis + 1:])
                    ) * int(np.dtype(spill.dtype).itemsize)
                    for dev, sub in subs:
                        raw = np.asarray(sub)
                        src_view = raw[src_sl] if src_sl is not None else raw
                        raw_c = detach_host_array(
                            src_view, spill.dtype, is_cpu=_is_cpu_array(sub),
                        )
                        disk_writes.append(("strip", dev, int(dst_start) * axis_stride_bytes, raw_c))
            finally:
                for _, sub in subs:
                    if hasattr(sub, "delete") and not sub.is_deleted():
                        sub.delete()
            for item in disk_writes:
                if item[0] == "box":
                    _, dev, tr0, tc0, raw_c = item
                    spill.put_subtile_async(q0_i, dev, tr0, tc0, raw_c)
                else:
                    _, dev, byte_off, raw_c = item
                    spill.put_strip_async(q0_i, dev, byte_off, raw_c)
            return

        slot = spill.q_shards[q0_i]
        copy_pairs: list[tuple[Any, Any]] = []
        try:
            kind = desc[0]
            if kind == "3d":
                _, tr0, tr1, tc0, tc1 = desc
                for dev, sub in subs:
                    raw = np.asarray(sub)
                    copy_pairs.append((slot[dev][0, tr0:tr1, tc0:tc1], raw[0]))
            else:
                _, split_axis, keep_from, dst_start, strip_len, ndim = desc
                out_len = strip_len - keep_from
                dst_sl = tuple(
                    slice(dst_start, dst_start + out_len) if ax == split_axis else slice(None)
                    for ax in range(ndim)
                )
                src_sl = (
                    tuple(
                        slice(keep_from, strip_len) if ax == split_axis else slice(None)
                        for ax in range(ndim)
                    )
                    if keep_from > 0 else None
                )
                for dev, sub in subs:
                    raw = np.asarray(sub)
                    src_view = raw[src_sl] if src_sl is not None else raw
                    copy_pairs.append((slot[dev][dst_sl], src_view))
        finally:
            for _, sub in subs:
                if hasattr(sub, "delete") and not sub.is_deleted():
                    sub.delete()
        self._enqueue_host_copy(copy_pairs, async_copy=async_copy)

    def _flush_gpu_pending(self, *, async_strip_copy: bool = False) -> None:
        """Drain all pending GPU D2H entries (raw ``_pending`` + bounded ``_pending_strips``)."""
        if self._pending:
            from file_io.slab_io import detach_host_array
            items = self._pending
            self._pending = []
            for idx, (spill, q0_i, arr, pending_shards, delete) in enumerate(items):
                try:
                    if is_disk_spill(spill):
                        is_cpu_arr = _is_cpu_array(arr)
                        slot_map = {
                            dev: detach_host_array(buf, spill.dtype, is_cpu=is_cpu_arr)
                            for dev, buf in pending_shards
                        }
                        if delete and hasattr(arr, "delete") and not arr.is_deleted():
                            arr.delete()
                        spill.put_async(q0_i, slot_map)
                        continue
                    if spill.q_shards[q0_i] is None:
                        spill.q_shards[q0_i] = {}
                    for dev, buf in pending_shards:
                        _store_writable_q_shard(spill, q0_i, dev, buf, is_cpu=False)
                except BaseException:
                    if delete and hasattr(arr, "delete") and not arr.is_deleted():
                        arr.delete()
                    for _, _, rem_arr, _, rem_del in items[idx + 1:]:
                        if rem_del and hasattr(rem_arr, "delete") and not rem_arr.is_deleted():
                            rem_arr.delete()
                    raise
                if delete and hasattr(arr, "delete") and not arr.is_deleted():
                    arr.delete()
        if self._pending_strips:
            strips = self._pending_strips
            self._pending_strips = []
            for idx, pkg in enumerate(strips):
                try:
                    self._drain_strip_pkg(pkg, async_copy=async_strip_copy)
                except BaseException:
                    for rem_pkg in strips[idx + 1:]:
                        for _, sub in rem_pkg[4]:
                            if hasattr(sub, "delete") and not sub.is_deleted():
                                sub.delete()
                    raise

    def _ensure_writable_q_slot(self, spill: QHostSpill, q0_i: int, shards) -> None:
        """Ensure ``spill.q_shards[q0_i][dev]`` holds a writable C-contiguous buffer matching each shard."""
        import numpy as np

        dt = np.dtype(spill.dtype)
        slot = spill.q_shards[q0_i]
        if slot is None:
            slot = spill.q_shards[q0_i] = {}
        for sh in shards:
            dev = sh.device
            want_shape = tuple(int(s) for s in sh.data.shape)
            existing = slot.get(dev)
            if (
                existing is not None
                and isinstance(existing, np.ndarray)
                and existing.flags.writeable
                and existing.flags.c_contiguous
                and existing.shape == want_shape
                and existing.dtype == dt
            ):
                continue
            buf = np.empty(want_shape, dtype=dt, order="C")
            _advise_hugepage(buf)
            slot[dev] = buf

    def _submit_strip_chunked(
        self,
        spill: QHostSpill,
        q0_i: int,
        arr,
        shards,
        *,
        cap: int,
        delete: bool,
        overlap: bool,
    ) -> None:
        """Bounded ``<= 2 * strip_cap <= cap`` pipelined strip D2H + async pure-NumPy host copies."""
        import numpy as np

        strip_cap = _double_buf_strip_cap(cap)
        dt = np.dtype(spill.dtype)
        itemsize = int(dt.itemsize)
        local_shape = tuple(int(s) for s in shards[0].data.shape)
        ndim = len(local_shape)

        if ndim == 3:
            nr, nc = local_shape[1], local_shape[2]
            row_bytes = max(1, nc * itemsize)
            if row_bytes <= strip_cap:
                strip_rows = max(1, min(nr, strip_cap // row_bytes))
                strip_cols = nc
            else:
                strip_rows = 1
                strip_cols = max(1, min(nc, strip_cap // max(1, itemsize)))
            tasks_3d = [
                (
                    r_off,
                    min(strip_rows, nr - r_off),
                    c_off,
                    min(strip_cols, nc - c_off),
                )
                for r_off in range(0, nr, strip_rows)
                for c_off in range(0, nc, strip_cols)
            ]
            if not tasks_3d:
                if delete and hasattr(arr, "delete") and not arr.is_deleted():
                    arr.delete()
                return
            if not is_disk_spill(spill):
                self._ensure_writable_q_slot(spill, q0_i, shards)
            first_bytes = tasks_3d[0][1] * tasks_3d[0][3] * itemsize

            def _launch_task(t):
                r0_t, h_t, c0_t, w_t = t
                subs_t = []
                try:
                    for sh in shards:
                        sub = _dynamic_slice_subtile_3d(sh.data, 0, r0_t, h_t, c0_t, w_t)
                        if hasattr(sub, "copy_to_host_async"):
                            sub.copy_to_host_async()
                        subs_t.append((sh.device, sub))
                except BaseException:
                    for _, sub in subs_t:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()
                    raise
                sb = int(subs_t[0][1].nbytes) if subs_t else 0
                return (spill, q0_i, sb, ("3d", r0_t, r0_t + h_t, c0_t, c0_t + w_t), subs_t)

            tasks: list = tasks_3d
        else:
            choice = _choose_strip_axis(local_shape, itemsize, strip_cap, min_axis=1)
            disk_outer_prod = (
                int(math.prod(local_shape[1:choice[0]]))
                if (choice is not None and choice[0] > 1)
                else 1
            )
            if choice is None or (is_disk_spill(spill) and disk_outer_prod != 1):
                if self.has_pending:
                    self.flush()
                write_q_host_slice(spill, q0_i, arr, delete=delete)
                return
            split_axis, strip_len = choice
            sched = _strip_schedule(local_shape[split_axis], strip_len)
            if not is_disk_spill(spill):
                self._ensure_writable_q_slot(spill, q0_i, shards)
            slice_bytes = max(1, (int(shards[0].data.nbytes) // max(1, local_shape[split_axis])) * strip_len)
            first_bytes = slice_bytes

            def _launch_task(t):
                s0_t, keep_from_t, dst_start_t = t
                subs_t = []
                try:
                    for sh in shards:
                        sub = _dynamic_slice_dim(sh.data, split_axis, s0_t, strip_len)
                        if hasattr(sub, "copy_to_host_async"):
                            sub.copy_to_host_async()
                        subs_t.append((sh.device, sub))
                except BaseException:
                    for _, sub in subs_t:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()
                    raise
                sb = int(subs_t[0][1].nbytes) if subs_t else 0
                return (
                    spill, q0_i, sb,
                    ("nd", split_axis, keep_from_t, dst_start_t, strip_len, ndim),
                    subs_t,
                )

            tasks = sched

        # Respect cumulative pinned ceiling BEFORE launching strip 0.
        if (self._pending or self._pending_strips) and (self._pending_per_dev_bytes() + first_bytes) > cap:
            self._flush_gpu_pending(async_strip_copy=overlap)

        cur_pkg = None
        nxt_pkg = None
        single_buffered = first_bytes > strip_cap
        try:
            # Launch strip 0 (<= strip_cap) and overlap with draining any prior <= strip_cap pending strip!
            cur_pkg = _launch_task(tasks[0])
            if self._pending or self._pending_strips:
                self._flush_gpu_pending(async_strip_copy=overlap)
            for idx in range(len(tasks) - 1):
                if single_buffered:
                    self._drain_strip_pkg(cur_pkg, async_copy=overlap)
                    cur_pkg = _launch_task(tasks[idx + 1])
                else:
                    nxt_pkg = _launch_task(tasks[idx + 1])
                    self._drain_strip_pkg(cur_pkg, async_copy=overlap)
                    cur_pkg = nxt_pkg
                    nxt_pkg = None
        except BaseException:
            for pkg in (cur_pkg, nxt_pkg):
                if pkg is not None:
                    for _, sub in pkg[4]:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()
            if delete and hasattr(arr, "delete") and not arr.is_deleted():
                arr.delete()
            raise

        # Source GPU array is no longer needed once all strips are sliced -> free HBM immediately!
        if delete and hasattr(arr, "delete") and not arr.is_deleted():
            arr.delete()

        if cur_pkg is not None:
            if overlap and cur_pkg[2] <= cap:
                self._pending_strips.append(cur_pkg)
            else:
                self._drain_strip_pkg(cur_pkg, async_copy=False)
                self._drain_copy_futs()

    def submit(
        self,
        spill: QHostSpill,
        q0: int,
        arr,
        *,
        delete: bool = True,
        overlap: bool = True,
        flush_prior: bool = True,
    ) -> None:
        """Enqueue a ``(w, *tail)`` write with bounded ``<= PINNED_BURST_FLUSH_BYTES`` overlap."""
        q0_i, w = _validate_q_host_write(spill, q0, arr)
        if is_disk_spill(spill) and not any(s is spill for s in self._disk_spills):
            self._disk_spills.append(spill)
        if flush_prior and self.has_pending:
            self.flush()
        shards = arr.addressable_shards
        cap = _pinned_burst_cap()
        if is_disk_spill(spill):
            cap = min(cap, int(spill.max_stage_bytes))
        shard_bytes = int(shards[0].data.nbytes) if shards else 0
        if (not overlap) or w != 1 or _is_cpu_array(arr):
            if self.has_pending and (shard_bytes > cap or (self._pending_per_dev_bytes() + shard_bytes) > cap):
                self.flush()
            write_q_host_slice(spill, q0_i, arr, delete=delete)
            return
        if shard_bytes > cap:
            self._submit_strip_chunked(
                spill, q0_i, arr, shards, cap=cap, delete=delete, overlap=True,
            )
            return
        if self.has_pending and (self._pending_per_dev_bytes() + shard_bytes) > cap:
            self.flush()
        pending_shards = []
        for shard in shards:
            buf = shard.data
            if hasattr(buf, "copy_to_host_async"):
                buf.copy_to_host_async()
            pending_shards.append((shard.device, buf))
        self._pending.append((spill, q0_i, arr, pending_shards, bool(delete)))

    def flush(self) -> None:
        """Complete all pending async D2H transfers and host copies and delete donated GPU arrays."""
        if not self.has_pending:
            return
        try:
            self._flush_gpu_pending(async_strip_copy=False)
        finally:
            self._drain_copy_futs()

    def discard(self) -> None:
        """Drop pending writes on exception without blocking on GPU transfers."""
        items = self._pending
        self._pending = []
        for _, _, arr, _, delete in items:
            if delete and hasattr(arr, "delete") and not arr.is_deleted():
                arr.delete()
        strips = self._pending_strips
        self._pending_strips = []
        for pkg in strips:
            for _, sub in pkg[4]:
                if hasattr(sub, "delete") and not sub.is_deleted():
                    sub.delete()
        self._drain_copy_futs(suppress_err=True)

    def _shutdown_exec(self) -> None:
        ex = self._copy_exec
        self._copy_exec = None
        self._exec_state[0] = None
        if ex is not None:
            ex.shutdown(wait=True)

    def close(self, *, suppress_error: bool = False) -> None:
        """Drain pending copies, shut down the background copy executor, and detach finalizer."""
        try:
            if suppress_error:
                self.discard()
            else:
                self.flush()
        finally:
            self._disk_spills.clear()
            self._shutdown_exec()
            if self._finalizer is not None:
                self._finalizer.detach()

    def __enter__(self) -> "AsyncQHostWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        disk_spills = list(self._disk_spills)
        self._disk_spills.clear()
        flush_err: BaseException | None = None
        try:
            if exc_type is None:
                try:
                    self.flush()
                except BaseException as f_exc:  # noqa: BLE001
                    flush_err = f_exc
                    self.discard()
            else:
                self.discard()

            active_err = exc if exc_type is not None else flush_err
            if active_err is None:
                for ds in disk_spills:
                    if not ds.closed:
                        ds.flush(agree=True)
            else:
                # Deadlock immunity: if 1 rank raises inside the with-block (including
                # before any submit() on pre-registered disk_spills) or during self.flush()
                # while peers reach ds.flush(agree=True), participate in agree_io_error
                # for every tracked QDiskSpill using the identical (ds._agree_path, stage)
                # key — catching BaseException on ds.flush(agree=False) too!
                for ds in disk_spills:
                    if not ds.closed:
                        local_err: BaseException = active_err
                        try:
                            ds.flush(agree=False)
                        except BaseException as io_exc:  # noqa: BLE001
                            local_err = io_exc
                        try:
                            agree_io_error(
                                local_err,
                                path=getattr(ds, "_agree_path", ""),
                                stage="q_disk_spill.flush",
                            )
                        except BaseException:  # noqa: BLE001
                            # Healthy peers now raise the agreed error; let Python
                            # propagate the original local exception cleanly here.
                            continue
                if exc_type is None and flush_err is not None:
                    raise flush_err
        finally:
            self._shutdown_exec()
            if self._finalizer is not None:
                self._finalizer.detach()
        return False


def put_local_device_shards(shape: tuple[int, ...], sharding, local_shards):
    """Assemble a global ``jax.Array`` from per-local-device host buffers (zero collectives).

    ``local_shards`` is a sequence of ``(device, host_array)`` pairs in
    ``sharding``'s local device order.  Avoids copying arrays that are already
    C-contiguous, and initiates asynchronous H2D transfers via ``jax.device_put``.
    """
    import jax
    import numpy as np

    arrays = []
    for dev, buf in local_shards:
        if isinstance(buf, jax.Array):
            arrays.append(buf)
        else:
            arr_np = np.asarray(buf)
            if not arr_np.flags.c_contiguous:
                arr_np = np.ascontiguousarray(arr_np)
            arrays.append(jax.device_put(arr_np, dev))
    return jax.make_array_from_single_device_arrays(
        tuple(int(s) for s in shape), sharding, arrays)


_LIBC_MALLOC_INIT = False
_LIBC_MALLINFO2 = None
_LIBC_MALLOC_TRIM = None
_HOST_HEAP_TRIM_MIN_BYTES = 128 * 1024 * 1024


def _glibc_malloc_hooks():
    """Return ``(mallinfo2, malloc_trim)`` on glibc/Linux, else ``None``."""
    global _LIBC_MALLOC_INIT, _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_INIT:
        if _LIBC_MALLINFO2 is None or _LIBC_MALLOC_TRIM is None:
            return None
        return _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM
    _LIBC_MALLOC_INIT = True
    try:
        import ctypes
        import ctypes.util
        import sys

        if not sys.platform.startswith("linux"):
            return None
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name)

        class _Mallinfo2(ctypes.Structure):
            _fields_ = [(name, ctypes.c_size_t) for name in (
                "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
                "fsmblks", "uordblks", "fordblks", "keepcost")]

        info = libc.mallinfo2
        trim = libc.malloc_trim
        info.argtypes, info.restype = [], _Mallinfo2
        trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
        _LIBC_MALLINFO2, _LIBC_MALLOC_TRIM = info, trim
        return info, trim
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _maybe_trim_host_heap(freed_bytes: int) -> bool:
    """Return large freed glibc arena pages to the OS immediately after dropping a spill.

    Runs only when ``freed_bytes >= threshold`` (default 128 MiB) AND glibc reports
    at least ``threshold`` free bytes inside arenas (so ``munmap``-backed NumPy
    frees cost only a sub-microsecond check and never trigger a heap scan).
    Respects ``LORRAX_MALLOC_TUNE=OFF`` / negative ``trim_mb``.
    """
    threshold = _HOST_HEAP_TRIM_MIN_BYTES
    try:
        import runtime
        policy = getattr(runtime, "_MALLOC_TUNE", None)
        if isinstance(policy, dict):
            if policy.get("applied") is False:
                return False
            trim_mb = policy.get("trim_mb")
            if trim_mb is not None:
                if int(trim_mb) < 0:
                    return False
                threshold = max(_HOST_HEAP_TRIM_MIN_BYTES, int(trim_mb) * 1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    if int(freed_bytes) < threshold:
        return False
    hooks = _glibc_malloc_hooks()
    if hooks is None:
        return False
    try:
        info, trim = hooks
        if int(info().fordblks) < threshold:
            return False
        trim(0)
        return True
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def release_q_slice(spill: QHostSpill, q0: int, q1: int) -> None:
    """Free host RAM (or invalidate disk slots) for ``q`` indices in ``[q0, q1)`` immediately."""
    if is_disk_spill(spill):
        q0_i = max(0, int(q0))
        q1_i = min(int(spill.shape[0]), int(q1))
        for q in range(q0_i, q1_i):
            spill.release_slot(q)
        return
    q0_i = max(0, int(q0))
    q1_i = min(len(spill.q_shards), int(q1))
    freed = 0
    for q in range(q0_i, q1_i):
        slot = spill.q_shards[q]
        if slot is not None:
            for buf in slot.values():
                freed += int(getattr(buf, "nbytes", 0))
            spill.q_shards[q] = None
    if freed >= _HOST_HEAP_TRIM_MIN_BYTES:
        _maybe_trim_host_heap(freed)


def q_host_spill_nbytes(spill: QHostSpill) -> int:
    """Total live host bytes currently held across all non-released local shards."""
    if is_disk_spill(spill):
        return int(spill.nbytes_host)
    total = 0
    for slot in spill.q_shards:
        if slot is not None:
            for buf in slot.values():
                total += int(buf.nbytes)
    return total


def _ordered_local_devices(sh, fallback_keys: list) -> list:
    """Return local devices in ``sh``'s deterministic assignment order."""
    assign = getattr(sh, "_addressable_device_assignment", None)
    if assign is not None:
        sh_devs = list(assign)
    else:
        mesh = getattr(sh, "mesh", None)
        if mesh is not None and hasattr(mesh, "local_devices"):
            sh_devs = list(mesh.local_devices)
        else:
            sh_devs = list(fallback_keys)
    return sh_devs if set(sh_devs) == set(fallback_keys) else list(fallback_keys)


def _stream_q_disk_slice_to_device(
    spill,
    q0_i: int,
    q1_i: int,
    *,
    consume: bool = False,
):
    """Stream ``QDiskSpill`` slots ``[q0_i:q1_i)`` onto device in bounded double-buffered strips."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    sh = spill.sharding
    mesh = sh.mesh
    local_devices = list(spill.local_devices)
    nq_out = int(q1_i) - int(q0_i)
    shape_t = (nq_out, *tuple(int(s) for s in spill.shape[1:]))
    local_shape = tuple(int(s) for s in spill.local_shape)
    dt = np.dtype(spill.dtype)
    j_dtype = jnp.dtype(dt)
    eff_cap = min(_pinned_burst_cap(), int(spill.max_stage_bytes))
    n_loc_devs = max(1, len(local_devices))
    strip_cap = max(int(dt.itemsize), _double_buf_strip_cap(eff_cap) // n_loc_devs)

    # Search all axes ax >= 1 for the first axis with local_len > 1 so higher-D spills
    # (e.g. 6-D with local_shape[1] == 1) stay strictly <= eff_cap (512 MiB).
    # Because every preceding local axis 1..split_axis-1 has extent 1, slices along
    # split_axis are strictly contiguous on disk.  If a single slice along split_axis
    # still exceeds eff_cap, also descend to the next axis > split_axis with local_len > 1.
    split_axis: int | None = None
    split_axis2: int | None = None
    if len(shape_t) >= 2 and (int(spill.dev_slot_bytes) * n_loc_devs) > eff_cap:
        first_ax = next((ax for ax in range(1, len(shape_t)) if int(local_shape[ax]) > 1), None)
        if first_ax is not None:
            split_axis = first_ax
            row_bytes_1 = max(1, int(spill.dev_slot_bytes) // int(local_shape[first_ax]))
            if row_bytes_1 > eff_cap:
                second_ax = next(
                    (ax for ax in range(first_ax + 1, len(shape_t)) if int(local_shape[ax]) > 1),
                    None,
                )
                if second_ax is not None:
                    split_axis2 = second_ax
    if split_axis is None and nq_out == 1:
        slot = spill.get_slot_host(q0_i, agree=True)
        arrays = [jax.device_put(np.ascontiguousarray(slot[dev]), dev) for dev in local_devices]
        out = jax.make_array_from_single_device_arrays(shape_t, sh, arrays)
        if consume:
            jax.block_until_ready(out)
            spill.release_slot(q0_i)
        return out

    zero_fn = _get_stream_restore_zeros_fn(mesh, shape_t, j_dtype, sh)
    rep = NamedSharding(mesh, _P())
    out = zero_fn()
    prev_strip = None
    prev_done_q: int | None = None
    try:
        if split_axis is not None and split_axis2 is None:
            local_len = int(local_shape[split_axis])
            row_bytes = max(1, int(spill.dev_slot_bytes) // local_len)
            strip_rows = max(1, min(local_len, strip_cap // row_bytes))
            axis_factor = _spec_axis_factor(mesh, sh.spec, split_axis)
            upd_strip_fn = _get_stream_restore_strip_fn(
                mesh, sh, ndim=len(shape_t), q_axis=0, row_axis=split_axis,
            )
            tasks = [
                (dst_q, src_q, r0, min(strip_rows, local_len - r0))
                for dst_q, src_q in enumerate(range(q0_i, q1_i))
                for r0 in range(0, local_len, strip_rows)
            ]
            cur_tok = None
            nxt_tok = None
            try:
                t0 = tasks[0]
                t0_shape = (*local_shape[:split_axis], t0[3], *local_shape[split_axis + 1:])
                cur_tok = spill.submit_read_strip(
                    t0[1], t0[2] * row_bytes, t0_shape,
                )
                for idx, (dst_q, src_q, r0, cur_rows) in enumerate(tasks):
                    if idx + 1 < len(tasks):
                        tn = tasks[idx + 1]
                        tn_shape = (*local_shape[:split_axis], tn[3], *local_shape[split_axis + 1:])
                        nxt_tok = spill.submit_read_strip(
                            tn[1], tn[2] * row_bytes, tn_shape,
                        )
                    else:
                        nxt_tok = None
                    # Record any rank-local strip I/O error without raising mid-loop so
                    # all ranks finish the collective strip updates uniformly and agree
                    # once at spill.check_errors(agree=True) below (zero NCCL deadlock).
                    buf_map = spill.finish_read_strip(cur_tok, agree=False, raise_err=False)
                    cur_tok = nxt_tok
                    nxt_tok = None
                    strip_global_shape = tuple(
                        1 if ax == 0 else (axis_factor * cur_rows if ax == split_axis else shape_t[ax])
                        for ax in range(len(shape_t))
                    )
                    q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                    r0_dev = device_put_process_local_cached(np.int32(r0), rep)
                    strip_dev = put_local_device_shards(
                        strip_global_shape, sh, [(dev, buf_map[dev]) for dev in local_devices],
                    )
                    del buf_map
                    try:
                        if prev_strip is not None:
                            jax.block_until_ready(out)
                            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                                prev_strip.delete()
                            prev_strip = None
                            if consume and prev_done_q is not None:
                                spill.release_slot(prev_done_q)
                                prev_done_q = None
                        out = upd_strip_fn(out, strip_dev, q_dev, r0_dev)
                        prev_strip = strip_dev
                        strip_dev = None
                        if r0 + cur_rows >= local_len:
                            prev_done_q = src_q
                    except BaseException:
                        if isinstance(strip_dev, jax.Array) and not strip_dev.is_deleted():
                            strip_dev.delete()
                        raise
            finally:
                for tok in (cur_tok, nxt_tok):
                    if tok is not None:
                        try:
                            spill.finish_read_strip(tok, agree=False, raise_err=False)
                        except Exception:  # noqa: BLE001
                            pass
            spill.check_errors(agree=True, stage="q_disk_spill.stream_h2d")
        elif split_axis is not None and split_axis2 is not None:
            outer_len = int(local_shape[split_axis])
            inner_len = int(local_shape[split_axis2])
            outer_bytes = max(1, int(spill.dev_slot_bytes) // outer_len)
            inner_bytes = max(1, outer_bytes // inner_len)
            strip_rows = max(1, min(inner_len, strip_cap // inner_bytes))
            axis_factor1 = _spec_axis_factor(mesh, sh.spec, split_axis)
            axis_factor2 = _spec_axis_factor(mesh, sh.spec, split_axis2)
            upd_2d_fn = _get_stream_restore_2d_strip_fn(
                mesh, sh, ndim=len(shape_t), q_axis=0, row_axis=split_axis, col_axis=split_axis2,
            )
            tasks2 = [
                (dst_q, src_q, o0, r0, min(strip_rows, inner_len - r0))
                for dst_q, src_q in enumerate(range(q0_i, q1_i))
                for o0 in range(outer_len)
                for r0 in range(0, inner_len, strip_rows)
            ]
            cur_tok = None
            nxt_tok = None
            try:
                t0 = tasks2[0]
                t0_shape = tuple(
                    1 if ax == split_axis else (t0[4] if ax == split_axis2 else local_shape[ax])
                    for ax in range(len(shape_t))
                )
                cur_tok = spill.submit_read_strip(
                    t0[1], t0[2] * outer_bytes + t0[3] * inner_bytes, t0_shape,
                )
                for idx, (dst_q, src_q, o0, r0, cur_rows) in enumerate(tasks2):
                    if idx + 1 < len(tasks2):
                        tn = tasks2[idx + 1]
                        tn_shape = tuple(
                            1 if ax == split_axis else (tn[4] if ax == split_axis2 else local_shape[ax])
                            for ax in range(len(shape_t))
                        )
                        nxt_tok = spill.submit_read_strip(
                            tn[1], tn[2] * outer_bytes + tn[3] * inner_bytes, tn_shape,
                        )
                    else:
                        nxt_tok = None
                    buf_map = spill.finish_read_strip(cur_tok, agree=False, raise_err=False)
                    cur_tok = nxt_tok
                    nxt_tok = None
                    strip_global_shape = tuple(
                        1 if ax == 0 else (
                            axis_factor1 if ax == split_axis else (
                                axis_factor2 * cur_rows if ax == split_axis2 else shape_t[ax]
                            )
                        )
                        for ax in range(len(shape_t))
                    )
                    q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                    o0_dev = device_put_process_local_cached(np.int32(o0), rep)
                    r0_dev = device_put_process_local_cached(np.int32(r0), rep)
                    strip_dev = put_local_device_shards(
                        strip_global_shape, sh, [(dev, buf_map[dev]) for dev in local_devices],
                    )
                    del buf_map
                    try:
                        if prev_strip is not None:
                            jax.block_until_ready(out)
                            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                                prev_strip.delete()
                            prev_strip = None
                            if consume and prev_done_q is not None:
                                spill.release_slot(prev_done_q)
                                prev_done_q = None
                        out = upd_2d_fn(out, strip_dev, q_dev, o0_dev, r0_dev)
                        prev_strip = strip_dev
                        strip_dev = None
                        if (o0 + 1 >= outer_len) and (r0 + cur_rows >= inner_len):
                            prev_done_q = src_q
                    except BaseException:
                        if isinstance(strip_dev, jax.Array) and not strip_dev.is_deleted():
                            strip_dev.delete()
                        raise
            finally:
                for tok in (cur_tok, nxt_tok):
                    if tok is not None:
                        try:
                            spill.finish_read_strip(tok, agree=False, raise_err=False)
                        except Exception:  # noqa: BLE001
                            pass
            spill.check_errors(agree=True, stage="q_disk_spill.stream_h2d")
        else:
            u_key = (_stream_mesh_key(mesh), sh.spec)
            upd_fn = _STREAM_RESTORE_UPDATE_CACHE.get(u_key)
            if upd_fn is None:
                def _upd(dst, sl, q_idx):
                    return jax.lax.dynamic_update_slice_in_dim(dst, sl, q_idx, axis=0)
                upd_fn = jax.jit(_upd, donate_argnums=(0,), out_shardings=sh)
                _STREAM_RESTORE_UPDATE_CACHE[u_key] = upd_fn
            q1_shape = (1, *shape_t[1:])
            for dst_q, src_q in enumerate(range(q0_i, q1_i)):
                if src_q + 1 < q1_i:
                    spill.prefetch(src_q + 1)
                slot = spill.get_slot_host(src_q, agree=True)
                q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                sl = put_local_device_shards(
                    q1_shape, sh, [(dev, slot[dev]) for dev in local_devices],
                )
                del slot
                try:
                    out = upd_fn(out, sl, q_dev)
                    jax.block_until_ready(out)
                finally:
                    if isinstance(sl, jax.Array) and not sl.is_deleted():
                        sl.delete()
                if consume:
                    spill.release_slot(src_q)
        if prev_strip is not None:
            jax.block_until_ready(out)
            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                prev_strip.delete()
            prev_strip = None
        if consume and prev_done_q is not None:
            spill.release_slot(prev_done_q)
            prev_done_q = None
    except BaseException:
        if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
            prev_strip.delete()
        if isinstance(out, jax.Array) and not out.is_deleted():
            out.delete()
        raise
    return out


def slice_host_spill(spill: "HostSpill | QHostSpill", q0: int, q1: int):
    """Restore only ``[q0:q1]`` along axis 0 onto ``spill.sharding`` (zero collectives)."""
    import jax
    import numpy as np

    _assert_leading_q_unsharded(spill.sharding)
    q0_i, q1_i = int(q0), int(q1)
    if q0_i < 0 or q1_i <= q0_i or q1_i > spill.shape[0]:
        raise IndexError(
            f"slice_host_spill [{q0_i}:{q1_i}) invalid for nq={spill.shape[0]}")
    out_shape = (q1_i - q0_i, *spill.shape[1:])
    if is_disk_spill(spill):
        sh = spill.sharding
        local_devices = list(spill.local_devices)
        mesh = getattr(sh, "mesh", None)
        eff_cap = min(_pinned_burst_cap(), int(spill.max_stage_bytes))
        total_slice_bytes = (q1_i - q0_i) * int(spill.dev_slot_bytes) * max(1, len(local_devices))
        if (mesh is not None and not _is_cpu_devices(local_devices)
                and total_slice_bytes > eff_cap
                and ((q1_i - q0_i) > 1 or len(out_shape) >= 2)):
            return _stream_q_disk_slice_to_device(spill, q0_i, q1_i, consume=False)
        arrays = []
        if q1_i - q0_i == 1:
            slot = spill.get_slot_host(q0_i, agree=True)
            for dev in local_devices:
                arrays.append(jax.device_put(slot[dev], dev))
        else:
            cats = {
                dev: np.empty(
                    (q1_i - q0_i, *spill.local_shape[1:]), dtype=spill.dtype, order="C",
                )
                for dev in local_devices
            }
            for idx_q, q in enumerate(range(q0_i, q1_i)):
                if q + 1 < q1_i:
                    spill.prefetch(q + 1)
                slot = spill.get_slot_host(q, agree=True)
                for dev in local_devices:
                    _parallel_copy_2d(cats[dev][idx_q:idx_q + 1], slot[dev])
            for dev in local_devices:
                arrays.append(jax.device_put(cats[dev], dev))
        return jax.make_array_from_single_device_arrays(out_shape, sh, arrays)
    if isinstance(spill, QHostSpill):
        for q in range(q0_i, q1_i):
            if spill.q_shards[q] is None:
                raise RuntimeError(
                    f"QHostSpill slot q={q} is unallocated or was already released")
        sh = spill.sharding
        slot0_keys = list(spill.q_shards[q0_i].keys())
        local_devices = _ordered_local_devices(sh, slot0_keys)
        mesh = getattr(sh, "mesh", None)
        if mesh is not None and not _is_cpu_devices(local_devices):
            shard_1q_bytes = int(spill.q_shards[q0_i][local_devices[0]].nbytes)
            total_slice_bytes = (q1_i - q0_i) * shard_1q_bytes
            if total_slice_bytes > _pinned_burst_cap() and (
                    (q1_i - q0_i) > 1 or len(out_shape) >= 2):
                return _stream_q_host_slice_to_device(
                    spill, q0_i, q1_i, local_devices=local_devices, consume=False)
        arrays = []
        if q1_i - q0_i == 1:
            slot = spill.q_shards[q0_i]
            for dev in local_devices:
                arrays.append(jax.device_put(slot[dev], dev))
        else:
            for dev in local_devices:
                q0_arr = spill.q_shards[q0_i][dev]
                cat = np.empty(
                    (q1_i - q0_i,) + tuple(int(s) for s in q0_arr.shape[1:]),
                    dtype=q0_arr.dtype, order="C",
                )
                for idx_q, q in enumerate(range(q0_i, q1_i)):
                    _parallel_copy_2d(cat[idx_q:idx_q + 1], spill.q_shards[q][dev])
                arrays.append(jax.device_put(cat, dev))
        return jax.make_array_from_single_device_arrays(out_shape, spill.sharding, arrays)

    if isinstance(spill, HostSpill):
        if spill.shards and all(not isinstance(buf, jax.Array) for _, buf in spill.shards):
            sh = spill.sharding
            mesh = getattr(sh, "mesh", None)
            shard_by_dev = dict(spill.shards)
            local_devices = _ordered_local_devices(sh, [dev for dev, _ in spill.shards])
            if mesh is not None and not _is_cpu_devices(local_devices):
                sample_1q = np.asarray(shard_by_dev[local_devices[0]][q0_i:q0_i + 1])
                total_slice_bytes = (q1_i - q0_i) * int(sample_1q.nbytes)
                if total_slice_bytes > _pinned_burst_cap() and (
                        (q1_i - q0_i) > 1 or len(out_shape) >= 2):
                    tmp_q_shards = [
                        {dev: np.asarray(shard_by_dev[dev])[q:q + 1] for dev in local_devices}
                        for q in range(q0_i, q1_i)
                    ]
                    tmp_spill = QHostSpill(
                        shape=out_shape,
                        dtype=np.dtype(sample_1q.dtype),
                        sharding=sh,
                        q_shards=tmp_q_shards,
                    )
                    return _stream_q_host_slice_to_device(
                        tmp_spill, 0, q1_i - q0_i,
                        local_devices=local_devices, consume=False)
        arrays = []
        for dev, buf in spill.shards:
            if isinstance(buf, jax.Array):
                if q0_i == 0 and q1_i == int(buf.shape[0]):
                    arrays.append(buf.copy())
                else:
                    arrays.append(buf[q0_i:q1_i])
            else:
                arrays.append(jax.device_put(
                    np.ascontiguousarray(buf[q0_i:q1_i]), dev))
        return jax.make_array_from_single_device_arrays(out_shape, spill.sharding, arrays)

    raise TypeError(f"Expected HostSpill or QHostSpill, got {type(spill).__name__}")


def _restore_q_host_spill_direct(spill: QHostSpill, *, consume: bool = False):
    """Direct host-to-device restore (CPU path and small single-q restores)."""
    import jax
    import numpy as np

    nq = int(spill.shape[0])
    local_devices = _ordered_local_devices(spill.sharding, list(spill.q_shards[0].keys()))
    is_cpu = _is_cpu_devices(local_devices)
    arrays = []
    if nq > 1 and consume and len(local_devices) == 1:
        # Copy and release one q slab at a time so host RSS stays bounded near
        # 1*QM + 1*M instead of peaking at 2*QM during np.concatenate.
        dev = local_devices[0]
        q0_arr = spill.q_shards[0][dev]
        cat = np.empty((nq,) + tuple(int(s) for s in q0_arr.shape[1:]), dtype=q0_arr.dtype)
        for q in range(nq):
            _parallel_copy_2d(cat[q:q + 1], spill.q_shards[q][dev])
            spill.q_shards[q] = None
        arrays.append(jax.device_put(cat, dev))
        del cat
        out = jax.make_array_from_single_device_arrays(spill.shape, spill.sharding, arrays)
        if not is_cpu:
            jax.block_until_ready(out)
        return out
    for dev in local_devices:
        if nq == 1:
            cat = spill.q_shards[0][dev]
        else:
            q0_arr = spill.q_shards[0][dev]
            cat = np.empty(
                (nq,) + tuple(int(s) for s in q0_arr.shape[1:]),
                dtype=q0_arr.dtype, order="C",
            )
            for q in range(nq):
                _parallel_copy_2d(cat[q:q + 1], spill.q_shards[q][dev])
        arrays.append(jax.device_put(cat, dev))
    out = jax.make_array_from_single_device_arrays(spill.shape, spill.sharding, arrays)
    if not is_cpu:
        jax.block_until_ready(out)
    if consume:
        for q in range(nq):
            spill.q_shards[q] = None
    return out


def restore_q_host_spill(spill: QHostSpill, *, consume: bool = False):
    """Restore all ``nq`` rows of a :class:`QHostSpill` or :class:`QDiskSpill` into one sharded ``jax.Array``.

    On non-CPU accelerators, automatically delegates to
    :func:`restore_q_host_spill_streaming` whenever ``nq > 1`` or a single-``q``
    local shard exceeds :data:`_H2D_CHUNK_BYTES`, preventing both host
    ``np.concatenate`` spikes and multi-GiB PJRT pinned-pool growth.
    """
    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    if nq == 0:
        raise ValueError("Cannot restore an empty QHostSpill (nq == 0)")
    if is_disk_spill(spill):
        local_devices = list(spill.local_devices)
        mesh = getattr(spill.sharding, "mesh", None)
        eff_cap = min(_pinned_burst_cap(), int(spill.max_stage_bytes))
        if mesh is not None and not _is_cpu_devices(local_devices):
            if nq > 1 or (int(spill.dev_slot_bytes) * max(1, len(local_devices))) > eff_cap:
                return restore_q_host_spill_streaming(spill, consume=consume)
        out = slice_host_spill(spill, 0, nq)
        if not _is_cpu_devices(local_devices):
            import jax
            jax.block_until_ready(out)
        if consume:
            spill.close(suppress_error=False, agree=True)
        return out
    for q in range(nq):
        if spill.q_shards[q] is None:
            raise RuntimeError(
                f"QHostSpill slot q={q} is unallocated or was already released")
    local_devices = _ordered_local_devices(spill.sharding, list(spill.q_shards[0].keys()))
    mesh = getattr(spill.sharding, "mesh", None)
    if mesh is not None and not _is_cpu_devices(local_devices):
        shard_1q_bytes = int(spill.q_shards[0][local_devices[0]].nbytes)
        if nq > 1 or shard_1q_bytes > _pinned_burst_cap():
            return restore_q_host_spill_streaming(spill, consume=consume)
    return _restore_q_host_spill_direct(spill, consume=consume)


_STREAM_RESTORE_ZEROS_CACHE: dict[tuple, Any] = {}
_STREAM_RESTORE_UPDATE_CACHE: dict[tuple, Any] = {}
_STREAM_RESTORE_STRIP_CACHE: dict[tuple, Any] = {}
_STREAM_RESTORE_2D_STRIP_CACHE: dict[tuple, Any] = {}


def _stream_mesh_key(mesh) -> tuple:
    return (
        tuple(mesh.axis_names),
        tuple(int(v) for v in mesh.devices.shape),
        tuple(int(d.id) for d in mesh.devices.flat),
    )


def _get_stream_restore_zeros_fn(mesh, shape_t: tuple[int, ...], j_dtype, sh):
    import jax
    import jax.numpy as jnp

    z_key = (_stream_mesh_key(mesh), shape_t, str(j_dtype), sh.spec)
    zero_fn = _STREAM_RESTORE_ZEROS_CACHE.get(z_key)
    if zero_fn is None:
        def _mk_zeros():
            return jnp.zeros(shape_t, dtype=j_dtype)
        zero_fn = jax.jit(_mk_zeros, out_shardings=sh)
        _STREAM_RESTORE_ZEROS_CACHE[z_key] = zero_fn
    return zero_fn


def _get_stream_restore_strip_fn(mesh, sh, *, ndim: int, q_axis: int, row_axis: int):
    """Cached rank-local ``shard_map`` strip updater (zero collectives, in-place donation)."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as _P

    spec_raw = tuple(sh.spec)
    spec_full = _P(*(spec_raw + (None,) * max(0, int(ndim) - len(spec_raw))))
    key = (_stream_mesh_key(mesh), spec_raw, int(ndim), int(q_axis), int(row_axis))
    upd_fn = _STREAM_RESTORE_STRIP_CACHE.get(key)
    if upd_fn is None:
        q_ax = int(q_axis)
        r_ax = int(row_axis)
        nd = int(ndim)

        @partial(
            shard_map,
            mesh=mesh,
            in_specs=(spec_full, spec_full, _P(), _P()),
            out_specs=spec_full,
            check_vma=False,
        )
        def _upd_strip(local_dst, local_strip, q_idx, row_off):
            zero = jnp.int32(0)
            starts = tuple(
                q_idx if ax == q_ax else (row_off if ax == r_ax else zero)
                for ax in range(nd)
            )
            return jax.lax.dynamic_update_slice(local_dst, local_strip, starts)

        upd_fn = jax.jit(_upd_strip, donate_argnums=(0,), out_shardings=sh)
        _STREAM_RESTORE_STRIP_CACHE[key] = upd_fn
    return upd_fn


def _get_stream_restore_2d_strip_fn(
    mesh, sh, *, ndim: int, q_axis: int, row_axis: int, col_axis: int,
):
    """Cached rank-local ``shard_map`` 2D strip updater (zero collectives, in-place donation)."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as _P

    spec_raw = tuple(sh.spec)
    spec_full = _P(*(spec_raw + (None,) * max(0, int(ndim) - len(spec_raw))))
    key = (_stream_mesh_key(mesh), spec_raw, int(ndim), int(q_axis), int(row_axis), int(col_axis))
    upd_fn = _STREAM_RESTORE_2D_STRIP_CACHE.get(key)
    if upd_fn is None:
        q_ax = int(q_axis)
        r_ax = int(row_axis)
        c_ax = int(col_axis)
        nd = int(ndim)

        @partial(
            shard_map,
            mesh=mesh,
            in_specs=(spec_full, spec_full, _P(), _P(), _P()),
            out_specs=spec_full,
            check_vma=False,
        )
        def _upd_strip_2d(local_dst, local_strip, q_idx, row_off, col_off):
            zero = jnp.int32(0)
            starts = tuple(
                q_idx if ax == q_ax else (row_off if ax == r_ax else (col_off if ax == c_ax else zero))
                for ax in range(nd)
            )
            return jax.lax.dynamic_update_slice(local_dst, local_strip, starts)

        upd_fn = jax.jit(_upd_strip_2d, donate_argnums=(0,), out_shardings=sh)
        _STREAM_RESTORE_2D_STRIP_CACHE[key] = upd_fn
    return upd_fn


def _stream_q_host_slice_to_device(
    spill: QHostSpill,
    q0_i: int,
    q1_i: int,
    *,
    local_devices: list,
    consume: bool = False,
):
    """Stream ``spill.q_shards[q0_i:q1_i]`` onto device with 2-strip double-buffered H2D (``<= 512 MiB``)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    sh = spill.sharding
    mesh = sh.mesh
    nq_out = int(q1_i) - int(q0_i)
    q0_sample = spill.q_shards[q0_i][local_devices[0]]
    shard_1q_bytes = int(q0_sample.nbytes)
    chunk_cap = _pinned_burst_cap()
    # Per-strip cap for 2-strip double-buffered H2D: every single transfer stays
    # <= _H2D_CHUNK_BYTES AND 2 concurrent in-flight strips stay <= PINNED_BURST_FLUSH_BYTES
    # (<= 256 MiB/strip -> <= 512 MiB in flight at production defaults).
    strip_cap = max(
        1, min(int(_H2D_CHUNK_BYTES), int(PINNED_BURST_FLUSH_BYTES) // 2, 256 * 1024 * 1024)
    )
    j_dtype = jnp.dtype(q0_sample.dtype)
    shape_t = (nq_out, *tuple(int(s) for s in spill.shape[1:]))

    # Choose the first axis >= 1 whose local extent > 1 can be chunked into
    # strictly smaller strips (strip_rows < local_len), targeting <= strip_cap (<= 256 MiB)
    # so 2 strips in flight stay strictly <= chunk_cap (<= 512 MiB).
    split_axis: int | None = None
    split_local_len = 0
    split_strip_rows = 0
    split_pipeline = False
    if shard_1q_bytes > chunk_cap and len(shape_t) >= 2:
        for ax in range(1, len(shape_t)):
            local_len = int(q0_sample.shape[ax])
            if local_len <= 1:
                continue
            row_bytes = max(1, shard_1q_bytes // local_len)
            sr_db = max(1, min(local_len, strip_cap // row_bytes))
            if sr_db < local_len:
                split_axis = ax
                split_local_len = local_len
                split_strip_rows = sr_db
                split_pipeline = (sr_db * row_bytes) <= strip_cap
                break
            sr_sb = max(1, min(local_len, chunk_cap // row_bytes))
            if sr_sb < local_len:
                split_axis = ax
                split_local_len = local_len
                split_strip_rows = sr_sb
                split_pipeline = False
                break

    if split_axis is None and nq_out == 1:
        # Unsplittable single-q shard (strip_rows >= local_len on every axis):
        # direct device_put avoids allocating zero_fn() + strip_dev (2x HBM peak).
        slot = spill.q_shards[q0_i]
        arrays = [jax.device_put(np.ascontiguousarray(slot[dev]), dev) for dev in local_devices]
        out = jax.make_array_from_single_device_arrays(shape_t, sh, arrays)
        if consume:
            jax.block_until_ready(out)
            release_q_slice(spill, q0_i, q1_i)
        return out

    zero_fn = _get_stream_restore_zeros_fn(mesh, shape_t, j_dtype, sh)
    rep = NamedSharding(mesh, _P())
    out = zero_fn()
    prev_strip = None
    prev_stage_stack = None
    cur_stage_stack = None
    prev_done_q: int | None = None
    n_loc_devs = len(local_devices)
    step = 0
    try:
        if split_axis is not None:
            axis_factor = _spec_axis_factor(mesh, sh.spec, split_axis)
            upd_strip_fn = _get_stream_restore_strip_fn(
                mesh, sh, ndim=len(shape_t), q_axis=0, row_axis=split_axis)
            for dst_q, src_q in enumerate(range(q0_i, q1_i)):
                slot = spill.q_shards[src_q]
                q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                for r0 in range(0, split_local_len, split_strip_rows):
                    r1 = min(split_local_len, r0 + split_strip_rows)
                    cur_rows = r1 - r0
                    strip_global_shape = tuple(
                        1 if ax == 0 else (axis_factor * cur_rows if ax == split_axis else shape_t[ax])
                        for ax in range(len(shape_t))
                    )
                    sl_tup = tuple(
                        slice(r0, r1) if ax == split_axis else slice(None)
                        for ax in range(len(shape_t))
                    )
                    ping = step & 1
                    cur_stage_stack = contextlib.ExitStack()
                    local_pairs = []
                    for dev_idx, dev in enumerate(local_devices):
                        view = slot[dev][sl_tup]
                        if view.flags.c_contiguous:
                            stage = view
                        else:
                            stage = cur_stage_stack.enter_context(
                                _checkout_reusable_stage_buf(
                                    view.shape, q0_sample.dtype,
                                    slot=ping * n_loc_devs + dev_idx,
                                )
                            )
                            _parallel_copy_2d(stage, view)
                        local_pairs.append((dev, stage))
                    r0_dev = device_put_process_local_cached(np.int32(r0), rep)
                    strip_dev = put_local_device_shards(strip_global_shape, sh, local_pairs)
                    try:
                        if split_pipeline:
                            if prev_strip is not None:
                                jax.block_until_ready(out)
                                if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                                    prev_strip.delete()
                                prev_strip = None
                                if prev_stage_stack is not None:
                                    prev_stage_stack.close()
                                    prev_stage_stack = None
                                if consume and prev_done_q is not None:
                                    release_q_slice(spill, prev_done_q, prev_done_q + 1)
                                    prev_done_q = None
                            out = upd_strip_fn(out, strip_dev, q_dev, r0_dev)
                            prev_strip = strip_dev
                            prev_stage_stack = cur_stage_stack
                            strip_dev = None
                            cur_stage_stack = None
                            if r1 >= split_local_len:
                                prev_done_q = src_q
                            step += 1
                        else:
                            out = upd_strip_fn(out, strip_dev, q_dev, r0_dev)
                            jax.block_until_ready(out)
                            if isinstance(strip_dev, jax.Array) and not strip_dev.is_deleted():
                                strip_dev.delete()
                            strip_dev = None
                            cur_stage_stack.close()
                            cur_stage_stack = None
                    except BaseException:
                        if isinstance(strip_dev, jax.Array) and not strip_dev.is_deleted():
                            strip_dev.delete()
                        raise
                if (not split_pipeline) and consume:
                    release_q_slice(spill, src_q, src_q + 1)
        else:
            u_key = (_stream_mesh_key(mesh), sh.spec)
            upd_fn = _STREAM_RESTORE_UPDATE_CACHE.get(u_key)
            if upd_fn is None:
                def _upd(dst, sl, q_idx):
                    return jax.lax.dynamic_update_slice_in_dim(dst, sl, q_idx, axis=0)
                upd_fn = jax.jit(_upd, donate_argnums=(0,), out_shardings=sh)
                _STREAM_RESTORE_UPDATE_CACHE[u_key] = upd_fn
            q1_shape = (1, *shape_t[1:])
            q_pipeline = shard_1q_bytes <= strip_cap
            for dst_q, src_q in enumerate(range(q0_i, q1_i)):
                q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                slot = spill.q_shards[src_q]
                sl = put_local_device_shards(
                    q1_shape, sh, [(dev, slot[dev]) for dev in local_devices])
                try:
                    if q_pipeline:
                        if prev_strip is not None:
                            jax.block_until_ready(out)
                            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                                prev_strip.delete()
                            prev_strip = None
                            if consume and prev_done_q is not None:
                                release_q_slice(spill, prev_done_q, prev_done_q + 1)
                                prev_done_q = None
                        out = upd_fn(out, sl, q_dev)
                        prev_strip = sl
                        prev_done_q = src_q
                        sl = None
                    else:
                        out = upd_fn(out, sl, q_dev)
                        jax.block_until_ready(out)
                        if isinstance(sl, jax.Array) and not sl.is_deleted():
                            sl.delete()
                        sl = None
                        if consume:
                            release_q_slice(spill, src_q, src_q + 1)
                except BaseException:
                    if isinstance(sl, jax.Array) and not sl.is_deleted():
                        sl.delete()
                    raise
        if prev_strip is not None:
            jax.block_until_ready(out)
            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                prev_strip.delete()
            prev_strip = None
        if prev_stage_stack is not None:
            prev_stage_stack.close()
            prev_stage_stack = None
        if consume and prev_done_q is not None:
            release_q_slice(spill, prev_done_q, prev_done_q + 1)
            prev_done_q = None
    except BaseException:
        if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
            prev_strip.delete()
        if isinstance(out, jax.Array) and not out.is_deleted():
            out.delete()
        if cur_stage_stack is not None:
            cur_stage_stack.close()
        if prev_stage_stack is not None:
            prev_stage_stack.close()
        raise
    return out


def restore_q_host_spill_streaming(spill: QHostSpill, *, consume: bool = False):
    """Restore a :class:`QHostSpill` to device in bounded H2D chunks with zero host ``concatenate`` spike.

    Allocates the destination sharded device array once and streams each ``q``
    slice (or rank-local row strips of at most :data:`_H2D_CHUNK_BYTES` via
    ``shard_map`` when a single-``q`` shard exceeds the pinned-pool cap) into
    it via donated in-place updates, calling ``jax.block_until_ready(out)``
    after every chunk.  Guarantees at most ONE ``<= 512 MiB`` (or ``<= 1*M``)
    staging buffer is ever live in PJRT's pinned ``host_memory_allocator_``,
    keeps host RAM strictly bounded (releasing each ``q`` slot immediately when
    ``consume=True``), and performs zero collectives.
    """
    import jax

    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    if nq == 0:
        raise ValueError("Cannot restore an empty QHostSpill (nq == 0)")
    if is_disk_spill(spill):
        mesh = getattr(spill.sharding, "mesh", None)
        local_devices = list(spill.local_devices)
        if mesh is None or _is_cpu_devices(local_devices):
            out = slice_host_spill(spill, 0, nq)
            if consume:
                spill.close(suppress_error=False, agree=True)
            return out
        out = _stream_q_disk_slice_to_device(spill, 0, nq, consume=consume)
        if consume:
            spill.close(suppress_error=False, agree=True)
        return out
    for q in range(nq):
        if spill.q_shards[q] is None:
            raise RuntimeError(
                f"QHostSpill slot q={q} is unallocated or was already released")

    sh = spill.sharding
    mesh = getattr(sh, "mesh", None)
    slot0_keys = list(spill.q_shards[0].keys())
    local_devices = _ordered_local_devices(sh, slot0_keys)
    if mesh is None or _is_cpu_devices(local_devices):
        return _restore_q_host_spill_direct(spill, consume=consume)

    q0_sample = spill.q_shards[0][local_devices[0]]
    shard_1q_bytes = int(q0_sample.nbytes)
    chunk_cap = _pinned_burst_cap()
    if nq == 1 and shard_1q_bytes <= chunk_cap:
        out = slice_host_spill(spill, 0, 1)
        jax.block_until_ready(out)
        if consume:
            release_q_slice(spill, 0, 1)
        return out

    return _stream_q_host_slice_to_device(
        spill, 0, nq, local_devices=local_devices, consume=consume)


def is_host_spill(obj) -> bool:
    """Return whether ``obj`` is a staged :class:`HostSpill` or :class:`QSpillBase` (``QHostSpill`` / ``QDiskSpill`` / ``QDiskSpillRowView``)."""
    return isinstance(obj, (HostSpill, QSpillBase)) or is_disk_spill(obj)


def is_ram_q_host_spill(obj) -> bool:
    """Return True iff ``obj`` is an in-RAM :class:`QHostSpill` (not disk spill or row view)."""
    return isinstance(obj, QHostSpill)


def q_host_spill_slot(spill: QHostSpill, q_idx: int):
    """Return the per-device host shard dict at slot ``q_idx`` of an in-RAM :class:`QHostSpill`."""
    return spill.q_shards[int(q_idx)]


def init_q_host_spill_slot(spill: QHostSpill, q_idx: int) -> dict:
    """Initialize an empty per-device host shard dict at slot ``q_idx`` and return it."""
    slot: dict = {}
    spill.q_shards[int(q_idx)] = slot
    return slot


def set_q_host_spill_shard(spill: QHostSpill, q_idx: int, dev, arr) -> None:
    """Assign host buffer ``arr`` for device ``dev`` at slot ``q_idx`` of an in-RAM :class:`QHostSpill`."""
    spill.q_shards[int(q_idx)][dev] = arr


def ensure_q_host_spill(obj, *, consume: bool = True) -> QHostSpill:
    """Return a :class:`QHostSpill` (or :class:`QDiskSpill`) from a spill or ``jax.Array``.

    - Already a :class:`QHostSpill` or :class:`QDiskSpill`: returned as-is (zero copy).
    - :class:`HostSpill`: repackaged into independent per-``q`` C-contiguous
      host buffers purely on CPU (zero device round-trip); clears ``obj`` when
      ``consume=True``.
    - Device ``jax.Array``: spilled via :func:`spill_to_q_host` with
      ``delete=consume``.
    """
    if isinstance(obj, QHostSpill) or is_disk_spill(obj):
        return obj
    if isinstance(obj, HostSpill):
        import numpy as np

        _assert_leading_q_unsharded(obj.sharding)
        shape_t = tuple(int(s) for s in obj.shape)
        if len(shape_t) < 1:
            raise ValueError(f"QHostSpill requires rank >= 1, got shape {shape_t!r}")
        if not obj.shards:
            raise RuntimeError("HostSpill has no shards (already consumed or released)")
        nq = shape_t[0]
        dtype = np.dtype(obj.shards[0][1].dtype)
        q_shards: list[dict[Any, Any] | None] = [{} for _ in range(nq)]
        for dev, buf in obj.shards:
            raw = np.asarray(buf)
            for q in range(nq):
                src_q = raw[q:q + 1]
                dst_q = np.empty(src_q.shape, dtype=dtype, order="C")
                _parallel_copy_2d(dst_q, src_q)
                q_shards[q][dev] = dst_q
        if consume:
            obj.release()
        return QHostSpill(
            shape=shape_t,
            dtype=dtype,
            sharding=obj.sharding,
            q_shards=q_shards,
        )
    return spill_to_q_host(obj, delete=bool(consume))


def restore_any_host_spill(obj, *, consume: bool = False):
    """Restore a :class:`QDiskSpill`, :class:`QHostSpill`, or :class:`HostSpill` to device, or pass through a ``jax.Array``.

    On non-CPU accelerators, :class:`QHostSpill` / :class:`QDiskSpill` route through
    :func:`restore_q_host_spill_streaming` so host RAM and PJRT pinned pools
    stay bounded; on CPU, they delegate to :func:`restore_q_host_spill`.
    """
    if is_disk_spill(obj):
        local_devices = list(obj.local_devices)
        if local_devices and not _is_cpu_devices(local_devices):
            return restore_q_host_spill_streaming(obj, consume=consume)
        return restore_q_host_spill(obj, consume=consume)
    if isinstance(obj, QHostSpill):
        local_devices = (
            list(obj.q_shards[0].keys())
            if (obj.q_shards and obj.q_shards[0] is not None)
            else list(getattr(obj.sharding, "addressable_devices", ()))
        )
        if local_devices and not _is_cpu_devices(local_devices):
            return restore_q_host_spill_streaming(obj, consume=consume)
        return restore_q_host_spill(obj, consume=consume)
    if isinstance(obj, HostSpill):
        return restore_from_host(obj, consume=consume)
    return obj


def release_host_spill(obj) -> None:
    """Safely release a :class:`QDiskSpill`, :class:`QHostSpill`, :class:`HostSpill`, or live ``jax.Array``."""
    if obj is None:
        return
    if is_disk_spill(obj):
        obj.close(suppress_error=True, agree=False)
        return
    if isinstance(obj, QHostSpill):
        release_q_slice(obj, 0, int(obj.shape[0]))
        return
    if isinstance(obj, HostSpill):
        if isinstance(obj.shards, dict):
            freed = sum(int(getattr(b, "nbytes", 0)) for b in obj.shards.values())
        else:
            freed = sum(int(getattr(b, "nbytes", 0)) for _, b in obj.shards)
        obj.release()
        if freed >= _HOST_HEAP_TRIM_MIN_BYTES:
            _maybe_trim_host_heap(freed)
        return
    import jax
    if (isinstance(obj, jax.Array)
            and not isinstance(obj, jax.core.Tracer)
            and not obj.is_deleted()):
        obj.delete()


def _stream_q_disk_subtile_4d(
    spill,
    rs: int,
    S_mu: int,
    cs: int,
    S_nu: int,
    sharding_4d,
    *,
    consume: bool = False,
):
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D :class:`QDiskSpill` into 4D.

    Reads ONLY local rows ``[rs, rs + S_mu)`` via double-buffered async POSIX
    strip reads (strictly ``<= min(512 MiB, spill.max_stage_bytes)``) and
    agrees once on POSIX errors via ``spill.check_errors(agree=True)``.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    if nq == 0 or spill.closed or len(spill.local_shape) != 3:
        raise RuntimeError("stream_q_host_subtile_4d: QDiskSpill is empty, closed, or non-3D")
    local_devices = _ordered_local_devices(sharding_4d, list(spill.local_devices))
    local_rows_tot = int(spill.local_shape[1])
    local_cols_tot = int(spill.local_shape[2])
    r0 = int(rs)
    sm = int(S_mu)
    c0 = int(cs)
    sn = int(S_nu)
    r1 = r0 + sm
    c1 = c0 + sn
    if r0 < 0 or sm < 0 or r1 > local_rows_tot:
        raise IndexError(
            f"stream_q_host_subtile_4d rows [{r0}:{r1}) out of bounds for local_rows={local_rows_tot}"
        )
    if c0 < 0 or sn < 0 or c1 > local_cols_tot:
        raise IndexError(
            f"stream_q_host_subtile_4d cols [{c0}:{c1}) out of bounds for local_cols={local_cols_tot}"
        )

    mesh = getattr(sharding_4d, "mesh", None)
    px = _spec_axis_factor(mesh, sharding_4d.spec, 2) if mesh is not None else 1
    py = _spec_axis_factor(mesh, sharding_4d.spec, 3) if mesh is not None else 1
    global_shape = (1, nq, px * sm, py * sn)
    dt = np.dtype(spill.dtype)
    itemsize = int(dt.itemsize)
    n_loc_devs = max(1, len(local_devices))
    eff_cap = min(_pinned_burst_cap(), int(spill.max_stage_bytes))
    subtile_total_bytes = nq * sm * sn * itemsize * n_loc_devs
    full_row_bytes = max(1, local_cols_tot * itemsize)
    dev_strip_cap = max(itemsize, _double_buf_strip_cap(eff_cap) // n_loc_devs)
    read_strip_rows = max(1, min(max(1, sm), dev_strip_cap // full_row_bytes))

    if sm == 0 or sn == 0:
        j_dtype = jnp.dtype(dt)
        if mesh is not None:
            out = _get_stream_restore_zeros_fn(mesh, global_shape, j_dtype, sharding_4d)()
            jax.block_until_ready(out)
        else:
            out = restore_from_host(HostSpill(
                shape=global_shape,
                sharding=sharding_4d,
                shards=[(dev, np.empty((1, nq, sm, sn), dtype=dt, order="C")) for dev in local_devices],
            ))
        spill.check_errors(agree=True, stage="q_disk_spill.subtile_4d")
        if consume:
            spill.close(suppress_error=False, agree=True)
        return out

    tasks = [
        (q, r_rel, min(read_strip_rows, sm - r_rel))
        for q in range(nq)
        for r_rel in range(0, sm, read_strip_rows)
    ]

    if mesh is None or (_is_cpu_devices(local_devices) and subtile_total_bytes <= eff_cap):
        cats = {
            dev: np.empty((1, nq, sm, sn), dtype=dt, order="C")
            for dev in local_devices
        }
        cur_tok = None
        nxt_tok = None
        try:
            q0_t, r0_t, h0_t = tasks[0]
            cur_tok = spill.submit_read_strip(
                q0_t, (r0 + r0_t) * full_row_bytes, (1, h0_t, local_cols_tot),
            )
            for idx, (q, r_rel, h) in enumerate(tasks):
                if idx + 1 < len(tasks):
                    qn, rn, hn = tasks[idx + 1]
                    nxt_tok = spill.submit_read_strip(
                        qn, (r0 + rn) * full_row_bytes, (1, hn, local_cols_tot),
                    )
                else:
                    nxt_tok = None
                buf_map = spill.finish_read_strip(cur_tok, agree=False, raise_err=False)
                cur_tok = nxt_tok
                nxt_tok = None
                for dev in local_devices:
                    _parallel_copy_2d(
                        cats[dev][0, q, r_rel : r_rel + h, :],
                        buf_map[dev][0, :, c0:c1],
                    )
                del buf_map
                if consume and (r_rel + h) >= sm:
                    spill.release_slot(q)
        finally:
            for tok in (cur_tok, nxt_tok):
                if tok is not None:
                    try:
                        spill.finish_read_strip(tok, agree=False, raise_err=False)
                    except (OSError, RuntimeError):
                        pass
        spill.check_errors(agree=True, stage="q_disk_spill.subtile_4d")
        out = restore_from_host(
            HostSpill(
                shape=global_shape,
                sharding=sharding_4d,
                shards=[(dev, cats[dev]) for dev in local_devices],
            )
        )
        if consume:
            spill.close(suppress_error=False, agree=True)
        return out

    j_dtype = jnp.dtype(dt)
    out = _get_stream_restore_zeros_fn(mesh, global_shape, j_dtype, sharding_4d)()
    upd_4d_fn = _get_stream_restore_2d_strip_fn(
        mesh, sharding_4d, ndim=4, q_axis=1, row_axis=2, col_axis=3,
    )
    rep = NamedSharding(mesh, _P())
    col_chunk = max(1, min(sn, dev_strip_cap // max(1, itemsize)))
    prev_strip = None
    prev_stage_stack = None
    cur_stage_stack = None
    prev_done_q: int | None = None
    cur_tok = None
    nxt_tok = None
    step = 0
    try:
        q0_t, r0_t, h0_t = tasks[0]
        cur_tok = spill.submit_read_strip(
            q0_t, (r0 + r0_t) * full_row_bytes, (1, h0_t, local_cols_tot),
        )
        for idx, (q, r_rel, h) in enumerate(tasks):
            if idx + 1 < len(tasks):
                qn, rn, hn = tasks[idx + 1]
                nxt_tok = spill.submit_read_strip(
                    qn, (r0 + rn) * full_row_bytes, (1, hn, local_cols_tot),
                )
            else:
                nxt_tok = None
            buf_map = spill.finish_read_strip(cur_tok, agree=False, raise_err=False)
            cur_tok = nxt_tok
            nxt_tok = None
            q_dev = device_put_process_local_cached(np.int32(q), rep)
            r_dev = device_put_process_local_cached(np.int32(r_rel), rep)
            is_last_r = (r_rel + h >= sm)
            strip_cols = sn if (h * sn * itemsize <= dev_strip_cap) else col_chunk
            for c_rel in range(0, sn, strip_cols):
                w = min(strip_cols, sn - c_rel)
                c_src0 = c0 + c_rel
                c_src1 = c_src0 + w
                is_last_c = (c_rel + w >= sn)
                ping = step & 1
                cur_stage_stack = contextlib.ExitStack()
                local_pairs = []
                for dev_idx, dev in enumerate(local_devices):
                    view = buf_map[dev][:, :, c_src0:c_src1]
                    if view.flags.c_contiguous:
                        stage = view[None, ...]
                    else:
                        buf_3d = cur_stage_stack.enter_context(
                            _checkout_reusable_stage_buf(
                                (1, h, w), dt,
                                slot=ping * n_loc_devs + dev_idx,
                            )
                        )
                        _parallel_copy_2d(buf_3d[0], view[0])
                        stage = buf_3d[None, ...]
                    local_pairs.append((dev, stage))
                strip_global_shape = (1, 1, px * h, py * w)
                c_dev = device_put_process_local_cached(np.int32(c_rel), rep)
                strip_dev = put_local_device_shards(
                    strip_global_shape, sharding_4d, local_pairs,
                )
                try:
                    if prev_strip is not None:
                        jax.block_until_ready(out)
                        if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                            prev_strip.delete()
                        prev_strip = None
                        if prev_stage_stack is not None:
                            prev_stage_stack.close()
                            prev_stage_stack = None
                        if consume and prev_done_q is not None:
                            spill.release_slot(prev_done_q)
                            prev_done_q = None
                    out = upd_4d_fn(out, strip_dev, q_dev, r_dev, c_dev)
                    prev_strip = strip_dev
                    prev_stage_stack = cur_stage_stack
                    strip_dev = None
                    cur_stage_stack = None
                    if is_last_r and is_last_c:
                        prev_done_q = q
                    step += 1
                except BaseException:
                    if isinstance(strip_dev, jax.Array) and not strip_dev.is_deleted():
                        strip_dev.delete()
                    raise
            del buf_map
        if prev_strip is not None:
            jax.block_until_ready(out)
            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                prev_strip.delete()
            prev_strip = None
        if prev_stage_stack is not None:
            prev_stage_stack.close()
            prev_stage_stack = None
        if consume and prev_done_q is not None:
            spill.release_slot(prev_done_q)
            prev_done_q = None
    except BaseException:
        if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
            prev_strip.delete()
        if isinstance(out, jax.Array) and not out.is_deleted():
            out.delete()
        if cur_stage_stack is not None:
            cur_stage_stack.close()
        if prev_stage_stack is not None:
            prev_stage_stack.close()
        raise
    finally:
        for tok in (cur_tok, nxt_tok):
            if tok is not None:
                try:
                    spill.finish_read_strip(tok, agree=False, raise_err=False)
                except (OSError, RuntimeError):
                    pass
    spill.check_errors(agree=True, stage="q_disk_spill.subtile_4d")
    if consume:
        spill.close(suppress_error=False, agree=True)
    return out


def stream_q_host_row_slab_4d(
    spill: QHostSpill,
    slab_start: int,
    slab_rows: int,
    sharding_4d,
    *,
    consume: bool = False,
):
    """Stream local rows ``[slab_start, slab_start + slab_rows)`` from a 3D :class:`QHostSpill` or :class:`QDiskSpill` into 4D.

    Thin wrapper around :func:`stream_q_host_subtile_4d` covering all local columns.
    """
    if is_disk_spill(spill):
        nq = int(spill.shape[0])
        if nq == 0 or spill.closed or len(spill.local_shape) != 3:
            raise RuntimeError("MemoryPoleSource.read_row_slab: QDiskSpill is empty, closed, or non-3D")
        return _stream_q_disk_subtile_4d(
            spill,
            int(slab_start),
            int(slab_rows),
            0,
            int(spill.local_shape[2]),
            sharding_4d,
            consume=bool(consume),
        )
    nq = int(spill.shape[0])
    if nq == 0 or spill.q_shards[0] is None:
        raise RuntimeError("MemoryPoleSource.read_row_slab: QHostSpill is empty or released")
    sample = next(iter(spill.q_shards[0].values()))
    local_cols = int(sample.shape[2])
    return stream_q_host_subtile_4d(
        spill,
        int(slab_start),
        int(slab_rows),
        0,
        local_cols,
        sharding_4d,
        consume=bool(consume),
    )


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_zeros_fn(global_shape: tuple[int, ...], j_dtype, sharding_4d):
    import jax
    import jax.numpy as jnp

    def _mk_zeros():
        return jnp.zeros(global_shape, dtype=j_dtype)

    return jax.jit(_mk_zeros, out_shardings=sharding_4d)


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_upd_4d_fn(sharding_4d):
    import jax
    import jax.numpy as jnp

    def _upd_4d(dst, st, qi, ri, ci):
        return jax.lax.dynamic_update_slice(dst, st, (jnp.int32(0), qi, ri, ci))

    return jax.jit(_upd_4d, donate_argnums=(0,), out_shardings=sharding_4d)


def stream_q_host_subtile_4d(
    spill: QHostSpill,
    rs: int,
    S_mu: int,
    cs: int,
    S_nu: int,
    sharding_4d,
    *,
    consume: bool = False,
):
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D :class:`QHostSpill` or :class:`QDiskSpill` into 4D.

    Produces a ``(1, nq, px * S_mu, py * S_nu)`` device array on ``sharding_4d``
    with zero collectives.  Streams contiguous strips strictly
    ``<= _H2D_CHUNK_BYTES`` (512 MiB) with per-strip ``jax.block_until_ready``
    and explicit ``strip_dev.delete()`` so neither host RAM nor PJRT's pinned
    BFC pool spikes.  Pass ``consume=True`` ONLY on the final ``(b, c)`` tile.
    """
    if is_disk_spill(spill):
        return _stream_q_disk_subtile_4d(
            spill, int(rs), int(S_mu), int(cs), int(S_nu),
            sharding_4d, consume=bool(consume),
        )
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    if nq == 0 or spill.q_shards[0] is None:
        raise RuntimeError("stream_q_host_subtile_4d: QHostSpill is empty or released")
    for q in range(nq):
        if spill.q_shards[q] is None:
            raise RuntimeError(
                f"stream_q_host_subtile_4d: q={q} was already released from QHostSpill"
            )
    slot0_keys = list(spill.q_shards[0].keys())
    local_devices = _ordered_local_devices(sharding_4d, slot0_keys)
    q0_sample = spill.q_shards[0][local_devices[0]]
    local_rows_tot = int(q0_sample.shape[1])
    local_cols_tot = int(q0_sample.shape[2])
    r0 = int(rs)
    sm = int(S_mu)
    c0 = int(cs)
    sn = int(S_nu)
    r1 = r0 + sm
    c1 = c0 + sn
    if r0 < 0 or sm < 0 or r1 > local_rows_tot:
        raise IndexError(
            f"stream_q_host_subtile_4d rows [{r0}:{r1}) out of bounds for local_rows={local_rows_tot}"
        )
    if c0 < 0 or sn < 0 or c1 > local_cols_tot:
        raise IndexError(
            f"stream_q_host_subtile_4d cols [{c0}:{c1}) out of bounds for local_cols={local_cols_tot}"
        )

    mesh = getattr(sharding_4d, "mesh", None)
    px = _spec_axis_factor(mesh, sharding_4d.spec, 2) if mesh is not None else 1
    py = _spec_axis_factor(mesh, sharding_4d.spec, 3) if mesh is not None else 1
    global_shape = (1, nq, px * sm, py * sn)

    itemsize = int(np.dtype(q0_sample.dtype).itemsize)
    chunk_cap = _pinned_burst_cap()
    subtile_total_bytes = nq * sm * sn * itemsize

    if (mesh is None or _is_cpu_devices(local_devices)) and subtile_total_bytes <= chunk_cap:
        if nq > 1 and consume and len(local_devices) == 1:
            dev = local_devices[0]
            cat = np.empty((1, nq, sm, sn), dtype=q0_sample.dtype, order="C")
            _advise_hugepage(cat)
            for q in range(nq):
                _parallel_copy_2d(cat[0, q], spill.q_shards[q][dev][0, r0:r1, c0:c1])
                spill.q_shards[q] = None
            return restore_from_host(
                HostSpill(shape=global_shape, sharding=sharding_4d, shards=[(dev, cat)]))
        shards = []
        for dev in local_devices:
            parts = [spill.q_shards[q][dev][:, r0:r1, c0:c1] for q in range(nq)]
            arr_np = np.concatenate(parts, axis=0)[None, ...]
            shards.append((dev, np.ascontiguousarray(arr_np)))
        if consume:
            release_q_slice(spill, 0, nq)
        return restore_from_host(
            HostSpill(shape=global_shape, sharding=sharding_4d, shards=shards))

    j_dtype = jnp.dtype(q0_sample.dtype)
    if mesh is not None:
        zero_fn = _get_stream_restore_zeros_fn(mesh, global_shape, j_dtype, sharding_4d)
    else:
        zero_fn = _get_unmeshed_stream_zeros_fn(global_shape, j_dtype, sharding_4d)
    out = zero_fn()
    if sm == 0 or sn == 0:
        jax.block_until_ready(out)
        if consume:
            release_q_slice(spill, 0, nq)
        return out

    # 2-strip double-buffered H2D: each strip <= 256 MiB so 2 concurrent strips
    # stay strictly <= 512 MiB pinned ceiling while overlapping host pack + DMA.
    strip_cap = _double_buf_strip_cap(chunk_cap)
    row_bytes = max(1, sn * itemsize)
    if row_bytes <= strip_cap:
        strip_rows = max(1, min(sm, strip_cap // row_bytes))
        strip_cols = sn
    else:
        strip_rows = 1
        strip_cols = max(1, min(sn, strip_cap // max(1, itemsize)))
    if mesh is not None:
        upd_4d_fn = _get_stream_restore_2d_strip_fn(
            mesh, sharding_4d, ndim=4, q_axis=1, row_axis=2, col_axis=3)
        rep = NamedSharding(mesh, _P())
        def _put_idx(val: int):
            return device_put_process_local_cached(np.int32(val), rep)
    else:
        upd_4d_fn = _get_unmeshed_stream_upd_4d_fn(sharding_4d)
        _idx_dev = local_devices[0]
        def _put_idx(val: int):
            return jax.device_put(np.int32(val), _idx_dev)
    prev_strip = None
    prev_stage_stack = None
    cur_stage_stack = None
    prev_done_q: int | None = None
    step = 0
    n_loc_devs = len(local_devices)
    try:
        for q in range(nq):
            slot = spill.q_shards[q]
            q_dev = _put_idx(q)
            for r_rel in range(0, sm, strip_rows):
                h = min(strip_rows, sm - r_rel)
                r_src0 = r0 + r_rel
                r_src1 = r_src0 + h
                r_dev = _put_idx(r_rel)
                is_last_r = (r_rel + h >= sm)
                for c_rel in range(0, sn, strip_cols):
                    w = min(strip_cols, sn - c_rel)
                    c_src0 = c0 + c_rel
                    c_src1 = c_src0 + w
                    is_last_c = (c_rel + w >= sn)
                    ping = step & 1
                    cur_stage_stack = contextlib.ExitStack()
                    local_pairs = []
                    for dev_idx, dev in enumerate(local_devices):
                        view = slot[dev][:, r_src0:r_src1, c_src0:c_src1]
                        if view.flags.c_contiguous:
                            stage = view[None, ...]
                        else:
                            buf_3d = cur_stage_stack.enter_context(
                                _checkout_reusable_stage_buf(
                                    (1, h, w), q0_sample.dtype,
                                    slot=ping * n_loc_devs + dev_idx,
                                )
                            )
                            _parallel_copy_2d(buf_3d[0], view[0])
                            stage = buf_3d[None, ...]
                        local_pairs.append((dev, stage))
                    strip_global_shape = (1, 1, px * h, py * w)
                    c_dev = _put_idx(c_rel)
                    strip_dev = put_local_device_shards(
                        strip_global_shape, sharding_4d, local_pairs)
                    try:
                        if prev_strip is not None:
                            jax.block_until_ready(out)
                            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                                prev_strip.delete()
                            prev_strip = None
                            if prev_stage_stack is not None:
                                prev_stage_stack.close()
                                prev_stage_stack = None
                            if consume and prev_done_q is not None:
                                release_q_slice(spill, prev_done_q, prev_done_q + 1)
                                prev_done_q = None
                        out = upd_4d_fn(out, strip_dev, q_dev, r_dev, c_dev)
                        prev_strip = strip_dev
                        prev_stage_stack = cur_stage_stack
                        strip_dev = None
                        cur_stage_stack = None
                        if is_last_r and is_last_c:
                            prev_done_q = q
                        step += 1
                    except BaseException:
                        if isinstance(strip_dev, jax.Array) and not strip_dev.is_deleted():
                            strip_dev.delete()
                        raise
        if prev_strip is not None:
            jax.block_until_ready(out)
            if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
                prev_strip.delete()
            prev_strip = None
        if prev_stage_stack is not None:
            prev_stage_stack.close()
            prev_stage_stack = None
        if consume and prev_done_q is not None:
            release_q_slice(spill, prev_done_q, prev_done_q + 1)
            prev_done_q = None
    except BaseException:
        if isinstance(prev_strip, jax.Array) and not prev_strip.is_deleted():
            prev_strip.delete()
        if isinstance(out, jax.Array) and not out.is_deleted():
            out.delete()
        if cur_stage_stack is not None:
            cur_stage_stack.close()
        if prev_stage_stack is not None:
            prev_stage_stack.close()
        raise
    return out


def write_q_host_subtile(
    spill: QHostSpill,
    arr_sub,
    rs: int,
    rlo: int,
    rhi: int,
    cs: int,
    clo: int,
    chi: int,
    *,
    q0: int = 0,
    delete: bool = False,
) -> None:
    """Copy live ``[rlo:rhi, clo:chi]`` of a 3D sub-tile into writable ``spill.q_shards``.

    Writes ``arr_sub[:, rlo:rhi, clo:chi]`` (shape ``(n_q_sub, px*S_mu, py*S_nu)``)
    into ``spill.q_shards[q0 + iq][dev][:, rs+rlo:rs+rhi, cs+clo:cs+chi]`` in
    device-sliced strips strictly ``<= _H2D_CHUNK_BYTES`` (512 MiB), never
    triggering a monolithic D2H transfer or mutating a read-only PJRT view.
    """
    import numpy as np

    _assert_leading_q_unsharded(spill.sharding)
    _assert_leading_q_unsharded(arr_sub.sharding)
    if len(spill.shape) != 3 or int(arr_sub.ndim) != 3:
        raise ValueError(
            f"write_q_host_subtile requires 3D spill and arr_sub; got {spill.shape} and {arr_sub.shape}"
        )
    q0_i = int(q0)
    nq_sub = int(arr_sub.shape[0])
    if q0_i < 0 or q0_i + nq_sub > int(spill.shape[0]):
        raise IndexError(
            f"write_q_host_subtile q=[{q0_i}:{q0_i + nq_sub}) out of bounds for nq={spill.shape[0]}"
        )
    if np.dtype(arr_sub.dtype) != np.dtype(spill.dtype):
        raise ValueError(
            f"write_q_host_subtile dtype {np.dtype(arr_sub.dtype)} != {np.dtype(spill.dtype)}"
        )

    shards = arr_sub.addressable_shards
    if not shards:
        if delete and hasattr(arr_sub, "delete") and not arr_sub.is_deleted():
            arr_sub.delete()
        return

    sh = spill.sharding
    if hasattr(sh, "shard_shape"):
        local_full_shape = tuple(int(s) for s in sh.shard_shape(spill.shape))
    else:
        mesh = getattr(sh, "mesh", None)
        spec = getattr(sh, "spec", None)
        local_full_shape = tuple(
            int(spill.shape[ax]) // (_spec_axis_factor(mesh, spec, ax) if mesh is not None else 1)
            for ax in range(3)
        )
    mu_loc = local_full_shape[1]
    nu_loc = local_full_shape[2]
    s_mu = int(shards[0].data.shape[1])
    s_nu = int(shards[0].data.shape[2])

    rs_i, rlo_i, rhi_i = int(rs), int(rlo), int(rhi)
    cs_i, clo_i, chi_i = int(cs), int(clo), int(chi)
    if not (0 <= rlo_i <= rhi_i <= s_mu):
        raise IndexError(
            f"write_q_host_subtile row live [{rlo_i}:{rhi_i}) out of bounds for S_mu={s_mu}"
        )
    if not (0 <= clo_i <= chi_i <= s_nu):
        raise IndexError(
            f"write_q_host_subtile col live [{clo_i}:{chi_i}) out of bounds for S_nu={s_nu}"
        )
    dst_r0, dst_r1 = rs_i + rlo_i, rs_i + rhi_i
    dst_c0, dst_c1 = cs_i + clo_i, cs_i + chi_i
    if not (0 <= dst_r0 <= dst_r1 <= mu_loc):
        raise IndexError(
            f"write_q_host_subtile dest rows [{dst_r0}:{dst_r1}) out of bounds for mu_loc={mu_loc}"
        )
    if not (0 <= dst_c0 <= dst_c1 <= nu_loc):
        raise IndexError(
            f"write_q_host_subtile dest cols [{dst_c0}:{dst_c1}) out of bounds for nu_loc={nu_loc}"
        )

    local_devices = [shard.device for shard in shards]
    dt = np.dtype(spill.dtype)
    disk_mode = is_disk_spill(spill)
    if not disk_mode:
        for iq in range(nq_sub):
            q_idx = q0_i + iq
            slot = spill.q_shards[q_idx]
            if slot is None:
                new_slot = {}
                for dev in local_devices:
                    buf = np.empty((1, mu_loc, nu_loc), dtype=dt, order="C")
                    _advise_hugepage(buf)
                    new_slot[dev] = buf
                spill.q_shards[q_idx] = new_slot
            else:
                for dev in local_devices:
                    buf = slot.get(dev)
                    if buf is None:
                        new_buf = np.empty((1, mu_loc, nu_loc), dtype=dt, order="C")
                        _advise_hugepage(new_buf)
                        slot[dev] = new_buf
                    elif not buf.flags.writeable:
                        cp = np.empty(buf.shape, dtype=dt, order="C")
                        _advise_hugepage(cp)
                        _parallel_copy_2d(cp, buf)
                        slot[dev] = cp

    nr = rhi_i - rlo_i
    nc = chi_i - clo_i
    if nq_sub == 0 or nr == 0 or nc == 0:
        if delete and hasattr(arr_sub, "delete") and not arr_sub.is_deleted():
            arr_sub.delete()
        return

    is_cpu = _is_cpu_array(arr_sub)
    itemsize = int(dt.itemsize)
    chunk_cap = min(_pinned_burst_cap(), int(spill.max_stage_bytes)) if disk_mode else _pinned_burst_cap()
    total_live_bytes = nq_sub * nr * nc * itemsize

    if is_cpu and total_live_bytes <= chunk_cap:
        from file_io.slab_io import detach_host_array
        for shard in shards:
            dev = shard.device
            raw = np.asarray(shard.data)
            for iq in range(nq_sub):
                if disk_mode:
                    blk_c = detach_host_array(raw[iq, rlo_i:rhi_i, clo_i:chi_i], dt, is_cpu=True)
                    spill.put_subtile_async(q0_i + iq, dev, dst_r0, dst_c0, blk_c)
                else:
                    _parallel_copy_2d(
                        spill.q_shards[q0_i + iq][dev][0, dst_r0:dst_r1, dst_c0:dst_c1],
                        raw[iq, rlo_i:rhi_i, clo_i:chi_i],
                    )
    else:
        strip_cap = _double_buf_strip_cap(chunk_cap)
        row_bytes = max(1, nc * itemsize)
        if row_bytes <= strip_cap:
            strip_rows = max(1, min(nr, strip_cap // row_bytes))
            strip_cols = nc
        else:
            strip_rows = 1
            strip_cols = max(1, min(nc, strip_cap // max(1, itemsize)))
        tasks = [
            (
                iq,
                rlo_i + r_off,
                min(strip_rows, nr - r_off),
                clo_i + c_off,
                min(strip_cols, nc - c_off),
                dst_r0 + r_off,
                dst_c0 + c_off,
            )
            for iq in range(nq_sub)
            for r_off in range(0, nr, strip_rows)
            for c_off in range(0, nc, strip_cols)
        ]

        def _launch_strip(task):
            iq_t, src_r, h, src_c, w, tgt_r0, tgt_c0 = task
            subs_t = []
            try:
                for shard in shards:
                    sub = _dynamic_slice_subtile_3d(shard.data, iq_t, src_r, h, src_c, w)
                    if hasattr(sub, "copy_to_host_async"):
                        sub.copy_to_host_async()
                    subs_t.append((shard.device, sub))
            except BaseException:
                for _, sub in subs_t:
                    if hasattr(sub, "delete") and not sub.is_deleted():
                        sub.delete()
                raise
            return (iq_t, tgt_r0, tgt_r0 + h, tgt_c0, tgt_c0 + w, subs_t)

        cur_pkg = None
        nxt_pkg = None
        try:
            cur_pkg = _launch_strip(tasks[0])
            for idx in range(len(tasks)):
                if idx + 1 < len(tasks):
                    nxt_pkg = _launch_strip(tasks[idx + 1])
                else:
                    nxt_pkg = None
                iq_c, tr0, tr1, tc0, tc1, subs_c = cur_pkg
                if disk_mode:
                    from file_io.slab_io import detach_host_array
                    for dev, sub in subs_c:
                        blk_c = detach_host_array(np.asarray(sub)[0], dt, is_cpu=is_cpu)
                        spill.put_subtile_async(q0_i + iq_c, dev, tr0, tc0, blk_c)
                else:
                    slot = spill.q_shards[q0_i + iq_c]
                    for dev, sub in subs_c:
                        _parallel_copy_2d(
                            slot[dev][0, tr0:tr1, tc0:tc1],
                            np.asarray(sub)[0],
                        )
                for _, sub in subs_c:
                    if hasattr(sub, "delete") and not sub.is_deleted():
                        sub.delete()
                cur_pkg = nxt_pkg
                nxt_pkg = None
        finally:
            for pkg in (cur_pkg, nxt_pkg):
                if pkg is not None:
                    for _, sub in pkg[5]:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()

    if delete and hasattr(arr_sub, "delete") and not arr_sub.is_deleted():
        arr_sub.delete()


def replicate_to_mesh(host_array, mesh):
    """A host array every rank already holds → a REPLICATED global array.

    The fully-replicated case of :func:`device_put_process_local`, and the
    third of the three call sites its header names.  No communication: each
    rank declares its identical copy as the replica on its own device.  Use
    it on anything produced by :func:`psum_replicate` or
    :func:`gather_indexed_blocks` before mixing it with a driver's global
    arrays — ``jnp.asarray`` would make a *single-device* array instead,
    which is indistinguishable from the right thing at P=1 and an
    operand-sharding error at P>1.

    Correctness precondition: the input must be bit-identical on every rank.
    Both producers above satisfy that by construction (a psum and an
    all-gather are rank-invariant).
    """
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    if process_count() <= 1:
        return jnp.asarray(host_array)
    spec = P(*([None] * len(np.shape(host_array))))
    return device_put_process_local(host_array, NamedSharding(mesh, spec))


# ---------------------------------------------------------------------------
# Reductions and gathers over PROCESSES
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=32)
def _transpose_xy_jit(ndim: int, mesh, is_bool: bool = False):
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P

    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"transpose_xy: mesh {dict(mesh.shape)} is not square")
    spec = P(*((None,) * (int(ndim) - 2)), "x", "y")
    sh = NamedSharding(mesh, spec)
    sm = shard_map(
        lambda t: to_transpose_partner(jnp.swapaxes(t, -1, -2), p),
        mesh=mesh, in_specs=spec, out_specs=spec,
    )
    if is_bool:
        def _run_bool(x):
            return sm(x.astype(jnp.uint8)).astype(jnp.bool_)
        return jax.jit(_run_bool, out_shardings=sh)
    return jax.jit(sm, out_shardings=sh)


def transpose_xy(x, mesh):
    """``swapaxes(x, -1, -2)`` of ``x`` sharded ``P(..., 'x', 'y')`` on the square mesh.

    Each rank transposes its tile in place and sends it to its transpose
    partner, rank (i, j) -> (j, i): ONE collective permute of one tile, so
    per-rank bytes fall as 1/P.  A GSPMD ``swapaxes`` on this layout
    all-gathers the (μ, ν) slices instead (GN-PPM fit and tail masks, CrI3
    16x16 P64: 16.65 GB of replicated masks).  ``mesh=None`` is an unsharded
    (μ, ν) pair: the local transpose.  Traceable under ``jit``; values are
    moved, never recomputed.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    if mesh is None:
        return jnp.swapaxes(x, -1, -2)
    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"transpose_xy: mesh {dict(mesh.shape)} is not square")
    if isinstance(x, jax.core.Tracer):
        if x.dtype == jnp.bool_:      # collectives move bytes, not predicates
            return transpose_xy(x.astype(jnp.uint8), mesh).astype(jnp.bool_)
        from jax import shard_map
        spec = P(*((None,) * (x.ndim - 2)), "x", "y")
        return shard_map(
            lambda t: to_transpose_partner(jnp.swapaxes(t, -1, -2), p),
            mesh=mesh, in_specs=spec, out_specs=spec)(x)
    return _transpose_xy_jit(int(x.ndim), mesh, bool(x.dtype == jnp.bool_))(x)


def to_transpose_partner(t, p: int):
    """Inside a ``shard_map`` over the square ``('x', 'y')`` mesh: rank (i, j)'s block to rank (j, i).

    One collective permute of this rank's block, no arithmetic; the body of
    :func:`transpose_xy` and of any kernel that needs an operand's other
    face (a block held ``[.., a_X, b_Y]`` arrives as the partner's
    ``[.., a_Y, b_X]``)."""
    import jax
    import jax.numpy as jnp

    p_i = int(p)
    if p_i <= 0:
        raise ValueError(f"to_transpose_partner: p must be >= 1, got {p_i}")
    if p_i == 1:
        try:
            px = int(jax.lax.axis_size("x"))
            py = int(jax.lax.axis_size("y"))
        except (NameError, ValueError, KeyError):
            px = py = 1
        if px != py or px != 1:
            raise ValueError(
                f"to_transpose_partner requires a square ('x', 'y') mesh matching p={p_i}; "
                f"got px={px}, py={py}"
            )
        return t
    px = int(jax.lax.axis_size("x"))
    py = int(jax.lax.axis_size("y"))
    if px != py or px != p_i:
        raise ValueError(
            f"to_transpose_partner requires a square ('x', 'y') mesh matching p={p_i}; "
            f"got px={px}, py={py}"
        )
    # Off-diagonal pairs only; a diagonal rank IS its own partner and keeps
    # its block.  A self pair is not free: RCCL executes it as a 0.50 ms copy
    # of a 24.9 MB block on MI250X (P4 Fe W tile; 0.065 ms as this select,
    # comm7 lane 2026-10-16), against 0.59-0.74 ms for the real exchange.
    # The select fuses into the consumer; ranks still meet in one permute.
    perm = [(i * p_i + j, j * p_i + i) for i in range(p_i) for j in range(p_i) if i != j]
    moved = jax.lax.ppermute(t, ("x", "y"), perm)
    on_diagonal = jax.lax.axis_index("x") == jax.lax.axis_index("y")
    return jnp.where(on_diagonal, t, moved)


def xy_tile_mesh(x):
    """The mesh of ``x`` when its last two axes are sharded ``('x', 'y')``, else ``None``.

    The static argument :func:`transpose_xy` wants, read from a concrete
    array before a ``jit`` boundary; refuses any other sharding of (μ, ν).
    """
    from jax.sharding import NamedSharding
    sh = getattr(x, "sharding", None)
    if not isinstance(sh, NamedSharding):
        return None
    spec = tuple(sh.spec) + (None,) * (x.ndim - len(tuple(sh.spec)))
    if spec[-2:] == ("x", "y"):
        return sh.mesh
    if spec[-2:] == (None, None) or sh.mesh.size == 1:
        return None
    raise ValueError(f"xy_tile_mesh: (mu, nu) sharded {spec[-2:]}, want ('x', 'y') or none")


def psum_replicate(local_np, mesh):
    """Per-rank partial → the summed whole, on every rank.  ONE psum.

    ``local_np`` is this rank's partial (any shape); the return is the
    element-wise sum over ranks, as a host array identical on all of them.
    Cost is exactly one all-reduce of ``local_np.nbytes``.

    Mechanism: the per-rank partials are declared as the shards of a
    ``(world, *shape)`` global array via
    ``make_array_from_single_device_arrays`` (a metadata operation — no data
    moves), then a ``shard_map`` body whose only op is ``lax.psum`` reduces
    them.  Spelling it as an explicit psum instead of ``jnp.sum(axis=0)``
    keeps the optimized HLO to a single ``all-reduce`` with no
    reduce-scatter/all-gather pair, which is what the communication audit
    checks.

    P=1 short-circuits to the identity: no mesh, no collective, and therefore
    bit-identical to a serial accumulation.

    Reading a timer wrapped around this: a collective cannot complete before
    the LAST rank arrives, so a rank-0 measurement is (rank-0 idle waiting for
    the slowest peer) + (the actual reduce, microseconds).  It is a
    load-imbalance meter, not a bandwidth meter — do not read a large value as
    "the network is slow".
    """
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    world = process_count()
    if world <= 1:
        return np.asarray(local_np)
    if int(jax.local_device_count()) != 1:
        raise RuntimeError(
            f"psum_replicate assumes one addressable device per process; "
            f"this process has {int(jax.local_device_count())}.")
    if int(mesh.devices.size) != world:
        raise RuntimeError(
            f"mesh has {int(mesh.devices.size)} devices but there are "
            f"{world} processes; they must match for a process-partial psum.")

    shape = tuple(int(s) for s in np.shape(local_np))
    sharding = NamedSharding(mesh, P(tuple(mesh.axis_names),
                                     *((None,) * len(shape))))
    local_dev = jax.device_put(np.asarray(local_np)[None],
                               jax.local_devices()[0])
    g = jax.make_array_from_single_device_arrays(
        (world,) + shape, sharding, [local_dev])
    return np.asarray(_psum_kernel(len(shape), mesh)(g))


_PSUM_KERNELS: dict = {}


def _psum_kernel(ndim: int, mesh):
    """Cached ``jit(shard_map(psum))`` — one compile per (rank, mesh).

    Built once and memoised because the QSGW loop calls the V_H kernel every
    SC iteration; a fresh closure per call would retrace and recompile the
    reduction each time, and per-rank compiles are the documented dominant
    startup cost of this code base.

    ``id(mesh)`` is safe as a key here (and everywhere else in the tree that
    uses it — isdf/core's five kernel caches do the same): the CACHED VALUE
    closes over ``mesh`` through the shard_map, so the Mesh object cannot be
    collected while its entry lives and its id cannot be recycled underneath
    us.  The failure mode is therefore a redundant compile on a second, equal
    Mesh object — never a stale hit.  Use ``distrib_la.mesh_key`` instead
    wherever the cached value does NOT retain the mesh.
    """
    from functools import partial

    import jax
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    key = (int(ndim), _stream_mesh_key(mesh))
    fn = _PSUM_KERNELS.get(key)
    if fn is None:
        rest = (None,) * int(ndim)
        axes = tuple(mesh.axis_names)

        @partial(shard_map, mesh=mesh, in_specs=(P(axes, *rest),),
                 out_specs=P(*rest), check_vma=False)
        def _body(x):
            # Rank-order sum (lxkit.ordered_psum): the library all-reduce's order
            # follows the GCD placement (det lane 2026-10-16: the exact Hartree's rho).
            return ordered_psum(x[0], axes)

        fn = jax.jit(_body)
        _PSUM_KERNELS[key] = fn
    return fn


def all_gather_processes(x, *, tiled: bool = False):
    """Every process's ``x`` → the ``(world, *x.shape)`` host array on all.

    THE wrapper for ``jax.experimental.multihost_utils.process_allgather``,
    which six sites in this tree hand-rolled with their own ``device_put`` and
    their own ``np.asarray``.  Two things it fixes for all of them:

    * the operand is placed on **this process's own** device
      (``jax.local_devices()[0]``), never ``jax.devices()[0]``;
    * P=1 never touches jax at all, so a single-process run of a distributed
      routine is bit-identical to the serial one and cannot be perturbed by a
      backend that is not up yet.

    ``tiled=False`` stacks (leading axis = process index); ``tiled=True``
    concatenates along axis 0, as in the underlying call.

    A host record whose gathered bytes fit :data:`_HOST_GATHER_BYTES` (budgets,
    host names, receipts, plan digests) goes through the distributed host
    control store, byte-exact and without a device program; larger host
    arrays and every ``jax.Array`` take the device all-gather.
    """
    import numpy as np

    if process_count() <= 1:
        arr = np.asarray(x)
        return arr if tiled else arr[None]
    import jax
    from jax.experimental import multihost_utils as _mh

    # Rank-uniform routing rule based solely on total gathered bytes (never split
    # ranks by isinstance(x, jax.Array) vs np.ndarray, which could send one rank to
    # _host_gather and another to NCCL process_allgather).  Preserve tracer safety.
    if isinstance(x, jax.core.Tracer):
        return _mh.process_allgather(x, tiled=tiled)
    is_jax_arr = isinstance(x, jax.Array)
    if is_jax_arr:
        nbytes = int(x.nbytes)
    else:
        arr = np.asarray(x)
        nbytes = int(arr.nbytes)
    world = int(process_count())
    if nbytes * world <= _host_gather_limit(world):
        arr_h = np.asarray(x) if is_jax_arr else arr
        return _host_gather(arr_h, tiled)
    if not is_jax_arr:
        x = jax.device_put(arr, jax.local_devices()[0])
    return np.asarray(_mh.process_allgather(x, tiled=tiled))


#: Base gathered-byte floor for small host-control-store gathers; scales with
#: ``world`` via :func:`_host_gather_limit` so per-rank metadata (up to 4 KiB)
#: never spills to NCCL/JIT at high rank counts (e.g. 2.25 MiB at P=576).
_HOST_GATHER_BYTES = 1 << 16
_HOST_GATHER_PER_RANK_BYTES = 4096
_HOST_GATHER_OCCURRENCE = itertools.count()


def _host_gather_limit(world: int | None = None) -> int:
    """Total gathered bytes routed through the host control store for ``world`` ranks."""
    w = int(process_count()) if world is None else int(world)
    return max(int(_HOST_GATHER_BYTES), int(_HOST_GATHER_PER_RANK_BYTES) * max(1, w))


_HOST_GATHER_HEADER_BYTES = 8


def _host_gather_dtype_hash(dt) -> int:
    """Deterministic 32-bit cross-process dtype fingerprint for :func:`_host_gather`."""
    import zlib

    tag = f"{dt.str}:{dt.descr!r}".encode("utf-8")
    return int(zlib.crc32(tag) & 0xFFFFFFFF)


def _host_gather(arr, tiled):
    """Every rank's equal-shape host ``arr`` through the host control store.

    Prepends an 8-byte ``(dtype_hash, nbytes)`` header per rank inside
    :func:`reduce_bytes_to_all` and verifies all ranks published identical
    ``(dtype_hash, nbytes)`` before concatenation so any rank-divergent
    collective fails immediately with ``GATE host-gather-mismatch`` instead
    of reshaping or silently corrupting unrelated data.
    """
    import struct
    import numpy as np
    from ffi.common.broadcast import reduce_bytes_to_all

    world = int(process_count())
    key = f"lorrax/host-gather/v1/{next(_HOST_GATHER_OCCURRENCE)}"
    dt = np.dtype(arr.dtype)
    dhash = _host_gather_dtype_hash(dt)
    nbytes = int(arr.nbytes)
    header = np.frombuffer(
        struct.pack("<II", dhash, nbytes), dtype=np.uint8,
    )
    body = np.frombuffer(arr.tobytes(), dtype=np.uint8)
    framed = np.concatenate((header, body))

    def _reduce_checked(records):
        if not records:
            return np.empty((0,), dtype=np.uint8)
        first = records[0]
        if int(first.nbytes) < _HOST_GATHER_HEADER_BYTES:
            raise RuntimeError(
                f"GATE host-gather-mismatch: truncated header ({int(first.nbytes)} B) for {key}"
            )
        exp_hash, exp_nb = struct.unpack("<II", first[:_HOST_GATHER_HEADER_BYTES].tobytes())
        payloads = []
        for rank_i, rec in enumerate(records):
            if int(rec.nbytes) < _HOST_GATHER_HEADER_BYTES:
                raise RuntimeError(
                    f"GATE host-gather-mismatch: rank {rank_i} sent truncated header "
                    f"({int(rec.nbytes)} B) for {key}"
                )
            r_hash, r_nb = struct.unpack("<II", rec[:_HOST_GATHER_HEADER_BYTES].tobytes())
            r_body_nb = int(rec.nbytes) - _HOST_GATHER_HEADER_BYTES
            if r_hash != exp_hash or r_nb != exp_nb or r_body_nb != exp_nb:
                raise RuntimeError(
                    f"GATE host-gather-mismatch: rank {rank_i} sent "
                    f"(dtype_hash=0x{r_hash:08x}, nbytes={r_nb}, body={r_body_nb}) != "
                    f"rank 0 (dtype_hash=0x{exp_hash:08x}, nbytes={exp_nb}) for {key}"
                )
            payloads.append(rec[_HOST_GATHER_HEADER_BYTES:])
        return np.concatenate(payloads) if payloads else np.empty((0,), dtype=np.uint8)

    try:
        raw = reduce_bytes_to_all(
            framed,
            key=key,
            reduce=_reduce_checked,
            max_bytes=_host_gather_limit(world) + _HOST_GATHER_HEADER_BYTES * max(1, world),
        )
    except RuntimeError as exc:
        msg = str(exc)
        if "ranks published sizes" in msg and "GATE host-gather-mismatch" not in msg:
            raise RuntimeError(f"GATE host-gather-mismatch: {msg}") from exc
        raise
    expected_total = world * nbytes
    if int(raw.nbytes) != expected_total:
        raise RuntimeError(
            f"GATE host-gather-mismatch: gathered {int(raw.nbytes)} B != expected "
            f"{expected_total} B (world={world}, nbytes={nbytes}, dtype={dt}) for {key}"
        )
    out = raw.view(dt).reshape((world,) + arr.shape)
    return out.reshape((-1,) + arr.shape[1:]) if tiled else out


_PROCESS_BROADCAST_MESH: dict[tuple[int, tuple[int, ...]], Any] = {}


def _process_broadcast_mesh(world: int):
    """Cached 1D process mesh for :func:`broadcast_from_process` and :func:`gather_contiguous_processes`."""
    import jax
    import numpy as np
    from jax.sharding import Mesh

    devs = jax.devices()
    key = (int(world), tuple(int(d.id) for d in devs))
    mesh = _PROCESS_BROADCAST_MESH.get(key)
    if mesh is None:
        mesh = Mesh(np.asarray(devs), ("processes",))
        _PROCESS_BROADCAST_MESH[key] = mesh
    return mesh


def broadcast_from_process(x, *, src_rank: int = 0, mesh=None):
    """Broadcast ``src_rank``'s array ``x`` to every process (host ndarray, ``O(x.nbytes)``).

    Every rank passes an array with identical shape and dtype (non-source ranks'
    values are ignored; only ``src_rank`` contributes).  Memory per rank is
    ``O(x.nbytes)`` — independent of process count ``P``.  At ``P == 1`` this
    short-circuits to ``np.asarray(x)`` with zero JAX work.
    """
    import numpy as np

    rank, world = process_rank_world()
    if world <= 1:
        return np.asarray(x)
    src = int(src_rank)
    if not (0 <= src < world):
        raise ValueError(
            f"broadcast_from_process: src_rank={src} out of [0, {world})")
    arr = np.asarray(x)
    is_bool = (arr.dtype == np.bool_)
    contrib_src = arr.astype(np.uint8, copy=False) if is_bool else arr
    contrib = contrib_src if rank == src else np.zeros_like(contrib_src)
    import jax
    if int(jax.local_device_count()) == 1:
        bcast_mesh = (
            mesh if (mesh is not None and int(mesh.devices.size) == world)
            else _process_broadcast_mesh(world)
        )
        out = psum_replicate(contrib, bcast_mesh)
        return out.astype(np.bool_) if is_bool else out
    from jax.experimental import multihost_utils as _mh
    return np.asarray(_mh.broadcast_one_to_all(arr, is_source=(rank == src)))


def gather_contiguous_processes(local_arr, n_total: int, *, mesh=None):
    """Gather ``n_total`` contiguous-block items partitioned across processes.

    Matches the rank partition ``per_rank = ceil(n_total / P)``,
    ``lo = min(rank * per_rank, n_total)``, ``hi = min(lo + per_rank, n_total)``.

    * ``P == 1``: returns ``np.asarray(local_arr)[:n_total]`` (no collective).
    * ``1 < P <= n_total``: pads trailing ranks to ``per_rank`` if needed and
      runs one :func:`all_gather_processes` (memory ``< 2 * n_total``).
    * ``P > n_total``: active ranks ``0 .. n_total - 1`` each own one item
      (``local_arr[0]``); broadcasts each slot via :func:`broadcast_from_process`
      into a preallocated ``(n_total, *item_shape)`` host array so memory scales
      strictly with ``O(n_total)`` (``O(1)`` per collective), never ``O(P)``.
    """
    import numpy as np

    n_tot = int(n_total)
    item_shape = tuple(int(s) for s in local_arr.shape[1:])
    dtype = np.dtype(local_arr.dtype)
    if n_tot <= 0:
        return np.zeros((0,) + item_shape, dtype=dtype)

    rank, world = process_rank_world()
    if world <= 1:
        return np.asarray(local_arr)[:n_tot]

    if world > n_tot:
        bcast_mesh = mesh
        if bcast_mesh is None or int(bcast_mesh.devices.size) != world:
            import jax
            if int(jax.local_device_count()) == 1:
                bcast_mesh = _process_broadcast_mesh(world)
        out = np.empty((n_tot,) + item_shape, dtype=dtype)
        zeros = np.zeros(item_shape, dtype=dtype)
        own = np.asarray(local_arr[0], dtype=dtype) if rank < n_tot else None
        for src in range(n_tot):
            out[src] = broadcast_from_process(
                own if rank == src else zeros, src_rank=src, mesh=bcast_mesh)
        return out

    per_rank = (n_tot + world - 1) // world
    local_arr = np.asarray(local_arr)
    n_loc = int(local_arr.shape[0])
    if n_loc < per_rank:
        pad_w = per_rank - n_loc
        pad_spec = ((0, pad_w),) + ((0, 0),) * len(item_shape)
        local_arr = np.pad(local_arr, pad_spec)
    elif n_loc > per_rank:
        local_arr = local_arr[:per_rank]
    return np.asarray(all_gather_processes(local_arr, tiled=True))[:n_tot]


def gather_to_host(x):
    """ONE global ``jax.Array`` → the full host array, on every process.

    The OTHER gather, and keeping it apart from :func:`all_gather_processes`
    is the whole point:

    * :func:`all_gather_processes` — every process holds a DIFFERENT
      process-local value; stack or concatenate them.
    * this one — there is a single logical array, and the question is only
      whether this process happens to hold all of it.

    Getting that branch wrong is SILENT.  ``jax.device_get`` raises on an
    array whose shards live on other processes, so that direction is loud.
    The other direction is not: ``process_allgather(tiled=True)`` on a
    FULLY-ADDRESSABLE (replicated, or single-process) array concatenates each
    process's complete copy and MULTIPLIES THE LEADING AXIS BY P — e.g.
    ``eps_c (144, ·) → (2304, ·)`` at P=16, a plausible array of the wrong
    shape (``bse/exciton_bands.py:117-119`` documents having been bitten).

    ``is_fully_addressable`` is a GLOBAL property — identical on every
    process — so the branch keeps the collective in lockstep.  Five wrapper
    functions in this tree hand-roll this, four of them naming another in
    their own docstring, and they disagree on ``tiled``; this is the one they
    should call.

    THREE ARMS, NOT TWO — and the middle one is the whole point.
    ``is_fully_replicated`` and ``is_fully_addressable`` are DIFFERENT
    predicates and a two-arm version gets replicated arrays wrong.  jax's own
    ``Array`` docstring says it: *"fully replicated is not equal to fully
    addressable; a fully replicated array can span multiple hosts."*  A
    ``P()``-sharded array at P=64 has 64 devices in its sharding and 1
    addressable, so ``is_fully_addressable`` is **False** — measured, in this
    tree, by ``bse/exciton_bands.py``'s own log line:

        [dist] evs sharding=NamedSharding(mesh=Mesh('x': 8, 'y': 8),
               spec=P(), ...), fully_addressable=False        (job 7882507)

    A two-arm version therefore pushed every replicated array through a
    collective it does not need.  That is wasted communication at best, and at
    worst a refusal: under ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`` it took
    down the ``exciton_bands`` on-grid gate on every cell of jobs 7882523,
    7882531 and 7882555 at P=16 with "Communicator requested from a thread
    that is not the one MPI was initialized from".

    When the array is fully replicated, this process ALREADY holds all of it:
    read shard 0 locally and issue nothing.  ``file_io.slab_io``
    has carried this arm and its rationale all along
    (``PROCESS_ALLGATHER_DESIGN_REVIEW_2026-05-20.md``); the service did not,
    which is why it was the least correct of the five wrappers it was meant to
    replace.  Strictly LESS communication than before in every variable.
    """
    import numpy as np

    import jax

    if getattr(x, "is_fully_addressable", True):
        return np.asarray(jax.device_get(x))
    if getattr(x, "is_fully_replicated", False):
        return np.asarray(x.addressable_data(0))
    from jax.experimental import multihost_utils as _mh
    return np.asarray(_mh.process_allgather(x, tiled=True))


def gather_indexed_blocks(local_vals, local_idx, n_total: int):
    """Per-rank ``(blk, …)`` blocks + their global indices → the whole array.

    Each rank passes the values it computed and, alongside them, the global
    slot each one belongs in (``-1`` marks a padding slot on ranks that drew
    fewer items).  Carrying the index in the payload is what frees the work
    assignment from having to be contiguous — see :func:`local_share` — and
    removes any dependence on the process ordering of the gather.

    ONE all-gather of ``world · blk · prod(item_shape)`` elements.  For
    ⟨mk|V_H|nk⟩ that is nk·nb²·16 B ≈ 15 MB at 80 bands / 33 MB at 120 bands
    (MoS₂ 12×12) — deliberately accepted rather than engineered away: it is
    3 % of one matrix-element sweep's flops-equivalent time, it happens once
    per invocation, and it hands every rank the object both consumers want (a
    file write on rank 0; a replicated operand for a driver).
    """
    import numpy as np

    vals = np.asarray(local_vals)
    out = np.zeros((int(n_total),) + tuple(int(s) for s in vals.shape[1:]),
                   dtype=vals.dtype)
    vals_g = all_gather_processes(vals)
    idx_g = all_gather_processes(np.asarray(local_idx, dtype=np.int32))
    for r in range(idx_g.shape[0]):
        for j in range(idx_g.shape[1]):
            ik = int(idx_g[r, j])
            if ik >= 0:
                out[ik] = vals_g[r, j]
    return out


def _owner_gather_chunk_bytes() -> int:
    """Per-collective payload cap for :func:`gather_indexed_blocks_to_owner`.

    Reads ``LORRAX_COLLECTIVE_CHUNK_MB`` — the SAME per-instruction
    transport cap the distributed ζ tier and the W Dyson A-build enforce
    (``isdf/core._collective_chunk_bytes``; calibration in
    ``docs/reference/env_vars.md``).  Re-read here rather than imported because
    ``common`` must not import ``isdf``.  ``0``/negative = unbounded,
    same escape-hatch semantics as there.
    """
    import os

    try:
        mb = float(os.environ.get("LORRAX_COLLECTIVE_CHUNK_MB", 128.0))
    except ValueError:
        mb = 128.0
    if mb <= 0:
        return 1 << 62
    return max(1, int(mb * (1 << 20)))


def gather_indexed_blocks_to_owner(local_vals, local_idx, n_total: int):
    """:func:`gather_indexed_blocks`, assembled on rank 0 ONLY.

    Same collective contract (every rank must call it, with the same
    ``blk`` and item shape), but the ``(n_total, *item_shape)`` table is
    materialised only on rank 0; every other rank gets ``None``.  For
    k-partitioned sweeps whose ONLY consumer is the rank-0 h5 write
    (dipole / kin-ion), where the replicated table is ``(nk, nb, nb)``-
    class waste on every peer — 604 MB/rank at 12x12/512b (scorecard
    BD.4).

    The transport is still ``process_allgather`` (jax exposes no
    gather-to-root), so total traffic is unchanged; what changes is
    residency: the allgather is CHUNKED along the block axis so no rank
    ever holds more than ``LORRAX_COLLECTIVE_CHUNK_MB`` of transient
    payload, and non-root ranks drop each chunk immediately.  P=1 (and
    the fastloop shard4 leg, which is single-process) falls through to
    :func:`gather_indexed_blocks` bit-identically.
    """
    import numpy as np

    rank, world = process_rank_world()
    if world <= 1:
        return gather_indexed_blocks(local_vals, local_idx, n_total)

    vals = np.asarray(local_vals)
    blk = int(vals.shape[0])
    item_shape = tuple(int(s) for s in vals.shape[1:])
    item_bytes = int(np.prod(item_shape, dtype=np.int64)) * vals.dtype.itemsize
    step = max(1, _owner_gather_chunk_bytes() // max(1, world * item_bytes))

    idx_g = all_gather_processes(np.asarray(local_idx, dtype=np.int32))
    out = (np.zeros((int(n_total),) + item_shape, dtype=vals.dtype)
           if rank == 0 else None)
    for j0 in range(0, blk, step):
        j1 = min(blk, j0 + step)
        vals_g = all_gather_processes(vals[j0:j1])
        if rank == 0:
            for r in range(world):
                for j in range(j0, j1):
                    ik = int(idx_g[r, j])
                    if ik >= 0:
                        out[ik] = vals_g[r, j - j0]
        del vals_g
    return out


# ---------------------------------------------------------------------------
# The k-partitioned sweep
# ---------------------------------------------------------------------------
#
# Why the work assignment is round-robin (``seq[rank::world]``) rather than
# contiguous blocks: the item count need not divide P (the cohsex fixture has
# nk=9), and contiguous blocking would idle whole ranks — nk=9 at P=4 gives
# 3/3/3/0 contiguous but 3/2/2/2 round-robin.  :func:`gather_indexed_blocks`
# carries each item's index with it, so the assignment is free to be any
# permutation.

#: Host-ahead-of-device depth for :func:`sweep_local_k`.
_DEFAULT_LOOKAHEAD = 2


def sweep_lookahead() -> int:
    """The :func:`sweep_local_k` lookahead depth (2).  A caller measuring the
    overlap passes ``lookahead=1`` to :func:`sweep_local_k` (no read/compute
    overlap)."""
    return _DEFAULT_LOOKAHEAD


def local_share(items):
    """This process's round-robin share of ``items`` (see the note above)."""
    rank, world = process_rank_world()
    return list(items)[rank::world]


def sweep_local_k(ks_local, blk: int, item_shape, per_k, *,
                  lookahead: int | None = None,
                  print_fn=print, label: str = "k",
                  n_k: int | None = None):
    """Run ``per_k(ik)`` over this rank's local k — **ONE host readback**.

    ``per_k`` returns k's ``item_shape`` block (``(nb, nb)`` for every caller
    today) as a **device** array and must not force it.  The blocks are
    collected lazily and copied to the host in a single transfer at the end,
    so a sweep over ``n`` local k costs ONE device→host copy instead of ``n``
    blocking ones.  Returns ``(vals, idx)`` in exactly the layout
    :func:`gather_indexed_blocks` consumes: ``vals`` is ``(blk, *item_shape)``
    with unused rows zero, ``idx`` is ``(blk,)`` with ``-1`` in the unused
    slots.

    ``item_shape`` is REQUIRED rather than inferred from the first block
    because a rank can legitimately draw NO k: ``world > nk`` (P=64 on a 16-k
    deck) leaves ``world - nk`` ranks with an empty list, and the gather is a
    collective — every rank must contribute the same shape or it
    mis-assembles.  An empty rank has no block to infer from.

    WHY THE PER-K READBACK WAS THE COST, not the transfer volume.  Each
    ``np.asarray(H_k)`` is a full host synchronisation: it drains the device
    queue, so the *next* k's ψ read (h5py, host-side, hundreds of ms) could
    not start until the *current* k's FFTs had finished.  The two are
    independent — a k block of ⟨mk|O|nk⟩ touches no other k — and deferring
    the copy lets them overlap.  This is only legal once every k presents the
    SAME operand shapes; with a ragged ``ngk`` each k was a distinct XLA
    executable and the loop was a sequence of unrelated dispatches (owner
    decision D10).

    ``lookahead`` bounds how far the host may run ahead of the device.  It
    matters because the operand being held in flight is the ψ FFT box —
    ``nb·nspinor·nx·ny·nz·16`` B, 189 MB at MoS₂ 4×4/256 bands — and an
    unbounded queue would hold one per pending k.  ``2`` is the smallest value
    that still overlaps read *k+1* with compute *k*; it caps the extra
    residency at one box.  Note ``block_until_ready`` is a synchronisation,
    NOT a transfer, so the one-readback contract holds for any lookahead.
    """
    import jax
    import numpy as np

    ks_local = [int(v) for v in ks_local]
    blk = int(blk)
    shape = (blk,) + tuple(int(s) for s in item_shape)
    depth = sweep_lookahead() if lookahead is None else max(1, int(lookahead))
    blocks: list = []
    for j, ik in enumerate(ks_local):
        if j % 16 == 0:
            print_fn(f"    {label}: local {j + 1}/{len(ks_local)} "
                     f"(global k={ik + 1})...")
        blocks.append(per_k(ik))
        if j >= depth and hasattr(blocks[j - depth], "block_until_ready"):
            blocks[j - depth].block_until_ready()

    has_global_work = (blk > 0) if n_k is None else (int(n_k) > 0)
    if not ks_local and has_global_work:
        # When P > n_k, idle ranks still evaluate and discard per_k(0) so any
        # lazy JAX compilation inside per_k executes on every rank identically.
        warm = per_k(0)
        if hasattr(warm, "block_until_ready"):
            warm.block_until_ready()
        del warm

    vals = np.zeros(shape, dtype=np.complex128)
    if blocks:
        stacked = np.stack(jax.device_get(blocks), axis=0)   # <-- ONE host readback, 0 JAX compiles
        if stacked.shape[1:] != shape[1:]:
            raise ValueError(
                f"{label}: per_k returned {stacked.shape[1:]} but "
                f"item_shape={shape[1:]} was declared; the gather is a "
                f"collective and would mis-assemble.")
        vals[: stacked.shape[0]] = stacked
    idx = np.full((blk,), -1, dtype=np.int32)
    idx[: len(ks_local)] = np.asarray(ks_local, dtype=np.int32)
    return vals, idx


def gather_k_blocks(n_k: int, per_k, *, item_shape, label: str,
                    lookahead: int | None = None, print_fn=print,
                    owner_only: bool = False):
    """``per_k(ik)`` for EVERY ``ik`` in ``range(n_k)`` → the whole array.

    The entire k-partition contract in one call, and the only one a physics
    driver should need: the work is spread round-robin over the processes,
    each rank's share is swept behind a single host readback
    (:func:`sweep_local_k`), and the result is returned as an
    ``(n_k, *item_shape)`` host array **identical on every rank**
    (:func:`gather_indexed_blocks`).  No reduction is involved anywhere — a k
    block of ⟨mk|O|nk⟩ is independent of every other, so this is
    embarrassingly parallel with one indexed gather at the end.

    ``owner_only=True`` assembles on rank 0 alone and returns ``None`` on
    every other rank (:func:`gather_indexed_blocks_to_owner`) — the mode
    for sweeps whose only consumer is the rank-0 file write.  A caller
    that needs the table as a replicated operand (the driver's gspace
    V_H route) must keep the default.

    ``per_k`` must return a device array of ``item_shape`` and must not force
    it.  ``label`` names the two timing sections (``{label}_k`` and
    ``{label}_gather``) and the progress lines, so a driver gets its sweep and
    its gather in the timing table without opening a section by hand.
    """
    from common import timing

    n_k = int(n_k)
    world = process_count()
    ks_local = local_share(range(n_k))
    print_fn(f"\nProcessing {n_k} k-points over P={world} rank"
             f"{'s' if world != 1 else ''} ({len(ks_local)} on this rank)...")
    with timing.section(f"{label}_k"):
        vals, idx = sweep_local_k(ks_local, max(1, -(-n_k // world)),
                                  item_shape, per_k, lookahead=lookahead,
                                  print_fn=print_fn, label=label, n_k=n_k)
    with timing.section(f"{label}_gather"):
        if owner_only:
            return gather_indexed_blocks_to_owner(vals, idx, n_k)
        return gather_indexed_blocks(vals, idx, n_k)


# ---------------------------------------------------------------------------
# The checked reduce-scatter
# ---------------------------------------------------------------------------
#
# WHY
# ---
# ``jax.lax.psum_scatter`` under ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=gloo``
# silently returns wrong data in ~5 % of executions — always output segment 0,
# always a plausible magnitude, always with a zero exit code
# (``wk_REL/UPSTREAM_gloo_psum_scatter_corruption.md``).  The transport verdict
# is that mpi is clean in 584/584, so this is not a live fire; it is the
# durable answer to "what makes the NEXT one detectable".  There are fifteen
# reduce-scatter sites in this codebase and none of them carries an invariant.
# This function is the ONE place that changes for all fifteen — no per-call-site
# carve-outs, one primitive, one tolerance, one message.
#
# THE CHECK — Freivalds, not a plain sum
# --------------------------------------
# A reduce-scatter over a replica group of P ranks satisfies, by definition,
#
#     concat_r out_r  ==  sum_p x_p
#
# so for ANY weight tensor ``w`` the two weighted sums must agree:
#
#     sum_{global j} w_j (sum_p x_p)_j  ==  sum_r sum_{local j} w_{rL+j} out_r[j]
#
# A PLAIN sum would not do: it is invariant under moving mass between segments,
# and it cancels for a zero-mean perturbation — which is exactly the observed
# failure shape (a stale / dropped / duplicated SEGMENT, §4.6a).  With an
# incoherent ``w``, a corrupted segment escapes only on a measure-zero
# coincidence.
#
# Both sides are built from ``psum``, which the corruption study established as
# the clean path: the all-reduce-only formulation of the same reduction was
# 200/200 clean in the same harness that corrupted the reduce-scatter.  The
# checker therefore does not rest on the primitive it is checking.
#
# ``w`` must NOT be materialised — it would be as large as the payload (253 MB
# at the corrupting shape) — so it is RANK-1 FACTORISED,
# ``w[i0,i1,…] = prod_d v_d[i_d]``.  The contraction is then a sequence of
# axis-wise matrix-vector products: ONE pass over the operand, O(1) extra
# memory, and no large intermediate (the "no replicated large intermediates"
# rule is respected by construction).
#
# The two checksums ride ONE scalar all-reduce, not two: only
# ``|psum(s_in − s_out)|`` is needed, so the difference is formed locally and a
# single 2-element ``psum`` carries it together with the scale.
#
# COST — measured, wk_REL/collective_invariants_notes.md §2.3.  In the form
# below (two contractions, no separate scale pass) it is +0.7 % on the 0.41 MB
# BSE collective under mpi and +1.3 % under gloo — free at the payload BSE
# actually issues.  It is NOT free at Sigma-class payloads: +107 % at 41 MB and
# +56 % at 253 MB under mpi, because the contraction is a memory-bandwidth
# sweep over the operand while the mpi reduce-scatter of the same operand is
# fast.  Under gloo everything is under +5 %.  Read §2.3-2.4 before wiring it
# anywhere; §2.4 prices the sub-sampling lever that brings the large payloads
# down.
#
# WIRING STATUS: no call site uses this yet.  Ten of the fifteen reduce-scatter
# sites live in ``contract_bands.py`` and ``zeta_projection.py``, which the
# all-MPI migration workstream owns.  Wiring is an owner decision on the
# measured cost, and it should land as ONE change across all fifteen.

COLLECTIVE_RTOL = 1e-10

# Six mutually-incommensurate multipliers, one per tensor axis, so the
# per-axis weight sequences are independent.  Values are irrelevant beyond
# being irrational-ish and distinct; determinism is what matters.
_W_MULT = (1.6180339887498949, 1.3247179572447460, 1.2207440846057595,
           1.1673039782614187, 1.1347241384015194, 1.1127756842787055)


def _weight_vec(length: int, axis_pos: int):
    """Deterministic unit-modulus weights for one axis of the checksum.

    A pure function of ``(length, axis_pos)``, so every rank in the replica
    group produces identical weights with **no communication**, and a failure
    reproduces exactly.  Unit modulus keeps the checksum's dynamic range equal
    to the data's — no amplification, and no way for a large-magnitude weight
    to hide a small-magnitude corrupted segment.
    """
    import jax.numpy as jnp
    import numpy as np

    i = jnp.arange(int(length), dtype=jnp.float64)
    m = _W_MULT[axis_pos % len(_W_MULT)]
    return jnp.exp(2j * np.pi * jnp.mod(i * m, 1.0))


def _weighted_sum(t, glob_len, offsets):
    """``sum_idx (prod_d v_d[idx_d + offsets_d]) * t[idx]`` in ONE pass.

    ``glob_len[d]`` is the GLOBAL extent of axis ``d`` and must be a Python
    int; the weight vector is generated at global length (so every rank agrees
    on the weights) and then ``dynamic_slice``d at this rank's offset, which
    MAY be a tracer.  Generating it at ``t.shape[d] + offset`` instead puts a
    tracer inside ``jnp.arange`` and raises ``ConcretizationTypeError``.

    Axes are contracted one at a time, so the working set shrinks
    monotonically and the total flop count is ~ ``t.size``.
    """
    import jax.numpy as jnp
    from jax import lax

    shp = tuple(int(v) for v in t.shape)
    out = t
    for d in range(len(shp)):
        v = _weight_vec(int(glob_len[d]), d).astype(t.dtype)
        v = lax.dynamic_slice(v, (offsets[d],), (shp[d],))
        out = jnp.tensordot(out, v, axes=([0], [0]))
    return out


def psum_scatter_checked(x, axis, scatter_dimension, tiled=True, *, name):
    """``lax.psum_scatter`` carrying a Freivalds checksum of its own output.

    Drop-in for ``jax.lax.psum_scatter`` except that it returns a PAIR.

    Parameters
    ----------
    x
        Local partial, FULL extent along ``scatter_dimension``.
    axis
        Mesh axis name to reduce over (the replica group).
    scatter_dimension
        Tensor axis to tile the result over, as in ``lax.psum_scatter``.
    tiled
        As in ``lax.psum_scatter``.  ``tiled=False`` is not supported: the
        segment→global index map below assumes the contiguous tiled layout.
    name
        Label used in the failure message.  Must identify the call site.

    Returns
    -------
    (out, residual)
        ``out`` is exactly what ``lax.psum_scatter`` would have returned.
        ``residual`` is a REPLICATED real scalar,
        ``|Σ w·in − Σ w·out| / Σ |w·in|``, at round-off when the collective is
        correct.  You cannot raise inside ``shard_map``, so the caller must
        accumulate ``residual`` (``jnp.maximum``) into a small device buffer
        and read it on the host at a coarse boundary — per τ node, per
        Lanczos iteration — where a host value is affordable.
    """
    import jax.numpy as jnp
    from jax import lax

    if not tiled:
        raise ValueError(
            f"psum_scatter_checked({name!r}): tiled=False is not supported — "
            f"the checksum's segment→global index map assumes the contiguous "
            f"tiled layout.  Use lax.psum_scatter directly, unchecked, and say "
            f"so at the call site.")

    out = ordered_psum_scatter(x, axis, scatter_dimension=scatter_dimension,
                           tiled=tiled)

    glob = [int(v) for v in x.shape]           # x carries the FULL extent
    seg = int(out.shape[scatter_dimension])
    off_in = [0] * x.ndim
    off_out = [0] * out.ndim
    off_out[scatter_dimension] = lax.axis_index(axis) * seg

    s_in = _weighted_sum(x, glob, off_in)
    s_out = _weighted_sum(out, glob, off_out)

    # ONE scalar all-reduce, 2 complex doubles.  psum, never psum_scatter —
    # the checker must not be built on the primitive it is checking.
    packed = ordered_psum(jnp.stack([s_in - s_out, s_in]), axis)
    # SCALE = |checksum of the correct reduction|, NOT the operand's L1 mass.
    # Measured (wk_REL job 7880840): a separate L1-mass pass costs +65 % on the
    # 0.41 MB BSE collective and +157 % at 41 MB, because `abs(x)` materialises
    # a second full-size array — it was the ENTIRE overhead at the BSE payload
    # (+65 % with it, +0.7 % without).  Using |s_in| is free, and it is also
    # the better-conditioned choice: numerator and denominator are then the
    # SAME kind of quantity (a length-N random-walk sum of unit-modulus-weighted
    # terms), so the ratio is a pure relative error with no sqrt(N) offset
    # between them.  Measured floor at the 253 MB payload: 4.7e-13 this way vs
    # 2.3e-11 with the extra pass.
    denom = jnp.maximum(jnp.abs(packed[1]), jnp.finfo(jnp.float64).tiny)
    return out, (jnp.abs(packed[0]) / denom).astype(jnp.float64)


# ---------------------------------------------------------------------------
# impl=mpi mesh-clique warm-up
# ---------------------------------------------------------------------------

_WARMED_MESHES: set = set()


def warm_mesh_cliques(mesh, *, print_fn=print) -> float:
    """Create every mesh-axis MPI communicator on the calling (main) thread.

    THE PROBLEM.  jaxlib 0.9.1's
    ``xla::cpu::MpiCollectives::CreateCommunicators`` refuses with ``MPI:
    Communicator requested from a thread that is not the one MPI was
    initialized from`` unless ``MPI_Is_thread_main`` is true, and XLA:CPU's
    PARALLEL ``ThunkExecutor`` issues collective thunks from intra-op pool
    workers.  So under ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`` any clique
    whose FIRST use is inside a real jitted program dies on every rank.  This
    is what killed the BSE TDA Lanczos (job 7879458).

    THE MECHANISM THAT FIXES IT.  The guard fires only on communicator
    CREATION, and ``xla::cpu::AcquireCommunicator`` caches communicators in a
    process-global clique map keyed *only* by the participating-device set:
    it takes the map lock and calls ``CreateCommunicator`` only on a MISS.
    Creating each clique once here — from the main thread, inside a jit small
    enough (one 8-byte buffer, <= 8 thunks) that XLA takes
    ``ThunkExecutor::ExecuteSequential`` and runs the thunk inline on the
    caller — makes every later acquisition a cache hit, so the guard is never
    evaluated again.  Verified live with ``TF_CPP_VMODULE=cpu_cliques=3``:
    three cliques per rank, created during warm-up, never re-created.

    WHICH CLIQUES.  Exactly the ones the program will touch: one per mesh
    axis, plus one over all axes together.  This is **per-clique**, and the
    discriminating controls (job 7881053) are unambiguous — warming the world
    clique ALONE fails, ``x`` alone fails, ``x+y`` without the world fails,
    and only ``x + y + world`` passes.  An earlier helper in
    ``common.contract_bands`` warmed the world clique only, which is exactly
    the failing cell; that is why the "world-collective-first contract" looked
    falsified.  Warm-up does matter — it was warming the wrong device sets.

    COST.  Three 8-byte ``psum``s for a 2-D mesh; ~150 ms once per process at
    P=4, ``O(log P)`` in latency, independent of ``N_mu``/``N_k``/``N_q``.  It
    adds nothing to any solver iteration and leaves the compiled HLO of every
    downstream kernel untouched, so it cannot move the collective table or the
    allocation table.

    WHY NOT THE WRAPPER OVERRIDE.  ``LORRAX_MPI_FORCE_THREAD_MAIN`` also
    works, but it is a patched MPI shim every user must build, and it is
    strictly less safe: it lets XLA call ``MPI_Comm_split`` — which is
    collective over ``MPI_COMM_WORLD`` — from arbitrary pool workers.
    ``AcquireCommunicator`` serialises creation *within* a process but nothing
    serialises it *across* ranks, so two cliques becoming ready in different
    orders on different ranks is a latent deadlock.  Warming from one thread
    in a program-defined order before any jit runs removes that exposure.
    (The wrapper's OTHER override, the ``MPI_THREAD_MULTIPLE`` upgrade, is
    still required and is unrelated — see docs/environment/transports.md.)

    MUST be called synchronously on every rank: it is a collective.  A no-op
    off the mpi implementation, in single-process runs, and on a mesh already
    warmed in this process.  Returns the elapsed seconds (0.0 when a no-op).
    """
    import os
    if os.environ.get(
            "JAX_CPU_COLLECTIVES_IMPLEMENTATION", "").strip().lower() != "mpi":
        return 0.0
    import time
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    if jax.process_count() <= 1:
        return 0.0
    key = (tuple(int(d.id) for d in mesh.devices.ravel()),
           tuple(mesh.axis_names))
    if key in _WARMED_MESHES:
        return 0.0
    t0 = time.perf_counter()
    tiny = jnp.zeros(1)
    axes = list(mesh.axis_names)
    groups = list(axes) + ([tuple(axes)] if len(axes) > 1 else [])
    for ax in groups:
        def _warm_axis(a, ax=ax):
            return lax.psum(a, ax)  # exact-reduce: warm-up of zeros
        f = jax.jit(shard_map(_warm_axis, mesh=mesh,
                              in_specs=(P(None),), out_specs=P(None),
                              check_vma=False))
        jax.block_until_ready(f(tiny))
    dt = time.perf_counter() - t0
    # Mark AFTER the collectives succeed: marking first would skip the warm-up
    # forever if one raised, and the next caller would hit the refusal with no
    # indication why.  (Same ordering rule the old contract_bands helper used.)
    _WARMED_MESHES.add(key)
    if jax.process_index() == 0:
        print_fn(f"[collectives] warmed {len(groups)} MPI cliques for mesh "
                 f"{tuple(mesh.devices.shape)} axes={axes} in {dt*1e3:.0f} ms")
    return dt


# Fixed-size host control receipts, never tensor payloads. Only rank zero
# collects P records; every rank receives one bounded result.
def _io_error_receipt(error):
    import json
    import numpy as np

    receipt = (error is not None, process_rank(),
               type(error).__name__[:80] if error is not None else '',
               str(error)[:240] if error is not None else '')
    data = json.dumps(receipt, ensure_ascii=True).encode('ascii')
    result = np.zeros(4096, dtype=np.uint8)
    result[:len(data)] = np.frombuffer(data, dtype=np.uint8)
    return result


def _raise_io_receipts(receipts, *, path, stage):
    import json

    for data in receipts:
        failed, rank, kind, message = json.loads(bytes(data).rstrip(b'\0'))
        if failed:
            raise RuntimeError(
                f"GATE io_global_commit: path={path}; stage={stage}; "
                f"failing rank={rank}; {kind}: {message}. "
                "Artifact publication refused; inspect this private artifact "
                "and rebuild in a new run directory.")


_IO_CONTROL_OCCURRENCE = 0
_IO_CONTROL_LOCK = threading.Lock()


def _io_control_key(path, stage):
    """Stable per-occurrence key for one all-rank host control exchange."""
    import hashlib

    global _IO_CONTROL_OCCURRENCE
    with _IO_CONTROL_LOCK:
        occurrence = _IO_CONTROL_OCCURRENCE
        _IO_CONTROL_OCCURRENCE += 1
    digest = hashlib.sha256(
        (str(path) + "\0" + str(stage)).encode("utf-8")).hexdigest()[:24]
    return f"lorrax/io-control/v1/{digest}/{occurrence}"


def _reduce_io_control(data, *, path, stage, reduce):
    from ffi.common.broadcast import reduce_bytes_to_all

    return reduce_bytes_to_all(
        data, key=_io_control_key(path, stage), reduce=reduce,
        max_bytes=4096)


def _first_io_error(receipts):
    """Select the lowest-rank failure, or rank zero's success receipt."""
    import json

    for receipt in receipts:
        failed, _rank, _kind, _message = json.loads(
            bytes(receipt).rstrip(b'\0'))
        if failed:
            return receipt
    return receipts[0]


def agree_io_error(error, *, path, stage):
    """Raise the same bounded I/O failure on every rank after local teardown.

    Parameters
    ----------
    error : BaseException or None
        This rank's error; all ranks must call even when locally successful.
    path : path-like
        Replicated artifact path, retained verbatim in the refusal.
    stage : str
        Replicated action name. The lowest failing rank supplies the error.
    """
    # Error agreement must still work when a device collective is failed or
    # busy.  Route this bounded receipt through the distributed host control
    # store rather than compiling/launching a GPU process_allgather.
    receipt = _reduce_io_control(
        _io_error_receipt(error), path=path, stage=stage,
        reduce=_first_io_error)
    _raise_io_receipts([receipt], path=path, stage=stage)


def xor_to_all(digest, *, path, stage):
    """The XOR of every rank's equal-length ``digest`` bytes, on every rank.

    A bounded receipt through the host control store, like
    :func:`agree_io_error` (no device collective); every rank must call.
    """
    import numpy as np

    data = np.frombuffer(bytes(digest), dtype=np.uint8).copy()
    return bytes(_reduce_io_control(
        data, path=path, stage=f"{stage}/xor",
        reduce=lambda records: np.bitwise_xor.reduce(np.stack(records), axis=0)))


_RANK_LOCAL_IO = threading.local()


class _rank_local_io:
    """Mark rank-0-only file work (``rank0_transaction``'s ``write``, a
    ``rank0_read`` reader): a nested ``rank0_read`` inside it reads directly,
    because its peers are not there to exchange with."""

    def __enter__(self):
        _RANK_LOCAL_IO.depth = getattr(_RANK_LOCAL_IO, "depth", 0) + 1

    def __exit__(self, *_exc):
        _RANK_LOCAL_IO.depth -= 1


def in_rank_local_io() -> bool:
    """Return True inside a rank-0-only I/O callback (``rank0_read`` / ``rank0_transaction``)."""
    return int(getattr(_RANK_LOCAL_IO, "depth", 0)) > 0


#: Largest single host-control value ``rank0_read`` stores; longer results
#: are split, so a 1.7 MB model header never meets a transport message cap.
_RANK0_READ_CHUNK = 512 * 1024
#: Builtin classes a peer re-raises by name, so ``except (OSError, ValueError,
#: KeyError)`` callers decide alike on every rank. Anything else: RuntimeError.
_RANK0_READ_ERRORS = {cls.__name__: cls for cls in (
    ValueError, KeyError, TypeError, OSError, FileNotFoundError, RuntimeError,
    AttributeError, IndexError, AssertionError)}


def _resolve_rank0_read_error(name: str):
    """Resolve an exception class name transmitted from rank 0 for peer re-raise."""
    cls = _RANK0_READ_ERRORS.get(name)
    if cls is not None:
        return cls
    if name == "CompileAgreementError":
        from common.jax_compile_cache import CompileAgreementError
        return CompileAgreementError
    return RuntimeError


def rank0_read(path, *, stage, read):
    """One process reads a committed file; every process gets the result.

    ``read()`` runs on rank 0 alone and returns a JSON value (the metadata a
    validator authenticated, never tensor payload). Its result, or its
    failure, reaches every other rank through the host coordination store:
    no device collective, no device memory. The peers wait for it, so this is
    also the barrier after the writer's close, and they never open ``path``.

    This removes the concurrent serial reopen of a just-committed file. At
    P=16 on two Frontier nodes, sixteen h5py reopens of a just-closed
    ``bank.h5`` made the Lustre client report its size short at a stripe
    boundary for milliseconds (``truncated file: eof < stored_eof``). One
    reader does not contend with its peers.

    Every rank returns the same JSON round trip of rank 0's value. A failure
    raises rank 0's exception on rank 0, and the same builtin class with the
    same message on the others. Must be called by every process in the same
    order (it takes one ``_io_control_key`` occurrence); inside rank-0-only
    work (``rank0_transaction``'s ``write``, another reader) it reads
    directly.
    """
    import json

    n_proc = process_count()
    if n_proc <= 1 or getattr(_RANK_LOCAL_IO, "depth", 0):
        with _rank_local_io():
            return json.loads(json.dumps(read()))
    from jax._src.distributed import global_state
    from ffi.common.broadcast import _arrive, wait_for_key

    client = global_state.client
    if client is None:
        raise RuntimeError(
            "rank0_read requires distributed coordination client when "
            "process_count() > 1"
        )
    key = _io_control_key(path, stage)
    what = f"rank 0's read of {path} ({stage})"
    if process_rank() == 0:
        error = None
        try:
            with _rank_local_io():
                body = json.dumps(read()).encode()
            flag = b"\0"
        except BaseException as exc:                      # noqa: BLE001
            error = exc
            body = json.dumps([type(exc).__name__, str(exc)]).encode()
            flag = b"\1"
        chunks = [body[i:i + _RANK0_READ_CHUNK]
                  for i in range(0, len(body), _RANK0_READ_CHUNK)] or [b""]
        for i, chunk in enumerate(chunks):
            client.key_value_set_bytes(f"{key}/chunk/{i}", chunk)
        client.key_value_set_bytes(f"{key}/result", flag + str(len(chunks)).encode())
        wait_for_key(client, f"{key}/read/complete", 0,
                     what=f"every rank to take {what}")
        client.key_value_delete(key)          # the whole key/ directory
        if error is not None:
            raise error
        return json.loads(body)
    head = wait_for_key(client, f"{key}/result", 0, what=what)
    body = b"".join(wait_for_key(client, f"{key}/chunk/{i}", 0, what=what)
                    for i in range(int(head[1:])))
    _arrive(client, f"{key}/read", n_proc - 1)
    value = json.loads(body)
    if head[:1] == b"\1":
        name, message = value
        raise _resolve_rank0_read_error(name)(message)
    return value


def rank0_transaction(path, *, stage, write, validate=None, return_value=False):
    """Validate on all ranks, perform serial I/O, then broadcast its verdict.

    Parameters
    ----------
    path : path-like
        Replicated destination, named in every rank's failure.
    stage : str
        Replicated transaction name.
    write : callable
        Rank-0-only filesystem action. Must contain no physics collectives.
    validate : callable, optional
        Preflight called on every rank before mutation. Materialize replicated
        JAX metadata here, never inside ``write``. No tensor is gathered here.
    return_value : bool, optional
        Broadcast and return a JSON scalar produced by ``write``. This is for
        small control decisions such as an authenticated resume verdict, never
        artifact metadata or tensor payloads.
    """
    if validate is not None:
        error = None
        try:
            validate()
        except BaseException as exc:
            error = exc
        agree_io_error(error, path=path, stage=f'{stage}/preflight')
    error = None
    value = None
    if process_rank() == 0:
        try:
            with _rank_local_io():
                value = write()
        except BaseException as exc:
            error = exc
    agree_io_error(error, path=path, stage=stage)
    if return_value:
        import json
        import numpy as np

        data = np.zeros(4096, dtype=np.uint8)
        value_error = None
        if process_rank() == 0:
            try:
                encoded = json.dumps(
                    value, ensure_ascii=True, allow_nan=False).encode('ascii')
                if len(encoded) > data.size:
                    raise ValueError(
                        'rank0_transaction control value exceeds 4096 bytes')
                data[:len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
            except BaseException as exc:
                value_error = exc
        agree_io_error(value_error, path=path,
                       stage=f'{stage}/return_value')
        returned = _reduce_io_control(
            data, path=path, stage=f'{stage}/return_value_payload',
            reduce=lambda records: records[0])
        return json.loads(bytes(returned).rstrip(b'\0'))


def _reserve_staging_path(destination):
    """Create and return a private empty sibling of ``destination``.

    O_EXCL gives the writer a private path in the destination directory, so
    ``os.replace`` onto the destination is one-filesystem atomic; 0666 follows
    the process umask like a direct h5py ``"w"`` open, where
    ``tempfile.mkstemp`` would hard-code 0600 and silently change the
    group-accessible artifact mode (0660 under the production 0007 umask).
    Both artifact writers truncate or replace an existing path, so the empty
    file does not constrain them.
    """
    import os
    import secrets

    directory = os.path.dirname(os.path.abspath(destination))
    basename = os.path.basename(destination)
    for _ in range(16):
        candidate = os.path.join(
            directory, f".{basename}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        os.close(fd)
        return candidate
    raise FileExistsError(
        f"could not reserve a private staging path for {destination}")


def _unlink_if_present(path):
    import os

    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def rank0_atomic_file_transaction(
        path, *, stage, write, validate_file, validate=None):
    """Publish one rank-0 file only after its closed staging file validates.

    ``write(staging_path)`` and ``validate_file(staging_path)`` run on rank 0
    inside :func:`rank0_transaction`.  The staging file is created in the
    destination directory, so ``os.replace`` is one-filesystem atomic.  A
    write or validation failure removes only the staging file and leaves any
    previous destination untouched.  ``validate`` retains the all-rank
    preflight meaning of :func:`rank0_transaction`.

    The writer must close its file before returning.  The validator must
    reopen that path through the format owner's reader and return normally
    only for a complete artifact.
    """
    import os

    destination = os.fspath(path)

    def _publish():
        temporary = _reserve_staging_path(destination)
        try:
            write(temporary)
            validate_file(temporary)
            os.replace(temporary, destination)
            temporary = None
        finally:
            if temporary is not None:
                _unlink_if_present(temporary)

    rank0_transaction(
        destination, stage=stage, write=_publish, validate=validate)


def collective_atomic_file_transaction(path, *, stage, write, validate_file):
    """Publish one file EVERY rank writes, only after its closed staging file validates.

    The collective twin of :func:`rank0_atomic_file_transaction`, for an
    artifact written through ``file_io.slab_io``: rank 0 reserves the private
    staging sibling and broadcasts its name; ``write(staging_path)`` runs on
    every rank and must close its SlabIO handles (a collective) before
    returning; the ranks agree on its outcome; rank 0 then runs
    ``validate_file(staging_path)`` and renames.  Any failure removes only
    the staging file, leaves a previous destination untouched, and raises
    the same named failure on every rank.
    """
    import os

    destination = os.fspath(path)
    staging = rank0_transaction(
        destination, stage=f"{stage}/reserve",
        write=lambda: _reserve_staging_path(destination), return_value=True)
    error = None
    try:
        write(staging)
    except BaseException as exc:                              # noqa: BLE001
        error = exc
    try:
        agree_io_error(error, path=destination, stage=f"{stage}/write")
    except BaseException:
        if process_rank() == 0:
            _unlink_if_present(staging)
        raise

    def _publish():
        try:
            validate_file(staging)
            os.replace(staging, destination)
        except BaseException:
            _unlink_if_present(staging)
            raise

    rank0_transaction(destination, stage=f"{stage}/publish", write=_publish)
