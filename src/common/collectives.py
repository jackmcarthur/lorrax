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
:func:`replicate_to_mesh`); **vacating a mesh without
a collective** (:func:`spill_to_host`, :func:`restore_from_host` — the
same anti-collective idiom run in the other direction, for bounding a
multi-stage driver's live set rather than for placement); **reductions and gathers**
(:func:`psum_replicate`, :func:`all_gather_processes`,
:func:`gather_to_host`, :func:`gather_indexed_blocks`); **the k-partitioned sweep**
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

import functools
import itertools
import logging
import math
import os
import sys
import threading
import time
from typing import Any, Callable, Sequence

from ffi import _services

_services.ensure_on_path()
from lxkit import (device_put_process_local, device_put_process_local_cached,
                   device_put_process_tiles, placement_cache_stats)
from lxkit import ordered_psum, ordered_psum_scatter, to_transpose_partner


__all__ = [
    # topology
    "process_count",
    "process_rank",
    "process_rank_world",
    "device_count",
    # barriers
    "barrier",
    "agree_io_error",
    "leave_io_agreement",
    "exception_mark",
    "exception_since",
    "all_ranks_unwind",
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
    "warm_mesh_hardware_limits",
    "agreed_card_bytes",
    "agreed_host_ram_bytes",
    # staging a host table onto a mesh, without a collective
    "device_put_process_local",
    "device_put_process_local_cached",
    "device_put_process_tiles",
    "placement_cache_stats",
    "replicate_to_mesh",
    # host staging without a collective
    "HostSpill",
    "as_q_spill_view",
    "resolve_scratch_dir",
    "can_stream_host_disjoint",
    "iter_q_spill_slots",
    "is_host_spill",
    "is_disk_spill",
    "is_q_spill",
    "disk_q_spill_policy",
    "tier_pin_policy",
    "should_use_disk_q_spill",
    "allocate_q_disk_spill",
    "spill_to_q_disk",
    "ensure_q_host_spill",
    "restore_any_host_spill",
    "release_host_spill",
    "release_spill_tree",
    "spill_tree_host_bytes",
    "safe_delete",
    "safe_delete_owned",
    "spill_to_host",
    "restore_from_host",
    "spill_tree_to_host",
    "restore_tree_from_host",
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
    "all_gather_leading_device",
    "all_gather_processes",
    "reduce_scalar_processes",
    "broadcast_from_process",
    "rank0_compute_broadcast",
    "gather_contiguous_processes",
    "gather_to_host",
    "gather_indexed_blocks",
    "gather_indexed_blocks_to_owner",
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
_BARRIER_HEARTBEAT_S = 60.0
_BARRIER_SERIAL: dict = {}


def _stderr_print(*args, **kwargs) -> None:
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _run_with_barrier_heartbeat(name: str, n: int, fn: Callable[[], Any]) -> None:
    """Run barrier wait ``fn()`` with a lightweight repeating 60s stderr heartbeat (zero JAX calls off-thread)."""
    rank = process_rank()
    t0 = time.monotonic()
    interval = float(_BARRIER_HEARTBEAT_S)
    done = threading.Event()
    timer_lock = threading.Lock()
    active_timer: list[threading.Timer | None] = [None]

    def _arm() -> None:
        if done.is_set() or interval <= 0.0:
            return
        timer = threading.Timer(interval, _on_tick)
        timer.daemon = True
        with timer_lock:
            if done.is_set():
                return
            active_timer[0] = timer
        timer.start()

    def _on_tick() -> None:
        if done.is_set():
            return
        elapsed = time.monotonic() - t0
        try:
            print(
                f"[host control] rank {rank} still waiting at barrier {name!r} "
                f"(#{n}, {elapsed:.0f}s)",
                file=sys.stderr,
                flush=True,
            )
        except Exception:  # noqa: BLE001
            pass
        _arm()

    _arm()
    try:
        fn()
    finally:
        done.set()
        with timer_lock:
            timer_cur = active_timer[0]
            active_timer[0] = None
        if timer_cur is not None:
            timer_cur.cancel()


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

    NOTE on ``wait_at_barrier`` retries and thread safety:
    JAX's ``DistributedRuntimeClient.wait_at_barrier(barrier_id, timeout_ms)`` is
    single-shot per ``barrier_id`` (a timed-out barrier id is permanently failed in
    ``CoordinationService`` and MUST NOT be chunk-retried with the same id), and we
    never call the JAX client from the heartbeat timer thread.  Instead we probe
    ``lorrax/abort/v1`` synchronously right before entering ``wait_at_barrier`` so
    already-published peer aborts fail immediately, while JAX's own coordination
    service heartbeat watchdog aborts an in-flight ``wait_at_barrier`` if a peer
    terminates unexpectedly.
    """
    from jax._src import distributed as _dist
    client = getattr(_dist.global_state, "client", None)
    if client is None:
        if "notice" not in _BARRIER_SERIAL:
            _BARRIER_SERIAL["notice"] = True
            logging.getLogger("lorrax.collectives").debug(
                "  GATE barrier_coordination: no distributed runtime client; "
                "collectives.barrier uses the device barrier (sync_global_devices)")
        _run_with_barrier_heartbeat(
            str(name), 0, lambda: _mh.sync_global_devices(name)
        )
        return
    n = _BARRIER_SERIAL[name] = _BARRIER_SERIAL.get(name, 0) + 1
    from ffi.common.broadcast import check_abort_sentinel
    abort_reason = check_abort_sentinel(client)
    if abort_reason:
        raise RuntimeError(
            f"GATE peer_rank_aborted: peer aborted before barrier {name!r} "
            f"(#{n}): {abort_reason}"
        )
    _run_with_barrier_heartbeat(
        str(name),
        n,
        lambda: client.wait_at_barrier(
            f"lorrax.barrier:{name}:{n}", int(BARRIER_TIMEOUT_S * 1000)
        ),
    )


def barrier(name: str, *, print_fn: Callable[..., Any] = _stderr_print) -> bool:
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
        # crash into a hang-then-rc-0.  Publish the best-effort abort sentinel
        # so peers in KV waits wake within <=15 s instead of hanging.
        if "GATE peer_rank_aborted" not in str(exc):
            try:
                from ffi.common.broadcast import publish_abort_sentinel
                publish_abort_sentinel(
                    f"barrier {name!r} failed ({type(exc).__name__}: {exc})"
                )
            except BaseException:                              # noqa: BLE001
                pass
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
        lo, hi = s * s, (s + 1) * (s + 1)
        raise RuntimeError(
            f"LORRAX requires a square number of ranks/GPUs (P = 1, 4, 9, 16, 25, ...); "
            f"got world_size={total} ({process_count()} process(es)). "
            f"Fix: launch with -n {lo} ({s}x{s}) or -n {hi} ({s + 1}x{s + 1}) "
            f"(e.g. -n 1, 4, 9, 16, ...)."
        )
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


#: Per-mesh agreed hardware limits eagerly populated during :func:`prepare_mesh`
#: so mid-algorithm queries (:func:`agreed_card_bytes`, :func:`agreed_host_ram_bytes`,
#: ``gpu_utils._processes_on_this_node``, ``gpu_utils.device_budget_bytes``) never
#: trigger a surprise first-call collective after startup.
_AGREED_HARDWARE_CACHE: dict[tuple, dict[str, Any]] = {}


def _mesh_hw_cache_key(mesh) -> tuple:
    return (
        tuple(int(d.id) for d in mesh.devices.ravel()),
        tuple(mesh.axis_names),
    )


def _clear_hardware_agreement_cache() -> None:
    """Clear per-mesh hardware-agreement cache (unit tests)."""
    _AGREED_HARDWARE_CACHE.clear()


def warm_mesh_hardware_limits(mesh=None) -> dict[str, Any]:
    """Eagerly agree and cache static hardware/memory limits once per ``mesh``.

    Runs inside :func:`prepare_mesh` while all ranks are guaranteed in lockstep:
    1. Populates ``common.gpu_utils._NODE_PROCESS_COUNT_CACHE`` via
       ``_processes_on_this_node()``.
    2. Ensures ``lxkit.memory`` has a resolved device budget/limit via
       ``common.gpu_utils.device_budget_bytes()`` (eliminating surprise first-call
       collectives on both CPU and GPU).
    3. Agrees ``(card_bytes, host_ram_bytes)`` across all ranks in ONE packed
       host-gather collective and caches the result per mesh key.

    Idempotent: subsequent calls for an already-warmed mesh perform ZERO collectives.
    """
    import numpy as np

    mesh = resolve_mesh(mesh)
    mkey = _mesh_hw_cache_key(mesh)
    cached = _AGREED_HARDWARE_CACHE.get(mkey)
    if cached is not None:
        return dict(cached)

    from common import gpu_utils
    from lxkit import memory as _lx_memory

    per_node = int(gpu_utils._processes_on_this_node())
    if "budget" not in _lx_memory.run():
        gpu_utils.device_budget_bytes()
    run_mem = _lx_memory.run()

    local_devs = list(getattr(mesh, "local_devices", ()) or ())
    local_card = 0.0
    if local_devs and getattr(local_devs[0], "platform", "cpu") != "cpu":
        from runtime.xla_memory import device_total_bytes
        ordinal = int(getattr(local_devs[0], "local_hardware_id", 0) or 0)
        local_card = float(device_total_bytes(ordinal) or 0.0)
    if local_card <= 0.0:
        local_card = float(run_mem.get("limit") or run_mem.get("budget") or 0.0)

    local_host = (
        float(gpu_utils.get_host_memory_total_gb() or 0.0)
        * 1e9
        / float(max(1, per_node))
    )
    limits_vec = np.asarray([local_card, local_host], dtype=np.float64)
    gathered = np.asarray(all_gather_processes(limits_vec), dtype=np.float64)
    gathered_2d = gathered.reshape(-1, 2)
    entry = {
        "card_bytes": float(np.min(gathered_2d[:, 0])),
        "host_ram_bytes": float(np.min(gathered_2d[:, 1])),
        "processes_on_node": per_node,
        "device_budget_bytes": float(run_mem.get("budget") or 0.0),
    }
    _AGREED_HARDWARE_CACHE[mkey] = entry
    return dict(entry)


def agreed_card_bytes(mesh=None, limit: float | None = None) -> float:
    """Process-agreed per-card memory capacity (bytes), cached at :func:`prepare_mesh`.

    When ``limit`` is provided and positive, returns ``float(limit)`` directly.
    Otherwise reads the cache pre-populated by :func:`prepare_mesh` (ZERO
    collectives after mesh spin-up).
    """
    if limit is not None and float(limit) > 0.0:
        return float(limit)
    mesh = resolve_mesh(mesh)
    mkey = _mesh_hw_cache_key(mesh)
    cached = _AGREED_HARDWARE_CACHE.get(mkey)
    if cached is None:
        cached = warm_mesh_hardware_limits(mesh)
    return float(cached["card_bytes"])


def agreed_host_ram_bytes(mesh=None) -> float:
    """Process-agreed per-rank host RAM total (bytes), cached at :func:`prepare_mesh`.

    Reads the cache pre-populated by :func:`prepare_mesh` (ZERO collectives
    after mesh spin-up).
    """
    mesh = resolve_mesh(mesh)
    mkey = _mesh_hw_cache_key(mesh)
    cached = _AGREED_HARDWARE_CACHE.get(mkey)
    if cached is None:
        cached = warm_mesh_hardware_limits(mesh)
    return float(cached["host_ram_bytes"])


def prepare_mesh(mesh=None, *, axis_names=("x", "y"), print_fn=print):
    """:func:`resolve_mesh`, then warm every communicator and hardware cache.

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

    Also eagerly populates static hardware-agreement caches
    (:func:`warm_mesh_hardware_limits`) while all ranks are in lockstep so
    mid-algorithm hardware queries never fire surprise first-call collectives.

    All three warm-ups are no-ops at P=1 and on an already-warmed mesh, so
    this is safe to call unconditionally.  It IS a collective: call it
    synchronously on every rank.
    """
    from common import timing

    mesh = resolve_mesh(mesh, axis_names=axis_names)
    if process_count() > 1:
        with timing.section("collective_warmup"):
            warm_mesh_cliques(mesh, print_fn=print_fn)
            from runtime import nccl_warmup
            nccl_warmup(mesh)
            warm_mesh_hardware_limits(mesh)
    return mesh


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

def put_local_device_shards(shape: tuple[int, ...], sharding, local_shards):
    """Assemble a global ``jax.Array`` from per-local-device host buffers (zero collectives).

    ``local_shards`` is a sequence of ``(device, host_array)`` pairs in
    ``sharding``'s local device order.  Avoids copying arrays that are already
    C-contiguous, initiates asynchronous H2D transfers via ``jax.device_put``,
    and deletes any freshly placed device arrays if a later placement or
    assembly call fails.
    """
    import jax
    import numpy as np

    arrays = []
    fresh_devs = []
    try:
        for dev, buf in local_shards:
            if isinstance(buf, jax.Array):
                arrays.append(buf)
            else:
                arr_np = np.asarray(buf)
                if not arr_np.flags.c_contiguous:
                    arr_np = np.ascontiguousarray(arr_np)
                placed = jax.device_put(arr_np, dev)
                fresh_devs.append(placed)
                arrays.append(placed)
        return jax.make_array_from_single_device_arrays(
            tuple(int(s) for s in shape), sharding, arrays,
        )
    except BaseException:
        for a in fresh_devs:
            if isinstance(a, jax.Array) and not a.is_deleted():
                a.delete()
        raise


# ---------------------------------------------------------------------------
# Host & rank-local disk spill plumbing (canonical owner: common.host_spill)
# ---------------------------------------------------------------------------

from common.host_spill import (  # noqa: E402
    AsyncQHostWriter,
    HostSpill,
    PINNED_BURST_FLUSH_BYTES,
    QDiskSpillRowView,
    QHostSpill,
    QSpillBase,
    _DoubleBufferedH2DPipeline,
    _H2D_CHUNK_BYTES,
    _HUGEPAGE_MIN_BYTES,
    _HostSpillQView,
    _REUSABLE_STAGE_BUF,
    _REUSABLE_STAGE_CHECKED_OUT,
    _advise_hugepage,
    _assert_leading_q_unsharded,
    _checkout_reusable_stage_buf,
    _choose_strip_axis,
    _contiguous_col_runs,
    _double_buf_strip_cap,
    _dynamic_slice_1q,
    _dynamic_slice_dim,
    _dynamic_slice_nd_strip,
    _dynamic_slice_subtile_3d,
    _get_host_copy_pool,
    _get_stream_restore_2d_strip_fn,
    _get_stream_restore_axes_fn,
    _get_stream_restore_q_fn,
    _get_stream_restore_strip_fn,
    _get_stream_restore_zeros_fn,
    _get_unmeshed_stream_upd_4d_fn,
    _get_unmeshed_stream_zeros_fn,
    _glibc_malloc_hooks,
    _host_copy_workers,
    _host_pool_map,
    _is_cpu_array,
    _is_cpu_devices,
    _maybe_trim_host_heap,
    _open_disk_strip_reader,
    _ordered_local_devices,
    _parallel_add_2d,
    _parallel_copy_2d,
    _pinned_burst_cap,
    _plan_2d_subtile_strips,
    _plan_d2h_strips,
    _restore_q_host_spill_direct,
    _restore_q_region_to_device,
    _restore_shard_strip_chunked,
    _shutdown_host_copy_pool,
    _slice_d2h_strip,
    _spec_axis_factor,
    _spill_shard_strip_chunked,
    _store_writable_q_shard,
    _stream_disk_nd_slot,
    _stream_mesh_key,
    _stream_q_disk_slice_to_device,
    _stream_q_slice_to_device,
    _strip_schedule,
    _validate_q_host_write,
    allocate_q_disk_spill,
    allocate_q_host_spill,
    as_q_spill_view,
    can_stream_host_disjoint,
    clear_collectives_staging_cache,
    disk_q_spill_policy,
    ensure_q_host_spill,
    is_disk_spill,
    is_host_spill,
    is_q_spill,
    iter_q_spill_slots,
    prefetch_small_shards_to_host_async,
    q_host_spill_nbytes,
    release_host_spill,
    release_q_slice,
    release_spill_tree,
    resolve_scratch_dir,
    restore_any_host_spill,
    restore_from_host,
    restore_q_host_spill,
    restore_q_host_spill_streaming,
    restore_tree_from_host,
    safe_delete,
    safe_delete_owned,
    should_use_disk_q_spill,
    slice_host_spill,
    spill_to_host,
    spill_to_q_disk,
    spill_to_q_host,
    spill_tree_host_bytes,
    spill_tree_to_host,
    stream_q_host_row_slab_4d,
    stream_q_host_subtile_4d,
    tier_pin_policy,
    view_q_spill_rows,
    write_q_host_slice,
    write_q_host_subtile,
)

_DYNAMIC_HOST_SPILL_ATTRS = (
    "_HOST_COPY_POOL",
    "_HOST_COPY_POOL_WORKERS",
    "_LIBC_MADVISE",
    "_LIBC_MADVISE_INIT",
    "_LIBC_MALLOC_INIT",
    "_LIBC_MALLINFO2",
    "_LIBC_MALLOC_TRIM",
    "_REUSABLE_STAGE_EPOCH",
)


def __getattr__(name: str):
    if name == "QDiskSpill":
        from file_io.slab_io import QDiskSpill
        return QDiskSpill
    if name in _DYNAMIC_HOST_SPILL_ATTRS:
        from common import host_spill as _hs
        return getattr(_hs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


def mesh_key(mesh) -> tuple:
    """Hashable identity key for a JAX ``Mesh`` (zero raw ``id()``)."""
    return (tuple(int(d.id) for d in mesh.devices.ravel()), tuple(mesh.axis_names))


def partition_spec(*axes):
    """Build a ``jax.sharding.PartitionSpec`` without exposing ``jax.sharding`` to drivers."""
    from jax.sharding import PartitionSpec as P

    return P(*axes)


def named_sharding(mesh, *axes):
    """Build a ``jax.sharding.NamedSharding(mesh, P(*axes))`` for driver-free sharding."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    return NamedSharding(mesh, P(*axes))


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


def all_gather_processes(x, *, tiled: bool = False, site: str | None = None):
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
    concatenates along axis 0, as in the underlying call.  ``site``, when
    supplied, overrides the automatic ``basename:lineno`` call-site tag checked
    across ranks by :func:`_host_gather`.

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
        if site is None:
            return _host_gather(arr_h, tiled)
        return _host_gather(arr_h, tiled, site=site)
    if not is_jax_arr:
        x = jax.device_put(arr, jax.local_devices()[0])
    return np.asarray(_mh.process_allgather(x, tiled=tiled))


def reduce_scalar_processes(value: float, op: str = "max") -> float:
    """Reduce a per-process scalar across all processes using ``max``, ``min``, ``or``, or ``and``."""
    if op not in ("max", "min", "or", "and"):
        raise ValueError(
            f"reduce_scalar_processes: unknown op {op!r}; expected 'max', 'min', 'or', or 'and'"
        )
    if process_count() <= 1:
        return float(bool(value)) if op in ("or", "and") else float(value)
    import numpy as np

    if op in ("or", "and"):
        g = np.asarray(all_gather_processes(np.asarray(int(bool(value)), dtype=np.int8)))
        return float(np.any(g != 0) if op == "or" else np.all(g != 0))
    g = np.asarray(
        all_gather_processes(np.asarray(float(value), dtype=np.float64)),
        dtype=np.float64,
    )
    return float(np.max(g) if op == "max" else np.min(g))


@functools.lru_cache(maxsize=4)
def _all_gather_leading_program(mesh):
    """Gather a leading-axis-sharded 2D array ``(n_own, cols)`` across all ranks on device."""
    import jax
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    axes = tuple(mesh.axis_names)

    def _run(x):
        return jax.lax.all_gather(x, axes, axis=0, tiled=True)

    return jax.jit(shard_map(
        _run, mesh=mesh,
        in_specs=P(axes, None), out_specs=P(None, None), check_vma=False))


def all_gather_leading_device(local_dev, n_total: int, mesh):
    """Gather a leading-axis ``(n_own, ...)`` device array across ``mesh`` into ``(n_total, ...)``.

    Chunks flattened trailing columns to ``<= PJRT_DOUBLE_BUF_BYTES``.  When
    ``ranks = max(1, mesh.size // len(mesh.local_devices)) == 1`` (single-process runs,
    including 4-device CPU tests), returns ``local_dev[:n_total]`` directly.
    """
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES

    n_tot = int(n_total)
    local_devs = list(getattr(mesh, "local_devices", ()) or ())
    n_local = max(1, len(local_devs))
    ranks = max(1, int(mesh.size) // n_local)
    if ranks == 1:
        return local_dev[:n_tot]
    n_own = int(local_dev.shape[0])
    tail = tuple(int(d) for d in local_dev.shape[1:])
    cols = int(math.prod(tail)) if tail else 1
    elem_b = int(local_dev.dtype.itemsize)
    flat = local_dev.reshape(n_own, cols)
    bytes_per_col = max(1, ranks * n_own * elem_b)
    col_chunk = max(1, int(PJRT_DOUBLE_BUF_BYTES // bytes_per_col))
    prog = _all_gather_leading_program(mesh)
    sh_in = NamedSharding(mesh, P(tuple(mesh.axis_names), None))

    def _pack_leading(arr):
        shape = (int(arr.shape[0]) * ranks, int(arr.shape[1]))
        if n_local == 1:
            return put_local_device_shards(shape, sh_in, [(local_devs[0], arr)])
        if int(arr.shape[0]) % n_local != 0:
            raise ValueError(
                f"all_gather_leading_device: local axis 0 length {arr.shape[0]} is not "
                f"divisible by {n_local} local devices"
            )
        chunks = np.split(np.asarray(arr), n_local, axis=0)
        return put_local_device_shards(shape, sh_in, list(zip(local_devs, chunks)))

    if col_chunk >= cols:
        gathered = prog(_pack_leading(flat)).addressable_data(0)
    else:
        parts = [
            prog(_pack_leading(flat[:, c0:min(c0 + col_chunk, cols)])).addressable_data(0)
            for c0 in range(0, cols, col_chunk)
        ]
        gathered = jnp.concatenate(parts, axis=1)
    return gathered[:n_tot].reshape(n_tot, *tail)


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


#: Fixed per-rank framing header for :func:`_host_gather`:
#:   - 12 bytes: little-endian ``<III`` = ``(dtype_hash, nbytes, site_hash)``
#:   - 68 bytes: NUL-padded UTF-8 ``basename:lineno`` caller site label
#: Fixed header width ensures ranks diverging across call sites of different
#: filename lengths still publish equal-length records (for equal payload sizes)
#: and surface ``GATE host-gather-site-mismatch`` naming every diverging site.
_HOST_GATHER_FIXED_HEADER_BYTES = 12
_HOST_GATHER_SITE_MAX_BYTES = 68
_HOST_GATHER_HEADER_BYTES = (
    _HOST_GATHER_FIXED_HEADER_BYTES + _HOST_GATHER_SITE_MAX_BYTES
)

_HOST_GATHER_SKIP_FILES = frozenset({
    "collectives.py",
    "aot_memory.py",
    "commit_state.py",
    "memory.py",
    "q_store.py",
    "stage_plan.py",
})


def _caller_site_tag() -> str:
    """Fast ``basename:lineno`` call-site tag past internal collective wrappers.

    Strips directory prefixes via ``os.path.basename`` so ranks mounted at
    different filesystem paths (e.g. node-local ``/tmp/...`` vs ``$PSCRATCH/...``)
    still produce identical site tags.
    """
    try:
        frame = sys._getframe(1)
    except (AttributeError, ValueError):
        return "unknown:0"
    fallback = "unknown:0"
    while frame is not None:
        co = frame.f_code
        base = os.path.basename(co.co_filename or "") or "<unknown>"
        tag = f"{base}:{frame.f_lineno}"
        if fallback == "unknown:0" and co.co_name != "_caller_site_tag":
            fallback = tag
        if base not in _HOST_GATHER_SKIP_FILES:
            return tag
        frame = frame.f_back
    return fallback


def _host_gather_dtype_hash(dt) -> int:
    """Deterministic 32-bit cross-process dtype fingerprint for :func:`_host_gather`."""
    import zlib

    tag = f"{dt.str}:{dt.descr!r}".encode("utf-8")
    return int(zlib.crc32(tag) & 0xFFFFFFFF)


def _host_gather_site_hash(site: str) -> int:
    """Deterministic 32-bit cross-process call-site fingerprint for :func:`_host_gather`."""
    import zlib

    return int(zlib.crc32(str(site).encode("utf-8", errors="replace")) & 0xFFFFFFFF)


def _encode_host_gather_site_slot(site: str) -> bytes:
    """Encode ``site`` into a fixed ``_HOST_GATHER_SITE_MAX_BYTES`` NUL-padded UTF-8 slot."""
    raw = str(site).encode("utf-8", errors="replace")
    if len(raw) > _HOST_GATHER_SITE_MAX_BYTES:
        tail = raw[-_HOST_GATHER_SITE_MAX_BYTES:]
        # Avoid splitting a multi-byte UTF-8 sequence at the leading edge while
        # always preserving the trailing ``:lineno`` suffix intact.
        idx = 0
        while idx < len(tail) and (tail[idx] & 0xC0) == 0x80:
            idx += 1
        raw = tail[idx:]
    return raw.ljust(_HOST_GATHER_SITE_MAX_BYTES, b"\x00")


def _pack_host_gather_record(arr, *, site: str):
    """Pack one rank's ``(dtype_hash, nbytes, site_hash, site_label) + payload`` record."""
    import struct
    import numpy as np

    dt = np.dtype(arr.dtype)
    dhash = _host_gather_dtype_hash(dt)
    nbytes = int(arr.nbytes)
    shash = _host_gather_site_hash(site)
    hdr_bytes = struct.pack("<III", dhash, nbytes, shash) + _encode_host_gather_site_slot(site)
    header = np.frombuffer(hdr_bytes, dtype=np.uint8)
    body = np.frombuffer(arr.tobytes(), dtype=np.uint8)
    return np.concatenate((header, body))


def _unpack_host_gather_header(rec) -> tuple[int, int, int, str]:
    """Unpack ``(dtype_hash, nbytes, site_hash, site_label)`` from a framed record."""
    import struct

    dhash, nbytes, shash = struct.unpack(
        "<III", rec[:_HOST_GATHER_FIXED_HEADER_BYTES].tobytes()
    )
    site_label = (
        rec[_HOST_GATHER_FIXED_HEADER_BYTES:_HOST_GATHER_HEADER_BYTES]
        .tobytes()
        .rstrip(b"\x00")
        .decode("utf-8", errors="replace")
    )
    return int(dhash), int(nbytes), int(shash), site_label


_HOST_GATHER_MPI_MIN_WORLD = 64
_HOST_MPI_AGREED_WORLD: dict[tuple[int, int, int], bool] = {}


def _mpi_is_already_initialized_without_dlopen() -> bool:
    """Return True iff MPI is already initialized in-process without dlopening a foreign libmpi."""
    if "mpi4py.MPI" in sys.modules:
        return True
    try:
        import ctypes
        fn = getattr(ctypes.CDLL(None), "MPI_Initialized", None)
        if fn is None:
            return False
        flag = ctypes.c_int(0)
        rc = int(fn(ctypes.byref(flag)))
        return rc == 0 and int(flag.value) != 0
    except Exception:  # noqa: BLE001
        return False


def _host_mpi_comm(world: int, rank: int | None = None):
    """Return ``MPI.COMM_WORLD`` iff host MPI is already initialized and unanimously matches JAX.

    Never initializes or finalizes MPI itself, never ``dlopen``s ``mpi4py.MPI`` when MPI
    is not yet initialized (avoiding foreign-MPI closure pollution and ``mpi4py.rc`` mutation),
    and caches one unanimous ``MPI.LAND`` rank-ordering check so ranks can never split-brain
    between MPI and the JAX KV store.
    """
    w = int(world)
    if w <= 1:
        return None
    if not _mpi_is_already_initialized_without_dlopen():
        return None
    try:
        import mpi4py
        saved_rc = None
        if "mpi4py.MPI" not in sys.modules:
            saved_rc = (mpi4py.rc.initialize, mpi4py.rc.finalize)
            mpi4py.rc.initialize = False
            mpi4py.rc.finalize = False
        try:
            from mpi4py import MPI
        finally:
            if saved_rc is not None:
                mpi4py.rc.initialize, mpi4py.rc.finalize = saved_rc
    except Exception:  # noqa: BLE001
        return None
    try:
        if not MPI.Is_initialized() or MPI.Is_finalized():
            return None
        comm = MPI.COMM_WORLD
        if int(comm.Get_size()) != w:
            return None
        eff_rank = process_rank() if rank is None else int(rank)
        mpi_rank = int(comm.Get_rank())
        cache_key = (w, eff_rank, mpi_rank)
        agreed = _HOST_MPI_AGREED_WORLD.get(cache_key)
        if agreed is None:
            import numpy as np
            local_ok = np.array([1 if mpi_rank == eff_rank else 0], dtype=np.int32)
            all_ok = np.zeros(1, dtype=np.int32)
            comm.Allreduce(local_ok, all_ok, op=MPI.LAND)
            agreed = bool(int(all_ok[0]) != 0)
            _HOST_MPI_AGREED_WORLD[cache_key] = agreed
        return comm if agreed else None
    except Exception:  # noqa: BLE001
        return None


def _host_gather(arr, tiled, *, site: str | None = None):
    """Every rank's equal-shape host ``arr`` through host MPI (at high P) or the control store.

    Prepends an 80-byte ``(dtype_hash, nbytes, site_hash, site_label)`` header
    per rank and verifies all ranks arrived from the same call site
    (``GATE host-gather-site-mismatch``) with identical ``(dtype_hash, nbytes)``
    (``GATE host-gather-mismatch``) before concatenation, while attaching the
    caller ``file:line`` to every 60 s control-plane heartbeat.
    """
    import numpy as np
    from ffi.common.broadcast import reduce_bytes_to_all

    world = int(process_count())
    key = f"lorrax/host-gather/v1/{next(_HOST_GATHER_OCCURRENCE)}"
    dt = np.dtype(arr.dtype)
    nbytes = int(arr.nbytes)
    site_tag = _caller_site_tag() if site is None else str(site)
    framed = _pack_host_gather_record(arr, site=site_tag)

    def _reduce_checked(records):
        if not records:
            return np.empty((0,), dtype=np.uint8)
        parsed = []
        for rank_i, rec in enumerate(records):
            if int(rec.nbytes) < _HOST_GATHER_HEADER_BYTES:
                raise RuntimeError(
                    f"GATE host-gather-mismatch: rank {rank_i} sent truncated header "
                    f"({int(rec.nbytes)} B < {_HOST_GATHER_HEADER_BYTES} B) for {key}"
                )
            r_hash, r_nb, r_shash, r_site = _unpack_host_gather_header(rec)
            r_body_nb = int(rec.nbytes) - _HOST_GATHER_HEADER_BYTES
            parsed.append((rank_i, r_hash, r_nb, r_shash, r_site, r_body_nb, rec))

        _, exp_hash, exp_nb, exp_shash, exp_site, _, _ = parsed[0]
        if any(item[3] != exp_shash for item in parsed):
            by_site: dict[tuple[str, int], list[int]] = {}
            for rank_i, _, _, r_shash, r_site, _, _ in parsed:
                by_site.setdefault((r_site or "<unknown>", r_shash), []).append(rank_i)
            parts = []
            for (s_label, s_hash), rlist in by_site.items():
                shown = ", ".join(str(r) for r in rlist[:16])
                more = f", ... ({len(rlist)} ranks)" if len(rlist) > 16 else ""
                parts.append(f"rank(s) [{shown}{more}] at {s_label} (0x{s_hash:08x})")
            raise RuntimeError(
                f"GATE host-gather-site-mismatch: ranks diverged at {key}: "
                + "; ".join(parts)
                + ". Every rank must execute host gathers from the identical call site "
                "and program order."
            )

        payloads = []
        for rank_i, r_hash, r_nb, _, r_site, r_body_nb, rec in parsed:
            if r_hash != exp_hash or r_nb != exp_nb or r_body_nb != exp_nb:
                raise RuntimeError(
                    f"GATE host-gather-mismatch: rank {rank_i} at {r_site} sent "
                    f"(dtype_hash=0x{r_hash:08x}, nbytes={r_nb}, body={r_body_nb}) != "
                    f"rank 0 at {exp_site} (dtype_hash=0x{exp_hash:08x}, nbytes={exp_nb}) "
                    f"for {key}"
                )
            payloads.append(rec[_HOST_GATHER_HEADER_BYTES:])
        return np.concatenate(payloads) if payloads else np.empty((0,), dtype=np.uint8)

    mpi_comm = (
        _host_mpi_comm(world, process_rank())
        if world >= _HOST_GATHER_MPI_MIN_WORLD else None
    )
    if mpi_comm is not None:
        rec_u8 = np.ascontiguousarray(framed, dtype=np.uint8)
        if hasattr(mpi_comm, "Allreduce") and hasattr(mpi_comm, "Allgather"):
            from mpi4py import MPI as _MPI
            loc_len = np.array([rec_u8.nbytes, -rec_u8.nbytes], dtype=np.int64)
            glob_len = np.empty(2, dtype=np.int64)
            mpi_comm.Allreduce(loc_len, glob_len, op=_MPI.MAX)
            max_len, min_len = int(glob_len[0]), int(-glob_len[1])
            if max_len == min_len:
                recv_buf = np.empty((world, max_len), dtype=np.uint8)
                mpi_comm.Allgather([rec_u8, _MPI.BYTE], [recv_buf, _MPI.BYTE])
                records = [recv_buf[i] for i in range(world)]
            else:
                gathered = mpi_comm.allgather(rec_u8.tobytes())
                records = [np.frombuffer(b, dtype=np.uint8) for b in gathered]
        else:
            gathered = mpi_comm.allgather(rec_u8.tobytes())
            records = [np.frombuffer(b, dtype=np.uint8) for b in gathered]
        raw = _reduce_checked(records)
    else:
        try:
            raw = reduce_bytes_to_all(
                framed,
                key=key,
                reduce=_reduce_checked,
                max_bytes=_host_gather_limit(world) + _HOST_GATHER_HEADER_BYTES * max(1, world),
                what_detail=site_tag,
                allow_variable_sizes=True,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if (
                "ranks published sizes" in msg
                and "GATE host-gather-mismatch" not in msg
                and "GATE host-gather-site-mismatch" not in msg
            ):
                raise RuntimeError(f"GATE host-gather-mismatch: {msg}") from exc
            raise
    expected_total = world * nbytes
    if int(raw.nbytes) != expected_total:
        raise RuntimeError(
            f"GATE host-gather-mismatch: gathered {int(raw.nbytes)} B != expected "
            f"{expected_total} B (world={world}, nbytes={nbytes}, dtype={dt}) "
            f"for {key} ({site_tag})"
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
    values are ignored; only ``src_rank`` contributes).  Supports real, integer,
    bool, and complex (``complex64`` / ``complex128``) dtypes natively.  Memory
    per rank is ``O(x.nbytes)`` — independent of process count ``P``.  At ``P == 1``
    this short-circuits to ``np.asarray(x)`` with zero JAX work.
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
    is_complex = np.issubdtype(arr.dtype, np.complexfloating)
    if is_complex:
        real_dt = np.float64 if arr.dtype == np.complex128 else np.float32
        packed = np.ascontiguousarray(arr).reshape(-1).view(real_dt).reshape(arr.shape + (2,))
        contrib = packed if rank == src else np.zeros_like(packed)
    elif is_bool:
        contrib_src = arr.astype(np.uint8, copy=False)
        contrib = contrib_src if rank == src else np.zeros_like(contrib_src)
    else:
        contrib = arr if rank == src else np.zeros_like(arr)
    import jax
    if int(jax.local_device_count()) == 1:
        bcast_mesh = (
            mesh if (mesh is not None and int(mesh.devices.size) == world)
            else _process_broadcast_mesh(world)
        )
        out = psum_replicate(contrib, bcast_mesh)
    else:
        from jax.experimental import multihost_utils as _mh
        out = np.asarray(_mh.broadcast_one_to_all(contrib, is_source=(rank == src)))
    if is_complex:
        return np.ascontiguousarray(out, dtype=real_dt).reshape(-1).view(arr.dtype).reshape(arr.shape)
    return out.astype(np.bool_) if is_bool else out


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


def _gather_indexed_blocks_psum(vals, idx_g, n_total: int, *, to_owner: bool):
    """Sparse/chunked indexed-block gather via ``psum_replicate`` (1 XLA compile, bounded RAM).

    Used when ``world > n_total`` or ``world * item_bytes > _owner_gather_chunk_bytes()``
    so huge ``P`` (e.g. ``P = 1024`` with ``nk = 16``) never allocates ``O(P * item_bytes)``
    or triggers an all-gather OOM. Deduplicates any duplicate ``ik`` by keeping the last
    ``(r, j)`` in row-major order (matching the dense scatter path) so ``psum`` never
    double-sums.
    """
    import jax
    import numpy as np

    rank, world = process_rank_world()
    n_tot = int(n_total)
    item_shape = tuple(int(s) for s in vals.shape[1:])
    dtype = vals.dtype
    item_bytes = int(np.prod(item_shape, dtype=np.int64)) * int(dtype.itemsize)

    # Deterministic last-(r, j) owner map (exact match to row-major scatter, zero double-sum).
    owner_of_ik: dict[int, tuple[int, int]] = {}
    for r in range(int(idx_g.shape[0])):
        for j in range(int(idx_g.shape[1])):
            ik = int(idx_g[r, j])
            if ik >= 0:
                owner_of_ik[ik] = (r, j)
    active = sorted((ik, r, j) for ik, (r, j) in owner_of_ik.items())

    out = (
        None if (to_owner and rank != 0)
        else np.zeros((n_tot,) + item_shape, dtype=dtype)
    )
    n_active = len(active)
    if n_active == 0:
        return out

    if int(jax.local_device_count()) == 1:
        chunk_cap = _owner_gather_chunk_bytes()
        c_k = min(n_active, max(1, chunk_cap // max(1, item_bytes)))
        bcast_mesh = _process_broadcast_mesh(world)
        is_bool = (dtype == np.bool_)
        work_dtype = np.uint8 if is_bool else dtype
        for start in range(0, n_active, c_k):
            batch = active[start : start + c_k]
            contrib = np.zeros((c_k,) + item_shape, dtype=work_dtype)
            for slot, (_ik, owner_r, owner_j) in enumerate(batch):
                if rank == owner_r:
                    src = vals[owner_j]
                    contrib[slot] = src.astype(np.uint8, copy=False) if is_bool else src
            reduced = psum_replicate(contrib, bcast_mesh)
            if out is not None:
                if is_bool:
                    reduced = reduced.astype(np.bool_, copy=False)
                for slot, (ik, _owner_r, _owner_j) in enumerate(batch):
                    out[ik] = reduced[slot]
            del contrib, reduced
        return out

    zeros_item = np.zeros(item_shape, dtype=dtype)
    for ik, owner_r, owner_j in active:
        got = broadcast_from_process(
            vals[owner_j] if rank == owner_r else zeros_item,
            src_rank=owner_r,
        )
        if out is not None:
            out[ik] = got
    return out


def gather_indexed_blocks(local_vals, local_idx, n_total: int):
    """Per-rank ``(blk, …)`` blocks + their global indices → the whole array.

    Each rank passes the values it computed and, alongside them, the global
    slot each one belongs in (``-1`` marks a padding slot on ranks that drew
    fewer items).  Carrying the index in the payload is what frees the work
    assignment from having to be contiguous — see :func:`local_share` — and
    removes any dependence on the process ordering of the gather.

    Fast path (``world <= n_total`` and ``world * item_bytes <= chunk_cap``):
    ONE all-gather of ``world · blk · prod(item_shape)`` elements.
    Sparse/huge-item path (``world > n_total`` or ``world * item_bytes > chunk_cap``):
    fixed-chunk ``psum_replicate`` over active owners (1 XLA compile, transient
    RAM ``<= max(item_bytes, chunk_cap)``; ``broadcast_from_process`` fallback
    when ``local_device_count() > 1``).
    """
    import numpy as np

    vals = np.asarray(local_vals)
    n_tot = int(n_total)
    item_shape = tuple(int(s) for s in vals.shape[1:])
    rank, world = process_rank_world()
    if world <= 1:
        idx_loc = np.asarray(local_idx, dtype=np.int32)
        out = np.zeros((n_tot,) + item_shape, dtype=vals.dtype)
        for j in range(int(idx_loc.shape[0])):
            ik = int(idx_loc[j])
            if ik >= 0:
                out[ik] = vals[j]
        return out

    idx_g = np.asarray(all_gather_processes(np.asarray(local_idx, dtype=np.int32)), dtype=np.int32)
    item_bytes = int(np.prod(item_shape, dtype=np.int64)) * int(vals.dtype.itemsize)
    chunk_cap = _owner_gather_chunk_bytes()
    if world > n_tot or (world * item_bytes > chunk_cap):
        return _gather_indexed_blocks_psum(vals, idx_g, n_tot, to_owner=False)

    out = np.zeros((n_tot,) + item_shape, dtype=vals.dtype)
    vals_g = all_gather_processes(vals)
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

    Uses fixed-chunk ``psum_replicate`` when ``world > n_total`` or
    ``world * item_bytes > chunk_cap`` (transient RAM ``<= max(item_bytes,
    chunk_cap)``, 1 XLA compile), and chunked ``all_gather_processes``
    otherwise.  P=1 (and the fastloop shard4 leg, which is single-process)
    falls through to :func:`gather_indexed_blocks` bit-identically.
    """
    import numpy as np

    rank, world = process_rank_world()
    if world <= 1:
        return gather_indexed_blocks(local_vals, local_idx, n_total)

    vals = np.asarray(local_vals)
    n_tot = int(n_total)
    blk = int(vals.shape[0])
    item_shape = tuple(int(s) for s in vals.shape[1:])
    item_bytes = int(np.prod(item_shape, dtype=np.int64)) * int(vals.dtype.itemsize)
    chunk_cap = _owner_gather_chunk_bytes()

    idx_g = np.asarray(all_gather_processes(np.asarray(local_idx, dtype=np.int32)), dtype=np.int32)
    if world > n_tot or (world * item_bytes > chunk_cap):
        return _gather_indexed_blocks_psum(vals, idx_g, n_tot, to_owner=True)

    step = max(1, chunk_cap // max(1, world * item_bytes))
    out = (np.zeros((n_tot,) + item_shape, dtype=vals.dtype)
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


# Compact host control receipts, never tensor payloads. Healthy receipts are
# 1 byte (b"1"); error receipts carry bounded compact JSON (<= 4096 B).
_IO_OK_RECEIPT = b"1"


def _io_error_receipt(error):
    import json
    import numpy as np

    if error is None:
        return np.frombuffer(_IO_OK_RECEIPT, dtype=np.uint8).copy()
    receipt = (True, process_rank(),
               type(error).__name__[:80],
               str(error)[:240])
    data = json.dumps(receipt, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return np.frombuffer(data[:4096], dtype=np.uint8).copy()


def _raise_io_receipts(receipts, *, path, stage):
    import json

    for data in receipts:
        raw = bytes(data).rstrip(b"\0")
        if not raw or raw == _IO_OK_RECEIPT:
            continue
        failed, rank, kind, message = json.loads(raw)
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


def _reduce_io_control(data, *, path, stage, reduce, allow_variable_sizes: bool = False):
    from ffi.common.broadcast import reduce_bytes_to_all

    return reduce_bytes_to_all(
        data, key=_io_control_key(path, stage), reduce=reduce,
        max_bytes=4096, allow_variable_sizes=allow_variable_sizes)


def _first_io_error(receipts):
    """Select the lowest-rank failure, or rank zero's success receipt."""
    import json

    for receipt in receipts:
        raw = bytes(receipt).rstrip(b"\0")
        if not raw or raw == _IO_OK_RECEIPT:
            continue
        failed, _rank, _kind, _message = json.loads(raw)
        if failed:
            return receipt
    return receipts[0]


def exception_mark():
    """What :func:`exception_since` compares with: the exception being handled now, if any."""
    exc = sys.exc_info()[1]
    return None if exc is None else id(exc)


def exception_since(mark):
    """The exception this thread is unwinding, unless it was being handled at ``mark`` already.

    A handle opened and closed inside the ``except`` block of a fallback closes normally.
    """
    exc = sys.exc_info()[1]
    return None if exc is None or id(exc) == mark else exc


def all_ranks_unwind(*, path, stage, seconds=3.0):
    """Whether every rank comes here within ``seconds``, asked while an exception unwinds.

    An error that all ranks raise (a refusal, a full disk) may be handled further up, so what
    needs all of them, such as closing a parallel HDF5 file, is then done as usual.
    """
    from ffi.common.broadcast import all_arrive
    return all_arrive(key=_io_control_key(path, stage), timeout_ms=int(seconds * 1000))


def leave_io_agreement(error, *, path, stage):
    """This rank's part of :func:`agree_io_error` without waiting: it raises its ``error`` anyway."""
    from ffi.common.broadcast import leave_reduction
    receipt = _io_error_receipt(error)
    leave_reduction(receipt, key=_io_control_key(path, stage))
    _raise_io_receipts([receipt], path=path, stage=stage)


def agree_io_error(error, *, path, stage):
    """Raise the same bounded I/O failure on every rank after local teardown.

    A rank whose ``error`` is the exception in flight does not wait: its peers may sit in a
    device collective it will never join (a run idled until its time limit after one rank
    ran out of GPU memory).  It leaves its word for those that do come, and raises.  Any other
    call waits, also one inside an ``except`` block: a fallback there relies on the agreement.

    Parameters
    ----------
    error : BaseException or None
        This rank's error; all ranks must call even when locally successful.
    path : path-like
        Replicated artifact path, retained verbatim in the refusal.
    stage : str
        Replicated action name. The lowest failing rank supplies the error.
    """
    # Fast path at world > 1: when host MPI is already initialized, run a 1-int
    # MPI_Allreduce(LAND) over the HSN (< 20 us at P=4096, zero KV traffic!).
    # Only if at least one rank failed do all ranks fall through together to
    # exchange the error receipt payload over the host control store.
    world = int(process_count())
    if world > 1 and error is not None and error is sys.exc_info()[1]:
        leave_io_agreement(error, path=path, stage=stage)
    if world > 1:
        mpi_comm = _host_mpi_comm(world, process_rank())
        if mpi_comm is not None:
            import numpy as np
            from mpi4py import MPI as _MPI
            local_ok = np.array([1 if error is None else 0], dtype=np.int32)
            all_ok = np.empty(1, dtype=np.int32)
            mpi_comm.Allreduce(local_ok, all_ok, op=_MPI.LAND)
            if int(all_ok[0]) != 0:
                return
    # Error agreement must still work when a device collective is failed or
    # busy.  Route this compact receipt (1 B healthy / bounded JSON on error)
    # through the distributed host control store rather than GPU collectives.
    receipt = _reduce_io_control(
        _io_error_receipt(error), path=path, stage=stage,
        reduce=_first_io_error, allow_variable_sizes=True)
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
    AttributeError, IndexError, AssertionError, MemoryError)}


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


def rank0_compute_broadcast(make, *, mesh=None):
    """Run ``make()`` on rank 0 and broadcast the pickled result to every rank.

    Uses power-of-2 bucketed :func:`broadcast_from_process` transfers to bound
    compile cardinality across varying payload sizes, and catches any
    ``BaseException`` on rank 0 so peers never deadlock waiting on a collective.
    Re-raises failures on all ranks via :func:`_resolve_rank0_read_error`.
    """
    import pickle
    import numpy as np

    rank, world = process_rank_world()
    result = None
    raw = np.zeros(0, np.uint8)
    if rank == 0:
        try:
            result = make()
            if world > 1:
                raw = np.frombuffer(pickle.dumps(result), np.uint8)
        except BaseException as error:                              # noqa: BLE001
            if world <= 1:
                raise
            result = ("__err__", type(error).__name__, str(error))
            raw = np.frombuffer(pickle.dumps(result), np.uint8)
    if world > 1:
        size = int(broadcast_from_process(np.array([len(raw)], np.int64), mesh=mesh)[0])
        bucket = max(4096, 1 << (max(size, 1) - 1).bit_length())
        buf = np.zeros(bucket, np.uint8)
        if rank == 0 and size > 0:
            buf[:size] = raw
        data = broadcast_from_process(buf, mesh=mesh)
        result = pickle.loads(np.ascontiguousarray(data[:size]).tobytes())
    if isinstance(result, tuple) and len(result) == 3 and result[0] == "__err__":
        err_name, err_msg = result[1], result[2]
        exc_cls = _resolve_rank0_read_error(err_name)
        raise exc_cls(err_msg if (exc_cls is not RuntimeError or err_name == "RuntimeError")
                      else f"{err_name}: {err_msg}")
    return result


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
