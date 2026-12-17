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
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

from runtime.tiles import (
    IO_STRIPE_BYTES,
    PJRT_DOUBLE_BUF_BYTES,
    PJRT_H2D_CHUNK_BYTES,
)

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
_H2D_CHUNK_BYTES = PJRT_H2D_CHUNK_BYTES

#: Shared threshold above which 1-q streaming loops flush ``q - 1`` async D2H
#: before issuing ``q`` H2D so multi-GB D2H and H2D bursts never overlap inside
#: PJRT's non-shrinking pinned host BFC pool.
PINNED_BURST_FLUSH_BYTES = int(_H2D_CHUNK_BYTES)

#: Upper bound on total reusable host staging buffer memory cached in
#: :data:`_REUSABLE_STAGE_BUF` (plain ``np.ndarray`` host bytes, never device arrays).
_REUSABLE_STAGE_MAX_BYTES = PJRT_H2D_CHUNK_BYTES
_REUSABLE_STAGE_BUF: dict[int, Any] = {}
_REUSABLE_STAGE_CHECKED_OUT: dict[int, int] = {}
_REUSABLE_STAGE_EPOCH = 0
_REUSABLE_STAGE_LOCK = threading.Lock()
_REUSABLE_STAGE_HOOK_REGISTERED = False

_LIBC_MADVISE: Any = None
_LIBC_MADVISE_INIT = False
_LIBC_MADVISE_LOCK = threading.Lock()
_MADV_HUGEPAGE = 14
_HUGEPAGE_MIN_BYTES = IO_STRIPE_BYTES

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
    return max(1, min(eff // 2, PJRT_DOUBLE_BUF_BYTES))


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


def _host_pool_map(fn, items, *, workers: int | None = None):
    """Map ``fn`` over ``items`` using the shared host-copy pool with guaranteed future drain."""
    seq = list(items)
    if not seq:
        return []
    nw = _host_copy_workers() if workers is None else int(workers)
    if nw <= 1 or len(seq) <= 1:
        return [fn(item) for item in seq]
    from concurrent.futures import wait as _wait

    pool = _get_host_copy_pool(min(nw, len(seq)))
    futs = []
    try:
        for item in seq:
            futs.append(pool.submit(fn, item))
        return [f.result() for f in futs]
    finally:
        for f in futs:
            f.cancel()
        if futs:
            _wait(futs)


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

    Unifies the per-q spill read/write/diag/lifecycle surface without making
    ``QDiskSpill`` subclass ``QHostSpill`` (which would route disk-backed
    containers into RAM-only ``.q_shards`` fast paths).
    """

    shape: tuple[int, ...]
    dtype: Any
    sharding: Any
    is_disk_spill: bool = False

    @property
    def scratch_dir(self) -> str | None:
        return None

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

    def slot_valid(self, q_idx: int) -> bool:
        return 0 <= int(q_idx) < self.n_q and not self.is_deleted()

    def prefetch(self, q_idx: int) -> None:
        del q_idx

    def flush(self, *, agree: bool = False) -> None:
        del agree

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        del agree, stage

    @abc.abstractmethod
    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]:
        """Return ``{dev: np.ndarray}`` for leading index ``q_idx``."""

    @abc.abstractmethod
    def put_slot_host(self, q_idx: int, slot_map) -> None:
        """Store ``{dev: np.ndarray}`` at leading index ``q_idx``."""

    @abc.abstractmethod
    def release_slot(self, q_idx: int) -> None:
        """Release slot ``q_idx`` (idempotent)."""

    def read_diag_sum(
        self,
        q_idx: int,
        dev,
        r_idx,
        c_idx,
        *,
        agree: bool = False,
    ) -> float:
        """Sum real diagonal entries ``(r_idx, c_idx)`` on ``dev`` at ``q_idx``."""
        slot = self.get_slot_host(q_idx, agree=agree)
        vals = slot[dev][0, r_idx, c_idx]
        return float(vals.real.sum()) if vals.size else 0.0

    def add_diag_elements(
        self,
        q_idx: int,
        dev,
        r_idx,
        c_idx,
        delta,
        *,
        agree: bool = False,
    ) -> None:
        """Add ``delta`` to diagonal entries ``(r_idx, c_idx)`` on ``dev`` at ``q_idx``."""
        import numpy as np

        slot = self.get_slot_host(q_idx, agree=agree)
        buf = slot[dev]
        if not buf.flags.writeable:
            c_buf = np.empty(buf.shape, dtype=buf.dtype, order="C")
            _parallel_copy_2d(c_buf, buf)
            slot[dev] = c_buf
            buf = c_buf
        buf[0, r_idx, c_idx] += np.dtype(buf.dtype).type(delta)
        self.put_slot_host(q_idx, slot)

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

    def slot_valid(self, q_idx: int) -> bool:
        q_i = int(q_idx)
        return 0 <= q_i < len(self.q_shards) and self.q_shards[q_i] is not None

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]:
        del agree
        q_i = int(q_idx)
        slot = self.q_shards[q_i]
        if slot is None:
            raise RuntimeError(
                f"QHostSpill slot q={q_i} is unallocated or was already released"
            )
        return slot

    def put_slot_host(self, q_idx: int, slot_map) -> None:
        q_i = int(q_idx)
        self.q_shards[q_i] = slot_map if isinstance(slot_map, dict) else dict(slot_map)

    def release_slot(self, q_idx: int) -> None:
        q_i = int(q_idx)
        release_q_slice(self, q_i, q_i + 1)

    def is_deleted(self) -> bool:
        return (not self.q_shards) or all(slot is None for slot in self.q_shards)

    def delete(self) -> None:
        release_host_spill(self)


class _HostSpillQView(QSpillBase):
    """Lightweight :class:`QSpillBase` adapter over a legacy :class:`HostSpill`.

    Mutations via :meth:`put_slot_host` write directly back into the underlying
    ``HostSpill.shards`` (promoting read-only shard buffers to writeable arrays
    once on demand).
    """

    def __init__(self, host_spill: HostSpill) -> None:
        import numpy as np

        self._host_spill = host_spill
        self.shape = tuple(int(s) for s in host_spill.shape)
        self.sharding = host_spill.sharding
        self.dtype = (
            np.dtype(host_spill.shards[0][1].dtype)
            if host_spill.shards and host_spill.shards[0][1] is not None
            else np.dtype(np.complex128)
        )
        self._q_ranges: list[tuple[int, int, int, Any]] = []
        idx_map = None
        if self.sharding is not None and hasattr(self.sharding, "addressable_devices_indices_map"):
            try:
                idx_map = self.sharding.addressable_devices_indices_map(self.shape)
            except Exception:  # noqa: BLE001
                idx_map = None
        for sh_i, (dev, buf) in enumerate(host_spill.shards):
            if buf is None:
                continue
            if idx_map is not None and dev in idx_map:
                sl = idx_map[dev][0]
                q0 = 0 if sl.start is None else int(sl.start)
                q1 = int(self.shape[0]) if sl.stop is None else int(sl.stop)
            else:
                q0, q1 = 0, int(buf.shape[0])
            self._q_ranges.append((sh_i, q0, q1, dev))

    def slot_valid(self, q_idx: int) -> bool:
        q_i = int(q_idx)
        return (not self.is_deleted()) and 0 <= q_i < self.n_q

    def get_slot_host(self, q_idx: int, *, agree: bool = True) -> dict[Any, Any]:
        import numpy as np

        del agree
        q_i = int(q_idx)
        if q_i < 0 or q_i >= self.n_q:
            raise IndexError(f"_HostSpillQView q={q_i} out of bounds for n_q={self.n_q}")
        out: dict[Any, Any] = {}
        for sh_i, q0, q1, dev in self._q_ranges:
            if q0 <= q_i < q1:
                _, buf = self._host_spill.shards[sh_i]
                if buf is not None:
                    arr = np.asarray(buf)
                    loc_q = q_i - q0
                    out[dev] = arr[loc_q : loc_q + 1]
        return out

    def put_slot_host(self, q_idx: int, slot_map) -> None:
        import numpy as np

        q_i = int(q_idx)
        smap = slot_map if isinstance(slot_map, dict) else dict(slot_map)
        for sh_i, q0, q1, dev in self._q_ranges:
            if q0 <= q_i < q1 and dev in smap:
                _, buf = self._host_spill.shards[sh_i]
                if buf is None:
                    continue
                new_row = np.asarray(smap[dev])
                loc_q = q_i - q0
                if isinstance(buf, np.ndarray) and buf.flags.writeable:
                    dst = buf[loc_q : loc_q + 1]
                    if not np.shares_memory(new_row, dst):
                        _parallel_copy_2d(dst, new_row)
                else:
                    w_buf = np.array(np.asarray(buf), copy=True, order="C")
                    self._host_spill.shards[sh_i] = (dev, w_buf)
                    _parallel_copy_2d(w_buf[loc_q : loc_q + 1], new_row)

    def release_slot(self, q_idx: int) -> None:
        del q_idx

    def is_deleted(self) -> bool:
        return self._host_spill.is_deleted()

    def delete(self) -> None:
        self._host_spill.delete()


def as_q_spill_view(spill) -> QSpillBase:
    """Adapt a :class:`QSpillBase` (no-op) or :class:`HostSpill` to the uniform :class:`QSpillBase` interface."""
    if is_q_spill(spill):
        return spill
    if isinstance(spill, HostSpill):
        return _HostSpillQView(spill)
    raise TypeError(
        f"as_q_spill_view expects QSpillBase (QHostSpill/QDiskSpill/QDiskSpillRowView) "
        f"or HostSpill; got {type(spill).__name__}"
    )


def _verified_local_nvme_dir() -> str | None:
    """Return a verified non-``tmpfs``/``ramfs`` local NVMe dir from ``BBPATH`` or ``SLURM_TMPDIR``."""
    from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path

    for env_key in ("BBPATH", "SLURM_TMPDIR"):
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            continue
        if not os.path.isdir(raw) or not os.access(raw, os.W_OK | os.X_OK):
            continue
        fs = fstype_of_path(raw)
        if not fs:
            continue
        fs_l = str(fs).strip().lower()
        if fs_l in ("tmpfs", "ramfs") or fs_l in _SHARED_FS_TYPES:
            continue
        return os.path.abspath(raw)
    return None


def _prefer_verified_local_nvme(chosen: str) -> str:
    """Prefer verified local NVMe over Lustre ``$PSCRATCH`` or other shared network filesystems."""
    nvme = _verified_local_nvme_dir()
    if not nvme:
        return chosen
    from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path

    chosen_abs = os.path.abspath(chosen)
    pscratch = os.environ.get("PSCRATCH", "").strip()
    under_pscratch = False
    if pscratch:
        ps_abs = os.path.abspath(pscratch).rstrip("/") or "/"
        under_pscratch = (chosen_abs == ps_abs or chosen_abs.startswith(ps_abs + "/"))
    fs_chosen = fstype_of_path(chosen_abs)
    is_shared = bool(fs_chosen and str(fs_chosen).strip().lower() in _SHARED_FS_TYPES)
    if is_shared or under_pscratch:
        return nvme
    return chosen


def resolve_scratch_dir(
    *objs,
    fallback=None,
    prefer_non_dvs: bool = False,
) -> str | None:
    """Resolve an explicit scratch directory from spill/store objects or path candidates.

    Walks ``objs`` in order, inspecting strings/``PathLike`` directly, then
    ``.scratch_dir`` / ``._scratch_dir`` / ``._scratch.{scratch_dir,_scratch_dir}``,
    and finally ``os.path.dirname(os.path.abspath(obj.path))``.  When
    ``prefer_non_dvs=True`` and multiple candidates exist, picks the first
    non-DVS candidate (via :func:`file_io.paths.dvs_reason`).  When a resolved
    directory resides on a shared filesystem (e.g. Lustre ``$PSCRATCH``) and a
    verified non-``tmpfs`` local NVMe directory (``BBPATH`` or ``SLURM_TMPDIR``)
    is available, auto-prefers local NVMe for rank-local scratch.
    """
    candidates: list[str] = []
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, (str, os.PathLike)):
            s = os.fspath(obj)
            if s:
                candidates.append(str(s))
            continue
        sdir = (
            getattr(obj, "scratch_dir", None)
            or getattr(obj, "_scratch_dir", None)
            or getattr(getattr(obj, "_scratch", None), "scratch_dir", None)
            or getattr(getattr(obj, "_scratch", None), "_scratch_dir", None)
        )
        if sdir:
            candidates.append(str(sdir))
            continue
        p = getattr(obj, "path", None)
        if p:
            candidates.append(os.path.dirname(os.path.abspath(os.fspath(p))))
    if candidates:
        chosen = candidates[0]
        if prefer_non_dvs and len(candidates) > 1:
            from file_io.paths import dvs_reason

            for cand in candidates:
                if dvs_reason(cand) is None:
                    chosen = cand
                    break
        return _prefer_verified_local_nvme(chosen)
    if fallback is not None:
        if isinstance(fallback, (str, os.PathLike)):
            fb = os.fspath(fallback)
            return _prefer_verified_local_nvme(str(fb)) if fb else None
        return resolve_scratch_dir(fallback, prefer_non_dvs=prefer_non_dvs)
    return None


def can_stream_host_disjoint(
    spills,
    mesh_xy,
    *,
    required_spec=None,
    require_mesh_match: bool = False,
) -> bool:
    """True when all non-None ``spills`` are :class:`QSpillBase` sharing a disjoint sharding across all ranks."""
    import jax

    live = [s for s in spills if s is not None]
    if not live or mesh_xy is None:
        return False
    if not all(is_q_spill(s) for s in live):
        return False
    sh0 = getattr(live[0], "sharding", None)
    mesh0 = getattr(sh0, "mesh", None)
    spec0 = getattr(sh0, "spec", None)
    if sh0 is None or mesh0 is None or spec0 is None or len(spec0) < 3:
        return False
    if require_mesh_match and mesh0 != mesh_xy:
        return False
    if required_spec is not None and tuple(spec0) != tuple(required_spec):
        return False
    if any(getattr(s, "sharding", None) != sh0 for s in live[1:]):
        return False
    mesh_axes = set(mesh0.axis_names)
    sharded_axes = {
        a for dim in spec0 for a in (dim if isinstance(dim, tuple) else (dim,))
        if isinstance(a, str)
    }
    if sharded_axes != mesh_axes:
        return False
    return bool(
        (int(mesh0.devices.size) == int(jax.device_count())
         and int(mesh_xy.devices.size) == int(jax.device_count()))
        or process_count() <= 1
    )


def iter_q_spill_slots(
    *spills,
    q_indices=None,
    flush_in: bool = True,
    agree: bool = True,
    skip_missing: bool = False,
):
    """Yield ``(q, (slot_0, slot_1, ...))`` across any mix of ``QSpillBase`` / ``HostSpill`` / ``None``.

    Flushes all unique disk inputs with ``agree=True`` when ``flush_in=True``,
    prefetches slot ``q_indices[0]`` before the first read and ``q_indices[i+1]``
    immediately after retrieving ``q_indices[i]`` so background POSIX reads
    overlap host compute on ``QDiskSpill`` while remaining zero-overhead on
    ``QHostSpill``.
    """
    adapted = tuple(
        None if sp is None else as_q_spill_view(sp) for sp in spills
    )
    unique_live: list[QSpillBase] = []
    seen_ids: set[int] = set()
    for sp in adapted:
        if sp is not None and id(sp) not in seen_ids:
            seen_ids.add(id(sp))
            unique_live.append(sp)
    if not unique_live:
        return
    if flush_in:
        for sp in unique_live:
            sp.flush(agree=True)
    if q_indices is None:
        q_seq = list(range(int(unique_live[0].shape[0])))
    else:
        q_seq = [int(q) for q in q_indices]
    if not q_seq:
        return
    q_first = q_seq[0]
    for sp in unique_live:
        if (not skip_missing) or sp.slot_valid(q_first):
            sp.prefetch(q_first)
    n_seq = len(q_seq)
    for idx, q in enumerate(q_seq):
        slots = tuple(
            None
            if (sp is None or (skip_missing and not sp.slot_valid(q)))
            else sp.get_slot_host(q, agree=agree)
            for sp in adapted
        )
        if idx + 1 < n_seq:
            q_nxt = q_seq[idx + 1]
            for sp in unique_live:
                if (not skip_missing) or sp.slot_valid(q_nxt):
                    sp.prefetch(q_nxt)
        yield q, slots


class QDiskSpillRowView(QSpillBase):
    """Zero-copy read-only logical row-subset view over a :class:`QDiskSpill`.

    Delegates the full ``QDiskSpill`` read contract (including ``closed``,
    ``nbytes_host``, ``nbytes_disk``, ``slot_valid``, ``path``, ``_agree_path``,
    ``scratch_dir``, ``_scratch_dir``, ``dev_stride_bytes``, ``slot_stride_bytes``,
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
    def scratch_dir(self) -> str | None:
        return (
            getattr(self._backing, "scratch_dir", None)
            or getattr(self._backing, "_scratch_dir", None)
        )

    @property
    def _scratch_dir(self):
        return self.scratch_dir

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

    def put_slot_host(self, *args, **kwargs) -> None:
        self._refuse_write("put_slot_host")

    def put_strip_async(self, *args, **kwargs) -> None:
        self._refuse_write("put_strip_async")

    def put_subtile_async(self, *args, **kwargs) -> None:
        self._refuse_write("put_subtile_async")

    def put_subtile_batch_async(self, *args, **kwargs) -> None:
        self._refuse_write("put_subtile_batch_async")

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

    def submit_read_strip(
        self, q_idx: int, byte_off: int, shape: tuple[int, ...], *, dontneed: bool = True,
    ):
        return self._backing.submit_read_strip(
            self._map_q(q_idx), byte_off, shape, dontneed=dontneed,
        )

    def finish_read_strip(
        self, tok, *, agree: bool = False, raise_err: bool = True, dontneed: bool = True,
    ):
        return self._backing.finish_read_strip(
            tok, agree=agree, raise_err=raise_err, dontneed=dontneed,
        )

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
    if isinstance(qspill, (QSpillBase, HostSpill)) or is_disk_spill(qspill):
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
    if isinstance(qspill, QSpillBase):
        return QHostSpill(
            shape=(len(rows), *tuple(int(s) for s in qspill.shape[1:])),
            dtype=np.dtype(qspill.dtype),
            sharding=qspill.sharding,
            q_shards=[
                dict(qspill.get_slot_host(r, agree=False)) if qspill.slot_valid(r) else None
                for r in rows
            ],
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
    disk = is_disk_spill(spill)
    is_cpu = _is_cpu_array(arr)
    shards = arr.addressable_shards
    cap = _pinned_burst_cap()
    eff_cap = min(cap, int(spill.max_stage_bytes)) if disk else cap
    n_loc = max(1, len(shards))
    per_q_bytes = (int(shards[0].data.nbytes) // max(1, w)) if shards else 0
    burst_bytes = (per_q_bytes * n_loc) if disk else per_q_bytes

    if shards and burst_bytes > eff_cap:
        if len(spill.shape) == 3:
            mu_loc, nu_loc = int(shards[0].data.shape[1]), int(shards[0].data.shape[2])
            write_q_host_subtile(
                spill, arr, rs=0, rlo=0, rhi=mu_loc, cs=0, clo=0, chi=nu_loc,
                q0=q0_i, delete=delete,
            )
            return
        strip_cap = (
            max(int(np.dtype(spill.dtype).itemsize), _double_buf_strip_cap(eff_cap) // n_loc)
            if disk else _double_buf_strip_cap(cap)
        )
        for i in range(w):
            q_idx = q0_i + i
            subs = []
            try:
                for shard in shards:
                    subs.append((shard.device, shard.data if w == 1 else _dynamic_slice_1q(shard.data, i)))
                if disk:
                    _stream_disk_nd_slot(spill, q_idx, subs, strip_cap=strip_cap, is_cpu=is_cpu)
                else:
                    slot = spill.q_shards[q_idx]
                    if slot is None:
                        slot = spill.q_shards[q_idx] = {}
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

    def _put_slot(q_idx: int, pairs, *, cpu_flag: bool) -> None:
        if disk:
            spill.put_async(
                q_idx,
                {dev: detach_host_array(buf, spill.dtype, is_cpu=cpu_flag) for dev, buf in pairs},
            )
        else:
            if spill.q_shards[q_idx] is None:
                spill.q_shards[q_idx] = {}
            for dev, buf in pairs:
                _store_writable_q_shard(spill, q_idx, dev, buf, is_cpu=cpu_flag)

    if is_cpu:
        raw_by_dev = [(sh.device, np.asarray(sh.data)) for sh in shards]
        for i in range(w):
            _put_slot(q0_i + i, [(dev, raw[i:i + 1]) for dev, raw in raw_by_dev], cpu_flag=True)
    elif w == 1:
        for shard in shards:
            if hasattr(shard.data, "copy_to_host_async"):
                shard.data.copy_to_host_async()
        _put_slot(q0_i, [(sh.device, sh.data) for sh in shards], cpu_flag=False)
    else:
        for i in range(w):
            subs = []
            try:
                for shard in shards:
                    sub = _dynamic_slice_1q(shard.data, i)
                    if hasattr(sub, "copy_to_host_async"):
                        sub.copy_to_host_async()
                    subs.append((shard.device, sub))
                _put_slot(q0_i + i, subs, cpu_flag=False)
            finally:
                for _, sub in subs:
                    if hasattr(sub, "delete") and not sub.is_deleted():
                        sub.delete()
    if delete and hasattr(arr, "delete") and not arr.is_deleted():
        arr.delete()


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
        self._copy_exec = None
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
            from file_io._rank_local_scratch import SerialLane, _get_shared_io_pool

            self._copy_exec = SerialLane(_get_shared_io_pool)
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
        disk = is_disk_spill(spill)
        kind = desc[0]
        extracted: list[tuple[Any, Any, bool]] = []
        try:
            if kind == "3d":
                for dev, sub in subs:
                    extracted.append((dev, np.asarray(sub)[0], _is_cpu_array(sub)))
            else:
                _, split_axis, keep_from, _dst_start, strip_len, ndim = desc
                src_sl = (
                    tuple(
                        slice(keep_from, strip_len) if ax == split_axis else slice(None)
                        for ax in range(ndim)
                    )
                    if keep_from > 0 else None
                )
                for dev, sub in subs:
                    raw = np.asarray(sub)
                    extracted.append((dev, raw[src_sl] if src_sl is not None else raw, _is_cpu_array(sub)))
            if disk:
                from file_io.slab_io import detach_host_array
                extracted = [
                    (dev, detach_host_array(view, spill.dtype, is_cpu=is_cpu), is_cpu)
                    for dev, view, is_cpu in extracted
                ]
        finally:
            for _, sub in subs:
                if hasattr(sub, "delete") and not sub.is_deleted():
                    sub.delete()

        if disk:
            if kind == "3d":
                _, tr0, _tr1, tc0, _tc1 = desc
                for dev, raw_c, _ in extracted:
                    spill.put_subtile_async(q0_i, dev, tr0, tc0, raw_c)
            else:
                _, split_axis, _kf, dst_start, _sl, _nd = desc
                axis_stride_bytes = int(
                    math.prod(int(s) for s in spill.local_shape[split_axis + 1:])
                ) * int(np.dtype(spill.dtype).itemsize)
                byte_off = int(dst_start) * axis_stride_bytes
                for dev, raw_c, _ in extracted:
                    spill.put_strip_async(q0_i, dev, byte_off, raw_c)
            return

        slot = spill.q_shards[q0_i]
        if kind == "3d":
            _, tr0, tr1, tc0, tc1 = desc
            copy_pairs = [(slot[dev][0, tr0:tr1, tc0:tc1], view) for dev, view, _ in extracted]
        else:
            _, split_axis, keep_from, dst_start, strip_len, ndim = desc
            dst_sl = tuple(
                slice(dst_start, dst_start + (strip_len - keep_from)) if ax == split_axis else slice(None)
                for ax in range(ndim)
            )
            copy_pairs = [(slot[dev][dst_sl], view) for dev, view, _ in extracted]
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

        def _launch_subs(desc, slice_fn):
            subs_t = []
            try:
                for sh in shards:
                    sub = slice_fn(sh.data)
                    if hasattr(sub, "copy_to_host_async"):
                        sub.copy_to_host_async()
                    subs_t.append((sh.device, sub))
            except BaseException:
                for _, sub in subs_t:
                    if hasattr(sub, "delete") and not sub.is_deleted():
                        sub.delete()
                raise
            sb = int(subs_t[0][1].nbytes) if subs_t else 0
            return (spill, q0_i, sb, desc, subs_t)

        if ndim == 3:
            nr, nc = local_shape[1], local_shape[2]
            row_bytes = max(1, nc * itemsize)
            if row_bytes <= strip_cap:
                strip_rows, strip_cols = max(1, min(nr, strip_cap // row_bytes)), nc
            else:
                strip_rows, strip_cols = 1, max(1, min(nc, strip_cap // max(1, itemsize)))
            tasks: list = [
                (r_off, min(strip_rows, nr - r_off), c_off, min(strip_cols, nc - c_off))
                for r_off in range(0, nr, strip_rows)
                for c_off in range(0, nc, strip_cols)
            ]
            if not tasks:
                if delete and hasattr(arr, "delete") and not arr.is_deleted():
                    arr.delete()
                return
            if not is_disk_spill(spill):
                self._ensure_writable_q_slot(spill, q0_i, shards)
            first_bytes = tasks[0][1] * tasks[0][3] * itemsize
            _launch_task = lambda t: _launch_subs(
                ("3d", t[0], t[0] + t[1], t[2], t[2] + t[3]),
                lambda d: _dynamic_slice_subtile_3d(d, 0, t[0], t[1], t[2], t[3]),
            )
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
            tasks = _strip_schedule(local_shape[split_axis], strip_len)
            if not is_disk_spill(spill):
                self._ensure_writable_q_slot(spill, q0_i, shards)
            first_bytes = max(1, (int(shards[0].data.nbytes) // max(1, local_shape[split_axis])) * strip_len)
            _launch_task = lambda t: _launch_subs(
                ("nd", split_axis, t[1], t[2], strip_len, ndim),
                lambda d: _dynamic_slice_dim(d, split_axis, t[0], strip_len),
            )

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
        if ex is not None:
            ex.shutdown(wait=True)

    def close(self, *, suppress_error: bool = False) -> None:
        """Drain pending copies and clear the FIFO copy lane."""
        try:
            if suppress_error:
                self.discard()
            else:
                self.flush()
        finally:
            self._disk_spills.clear()
            self._shutdown_exec()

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
            for ds in disk_spills:
                if ds.closed:
                    continue
                if active_err is None:
                    ds.flush(agree=True)
                else:
                    # Deadlock immunity: participate in agree_io_error for every tracked
                    # QDiskSpill using the identical (ds._agree_path, 'q_disk_spill.flush')
                    # key so peers never hang while this rank preserves active_err!
                    local_err: BaseException = active_err
                    try:
                        ds.flush(agree=False)
                    except BaseException as io_exc:  # noqa: BLE001
                        local_err = io_exc
                    if hasattr(ds, "agree_io"):
                        ds.agree_io("flush", context_error=local_err, full_stage="q_disk_spill.flush")
                    else:
                        try:
                            agree_io_error(
                                local_err,
                                path=getattr(ds, "_agree_path", ""),
                                stage="q_disk_spill.flush",
                            )
                        except BaseException:  # noqa: BLE001
                            continue
            if exc_type is None and flush_err is not None:
                raise flush_err
        finally:
            self._shutdown_exec()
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
    if is_disk_spill(spill) or not isinstance(spill, QHostSpill):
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
    if not isinstance(spill, QHostSpill):
        total = 0
        for q in range(int(spill.shape[0])):
            if spill.slot_valid(q):
                for buf in spill.get_slot_host(q, agree=False).values():
                    total += int(buf.nbytes)
        return total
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


class _DoubleBufferedH2DPipeline:
    """Bounded 2-strip ping-pong H2D pipeline with reusable host staging & exception-safe teardown.

    Keeps at most 2 strips in flight (``prev`` executing on device while ``cur`` packs/H2Ds),
    blocks + deletes ``prev`` device strips, releases reusable staging checkouts, invokes
    optional ``on_done(tok)`` once a slot's final strip completes, and guarantees zero
    leaked device arrays or stage checkouts on ``BaseException``.
    """

    def __init__(
        self,
        out,
        *,
        pipeline: bool = True,
        on_done: Callable[[Any], None] | None = None,
        delete_out_on_error: bool = True,
    ) -> None:
        self.out = out
        self.pipeline = bool(pipeline)
        self._on_done = on_done
        self._delete_out_on_error = bool(delete_out_on_error)
        self._prev_devs: tuple = ()
        self._prev_stack: contextlib.ExitStack | None = None
        self._prev_done_tok: Any = None
        self.step: int = 0

    @property
    def ping(self) -> int:
        return self.step & 1

    def stage_contiguous_shards(
        self,
        local_devices: list,
        view_fn: Callable[[Any], Any],
        dtype,
        *,
        add_leading_axis: bool = False,
        stage_cache: dict | None = None,
        cache_tag: int = 0,
    ) -> tuple[list[tuple[Any, Any]], contextlib.ExitStack]:
        """Pack per-device slices into C-contiguous views or ping-pong reusable stage buffers."""
        import numpy as np

        dt = np.dtype(dtype)
        stack = contextlib.ExitStack()
        n_loc = len(local_devices)
        ping_base = self.ping * n_loc
        local_pairs: list[tuple[Any, Any]] = []
        try:
            for dev_idx, dev in enumerate(local_devices):
                view = view_fn(dev)
                if view.flags.c_contiguous and view.dtype == dt:
                    stage = view[None, ...] if add_leading_axis else view
                else:
                    if stage_cache is not None:
                        key = (self.ping, dev, int(cache_tag), dt)
                        entry = stage_cache.get(key)
                        if entry is not None and entry[0].size >= view.size:
                            flat_buf = entry[0]
                        else:
                            flat_buf = np.empty((int(view.size),), dtype=dt, order="C")
                            stage_cache[key] = (flat_buf,)
                        buf = flat_buf[: view.size].reshape(view.shape)
                    else:
                        buf = stack.enter_context(
                            _checkout_reusable_stage_buf(
                                view.shape, dt, slot=ping_base + dev_idx,
                            )
                        )
                    if view.size > 0:
                        if view.dtype == dt:
                            if view.ndim == 3 and view.shape[0] == 1:
                                _parallel_copy_2d(buf[0], view[0])
                            else:
                                _parallel_copy_2d(buf, view)
                        else:
                            np.copyto(buf, view)
                    stage = buf[None, ...] if add_leading_axis else buf
                local_pairs.append((dev, stage))
        except BaseException:
            stack.close()
            raise
        return local_pairs, stack

    def _retire_prev(self, *, sync: bool = True) -> None:
        import jax

        if self._prev_devs:
            if sync and self.out is not None:
                jax.block_until_ready(self.out)
            for arr in self._prev_devs:
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
            self._prev_devs = ()
        if self._prev_stack is not None:
            self._prev_stack.close()
            self._prev_stack = None
        if self._prev_done_tok is not None:
            tok = self._prev_done_tok
            self._prev_done_tok = None
            if self._on_done is not None:
                self._on_done(tok)

    def submit(
        self,
        dev_arrays,
        update_fn: Callable,
        *,
        stage_stack: contextlib.ExitStack | None = None,
        done_token: Any = None,
    ):
        """Retire previous strip, invoke ``update_fn(self.out) -> new_out``, and track ``dev_arrays``."""
        import jax

        devs = (
            (dev_arrays,)
            if isinstance(dev_arrays, jax.Array) or not isinstance(dev_arrays, (tuple, list))
            else tuple(dev_arrays)
        )
        try:
            if self.pipeline:
                self._retire_prev(sync=True)
                self.out = update_fn(self.out)
                self._prev_devs = devs
                self._prev_stack = stage_stack
                self._prev_done_tok = done_token
                devs = ()
                stage_stack = None
            else:
                self.out = update_fn(self.out)
                jax.block_until_ready(self.out)
                for arr in devs:
                    if isinstance(arr, jax.Array) and not arr.is_deleted():
                        arr.delete()
                devs = ()
                if stage_stack is not None:
                    stage_stack.close()
                    stage_stack = None
                if done_token is not None and self._on_done is not None:
                    self._on_done(done_token)
            self.step += 1
            return self.out
        except BaseException:
            for arr in devs:
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
            if stage_stack is not None:
                stage_stack.close()
            raise

    def stage_and_submit(
        self,
        local_devices: list,
        view_fn: Callable[[Any], Any],
        dtype,
        global_shape: tuple[int, ...],
        sharding,
        update_fn: Callable,
        *,
        add_leading_axis: bool = False,
        done_token: Any = None,
        stage_cache: dict | None = None,
        cache_tag: int = 0,
    ):
        """Stage contiguous local shards, H2D via ``put_local_device_shards``, and submit donated update."""
        local_pairs, st_stack = self.stage_contiguous_shards(
            local_devices, view_fn, dtype,
            add_leading_axis=add_leading_axis,
            stage_cache=stage_cache, cache_tag=cache_tag,
        )
        try:
            strip_dev = put_local_device_shards(global_shape, sharding, local_pairs)
        except BaseException:
            st_stack.close()
            raise
        return self.submit(
            strip_dev,
            lambda dst: update_fn(dst, strip_dev),
            stage_stack=st_stack,
            done_token=done_token,
        )

    def abort(self) -> None:
        """Delete live in-flight strips (and ``self.out`` if owned) without blocking."""
        import jax

        for arr in self._prev_devs:
            if isinstance(arr, jax.Array) and not arr.is_deleted():
                arr.delete()
        self._prev_devs = ()
        if self._prev_stack is not None:
            self._prev_stack.close()
            self._prev_stack = None
        self._prev_done_tok = None
        if self._delete_out_on_error and isinstance(self.out, jax.Array) and not self.out.is_deleted():
            self.out.delete()

    def __enter__(self) -> "_DoubleBufferedH2DPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self._retire_prev(sync=True)


def _iter_disk_read_strips(spill, tasks, *, stage: str, dontneed: bool = True):
    """Double-buffered async POSIX strip iterator over ``(meta, q, byte_off, shape)`` tasks."""
    if not tasks:
        return
    cur_tok = None
    nxt_tok = None
    submit_kw = {} if dontneed else {"dontneed": False}
    finish_kw = {} if dontneed else {"dontneed": False}
    ctx_err: BaseException | None = None
    try:
        _, q0, off0, sh0 = tasks[0]
        cur_tok = spill.submit_read_strip(q0, off0, sh0, **submit_kw)
        for idx, (meta, _q, _off, _sh) in enumerate(tasks):
            if idx + 1 < len(tasks):
                _, qn, offn, shn = tasks[idx + 1]
                nxt_tok = spill.submit_read_strip(qn, offn, shn, **submit_kw)
            else:
                nxt_tok = None
            buf_map = spill.finish_read_strip(
                cur_tok, agree=False, raise_err=False, **finish_kw,
            )
            cur_tok = nxt_tok
            nxt_tok = None
            yield meta, buf_map
            del buf_map
    except BaseException as exc:  # noqa: BLE001
        ctx_err = exc
        raise
    finally:
        for tok in (cur_tok, nxt_tok):
            if tok is not None:
                try:
                    spill.finish_read_strip(
                        tok, agree=False, raise_err=False, **finish_kw,
                    )
                except BaseException as fin_exc:  # noqa: BLE001
                    if hasattr(spill, "record_io_error"):
                        spill.record_io_error(fin_exc)
        if hasattr(spill, "agree_io"):
            spill.agree_io(stage, context_error=ctx_err, full_stage=stage)
        else:
            err = getattr(spill, "worker_err", None) or ctx_err
            try:
                agree_io_error(err, path=getattr(spill, "_agree_path", ""), stage=stage)
            except RuntimeError:
                if ctx_err is None:
                    raise


def _get_stream_restore_q_fn(mesh, sh):
    """Cached axis-0 single-q ``dynamic_update_slice_in_dim`` donating ``dst``."""
    import jax

    u_key = (_stream_mesh_key(mesh), sh.spec)
    upd_fn = _STREAM_RESTORE_UPDATE_CACHE.get(u_key)
    if upd_fn is None:
        def _upd(dst, sl, q_idx):
            return jax.lax.dynamic_update_slice_in_dim(dst, sl, q_idx, axis=0)
        upd_fn = jax.jit(_upd, donate_argnums=(0,), out_shardings=sh)
        _STREAM_RESTORE_UPDATE_CACHE[u_key] = upd_fn
    return upd_fn


def _stream_q_slice_to_device(
    spill,
    q0_i: int,
    q1_i: int,
    *,
    local_devices: list | None = None,
    consume: bool = False,
):
    """Stream ``QHostSpill`` / ``QDiskSpill`` slots ``[q0_i:q1_i)`` onto device in bounded double-buffered strips."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    disk = is_disk_spill(spill)
    sh = spill.sharding
    mesh = sh.mesh
    q0_slot = None if disk else spill.get_slot_host(q0_i, agree=False)
    if local_devices is None:
        local_devices = (
            list(spill.local_devices)
            if disk else _ordered_local_devices(sh, list(q0_slot.keys()))
        )
    nq_out = int(q1_i) - int(q0_i)
    shape_t = (nq_out, *tuple(int(s) for s in spill.shape[1:]))
    n_loc_devs = max(1, len(local_devices))
    chunk_cap = _pinned_burst_cap()
    if disk:
        local_shape = tuple(int(s) for s in spill.local_shape)
        dt = np.dtype(spill.dtype)
        eff_cap = min(chunk_cap, int(spill.max_stage_bytes))
        strip_cap = max(int(dt.itemsize), _double_buf_strip_cap(eff_cap) // n_loc_devs)
        shard_1q_bytes = int(spill.dev_slot_bytes)
        burst_1q_bytes = shard_1q_bytes * n_loc_devs
    else:
        q0_sample = q0_slot[local_devices[0]]
        local_shape = tuple(int(s) for s in q0_sample.shape)
        dt = np.dtype(q0_sample.dtype)
        eff_cap = chunk_cap
        strip_cap = _double_buf_strip_cap(eff_cap)
        shard_1q_bytes = int(q0_sample.nbytes)
        burst_1q_bytes = shard_1q_bytes

    split_axis: int | None = None
    split_axis2: int | None = None
    split_strip_rows = 0
    split_pipeline = True
    if burst_1q_bytes > eff_cap and len(shape_t) >= 2:
        if disk:
            first_ax = next((ax for ax in range(1, len(shape_t)) if int(local_shape[ax]) > 1), None)
            if first_ax is not None:
                split_axis = first_ax
                row_bytes = max(1, shard_1q_bytes // int(local_shape[first_ax]))
                if row_bytes > eff_cap:
                    split_axis2 = next(
                        (ax for ax in range(first_ax + 1, len(shape_t)) if int(local_shape[ax]) > 1),
                        None,
                    )
                split_strip_rows = max(1, min(int(local_shape[first_ax]), strip_cap // row_bytes))
        else:
            first_ax = next((ax for ax in range(1, len(shape_t)) if int(local_shape[ax]) > 1), None)
            if first_ax is not None:
                local_len = int(local_shape[first_ax])
                row_bytes = max(1, shard_1q_bytes // local_len)
                if row_bytes <= strip_cap:
                    split_axis = first_ax
                    split_strip_rows = max(1, min(local_len, strip_cap // row_bytes))
                    split_pipeline = True
                elif row_bytes <= eff_cap:
                    split_axis = first_ax
                    split_strip_rows = max(1, min(local_len, eff_cap // row_bytes))
                    split_pipeline = False
                else:
                    split_axis = first_ax
                    split_axis2 = next(
                        (
                            ax for ax in range(first_ax + 1, len(shape_t))
                            if int(local_shape[ax]) > 1
                            and max(1, row_bytes // int(local_shape[ax])) <= eff_cap
                        ),
                        None,
                    )
                    if split_axis2 is None:
                        split_axis2 = next(
                            (ax for ax in range(first_ax + 1, len(shape_t)) if int(local_shape[ax]) > 1),
                            None,
                        )
                    split_strip_rows = 1
                    split_pipeline = False

    if split_axis is None and nq_out == 1:
        slot = spill.get_slot_host(q0_i, agree=False)
        arrays = [jax.device_put(np.ascontiguousarray(slot[dev]), dev) for dev in local_devices]
        out = jax.make_array_from_single_device_arrays(shape_t, sh, arrays)
        if consume:
            jax.block_until_ready(out)
            spill.release_slot(q0_i)
        return out

    out = _get_stream_restore_zeros_fn(mesh, shape_t, jnp.dtype(dt), sh)()
    rep = NamedSharding(mesh, _P())
    on_done = spill.release_slot if consume else None

    if split_axis is not None and split_axis2 is None:
        local_len = int(local_shape[split_axis])
        axis_factor = _spec_axis_factor(mesh, sh.spec, split_axis)
        upd_fn = _get_stream_restore_strip_fn(
            mesh, sh, ndim=len(shape_t), q_axis=0, row_axis=split_axis,
        )
        with _DoubleBufferedH2DPipeline(out, pipeline=split_pipeline, on_done=on_done) as pipe:
            if disk:
                row_bytes = max(1, shard_1q_bytes // local_len)
                tasks = [
                    (
                        (dst_q, src_q, r0, min(split_strip_rows, local_len - r0)),
                        src_q,
                        r0 * row_bytes,
                        (*local_shape[:split_axis], min(split_strip_rows, local_len - r0), *local_shape[split_axis + 1:]),
                    )
                    for dst_q, src_q in enumerate(range(q0_i, q1_i))
                    for r0 in range(0, local_len, split_strip_rows)
                ]
                for (dst_q, src_q, r0, cur_rows), buf_map in _iter_disk_read_strips(
                    spill, tasks, stage="q_disk_spill.stream_h2d",
                ):
                    strip_global_shape = tuple(
                        1 if ax == 0 else (axis_factor * cur_rows if ax == split_axis else shape_t[ax])
                        for ax in range(len(shape_t))
                    )
                    q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                    r0_dev = device_put_process_local_cached(np.int32(r0), rep)
                    strip_dev = put_local_device_shards(
                        strip_global_shape, sh, [(dev, buf_map[dev]) for dev in local_devices],
                    )
                    pipe.submit(
                        strip_dev,
                        lambda dst, _s=strip_dev, _q=q_dev, _r=r0_dev: upd_fn(dst, _s, _q, _r),
                        done_token=(src_q if r0 + cur_rows >= local_len else None),
                    )
            else:
                for dst_q, src_q in enumerate(range(q0_i, q1_i)):
                    slot = spill.get_slot_host(src_q, agree=False)
                    q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                    for r0 in range(0, local_len, split_strip_rows):
                        r1 = min(local_len, r0 + split_strip_rows)
                        cur_rows = r1 - r0
                        strip_global_shape = tuple(
                            1 if ax == 0 else (axis_factor * cur_rows if ax == split_axis else shape_t[ax])
                            for ax in range(len(shape_t))
                        )
                        sl_tup = tuple(
                            slice(r0, r1) if ax == split_axis else slice(None)
                            for ax in range(len(shape_t))
                        )
                        r0_dev = device_put_process_local_cached(np.int32(r0), rep)
                        pipe.stage_and_submit(
                            local_devices,
                            lambda dev, _slot=slot, _sl=sl_tup: _slot[dev][_sl],
                            dt,
                            strip_global_shape,
                            sh,
                            lambda dst, st, _q=q_dev, _r=r0_dev: upd_fn(dst, st, _q, _r),
                            done_token=(src_q if r1 >= local_len else None),
                        )
            return pipe.out

    if split_axis is not None and split_axis2 is not None:
        outer_len, inner_len = int(local_shape[split_axis]), int(local_shape[split_axis2])
        outer_bytes = max(1, shard_1q_bytes // outer_len)
        inner_bytes = max(1, outer_bytes // inner_len)
        strip_rows = max(1, min(inner_len, strip_cap // inner_bytes))
        pipe_2d = (strip_rows * inner_bytes) <= strip_cap
        af1 = _spec_axis_factor(mesh, sh.spec, split_axis)
        af2 = _spec_axis_factor(mesh, sh.spec, split_axis2)
        upd_2d_fn = _get_stream_restore_2d_strip_fn(
            mesh, sh, ndim=len(shape_t), q_axis=0, row_axis=split_axis, col_axis=split_axis2,
        )
        with _DoubleBufferedH2DPipeline(out, pipeline=pipe_2d, on_done=on_done) as pipe:
            if disk:
                tasks2 = [
                    (
                        (dst_q, src_q, o0, r0, min(strip_rows, inner_len - r0)),
                        src_q,
                        o0 * outer_bytes + r0 * inner_bytes,
                        tuple(
                            1 if ax == split_axis else (
                                min(strip_rows, inner_len - r0) if ax == split_axis2 else local_shape[ax]
                            )
                            for ax in range(len(shape_t))
                        ),
                    )
                    for dst_q, src_q in enumerate(range(q0_i, q1_i))
                    for o0 in range(outer_len)
                    for r0 in range(0, inner_len, strip_rows)
                ]
                for (dst_q, src_q, o0, r0, cur_rows), buf_map in _iter_disk_read_strips(
                    spill, tasks2, stage="q_disk_spill.stream_h2d",
                ):
                    strip_global_shape = tuple(
                        1 if ax == 0 else (
                            af1 if ax == split_axis else (
                                af2 * cur_rows if ax == split_axis2 else shape_t[ax]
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
                    pipe.submit(
                        strip_dev,
                        lambda dst, _s=strip_dev, _q=q_dev, _o=o0_dev, _r=r0_dev: upd_2d_fn(dst, _s, _q, _o, _r),
                        done_token=(src_q if (o0 + 1 >= outer_len and r0 + cur_rows >= inner_len) else None),
                    )
            else:
                for dst_q, src_q in enumerate(range(q0_i, q1_i)):
                    slot = spill.get_slot_host(src_q, agree=False)
                    q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
                    for o0 in range(outer_len):
                        o0_dev = device_put_process_local_cached(np.int32(o0), rep)
                        for r0 in range(0, inner_len, strip_rows):
                            r1 = min(inner_len, r0 + strip_rows)
                            cur_rows = r1 - r0
                            strip_global_shape = tuple(
                                1 if ax == 0 else (
                                    af1 if ax == split_axis else (
                                        af2 * cur_rows if ax == split_axis2 else shape_t[ax]
                                    )
                                )
                                for ax in range(len(shape_t))
                            )
                            sl_tup = tuple(
                                slice(o0, o0 + 1) if ax == split_axis else (
                                    slice(r0, r1) if ax == split_axis2 else slice(None)
                                )
                                for ax in range(len(shape_t))
                            )
                            r0_dev = device_put_process_local_cached(np.int32(r0), rep)
                            pipe.stage_and_submit(
                                local_devices,
                                lambda dev, _slot=slot, _sl=sl_tup: _slot[dev][_sl],
                                dt,
                                strip_global_shape,
                                sh,
                                lambda dst, st, _q=q_dev, _o=o0_dev, _r=r0_dev: upd_2d_fn(dst, st, _q, _o, _r),
                                done_token=(src_q if (o0 + 1 >= outer_len and r1 >= inner_len) else None),
                            )
            return pipe.out

    upd_fn = _get_stream_restore_q_fn(mesh, sh)
    q1_shape = (1, *shape_t[1:])
    whole_pipe = (not disk) and (shard_1q_bytes <= strip_cap)
    with _DoubleBufferedH2DPipeline(out, pipeline=whole_pipe, on_done=on_done) as pipe:
        for dst_q, (src_q, (slot,)) in enumerate(
            iter_q_spill_slots(spill, q_indices=range(q0_i, q1_i), flush_in=False, agree=False)
        ):
            q_dev = device_put_process_local_cached(np.int32(dst_q), rep)
            sl = put_local_device_shards(
                q1_shape, sh, [(dev, slot[dev]) for dev in local_devices],
            )
            del slot
            pipe.submit(sl, lambda dst, _s=sl, _q=q_dev: upd_fn(dst, _s, _q), done_token=src_q)
        return pipe.out


def _stream_q_disk_slice_to_device(spill, q0_i: int, q1_i: int, *, consume: bool = False):
    """Stream ``QDiskSpill`` slots ``[q0_i:q1_i)`` onto device in bounded double-buffered strips."""
    return _stream_q_slice_to_device(spill, q0_i, q1_i, consume=consume)


def _stream_q_host_slice_to_device(
    spill: QHostSpill, q0_i: int, q1_i: int, *, local_devices: list, consume: bool = False,
):
    """Stream ``QHostSpill`` slots ``[q0_i:q1_i)`` onto device in bounded double-buffered strips."""
    return _stream_q_slice_to_device(
        spill, q0_i, q1_i, local_devices=local_devices, consume=consume,
    )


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
    if is_q_spill(spill):
        disk = is_disk_spill(spill)
        sh = spill.sharding
        if not disk:
            for q in range(q0_i, q1_i):
                if not spill.slot_valid(q):
                    raise RuntimeError(
                        f"QHostSpill slot q={q} is unallocated or was already released")
            q0_slot = spill.get_slot_host(q0_i, agree=False)
            local_devices = _ordered_local_devices(sh, list(q0_slot.keys()))
            sample = q0_slot[local_devices[0]]
            local_tail = tuple(int(s) for s in sample.shape[1:])
            dt = sample.dtype
            eff_cap = _pinned_burst_cap()
            total_slice_bytes = (q1_i - q0_i) * int(sample.nbytes)
        else:
            local_devices = list(spill.local_devices)
            local_tail = tuple(int(s) for s in spill.local_shape[1:])
            dt = spill.dtype
            eff_cap = min(_pinned_burst_cap(), int(spill.max_stage_bytes))
            total_slice_bytes = (q1_i - q0_i) * int(spill.dev_slot_bytes) * max(1, len(local_devices))
        mesh = getattr(sh, "mesh", None)
        if (mesh is not None and not _is_cpu_devices(local_devices)
                and total_slice_bytes > eff_cap
                and ((q1_i - q0_i) > 1 or len(out_shape) >= 2)):
            return _stream_q_slice_to_device(
                spill, q0_i, q1_i, local_devices=local_devices, consume=False,
            )
        if q1_i - q0_i == 1:
            slot = spill.get_slot_host(q0_i, agree=False)
            arrays = [jax.device_put(slot[dev], dev) for dev in local_devices]
        else:
            cats = {
                dev: np.empty((q1_i - q0_i, *local_tail), dtype=dt, order="C")
                for dev in local_devices
            }
            for idx_q, (_q, (slot,)) in enumerate(
                iter_q_spill_slots(spill, q_indices=range(q0_i, q1_i), flush_in=False, agree=False)
            ):
                for dev in local_devices:
                    _parallel_copy_2d(cats[dev][idx_q:idx_q + 1], slot[dev])
            arrays = [jax.device_put(cats[dev], dev) for dev in local_devices]
        return jax.make_array_from_single_device_arrays(out_shape, sh, arrays)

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
                    tmp_spill = QHostSpill(
                        shape=out_shape,
                        dtype=np.dtype(sample_1q.dtype),
                        sharding=sh,
                        q_shards=[
                            {dev: np.asarray(shard_by_dev[dev])[q:q + 1] for dev in local_devices}
                            for q in range(q0_i, q1_i)
                        ],
                    )
                    return _stream_q_slice_to_device(
                        tmp_spill, 0, q1_i - q0_i,
                        local_devices=local_devices, consume=False)
        arrays = [
            (
                buf.copy() if (q0_i == 0 and q1_i == int(buf.shape[0])) else buf[q0_i:q1_i]
            ) if isinstance(buf, jax.Array) else jax.device_put(
                np.ascontiguousarray(buf[q0_i:q1_i]), dev
            )
            for dev, buf in spill.shards
        ]
        return jax.make_array_from_single_device_arrays(out_shape, spill.sharding, arrays)

    raise TypeError(f"Expected HostSpill or QHostSpill, got {type(spill).__name__}")


def _restore_q_host_spill_direct(spill: QHostSpill, *, consume: bool = False):
    """Direct host-to-device restore (CPU path and small single-q restores)."""
    import jax
    import numpy as np

    nq = int(spill.shape[0])
    q0_slot = spill.get_slot_host(0, agree=False)
    local_devices = _ordered_local_devices(spill.sharding, list(q0_slot.keys()))
    is_cpu = _is_cpu_devices(local_devices)
    if nq == 1:
        arrays = [jax.device_put(np.ascontiguousarray(q0_slot[dev]), dev) for dev in local_devices]
    else:
        cats = {
            dev: np.empty(
                (nq, *tuple(int(s) for s in q0_slot[dev].shape[1:])),
                dtype=q0_slot[dev].dtype, order="C",
            )
            for dev in local_devices
        }
        for q in range(nq):
            slot = q0_slot if q == 0 else spill.get_slot_host(q, agree=False)
            for dev in local_devices:
                _parallel_copy_2d(cats[dev][q:q + 1], slot[dev])
            if consume:
                spill.release_slot(q)
        arrays = [jax.device_put(cats[dev], dev) for dev in local_devices]
        del cats
    out = jax.make_array_from_single_device_arrays(spill.shape, spill.sharding, arrays)
    if not is_cpu:
        jax.block_until_ready(out)
    if consume and nq == 1:
        spill.release_slot(0)
    return out


def restore_q_host_spill(spill: QHostSpill, *, consume: bool = False):
    """Restore all ``nq`` rows of a :class:`QHostSpill` or :class:`QDiskSpill` into one sharded ``jax.Array``."""
    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    if nq == 0:
        raise ValueError("Cannot restore an empty QHostSpill (nq == 0)")
    disk = is_disk_spill(spill)
    mesh = getattr(spill.sharding, "mesh", None)
    if disk:
        local_devices = list(spill.local_devices)
        eff_cap = min(_pinned_burst_cap(), int(spill.max_stage_bytes))
        burst_1q = int(spill.dev_slot_bytes) * max(1, len(local_devices))
    else:
        for q in range(nq):
            if not spill.slot_valid(q):
                raise RuntimeError(f"QHostSpill slot q={q} is unallocated or was already released")
        q0_slot = spill.get_slot_host(0, agree=False)
        local_devices = _ordered_local_devices(spill.sharding, list(q0_slot.keys()))
        eff_cap = _pinned_burst_cap()
        burst_1q = int(q0_slot[local_devices[0]].nbytes)
    if mesh is not None and not _is_cpu_devices(local_devices) and (nq > 1 or burst_1q > eff_cap):
        return restore_q_host_spill_streaming(spill, consume=consume)
    if disk:
        out = slice_host_spill(spill, 0, nq)
        if not _is_cpu_devices(local_devices):
            import jax
            jax.block_until_ready(out)
        if consume:
            spill.close(suppress_error=False, agree=True)
        else:
            spill.check_errors(agree=True, stage="q_disk_spill.restore")
        return out
    return _restore_q_host_spill_direct(spill, consume=consume)


_STREAM_RESTORE_ZEROS_CACHE: dict[tuple, Any] = {}
_STREAM_RESTORE_UPDATE_CACHE: dict[tuple, Any] = {}
_STREAM_RESTORE_STRIP_CACHE: dict[tuple, Any] = {}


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


def _get_stream_restore_axes_fn(mesh, sh, *, ndim: int, axes: tuple[int, ...]):
    """Cached rank-local ``shard_map`` multi-axis strip updater (zero collectives, in-place donation)."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as _P

    spec_raw = tuple(sh.spec)
    nd = int(ndim)
    ax_t = tuple(int(a) for a in axes)
    spec_full = _P(*(spec_raw + (None,) * max(0, nd - len(spec_raw))))
    key = (_stream_mesh_key(mesh), spec_raw, nd, ax_t)
    upd_fn = _STREAM_RESTORE_STRIP_CACHE.get(key)
    if upd_fn is None:
        ax_pos = {a: i for i, a in enumerate(ax_t)}

        @partial(
            shard_map,
            mesh=mesh,
            in_specs=(spec_full, spec_full, *(_P() for _ in ax_t)),
            out_specs=spec_full,
            check_vma=False,
        )
        def _upd_strip(local_dst, local_strip, *offs):
            zero = jnp.int32(0)
            starts = tuple(offs[ax_pos[ax]] if ax in ax_pos else zero for ax in range(nd))
            return jax.lax.dynamic_update_slice(local_dst, local_strip, starts)

        upd_fn = jax.jit(_upd_strip, donate_argnums=(0,), out_shardings=sh)
        _STREAM_RESTORE_STRIP_CACHE[key] = upd_fn
    return upd_fn


def _get_stream_restore_strip_fn(mesh, sh, *, ndim: int, q_axis: int, row_axis: int):
    return _get_stream_restore_axes_fn(mesh, sh, ndim=ndim, axes=(int(q_axis), int(row_axis)))


def _get_stream_restore_2d_strip_fn(
    mesh, sh, *, ndim: int, q_axis: int, row_axis: int, col_axis: int,
):
    return _get_stream_restore_axes_fn(
        mesh, sh, ndim=ndim, axes=(int(q_axis), int(row_axis), int(col_axis)),
    )


def restore_q_host_spill_streaming(spill: QHostSpill, *, consume: bool = False):
    """Restore a :class:`QHostSpill` / :class:`QDiskSpill` to device in bounded H2D chunks."""
    import jax

    _assert_leading_q_unsharded(spill.sharding)
    nq = int(spill.shape[0])
    if nq == 0:
        raise ValueError("Cannot restore an empty QHostSpill (nq == 0)")
    disk = is_disk_spill(spill)
    mesh = getattr(spill.sharding, "mesh", None)
    if disk:
        local_devices = list(spill.local_devices)
        if mesh is None or _is_cpu_devices(local_devices):
            out = slice_host_spill(spill, 0, nq)
        else:
            out = _stream_q_slice_to_device(spill, 0, nq, local_devices=local_devices, consume=consume)
        if consume:
            spill.close(suppress_error=False, agree=True)
        else:
            spill.check_errors(agree=True, stage="q_disk_spill.restore")
        return out
    for q in range(nq):
        if not spill.slot_valid(q):
            raise RuntimeError(f"QHostSpill slot q={q} is unallocated or was already released")
    q0_slot = spill.get_slot_host(0, agree=False)
    local_devices = _ordered_local_devices(spill.sharding, list(q0_slot.keys()))
    if mesh is None or _is_cpu_devices(local_devices):
        return _restore_q_host_spill_direct(spill, consume=consume)
    if nq == 1 and int(q0_slot[local_devices[0]].nbytes) <= _pinned_burst_cap():
        out = slice_host_spill(spill, 0, 1)
        jax.block_until_ready(out)
        if consume:
            release_q_slice(spill, 0, 1)
        return out
    return _stream_q_slice_to_device(spill, 0, nq, local_devices=local_devices, consume=consume)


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
    """Restore a :class:`QDiskSpill`, :class:`QHostSpill`, or :class:`HostSpill` to device, or pass through a ``jax.Array``."""
    if is_q_spill(obj):
        if is_disk_spill(obj):
            local_devices = list(obj.local_devices)
        else:
            local_devices = (
                list(obj.get_slot_host(0, agree=False).keys())
                if (int(obj.shape[0]) > 0 and obj.slot_valid(0))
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
    if isinstance(obj, QSpillBase):
        obj.delete()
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


def stream_q_host_row_slab_4d(
    spill: QHostSpill,
    slab_start: int,
    slab_rows: int,
    sharding_4d,
    *,
    consume: bool = False,
):
    """Stream local rows ``[slab_start, slab_start + slab_rows)`` from a 3D :class:`QHostSpill` or :class:`QDiskSpill` into 4D."""
    nq = int(spill.shape[0])
    if is_disk_spill(spill):
        if nq == 0 or spill.closed or len(spill.local_shape) != 3:
            raise RuntimeError("MemoryPoleSource.read_row_slab: QDiskSpill is empty, closed, or non-3D")
        local_cols = int(spill.local_shape[2])
    else:
        if nq == 0 or not spill.slot_valid(0):
            raise RuntimeError("MemoryPoleSource.read_row_slab: QHostSpill is empty or released")
        local_cols = int(next(iter(spill.get_slot_host(0, agree=False).values())).shape[2])
    return stream_q_host_subtile_4d(
        spill, int(slab_start), int(slab_rows), 0, local_cols,
        sharding_4d, consume=bool(consume),
    )


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_zeros_fn(global_shape: tuple[int, ...], j_dtype, sharding_4d):
    import jax
    import jax.numpy as jnp

    return jax.jit(lambda: jnp.zeros(global_shape, dtype=j_dtype), out_shardings=sharding_4d)


@functools.lru_cache(maxsize=32)
def _get_unmeshed_stream_upd_4d_fn(sharding_4d):
    import jax
    import jax.numpy as jnp

    return jax.jit(
        lambda dst, st, qi, ri, ci: jax.lax.dynamic_update_slice(dst, st, (jnp.int32(0), qi, ri, ci)),
        donate_argnums=(0,),
        out_shardings=sharding_4d,
    )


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
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D :class:`QHostSpill` or :class:`QDiskSpill` into 4D."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as _P

    _assert_leading_q_unsharded(spill.sharding)
    disk = is_disk_spill(spill)
    nq = int(spill.shape[0])
    if disk:
        if nq == 0 or spill.closed or len(spill.local_shape) != 3:
            raise RuntimeError("stream_q_host_subtile_4d: QDiskSpill is empty, closed, or non-3D")
        local_devices = _ordered_local_devices(sharding_4d, list(spill.local_devices))
        local_rows_tot, local_cols_tot = int(spill.local_shape[1]), int(spill.local_shape[2])
        dt = np.dtype(spill.dtype)
    else:
        if nq == 0 or not spill.slot_valid(0):
            raise RuntimeError("stream_q_host_subtile_4d: QHostSpill is empty or released")
        for q in range(nq):
            if not spill.slot_valid(q):
                raise RuntimeError(
                    f"stream_q_host_subtile_4d: q={q} was already released from QHostSpill"
                )
        q0_slot = spill.get_slot_host(0, agree=False)
        local_devices = _ordered_local_devices(sharding_4d, list(q0_slot.keys()))
        q0_sample = q0_slot[local_devices[0]]
        local_rows_tot, local_cols_tot = int(q0_sample.shape[1]), int(q0_sample.shape[2])
        dt = np.dtype(q0_sample.dtype)

    r0, sm, c0, sn = int(rs), int(S_mu), int(cs), int(S_nu)
    r1, c1 = r0 + sm, c0 + sn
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
    itemsize = int(dt.itemsize)
    n_loc_devs = max(1, len(local_devices))
    chunk_cap = _pinned_burst_cap()
    eff_cap = min(chunk_cap, int(spill.max_stage_bytes)) if disk else chunk_cap
    subtile_total_bytes = nq * sm * sn * itemsize * (n_loc_devs if disk else 1)

    if sm == 0 or sn == 0:
        if mesh is not None:
            out = _get_stream_restore_zeros_fn(mesh, global_shape, jnp.dtype(dt), sharding_4d)()
            jax.block_until_ready(out)
        else:
            out = restore_from_host(HostSpill(
                shape=global_shape,
                sharding=sharding_4d,
                shards=[(dev, np.empty((1, nq, sm, sn), dtype=dt, order="C")) for dev in local_devices],
            ))
        if disk:
            spill.check_errors(agree=True, stage="q_disk_spill.subtile_4d")
            if consume:
                spill.close(suppress_error=False, agree=True)
        elif consume:
            release_q_slice(spill, 0, nq)
        return out

    if disk:
        full_row_bytes = max(1, local_cols_tot * itemsize)
        dev_strip_cap = max(itemsize, _double_buf_strip_cap(eff_cap) // n_loc_devs)
        read_strip_rows = max(1, min(max(1, sm), dev_strip_cap // full_row_bytes))
        strip_dontneed = bool(c0 == 0 and c1 == local_cols_tot)
        disk_tasks = [
            ((q, r_rel, min(read_strip_rows, sm - r_rel)), q, (r0 + r_rel) * full_row_bytes,
             (1, min(read_strip_rows, sm - r_rel), local_cols_tot))
            for q in range(nq)
            for r_rel in range(0, sm, read_strip_rows)
        ]

    use_cpu_fast = (
        (mesh is None or (_is_cpu_devices(local_devices) and subtile_total_bytes <= eff_cap))
        if disk else
        ((mesh is None or _is_cpu_devices(local_devices)) and subtile_total_bytes <= eff_cap)
    )
    if use_cpu_fast:
        cats = {dev: np.empty((1, nq, sm, sn), dtype=dt, order="C") for dev in local_devices}
        if disk:
            for (q, r_rel, h), buf_map in _iter_disk_read_strips(
                spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed,
            ):
                for dev in local_devices:
                    _parallel_copy_2d(cats[dev][0, q, r_rel : r_rel + h, :], buf_map[dev][0, :, c0:c1])
                if consume and (r_rel + h) >= sm:
                    spill.release_slot(q)
        else:
            if nq > 1 and consume and len(local_devices) == 1:
                _advise_hugepage(cats[local_devices[0]])
            for q in range(nq):
                slot = spill.get_slot_host(q, agree=False)
                for dev in local_devices:
                    _parallel_copy_2d(cats[dev][0, q], slot[dev][0, r0:r1, c0:c1])
                if consume:
                    spill.release_slot(q)
        out = restore_from_host(HostSpill(
            shape=global_shape,
            sharding=sharding_4d,
            shards=[(dev, cats[dev]) for dev in local_devices],
        ))
        if disk and consume:
            spill.close(suppress_error=False, agree=True)
        return out

    j_dtype = jnp.dtype(dt)
    if mesh is not None:
        out = _get_stream_restore_zeros_fn(mesh, global_shape, j_dtype, sharding_4d)()
        upd_4d_fn = _get_stream_restore_2d_strip_fn(
            mesh, sharding_4d, ndim=4, q_axis=1, row_axis=2, col_axis=3,
        )
        rep = NamedSharding(mesh, _P())
        _put_idx = lambda val: device_put_process_local_cached(np.int32(val), rep)
    else:
        out = _get_unmeshed_stream_zeros_fn(global_shape, j_dtype, sharding_4d)()
        upd_4d_fn = _get_unmeshed_stream_upd_4d_fn(sharding_4d)
        _idx_dev = local_devices[0]
        _put_idx = lambda val: jax.device_put(np.int32(val), _idx_dev)

    if disk:
        col_chunk = max(1, min(sn, dev_strip_cap // max(1, itemsize)))
        def _row_strips():
            for (q, r_rel, h), buf_map in _iter_disk_read_strips(
                spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed,
            ):
                sc = sn if (h * sn * itemsize <= dev_strip_cap) else col_chunk
                yield q, r_rel, h, buf_map, slice(None), sc
    else:
        strip_cap = _double_buf_strip_cap(chunk_cap)
        row_bytes = max(1, sn * itemsize)
        if row_bytes <= strip_cap:
            s_rows, s_cols = max(1, min(sm, strip_cap // row_bytes)), sn
        else:
            s_rows, s_cols = 1, max(1, min(sn, strip_cap // max(1, itemsize)))
        def _row_strips():
            for q in range(nq):
                slot = spill.get_slot_host(q, agree=False)
                for r_rel in range(0, sm, s_rows):
                    h = min(s_rows, sm - r_rel)
                    yield q, r_rel, h, slot, slice(r0 + r_rel, r0 + r_rel + h), s_cols

    on_done = spill.release_slot if consume else None
    with _DoubleBufferedH2DPipeline(out, pipeline=True, on_done=on_done) as pipe:
        for q, r_rel, h, buf_map, r_sl, strip_cols in _row_strips():
            q_dev = _put_idx(q)
            r_dev = _put_idx(r_rel)
            is_last_r = (r_rel + h >= sm)
            for c_rel in range(0, sn, strip_cols):
                w = min(strip_cols, sn - c_rel)
                c_src0, c_src1 = c0 + c_rel, c0 + c_rel + w
                c_dev = _put_idx(c_rel)
                pipe.stage_and_submit(
                    local_devices,
                    lambda dev, _bm=buf_map, _rs=r_sl, _c0=c_src0, _c1=c_src1: _bm[dev][:, _rs, _c0:_c1],
                    dt,
                    (1, 1, px * h, py * w),
                    sharding_4d,
                    lambda dst, st, _q=q_dev, _r=r_dev, _c=c_dev: upd_4d_fn(dst, st, _q, _r, _c),
                    add_leading_axis=True,
                    done_token=(q if (is_last_r and c_rel + w >= sn) else None),
                )
        out = pipe.out
    if disk and consume:
        spill.close(suppress_error=False, agree=True)
    return out


_stream_q_disk_subtile_4d = stream_q_host_subtile_4d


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

    def _submit_disk_batch(batch: list[tuple[int, Any, int, int, Any]]) -> None:
        if not batch:
            return
        batch_fn = getattr(spill, "put_subtile_batch_async", None)
        if callable(batch_fn):
            batch_fn(batch)
        else:
            for q_i, dev_i, r_i, c_i, blk_i in batch:
                spill.put_subtile_async(q_i, dev_i, r_i, c_i, blk_i)

    if is_cpu and total_live_bytes <= chunk_cap:
        from file_io.slab_io import detach_host_array
        if disk_mode:
            disk_batch: list[tuple[int, Any, int, int, Any]] = []
            disk_batch_bytes = 0
            for shard in shards:
                dev = shard.device
                raw = np.asarray(shard.data)
                for iq in range(nq_sub):
                    blk_c = detach_host_array(raw[iq, rlo_i:rhi_i, clo_i:chi_i], dt, is_cpu=True)
                    blk_b = int(blk_c.nbytes)
                    if disk_batch and disk_batch_bytes + blk_b > chunk_cap:
                        _submit_disk_batch(disk_batch)
                        disk_batch = []
                        disk_batch_bytes = 0
                    disk_batch.append((q0_i + iq, dev, dst_r0, dst_c0, blk_c))
                    disk_batch_bytes += blk_b
            _submit_disk_batch(disk_batch)
        else:
            for shard in shards:
                dev = shard.device
                raw = np.asarray(shard.data)
                for iq in range(nq_sub):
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
        disk_batch_gpu: list[tuple[int, Any, int, int, Any]] = []
        disk_batch_gpu_bytes = 0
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
                        blk_b = int(blk_c.nbytes)
                        if disk_batch_gpu and disk_batch_gpu_bytes + blk_b > chunk_cap:
                            _submit_disk_batch(disk_batch_gpu)
                            disk_batch_gpu = []
                            disk_batch_gpu_bytes = 0
                        disk_batch_gpu.append((q0_i + iq_c, dev, tr0, tc0, blk_c))
                        disk_batch_gpu_bytes += blk_b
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
            if disk_mode and disk_batch_gpu:
                _submit_disk_batch(disk_batch_gpu)
                disk_batch_gpu = []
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


def _host_gather(arr, tiled, *, site: str | None = None):
    """Every rank's equal-shape host ``arr`` through the host control store.

    Prepends an 80-byte ``(dtype_hash, nbytes, site_hash, site_label)`` header
    per rank inside :func:`reduce_bytes_to_all` and verifies all ranks arrived
    from the same call site (``GATE host-gather-site-mismatch``) with identical
    ``(dtype_hash, nbytes)`` (``GATE host-gather-mismatch``) before
    concatenation, while attaching the caller ``file:line`` to every 60 s
    control-plane heartbeat.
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
