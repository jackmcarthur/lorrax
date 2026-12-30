"""THE LORRAX runtime: one startup call, one order, one honest report.

Every core driver needs the identical thing done in the identical order
before any physics runs::

    from runtime import initialize_communicator_stack
    RUNTIME = initialize_communicator_stack()   # BEFORE ``import jax``
    import jax
    import jaxlib
    ...
    mesh_xy = RUNTIME.mesh

The adopters (2026-08-01) are the seven chain drivers — ``gw.gw_jax``,
``centroid.kmeans_cli``, ``psp.get_dipole_mtxels``, ``gw.kin_ion_io``,
``bandstructure.htransform``, ``bse.bse_jax`` and ``bse.exciton_bands`` —
each making exactly ONE module-top call, gated per driver by
``tools/lint/test_crossfile_requests.py`` (the R1 audit).  Since 2026-08-27 the BSE
CLIs that take ``--px/--py`` do not reshape: all six resolve the flags through
``bse.bse_ring_comm.create_mesh_xy_from_flags``, which returns this startup
mesh itself when they are omitted and refuses any shape that is not it, so the
run has exactly one mesh object.  :meth:`RuntimeStack.reshape` remains for
``gw.downfold_cli``, its only caller.  Only square meshes are supported (repo
``docs/architecture/decisions.md`` 2026-08-01); both paths refuse
``px != py``.

:func:`initialize_communicator_stack` is that call.  It resolves the JAX
environment, installs the fail-fast excepthook, states the CPU-collectives
transport, skips the CUDA plugin on a CPU-only run, initialises
``jax.distributed``, resolves GPU-or-CPU, builds the run's device mesh with
every MPI/NCCL communicator it needs already created, arms the persistent
compile cache, and prints a rank-0 block stating every choice it made where
more than one was possible.  The order is load-bearing and is documented,
step by step with the reason for each step, on the function itself.

WHY IT IS ONE FUNCTION.  These pieces existed before; they were called by
five drivers in four different orders, and the order decides the answer.
The first ``jax.devices()`` freezes the platform and the allocator, so an
``os.environ.setdefault`` after it sets a string and changes nothing —
measured, job 7882443: two runs with byte-identical ``os.environ`` and
``bytes_limit`` 11.805 GB vs 0.000 GB.  ``os.environ`` is a false witness
for allocator state, which is why the report reads the live client.

THE PIECES ARE STILL PUBLIC, and :func:`bootstrap` still bundles the
env/distributed/CPU-fallback half exactly as it did — that is what
:func:`initialize_communicator_stack` calls, so there is one implementation
of the order rather than two.  A driver that genuinely cannot take a mesh
at import time can still call :func:`bootstrap`; it then owns the mesh, the
warm-up and the report itself, and it will drift, which is the situation
this module exists to end.

This module imports jax only inside function bodies, so importing it costs
nothing and the env defaults it sets are in place before jax reads them.
The distributed guard is jax's own ``jax.distributed.is_initialized()`` and
the mesh guard (``_STACK``) a module global: both hazards are per process.
"""
from __future__ import annotations

import os

# FIRST, before every other import: OpenBLAS reads OPENBLAS_THREAD_TIMEOUT
# once, when each copy is mapped (numpy's at ``import numpy``, scipy's at the
# first ``scipy.linalg``), so the default must be in the environment before
# anything here can map one.  ``runtime.blas_env`` owns the setting, the
# per-library census and GATE blas_spin (enforced in :func:`bootstrap`).
from .blas_env import STATE as _BLAS_TUNE_STATE
from .blas_env import tune_at_import as _tune_blas_at_import
_tune_blas_at_import()

# Step 5b's gate.  A SIBLING module (see its "WHY IT LIVES IN runtime/"), and
# imported at module scope on purpose: it pulls only ``inspect``/``os`` at
# import, so it costs this package nothing and — decisively — brings no jax
# into a module that must be importable before jax reads its environment.
# It used to be ``common.jax_support``, reached through a function-local
# import; that was ``runtime`` reaching UP a layer, and hiding the edge inside
# a function body is not the same as not having it.  Same shape and same
# remedy as numbered request R9 (``runtime.xla_memory``, LANDED 2026-07-31).
#
# RELATIVE, like ``.xla_memory`` below, and that is not cosmetic: this package
# is imported under BOTH names in this tree — as ``runtime`` (``sys.path``
# has ``src/``) and as ``src.runtime`` (``tests/test_aot_memory.py``).  An
# absolute ``from runtime.jax_support import …`` here resolves the top-level
# name in the second case, which on a machine with an editable install of
# LORRAX is a DIFFERENT checkout's ``runtime`` package.  Measured: it raised
# ``ModuleNotFoundError: No module named 'runtime.jax_support'`` from the
# other tree.
# Step 5b/0a/PJRT helpers are imported lazily at call time (and reachable via
# ``__getattr__`` for legacy internal callers) so bare ``import runtime`` stays
# free of ``inspect``, ``urllib``, ``importlib.metadata``, and ``sqlite3``.
_LAZY_RUNTIME_HELPERS = {
    "_enforce_jax_support": (".jax_support", "enforce"),
    "_ensure_source_closure": (".source_closure", "ensure_source_closure"),
    "_begin_clean_shutdown_log_filter": (".pjrt_log_filter", "begin_clean_shutdown_log_filter"),
    "_install_pjrt_log_filter": (".pjrt_log_filter", "install_pjrt_log_filter"),
    "_stop_pjrt_log_filter": (".pjrt_log_filter", "stop_pjrt_log_filter"),
}


def __getattr__(name: str):
    spec = _LAZY_RUNTIME_HELPERS.get(name)
    if spec is not None:
        import importlib
        mod_rel, attr = spec
        val = getattr(importlib.import_module(mod_rel, __name__), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Canonical LORRAX boolean grammar for env knobs — ONE token set, case- and
# whitespace-insensitive, shared by every knob in this module.  Before the
# consolidation (release audit 2026-07-28) LORRAX_MALLOC_TUNE,
# LORRAX_FAILFAST and the (now removed) LORRAX_GLOO_IFNAME check each parsed a
# different subset, so e.g. LORRAX_MALLOC_TUNE=OFF (or "False", "no", " 0 ")
# silently left the tuning ENABLED — the falsy-parse bug class this
# workstream had already fixed once for LORRAX_CHECK_REPLICA.
#
# BLANK IS NOT FALSE.  ``""`` used to be in this tuple, which made
# ``export LORRAX_MALLOC_TUNE=`` DISABLE a default-on knob while every other
# live vocabulary in the tree — ``ffi/gate.py`` ("unset or whitespace
# always maps to the gate's declared default"),
# ``file_io._slab_io_ffi._env_flag`` and ``gw.gw_config.env_bool``
# (which ``isdf.core`` imports since P1.3) —
# reads blank as UNSET and returns the knob's default.  A blank export is
# what a shell leaves behind for an unset variable expansion
# (``export X=$UNDEFINED``), so under the old rule a harness typo in the
# variable *name* silently turned the knob off.
# ONE PARSER (2026-08-22).  This used to be a second grammar with a third
# behaviour: an UNRECOGNISED token resolved to "not falsy", i.e. it left a
# default-on knob silently ON while `gw_config.env_bool` and
# `_slab_io_ffi._env_flag` both resolved the same token to OFF, and none of
# the three said anything.  `runtime.env_flags` now owns the table and the
# announcement; this is one negation over it, kept because the call sites
# here read naturally as "is this turned off" and inverting at each site is
# how a reader loses which way the default points.
from .env_flags import ENV_FALSE as _FALSY_TOKENS   # noqa: F401
from .env_flags import env_falsy as _env_falsy      # noqa: F401


#: Seconds spent inside the process's FIRST ``import jax``, measured where it
#: actually happens rather than guessed.
#:
#: WHY THIS EXISTS.  Until the 2026-08-09 import audit, every driver's startup
#: table charged this to ``env_and_distributed`` — a row whose name says
#: "jax.distributed and backend init" — so roughly two of that row's six
#: seconds were the Python import storm wearing a distributed-init label, and
#: an owner reading the table would have gone looking for a handshake problem
#: that was not there.  MEASURED at P=4 on an A100 node: ``import jax`` +
#: ``jax.numpy`` 2.165 s, ``jax.distributed.initialize()`` 1.023 s, first
#: ``jax.devices()`` 3.782 s.  Splitting the row is the whole fix; nothing
#: about the ORDER changes, which is why this is an accumulator read at the
#: existing import sites rather than a new import placed somewhere tidier.
_JAX_IMPORT_SECONDS = [0.0]


def _import_jax():
    """``import jax``, charging the first (uncached) one to a phase counter.

    Every later call is a ``sys.modules`` hit and adds nothing, so the counter
    holds the one-time cost no matter how many bring-up pieces call it.
    """
    import sys as _sys
    if "jax" in _sys.modules:
        import jax
        return jax
    import time as _time
    _t0 = _time.perf_counter()
    import jax
    _JAX_IMPORT_SECONDS[0] += _time.perf_counter() - _t0
    return jax


__all__ = [
    "initialize_communicator_stack",
    "rank0_print",
    "debug_print",
    "debug_print_enabled",
    "verbose_enabled",
    "verbose_source",
    "set_verbose",
    "read_verbose_switches",
    "deck_verbose",
    "VERBOSE_FLAG",
    "VERBOSE_DECK_KEY",
    "DEBUG_PRINT_ENV",
    "release_stage_caches",
    "register_stage_cache_hook",
    "finalize_process",
    "run_main_and_finalize",
    "RuntimeStack",
    "collect_startup_facts",
    "format_startup_report",
    "format_production_startup_report",
    "install_verification_stamp",
    "shared_install_verification_stamp",
    "bootstrap",
    "set_default_env",
    "set_default_xla_gpu_autotune",
    "disable_xla_rematerialization",
    "announce_cpu_collectives",
    "skip_gpu_plugin_discovery",
    "tune_blas_threading",
    "init_jax_distributed",
    "fallback_to_cpu_if_no_gpu_backend",
    "install_failfast_excepthook",
    "pin_matmul_precision",
    "read_matmul_precision",
    "enforce_x64",
    "set_x64_on_imported_jax",
]


#: The one print-verbosity switch every driver honors.  Keep this in runtime:
#: it is needed before configuration parsing by startup, file I/O and native
#: handlers, and a driver-local spelling would immediately recreate the
#: scattered-output-control problem this constant closes.
DEBUG_PRINT_ENV = "LORRAX_DEBUG_PRINT"


# ---------------------------------------------------------------------------
# Demotion ledger — the record the startup report is built from
# ---------------------------------------------------------------------------
#
# Standing doctrine: ``auto`` MAY demote, but it must ANNOUNCE, from the rank
# it happened on.  Announcing is necessary and not sufficient: a line printed
# during a 40-second import storm, interleaved with every rank's stderr, is
# not something anybody reads.  So every demotion is ALSO recorded here and
# re-stated, in one place, in the startup report.  A demotion that reaches
# neither is a bug; a demotion that reaches only the scrolling log is a bug
# the owner asked to have fixed ("we should be using the logs more often to
# check performance").
#
# Rank-local by construction: this is a per-process list, and the report is
# printed from rank 0, so a demotion that happened only on rank 7 appears in
# rank 7's inline announcement and NOT in the report.  That asymmetry is
# deliberate and is stated in the report itself.
_DEMOTIONS: list = []

#: Filled in by :func:`tune_glibc_malloc` so the report can state whether the
#: OOM mitigation is actually armed rather than assuming it is.
_MALLOC_TUNE: dict = {"applied": None, "mmap_mb": None, "trim_mb": None,
                      "reason": None}

#: ``runtime.blas_env.STATE``: filled in at IMPORT of this package (its first
#: statement), not from :func:`bootstrap` — each OpenBLAS copy reads its
#: environment once, when it is mapped.  ``libs`` is the per-library census.
_BLAS_TUNE: dict = _BLAS_TUNE_STATE

#: Filled in by :func:`init_jax_distributed`: the
#: ``jax.distributed.initialize()`` call that ran, for the startup report.
_DISTRIBUTED_FORM: list = []


def _record_demotion(msg: str) -> None:
    """Record one resolved-differently-than-requested event for the report."""
    if msg not in _DEMOTIONS:
        _DEMOTIONS.append(msg)


_SLURM_KILL_BAD_EXIT_NOTED: list = []


def runtime_diag_emit(line: str, *, rank0_only: bool = True) -> None:
    """Route routine startup/runtime diagnostics to ``LORRAX_RUNTIME_LOG``.

    When ``LORRAX_RUNTIME_LOG`` is set (normal driver runs) and verbose debug
    printing is off, routine diagnostics append silently to that file on rank 0
    instead of cluttering ``gw.out`` or Slurm stdout/stderr.  When
    ``LORRAX_DEBUG_PRINT=1`` is active, or ``LORRAX_RUNTIME_LOG`` is unset
    (unit tests / standalone tools), the line also prints to the console.
    """
    if rank0_only and _resolve_proc_id() != 0:
        return
    log_path = os.environ.get("LORRAX_RUNTIME_LOG", "").strip()
    wrote_file = False
    if log_path:
        try:
            parent = os.path.dirname(log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"{line}\n")
            wrote_file = True
        except OSError:
            wrote_file = False
    if debug_print_enabled() or not wrote_file:
        print(line, flush=True)


def _init_runtime_log_env() -> None:
    """Default ``LORRAX_RUNTIME_LOG`` to ``tmp/lorrax_runtime.log`` on driver runs."""
    import sys as _sys
    if os.environ.get("LORRAX_RUNTIME_LOG"):
        return
    if "pytest" in _sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        if os.access(os.getcwd(), os.W_OK):
            os.environ["LORRAX_RUNTIME_LOG"] = os.path.abspath(
                os.path.join("tmp", "lorrax_runtime.log"))
    except OSError:
        pass


def bootstrap(*, platform: str = "gpu") -> None:
    """Seal package origins, set env, initialize distributed, and fall back.

    One call replaces the three-call header every LORRAX CLI used to
    carry.  MUST run before the caller's own ``import jax``:
    :func:`set_default_env` only works if jax has not been imported yet
    (jax reads its env at import time).  The jax imports *inside*
    :func:`init_jax_distributed` / :func:`fallback_to_cpu_if_no_gpu_backend`
    happen after the env is set, so they are safe.
    :func:`announce_cpu_collectives` must run after :func:`set_default_env`
    (it reads the resolved ``JAX_PLATFORMS``) — this slot satisfies that.

    Idempotent (each piece guards itself); no-op-ish in single-process
    runs.  ``platform`` forwards to :func:`set_default_env`.
    """
    # The verbose switch (--verbose, the deck's ``verbose = true``) before
    # anything reads it and before any parser sees --verbose.
    read_verbose_switches()
    _init_runtime_log_env()
    # Self-sufficient per-rank launch environment (line buffering, MPICH GPU
    # support, CUDA_CACHE_PATH, cudart shim, 1-GPU binding, CPU core affinity,
    # NCCL_ASYNC_ERROR_HANDLING=1, and Slurm kill-on-bad-exit advisory).
    from .launch_env import prepare_launch_environment
    _launch_info = prepare_launch_environment(platform=platform)
    # Arm fail-fast before any collective bring-up step (idempotent when
    # initialize_communicator_stack already armed it at step 0).
    install_failfast_excepthook()
    _kill_warn = _launch_info.get("slurm_kill_bad_exit_warning")
    if _kill_warn and not _SLURM_KILL_BAD_EXIT_NOTED:
        _SLURM_KILL_BAD_EXIT_NOTED.append(True)
        import logging as _logging
        _logging.getLogger("lorrax.runtime").debug("[runtime] NOTE: %s", _kill_warn)
    # Source/package sealing is stdlib-only and MUST precede every existing
    # bootstrap step: it puts this checkout's declared service packages ahead of
    # stale installed copies and refuses a LORRAX_CHECKOUT/runtime mismatch
    # before set_default_env's first possible JAX import.
    from .source_closure import ensure_source_closure as _ensure_source_closure
    _closure = _ensure_source_closure(print_fn=runtime_diag_emit)
    if _resolve_proc_id() == 0:         # the header's Version row, read beside the imports
        from .source_closure import start_version_probe
        start_version_probe(_closure)
    # GATE blas_spin: an OpenBLAS copy mapped before runtime set
    # OPENBLAS_THREAD_TIMEOUT cannot be tuned any more; refuse it by name.
    from .blas_env import enforce as _enforce_blas_spin
    _enforce_blas_spin()
    set_default_env(platform=platform)
    announce_cpu_collectives()
    check_profiler_ranks()
    _ensure_rlimit_nofile()
    init_jax_distributed()
    fallback_to_cpu_if_no_gpu_backend()
    init_mpi_before_device_collectives()
    install_failfast_excepthook()
    install_ordered_exit()
    pin_matmul_precision()
    # LORRAX_REDUCTION_GUARD=log|raise: record or refuse raw floating sums over
    # more than two ranks (topology-ordered); a no-op when unset.
    from lxkit import install_reduction_guard_from_env
    install_reduction_guard_from_env()
    # Every sharding is explicit, so a legacy ``with mesh:`` would only add its
    # mesh to every program's key and re-trace held programs: JAX refuses one.
    _import_jax().config.update("jax_disallow_mesh_context_manager", True)


#: The f32 dot precisions that really are fp32 on XLA:GPU.  ``"high"`` is
#: NOT among them: it selects a 3-pass tf32 decomposition — better than
#: plain tf32 and still short of fp32.
_MATMUL_PINNED = ("highest", "float32")


def read_matmul_precision():
    """The RESOLVED ``jax_default_matmul_precision``, normalised to a token.

    ``None`` means jax has no opinion recorded, which on XLA:GPU is the
    TF32 default -- so ``None`` is a WARNING state, not an absence of
    information.  Read through the attribute rather than
    ``jax.config.read``: that helper refuses any flag with a
    contextmanager, and this is one ("For flags with a corresponding
    contextmanager, read their value via e.g. config.<name>", measured on
    jax 0.5.3.dev20260822).
    """
    jax = _import_jax()
    prec = getattr(jax.config, "jax_default_matmul_precision", None)
    if prec is None:
        return None
    # jax stores it as a ``Precision`` enum or a string depending on how it
    # was set; both spell the same token after this.
    return str(getattr(prec, "name", prec)).lower().split(".")[-1]


def pin_matmul_precision() -> str:
    """Pin ``jax_default_matmul_precision`` so f32/c64 dots are not TF32.

    THE FAILURE THIS CLOSES IS SILENT AND THREE ORDERS OF MAGNITUDE.
    XLA:GPU lowers ``float32`` ``dot_general`` at DEFAULT precision to
    TensorFloat32 — a 10-bit mantissa, ``eps ~ 4.9e-04`` — and a complex64
    dot decomposes into real f32 dots, so a c64 program inherits it
    wholesale.  MEASURED 2026-08-16 (JID 57109889, one A100) on the ladder
    screening matvec ``bse_ring_comm.build_bse_ring_matvec_full(
    include_W=True, screening=True)`` at the ``gnppm_debug`` fixture,
    ``||A_64 x - A_128 x|| / ||A_128 x||`` on the physical probe rhs:

    ==========================================  ==========
    XLA default precision (TF32)                 1.902e-04
    ``jax_default_matmul_precision='highest'``   3.215e-07
    operand REPRESENTATION floor (c64 operands,
    arithmetic kept in c128)                     4.652e-08
    ==========================================  ==========

    The term-norm cancellation ratio is 1.11x, so cancellation accounts for
    a 1.3e-07 floor and NOT the 1.9e-04 — the gap is entirely TF32.
    ``contract_bands._ffi_dtypes_ok`` advertises the c64 path as served by
    the vendor GEMM handler, so a future caller inherits the loss without
    ever choosing it.

    PINNING IS FREE AT THE PRODUCTION BLOCK WIDTH: the same matvec is
    3.425 ms at DEFAULT and 3.406 ms at ``highest`` for ``nb=1`` (it costs
    8 % at nb=2 and 46 % at nb=4, which matters only if a blocked
    matrix-RHS Arnoldi ever lands — that caller can take the measurement
    with a scoped ``jax.default_matmul_precision``).

    ``float64`` is untouched either way: f64 dots have no TF32 path, so
    this moves only the low-precision arm and no existing f64/c128 result
    can change.

    Returns the precision that is now in force.  Idempotent; safe to call
    before or after the caller's own ``import jax``, and it must run before
    the first TRACE rather than before the first import (the config is read
    at lowering time).
    """
    precision = "highest"
    jax = _import_jax()
    jax.config.update("jax_default_matmul_precision", precision)
    return precision


def install_ordered_exit() -> None:
    """At P > 1, make :func:`finalize_process` the end of the process for EVERY entry point.

    A CLI that ends with ``sys.exit(main())``, ``raise SystemExit(...)`` or by
    falling off the end used to reach interpreter teardown, where a non-main
    Python thread still inside jaxlib aborted the process (rc 134 on every
    rank after a successful run, Frontier 2026-10-16;
    :mod:`runtime.ordered_exit` has the measurement and what is not known).
    :mod:`runtime.ordered_exit` hooks the start of interpreter shutdown: exit
    status 0 runs :func:`finalize_process` (ordered, collective teardown, then
    ``os._exit(0)``); a nonzero status exits with it at once, without collective
    teardown, as :func:`run_main_and_finalize` does.  Drivers that call
    :func:`run_main_and_finalize` end before the hook runs; nothing changes
    for them.  No-op at P = 1.  Idempotent.  Standard library only.
    """
    if _resolve_proc_count() <= 1:
        return
    from . import ordered_exit
    state = ordered_exit.install(finalize_process)
    if state["installed"]:
        debug_print("[runtime] ordered process end armed: interpreter shutdown runs "
                    "finalize_process (status 0) or exits with the status (nonzero).")
    elif state["reason"]:
        rank0_print(f"[runtime] WARNING: ordered process end NOT armed ({state['reason']}); "
                    "an entry point that does not call run_main_and_finalize ends by "
                    "interpreter teardown.")


def install_failfast_excepthook() -> None:
    """Make an uncaught per-rank exception kill the *job*, not just the rank.

    The exit-code problem this solves
    ---------------------------------
    In a ``jax.distributed`` run the ranks are peers in a collective
    program.  When one rank raises, CPython unwinds it normally: module
    ``atexit`` handlers run, the collectives backend tries to tear down, and
    the interpreter may block indefinitely inside a communicator whose
    peers are still sitting in a collective the dead rank will now never
    join.  Meanwhile the surviving ranks are blocked in that collective.
    The step ends when srun's timeout or the scheduler reaps it — and the
    campaign's logs repeatedly show that ending as **rc=0 at the sbatch
    level**, with a partial or absent set of outputs and no error anywhere
    near the top of the log.

    The fix is to make the *first* rank to fail exit non-zero,
    immediately, without unwinding:

    * print a rank-tagged banner (so ``tail`` on any log finds it),
    * flush stdout/stderr explicitly (``os._exit`` does not),
    * ``os._exit(1)`` — skipping atexit handlers and backend teardown,
      which is exactly what would otherwise hang.

    srun then sees a non-zero task exit, kills the remaining tasks in the
    step, and the job's exit code is non-zero.  A failure that used to
    look like success now looks like a failure.

    No-op in single-process runs (normal traceback + rc 1 already works,
    and ``os._exit`` would suppress useful teardown).
    """
    if _resolve_proc_count() <= 1:
        return

    import sys

    if getattr(sys, "_lorrax_failfast_installed", False):
        return

    previous = sys.excepthook

    def _failfast(exc_type, exc_value, exc_tb):
        # SystemExit never reaches sys.excepthook, so an intentional
        # ``raise SystemExit(0)`` is unaffected by this hook.
        rank = _resolve_proc_id()
        n = _resolve_proc_count()
        # Emit on BOTH streams: under srun+apptainer, stderr written just
        # before os._exit has been observed to vanish from the captured
        # logs (validation jobs 7884599/7884602: 4 crashes, zero stderr
        # text survived) while stdout survives.
        import traceback
        text = (
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            + f"\n*** LORRAX FAIL-FAST: rank {rank}/{n} died with "
            f"{exc_type.__name__}: {exc_value}\n"
            f"*** Exiting rc=1 WITHOUT teardown so this failure reaches "
            f"the job's exit code.  Peer ranks are blocked in a "
            f"collective this rank will never join; srun will now kill "
            f"the step.\n\n")
        # Production drivers intentionally route ordinary ``sys.stdout`` to
        # /dev/null.  Ask that runtime boundary for the original launcher
        # stream so the redundant stdout copy remains real; this is lazy to
        # preserve runtime's no-JAX, import-order-safe bootstrap contract.
        try:
            from .production_stream import failure_output_streams
            streams = failure_output_streams()
        except (ImportError, AttributeError):
            # A fatal path must not lose its diagnostic because importing the
            # optional stream helper itself failed.
            streams = (sys.stdout, sys.stderr)
        for stream in streams:
            try:
                stream.write(text)
                stream.flush()
            except Exception:
                pass
        # Best-effort KV abort sentinel right before os._exit(1) so peers in
        # wait_for_key/barrier wake within <=15 s with this exact failure even
        # when launched under bare srun without --kill-on-bad-exit=1.
        if "jax" in sys.modules:
            try:
                from ffi.common.broadcast import publish_abort_sentinel
                publish_abort_sentinel(
                    f"{exc_type.__name__}: {exc_value}",
                    rank=rank,
                )
            except BaseException:                              # noqa: BLE001
                pass
        os._exit(1)

    sys.excepthook = _failfast
    sys._lorrax_failfast_installed = True


#: jax's own 64-bit variable.  x64 off refuses, always: FP64 is not a switch
#: (owner ruling 2026-10-20; the former ``LORRAX_ALLOW_X64_OFF`` opt-out is gone).
_X64_ENV = "JAX_ENABLE_X64"

#: XLA's GPU autotuner level is a compile-time environment choice.  Keep its
#: name and default beside the other environment defaults rather than in a
#: driver or site script: every driver must make the same decision before its
#: first JAX backend exists, while a deployment-provided value must win.
_XLA_FLAGS_ENV = "XLA_FLAGS"
_XLA_GPU_AUTOTUNE_FLAG = "--xla_gpu_autotune_level"
#: The VALUES are per leg (``PlatformLeg.xla_flag_defaults``): the same flag
#: can be a measured win on one vendor and a no-op or a loss on another.

#: Receipt captured at the ONE interpretation site below.  Startup reporting
#: consumes this record; it must not re-parse ``XLA_FLAGS`` and risk printing
#: a value different from the one startup actually resolved.
_XLA_GPU_AUTOTUNE = {
    "value": None,
    "provenance": "runtime.set_default_env has not run",
    "applicable": None,
    "xla_flags": None,
}


def _xla_flag_value(raw: str, flag: str) -> str | None:
    """Return the last caller-supplied value of one whitespace XLA flag (``<missing>`` if valueless)."""
    tokens = (raw or "").split()
    values = []
    for i, token in enumerate(tokens):
        if token.startswith(flag + "="):
            values.append(token.split("=", 1)[1])
        elif token == flag:
            values.append(tokens[i + 1] if (i + 1 < len(tokens)
                          and not tokens[i + 1].startswith("--")) else "<missing>")
    return values[-1] if values else None


def _ensure_xla_flag(flag: str, value: str, *, merge_csv: bool = False) -> tuple[str | None, bool]:
    """Ensure ``flag`` is set in ``XLA_FLAGS`` without clobbering caller settings.

    Returns ``(caller_value, applied)``.  With ``merge_csv=True``, appends
    ``value`` into any existing comma-separated list for ``flag`` (coalescing
    repeated tokens so XLA reads all passes).
    """
    raw = os.environ.get(_XLA_FLAGS_ENV, "")
    supplied = _xla_flag_value(raw, flag)
    if not merge_csv:
        if supplied is not None:
            return supplied, False
        os.environ[_XLA_FLAGS_ENV] = f"{raw} {flag}={value}".strip()
        return None, True
    if supplied == "<missing>":
        return supplied, False
    items = [p for p in (supplied or "").split(",") if p]
    if value in items:
        return supplied, False
    tokens, kept, i = raw.split(), [], 0
    while i < len(tokens):
        if tokens[i].startswith(flag + "="):
            i += 1
        elif tokens[i] == flag:
            i += 2
        else:
            kept.append(tokens[i])
            i += 1
    kept.append(f"{flag}=" + ",".join(items + [value]))
    os.environ[_XLA_FLAGS_ENV] = " ".join(kept)
    return supplied, True


def set_default_xla_gpu_autotune(*, platform: str = "gpu") -> dict:
    """Merge the GPU leg's ``xla_flag_defaults`` (:data:`lxkit.LEGS`) into ``XLA_FLAGS``.

    Caller values win flag by flag; forced CPU startup leaves ``XLA_FLAGS`` unchanged.
    """
    if platform not in ("gpu", "cpu"):
        raise ValueError(f"platform must be 'gpu' or 'cpu', got {platform!r}")

    leg = _gpu_leg() if platform == "gpu" else None
    declared = dict(leg.xla_flag_defaults) if leg is not None else {}
    names = [_XLA_GPU_AUTOTUNE_FLAG] + [f for f in declared if f != _XLA_GPU_AUTOTUNE_FLAG]
    flags = {}
    if platform == "cpu":
        raw = os.environ.get(_XLA_FLAGS_ENV, "")
        for f in names:
            sup = _xla_flag_value(raw, f)
            flags[f] = (sup,
                        "caller-supplied XLA_FLAGS; GPU-only and inactive on this "
                        "forced CPU startup" if sup is not None else
                        "not applied: forced CPU startup")
        applicable = False
    else:
        default = f"LORRAX default for the {leg.key if leg else '?'} leg (lxkit.LEGS)"
        for f in names:
            if f in declared:
                sup, applied = _ensure_xla_flag(f, declared[f])
                flags[f] = (declared[f], default) if applied else (sup, "caller-supplied XLA_FLAGS")
            else:
                sup = _xla_flag_value(os.environ.get(_XLA_FLAGS_ENV, ""), f)
                flags[f] = ((sup, "caller-supplied XLA_FLAGS") if sup is not None else
                            (None, f"not set: the {leg.key if leg else '?'} leg "
                                   "declares no default (lxkit.LEGS)"))
        applicable = True
    _XLA_GPU_AUTOTUNE.update({
        "value": flags[_XLA_GPU_AUTOTUNE_FLAG][0],
        "provenance": flags[_XLA_GPU_AUTOTUNE_FLAG][1],
        "applicable": applicable,
        "leg": leg.key if leg is not None else None,
        "flags": {f: {"value": v, "provenance": why} for f, (v, why) in flags.items()},
        "xla_flags": os.environ.get(_XLA_FLAGS_ENV),
    })
    return dict(_XLA_GPU_AUTOTUNE)


_XLA_DISABLE_PASSES_FLAG = "--xla_disable_hlo_passes"
_XLA_REMAT_PASS = "rematerialization"


def disable_xla_rematerialization() -> str:
    """Merge ``rematerialization`` into ``--xla_disable_hlo_passes`` in ``XLA_FLAGS``."""
    _ensure_xla_flag(_XLA_DISABLE_PASSES_FLAG, _XLA_REMAT_PASS, merge_csv=True)
    return os.environ.get(_XLA_FLAGS_ENV, "")


def _x64_requested():
    """:data:`_X64_ENV` read through **jax's own** grammar; ``None`` if unset.

    Mirrors ``jax._src.config.bool_env`` (``y yes t true on 1`` /
    ``n no f false off 0``, case-folded) for the same reason
    :func:`_check_allocator_env` mirrors jaxlib's allocator tuple: this
    value is used to decide whether the run is 64-bit, so a laxer reading
    here would certify as x64 a process that jax is about to run in f32.

    An unrecognised spelling returns ``None`` rather than refusing: jax
    raises on it at import, naming the variable and the value, and a second
    refusal three lines earlier would only be a worse-worded copy.
    """
    raw = os.environ.get(_X64_ENV)
    if raw is None:
        return None
    v = raw.lower()
    if v in ("y", "yes", "t", "true", "on", "1"):
        return True
    if v in ("n", "no", "f", "false", "off", "0"):
        return False
    return None


def set_x64_on_imported_jax():
    """Apply the resolved :data:`_X64_ENV` to a jax that is ALREADY imported.

    Setting the variable is enough only when jax is imported after it: jax
    latches x64 once, when ``jax._src.config`` is first imported.  An entry
    point that imports jax first and the driver second leaves it latched at
    whatever the environment said before the runtime ran -- a profiling
    wrapper, a test or a notebook that touches jax before a driver.  Measured 2026-08-27 (WSL box, jax 0.9.1,
    JAX_PLATFORMS=cpu, ``env -u JAX_ENABLE_X64``): in that order the process
    ran with ``jnp.zeros(1, dtype=float).dtype == float32``, silently, for
    the whole run.  The flag is set here rather than re-asserted in each
    driver, which only covered the drivers that remembered it.

    Never imports jax: ``sys.modules.get`` only.  In the ordinary order
    (driver first) jax is not loaded yet, this returns ``None``, and jax
    reads the variable itself at import as before.

    Returns the value applied, or ``None`` when there was nothing to apply.
    """
    import sys
    jax = sys.modules.get("jax")
    if jax is None:
        return None
    want = _x64_requested()
    if want is None:
        return None
    jax.config.update("jax_enable_x64", want)
    return want


def enforce_x64(resolved, *, where: str, say=None) -> None:
    """REFUSE a run whose 64-bit values are off.  There is no opt-out.

    ``resolved`` is a bool, or ``None`` for "not determinable here" (an
    unset variable before jax exists, or a spelling jax itself will refuse),
    which passes.

    A refusal and not a warning: LORRAX physics is complex128 throughout
    (``ffi/io.py:329-351`` refuses an int64 dataset opened with x64 off for
    the same reason), so x64 off is not a slower answer but a different one,
    and every consequence of it -- a c64 Σ, an f32 eigenvalue solve -- is
    invisible in the output.

    Two call sites, two different causes:

    * :func:`set_default_env` -- the request (``JAX_ENABLE_X64=0`` in the
      environment).  The only point that precedes jax's first array, and the
      one that makes the answer uniform across all eight drivers: before
      this, an explicit ``=0`` meant f32 in the four drivers no library
      re-armed and f64 in the four it did.
    * step 8a of :func:`initialize_communicator_stack` -- the resolved flag
      read back off the live jax (``collect_startup_facts``' ``x64``).  This
      is the sufficient check: it fires whatever turned x64 off, including a
      library ``config.update`` after step 1 and an ``update`` that did not
      take, neither of which the request check can see.
    """
    if resolved is None or resolved:
        return
    raise RuntimeError(
        f"64-bit values are OFF and this run refuses to continue.\n"
        f"  got   x64 = False ({where})\n"
        f"  want  x64 = True -- LORRAX physics is complex128 throughout; "
        f"with x64 off every array silently becomes f32/c64 and the run "
        f"produces different numbers, not slower ones.\n"
        f"  fix   unset {_X64_ENV} (the runtime sets it to 1 itself), or "
        f"set {_X64_ENV}=1.\n"
        f"  doc   runtime.set_default_env (step 1 of "
        f"initialize_communicator_stack); FP64 cannot be switched off.")


def set_default_env(*, platform: str = "gpu") -> None:
    """Set LORRAX's canonical JAX env defaults.

    Must be called BEFORE the first JAX **backend init** — not merely
    before ``import jax``.  jaxlib reads the GPU knobs in
    ``jaxlib/xla_client.py:generate_pjrt_gpu_plugin_options()``, called
    from ``jax_plugins/xla_cuda12/__init__.py:initialize()`` when the CUDA
    client is created; in this package that is the ``jax.devices()`` inside
    :func:`fallback_to_cpu_if_no_gpu_backend`.  A ``setdefault`` after that
    point sets the string and changes nothing (see the WHY note below).
    Uses ``setdefault`` so any caller-provided override wins -- with one
    exception, ``JAX_ENABLE_X64``: an explicit ``=0`` REFUSES here
    (:func:`enforce_x64`), because that override does not make the run
    cheaper, it makes it a different calculation.

    ``platform="gpu"`` (default) sets ``JAX_PLATFORMS="<gpu>,cpu"``, where
    ``<gpu>`` is the platform of the installed jaxlib GPU plugin
    (:func:`_gpu_plugin_platform`: ``cuda`` or ``rocm``), so JAX tries the GPU
    and falls back to CPU.  ``platform="cpu"`` forces CPU.

    THE GPU MEMORY POOL (:func:`set_default_gpu_pool` owns it)
    ----------------------------------------------------------
    On CUDA every run gets ONE allocator configuration: ``cuda_async``
    (cudaMallocAsync), its pool RESERVED up front at :func:`pool_fraction`
    of the card (the memory rule, :func:`pool_reservation_bytes`).  A
    caller's explicit export still wins (``setdefault``), and the startup
    report names any pair that is not this one.

    A caller-supplied ``XLA_PYTHON_CLIENT_ALLOCATOR`` is VALIDATED here —
    see :func:`_check_allocator_env`.
    """
    os.environ.setdefault(_X64_ENV, "1")
    # The line above covers only the import order where jax comes second;
    # set_x64_on_imported_jax covers the other one.  enforce_x64 refuses an
    # explicit ``=0`` here, before the first array exists.
    enforce_x64(_x64_requested(), where=f"the {_X64_ENV} environment variable")
    set_x64_on_imported_jax()
    # HDF5 file locking: best effort.  h5py's sec2 opens take flock locks
    # where the filesystem has them, so two processes cannot write one file
    # unseen, and skip them where it does not (Lustre without flock).  The
    # FFI's MPI-IO driver takes no locks, so the FFI and h5py stacks cannot
    # refuse each other here; ``file_io.hdf5_owner`` owns that clash.  HDF5
    # reads this at file open, so it is set before any store opens.
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "BEST_EFFORT")
    apply_site_scratch(say=rank0_print)
    if platform == "gpu":
        os.environ.setdefault("JAX_PLATFORMS", f"{_gpu_plugin_platform()},cpu")
    elif platform == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        raise ValueError(f"platform must be 'gpu' or 'cpu', got {platform!r}")
    _check_allocator_env()
    if platform == "gpu":
        set_default_gpu_pool()
        # The leg's runtime-library env (lxkit.LEGS runtime_env_defaults):
        # read by ROCr/HIP at backend start, so it must precede it.
        leg = _gpu_leg()
        for name, value in (leg.runtime_env_defaults if leg is not None else ()):
            os.environ.setdefault(name, value)
    tune_glibc_malloc()
    skip_gpu_plugin_discovery()
    resolved_platforms = os.environ.get("JAX_PLATFORMS", "")
    from .blas_env import tune_cpu_malloc_arenas
    _MALLOC_TUNE["cpu_arenas"] = tune_cpu_malloc_arenas(resolved_platforms)
    xla_platform = (
        "cpu" if platform == "cpu" or resolved_platforms == "cpu" else "gpu")
    disable_xla_rematerialization()
    set_default_xla_gpu_autotune(platform=xla_platform)
    from runtime.network_env import configure_gpu_network

    def _network_say(msg: str) -> None:
        if "WARNING:" in msg:
            if _resolve_proc_id() == 0:
                import sys as _sys
                print(msg, file=_sys.stderr, flush=True)
        runtime_diag_emit(msg)

    configure_gpu_network(platform=xla_platform, say=_network_say)


_SITE_SCRATCH_DONE: list = []


def site_scratch(env=os.environ) -> tuple[str | None, str]:
    """``(path, why)``: the scratch root the site profile declares
    (``[paths] scratch``, environment variables expanded) when ``SCRATCH``
    is unset, or ``(None, why not)``.  The path must expand completely and
    be a writable directory."""
    if env.get("SCRATCH"):
        return None, "SCRATCH is set"
    from runtime.network_env import site_profile
    profile = site_profile(env)
    template = ((profile or {}).get("paths") or {}).get("scratch")
    if not template:
        return None, "the site profile declares no scratch"
    path = _expand(template, env)
    if "$" in path:
        return None, (f"the {profile['site']} scratch rule {template!r} does not "
                      f"expand here ({path!r})")
    if not (os.path.isdir(path) and os.access(path, os.W_OK)):
        return None, f"the {profile['site']} scratch {path} is not a writable directory"
    return path, f"{profile['site']} profile"


def _expand(template: str, env) -> str:
    import re
    return re.sub(r"\$(\w+)|\$\{(\w+)\}",
                  lambda m: env.get(m.group(1) or m.group(2), m.group(0)), template)


def apply_site_scratch(*, say=print) -> None:
    """Set ``SCRATCH`` from the site profile when the site defines none.

    A site rule, not a cache-local one: every per-user cache root reads
    ``SCRATCH`` (:func:`lxkit.user_cache_dir`: the persistent compile cache
    and, beside it, the rocFFT/comgr kernel caches), so they all leave NFS
    HOME together.  Frontier: ``$MEMBERWORK/$SLURM_JOB_ACCOUNT``.  Once per
    process, before any cache is opened; announced either way when the
    profile declares a rule.
    """
    if _SITE_SCRATCH_DONE:
        return
    _SITE_SCRATCH_DONE.append(True)
    path, why = site_scratch()
    if path:
        os.environ["SCRATCH"] = path
        say(f"[runtime] SCRATCH={path} ({why} [paths] scratch; the site defines none).")
    elif why not in ("SCRATCH is set", "the site profile declares no scratch"):
        say(f"[runtime] WARNING: {why}; per-user caches stay under HOME.")


def _reservation_leg():
    """The device leg whose outside allowance the pool reservation leaves free (the
    installed plugin's, read before any backend exists; the CUDA leg when none answers)."""
    from lxkit import LEGS
    if os.environ.get("JAX_PLATFORMS", "").split(",")[0].strip().lower() != "cpu":
        try:
            leg = _gpu_leg()
            if leg is not None:
                return leg
        except Exception:                                     # noqa: BLE001
            pass
    return LEGS["CUDA"]


def pool_reservation_bytes(total_bytes: float) -> float:
    """``R``: the card less the leg's larger outside allowance
    (``lxkit.memory.pool_reservation``)."""
    from lxkit import memory
    return memory.pool_reservation(total_bytes, _reservation_leg())


def pool_fraction(total_bytes: float | None) -> str:
    """``XLA_CLIENT_MEM_FRACTION`` for a card of ``total_bytes``: ``R / M``
    (0.85 when the total is unknown)."""
    if not total_bytes:
        return "0.8500"
    return f"{pool_reservation_bytes(total_bytes) / float(total_bytes):.4f}"


_PREALLOCATE_ENV = "XLA_PYTHON_CLIENT_PREALLOCATE"
_FRACTION_ENVS = ("XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION")
_DEVICE_TOTAL_CACHE: dict[tuple, tuple[object, int]] = {}


def _cached_device_total_bytes(ordinal: int = 0) -> int | None:
    """Memoized ``runtime.xla_memory.device_total_bytes`` (avoids repeated ``libcuda`` queries)."""
    from .xla_memory import device_total_bytes
    key = (
        int(ordinal),
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("ROCR_VISIBLE_DEVICES"),
        os.environ.get("HIP_VISIBLE_DEVICES"),
    )
    hit = _DEVICE_TOTAL_CACHE.get(key)
    if hit is not None and hit[0] is device_total_bytes:
        return hit[1]
    val = device_total_bytes(ordinal)
    if val is not None:
        if len(_DEVICE_TOTAL_CACHE) >= 16:
            _DEVICE_TOTAL_CACHE.clear()
        _DEVICE_TOTAL_CACHE[key] = (device_total_bytes, int(val))
    return val


def _guard_bfc_mem_fraction(leg, *, allocator: str | None, prealloc: str | None) -> None:
    """Warn on deprecated ``XLA_PYTHON_CLIENT_MEM_FRACTION`` and clamp unsafe BFC caps.

    No-op when preallocation is disabled (``XLA_PYTHON_CLIENT_PREALLOCATE=false``)
    or when the effective allocator is not BFC (e.g. ``cuda_async``). On BFC with
    preallocation enabled:

    * warns when deprecated ``XLA_PYTHON_CLIENT_MEM_FRACTION`` is exported;
    * clamps any fraction above ``runtime.pool_fraction`` down to the leg's safe
      policy fraction so BFC cannot starve outside-pool RCCL/ROCr memory;
    * warns when a caller/module fraction sits below ``runtime.pool_fraction``,
      which shrinks the hard BFC arena cap below LORRAX's normal reservation.

    Set ``LORRAX_ALLOW_MEM_FRACTION_OVERRIDE=1`` to bypass the clamping guard
    explicitly for calibrated override experiments.
    """
    from .env_flags import env_bool
    if env_bool("LORRAX_ALLOW_MEM_FRACTION_OVERRIDE", False):
        return
    if prealloc in ("false", "False", "0"):
        return
    eff_alloc = (allocator or leg.xla_allocator or "default").lower()
    if eff_alloc not in ("default", "bfc"):
        return
    frac_key = next((k for k in _FRACTION_ENVS if os.environ.get(k)), None)
    if frac_key is None:
        return
    import warnings
    if frac_key == "XLA_PYTHON_CLIENT_MEM_FRACTION":
        warnings.warn(
            "XLA_PYTHON_CLIENT_MEM_FRACTION is deprecated by jaxlib; unset it so "
            "LORRAX's pool policy applies runtime.pool_fraction via "
            "XLA_CLIENT_MEM_FRACTION.",
            RuntimeWarning,
            stacklevel=3,
        )
    raw_val = (os.environ.get(frac_key) or "").strip()
    try:
        caller_f = float(raw_val)
    except ValueError:
        return
    total = _cached_device_total_bytes(0)
    policy_str = pool_fraction(total)
    policy_f = float(policy_str)
    if caller_f > policy_f + 1e-6:
        os.environ[frac_key] = policy_str
        warnings.warn(
            f"BFC arena guard: clamped {frac_key} from {caller_f:.4f} to "
            f"{policy_str} on {leg.key} to preserve outside-pool headroom "
            f"(outside_allowance={leg.outside_allowance / 1e9:.2f} GB).",
            RuntimeWarning,
            stacklevel=3,
        )
    elif 0.0 < caller_f < policy_f - 1e-6:
        extra = (
            f" ({caller_f * total / 1e9:.2f} GB vs {policy_f * total / 1e9:.2f} GB)"
            if total else ""
        )
        warnings.warn(
            f"BFC arena cap {frac_key}={caller_f:.4f} is below {leg.key}'s "
            f"pool_fraction={policy_str}{extra}; this shrinks the hard BFC "
            f"arena limit. Unset {frac_key} to use LORRAX's full reservation.",
            RuntimeWarning,
            stacklevel=3,
        )


def set_default_gpu_pool() -> None:
    """The one GPU memory-pool policy: cudaMallocAsync, reserved at :func:`pool_fraction`.

    Must run before the CUDA client exists (jaxlib reads these variables
    once, in ``generate_pjrt_gpu_plugin_options()``).  ALL OR NOTHING:

    * neither ``XLA_PYTHON_CLIENT_ALLOCATOR`` nor ``..._PREALLOCATE`` set
      -> all three are set (``cuda_async``, ``true``, and
      ``XLA_CLIENT_MEM_FRACTION`` = :func:`pool_fraction` of the card
      unless a fraction is already exported);
    * either one exported -> the caller owns the allocator and nothing is
      added (the startup report names the pair as not the policy), EXCEPT
    * ``PREALLOCATE`` on with no allocator REFUSES: that is BFC with the
      fraction of the card pre-grabbed, never released to NCCL or cuSOLVERMp;
    * ``cuda_async`` with preallocation off REFUSES: an unreserved pool has
      release threshold 0, so it unmaps and re-maps idle memory at every
      synchronize (25-110 ms device idle per executable, measured).

    Both fraction spellings at once also REFUSE (jaxlib raises on the pair
    inside plugin discovery, as "Unable to initialize backend 'cuda'").
    Nothing is set unless this is a GPU run on a node with a GPU device
    (:func:`_gpu_is_present`) whose leg declares an allocator
    (``PlatformLeg.xla_allocator``, :data:`lxkit.LEGS`): a CPU run, a GPU-less
    node and a leg that declares none keep jaxlib's own defaults.  On ROCm
    the allocator is BFC: the reservation is then also the arena's cap, and
    what lies outside it is ``M - R``, the same headroom.

    The fraction is not a cap: ``cuda_async`` (``create_new_pool=false``,
    the device's default mempool, which every FFI ``cudaMallocAsync`` shares)
    never checks it.  It sets the reservation, the pool's release threshold,
    so memory up to it stays mapped.  The reservation fills at start-up, so
    an allocation outside the pool afterwards (NCCL communicators, the
    cuSOLVERMp/cuBLASMp contexts) gets ``M - R``.  The policy needs one
    process per GPU.  The planners budget from the card total
    (``lxkit.memory.resolve``), not from the client's ``bytes_limit``.
    """
    plats = [p.strip().lower()
             for p in os.environ.get("JAX_PLATFORMS", "").split(",") if p.strip()]
    if (plats[:1] == ["cpu"]
            or os.environ.get("JAX_PLATFORM_NAME", "").strip().lower() == "cpu"
            or not _gpu_is_present()):
        return
    # The allocator is the leg's declaration (lxkit.LEGS xla_allocator:
    # cuda_async on CUDA, bfc on ROCm); a leg that declares none keeps
    # jaxlib's own defaults.
    leg = _gpu_leg()
    if leg is None or not leg.xla_allocator:
        return
    if all(os.environ.get(k) for k in _FRACTION_ENVS):
        raise ValueError(
            f"{_FRACTION_ENVS[0]} and the deprecated {_FRACTION_ENVS[1]} are "
            f"BOTH set.  jaxlib refuses the pair inside CUDA plugin discovery, "
            f"where it surfaces as \"Unable to initialize backend 'cuda'\".  "
            f"Unset one (LORRAX's pool policy sets {_FRACTION_ENVS[0]} itself, "
            f"runtime.pool_fraction).")
    allocator = os.environ.get(_ALLOCATOR_ENV)
    raw_prealloc = os.environ.get(_PREALLOCATE_ENV)
    prealloc = (raw_prealloc if (raw_prealloc is not None and raw_prealloc.strip())
                else None)                                   # blank = unset
    if allocator is None and prealloc is None:
        os.environ[_ALLOCATOR_ENV] = leg.xla_allocator
        os.environ[_PREALLOCATE_ENV] = "true"
        if not any(os.environ.get(k) for k in _FRACTION_ENVS):
            os.environ[_FRACTION_ENVS[0]] = pool_fraction(_cached_device_total_bytes(0))
        else:
            _guard_bfc_mem_fraction(leg, allocator=leg.xla_allocator, prealloc="true")
        return
    if allocator is None and prealloc not in ("false", "False", "0"):
        coll = (leg.collective_library or "nccl").upper()
        raise ValueError(
            f"{_PREALLOCATE_ENV}={prealloc!r} without {_ALLOCATOR_ENV} is half "
            f"of the pool policy: jaxlib then builds BFC with the fraction "
            f"(0.75 unless exported) of the card pre-grabbed, an arena the "
            f"driver never releases to {coll} or native solvers.  Unset it and "
            f"runtime.set_default_gpu_pool() applies the policy ({leg.xla_allocator}, "
            f"reserved at runtime.pool_fraction).")
    # jaxlib: an unset allocator is 'default' (BFC); PREALLOCATE is off only
    # for these exact strings (case-sensitive), and unset means on.
    if ((allocator or "default").lower() == "cuda_async"
            and prealloc in ("false", "False", "0")):
        raise ValueError(
            f"{_ALLOCATOR_ENV}=cuda_async with {_PREALLOCATE_ENV}={prealloc!r} "
            f"is an UNRESERVED async pool: its release threshold is 0, so it "
            f"unmaps and re-maps device memory at every synchronize (25-110 "
            f"ms idle per launch, measured).  LORRAX always preallocates: "
            f"unset both variables and runtime.set_default_gpu_pool() applies "
            f"the policy (cuda_async, reserved at runtime.pool_fraction).  "
            f"A module or launcher exporting {_PREALLOCATE_ENV}=false is the "
            f"usual source.")
    _guard_bfc_mem_fraction(leg, allocator=allocator, prealloc=prealloc)


#: The six values jaxlib accepts for ``XLA_PYTHON_CLIENT_ALLOCATOR``.
#: Read straight off ``jaxlib/xla_client.py``'s own ``allowed_allocators``
#: tuple in ``generate_pjrt_gpu_plugin_options()``; anything else raises
#: there.  Which of them a leg's plugin can build is
#: ``PlatformLeg.xla_allocators`` (:func:`_check_allocator_on_leg`).
ALLOCATOR_SPELLINGS = ("default", "platform", "bfc", "cuda_async", "vmm", "address")

#: How jaxlib normalises the value before that comparison: ``.lower()``,
#: and **no** ``.strip()``.  Mirrored exactly below, so this check accepts
#: precisely the set jaxlib accepts — a laxer check here would pass a value
#: on to the failure mode it exists to prevent.
_ALLOCATOR_ENV = "XLA_PYTHON_CLIENT_ALLOCATOR"


def _check_allocator_env(*, print_fn=print) -> None:
    """Refuse an unrecognised ``XLA_PYTHON_CLIENT_ALLOCATOR``, HERE.

    WHY THIS IS WORTH THE LINES.  jaxlib does validate the value —
    ``jaxlib/xla_client.py``::

        allocator = os.getenv('XLA_PYTHON_CLIENT_ALLOCATOR', 'default').lower()
        ...
        if allocator not in ('default', 'platform', 'bfc', 'cuda_async'):
          raise ValueError(...)

    but it does so inside ``generate_pjrt_gpu_plugin_options()``, which runs
    from ``jax_plugins.xla_cuda12.initialize()`` while the CUDA client is
    being created — i.e. inside backend DISCOVERY, where every exception is
    caught and recorded as "this backend is unavailable".  jaxlib's precise
    ValueError never reaches the user.  What reaches the user is::

        RuntimeError: Backend 'cuda' is not in the list of known backends

    which names neither the variable nor the value, and reads as *missing
    hardware*.  Worse, on a build whose ``JAX_PLATFORMS`` lists a CPU
    fallback it is not an error at all: the run continues on CPU, at a
    fraction of the speed, because of a misspelling in a harness.

    Raising BEFORE the first ``jax.devices()`` (for this package, the one
    inside :func:`fallback_to_cpu_if_no_gpu_backend`) turns that into a
    message naming the knob, the bad value and the four legal ones.

    Two normalisation details are deliberate, because getting either wrong
    would re-open the hole:

    * jaxlib lowercases but does NOT strip, so ``" bfc"`` is a value jaxlib
      REJECTS.  This check must reject it too — accepting it here would
      hand a known-bad value straight to the anonymous failure.
    * blank is LORRAX-canonically "unset", but jaxlib compares ``''``
      against its tuple and rejects it.  So blank is not merely allowed
      through: the variable is REMOVED, which is what the author of
      ``export XLA_PYTHON_CLIENT_ALLOCATOR=`` meant and what jaxlib needs
      in order to apply its own ``'default'``.
    """
    raw = os.environ.get(_ALLOCATOR_ENV)
    if raw is None:
        return
    if not raw.strip():
        del os.environ[_ALLOCATOR_ENV]
        if _resolve_proc_id() == 0:
            print_fn(f"  [runtime] {_ALLOCATOR_ENV} was set but blank; "
                     f"removed it (blank = unset).  jaxlib rejects '' "
                     f"outright, so leaving it would have surfaced as "
                     f"\"Backend 'cuda' is not in the list of known "
                     f"backends\".", flush=True)
        return
    if raw.lower() in ALLOCATOR_SPELLINGS:            # jaxlib: .lower(), no strip
        _check_allocator_on_leg(raw)
        return
    raise ValueError(
        f"{_ALLOCATOR_ENV}={raw!r} is not a value jaxlib accepts.  Legal: "
        f"{' | '.join(ALLOCATOR_SPELLINGS)} — compared after .lower() and "
        f"WITHOUT stripping, so surrounding whitespace is itself a "
        f"rejection.  Unset (or blank, which LORRAX removes) leaves jaxlib "
        f"its own default, BFC.  Left to jaxlib this raises inside CUDA "
        f"plugin discovery, where the exception is swallowed and reported "
        f"as \"Backend 'cuda' is not in the list of known backends\" — a "
        f"message that names neither this variable nor its value, and "
        f"reads as missing hardware rather than a typo.")


def _check_allocator_on_leg(raw: str) -> None:
    """Refuse a jaxlib-legal allocator that this run's GPU leg cannot build.

    ``PlatformLeg.xla_allocators`` (:data:`lxkit.LEGS`) lists what the leg's
    PJRT plugin accepts.  ROCm's refuses ``cuda_async`` at client creation
    ("CUDA async allocator requires CUDA >= 11.2", MI250X, jax 0.9.1, runtime
    lane 2026-10-14), inside backend discovery, as an anonymous
    "Unable to initialize backend 'rocm'".  A CPU run is not checked.
    """
    first = os.environ.get("JAX_PLATFORMS", "").split(",")[0].strip().lower()
    if first == "cpu":
        return
    leg = _gpu_leg()
    if leg is None or not leg.xla_allocators or raw.lower() in leg.xla_allocators:
        return
    raise ValueError(
        f"GATE xla_allocator_leg: {_ALLOCATOR_ENV}={raw!r} is not available on "
        f"the {leg.key} leg (lxkit.LEGS xla_allocators: "
        f"{' | '.join(leg.xla_allocators)}).  Left to jaxlib the {leg.key} "
        f"plugin refuses it while the client is created, reported as "
        f"\"Unable to initialize backend\".  Unset it: the runtime's pool policy "
        f"for this leg is {leg.xla_allocator or 'jaxlib default'!r}.  A site "
        f"script or module carrying another machine's environment is the "
        f"usual source.")


# ---------------------------------------------------------------------------
# CPU-only runs must not pay for the CUDA PJRT plugin
# ---------------------------------------------------------------------------

# "done"  -- the import blocker is installed
# "said"  -- one of the announcements has already been printed.  This function
#            is called from four entry points on purpose (see below), and two
#            of them fire in every driver, so without this the opt-out warning
#            prints twice (observed, job 7882076 cell c4_knob0).
_GPU_PLUGIN_SKIP_STATE = {"done": False, "said": False}


def _gpu_plugin_say(msg: str) -> None:
    if _GPU_PLUGIN_SKIP_STATE["said"] or _resolve_proc_id() != 0:
        return
    _GPU_PLUGIN_SKIP_STATE["said"] = True
    print(msg, flush=True)


def skip_gpu_plugin_discovery(*, announce: bool = True) -> bool:
    """When this run cannot use a GPU, stub ``jax_plugins`` on ``sys.meta_path``.

    Prevents jax's PJRT plugin discovery from cold-dlopening CUDA/ROCm
    libraries on CPU-only runs (measured 63.9 s on Lustre in job 7882055).
    Arms when ``JAX_PLATFORMS`` resolves to ``cpu`` or when no GPU device is
    present on the node; returns True when the skip is in force.
    """
    plat = os.environ.get("JAX_PLATFORMS", "").strip().lower()
    plats = [p.strip() for p in plat.split(",") if p.strip()]
    wants_gpu = any(p in ("cuda", "gpu", "rocm") for p in plats)

    if _GPU_PLUGIN_SKIP_STATE["done"]:
        # The import blocker is already installed, but arm 2's OTHER half —
        # pinning ``JAX_PLATFORMS=cpu`` so the resolved platform agrees with
        # the hardware — is per-CALL state: a later caller (a second
        # ``set_default_env()`` in the same process, e.g. another driver
        # entry or a test) may have re-set ``JAX_PLATFORMS`` to a GPU
        # request after the first arming.  Re-apply the demotion for this
        # call's env; without it the function returns True while leaving a
        # ``cuda,cpu`` request standing on a GPU-less node (the exact
        # disagreement ``test_set_default_env_defaults`` pins).
        if wants_gpu and not _gpu_is_present():
            os.environ.pop("JAX_PLATFORM_NAME", None)
            os.environ["JAX_PLATFORMS"] = "cpu"
        return True
    if plats == ["cpu"]:
        arm = "JAX_PLATFORMS=cpu"
    elif wants_gpu and not _gpu_is_present():
        arm = f"JAX_PLATFORMS={plat!r} but no GPU device on this node"
    else:
        # No platform stated at all, or a GPU is stated and present: leave
        # jax's discovery exactly as it is.  Guessing here would be the one
        # way this function could cost someone a GPU.
        return False

    import sys

    if any(n.startswith("jax_plugins.xla_") for n in sys.modules):
        # Too late: something already imported and initialised the plugin, so
        # the libraries are loaded and stubbing now would only hide it.  The
        # STARTUP SAVING is lost, but the arm-2 demotion is not: reaching
        # this line at all means the run is CPU-only (arm 1 or arm 2 was
        # chosen above), so pin ``JAX_PLATFORMS=cpu`` exactly as the normal
        # arm-2 path does.  Without this, a caller asking ``cuda,cpu`` on a
        # GPU-less node where the plugin import already happened (any pytest
        # process: jax's own discovery imports the plugin during the first
        # backend init) is left with a resolved platform that disagrees
        # with the hardware.
        if plats != ["cpu"] and not _gpu_is_present():
            os.environ.pop("JAX_PLATFORM_NAME", None)
            os.environ["JAX_PLATFORMS"] = "cpu"
            _record_demotion(
                f"JAX_PLATFORMS was requested as {plat!r} and was pinned to "
                f"'cpu' (no GPU device on this node); the GPU plugin was "
                f"already imported, so only the demotion — not the startup "
                f"saving — is in force.")
        if announce:
            _gpu_plugin_say(
                "[runtime] NOTE: the CUDA PJRT plugin was already imported "
                "before skip_gpu_plugin_discovery() ran; the CPU-only "
                "startup saving is NOT in force for this process.")
        return False

    import importlib.abc
    import importlib.machinery
    from types import ModuleType

    class _NoopPluginLoader(importlib.abc.Loader):
        def create_module(self, spec):
            mod = ModuleType(spec.name)
            mod.__path__ = []           # so pkgutil.iter_modules finds nothing
            mod.initialize = lambda: None
            return mod

        def exec_module(self, module):
            return None

    class _JaxPluginBlocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "jax_plugins" or fullname.startswith("jax_plugins."):
                return importlib.machinery.ModuleSpec(
                    fullname, _NoopPluginLoader(), is_package=True)
            return None

    sys.meta_path.insert(0, _JaxPluginBlocker())
    _GPU_PLUGIN_SKIP_STATE["done"] = True
    _record_demotion(
        f"GPU PJRT plugin discovery was skipped ({arm}), so no CUDA library "
        f"was loaded; the measured saving on a cold Frontera node is 76.9 s "
        f"(job 7882076).")
    if announce:
        _gpu_plugin_say(
            f"[runtime] {arm}: skipping GPU PJRT plugin discovery (no CUDA "
            f"libraries are loaded; measured 76.9 s of cold start on "
            f"Frontera, job 7882076).")
    if plats != ["cpu"]:
        # Arm 2: this IS the CPU demotion, taken early.  Do the rest of what
        # fallback_to_cpu_if_no_gpu_backend() does on demotion, so the run's
        # observable state is the same as if it had discovered the absence of
        # a GPU the slow way -- including SAYING which wire the collectives
        # are on, which is load-bearing (gloo's reduce-scatter corrupts).
        os.environ.pop("JAX_PLATFORM_NAME", None)
        os.environ["JAX_PLATFORMS"] = "cpu"
        _record_demotion(
            f"JAX_PLATFORMS was requested as {plat!r} and was pinned to 'cpu' "
            f"before backend init because this node exposes no GPU device "
            f"node; this run has no GPU.")
        announce_cpu_collectives()
    return True


def tune_blas_threading() -> bool:
    """Stop OpenBLAS's idle workers from spinning in every copy mapped from
    now on (``setdefault`` ``OPENBLAS_THREAD_TIMEOUT=1``).  Returns True when
    the default is in the environment.

    Runs as the FIRST statement of this package (see the top of this file),
    so it never needs calling; this name is the public handle.  Every driver
    imports ``runtime`` before numpy, and the driver packages (``gw``,
    ``bse``, ``centroid``, ``bandstructure``) import it in their
    ``__init__``, so ``import gw.<anything>`` tunes numpy's copy too;
    ``tests/test_runtime_blas_env.py`` holds that order.  A copy mapped
    before (numpy imported first) cannot be tuned in-process: GATE blas_spin
    in :func:`bootstrap` refuses that process unless the launch exported the
    variable.

    WHY, the cost, and the per-library witness: ``runtime.blas_env``.
    """
    return _tune_blas_at_import()


# glibc mallopt parameter numbers (malloc.h).
_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3


def tune_glibc_malloc() -> bool:
    """Pin glibc's mmap/trim thresholds so freed XLA:CPU transients go back
    to the OS.  Returns True when the tuning was applied; every path that
    leaves it unapplied (opt-out, missing libc/mallopt, mallopt rejecting
    the value) announces itself on rank 0 — this tuning is a load-bearing
    OOM mitigation, and a guard that matters must say when it is not in
    force (QUALITY_PATTERNS #5/#7).

    WHY (workstream T, measured on Frontera).  XLA:CPU allocates and frees
    every intermediate through plain ``malloc``/``free``.  glibc's mmap
    threshold is DYNAMIC: the first time an mmap'd block is freed, glibc
    raises the threshold to that block's size (capped at 32 MB) and sets
    ``trim_threshold = 2 x mmap_threshold``.  From then on every allocation
    below 32 MB is served from the sbrk heap / per-thread arenas, and heap
    memory is returned to the OS only when the *top* of the heap happens to
    be free.  With 28 XLA worker threads churning multi-MB contraction
    scratch that condition is essentially never met, so RSS ratchets up
    monotonically for as long as the process keeps doing work — anonymous
    memory, page cache flat.

    In the ISDF zeta fit that showed up as a per-r-chunk ramp proportional to
    the back-solve FLOP count: +0.35 GB/rank/r-chunk at MoS2 12x12 / 606
    centroids / P=80, and +6.6 GB/rank/r-chunk at 1998 centroids / P=144,
    which is what killed jobs 7874803 / 7875070 / 7875071 with
    ``std::bad_alloc`` mid-loop while the planner's static estimate was
    comfortable.  ``jax.live_arrays()`` stayed EXACTLY constant throughout —
    nothing was retained on the JAX side.

    Pinning ``M_MMAP_THRESHOLD`` also DISABLES the dynamic adjustment, so
    every allocation at or above the threshold is mmap'd and ``munmap``'d on
    free — returned to the OS immediately, no fragmentation.  Measured cost:
    within noise (~4% on the r-chunk wall at 40 nodes), and steady-state RSS
    dropped 2.3 -> 1.7 GB/rank as a bonus.

    Thresholds: ``M_MMAP_THRESHOLD`` 1 MiB, ``M_TRIM_THRESHOLD`` 128 MiB.
    """
    reason = None
    mmap_mb = trim_mb = None
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        mmap_mb, trim_mb = 1, 128
        ok = libc.mallopt(_M_MMAP_THRESHOLD, mmap_mb * 1024 * 1024)
        ok &= libc.mallopt(_M_TRIM_THRESHOLD, trim_mb * 1024 * 1024)
        if not ok:
            reason = "mallopt() returned 0 (threshold value rejected)"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    _MALLOC_TUNE.update(applied=(reason is None), mmap_mb=mmap_mb,
                        trim_mb=trim_mb, reason=reason)
    if reason is not None:
        _record_demotion(
            f"glibc malloc tuning was NOT applied ({reason}), so the "
            f"per-r-chunk RSS ramp that OOM-killed jobs 7874803, 7875070 and "
            f"7875071 is not mitigated on this rank (workstream T).")
        # This is the load-bearing mitigation for the +GB/rank/r-chunk RSS
        # ramp that killed jobs 7874803/7875070/7875071 with std::bad_alloc
        # (workstream T).  It used to fail silently here — a run whose OOM
        # guard never armed left zero log evidence (release audit
        # 2026-07-28).  Rank 0 speaks: glibc/mallopt behaviour is uniform
        # across the ranks of one homogeneous job.
        if _resolve_proc_id() == 0:
            print(f"[runtime] WARNING: glibc malloc tuning NOT applied "
                  f"({reason}); expect the RSS ramp on long CPU runs that "
                  f"OOM-killed jobs 7874803/7875070/7875071 — see "
                  f"workstream T.", flush=True)
        return False
    return True


# ---------------------------------------------------------------------------
# CPU collectives announcement
# ---------------------------------------------------------------------------
#
# LORRAX runs its multi-process CPU collectives on MPI
# (JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi -> MPItrampoline -> Intel MPI).  The
# harness sets that, not this module: MPITRAMPOLINE_LIB names a build artifact
# outside the repo, so the choice has to stay visible in the launch script
# (docs/environment/transports.md).
#
# What this function does is make the resolved choice AUDIBLE and enforce the
# correctness floor.  jax's own
# default is gloo, and gloo is not merely slower here -- its reduce-scatter
# SILENTLY CORRUPTS ~5% of executions with a plausible wrong value and a zero
# exit code.  A forgotten export is not a supported demotion: every rank
# refuses before JAX distributed initialization.  One rank-0 success line,
# no branching on transport anywhere else in src/.


def announce_cpu_collectives() -> None:
    """Enforce MPI for multi-process CPU and print it once, from rank 0.

    No-op for single-process runs and for non-CPU platforms (GPU collectives
    are NCCL's).  A multi-process CPU run refuses any non-MPI implementation
    and an unset/nonexistent wrapper because gloo's measured failure is
    silent data corruption (see docs/environment/transports.md).
    """
    if _resolve_proc_count() <= 1:
        return
    plat = os.environ.get("JAX_PLATFORMS", "").strip().lower()
    if plat and "cpu" not in [p.strip() for p in plat.split(",")]:
        return                          # pure-GPU platform: NCCL owns these
    # A multi-platform value ("cuda,cpu" — the bootstrap(platform="gpu")
    # default) lands on the CPU backend only when no GPU is actually there.
    # On a real GPU node it does not, and warning about the CPU collectives
    # implementation would be a false positive.  (Same test the Gloo pin used
    # to make, and the same one fallback_to_cpu_if_no_gpu_backend makes.)
    if plat and plat != "cpu" and _gpu_is_present():
        return
    impl = os.environ.get(
        "JAX_CPU_COLLECTIVES_IMPLEMENTATION", "gloo").strip().lower() or "gloo"
    if impl != "mpi":
        raise RuntimeError(
            f"multi-process CPU collectives resolved to {impl!r}, not 'mpi'. "
            "This is refused because gloo reduce-scatter is measured to "
            "return plausible wrong data silently (~5% of executions, rc=0) "
            "and is 14-30x slower on this fabric.  Use the machine CPU-MPI "
            "launch recipe in docs/environment/transports.md.")
    wrap = os.environ.get("MPITRAMPOLINE_LIB", "")
    if not wrap or not os.path.isfile(wrap):
        raise RuntimeError(
            "JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi requires "
            "MPITRAMPOLINE_LIB to name an existing adapter; use the machine "
            "CPU-MPI launch recipe in docs/environment/transports.md.  Got "
            f"{wrap or '<unset>'!r}.")
    if _resolve_proc_id() == 0:
        print(f"[runtime] CPU collectives: mpi (MPItrampoline -> {wrap}).",
              flush=True)


#: Launcher variables for this process's world size and rank, the JAX_*
#: overrides first, then the process's own MPI launcher, then Slurm: hydra
#: (Frontera's ibrun) starts its ranks under one Slurm task per node, so they
#: inherit a shared SLURM_PROCID.
_WORLD_SIZE_ENVS = ("JAX_PROCESS_COUNT", "JAX_NUM_PROCESSES",
                    "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE", "PMI_SIZE",
                    "SLURM_NTASKS")
_WORLD_RANK_ENVS = ("JAX_PROCESS_INDEX", "OMPI_COMM_WORLD_RANK",
                    "MV2_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID")


def _first_env(names, default: int) -> tuple:
    """(variable, integer value) of the first of ``names`` that is set."""
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return name, int(raw)
    return None, default


def _resolve_proc_count() -> int:
    """Process count: the first of :data:`_WORLD_SIZE_ENVS` that is set, else 1."""
    return _first_env(_WORLD_SIZE_ENVS, 1)[1]


def _resolve_proc_id() -> int:
    """Process index: the first of :data:`_WORLD_RANK_ENVS` that is set, else 0."""
    return _first_env(_WORLD_RANK_ENVS, 0)[1]


def _refuse_split_launch() -> None:
    """Refuse a launch whose tasks would each form a one-process world.

    Each would compute the whole result, believe it is rank 0 and overwrite
    the same output files.  Decided from the launcher variables alone, before
    any input, output or backend exists.
    """
    name, count = _first_env(_WORLD_SIZE_ENVS, 1)
    several = [f"{v}={os.environ[v].strip()}" for v in _WORLD_SIZE_ENVS
               if os.environ.get(v, "").strip() not in ("", "0", "1")]
    if count <= 1 and several:
        raise RuntimeError(
            f"GATE split_launch: the launcher says this process is one of "
            f"several ({', '.join(several)}), but {name}={count} resolves a "
            f"one-process world, so every task would redo the whole "
            f"calculation and overwrite the same outputs.  Unset {name} or "
            f"set it to the task count, or launch one task.")


def _resolve_coordinator_address() -> str | None:
    """Process 0's ``host:port``, or None to leave it to jax's cluster detection.

    ``JAX_COORDINATOR_ADDRESS`` overrides.  In a Slurm step: the step's first
    host, never the allocation's, and a port in jax's range [61440, 65535]
    keyed on the job and the step, so concurrent steps of one job and steps
    of two jobs sharing a node take different ports.  The step's reserved
    ports (``SLURM_STEP_RESV_PORTS``) are not used: Cray PMI listens on them.
    """
    explicit = os.environ.get("JAX_COORDINATOR_ADDRESS", "").strip()
    nodelist = os.environ.get("SLURM_STEP_NODELIST", "").strip()
    job = os.environ.get("SLURM_JOB_ID", "").strip()
    if explicit or not (nodelist and job.isdigit()):
        return explicit or None
    from runtime.network_env import expand_nodelist
    hosts = expand_nodelist(nodelist)
    if not hosts:
        return None
    step = os.environ.get("SLURM_STEP_ID", "0").strip()
    step = int(step) if step.isdigit() else 0
    return f"{hosts[0]}:{61440 + (int(job) + 257 * step) % 4096}"


def _under_tool(marker: str, environ=None, maps_text: str | None = None) -> bool:
    """This process runs under the tracer whose library name contains ``marker``:
    it is preloaded (``LD_PRELOAD``, or rocprofv3's ``ROCP_TOOL_LIBRARIES`` /
    ``ROCPROF_TOOL_LIBRARY``) or already mapped."""
    env = os.environ if environ is None else environ
    if any(
        marker in env.get(v, "")
        for v in ("LD_PRELOAD", "ROCP_TOOL_LIBRARIES", "ROCPROF_TOOL_LIBRARY")
    ):
        return True
    if maps_text is None:
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
                maps_text = fh.read()
        except OSError:
            return False
    return marker in maps_text


def _active_profiler(*, environ=None, maps_text: str | None = None) -> str | None:
    """Detect whether this process runs under ``rocprofv3``, ``nsys``, or ``ncu``.

    Inspects vendor profiler environment hooks first (zero I/O in the common
    unprofiled case when ``maps_text`` is provided, or a single ``/proc/self/maps``
    read as fallback on Linux).  Returns ``"rocprofv3"``, ``"nsys"``, ``"ncu"``,
    or ``None``.
    """
    env = os.environ if environ is None else environ
    ld_preload = str(env.get("LD_PRELOAD") or "")
    ld_preload_low = ld_preload.lower()

    if (
        str(env.get("ROCPROF_TOOL_LIBRARY") or "").strip()
        or str(env.get("ROCP_TOOL_LIBRARIES") or "").strip()
        or "librocprofiler-sdk-tool" in ld_preload_low
        or "rocprof" in ld_preload_low
    ):
        return "rocprofv3"

    if (
        str(env.get("NSYS_PROFILING_SESSION_ID") or "").strip()
        or str(env.get("NVTX_INJECTION64_PATH") or "").strip()
        or "libtoolsinjection" in ld_preload_low
        or "nsys" in ld_preload_low
    ):
        return "nsys"

    if (
        str(env.get("NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE") or "").strip()
        or any(
            str(k).startswith("NCU_") and str(v or "").strip()
            for k, v in env.items()
        )
        or "libcupti" in ld_preload_low
        or "ncu" in ld_preload_low
    ):
        return "ncu"

    if maps_text is None:
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
                maps_text = fh.read()
        except OSError:
            return None
    if "librocprofiler-sdk-tool" in maps_text:
        return "rocprofv3"
    if "libToolsInjection" in maps_text:
        return "nsys"
    return None


def _sync_gpu_for_profiler_exit() -> None:
    """Synchronize an already-loaded HIP or CUDA runtime before profiler exit flush.

    Uses ``os.RTLD_NOLOAD`` strictly so this helper NEVER ``dlopen``s a second
    GPU runtime or initializes a device context on CPU-only runs.
    """
    noload = getattr(os, "RTLD_NOLOAD", None)
    if noload is None:
        return
    import ctypes
    mode = ctypes.RTLD_LOCAL | noload
    for lib_name in ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"):
        try:
            hip = ctypes.CDLL(lib_name, mode=mode)
        except OSError:
            continue
        fn = getattr(hip, "hipDeviceSynchronize", None)
        if fn is not None:
            try:
                fn.argtypes = []
                fn.restype = ctypes.c_int
                fn()
            except Exception:                                 # noqa: BLE001
                pass
        break
    for lib_name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            cudart = ctypes.CDLL(lib_name, mode=mode)
        except OSError:
            continue
        sync_fn = getattr(cudart, "cudaDeviceSynchronize", None)
        if sync_fn is not None:
            try:
                sync_fn.argtypes = []
                sync_fn.restype = ctypes.c_int
                sync_fn()
            except Exception:                                 # noqa: BLE001
                pass
        stop_fn = getattr(cudart, "cudaProfilerStop", None)
        if stop_fn is not None:
            try:
                stop_fn.argtypes = []
                stop_fn.restype = ctypes.c_int
                stop_fn()
            except Exception:                                 # noqa: BLE001
                pass
        break


def check_profiler_ranks(*, environ=None, maps_text: str | None = None) -> None:
    """GATE profiler: refuse a step larger than the leg's vendor tracer survives.

    The device leg declares ``profiler = (tool, library marker, largest
    process count)`` (:data:`lxkit.LEGS`); a step under that tool with more
    processes refuses here, before the collective library starts, instead of
    deadlocking in its first collective (rocprofv3 --kernel-trace with RCCL at
    P=4, Screening lane 2026-10-14).  A limit of 0 never refuses (nsys).
    """
    leg = _gpu_leg()
    if leg is None or not getattr(leg, "profiler", ()):
        return
    tool, marker, limit = leg.profiler
    if not limit or not _under_tool(marker, environ, maps_text):
        return
    count = _resolve_proc_count()
    if count > limit:
        raise RuntimeError(
            f"GATE profiler: refusing a {count}-process {leg.key} step under {tool}: "
            f"{tool} deadlocks the leg's collective library above {limit} "
            f"process(es) (lxkit.LEGS[{leg.key!r}].profiler).  Profile a "
            f"{limit}-process run, or run without {tool}.")


_MPI_FIRST_DONE: list = []


def init_mpi_before_device_collectives(*, say=None) -> None:
    """Initialize MPI through the host leg now, when the site requires MPI to
    open its network endpoint before the device collective library does.

    The site profile's ``mpi_before_collectives`` (Frontier: with RCCL's OFI
    plugin first, cray-mpich's endpoint creation fails with ENOSPC on every
    rank), recorded by :func:`runtime.network_env.configure_gpu_network` for a
    multi-node step it applied.  Runs after backend start-up (the device leg
    opens before the host leg, the SONAME rule) and before any collective;
    collective over the launch's processes (``MPI_Init_thread``), so every
    rank reaches it from :func:`bootstrap`.  Idempotent; a no-op elsewhere.
    """
    if _MPI_FIRST_DONE:
        return
    _MPI_FIRST_DONE.append(True)
    from runtime.network_env import network_configuration
    decision = network_configuration() or {}
    if not decision.get("mpi_before_collectives"):
        return
    import time
    from ffi.common import ffi_loader
    t0 = time.time()
    ffi_loader.phdf5_init_mpi("cpu")
    (say or rank0_print)(f"[runtime] MPI initialized before the first {decision.get('library', '')} "
                         f"collective ({decision['policy']}, {time.time() - t0:.2f} s).")


def _resolve_dist_init_timeout_s(proc_count: int) -> int:
    """Resolve ``jax.distributed.initialize`` timeout (seconds) scaled by ``proc_count``."""
    raw = os.environ.get("LORRAX_DIST_INIT_TIMEOUT_S")
    if raw is not None and raw.strip():
        try:
            val = int(float(raw.strip()))
        except ValueError as exc:
            raise ValueError(
                f"LORRAX_DIST_INIT_TIMEOUT_S={raw!r} must be a positive number of seconds."
            ) from exc
        if val <= 0:
            raise ValueError(
                f"LORRAX_DIST_INIT_TIMEOUT_S={raw!r} must be a positive number of seconds."
            )
        return val
    p = int(proc_count)
    if p > 256:
        return 900
    if p > 64:
        return 600
    return 300


def _ensure_rlimit_nofile(
    proc_count: int | None = None,
    *,
    proc_id: int | None = None,
    warn_fn=None,
) -> tuple[int, int] | None:
    """Raise soft ``RLIMIT_NOFILE`` up to ``min(hard, max(soft, 65536))`` before socket bringup.

    At ``P >= 256``, fails closed with ``GATE rlimit_nofile`` if the resulting soft
    limit is still below ``max(2 * P + 2048, 16384)``; warns on rank 0 when ``P < 256``.
    """
    try:
        import resource
    except ImportError:
        return None
    p = _resolve_proc_count() if proc_count is None else max(1, int(proc_count))
    rank = _resolve_proc_id() if proc_id is None else int(proc_id)
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return None
    rlim_inf = getattr(resource, "RLIM_INFINITY", -1)
    need = max(2 * p + 2048, 16384)
    target = max(65536, need)
    if hard == rlim_inf:
        want_soft = soft if soft == rlim_inf else max(int(soft), target)
    else:
        want_soft = int(hard) if soft == rlim_inf else min(int(hard), max(int(soft), target))
    new_soft = soft
    if soft != rlim_inf and want_soft > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want_soft, hard))
            new_soft = want_soft
        except (OSError, ValueError):
            new_soft = soft
    if new_soft != rlim_inf and int(new_soft) < need:
        msg = (
            f"GATE rlimit_nofile: got soft RLIMIT_NOFILE={new_soft} (hard={hard}) "
            f"for P={p} ranks; want >= {need} (max(2*P + 2048, 16384)); "
            "why: gRPC coordination, RCCL/NCCL sockets, CXI, MPI, HDF5, and rank-local "
            "scratch fds exhaust low open-file ceilings with EMFILE at scale; "
            f"fix: raise open-file limits (`ulimit -n {max(65536, need)}`) in your batch job."
        )
        if p >= 256:
            raise RuntimeError(msg)
        if rank == 0:
            if warn_fn is not None:
                warn_fn(msg)
            else:
                import sys as _sys
                print(f"  [runtime] WARNING: {msg}", file=_sys.stderr, flush=True)
    return (int(new_soft), int(hard))


def init_jax_distributed() -> None:
    """Call ``jax.distributed.initialize()`` once per process when P > 1.

    The world comes from the launcher variables, so a launch whose tasks would
    each form a one-process world refuses here, in every driver.  The guard is
    jax's own ``jax.distributed.is_initialized()``: per process, so a driver
    started by a P > 1 parent initializes its own world.

    ``local_device_ids`` is one id per device the launcher made visible
    (:func:`_visible_device_count`): ``select_gpu.sh`` pins one GPU per rank
    through ``CUDA_VISIBLE_DEVICES``, and without the ids every process would
    claim every local GPU.  The coordinator is
    :func:`_resolve_coordinator_address`; where that is None, jax's cluster
    detection supplies it (Open MPI's ``mpirun``, Kubernetes, Cloud TPU) or
    the launch refuses, naming ``JAX_COORDINATOR_ADDRESS``.
    """
    _refuse_split_launch()
    proc_count = _resolve_proc_count()
    if proc_count <= 1:
        _DISTRIBUTED_FORM[:] = [
            "jax.distributed.initialize() was not called because this is a "
            "single-process run"]
        return
    jax = _import_jax()
    if jax.distributed.is_initialized():
        return
    n_local = _visible_device_count()
    local_ids = list(range(n_local)) if n_local else None
    coord = _resolve_coordinator_address()
    init_kwargs = dict(
        coordinator_address=coord,
        num_processes=proc_count,
        process_id=_resolve_proc_id(),
        local_device_ids=local_ids,
    )
    if proc_count > 64 or "LORRAX_DIST_INIT_TIMEOUT_S" in os.environ:
        timeout_s = _resolve_dist_init_timeout_s(proc_count)
        try:
            import inspect
            if "initialization_timeout" in inspect.signature(jax.distributed.initialize).parameters:
                init_kwargs["initialization_timeout"] = timeout_s
        except (TypeError, ValueError):
            pass
    try:
        # SIGTERM has to end the process.  JAX's preemption service (nothing here uses it) only
        # takes note of it: the peers of a rank that failed then sit in their device collective
        # until srun's KillWait, 30 s, is over.
        if "jax_enable_preemption_service" in getattr(getattr(jax, "config", None), "values", ()):
            jax.config.update("jax_enable_preemption_service", False)
        jax.distributed.initialize(**init_kwargs)
    except ValueError as exc:
        if coord is not None:
            raise
        raise RuntimeError(
            f"GATE coordinator_address: {proc_count} processes "
            f"({_first_env(_WORLD_SIZE_ENVS, 1)[0]}) and no coordinator: this "
            f"is not a Slurm step and jax's cluster detection found none "
            f"({exc}).  Export JAX_COORDINATOR_ADDRESS=<process 0's "
            f"host>:<free port> on every rank (config/local/launch.sh does), "
            f"or launch with srun.") from exc
    timeout_note = (
        f", initialization_timeout={init_kwargs['initialization_timeout']}s"
        if "initialization_timeout" in init_kwargs else ""
    )
    _DISTRIBUTED_FORM[:] = [
        f"jax.distributed.initialize() ran with coordinator_address="
        f"{coord or 'from jax cluster detection'!r}, num_processes="
        f"{proc_count} and local_device_ids={local_ids}{timeout_note}"]


def _enforce_gpu_placement() -> None:
    """One GPU per process at P > 1, and one GPU model and memory class in the job.

    A single process over several GPUs is left alone: centroid selection runs
    that way, and SlabIO refuses it by name at its first open.
    """
    import hashlib
    import jax
    import numpy as np
    from common.collectives import all_gather_processes

    from lxkit import device_vendor
    gpus = [device for device in jax.local_devices()
            if device.platform == "gpu" or device_vendor(device) in ("cuda", "rocm")]
    if len(gpus) > 1 and jax.process_count() > 1:
        vendor = device_vendor(gpus[0])
        if vendor == "rocm":
            coll = "RCCL"
            relaunch = "srun -n <GPUs> --gpus-per-task=1 --gpu-bind=closest <cmd>"
        else:
            coll = "NCCL"
            relaunch = "srun -n <GPUs> --gpus-per-node=4 src/ffi/cpp/select_gpu.sh <cmd>"
        raise RuntimeError(
            f"GATE one_gpu_per_process: process {jax.process_index()} of "
            f"{jax.process_count()} addresses {len(gpus)} GPUs; the SlabIO, "
            f"{coll} and distributed-solver transports run one process per GPU.  "
            f"Launch one rank per GPU with each rank pinned to its own device "
            f"({relaunch}, or "
            f"{'/'.join(_device_visibility_envs())}=<local rank>; lx run -G 4 -n 4).")
    # Remote JAX device descriptors report this client's model, so exchange
    # measured local targets rather than trusting jax.devices() metadata.
    kinds = [device.device_kind for device in gpus]
    digest = hashlib.sha256(repr(kinds).encode()).digest()
    targets = all_gather_processes(np.frombuffer(digest, dtype=np.uint8))
    if np.any(targets != targets[0]):
        raise RuntimeError(
            "GATE heterogeneous_gpu_targets: mixed GPU models can compile "
            "incompatible collective schedules and silently corrupt results; "
            f"local models={kinds}. Allocate one GPU model and memory class "
            "for the job.")


_NCCL_WARMED_MESHES: set = set()


def nccl_warmup(mesh_xy) -> None:
    """Pre-initialise every NCCL communicator and P2P channel we'll need later.

    First call on a new NCCL communicator pays ``ncclCommInitRank`` cost
    (~1-2 s on A100) — topology discovery, and the first ``all_to_all`` pays
    an additional P2P channel-setup cost (~280-350 ms across GWJAX, BSE,
    HTransform, Exciton Bands).  Each unique ``replica_groups`` pattern is a
    separate communicator.  Our 2D mesh uses three clique patterns:

      * full-mesh ``('x','y')`` — ``{{0,1,2,3}}``
      * ``'x'``-axis            — ``{{0,1},{2,3}}``
      * ``'y'``-axis            — ``{{0,2},{1,3}}``

    Firing tiny dummy ``psum`` and ``all_to_all`` ops across all three
    patterns in ONE fused ``jit(shard_map(...))`` at driver init warms every
    NCCL ring/tree and P2P channel (``all_gather``/``psum_scatter`` reuse the
    same ``ncclComm_t`` channels as ``psum``) and moves the multi-second
    first-call cost off timed stages (1 cached program + 1 sync).  Idempotent
    per mesh (marks warmed after completion); no-op in single-process mode.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    if jax.process_count() <= 1:
        return
    key = (tuple(int(d.id) for d in mesh_xy.devices.ravel()),
           tuple(mesh_xy.axis_names))
    if key in _NCCL_WARMED_MESHES:
        return
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import all_to_all as lx_all_to_all, device_put_process_tiles
    from .env_flags import env_bool

    ax_names = tuple(mesh_xy.axis_names)
    p_total = int(mesh_xy.size)
    full_shape = tuple(int(mesh_xy.shape[ax]) for ax in ax_names) + (p_total,)
    full_spec = P(*ax_names, None)

    def _local_zero_shard(idx):
        shard_shape = tuple(
            len(range(*slc.indices(dim)))
            for slc, dim in zip(idx, full_shape)
        )
        return np.zeros(shard_shape, dtype=np.float64)

    # Allocate ONLY each process's local (1, ..., 1, P) shard (32 KiB at P=4096)
    # rather than a global (px, py, P) host array (128 MiB/rank = 512 GiB aggregate).
    x_in = device_put_process_tiles(
        full_shape,
        NamedSharding(mesh_xy, full_spec),
        _local_zero_shard,
    )
    # At P >= 64, avoid forcing a full-mesh P-way all_to_all P2P channel setup
    # at boot (O(P^2) connections at P=4096) unless explicitly requested; still
    # warm full-mesh psum plus per-axis ('x', 'y') psum and all_to_all.
    warm_full_a2a = (p_total < 64) or env_bool("LORRAX_WARMUP_ALL_TO_ALL", False)

    def _local_warm(a):
        last = a.ndim - 1
        acc = jax.lax.psum(a, ax_names)  # exact-reduce: nccl warmup of zeros
        if warm_full_a2a:
            acc = acc + lx_all_to_all(
                a, ax_names, split_axis=last, concat_axis=last, tiled=True)
        for ax in ax_names:
            if int(mesh_xy.shape[ax]) > 1:
                acc = acc + jax.lax.psum(a, ax)  # exact-reduce: nccl warmup of zeros
                acc = acc + lx_all_to_all(
                    a, ax, split_axis=last, concat_axis=last, tiled=True)
        return jnp.sum(acc)

    mapped = shard_map(
        _local_warm, mesh=mesh_xy, in_specs=full_spec, out_specs=P(),
        check_vma=False)
    jax.block_until_ready(
        jax.jit(mapped, out_shardings=NamedSharding(mesh_xy, P()))(x_in))
    _NCCL_WARMED_MESHES.add(key)


def _gpu_is_present() -> bool:
    """True if a GPU of any vendor is visible to this process.

    Answered before the device client exists, from each device leg's device
    nodes and visibility variables (:func:`lxkit.legs.leg_device_present`:
    NVIDIA ``/dev/nvidia[0-9]*``, ``/dev/nvidiactl`` or WSL2's mapped
    ``libcuda``; AMD ``/dev/kfd``; a vendor's visibility variable set empty
    masks that vendor).  Decides whether a GPU-backend init failure is benign
    (no GPU here: run on CPU) or genuine (a GPU node with a driver problem,
    which is re-raised).  The vendor of the devices the run uses is read
    later, from the client (:func:`lxkit.device_vendor`).
    """
    from lxkit import accelerator_legs, leg_device_present
    return any(leg_device_present(leg) for leg in accelerator_legs())


def _gpu_plugin_platform() -> str:
    """The ``JAX_PLATFORMS`` name of the installed jaxlib GPU plugin's leg:
    ``"rocm"`` for a ROCm build, else ``"cuda"``.

    The plugin is read from the ``jax_plugins`` namespace directories without
    importing it or touching a device (:func:`lxkit.installed_plugin_leg`),
    because it decides ``JAX_PLATFORMS`` before the backend exists; with none
    found the first device leg's name (``cuda``) is kept, as before.
    """
    from lxkit import accelerator_legs, installed_plugin_leg
    return (installed_plugin_leg() or accelerator_legs()[0]).jax_platforms[0]


def _gpu_leg():
    """The device leg a GPU startup configures, before any backend exists:
    the leg ``JAX_PLATFORMS``'s first entry names (``set_default_env`` sets it
    to the installed plugin's), else the installed plugin's leg
    (:func:`lxkit.startup_gpu_leg`, which also keys the JAX window in
    ``runtime.jax_support``), else the first device leg."""
    from lxkit import leg_for_jax_platform, startup_gpu_leg
    return startup_gpu_leg() or leg_for_jax_platform(_gpu_plugin_platform())


def _device_visibility_envs() -> tuple:
    """The launcher's per-vendor device-visibility variables, in lookup order:
    every device leg's (:data:`lxkit.legs.LEGS`), resolved lazily so importing
    this module stays stdlib-only."""
    from lxkit import accelerator_legs
    return tuple(env for leg in accelerator_legs() for env in leg.visibility_envs)


def pin_first_visible_device(env=None) -> tuple:
    """Restrict a process to the first GPU its launcher made visible, through
    the GPU leg's own visibility variable; return ``(variable, value)``.

    For the single-process (P1) paths that must run on ONE device.  The
    variable is the innermost of the leg's ``visibility_envs`` already set
    (ROCm: ``HIP_VISIBLE_DEVICES`` indexes within ``ROCR_VISIBLE_DEVICES``, so
    narrowing the inner one is valid whatever the outer holds), else the
    leg's innermost one, set to ``0``.  ``env`` defaults to ``os.environ``.
    A process with no GPU leg is left alone (``(None, None)``).
    """
    env = os.environ if env is None else env
    leg = _gpu_leg()
    if leg is None or not leg.visibility_envs:
        return None, None
    names = leg.visibility_envs
    var = next((n for n in reversed(names) if (env.get(n) or "").strip()), names[-1])
    first = ((env.get(var) or "0").split(",")[0].strip()) or "0"
    env[var] = first
    return var, first


def _visible_device_count() -> int:
    """How many GPUs the launcher made visible to this process; 0 when no
    visibility variable restricts them.  Read from the environment because
    ``jax.distributed.initialize`` must run before the client exists."""
    for var in _device_visibility_envs():
        raw = os.environ.get(var, "")
        if raw.strip():
            return len([x for x in raw.split(",") if x.strip()])
    return 0


def fallback_to_cpu_if_no_gpu_backend() -> None:
    """If ``jax.devices()`` fails because no GPU backend came up, retry on CPU.

    Two failure strings count as "no GPU backend":

      * ``Unknown backend: 'gpu'``            — JAX_PLATFORMS unset / 'gpu'
        with no CUDA runtime (sandbox / test contexts).
      * ``Unable to initialize backend 'cuda'`` (and the 'gpu'/'rocm'
        variants) — what JAX raises when ``JAX_PLATFORMS='cuda,cpu'`` (the
        value ``set_default_env()`` sets) is tried on a CPU node.

    We downgrade to CPU ONLY when no GPU is actually present
    (:func:`_gpu_is_present`): on a real GPU node a cuda-init failure is a
    genuine error and is re-raised rather than silently masked by a
    catastrophically-slow CPU run.  On downgrade we clear JAX_PLATFORM_NAME,
    force JAX_PLATFORMS=cpu, and drop any cached (failed) backend so the
    caller's next ``jax.devices()`` re-initialises cleanly on CPU.

    The downgrade also RE-RUNS :func:`announce_cpu_collectives`: a run that
    started on a GPU platform value skipped the announcement at bootstrap,
    and after the downgrade it IS a multi-process CPU run, so the resolved
    collectives implementation has to be stated.  An environmental accident
    must not silently change the wire under every collective
    (quality-pattern #8).
    """
    jax = _import_jax()
    caught = None
    try:
        jax.devices()
        return
    except RuntimeError as exc:
        caught = exc            # bind to a name the except block won't delete
        msg = str(exc)
    no_gpu_backend = (
        "Unknown backend: 'gpu'" in msg
        or "Unable to initialize backend 'cuda'" in msg
        or "Unable to initialize backend 'gpu'" in msg
        or "Unable to initialize backend 'rocm'" in msg)
    if not (no_gpu_backend and not _gpu_is_present()):
        # Genuine failure (real GPU-init error on a GPU node, or a
        # non-backend RuntimeError): re-raise the ORIGINAL exception.  A
        # bare ``raise`` here would throw "No active exception to re-raise"
        # since the except block has exited.
        raise caught
    os.environ.pop("JAX_PLATFORM_NAME", None)
    os.environ["JAX_PLATFORMS"] = "cpu"
    _record_demotion(
        f"The GPU backend failed to initialise and no GPU device is "
        f"present, so JAX_PLATFORMS was forced to 'cpu' after backend init "
        f"({str(msg).splitlines()[0][:160]}).")
    try:                       # drop the half-initialised cuda backend cache
        jax.clear_backends()
    except Exception:
        pass
    # The platform is CPU now, so state the collectives implementation (see
    # docstring).  announce_cpu_collectives self-guards on P<=1 and rank.
    announce_cpu_collectives()


# ===========================================================================
#  THE startup entry point
# ===========================================================================
#
# ONE function every core LORRAX driver calls, so that gw_jax, htransform,
# bse_jax, run_nscf and kmeans_cli bring the machine up in the SAME order,
# resolve GPU-vs-CPU by the SAME rule, and print the SAME account of what
# they resolved.  Before this existed the six pieces below were called by
# five drivers in four different orders, and the order is load-bearing: the
# first ``jax.devices()`` freezes the allocator, and every ``setdefault``
# after it sets a string and changes nothing (measured, job 7882443 --
# identical ``os.environ``, ``bytes_limit`` 11.805 GB vs 0.000 GB).
#
# WHY IT RETURNS THE MESH.  "Bring up the communicator stack" is not done
# when ``jax.distributed.initialize`` returns: the MPI cliques and the NCCL
# communicators do not exist yet, and whichever physics kernel fires the
# first collective creates them -- from an XLA pool worker, which is the
# refusal that killed the BSE TDA Lanczos (32 refusals at P=16, gate
# 7881216).  The mesh and its warm-up are therefore part of startup, not
# part of physics, and a driver that gets a mesh back cannot forget to warm
# it.
# ===========================================================================

#: Set by the first :func:`initialize_communicator_stack`; every later call
#: returns it.  A module global because it holds a live ``Mesh``, and the
#: thing it guards (a SECOND mesh, hence a second set of communicators) is a
#: per-process hazard.
_STACK = None


class RuntimeStack:
    """What :func:`initialize_communicator_stack` resolved, for the driver.

    Attributes
    ----------
    mesh
        THE run's ``('x','y')`` device mesh, already clique-warmed.  A
        driver should pass this everywhere a mesh is wanted and never build
        a second one: a second ``Mesh`` object is a second set of
        communicators and a second copy of every shape-keyed jit cache.
    platform, device_kind, n_devices, n_local_devices
        The RESOLVED backend, after any CPU demotion -- never the request.
    process_index, process_count
        This rank and the world size, from jax (not from SLURM).
    facts
        The dict :func:`collect_startup_facts` produced; the report is a
        pure function of it, so a test can assert on either.
    report
        The rank-0 startup block, as a tuple of sentences.  Kept so a
        driver (or a test) can re-emit or grep it without re-collecting.
    """

    __slots__ = ("mesh", "platform", "device_kind", "n_devices",
                 "n_local_devices", "process_index", "process_count",
                 "facts", "report")

    def __init__(self, *, mesh, platform, device_kind, n_devices,
                 n_local_devices, process_index, process_count, facts, report):
        self.mesh = mesh
        self.platform = platform
        self.device_kind = device_kind
        self.n_devices = n_devices
        self.n_local_devices = n_local_devices
        self.process_index = process_index
        self.process_count = process_count
        self.facts = facts
        self.report = tuple(report)

    @property
    def mesh_shape(self):
        return tuple(int(n) for n in self.mesh.devices.shape)

    def reshape(self, px: int, py: int, *, print_fn=None):
        """Replace the startup mesh with a square ``px`` x ``py`` warmed mesh (used by ``gw.downfold_cli``)."""
        say = print_fn if print_fn is not None else _print_rank0
        if (int(px), int(py)) == self.mesh_shape:
            return self.mesh
        if int(px) != int(py):
            raise ValueError(
                f"RuntimeStack.reshape({px}, {py}): only square 2-D meshes "
                f"are supported (repo docs/architecture/decisions.md, "
                f"2026-08-01) — rectangular meshes complicate ScaLAPACK "
                f"grid geometry and the divisibility contracts for no "
                f"measured benefit.  Pass --px == --py.")
        import jax
        import numpy as np
        from jax.sharding import Mesh
        from common.collectives import prepare_mesh
        devices = jax.devices()
        if int(px) * int(py) != len(devices):
            raise ValueError(
                f"RuntimeStack.reshape({px}, {py}) needs {int(px) * int(py)} "
                f"devices and this job has {len(devices)}.")
        old = self.mesh_shape
        wanted = Mesh(np.asarray(devices).reshape(int(px), int(py)),
                      axis_names=tuple(self.mesh.axis_names))
        self.mesh = prepare_mesh(wanted, axis_names=tuple(self.mesh.axis_names),
                                 print_fn=say)
        # facts and report still describe the old mesh.  Refresh every
        # mesh-derived facts entry (collect_startup_facts reads the mesh in
        # exactly these three), then rebuild the report — both formatters
        # are pure functions of facts, so this keeps report == f(facts).
        # common.report_blocks.devices_lines reads the facts
        # (facts["mesh_shape"]), not the report.
        self.facts["mesh_shape"] = self.mesh_shape
        self.facts["mesh_axes"] = tuple(self.mesh.axis_names)
        if isinstance(self.facts, _StartupFacts):
            self.facts.set_lazy("linalg", lambda m=self.mesh: _linalg_facts(m))
        else:
            self.facts["linalg"] = _linalg_facts(self.mesh)
        self.report = tuple(
            format_startup_report(self.facts) if debug_print_enabled()
            else format_production_startup_report(self.facts))
        say(f"  The startup mesh {old[0]}x{old[1]} was replaced by the "
            f"{int(px)}x{int(py)} mesh this driver's arguments asked for, and "
            f"the new mesh's communicator cliques were warmed before the "
            f"first physics jit.")
        return self.mesh

    def __repr__(self):                                       # pragma: no cover
        return (f"RuntimeStack(platform={self.platform!r}, "
                f"mesh={self.mesh_shape}, "
                f"proc={self.process_index}/{self.process_count})")


def _warm_blas_host_before_collectives() -> None:
    """Preload vendor BLAS host code objects (e.g. ROCm Tensile) before collectives.

    Timed separately from ``native_closure`` so BLAS code-object preloading is
    never misbilled to ELF/closure attestation.
    """
    import jax
    if jax.default_backend() == "cpu":
        return
    from lxkit import device_vendor, leg_for_vendor
    _local_devs = jax.local_devices()
    _leg = leg_for_vendor(device_vendor(_local_devs[0])) if _local_devs else None
    if _leg is not None and _leg.blas_host_warmup:
        from .vendor_kernels import start_blas_host_warmup
        start_blas_host_warmup(proc_idx=int(jax.process_index()), say=_print_rank0)


def _open_device_leg_before_collectives(*, warm_blas: bool = True) -> None:
    """Step 5e of :func:`initialize_communicator_stack`: open this process's
    device FFI leg before the first collective communicator exists.

    The leg's open maps its recorded closure by exact path
    (:func:`lxkit.native_provider.open_and_attest`).  Opened after (6), the
    collective library has already dlopened the site network plugin
    (Perlmutter: aws-ofi-nccl, ``NEEDED libcudart.so.13``, no RUNPATH) and
    the loader has satisfied that plugin from ``LD_LIBRARY_PATH``; the
    recorded copy then maps second and the closure gate refuses the process
    (measured: Fe P=16, 4 nodes, two ``libcudart`` copies on rank 0).
    Opened here, every later SONAME request binds to the recorded copy.

    A leg that cannot open is refused at (6b), by the same ``get_lib`` call,
    in the mesh-aware wording of :mod:`ffi.gate`.  What refuses here is a
    multi-node launch whose site transport would dlopen a second copy of a
    recorded library by an unversioned name (``site.toml``
    ``launch_libraries``; :func:`lxkit.native_provider.check_launch_libraries`).
    A CPU-platform process has no device leg and returns at once.
    """
    import jax
    if jax.default_backend() == "cpu":
        return
    from ffi.common import ffi_loader
    try:
        ffi_loader.get_lib(None)
    except ffi_loader.FfiLibraryNotBuilt:
        return                  # (7a) re-raises it with the gate's remedy
    # The site transport's unversioned dlopens (site.toml launch_libraries)
    # happen inside (6); a name that would map a second copy refuses here.
    from runtime.network_env import network_configuration
    decision = network_configuration() or {}
    if decision.get("launch_libraries"):
        from lxkit import native_provider
        native_provider.check_launch_libraries(
            decision["launch_libraries"], os.environ.get("LD_LIBRARY_PATH", ""),
            remedy=decision.get("launch_libraries_remedy", ""),
            unusable_cls=ffi_loader.FfiLibraryUnusable)
    # The explicit preload must precede both the first Tensile adapter and
    # RCCL execution. Short-circuit legs (e.g. CUDA) that declare no
    # ``blas_host_warmup`` without importing ``runtime.vendor_kernels``.
    if warm_blas:
        _warm_blas_host_before_collectives()


def initialize_communicator_stack(*, platform: str = "gpu",
                                  axis_names=("x", "y"),
                                  print_fn=None) -> RuntimeStack:
    """Bring up the whole runtime, in the one order that is correct.

    Call this ONCE, at the TOP of a driver module, **above the driver's own
    ``import jax``** -- exactly where ``bootstrap()`` used to sit.  It is
    importable without jax (this module imports jax only inside function
    bodies), so the env defaults it sets are in place before jax reads them.

    THE ORDER, AND WHY EACH STEP IS WHERE IT IS
    -------------------------------------------
    0. :func:`install_failfast_excepthook` -- FIRST, earlier than
       ``bootstrap()`` puts it.  Everything below can raise on one rank
       while its peers block in a collective (``jax.distributed.initialize``
       and the clique warm-up are both collective).  The hook is what turns
       that from "the job ends rc=0 with no output" into a non-zero exit,
       so installing it after the collectives would leave the riskiest part
       of startup unprotected.  Idempotent, so ``bootstrap()``'s own call
       below is a no-op.
    0a. :func:`source_closure.ensure_source_closure` -- derive every
       first-party service from package metadata, put this checkout's service
       sources before ambient installs, and refuse a checkout/runtime
       disagreement.  Standard-library-only, so it precedes JAX and physics.
    1. :func:`set_default_env` -- JAX_ENABLE_X64, JAX_PLATFORMS,
       the GPU pool policy (:func:`set_default_gpu_pool`), the
       allocator-spelling refusal,
       the glibc malloc tuning, and the first arming of the CPU-only plugin
       skip.  MUST precede the first backend init; jax reads x64 at import
       and the GPU knobs when the CUDA client is built.  x64 is also set on a
       jax that was already imported (:func:`set_x64_on_imported_jax`),
       because the variable alone covers only one of the two import orders.
    2. :func:`announce_cpu_collectives` -- after (1), because it reads the
       RESOLVED ``JAX_PLATFORMS``; before any collective, because gloo's
       reduce-scatter corrupts silently and the operator has to learn that
       before the run, not after.
    3. :func:`skip_gpu_plugin_discovery` -- idempotent re-arm; the last
       point at which the CUDA dlopen (76.9 s cold, job 7882076) can still
       be avoided.
    4. :func:`init_jax_distributed` -- the split-launch refusal, then one
       ``jax.distributed.initialize()`` per process at P > 1.
    5. :func:`fallback_to_cpu_if_no_gpu_backend` -- THIS is the first
       ``jax.devices()``, i.e. backend init.  After it the platform and the
       allocator are frozen and ``os.environ`` stops being evidence.
       Demotes to CPU only when no GPU is physically present; a cuda-init
       failure ON a GPU node is re-raised, never masked.

       (0a)-(5) are ``bootstrap()`` and are separately tested;
       this function calls it rather than re-listing its steps, so there is
       exactly one implementation of the order.
    5b. :func:`runtime.jax_support.enforce` -- the running JAX is the one this
       tree is written against, or the run REFUSES here.  Needs (5): the
       backend must exist so ``jax._src`` is fully populated and its
       signatures are readable.  Before (6) because (6) performs the first
       ``jit``, and the failure this catches is a ``TypeError`` inside that
       jit -- or its silent variant, a compile cache reporting
       ``enabled=True`` while writing zero entries.  Costs one
       ``inspect.signature`` per patched hook.
    5c. :func:`_enforce_cpu_mpi_thread_multiple` -- after the live CPU client
       has initialized MPI, query the selected MPItrampoline adapter on every
       rank and refuse a grant below ``MPI_THREAD_MULTIPLE``.  The async
       progress setting is only a request; this is the check that it worked.
       It must precede clique construction because XLA can issue collectives
       from executor threads.  Then :func:`_enforce_gpu_placement`: one GPU
       per process at P > 1, refused by name otherwise, and one GPU model in
       the job.
    5d. ``install_compile_agreement`` -- installs the cross-rank module-key
       refusal after the live coordination client and supported JAX surface
       exist, but before the mesh warmup performs the first compile.  A
       rank-divergent warmup is therefore covered rather than grandfathered.
    5e. :func:`_open_device_leg_before_collectives` -- the device FFI leg
       opens here, so its recorded dependency closure is mapped by exact
       path before (6) creates the first NCCL/RCCL communicator.  That is
       when the collective library dlopens a site network plugin, which
       binds its own NEEDED runtime (``libcudart.so.13``) by SONAME: with
       the closure already mapped it gets the recorded copy, not whatever
       ``LD_LIBRARY_PATH`` offers (a second runtime the closure gate refuses).
       Then preload the leg's native BLAS code objects synchronously, before
       any collective or GEMM can create a lazy Tensile adapter.
    6. ``ensure_jax_compile_cache`` -- needs ``jax.process_count()`` from
       (4)/(5), the coordination service from (4), and the device FFI leg from
       (5e); does not depend on the mesh.  Armed BEFORE (7) so ``nccl_warmup``
       and ``warm_mesh_cliques`` hit the persistent compile cache on every warm
       run instead of cold-compiling on every invocation.
       The exact-line PJRT stderr filter is installed immediately afterward:
       it removes only OpenXLA's upstream-deleted executable-version notice,
       while the compile cache and all compatibility checks remain live.
    7. :func:`common.collectives.prepare_mesh` -- the run's mesh, then
       ``warm_mesh_cliques`` (CPU/MPI) and ``nccl_warmup`` (GPU/NCCL).
       Collective: every rank must reach it.  Needs (4) and (5), and now rides
       the persistent compile cache armed at (6).
    7a. :func:`_enforce_required_ffi` -- each gate's :meth:`ffi.gate.Gate.enforce`
       runs against the fresh mesh AFTER ``ensure_jax_compile_cache`` so any
       startup FFI probe JIT rides the persistent compile cache instead of
       cold-compiling on every warm run, and still refuses AT STARTUP for a
       missing or unloadable FFI library (before physics or env freeze).
    7b. :mod:`runtime.vendor_kernels` -- the leg's vendor first-use policy:
       its content-keyed kernel stores (rocFFT on ROCM) before the first FFT,
       with no asynchronous BLAS work. The preload already completed at
       (5e). No-ops on a leg that declares none.
    8. The startup report -- LAST, because it reads the live client, and
       the live client does not exist until (5).
    8a. :func:`enforce_x64` on the resolved flag the report just measured.
       Here as well as at (1), because the two see different things: (1)
       sees the request, this one sees what actually happened to the flag
       -- a library ``config.update`` after step 1, or an ``update`` that
       did not take.  It costs one dict read.

    Parameters
    ----------
    platform
        ``"gpu"`` (default; JAX_PLATFORMS=``cuda,cpu``, so a GPU-less node
        demotes) or ``"cpu"`` (forced).  The ``cpu`` in ``cuda,cpu`` is
        load-bearing: ``solvers/lanczos.py`` uses ``jax.debug.callback``,
        which needs a local CPU device, so ``JAX_PLATFORMS=cuda`` alone
        breaks BSE.
    axis_names
        The mesh axis names.  Everything in-tree uses ``('x','y')``.
    print_fn
        Where the report goes; default is a rank-0-gated ``print``.

    Idempotent.  A library or harness can load more than one entry point in a
    process, so the second call must not build a second mesh -- it returns the
    first :class:`RuntimeStack`.  A second call asking for DIFFERENT
    ``axis_names`` is not a re-entry, it is a request for a second mesh, and it
    RAISES rather than silently handing back the first.
    """
    global _STACK
    if _STACK is not None:
        if tuple(axis_names) != tuple(_STACK.mesh.axis_names):
            raise RuntimeError(
                f"initialize_communicator_stack() was already called in this "
                f"process with axis_names={tuple(_STACK.mesh.axis_names)} and "
                f"is now asked for {tuple(axis_names)}.  That is a request for "
                f"a SECOND mesh, i.e. a second set of MPI/NCCL communicators "
                f"and a second copy of every shape-keyed jit cache -- not a "
                f"re-entry.  Pass the first mesh (RuntimeStack.mesh) to "
                f"common.collectives.prepare_mesh() if you need it reshaped.")
        return _STACK

    say = print_fn if print_fn is not None else _print_rank0
    import time

    # Every phase is timed.  Two of these are the campaign's largest
    # unexplained startup costs -- 43.8 s of ``jax.distributed`` init at
    # P=16, and 75.0 s to first output on a cold node (jobs 7881949 /
    # 7882055) -- and they were invisible because they happen before any
    # driver's ``timing.reset()``.  Handing the numbers back in ``facts``
    # lets a driver re-record them into its own table AFTER that reset, so
    # the stage table still sums to the wall.
    _t0 = time.perf_counter()
    # -- 0 ------------------------------------------------------------------
    install_failfast_excepthook()
    # -- 1..5 ---------------------------------------------------------------
    bootstrap(platform=platform)
    _t_dist = time.perf_counter()
    # -- 5b -----------------------------------------------------------------
    _enforce_supported_jax(say)
    _t_jax_support = time.perf_counter()
    # -- 5c -----------------------------------------------------------------
    _enforce_cpu_mpi_thread_multiple(say)
    _enforce_gpu_placement()
    # -- 5d -----------------------------------------------------------------
    from common.jax_compile_cache import install_compile_agreement
    install_compile_agreement()
    _t_placement = time.perf_counter()
    # -- 5e -----------------------------------------------------------------
    _open_device_leg_before_collectives(warm_blas=False)
    _t_closure = time.perf_counter()
    _warm_blas_host_before_collectives()
    _t_boot = time.perf_counter()
    # -- 6 ------------------------------------------------------------------
    # Arm the persistent compile cache BEFORE prepare_mesh() / nccl_warmup()
    # so the warmup JIT hits disk on warm runs instead of cold-compiling every
    # invocation (ensure_jax_compile_cache needs only Steps 4, 5, and 5e).
    cache_error = None
    try:
        from common.jax_compile_cache import (
            UnsafeCachePolicy, ensure_jax_compile_cache)
        ensure_jax_compile_cache()
    except UnsafeCachePolicy:
        # This is not a cache implementation failure we may safely demote.
        # The requested lifecycle itself can invalidate the P>1 hit/miss
        # agreement, so refuse before any physics rather than continuing with
        # an independently configured JAX cache still live underneath us.
        raise
    except Exception as exc:                                  # noqa: BLE001
        # Not fatal (the cache is an optimisation), but it must not be
        # SILENT: a run that quietly lost its compile cache looks like a
        # performance regression with no cause in the log.
        cache_error = f"{type(exc).__name__}: {exc}"
    try:
        from .pjrt_log_filter import install_pjrt_log_filter as _install_pjrt_log_filter
        _install_pjrt_log_filter()
    except Exception as exc:                                  # noqa: BLE001
        # Log hygiene is never a reason to refuse a scientific run.  State
        # the failure and leave fd 2 completely unmodified.
        say(f"  [runtime] exact PJRT notice filter unavailable "
            f"({type(exc).__name__}: {exc}); stderr is unfiltered")
    _t_cache_arm = time.perf_counter()
    # -- 7 ------------------------------------------------------------------
    from common.collectives import prepare_mesh
    mesh = prepare_mesh(axis_names=tuple(axis_names), print_fn=say)
    # Re-attest native closures immediately after prepare_mesh() / nccl_warmup()
    # so libraries dlopened by collectives (aws-ofi-nccl, librccl.so, libcudart.so)
    # are always verified before physics runs.
    from lxkit import native_provider as _np
    _np.reverify_closures()
    _t_mesh = time.perf_counter()
    # -- 7a -----------------------------------------------------------------
    # Run FFI gate enforcement AFTER ensure_jax_compile_cache() so startup
    # probe JITs ride the persistent compile cache (and before step 7b freezes
    # the process environment).
    _enforce_required_ffi(mesh, announce=debug_print_enabled())
    # -- 7b -----------------------------------------------------------------
    try:
        import jax as _jax_vk
        from lxkit import device_vendor, leg_for_vendor
        _local_vk = _jax_vk.local_devices()
        _leg_vk = leg_for_vendor(device_vendor(_local_vk[0])) if _local_vk else None
        if _leg_vk is not None and _leg_vk.runtime_kernel_stores:
            from .vendor_kernels import arm_runtime_kernel_stores
            _proc = int(_jax_vk.process_index())
            arm_runtime_kernel_stores(proc_idx=_proc, say=_print_rank0)
    except Exception as exc:                                  # noqa: BLE001
        _print_rank0(f"  [runtime] vendor first-use policy not applied "
                     f"({type(exc).__name__}: {exc}); vendor kernels build on first use")
    # The last LORRAX environment writes (OPENBLAS_NUM_THREADS when unset) happen here, and
    # then the environment freezes, before physics launches native worker threads: a later
    # setenv races native getenv (GATE env-frozen, runtime.env_guard; the rc 139 SIGSEGV).
    # Kept outside the vendor-store try/except so GATE env-frozen always runs and fails loudly.
    default_blas_threads()
    from .env_guard import freeze_process_environment
    freeze_process_environment("runtime.initialize_communicator_stack step 7b")
    _t_cache = time.perf_counter()
    # -- 8 ------------------------------------------------------------------
    facts = collect_startup_facts(mesh, cache_error=cache_error,
                                  verbose=debug_print_enabled())
    # -- 8a -----------------------------------------------------------------
    enforce_x64(facts["x64"], say=say,
                where="jax.config.read('jax_enable_x64'), read back off the "
                      "live client at step 8")
    # ``jax_import`` is CARVED OUT of ``dist_init``, not added beside it: the
    # non-``total`` rows partition ``total`` exactly so every driver epilogue
    # that re-records them (htransform, gw_jax, bse_jax) preserves
    # "rows + (untimed) == wall".  See ``_JAX_IMPORT_SECONDS``.
    _jax_import = min(_JAX_IMPORT_SECONDS[0], _t_dist - _t0)
    _t_end = time.perf_counter()
    facts["elapsed"] = {
        "jax_import": _jax_import,
        "dist_init": (_t_dist - _t0) - _jax_import,
        "jax_support": _t_jax_support - _t_dist,
        "gpu_placement": _t_placement - _t_jax_support,
        "native_closure": _t_closure - _t_placement,
        "blas_warmup": _t_boot - _t_closure,
        "compile_cache": _t_cache_arm - _t_boot,
        "nccl_warmup": _t_mesh - _t_cache_arm,
        "ffi_gates": _t_cache - _t_mesh,
        "measurement": _t_end - _t_cache,
        "total": _t_end - _t0,
    }
    # Keep the exhaustive prose as the forensic rendering, but do not put it
    # in a production quantum-chemistry output.  The compact preamble states
    # the hardware once; each driver then writes its method-specific
    # numerical-pathway table from the same ``facts`` record.
    report = (format_startup_report(facts) if debug_print_enabled()
              else format_production_startup_report(facts))
    import jax
    _STACK = RuntimeStack(
        mesh=mesh,
        platform=facts["backend"],
        device_kind=facts["device_kind"],
        n_devices=facts["n_devices"],
        n_local_devices=facts["n_local_devices"],
        process_index=facts["process_index"],
        process_count=facts["process_count"],
        facts=facts,
        report=report,
    )
    if jax.process_index() == 0:
        for line in report:
            say(line)
    return _STACK


def rank0_print(*a, **k):
    """Print one flushed production-log stream from process zero.

    Drivers pass this through their existing ``print_fn`` seams.  Exceptions
    and rank-local refusal paths continue to use stderr directly; this helper
    is only for deterministic status, progress and timing output.
    """
    if _resolve_proc_id() == 0:
        k.setdefault("flush", True)
        print(*a, **k)


#: The command-line spelling of the verbose switch.  Runtime takes it out of
#: ``sys.argv`` (:func:`read_verbose_switches`), so no driver parser declares it.
VERBOSE_FLAG = "--verbose"
#: The deck key of the verbose switch (``verbose = true`` in the deck).
VERBOSE_DECK_KEY = "verbose"

#: The switch as set by :func:`set_verbose`: ``(on, source)``.  The
#: environment alias is read on every call instead (tests set it).
_VERBOSE: list = [False, None]
#: The ``sys.argv`` :func:`read_verbose_switches` last read (a harness that
#: runs drivers in one process sets a new one per driver).
_VERBOSE_ARGV_READ: list = [None]
#: A deck line setting the switch: verbose = <word> (any case).
_VERBOSE_LINE = r"^\s*verbose\s*[=:]\s*([^\s#;]*)"


def set_verbose(on: bool = True, *, source: str = "set_verbose") -> None:
    """Turn the verbose switch on (or off) for the rest of this process.

    ``source`` says what set it (``"--verbose"``, ``"deck"``), for the header.
    The ``lorrax`` handlers read the switch on every record, so a switch set
    after the session opened takes effect from the next record on.
    """
    _VERBOSE[0], _VERBOSE[1] = bool(on), (str(source) if on else None)


def verbose_source() -> str | None:
    """What turned verbose on, or ``None`` when it is off.

    One of ``--verbose``, ``verbose = true in <deck>``,
    ``LORRAX_DEBUG_PRINT=1`` (the environment alias), or the ``source`` a
    caller handed :func:`set_verbose`.
    """
    if _VERBOSE[0]:
        return _VERBOSE[1] or "set_verbose"
    from .env_flags import env_bool
    if env_bool(DEBUG_PRINT_ENV, False, print_fn=rank0_print):
        return f"{DEBUG_PRINT_ENV}=1"
    return None


def debug_print_enabled() -> bool:
    """Whether verbose output is on: the process-wide driver debug stream.

    THE one decision, for every driver.  Verbose is on when any of these
    says so: the command-line flag ``--verbose``, the deck key
    ``verbose = true`` (both read by :func:`read_verbose_switches` at
    startup), :func:`set_verbose`, or ``LORRAX_DEBUG_PRINT=1`` (the
    environment alias, read on every call).  Verbose puts DEBUG records in
    the rank log and in the main log under the current stage
    (``common.log``).

    Print verbosity is deliberately a runtime concern, not a physics-config
    field.  Every production driver executes in its own process, so this one
    switch is one debug stream *per driver invocation*.  Forensic writers and
    diagnostics that perform extra numerical work retain separate controls;
    they are not print verbosity.
    """
    return verbose_source() is not None


#: The same decision under the name the input flag has.
verbose_enabled = debug_print_enabled


def _bool_word(text: str) -> bool | None:
    """``env_flags``' boolean words: ``True`` / ``False``, else ``None``."""
    from .env_flags import ENV_FALSE, ENV_TRUE
    word = str(text).strip().strip("'\"").lower()
    if word in ENV_TRUE:
        return True
    if word in ENV_FALSE:
        return False
    return None


def deck_verbose(path) -> bool:
    """Whether the deck at ``path`` sets ``verbose = true``.

    A plain line scan (``key = value``, ``#`` comments), so it serves every
    deck the drivers read; an unreadable deck or another value reads
    ``False`` and the driver's own parser reports the deck.
    """
    import re
    if str(path).lower().endswith(".toml"):
        import tomllib
        try:
            with open(path, "rb") as fh:
                raw = tomllib.load(fh)
            for tbl_name in ("system", "gw", "downfold", "epsmat", "bsemat", "nscf", "expert"):
                tbl = raw.get(tbl_name)
                if isinstance(tbl, dict) and "verbose" in tbl:
                    return bool(tbl["verbose"])
        except (OSError, ValueError):
            pass
        return False
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.lstrip().startswith((";", "#")):
                    continue
                match = re.match(_VERBOSE_LINE, line, re.IGNORECASE)
                if match and _bool_word(match.group(1)) is not None:
                    return bool(_bool_word(match.group(1)))
    except (OSError, ValueError):
        pass
    return False


def _deck_of(argv) -> str | None:
    """The deck ``-i`` / ``--input`` names in ``argv``, or ``None``."""
    for i, arg in enumerate(argv):
        if arg in ("-i", "--input"):
            return argv[i + 1] if i + 1 < len(argv) else None
        if arg.startswith("--input="):
            return arg.split("=", 1)[1]
        if arg.startswith("-i") and len(arg) > 2 and not arg.startswith("--"):
            return arg[2:]
    return None


def _argv_is_pytest(argv0: str) -> bool:
    """``sys.argv`` belongs to pytest, not to a driver (its ``--verbose`` is pytest's)."""
    parts = os.path.normpath(str(argv0)).split(os.sep)
    return any(part in ("pytest", "py.test", "_pytest") or part.startswith("pytest-")
               for part in parts[-2:])


def read_verbose_switches(argv=None) -> None:
    """Read ``--verbose`` and the deck's ``verbose = true`` from a driver's argv.

    ``argv`` is the argument list WITHOUT the program name, edited in place:
    ``--verbose`` is taken out, so a driver's own parser never sees it.  The
    default is ``sys.argv[1:]``, read once per command line (``sys.argv`` itself
    loses the flag); a pytest command line is not a driver's and is left
    alone.  The deck is the file ``-i`` / ``--input`` names.

    Called by every driver's startup (:func:`bootstrap`, ``cli_seam``,
    :func:`run_main_and_finalize`), before any parser and any report.
    """
    import sys
    # Renamed flags (runtime.renames.CLI_FLAGS) refuse here, with what to
    # write instead, before any driver's parser sees them.
    from .renames import refuse_old_cli_flags
    if argv is None:
        if (not sys.argv or _argv_is_pytest(sys.argv[0])
                or _VERBOSE_ARGV_READ[0] == tuple(sys.argv)):
            return
        args = sys.argv[1:]
        kept = [arg for arg in args if arg != VERBOSE_FLAG]
        refuse_old_cli_flags(kept)
        if kept != args:
            sys.argv[1:] = kept
        if VERBOSE_FLAG in args:
            set_verbose(source=VERBOSE_FLAG)
        _VERBOSE_ARGV_READ[0] = tuple(sys.argv)
    else:
        verbose = VERBOSE_FLAG in argv
        kept = [arg for arg in argv if arg != VERBOSE_FLAG]
        refuse_old_cli_flags(kept)
        if kept != list(argv) and isinstance(argv, list):
            argv[:] = kept
        if verbose:
            set_verbose(source=VERBOSE_FLAG)
    deck = _deck_of(kept)
    if deck and not _VERBOSE[0] and deck_verbose(deck):
        set_verbose(source=f"verbose = true in {os.path.basename(deck)}")


def debug_print(*a, **k):
    """Print to the one rank-zero debug stream when it is enabled."""
    if debug_print_enabled():
        rank0_print(*a, **k)


# Private compatibility spelling used inside this module.  Keep one
# implementation of rank ownership while existing internal call sites remain
# intentionally private.
_print_rank0 = rank0_print


#: Set by the first :func:`finalize_process` call (it never returns normally).
_FINALIZE_STARTED = False


def finalize_process(rc: int = 0):
    """End the process by EXPLICIT, ORDERED finalization.  Does not return.

    Why this exists (measured, not conjectured).  jax registers an atexit
    hook (``jax._src.api.clean_up``) that destroys every backend client at
    interpreter exit.  After a run that cold-compiled its whole program set
    in-process (~195 XLA:CPU compiles on the fastloop mini-deck), that
    destructor deadlocks in its thread-pool shutdown: the main thread parks
    in a futex join and ~53 ``tf_XLAEigen`` pool workers are left spinning
    on-CPU, indefinitely — 20 minutes measured before the harness timeout
    (jobs 7884928, 7884989 phases 0a/0b; thread census in the 7884989
    artifacts).  Every Python-side duty (the driver's timing table, the
    compile-cache atexit report) completes FIRST; the block is pure C++
    teardown, unreachable from here, and warm runs (0 in-process compiles)
    never hit it — 6 clean bare runs across every FFI dial combination
    (jobs 7884986/7884987).

    So this function performs each remaining teardown duty explicitly, in
    order, and then ends the process with ``os._exit`` so the interpreter
    finalization that would run the deadlocking destructor never starts:

    1. ``jax.effects_barrier()`` — drains the runtime tokens that jax's own
       ``wait_for_tokens`` atexit would have drained.
    2. ``atexit.unregister(jax._src.api.clean_up)`` — the deadlocking hook.
    3. One named process barrier — no rank may tear down the coordination
       service while a peer is still draining effects or writing its report.
    4. ``jax.distributed.shutdown()`` — the piece of ``clean_up`` that must
       still happen (P>1 coordination service; a no-op at P=1).
    5. ``atexit._run_exitfuncs()`` — every remaining registered duty runs
       NOW: the compile-cache report, the ``impl=mpi`` collectives
       ``Finalize``, h5py cleanup.  Nothing is silently skipped.
    6. One rank-0 line stating what happened, flush, ``os._exit(rc)``.

    The hard exit is not a workaround bolted on a mystery: the same
    mechanism (``os._exit`` after ``main()``) is what the fastloop's interim
    GW_WRAPPER proved green on the certified cold runs (job 7884936) while
    the bare interpreter exit hung.  Core drivers enter through
    :func:`run_main_and_finalize`, which preserves failures and calls this
    function in one place.
    """
    import atexit
    import sys

    global _FINALIZE_STARTED
    if _FINALIZE_STARTED:
        # Re-entered (an atexit duty or the ordered-exit hook reaching it
        # again): the first call owns the teardown and ends the process.
        return
    _FINALIZE_STARTED = True
    _proc_count = _STACK.process_count if _STACK is not None else _resolve_proc_count()
    if _STACK is not None or "jax" in sys.modules:
        try:
            import jax
            try:
                _proc_count = max(int(_proc_count), int(jax.process_count()))
            except Exception:                                 # noqa: BLE001
                pass
            try:
                jax.effects_barrier()
            except Exception as exc:                          # noqa: BLE001
                _print_rank0(f"  [finalize] effects_barrier failed "
                             f"({type(exc).__name__}: {exc}); continuing")
            try:
                from jax._src import api as _jax_api
                atexit.unregister(_jax_api.clean_up)
            except Exception as exc:                          # noqa: BLE001
                _print_rank0(f"  [finalize] could not unregister jax clean_up "
                             f"({type(exc).__name__}: {exc}); the hard exit "
                             f"below still prevents the interpreter-teardown "
                             f"path")
            try:
                # ``jax.distributed.shutdown`` is process-local: rank zero also
                # owns the coordination service and can remove it as soon as its
                # own client is closed.  Synchronize immediately beforehand so a
                # fast rank cannot strand a peer in report/effect completion and
                # provoke WatchTasksAsync connection-refused noise during an
                # otherwise clean production shutdown.  This is the shared
                # collective seam, not a driver-specific sleep or stderr filter.
                from common.collectives import barrier as _barrier
                _finalize_barrier_ran = _barrier("runtime.finalize")
                if _finalize_barrier_ran:
                    # From this point the coordinator cancellation is rank zero
                    # closing its own service, not a peer disappearing mid-run.
                    from .pjrt_log_filter import (
                        begin_clean_shutdown_log_filter as _begin_clean_shutdown_log_filter,
                    )
                    _begin_clean_shutdown_log_filter()
            except Exception as exc:                          # noqa: BLE001
                _print_rank0(f"  [finalize] process barrier failed "
                             f"({type(exc).__name__}: {exc}); continuing")
            try:
                jax.distributed.shutdown()
            except Exception as exc:                          # noqa: BLE001
                _print_rank0(f"  [finalize] jax.distributed.shutdown failed "
                             f"({type(exc).__name__}: {exc}); continuing")
        except Exception:                                     # jax never imported
            pass
    # Keep stderr filtered while earlier-registered cache/library hooks run.
    # The explicit stop below drains and closes it after every exit hook.
    from .pjrt_log_filter import stop_pjrt_log_filter as _stop_pjrt_log_filter
    atexit.unregister(_stop_pjrt_log_filter)
    try:
        atexit._run_exitfuncs()
    except Exception as exc:                              # noqa: BLE001
        _print_rank0(f"  [finalize] an atexit hook failed "
                     f"({type(exc).__name__}: {exc}); continuing")

    profiler = _active_profiler()
    if profiler is not None and _proc_count <= 1:
        _sync_gpu_for_profiler_exit()
        sys.stderr.flush()
        # Keep fd 2 restored (open) so the profiler's C++ .fini_array teardown
        # can flush its SQLite / CSV / pftrace output and diagnostics cleanly.
        pjrt_notices = _stop_pjrt_log_filter(restore=True)
        if pjrt_notices:
            debug_print(
                f"[runtime] filtered {pjrt_notices} exact known-benign JAX "
                "runtime notice line(s) on rank 0; "
                "all other stderr was forwarded unchanged.")
        debug_print(
            f"[runtime] profiler ({profiler}) active at P=1: GPU synced via "
            "RTLD_NOLOAD, stderr restored, ending via libc exit() so C++ "
            ".fini_array flushes profiler traces without Py_FinalizeEx teardown.")
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            import ctypes
            libc_exit = ctypes.CDLL(None).exit
            libc_exit.argtypes = [ctypes.c_int]
            libc_exit.restype = None
            libc_exit(int(rc))
        except (OSError, AttributeError):
            pass
        sys.exit(int(rc))

    if profiler is not None and _proc_count > 1:
        from .env_flags import env_bool
        if env_bool("LORRAX_PROFILER_LIBC_EXIT", False):
            _sync_gpu_for_profiler_exit()
            sys.stderr.flush()
            pjrt_notices = _stop_pjrt_log_filter(restore=True)
            if pjrt_notices:
                debug_print(
                    f"[runtime] filtered {pjrt_notices} exact known-benign JAX "
                    "runtime notice line(s) on rank 0; "
                    "all other stderr was forwarded unchanged.")
            debug_print(
                f"[runtime] profiler ({profiler}) active at P={_proc_count} with "
                "LORRAX_PROFILER_LIBC_EXIT=1: ending via libc exit() so C++ "
                ".fini_array runs without Py_FinalizeEx.")
            sys.stdout.flush()
            sys.stderr.flush()
            try:
                import ctypes
                libc_exit = ctypes.CDLL(None).exit
                libc_exit.argtypes = [ctypes.c_int]
                libc_exit.restype = None
                libc_exit(int(rc))
            except (OSError, AttributeError):
                pass
            os._exit(int(rc))

    sys.stderr.flush()
    pjrt_notices = _stop_pjrt_log_filter(restore=False)
    if pjrt_notices:
        debug_print(
            f"[runtime] filtered {pjrt_notices} exact known-benign JAX "
            "runtime notice line(s) on rank 0; "
            "all other stderr was forwarded unchanged.")
    debug_print(
        "[runtime] process finalized explicitly (effects barrier, "
        "distributed shutdown, atexit hooks) and ending with os._exit: the "
        "interpreter-teardown destruction of the XLA:CPU client is skipped "
        "deliberately — it deadlocks in pool shutdown after cold-compile "
        "storms (jobs 7884928/7884989).")
    sys.stdout.flush()
    os._exit(int(rc))


def run_main_and_finalize(main, argv=None) -> None:
    """Run one CLI boundary and always enter :func:`finalize_process`.

    Core drivers initialize JAX distributed state at module startup.  A bare
    ``SystemExit(main())`` therefore is not a harmless Python convention: it
    bypasses the measured, ordered MPI/JAX/FFI shutdown above.  Keeping the
    return-code and exception normalization here prevents each driver from
    growing a subtly different teardown wrapper.

    ``argv`` is optional so both ``main()`` and ``main(argv)`` entry points
    use the same boundary.  ``SystemExit`` raised by argparse or a nested
    driver retains its integer status; a message-valued exit is printed and
    becomes status 1.  Unexpected exceptions retain their traceback.  At P>1
    an installed fail-fast hook owns unexpected exceptions and nonzero
    ``SystemExit``: it exits immediately without collective teardown, because
    peers may already be blocked in work this rank will never join.  Ordered
    finalization is reserved for normal returns, zero-valued ``SystemExit``,
    and P=1 failures.  This function normally does not return because either
    path ends with ``os._exit``.
    """
    import operator
    import sys
    import traceback

    read_verbose_switches(argv)
    try:
        rc = main() if argv is None else main(argv)
    except SystemExit as exc:
        message_exit = False
        if exc.code is None:
            rc = 0
        else:
            try:
                rc = operator.index(exc.code)
            except TypeError:
                message_exit = True
                rc = 1
        if (rc != 0 and _resolve_proc_count() > 1
                and getattr(sys, "_lorrax_failfast_installed", False)):
            # Driver validation commonly raises SystemExit(message).  Such a
            # failure can be rank-local (filesystem, parse, or input state),
            # so a nonzero exit has the same no-collective-teardown contract
            # as an unexpected exception.
            sys.excepthook(type(exc), exc, exc.__traceback__)
            os._exit(1)
        if message_exit:
            print(exc.code, file=sys.stderr, flush=True)
    except BaseException:                                  # CLI boundary
        exc_info = sys.exc_info()
        if (_resolve_proc_count() > 1
                and getattr(sys, "_lorrax_failfast_installed", False)):
            # Do not translate this into an rc and enter finalize_process():
            # its effects barrier / distributed shutdown are collective and
            # can hang when only one rank failed.  The installed hook prints
            # the rank-tagged traceback, flushes both streams and os._exit(1).
            sys.excepthook(*exc_info)
            # The LORRAX hook does not return.  Keep the safety property if a
            # test or embedding application replaced it after installation.
            os._exit(1)
        traceback.print_exception(*exc_info)
        rc = 1
    if _STACK is not None or "jax" in sys.modules:
        try:
            from common.jax_compile_cache import compile_receipt
            spec = getattr(sys.modules.get("__main__"), "__spec__", None)
            prog = spec.name if spec is not None else main.__module__
            if prog in ("cli", "cli.__main__"):
                from .renames import main_program
                prog = main_program() or prog
            def _emit_receipt(msg: str) -> None:
                text = f"  [compile-cache] {msg}"
                if "WARNING" in msg:
                    print(text, file=sys.stderr, flush=True)
                    runtime_diag_emit(text)
                else:
                    runtime_diag_emit(text)

            compile_receipt(f"stage {prog}", emit=_emit_receipt)
        except Exception:                                      # noqa: BLE001
            pass
    if rc is None:
        rc = 0
    else:
        try:
            rc = operator.index(rc)
        except TypeError:
            print(f"[runtime] driver returned non-integer status {rc!r}; "
                  "exiting with status 1.", file=sys.stderr, flush=True)
            rc = 1
    finalize_process(rc)


# ---------------------------------------------------------------------------
#  The startup report:  collect (needs jax)  ->  format (pure)
# ---------------------------------------------------------------------------
#
# SPLIT IN TWO ON PURPOSE.  :func:`collect_startup_facts` needs a live
# backend and a mesh; :func:`format_startup_report` is a pure function of a
# dict and imports nothing, so the WORDING -- which is the product the owner
# reads -- is testable on a login node, with hand-built facts, including the
# fact shapes that only occur on hardware nobody can allocate on demand
# (``platform`` allocator, gloo transport, a failed FFI probe).
#
# THE RULE THE FORMATTER ENFORCES.  Every sentence ends in a period, and
# every choice where more than one outcome was possible is stated even when
# it resolved to the boring one.  "LORRAX_BANDS_GEMM_FFI is off" is not noise: the
# absence of that line is indistinguishable from the flag being on, and the
# whole point of the block is that a performance question can be answered
# from the log without re-running anything.


def _cpu_list(text: str) -> set[int]:
    """``0-3,8`` -> ``{0, 1, 2, 3, 8}`` (the kernel's cpulist format)."""
    out: set[int] = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            out.update(range(int(lo), int(hi or lo) + 1))
    return out


def _physical_cores_in_affinity() -> int | None:
    """Physical cores in this process's affinity mask: one per sibling set
    (``/sys/devices/system/cpu/cpuN/topology/thread_siblings_list``) that
    meets the mask.  None when the mask or the topology cannot be read."""
    try:
        mask = os.sched_getaffinity(0)
        cores = set()
        for cpu in mask:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as fh:
                cores.add(min(_cpu_list(fh.read()) & mask or {cpu}))
        return max(1, len(cores))
    except Exception:                                         # noqa: BLE001
        return None


def default_blas_threads() -> str | None:
    """Give numpy's OpenBLAS a sane thread count when none was exported.

    Unset, OpenBLAS starts one thread per schedulable CPU of the affinity
    mask, i.e. one per HYPERTHREAD: on a Perlmutter GPU node a rank owns 16
    cores / 32 hyperthreads and ran 32 spinning BLAS threads, and the
    planner's GEMM-bound box-rule solver was 1.5-1.7x slower per window than
    with 16 (Na +-15 eV, arms 19 vs 20, 2026-09-02).  This sets the count to
    the PHYSICAL cores of the mask, both in the environment (for libraries
    loaded later) and through the already-loaded OpenBLAS (numpy's bundled
    ``libscipy_openblas64_``, via its ``set_num_threads`` symbol).  An
    explicit ``OPENBLAS_NUM_THREADS`` or ``OMP_NUM_THREADS`` wins and is left
    alone.  Returns a short description for the startup report, or None.

    Tempting, and why not: "all available threads" -- that is what unset
    means, and it is the slow case; or setting OMP_NUM_THREADS here too --
    OpenMP runtimes already initialised in the FFI handlers do not re-read
    it, and the handlers have their own caps (LORRAX_MKLBLAS_THREADS, and
    the ScaLAPACK handlers' fixed cap of 4).
    """
    if _BLAS_AUTO:
        return _BLAS_AUTO[0]
    if os.environ.get("OPENBLAS_NUM_THREADS"):
        return None
    rank_threads = os.environ.get("LORRAX_RANK_THREADS", "")
    omp_from_runtime = (
        rank_threads.startswith("runtime:")
        and "exported by the caller" not in rank_threads
    )
    if os.environ.get("OMP_NUM_THREADS") and not omp_from_runtime:
        return None
    cores = _physical_cores_in_affinity()
    if cores is None:
        return None
    os.environ["OPENBLAS_NUM_THREADS"] = str(cores)
    applied = "env only"
    try:
        from .blas_env import set_openblas_threads
        updated = set_openblas_threads(cores)
        if updated:
            applied = f"applied to {', '.join(updated)}"
    except Exception:                                         # noqa: BLE001
        pass
    if applied == "env only":
        try:
            import ctypes
            import glob
            import numpy
            base = os.path.dirname(numpy.__file__)
            libs = glob.glob(os.path.join(base, "..", "numpy.libs", "*openblas*"))
            for path in libs:
                lib = ctypes.CDLL(path)
                for name in ("scipy_openblas_set_num_threads64_",
                             "openblas_set_num_threads64_", "openblas_set_num_threads"):
                    if hasattr(lib, name):
                        getattr(lib, name)(ctypes.c_int(cores))
                        applied = f"applied to {os.path.basename(path)}"
                        break
                else:
                    continue
                break
        except Exception:                                     # noqa: BLE001
            pass
    _BLAS_AUTO.append(f"{cores} (auto: physical cores of the affinity mask; {applied})")
    return _BLAS_AUTO[0]


#: :func:`default_blas_threads`' description, kept from its one effective call: step 7b runs it
#: before the environment freezes (runtime.env_guard), and step 8's startup facts report it.
_BLAS_AUTO: list = []


def install_verification_stamp(device_kind: str):
    """Where a passing install self-check (``scripts/perf_check.py``, run by the
    installer's ``lorrax-postinstall``) records that THIS install runs at speed on
    THIS GPU model: ``<user cache>/perfcheck/verified_<install>_<model>.json``.

    ``<install>`` is 16 hex of SHA-256 over the source root's real path and the
    native closure identity (``common.jax_compile_cache.native_cache_tag``), so a
    rebuilt FFI, another checkout or another install is unverified until checked;
    ``<model>`` is the device kind with every non-alphanumeric run as ``-``.  The
    self-check writes the file; the runtime only tests that it exists
    (:func:`_install_verification_facts`)."""
    import hashlib
    import re
    from pathlib import Path
    from lxkit import user_cache_dir
    try:
        from common.jax_compile_cache import native_cache_tag
        tag = native_cache_tag()
    except Exception:                                         # noqa: BLE001
        tag = "noffi"
    # The path as imported, not its realpath: a runtime image restored through a
    # symlink (scripts/runtime_image.sh, node-local room elsewhere) is the same install.
    root = str(Path(__file__).absolute().parents[2])
    install = hashlib.sha256(f"{root}|{tag}".encode()).hexdigest()[:16]
    model = re.sub(r"[^A-Za-z0-9]+", "-", str(device_kind)).strip("-") or "unknown"
    return user_cache_dir("perfcheck") / f"verified_{install}_{model}.json"


def shared_install_verification_stamp(device_kind: str):
    """Read-only shared verification stamp under ``$LORRAX_PREFIX/share/lorrax/perfcheck/``,
    or ``None`` when ``LORRAX_PREFIX`` is unset."""
    prefix = os.environ.get("LORRAX_PREFIX", "").strip()
    if not prefix:
        return None
    from pathlib import Path
    stamp = install_verification_stamp(device_kind)
    return Path(prefix) / "share" / "lorrax" / "perfcheck" / stamp.name


def _install_verification_facts(backend: str, device_kind: str) -> dict:
    """``{"applicable", "verified", "stamp"}`` for the startup block: GPU runs only."""
    if str(backend).lower() not in ("gpu", "cuda", "rocm"):
        return {"applicable": False}
    try:
        stamp = install_verification_stamp(device_kind)
        if stamp.is_file():
            return {"applicable": True, "verified": True, "stamp": str(stamp)}
        shared = shared_install_verification_stamp(device_kind)
        if shared is not None and shared.is_file():
            return {"applicable": True, "verified": True, "stamp": str(shared)}
        return {"applicable": True, "verified": False, "stamp": str(stamp)}
    except Exception as exc:                                  # noqa: BLE001
        return {"applicable": True, "verified": False, "stamp": None,
                "error": f"{type(exc).__name__}: {exc}"}


def _thread_env() -> dict:
    """Thread-count environment + the affinity XLA:CPU actually gets.

    ``sched_getaffinity`` rather than ``cpu_count``: production launches
    under ``taskset -c <lo>-<hi>`` (one 28-core slice per rank on Frontera),
    so ``os.cpu_count()`` reports the whole 56-core node on every rank and
    would make a correctly-pinned run look like a 2x oversubscription.
    """
    try:
        affinity = len(os.sched_getaffinity(0))
    except Exception:                                         # noqa: BLE001
        affinity = None
    return {
        "affinity": affinity,
        "physical_cores": _physical_cores_in_affinity(),
        "rank_threads": os.environ.get("LORRAX_RANK_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "LORRAX_MKLBLAS_THREADS": os.environ.get("LORRAX_MKLBLAS_THREADS"),
    }


def _enforce_supported_jax(say) -> None:
    """Startup enforcement of the declared JAX window — step 5b.

    Refuses when ``jax.version.__version_info__`` is outside
    ``runtime.jax_support``'s window, or when any ``jax._src`` private that
    ``common/jax_compile_cache.py`` patches has a shape this tree is not
    written against.  Both are startup facts; neither can change mid-run.

    WHY IT IS HERE AT ALL, given that it was deliberately left unwired for a
    day.  ``jax_compile_cache`` used to carry five compatibility shims that
    absorbed exactly these conditions, and while they existed a refusal keyed
    on them would have stopped runs that worked.  Four of the five went with
    jax 0.5.3 support on 2026-08-06.  Unabsorbed, the conditions surface as a
    ``TypeError`` on the first ``jit`` — or, in the variant that cost the most
    time to find, as no surface at all: ``ensure_jax_compile_cache`` printing
    ``enabled=True`` over a cache that wrote zero entries for months.

    Raising here is intended, not startup fragility, and for the same reason
    :func:`_enforce_required_ffi` raises one step later: the fail-fast
    excepthook is already installed (step 0), so a refusal on any rank exits
    the job non-zero with the message at the top of the log.

    There is no unsupported-version escape hatch.  JAX and JAXLIB must both
    lie in the leg's ``runtime.jax_support.SUPPORTED_WINDOWS`` row (the 0.12
    series; on ROCm also 0.9.1) for every driver invocation.
    """
    from .jax_support import enforce as _enforce_jax_support
    _enforce_jax_support(announce=say)


def _enforce_cpu_mpi_thread_multiple(say) -> None:
    """Refuse a live multi-process CPU/MPI grant below thread-multiple.

    ``MPICH_ASYNC_PROGRESS=1`` is a launch request, not evidence about the
    thread level the MPI implementation actually granted.  JAX initializes
    MPI while constructing the CPU client in :func:`bootstrap`; only after
    that point may ``MPIABI_Query_thread`` be called.  Query the same pinned
    adapter XLA selected, on every rank, before any communicator clique or
    native FFI family can start collective work.

    GPU jobs, P=1 CPU jobs, and non-MPI CPU jobs are outside this check.  The
    latter is already refused earlier by :func:`announce_cpu_collectives` at
    P>1; retaining the guard here keeps this function narrow.
    """
    import jax

    if jax.default_backend() != "cpu" or int(jax.process_count()) <= 1:
        return
    if os.environ.get("JAX_CPU_COLLECTIVES_IMPLEMENTATION", "").strip().lower() != "mpi":
        return

    wrapper = os.environ.get("MPITRAMPOLINE_LIB", "").strip()
    if not wrapper or not os.path.isabs(wrapper) or not os.path.isfile(wrapper):
        raise RuntimeError(
            "multi-process CPU/MPI startup cannot query its live thread "
            f"grant: MPITRAMPOLINE_LIB={wrapper!r} is not an absolute file")

    import ctypes

    try:
        adapter = ctypes.CDLL(wrapper, mode=ctypes.RTLD_LOCAL)
        query = adapter.MPIABI_Query_thread
        query.argtypes = [ctypes.POINTER(ctypes.c_int)]
        query.restype = ctypes.c_int
        provided = ctypes.c_int(-1)
        status = int(query(ctypes.byref(provided)))
    except Exception as exc:                                  # noqa: BLE001
        raise RuntimeError(
            "multi-process CPU/MPI startup could not call "
            f"MPIABI_Query_thread through {wrapper}: "
            f"{type(exc).__name__}: {exc}") from exc
    if status != 0:
        raise RuntimeError(
            "multi-process CPU/MPI startup: MPIABI_Query_thread returned "
            f"status {status} through {wrapper}")
    if provided.value < 3:  # MPI_THREAD_MULTIPLE
        raise RuntimeError(
            "multi-process CPU/MPI startup requires MPI_THREAD_MULTIPLE (3) "
            "before XLA clique construction, but the live MPI grant is "
            f"{provided.value}; on Perlmutter source cpu_mpi_env.sh and keep "
            "its public MPICH_ASYNC_PROGRESS=1 setting")
    say(f"[runtime] live CPU/MPI thread grant: MPI_THREAD_MULTIPLE "
        f"({provided.value}), queried through {wrapper}.")


def _local_node_rank() -> int:
    """Process-local rank on this compute node (0 when unknown or single-rank)."""
    for var in (
        "SLURM_LOCALID",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "PMI_LOCAL_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "PALS_LOCAL_RANKID",
    ):
        raw = os.environ.get(var)
        if raw is not None and raw.strip():
            try:
                return int(raw.strip())
            except ValueError:
                pass
    return 0


def _stage_nvrtc_headers_node_local(mesh, *, timeout_s: float = 15.0) -> str:
    """Stage cuFFTDx/NVRTC headers node-locally in the background (strictly non-blocking).

    Both warm and cold caches launch ``stage_nvrtc_headers()`` asynchronously on
    local rank 0 of every node with ZERO sleep, ZERO blocking wait, and ZERO
    global barrier.  On a cold NVRTC compile miss, ``rtc_build.cc::await_header_stage``
    waits only when an actual kernel compile needs the staged tree.
    """
    import sys
    from ffi.fft import (
        kconv_backend,
        stage_nvrtc_headers,
    )

    if kconv_backend(mesh) != "mathdx":
        return ""
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    main_name = spec.name if spec is not None else ""
    if main_name in ("cli", "cli.__main__"):
        from .renames import main_program
        main_name = main_program() or main_name
    if main_name and not main_name.startswith(("gw.", "bse.", "bandstructure.")):
        return ""
    if _local_node_rank() != 0:
        return ""

    # Fire-and-forget background staging on local rank 0 of EVERY node with zero
    # sleep, zero barrier, and zero redundant CFS stamp scan on any rank.
    return stage_nvrtc_headers()


#: Canonical ``(module_name, hook_name)`` stage-cache clear hooks invoked by
#: :func:`release_stage_caches`.  Resolved via ``sys.modules`` only so
#: ``runtime`` (L3) never eagerly imports physics or driver modules.
_STAGE_CACHE_HOOK_SPECS: tuple[tuple[str, str], ...] = (
    ("symmetry_maps.unfold_load", "clear_device_load_cache"),
    ("common.wfn_transforms", "clear_gindex_dev_cache"),
    ("gw.mpa.sector_sigma", "clear_sector_w_tables"),
    ("gw.photon_sigma", "clear_photon_class_tables"),
    ("gw.sigma_x_bispinor", "clear_sigma_x_bispinor_caches"),
    ("bandstructure.fh_interp", "clear_node_tables"),
    ("gw.mpa.sigma_tangential", "clear_w_loads"),
    ("centroid.refine_face", "clear_refine_face_caches"),
    ("common.jax_compile_cache", "clear_compile_ahead_once"),
    ("common.device_index", "clear_device_index_cache"),
    ("bse.bse_densify", "clear_lr_convert_cache"),
    ("psp.dft_operators", "clear_dense_matrix_k_sharded_cache"),
)

_REGISTERED_STAGE_CACHE_HOOKS: dict[str, object] = {}


def register_stage_cache_hook(name: str, hook) -> None:
    """Register a ``clear_*`` callable to be invoked by :func:`release_stage_caches`."""
    if not callable(hook):
        raise TypeError(f"register_stage_cache_hook: hook for {name!r} must be callable")
    _REGISTERED_STAGE_CACHE_HOOKS[str(name)] = hook


def release_stage_caches() -> tuple[str, ...]:
    """Release all loaded module-level device-array stage caches cleanly.

    Uses ``sys.modules`` lookups for canonical module hooks (never eagerly
    importing unloaded drivers/services) plus any explicitly registered hooks.
    Returns the tuple of hook names that were invoked.
    """
    import sys

    invoked: list[str] = []
    seen_fns: set[int] = set()

    for mod_name, attr_name in _STAGE_CACHE_HOOK_SPECS:
        mod = sys.modules.get(mod_name) or sys.modules.get(f"src.{mod_name}")
        if mod is None:
            continue
        fn = getattr(mod, attr_name, None)
        if not callable(fn) or id(fn) in seen_fns:
            continue
        seen_fns.add(id(fn))
        try:
            fn()
            invoked.append(f"{mod_name}.{attr_name}")
        except ImportError:
            continue

    for name, fn in list(_REGISTERED_STAGE_CACHE_HOOKS.items()):
        if not callable(fn) or id(fn) in seen_fns:
            continue
        seen_fns.add(id(fn))
        try:
            fn()
            invoked.append(name)
        except ImportError:
            continue

    return tuple(invoked)


def _enforce_required_ffi(mesh, *, announce: bool = True) -> None:
    """Startup enforcement of the FFI routes this platform selects — step 6b
    of :func:`initialize_communicator_stack`.

    Runs each capability gate's :meth:`ffi.gate.Gate.enforce` against the
    run's mesh: a missing or unloadable FFI library REFUSES here, at
    startup, quoting ``probe_target``'s three-way reason (which names the
    ``.so`` and the LD_LIBRARY_PATH/build fix), instead of surfacing at the
    first kernel factory mid-run; an explicit ``LORRAX_BANDS_GEMM_FFI=0``
    announces its XLA fallback.  Out-of-scope platforms are skipped per each gate's
    declared policy (the platform's native lowering IS the required path
    there, e.g. cuBLAS dot on CUDA for the GEMM dial).

    Raising here is the intended behaviour, not a startup fragility: the
    fail-fast excepthook is already installed (step 0), so a refusal on
    any rank exits the job non-zero with the message at the top of the
    log.  An import failure of the gate modules themselves is a broken
    build and propagates for the same reason.
    """
    from ffi.fft import require_fourier_plan, require_kconv
    from ffi.gemm import GATE as _GEMM_GATE

    _GEMM_GATE.enforce(mesh, announce=announce)
    # Stage cuFFTDx/NVRTC headers once per node (local rank 0 only) BEFORE
    # require_kconv or prewarm runs any NVRTC compile so peer ranks read /tmp
    # instead of opening thousands of headers concurrently over CFS/DVS.
    _stage_nvrtc_headers_node_local(mesh)
    # The k-convolution router has no dial: it resolves by device vendor.  On
    # CUDA a missing nvidia-mathdx wheel or family target refuses here, while
    # cold-cache NVRTC probe compilation is deferred to the first actual kconv
    # plan build so startup never blocks on header staging or NVRTC compiles.
    require_kconv(mesh, announce=announce, defer_probe=True)
    # LocalFourierPlan's CUDA leg is one custom call in the same library.
    require_fourier_plan(mesh, announce=announce)


def _ffi_dial_facts() -> list:
    """(env, mode, enabled, detail) for every FFI capability dial.

    Read through the services' own ``Gate`` objects, never by re-parsing the
    variables here: the gate owns the strict grammar (``=Y`` is a grammar
    error, not a silent no-op), so asking it HERE both reports the answer
    and pins the answer every later consumer will key its kernel cache on.
    The vocabulary is two-valued -- ``on``/``off`` answer from the env
    alone, no probe --
    and the hard availability check is :func:`_enforce_required_ffi`
    (step 6b), which has already run by the time this collector reports.
    """
    out = []
    try:
        from ffi.gemm import GATE as _GEMM_GATE
    except Exception as exc:                                  # noqa: BLE001
        return [{"env": "<ffi dials>", "mode": None, "enabled": None,
                 "detail": f"the FFI gate modules could not be imported "
                           f"({type(exc).__name__}: {exc})"}]
    for gate, what in ((_GEMM_GATE, "the contract_bands right-GEMM "
                                    "contraction"),):
        try:
            mode = gate.mode()
            enabled = gate.enabled()
            detail = what
        except Exception as exc:                              # noqa: BLE001
            mode, enabled = None, None
            detail = f"{what} (gate raised {type(exc).__name__}: {exc})"
        out.append({"env": gate.env, "mode": mode, "enabled": enabled,
                    "default": gate.default, "target": gate.target,
                    "platforms": tuple(gate.platforms), "detail": detail,
                    "off_label": gate.off_label,
                    "off_policy": gate.off_policy,
                    # Captured HERE, not re-read in the formatter: the
                    # formatter is pure, and a report that re-read os.environ
                    # could print a value the gate never saw.
                    "raw": os.environ.get(gate.env)})
    return out


def _linalg_facts(mesh) -> dict:
    """Which distributed dense-linalg backends this mesh can actually serve.

    ``distrib_la.list_backends`` runs the same guards the real call
    will run (platform, compiled capability, one-process-per-device, mesh
    geometry), so "available" here is a promise, not a guess.  It never
    prints and never raises for an availability reason.

    Cost: at most ONE dlopen of the platform FFI library, shared with every
    other probe in the process; the linalg targets are then symbol lookups.
    Which backend a given op *takes* is an input-file key
    (``eigh_backend`` / ``distributed_cholesky``), resolved later against the
    parsed config, so this reports CAPABILITY -- what the machine can do --
    and the config echo reports the choice.
    """
    try:
        from distrib_la import list_backends as _list_backends
    except Exception as exc:                                  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    out = {}
    for op in ("eigh", "cholesky", "solve_lu"):
        try:
            status = _list_backends(op, mesh)
            out[op] = sorted(b for b, s in status.items()
                             if s.startswith("available"))
        except Exception as exc:                              # noqa: BLE001
            out[op] = None
            out.setdefault("errors", {})[op] = f"{type(exc).__name__}: {exc}"
    return out


def _ffi_library_facts(platform_key: str) -> dict:
    """Which ``.so`` the FFI layer resolved, and whether it loaded."""
    try:
        from ffi.common import ffi_loader
    except Exception as exc:                                  # noqa: BLE001
        return {"platform": platform_key, "path": None, "loaded": False,
                "reason": f"{type(exc).__name__}: {exc}"}
    try:
        ffi_loader.get_lib(platform_key)
        return {"platform": platform_key,
                "path": ffi_loader._loaded_path(platform_key),
                # The BYTES that were dlopened, not the path a shell echoed.
                # See ffi_loader.library_provenance for why a path alone has
                # proved insufficient.
                "provenance": ffi_loader.library_provenance(platform_key),
                "loaded": True, "reason": "",
                "env_var": ffi_loader._PLATFORMS[platform_key]["env"],
                "env_value": os.environ.get(
                    ffi_loader._PLATFORMS[platform_key]["env"])}
    except Exception as exc:                                  # noqa: BLE001
        return {"platform": platform_key, "path": None, "loaded": False,
                "reason": f"{type(exc).__name__}: "
                          f"{str(exc).splitlines()[0][:200]}",
                "env_var": "LORRAX_FFI_SO/LORRAX_FFI_HOST_SO",
                "env_value": None}


class _StartupFacts(dict):
    """Startup facts dict with on-demand resolvers for verbose-only probes.

    Production startup (:func:`format_production_startup_report`) never reads
    ``facts["linalg"]`` (importing ``distrib_la`` and probing backends costs
    ~5 s on shared filesystems).  Verbose mode (:func:`format_startup_report`)
    and any direct ``facts["linalg"]`` / ``facts.get("linalg")`` caller
    materializes it transparently on first read, while ``dict(facts)`` copies
    eager fields without paying the deferred import.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lazy: dict = {}

    def set_lazy(self, key: str, resolver) -> None:
        super().pop(key, None)
        self._lazy[key] = resolver

    def _materialize(self, key: str):
        val = self._lazy.pop(key)()
        super().__setitem__(key, val)
        return val

    def __getitem__(self, key):
        if key in self._lazy:
            return self._materialize(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self._lazy:
            return self._materialize(key)
        return super().get(key, default)

    def __contains__(self, key):
        return key in self._lazy or super().__contains__(key)

    def __setitem__(self, key, value):
        self._lazy.pop(key, None)
        super().__setitem__(key, value)


def _collect_blas_tune() -> dict:
    try:
        from .blas_env import census as _blas_census
        _blas_census()          # every copy mapped by now, scipy's included
    except Exception as exc:                                  # noqa: BLE001
        _BLAS_TUNE["libs"] = [{"error": f"{type(exc).__name__}: {exc}"}]
    return dict(_BLAS_TUNE)


def collect_startup_facts(mesh, *, cache_error: str | None = None,
                          verbose: bool = False) -> dict:
    """Everything the startup report states, read from the live process.

    When ``verbose=False`` (production), expensive verbose-only probes
    (``outside_pool_bytes`` + process all-gather, ``/proc/self/maps`` BLAS
    census, ``_ffi_dial_facts``) are skipped or registered lazily so startup
    pays no collective or procfs cost that the production preamble discards.
    """
    import jax
    import jaxlib

    f: dict = _StartupFacts()
    f["demotions"] = list(_DEMOTIONS)
    f["distributed_form"] = (_DISTRIBUTED_FORM[-1] if _DISTRIBUTED_FORM else
                             "jax.distributed was already initialised earlier "
                             "in this process")
    f["jax_platforms_env"] = os.environ.get("JAX_PLATFORMS")
    # Read the RESOLVED flag, not the env var: a driver may call
    # ``jax.config.update("jax_enable_x64", True)`` after import, and x64
    # silently off is how complex128 degrades to complex64 everywhere.
    try:
        f["x64"] = bool(jax.config.read("jax_enable_x64"))
    except Exception:                                         # noqa: BLE001
        f["x64"] = bool(getattr(jax.config, "jax_enable_x64", False))
    # Read the RESOLVED value for the same reason x64 is read resolved: an
    # unpinned f32/c64 dot runs at TensorFloat32 on XLA:GPU and loses three
    # orders of magnitude with nothing on screen (see pin_matmul_precision).
    # ATTRIBUTE, NOT ``config.read``: this flag has a contextmanager, and
    # ``read`` refuses those by name ("For flags with a corresponding
    # contextmanager, read their value via e.g. config.<name>") -- measured
    # on jax 0.5.3.dev20260822 in the deployed image.  ``read`` would
    # therefore have thrown on every call and this field would have been
    # silently unmeasurable.
    f["matmul_precision"] = read_matmul_precision()
    f["xla_gpu_autotune"] = dict(_XLA_GPU_AUTOTUNE)
    f["jax_version"] = getattr(jax, "__version__", "unknown")
    f["jaxlib_version"] = getattr(jaxlib, "__version__", "unknown")

    f["backend"] = jax.default_backend()
    from lxkit import mesh_ffi_platform
    # The FFI leg key from the device vendor ("CUDA", "ROCM", "cpu", or an
    # unmapped vendor such as "tpu", which has no LORRAX leg).
    f["ffi_platform"] = mesh_ffi_platform(mesh)
    f["process_index"] = int(jax.process_index())
    f["process_count"] = int(jax.process_count())
    devices = jax.devices()
    local = jax.local_devices()
    f["n_devices"] = len(devices)
    f["n_local_devices"] = len(local)
    f["device_kind"] = local[0].device_kind if local else "unknown"

    f["mesh_shape"] = tuple(int(n) for n in mesh.devices.shape)
    f["mesh_axes"] = tuple(mesh.axis_names)

    # -- CPU collectives transport -----------------------------------------
    impl = (os.environ.get("JAX_CPU_COLLECTIVES_IMPLEMENTATION", "")
            .strip().lower() or None)
    f["collectives"] = {
        "applicable": (f["process_count"] > 1 and f["backend"] == "cpu"),
        "impl": impl or "gloo",
        "impl_was_set": impl is not None,
        "wrapper": os.environ.get("MPITRAMPOLINE_LIB") or None,
        "finalize_fix": os.environ.get("LORRAX_MPI_FINALIZE_FIX") or None,
        "force_thread_main": os.environ.get(
            "LORRAX_MPI_FORCE_THREAD_MAIN") or None,
        "pmi_preloaded": any(
            os.path.basename(entry) == "libpmi.so.0"
            for entry in os.environ.get("LD_PRELOAD", "")
            .replace(":", " ").split()),
        "mpich_async_progress": os.environ.get(
            "MPICH_ASYNC_PROGRESS") or None,
    }

    # -- allocator: the CLIENT, corroborated against the environment -------
    #
    # LAYERING NOTE (numbered request R9, LANDED 2026-07-31): the two
    # corroboration helpers used to live in ``gw.gw_config``, and this import
    # was lazy and exception-guarded because ``runtime`` must not grow a
    # dependency on ``gw``.  They are now ``runtime.xla_memory``, a sibling
    # module, so the direction is right; the guard stays because a
    # ``memory_stats()`` shape this code has not seen must degrade the REPORT,
    # not kill the run.  The CLIENT read below is unconditional and does not
    # depend on that import: os.environ is a false witness for allocator
    # state (job 7882443 -- identical environ, bytes_limit 11.805 GB vs 0.000
    # GB), so the number in the report always comes from the device.
    stats, stats_err = None, None
    try:
        # local_devices(), not devices(): jax.devices() is the GLOBAL list,
        # so [0] is process 0's device on every rank.
        stats = local[0].memory_stats() if local else None
    except Exception as exc:                                  # noqa: BLE001
        stats_err = f"{type(exc).__name__}: {exc}"
    pool = {"stats": dict(stats) if stats else None, "error": stats_err,
            "corroboration": None, "disagreement": "", "env": None,
            "device_total_bytes": None}
    try:
        from .xla_memory import (classify_xla_pool,
                                 resolve_xla_gpu_memory_env)
        xm = resolve_xla_gpu_memory_env()
        reading = classify_xla_pool(stats, backend=f["backend"], env=xm)
        pool["env"] = {
            "allocator": xm.allocator,
            "allocator_raw": xm.allocator_raw,
            "allocator_is_valid": xm.allocator_is_valid,
            "preallocate": xm.preallocate,
            "preallocate_raw": xm.preallocate_raw,
            "preallocate_looks_like_a_typo": xm.preallocate_looks_like_a_typo,
            "mem_fraction": xm.mem_fraction,
            "mem_fraction_var": xm.mem_fraction_var,
        }
        pool["corroboration"] = reading.peak_source
        pool["disagreement"] = reading.disagreement
        pool["accounting_present"] = reading.accounting_present
        if local:
            pool["device_total_bytes"] = _cached_device_total_bytes(
                getattr(local[0], "local_hardware_id", 0) or 0)
    except Exception as exc:                                  # noqa: BLE001
        pool["corroboration"] = "unavailable"
        pool["disagreement"] = (
            f"the environment/client corroboration could not run "
            f"({type(exc).__name__}: {exc}); the figures above are the "
            f"client's, uncorroborated")
    f["pool"] = pool
    from lxkit import LEGS as _LEGS
    _mem_leg = _LEGS.get(f["ffi_platform"])
    if _mem_leg is not None and (_mem_leg.outside_pool_api or _mem_leg.device_memory_api) and local:
        f["device_memory"] = _device_memory_facts(
            local[0], pool.get("device_total_bytes"), verbose=verbose)

    # -- FFI ---------------------------------------------------------------
    plat_key = f["ffi_platform"]

    def _ffi_lib_resolve(pk=plat_key):
        from lxkit import LEGS
        return (_ffi_library_facts(pk) if pk in LEGS
                else {"platform": pk, "path": None, "loaded": False,
                      "no_library": True,
                      "reason": "LORRAX has no leg for this platform"})

    if verbose:
        f["ffi_library"] = _ffi_lib_resolve()
        f["ffi_dials"] = _ffi_dial_facts()
    else:
        f.set_lazy("ffi_library", _ffi_lib_resolve)
        f.set_lazy("ffi_dials", _ffi_dial_facts)
    f.set_lazy("linalg", lambda m=mesh: _linalg_facts(m))

    # -- threads, cache, guards -------------------------------------------
    blas_auto = default_blas_threads()
    f["install_verification"] = _install_verification_facts(f.get("backend", ""),
                                                            f.get("device_kind", ""))
    f["threads"] = _thread_env()
    if blas_auto:
        f["threads"]["OPENBLAS_NUM_THREADS"] = blas_auto
    try:
        from common.jax_compile_cache import compile_cache_stats
        f["compile_cache"] = compile_cache_stats()
    except Exception as exc:                                  # noqa: BLE001
        f["compile_cache"] = {"error": f"{type(exc).__name__}: {exc}"}
    f["compile_cache_error"] = cache_error
    f["malloc_tune"] = dict(_MALLOC_TUNE)
    if verbose:
        f["blas_tune"] = _collect_blas_tune()
    else:
        f.set_lazy("blas_tune", _collect_blas_tune)
    import sys as _sys
    f["failfast"] = bool(getattr(_sys, "_lorrax_failfast_installed", False))
    return f


def _device_memory_facts(device, total, *, verbose: bool = True) -> dict:
    """Memory rule on this card; with ``verbose=True``, also local outside-pool
    bytes after communicator warm-up (diagnostic only; never enters a collective
    under rank-local ``verbose``)."""
    worst = -1
    if verbose:
        from .xla_memory import outside_pool_bytes
        outside = outside_pool_bytes(getattr(device, "local_hardware_id", 0) or 0)
        worst = -1 if outside is None else int(outside)
    reservation = pool_reservation_bytes(total) if total else None
    from common.gpu_utils import device_budget_bytes
    return {"total": total, "headroom": None if not total else total - reservation,
            "budget": None if not total else device_budget_bytes(),
            "reservation": reservation,
            "outside_max": None if worst < 0 else worst}


def device_memory_summary(d: dict | None) -> tuple[str | None, str | None]:
    """``(line, warning)`` for the memory rule's start-up facts: the card,
    pool, headroom and budget, and the bytes outside the pool after warm-up;
    the warning when those exceed 0.75 of the headroom kept outside it."""
    if not d or not d.get("total"):
        return None, None
    out = d.get("outside_max")
    seen = "unread" if out is None else f"{out / 1e9:.2f} GB (rank 0)"
    line = (f"card {d['total'] / 1e9:.2f} GB | pool {d['reservation'] / 1e9:.2f} GB "
            f"({d['headroom'] / 1e9:.2f} GB outside it) | budget "
            f"{d['budget'] / 1e9:.2f} GB | outside the pool after warm-up {seen}")
    warn = (f"{out / 1e9:.2f} GB is already outside the pool after warm-up, above "
            f"0.75 of the {d['headroom'] / 1e9:.2f} GB outside the reservation "
            "(runtime.pool_reservation_bytes)"
            if out is not None and out > 0.75 * d["headroom"] else None)
    return line, warn


def _device_memory_lines(d: dict) -> list:
    """The production preamble's rendering of :func:`device_memory_summary`."""
    line, warn = device_memory_summary(d)
    return ([f"Device memory  | {line}"] if line else []) + (
        [f"WARNING         | {warn}"] if warn else [])


_RULE = "=" * 78


def format_startup_report(f: dict) -> list:
    """Verbose rank-0 startup block: production preamble plus key-value diagnostics."""
    L = [_RULE, *format_production_startup_report(f)]
    add = L.append
    P = int(f.get("process_count", 1))
    mp = f.get("matmul_precision")
    at = f.get("xla_gpu_autotune") or {}
    add(f"Distributed    | rank={f.get('process_index', 0)}/{P} | "
        f"JAX_PLATFORMS={f.get('jax_platforms_env')!r} | {f.get('distributed_form')}")
    add(f"Precision/XLA  | matmul={mp!r} | XLA_FLAGS={at.get('xla_flags')!r}")
    if mp not in _MATMUL_PINNED:
        add(f"WARNING        | jax_default_matmul_precision={mp!r} not in {_MATMUL_PINNED} (TF32 active)")
    el = f.get("elapsed")
    if el:
        parts = [f"{k}={el[k]:.2f}s" for k in (
            "jax_import", "jax_support", "dist_init", "gpu_placement",
            "native_closure", "blas_warmup",
            "env_and_distributed", "compile_cache", "nccl_warmup",
            "mesh_and_warmup", "ffi_gates", "measurement", "total") if el.get(k) is not None]
        add("Startup timing | " + " | ".join(parts))

    c = f.get("collectives") or {}
    if c.get("applicable"):
        add(f"CPU collective | impl={c.get('impl')!r} | wrapper={c.get('wrapper')!r} | "
            f"finalize_fix={c.get('finalize_fix')!r} | pmi_preloaded={bool(c.get('pmi_preloaded'))}")
        if c.get("impl") != "mpi":
            add(f"WARNING        | multi-process CPU collectives on {c.get('impl')!r} (gloo corrupts reduce_scatter)")
        elif not c.get("wrapper"):
            add("WARNING        | MPITRAMPOLINE_LIB is unset for MPI CPU collectives")

    pool = f.get("pool") or {}
    st, env = pool.get("stats") or {}, pool.get("env")
    is_gpu = f.get("backend") in ("gpu", "cuda", "rocm")
    if st.get("bytes_limit") or st.get("peak_bytes_in_use") or st.get("bytes_in_use"):
        add(f"XLA pool       | limit={st.get('bytes_limit', 0)/1e9:.2f} GB | "
            f"in_use={st.get('bytes_in_use', 0)/1e9:.2f} GB | peak={st.get('peak_bytes_in_use', 0)/1e9:.2f} GB")
    elif pool.get("error"):
        add(f"XLA pool       | error={pool['error']}")
    if env is not None and is_gpu:
        total = pool.get("device_total_bytes") or 0
        policy = pool_fraction(total)
        from lxkit import LEGS as _LEGS, leg_for_jax_platform as _leg_for_jax_platform
        _pool_leg = (_LEGS.get(f.get("ffi_platform"))
                     or _leg_for_jax_platform(f.get("backend", "")))
        _canonical_alloc = (_pool_leg.xla_allocator
                            if _pool_leg is not None and _pool_leg.xla_allocator
                            else "cuda_async")
        canonical = (env["preallocate"] and env["allocator"] == _canonical_alloc
                     and env.get("mem_fraction") == policy)
        add(f"Allocator env  | allocator={env['allocator']!r} | preallocate={env['preallocate']} | "
            f"fraction={env.get('mem_fraction')} ({env.get('mem_fraction_var')}) | canonical={canonical}")
        limit = st.get("bytes_limit") or 0
        if canonical and total and abs(limit - float(policy) * total) > 0.01 * float(policy) * total:
            add(f"WARNING        | live bytes_limit={limit/1e9:.2f} GB != {policy}x{total/1e9:.2f} GB")
        if not env.get("allocator_is_valid"):
            add(f"WARNING        | invalid XLA_PYTHON_CLIENT_ALLOCATOR={env['allocator_raw']!r}")
        if env.get("preallocate_looks_like_a_typo"):
            add(f"WARNING        | case-sensitive XLA_PYTHON_CLIENT_PREALLOCATE={env['preallocate_raw']!r} leaves prealloc ON")
    if pool.get("disagreement"):
        add(f"WARNING        | {pool['disagreement']}")

    lib = f.get("ffi_library") or {}
    if lib.get("loaded"):
        prov = f" | {lib['provenance']}" if lib.get("provenance") else ""
        add(f"FFI library    | {lib.get('platform')} | {lib.get('path')}{prov}")
    else:
        add(f"FFI library    | {lib.get('platform')} | unloaded ({lib.get('reason')})")
    dials = [f"{d['env']}={d.get('mode') or 'err'}" for d in f.get("ffi_dials", ())]
    if dials:
        add("FFI dials      | " + " | ".join(dials))
    import sys as _sys
    if (isinstance(f, _StartupFacts) and "linalg" in f._lazy
            and "distrib_la" not in _sys.modules):
        lin = {}
        add("Distrib LA     | deferred (distrib_la unloaded)")
    else:
        lin = f.get("linalg") or {}
    if lin.get("error"):
        add(f"Distrib LA     | error={lin['error']}")
    else:
        ops = [f"{op}={','.join(lin[op])}" for op in ("eigh", "cholesky", "solve_lu") if lin.get(op) is not None]
        if ops:
            add("Distrib LA     | " + " | ".join(ops))

    t = f.get("threads") or {}
    add(f"Threads        | OMP={t.get('OMP_NUM_THREADS')!r} | MKL={t.get('MKL_NUM_THREADS')!r} | "
        f"OPENBLAS={t.get('OPENBLAS_NUM_THREADS')!r} | MKLBLAS_FFI={t.get('LORRAX_MKLBLAS_THREADS')!r}")
    aff = t.get("affinity")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        val = t.get(name)
        if aff and val and val.strip().isdigit() and int(val) > aff:
            add(f"WARNING        | {name}={val} exceeds {aff}-CPU affinity")

    cc = f.get("compile_cache") or {}
    if f.get("compile_cache_error"):
        add(f"WARNING        | compile cache arm failed: {f['compile_cache_error']}")
    elif cc.get("enabled"):
        add(f"Compile cache  | dir={cc.get('dir')} | n_proc={cc.get('n_proc')}")
    else:
        add(f"Compile cache  | OFF ({cc.get('error') or 'disabled'})")

    mt = f.get("malloc_tune") or {}
    arenas = (mt.get("cpu_arenas") or {}).get("maximum") if (mt.get("cpu_arenas") or {}).get("applied") else None
    add(f"Guards         | failfast={bool(f.get('failfast'))} | "
        f"malloc_tune={mt.get('applied')} (mmap={mt.get('mmap_mb')}MB, trim={mt.get('trim_mb')}MB, arenas={arenas})")
    if P > 1 and not f.get("failfast"):
        add("WARNING        | fail-fast excepthook NOT installed")
    if mt.get("applied") is False:
        add(f"WARNING        | glibc malloc tuning inactive ({mt.get('reason')})")
    bt = f.get("blas_tune") or {}
    if bt.get("applied") is False:
        add(f"WARNING        | OpenBLAS spin tuning inactive ({bt.get('reason')})")
    elif bt.get("libs"):
        add("OpenBLAS libs  | " + "; ".join(
            f"{r.get('lib')} {r.get('state')}={r.get('value')}" if "lib" in r else str(r.get("error"))
            for r in bt["libs"]))
    L.append(_RULE)
    return L


def format_production_startup_report(f: dict) -> list:
    """Compact rank-zero runtime preamble for scientific output.

    The exhaustive :func:`format_startup_report` remains the forensic record
    behind ``LORRAX_DEBUG_PRINT``.  Production stdout needs only enough
    information to establish the parallel architecture before a driver writes
    its method-specific report.  In particular, capability inventories,
    allocator explanations, FFI provenance and unavailable backends do not
    belong in the main quantum-chemistry output.

    This formatter is deliberately pure, like its exhaustive sibling.  A
    method-specific reporter may reuse the underlying ``RuntimeStack.facts``
    to give the same facts a denser table without parsing these lines.
    """
    p = int(f.get("process_count", 1))
    ndev = int(f.get("n_devices", 0))
    nlocal = int(f.get("n_local_devices", 0))
    gx, gy = (list(f.get("mesh_shape", (1, 1))) + [1, 1])[:2]
    backend = str(f.get("backend", "unknown")).upper()
    kind = str(f.get("device_kind", "unknown"))
    threads = f.get("threads") or {}
    affinity = threads.get("affinity")
    physical = threads.get("physical_cores")
    affinity_text = (
        "CPU affinity unavailable" if affinity is None
        else f"{int(affinity)} logical CPUs/rank" if physical is None
        else f"{int(physical)} cores / {int(affinity)} CPUs per rank")
    x64 = "FP64/complex128" if f.get("x64") else "FP32/complex64"
    if backend in ("GPU", "CUDA", "ROCM") and p > 1:
        from lxkit import LEGS as _LEGS, leg_for_jax_platform as _leg_for_jax_platform
        _coll_leg = (_LEGS.get(f.get("ffi_platform"))
                     or _leg_for_jax_platform(f.get("backend", "")))
        collective = ((_coll_leg.collective_library if _coll_leg is not None else "") or "nccl").upper()
    else:
        collective = str((f.get("collectives") or {}).get("impl") or "local").upper()
    autotune = f.get("xla_gpu_autotune") or {}
    if autotune.get("applicable"):
        autotune_text = (
            f"XLA GPU autotune={autotune.get('value')} "
            f"({autotune.get('provenance')})")
    else:
        autotune_text = "XLA GPU autotune inactive"
    compile_cache = f.get("compile_cache") or {}
    compile_agreement_text = (
        "compile agreement on" if
        compile_cache.get("compile_agreement_enabled") else
        f"compile agreement {compile_cache.get('compile_agreement_reason', 'unavailable')}")
    elapsed = (f.get("elapsed") or {}).get("total")

    lines = [
        (f"LORRAX runtime | {p} MPI rank{'s' if p != 1 else ''} | "
         f"{ndev} {backend} device{'s' if ndev != 1 else ''} | "
         f"mesh {int(gx)}x{int(gy)}"),
        (f"Hardware       | {kind} | {nlocal} device"
         f"{'s' if nlocal != 1 else ''}/rank | {affinity_text}"),
        (f"Environment    | JAX/JAXLIB {f.get('jax_version', 'unknown')}/"
         f"{f.get('jaxlib_version', 'unknown')} | "
         f"{collective} collectives | {x64} | {autotune_text} | "
         f"{compile_agreement_text}"),
    ]
    lines += _device_memory_lines(f.get("device_memory"))
    el_map = f.get("elapsed") or {}
    if elapsed is not None:
        _bringup_labels = (
            ("import", "jax_import"),
            ("jax_support", "jax_support"),
            ("dist_init", "dist_init"),
            ("gpu_placement", "gpu_placement"),
            ("native_closure", "native_closure"),
            ("blas_warmup", "blas_warmup"),
            ("env_dist", "env_and_distributed"),
            ("compile_cache", "compile_cache"),
            ("nccl_warmup", "nccl_warmup"),
            ("mesh_warmup", "mesh_and_warmup"),
            ("ffi_gates", "ffi_gates"),
        )
        _parts = [
            f"{lbl}={float(el_map[k]):.2f}s"
            for lbl, k in _bringup_labels
            if el_map.get(k) is not None
        ]
        if _parts:
            lines.append(f"Runtime startup | {float(elapsed):.1f} s ({', '.join(_parts)})")
        else:
            lines.append(f"Runtime startup | {float(elapsed):.1f} s")
    for demotion in f.get("demotions", ()):
        lines.append(f"WARNING         | {demotion}")
    lines += _install_verification_lines(f, "WARNING         | ")
    return lines


def _install_verification_lines(f: dict, prefix: str) -> list:
    """One warning while this install has not passed its self-check on this GPU model."""
    iv = f.get("install_verification") or {}
    if not iv.get("applicable") or iv.get("verified"):
        return []
    import shutil
    if shutil.which("lorrax-postinstall") or os.environ.get("NERSC_HOST", "").strip():
        fix = "run lorrax-postinstall (printed by install_deps.sh) once in a one-node GPU allocation"
    else:
        fix = "run python -m runtime.perfcheck once in a 1-node GPU allocation (see docs/installation/)"
    return [f"{prefix}INSTALL NOT VERIFIED on {f.get('device_kind', 'this GPU')}: no passing "
            f"self-check for this install (stamp {iv.get('stamp')}); {fix}"]
